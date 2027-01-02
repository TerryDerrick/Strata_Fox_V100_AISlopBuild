#!/usr/bin/env python3
"""Repack the official DeepSeek-V4.1-Flash-1214 checkpoint (FP8 trunk + FP4 experts, 48 safetensors shards) into one GGUF
that `strata-dsv41` loads as it loads the GSQ-RCO builds - so every RAM-tier, store, flow and SSD-streaming feature the
engine gates on a GGUF model (`pk.gguf`) serves the official precision too.

Nothing is rounded.  What each part becomes:

  routed experts   FP4 (E2M1) codes, two a byte (low nibble = the even element), plus one ue8m0 scale per 32 values of a
                   row  ->  ggml MXFP4 (type 39): the same scale byte, then 16 bytes with value j in byte j's low nibble
                   (j < 16) or byte j-16's high nibble.  A permutation of nibbles: bit for bit the same values (checked
                   against ISTA-DASLab's DSpark MXFP4 GGUF, which holds the official mtp experts: byte-identical).
  FP8 trunk        E4M3 codes [out][in] plus one ue8m0 scale per 32x32 block  ->  Strata-private GGUF type 200 "MXFP8"
                   rows: 33-byte blocks [ue8m0 scale][32 E4M3 codes] along each row, the 32x32 block's scale repeated on
                   each of its 32 rows.  The same values, 1/32 more bytes, and a row-block type the engine's loader,
                   tensor-parallel splits and row views take as they take Q8_0.  (--trunk bf16 writes exact BF16 instead:
                   every E4M3 value times a power of two in range is a BF16 value; --trunk q8_0 is the one lossy choice.)
  BF16 / F32       embeddings, LM head, norms, router, compressor / indexer BF16 matrices, hyper-connection and sink F32
                   tensors: copied byte for byte.
  Engram table     left in the official shards 47-48 (189 GiB MXFP8): nothing is written for it; the engine takes
                   `--engram <folder or shard files>` (ds4_direct_gguf.cpp "Format 1").
  DSpark / vision  the mtp.* drafter and vision.* / aligner.* tower are not written: the engine takes the DSpark-3 GGUF
                   (--dspark-gguf) and the mmproj GGUF (--mmproj) companions, as it does for the GSQ-RCO builds.

Metadata (tokenizer, chat template, Engram hash tables, the deepseek41.* geometry) comes from `--meta`: the 5.8 MB first
shard of any GSQ-RCO build (DeepSeek-V4.1-Flash-1214-GSQ-RCO-*-00001-of-00005.gguf) - it holds no tensors, only those
keys, and the official checkpoint has no GGUF tokenizer or Engram token map of its own.

Streaming and low memory: the output is planned from the shards' JSON headers, its tensors laid out in the order their
sources lie on disk, then written shard by shard one matrix at a time (an expert's matrix is 6.3 MB; BF16 tensors are
copied in 64 MB pieces), to `<out>.part`, renamed to `<out>` when every byte is written.  Peak RAM is a few hundred MB.

    python -I tools/ds4/official_to_gguf.py --src D:\\models\\deepseek41\\official --meta D:\\models\\deepseek41\\gsq-meta.gguf \\
        --out D:\\models\\deepseek41\\DeepSeek-V4.1-Flash-1214-Official-FP8.gguf
    python -I tools/ds4/official_to_gguf.py --src ... --meta ... --out ... --verify-only            # check an existing output
    python -I tools/ds4/official_to_gguf.py --src ... --meta ... --out ... --dry-run                # plan and sizes only

--verify (after writing) / --verify-only dequantise sample tensors from the official bytes and from the GGUF bytes with
decoders independent of the repack code and assert bit equality (F32 bit patterns); copied tensors are compared byte for
byte.  --verify-all checks every tensor (it reads the whole output again).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import struct
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

try:
    import numpy as np
except ImportError:                                           # pragma: no cover - the Control's runtime packages carry numpy
    sys.stderr.write("official_to_gguf: numpy is required (pip install numpy)\n")
    raise

TOOL_VERSION = "1"

# ---------------------------------------------------------------------------------------------------- GGUF constants
GGUF_MAGIC = 0x46554747
GGUF_VERSION = 3
ALIGN = 32
T_F32, T_F16, T_Q8_0, T_BF16, T_MXFP4 = 0, 1, 8, 30, 39
# Strata-private: MXFP8 rows ([ue8m0 scale][32 x E4M3] = 33 bytes a 32 values).  Kept out of ggml's numbering (its 40s are
# taken and moving) so no other reader mistakes it; engine/src/dsv41/ds4_direct_gguf.cpp and terminal/tools/gguf_reader.py
# know it.
T_MXFP8 = 200
TYPE_GEOMETRY = {T_F32: (1, 4), T_F16: (1, 2), T_BF16: (1, 2), T_Q8_0: (32, 34), T_MXFP4: (32, 17), T_MXFP8: (32, 33)}
TYPE_NAME = {T_F32: "F32", T_F16: "F16", T_BF16: "BF16", T_Q8_0: "Q8_0", T_MXFP4: "MXFP4", T_MXFP8: "MXFP8"}
ST_COPY = {"F32": T_F32, "F16": T_F16, "BF16": T_BF16}      # safetensors dtypes copied as they are

V_U8, V_I8, V_U16, V_I16, V_U32, V_I32, V_F32, V_BOOL, V_STR, V_ARR, V_U64, V_I64, V_F64 = range(13)
_SCALAR = {V_U8: "<B", V_I8: "<b", V_U16: "<H", V_I16: "<h", V_U32: "<I", V_I32: "<i", V_F32: "<f", V_BOOL: "<?",
           V_U64: "<Q", V_I64: "<q", V_F64: "<d"}

# kv of the --meta GGUF that describe that file, not this one (dropped / replaced)
_META_DROP = re.compile(r"^(split\.|quantize\.|general\.file_type$|general\.quantization_version$|general\.name$|"
                        r"general\.quantized_by$|general\.alignment$|general\.size_label$)")


# ---------------------------------------------------------------------------------------------------- GGUF read / write
def _read_exact(f, n: int) -> bytes:
    b = f.read(n)
    if len(b) != n:
        raise ValueError("truncated GGUF")
    return b


def _read_value(f, vt: int):
    if vt in _SCALAR:
        fmt = _SCALAR[vt]
        return struct.unpack(fmt, _read_exact(f, struct.calcsize(fmt)))[0]
    if vt == V_STR:
        (n,) = struct.unpack("<Q", _read_exact(f, 8))
        if n > (1 << 28):
            raise ValueError("GGUF string too long")
        return _read_exact(f, n)                             # bytes: written back exactly as read
    if vt == V_ARR:
        et, n = struct.unpack("<IQ", _read_exact(f, 12))
        if n > (1 << 26):
            raise ValueError("GGUF array too long")
        if et in _SCALAR and et != V_BOOL:
            fmt = _SCALAR[et]
            sz = struct.calcsize(fmt)
            return (et, list(struct.unpack("<" + fmt[1] * n, _read_exact(f, sz * n))) if n else [])
        return (et, [_read_value(f, et) for _ in range(n)])
    raise ValueError(f"unknown GGUF value type {vt}")


def read_gguf(path: Path):
    """(kv: list[(key, vtype, value)], tensors: list[dict(name, dims, type, off)], data_start) of a GGUF v2/v3 file."""
    with open(path, "rb") as f:
        magic, ver = struct.unpack("<II", _read_exact(f, 8))
        if magic != GGUF_MAGIC or ver not in (2, 3):
            raise ValueError(f"{path}: not a GGUF v2/v3 file")
        nt, nkv = struct.unpack("<QQ", _read_exact(f, 16))
        kv = []
        align = ALIGN
        for _ in range(nkv):
            (kl,) = struct.unpack("<Q", _read_exact(f, 8))
            key = _read_exact(f, kl).decode("utf-8")
            (vt,) = struct.unpack("<I", _read_exact(f, 4))
            val = _read_value(f, vt)
            if key == "general.alignment" and vt in _SCALAR:
                align = int(val)
            kv.append((key, vt, val))
        tensors = []
        for _ in range(nt):
            (nl,) = struct.unpack("<Q", _read_exact(f, 8))
            name = _read_exact(f, nl).decode("utf-8")
            (nd,) = struct.unpack("<I", _read_exact(f, 4))
            dims = list(struct.unpack("<" + "Q" * nd, _read_exact(f, 8 * nd)))
            ty, off = struct.unpack("<IQ", _read_exact(f, 12))
            tensors.append({"name": name, "dims": dims, "type": ty, "off": off})
        pos = f.tell()
    return kv, tensors, (pos + align - 1) // align * align


def _pack_value(vt: int, val) -> bytes:
    if vt in _SCALAR:
        return struct.pack(_SCALAR[vt], val)
    if vt == V_STR:
        b = val if isinstance(val, (bytes, bytearray)) else str(val).encode("utf-8")
        return struct.pack("<Q", len(b)) + bytes(b)
    if vt == V_ARR:
        et, items = val
        head = struct.pack("<IQ", et, len(items))
        if et in _SCALAR and et != V_BOOL:
            return head + struct.pack("<" + _SCALAR[et][1] * len(items), *items)
        return head + b"".join(_pack_value(et, x) for x in items)
    raise ValueError(f"unknown GGUF value type {vt}")


def kv_get(kv, key: str, default=None):
    for k, vt, v in kv:
        if k == key:
            if vt == V_STR:
                return v.decode("utf-8", "replace")
            return v
    return default


def tensor_bytes(gtype: int, dims) -> int:
    el, by = TYPE_GEOMETRY[gtype]
    n = 1
    for d in dims:
        n *= int(d)
    if int(dims[0]) % el:
        raise ValueError(f"inner dimension {dims[0]} not a whole number of {el}-value blocks")
    return n // el * by


def header_bytes(kv, out_tensors) -> bytes:
    parts = [struct.pack("<IIQQ", GGUF_MAGIC, GGUF_VERSION, len(out_tensors), len(kv))]
    for key, vt, val in kv:
        kb = key.encode("utf-8")
        parts.append(struct.pack("<Q", len(kb)) + kb + struct.pack("<I", vt) + _pack_value(vt, val))
    for t in out_tensors:
        nb = t.name.encode("utf-8")
        parts.append(struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(t.dims)) +
                     struct.pack("<" + "Q" * len(t.dims), *t.dims) + struct.pack("<IQ", t.gtype, t.off))
    return b"".join(parts)


# ---------------------------------------------------------------------------------------------------- safetensors
class Shard:
    """One safetensors file: its JSON header and where its data starts.  Tensors are read on demand (seek + read)."""

    def __init__(self, path: Path, index: int):
        self.path = Path(path)
        self.index = index
        with open(self.path, "rb") as f:
            (n,) = struct.unpack("<Q", _read_exact(f, 8))
            if n <= 0 or n > (256 << 20):
                raise ValueError(f"{path}: invalid safetensors header length {n}")
            hdr = json.loads(_read_exact(f, n).decode("utf-8"))
        self.data_base = 8 + n
        self.size = self.path.stat().st_size
        self.tensors = {k: v for k, v in hdr.items() if k != "__metadata__"}
        for k, v in self.tensors.items():
            a, b = v["data_offsets"]
            if not (0 <= a <= b) or self.data_base + b > self.size:
                raise ValueError(f"{path}: tensor {k} lies past the end of the file (incomplete download?)")
        self._tls = threading.local()   # a file handle per thread (the expert conversion reads from a pool)
        self._all: list = []
        self._lock = threading.Lock()

    def fh(self):
        f = getattr(self._tls, "f", None)
        if f is None:
            f = open(self.path, "rb")
            self._tls.f = f
            with self._lock:
                self._all.append(f)
        return f

    def close(self):
        with self._lock:
            for f in self._all:
                f.close()
            self._all = []
        self._tls = threading.local()

    def offset(self, name: str) -> int:
        return self.data_base + self.tensors[name]["data_offsets"][0]

    def nbytes(self, name: str) -> int:
        a, b = self.tensors[name]["data_offsets"]
        return b - a

    def read(self, name: str, start: int = 0, length: int | None = None) -> bytes:
        n = self.nbytes(name)
        if length is None:
            length = n - start
        if start < 0 or start + length > n:
            raise ValueError(f"{self.path.name}: read past {name}")
        f = self.fh()
        f.seek(self.offset(name) + start)
        return _read_exact(f, length)


class Source:
    """The official checkpoint: every shard's header, and which shard holds each tensor."""

    def __init__(self, shards: list[Shard]):
        self.shards = shards
        self.where: dict[str, Shard] = {}
        for s in shards:
            for k in s.tensors:
                if k in self.where:
                    raise ValueError(f"tensor {k} is in both {self.where[k].path.name} and {s.path.name}")
                self.where[k] = s

    @staticmethod
    def open_dir(src: Path) -> "Source":
        files = sorted(p for p in Path(src).iterdir() if p.is_file() and p.name.endswith(".safetensors"))
        if not files:
            raise SystemExit(f"{src}: no .safetensors files")
        idx = Path(src) / "model.safetensors.index.json"
        if idx.is_file():                                     # every shard the index names must be here, whole
            names = set(json.loads(idx.read_text(encoding="utf-8"))["weight_map"].values())
            missing = sorted(n for n in names if not (Path(src) / n).is_file())
            if missing:
                raise SystemExit(f"{src}: missing shard(s) {', '.join(missing[:6])}{' ...' if len(missing) > 6 else ''}")
        for p in files:
            if p.with_name(p.name + ".part").exists():
                raise SystemExit(f"{p}: a .part beside it - the download did not finish")
        return Source([Shard(p, i) for i, p in enumerate(files)])

    def has(self, name: str) -> bool:
        return name in self.where

    def meta(self, name: str) -> dict:
        return self.where[name].tensors[name]

    def read(self, name: str, start: int = 0, length: int | None = None) -> bytes:
        return self.where[name].read(name, start, length)

    def pos(self, name: str) -> tuple[int, int]:
        s = self.where[name]
        return (s.index, s.offset(name))

    def close(self):
        for s in self.shards:
            s.close()


# ---------------------------------------------------------------------------------------------------- numerics
def e4m3_lut() -> np.ndarray:
    """E4M3 (OCP "fn") code -> exact float32 value; 0x7f / 0xff (NaN) -> NaN."""
    v = np.zeros(256, np.float32)
    for c in range(256):
        e, m = (c >> 3) & 15, c & 7
        if e == 15 and m == 7:
            x = float("nan")
        elif e == 0:
            x = m * 2.0 ** -9
        else:
            x = (1 + m / 8) * 2.0 ** (e - 7)
        v[c] = -x if c & 0x80 else x
    return v


E4M3 = e4m3_lut()
# E2M1 code -> value (the OCP FP4 values); ggml's kvalues are these doubled with the exponent one lower (the same value)
E2M1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], np.float32)


def ue8m0(e: np.ndarray) -> np.ndarray:
    """ue8m0 byte -> 2^(e - 127) as float32 (e = 0: 2^-127, a subnormal; 0xff: NaN), as the engine's kernels decode it."""
    e = e.astype(np.uint32)
    out = (e << 23).view(np.float32).copy()
    out[e == 0] = np.float32(2.0 ** -127)
    out[e == 255] = np.float32("nan")
    return out


def fp4_rows_to_mxfp4(codes: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Official FP4 rows (uint8 [n][k/2]: value 2i in byte i's low nibble, 2i+1 in its high) and their ue8m0 scales
    (uint8 [n][k/32]) -> ggml MXFP4 blocks (uint8 [n][k/32][17]).  Block j-order: out byte j (j < 16) holds value j (low
    nibble) and value j+16 (high nibble); value j comes from official byte j//2 (nibble j%2), value j+16 from byte 8+j//2."""
    n, kh = codes.shape
    nb = kh // 16
    b = codes.reshape(n, nb, 16)
    lo, hi = b[:, :, :8], b[:, :, 8:]
    out = np.empty((n, nb, 17), np.uint8)
    out[:, :, 0] = scales.reshape(n, nb)
    out[:, :, 1:17:2] = (lo & 0x0F) | ((hi & 0x0F) << 4)      # even j = 2i: value 2i and value 2i+16
    out[:, :, 2:17:2] = (lo >> 4) | (hi & 0xF0)               # odd j = 2i+1: value 2i+1 and value 2i+17
    return out


def fp8_rows_to_mxfp8(codes: np.ndarray, scales: np.ndarray, r0: int) -> np.ndarray:
    """Official E4M3 rows r0 .. r0+n-1 (uint8 [n][k]) and the matrix's 32x32 ue8m0 scales (uint8 [N/32][k/32]) ->
    MXFP8 row blocks (uint8 [n][k/32][33]: the row's block scale, then its 32 codes)."""
    n, k = codes.shape
    nb = k // 32
    rows = np.arange(r0, r0 + n) // 32
    out = np.empty((n, nb, 33), np.uint8)
    out[:, :, 0] = scales[rows, :nb]
    out[:, :, 1:] = codes.reshape(n, nb, 32)
    return out


def fp8_values(codes: np.ndarray, scales: np.ndarray, r0: int) -> np.ndarray:
    """Exact float32 values of official E4M3 rows (power-of-two scale applied in float32: exact, the values are far
    inside float32's range)."""
    n, k = codes.shape
    s = ue8m0(scales[np.arange(r0, r0 + n) // 32][:, np.arange(k) // 32])
    return E4M3[codes] * s


def f32_to_bf16(x: np.ndarray) -> np.ndarray:
    u = x.astype(np.float32).view(np.uint32)
    r = ((u + np.uint32(0x7FFF) + ((u >> 16) & 1)) >> 16).astype(np.uint16)
    nan = np.isnan(x)
    if nan.any():
        r[nan] = ((u[nan] >> 16) | 0x40).astype(np.uint16)
    return r


def f32_to_q8_0(x: np.ndarray) -> np.ndarray:
    """ggml Q8_0 (lossy): per 32 values an F16 d = amax/127 and round(x/d) int8."""
    n, k = x.shape
    b = x.reshape(n, k // 32, 32).astype(np.float32)
    amax = np.abs(b).max(axis=2)
    d = (amax / 127.0).astype(np.float16)
    df = d.astype(np.float32)
    inv = np.where(df > 0, 1.0 / np.where(df > 0, df, 1), 0)
    q = np.clip(np.rint(b * inv[:, :, None]), -127, 127).astype(np.int8)
    out = np.empty((n, k // 32, 34), np.uint8)
    out[:, :, 0:2] = d.view(np.uint8).reshape(n, k // 32, 2)
    out[:, :, 2:] = q.view(np.uint8)
    return out


# ---- independent decoders (verify): from the GGUF's bytes, not from the repack functions above
def decode_mxfp4(blocks: np.ndarray, k: int) -> np.ndarray:
    """ggml MXFP4 [n][k/32][17] -> float32 [n][k] (value j: byte j's low nibble for j < 16, byte j-16's high nibble)."""
    b = blocks.reshape(-1, k // 32, 17)
    n = b.shape[0]
    q = b[:, :, 1:]
    codes = np.concatenate([q & 0x0F, q >> 4], axis=2)       # [.., 32] in value order
    return (E2M1[codes] * ue8m0(b[:, :, 0])[:, :, None]).reshape(n, k)


def decode_fp4_official(codes: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Official FP4 [n][k/2] + ue8m0 [n][k/32] -> float32 [n][k] (value 2i: byte i low nibble, 2i+1: high nibble)."""
    n, kh = codes.shape
    v = np.empty((n, kh * 2), np.uint8)
    v[:, 0::2] = codes & 0x0F
    v[:, 1::2] = codes >> 4
    k = kh * 2
    return E2M1[v] * ue8m0(scales)[:, np.arange(k) // 32]


def decode_mxfp8(blocks: np.ndarray, k: int) -> np.ndarray:
    b = blocks.reshape(-1, k // 32, 33)
    n = b.shape[0]
    return (E4M3[b[:, :, 1:]] * ue8m0(b[:, :, 0])[:, :, None]).reshape(n, k)


# ---------------------------------------------------------------------------------------------------- the plan
LAYER_MAP = {
    # official suffix (after layers.N.) -> (GGUF suffix after blk.N., kind); kind fp8: <suffix>.weight + <suffix>.scale
    "attn_norm.weight": ("attn_norm.weight", "copy"),
    "attn.attn_sink": ("attn_sinks.weight", "copy"),
    "attn.wq_a": ("attn_q_a.weight", "fp8"),
    "attn.q_norm.weight": ("attn_q_a_norm.weight", "copy"),
    "attn.wq_b": ("attn_q_b.weight", "fp8"),
    "attn.wkv": ("attn_kv.weight", "fp8"),
    "attn.kv_norm.weight": ("attn_kv_a_norm.weight", "copy"),
    "attn.wo_a": ("attn_output_a.weight", "fp8"),
    "attn.wo_b": ("attn_output_b.weight", "fp8"),
    "attn.compressor.wkv.weight": ("attn_compressor_kv.weight", "copy"),
    "attn.compressor.wgate.weight": ("attn_compressor_gate.weight", "copy"),
    "attn.compressor.norm.weight": ("attn_compressor_norm.weight", "copy"),
    "attn.indexer.wq_b": ("indexer.attn_q_b.weight", "fp8"),
    "attn.indexer.wk.weight": ("indexer.attn_k.weight", "copy"),
    "attn.indexer.k_norm.weight": ("indexer.k_norm.weight", "copy"),
    "attn.indexer.weights_proj.weight": ("indexer.proj.weight", "copy"),
    "hc_attn_fn": ("hc_attn_fn.weight", "copy"),
    "hc_attn_base": ("hc_attn_base.weight", "copy"),
    "hc_attn_scale": ("hc_attn_scale.weight", "copy"),
    "hc_ffn_fn": ("hc_ffn_fn.weight", "copy"),
    "hc_ffn_base": ("hc_ffn_base.weight", "copy"),
    "hc_ffn_scale": ("hc_ffn_scale.weight", "copy"),
    "ffn_norm.weight": ("ffn_norm.weight", "copy"),
    "ffn.gate.weight": ("ffn_gate_inp.weight", "copy"),
    "ffn.gate.bias": ("exp_probs_b.bias", "copy"),
    "ffn.gate.bias_vl": ("exp_probs_b_vl.bias", "copy"),
    "ffn.shared_experts.w1": ("ffn_gate_shexp.weight", "fp8"),
    "ffn.shared_experts.w3": ("ffn_up_shexp.weight", "fp8"),
    "ffn.shared_experts.w2": ("ffn_down_shexp.weight", "fp8"),
    "engram.q_weight": ("engram_q.weight", "copy"),
    "engram.k_weight": ("engram_k.weight", "copy"),
    "engram.wkv": ("engram_kv.weight", "fp8"),
}
GLOBAL_MAP = {"embed.weight": "token_embd.weight", "head.weight": "output.weight", "norm.weight": "output_norm.weight"}
EXPERT_ROLES = {"w1": "ffn_gate_exps.weight", "w3": "ffn_up_exps.weight", "w2": "ffn_down_exps.weight"}
# not written: the drafter (DSpark GGUF), the vision tower (mmproj GGUF), the Engram table (stays in shards 47-48)
SKIP = re.compile(r"^(mtp\.|vision\.|aligner\.|image_(start|end|newline)$|layers\.\d+\.engram\.embed\.)")
_LAYER_RE = re.compile(r"^layers\.(\d+)\.(.+)$")
_EXPERT_RE = re.compile(r"^ffn\.experts\.(\d+)\.(w[123])\.(weight|scale)$")


class OutTensor:
    def __init__(self, name: str, gtype: int, dims: list[int], kind: str, sources: list, info: dict | None = None):
        self.name, self.gtype, self.dims, self.kind, self.sources = name, gtype, [int(d) for d in dims], kind, sources
        self.info = info or {}
        self.nbytes = tensor_bytes(gtype, self.dims)
        self.off = 0


def build_plan(src: Source, trunk: str = "fp8") -> list[OutTensor]:
    """The output tensors (GGUF names, types, dims) from the official tensor names and shapes; unknown names stop it."""
    trunk_type = {"fp8": T_MXFP8, "bf16": T_BF16, "q8_0": T_Q8_0}[trunk]
    out: list[OutTensor] = []
    experts: dict[tuple[int, str], dict[int, tuple[str, str]]] = {}
    unknown: list[str] = []
    seen_fp8: set[str] = set()
    for name in sorted(src.where):
        if SKIP.match(name):
            continue
        meta = src.meta(name)
        if name in GLOBAL_MAP:
            out.append(_copy_tensor(GLOBAL_MAP[name], name, meta))
            continue
        m = _LAYER_RE.match(name)
        if not m:
            unknown.append(name)
            continue
        il, rest = int(m.group(1)), m.group(2)
        em = _EXPERT_RE.match(rest)
        if em:
            e, role, part = int(em.group(1)), em.group(2), em.group(3)
            slot = experts.setdefault((il, role), {})
            w, s = slot.get(e, (None, None))
            slot[e] = (name, s) if part == "weight" else (w, name)
            continue
        base = rest[:-len(".weight")] if rest.endswith(".weight") else rest[:-len(".scale")] if rest.endswith(".scale") else None
        if base is not None and base in LAYER_MAP and LAYER_MAP[base][1] == "fp8":
            key = f"layers.{il}.{base}"
            if key in seen_fp8:
                continue
            seen_fp8.add(key)
            out.append(_fp8_tensor(src, f"blk.{il}.{LAYER_MAP[base][0]}", key, trunk, trunk_type))
            continue
        if rest in LAYER_MAP and LAYER_MAP[rest][1] == "copy":
            out.append(_copy_tensor(f"blk.{il}.{LAYER_MAP[rest][0]}", name, meta))
            continue
        unknown.append(name)
    if unknown:
        raise SystemExit("official_to_gguf: tensors this tool does not know (a different checkpoint?): " +
                         ", ".join(unknown[:12]) + (" ..." if len(unknown) > 12 else ""))
    for (il, role), slot in sorted(experts.items()):
        n_exp = len(slot)
        if sorted(slot) != list(range(n_exp)):
            raise SystemExit(f"layer {il} {role}: expert ids are not 0..{n_exp - 1}")
        shape = None
        for e in range(n_exp):
            w, s = slot[e]
            if w is None or s is None:
                raise SystemExit(f"layer {il} expert {e} {role}: weight or scale missing")
            wm, sm = src.meta(w), src.meta(s)
            if wm["dtype"] not in ("I8", "U8", "F4_E2M1", "F4") or sm["dtype"] not in ("F8_E8M0", "U8"):
                raise SystemExit(f"{w}: dtypes {wm['dtype']} / {sm['dtype']} (expected I8 FP4 pairs + F8_E8M0 scales)")
            rows, half = wm["shape"]
            if sm["shape"] != [rows, half * 2 // 32] or (half * 2) % 32:
                raise SystemExit(f"{s}: shape {sm['shape']} does not match {wm['shape']} (one scale a 32 values)")
            if shape is None:
                shape = (rows, half * 2)
            elif shape != (rows, half * 2):
                raise SystemExit(f"layer {il} {role}: experts of different shapes")
        n, k = shape
        srcs = [slot[e] for e in range(n_exp)]
        out.append(OutTensor(f"blk.{il}.{EXPERT_ROLES[role]}", T_MXFP4, [k, n, n_exp], "experts", srcs,
                             {"n": n, "k": k, "n_exp": n_exp}))
    return out


def _copy_tensor(gname: str, name: str, meta: dict) -> OutTensor:
    dt = meta["dtype"]
    if dt not in ST_COPY:
        raise SystemExit(f"{name}: dtype {dt} where a BF16 / F16 / F32 tensor was expected")
    dims = list(reversed(meta["shape"])) or [1]
    return OutTensor(gname, ST_COPY[dt], dims, "copy", [name])


def _fp8_tensor(src: Source, gname: str, key: str, trunk: str, trunk_type: int) -> OutTensor:
    w, s = key + ".weight", key + ".scale"
    if not (src.has(w) and src.has(s)):
        raise SystemExit(f"{key}: an FP8 matrix needs both .weight and .scale")
    wm, sm = src.meta(w), src.meta(s)
    if wm["dtype"] not in ("F8_E4M3", "U8", "I8") or sm["dtype"] not in ("F8_E8M0", "U8"):
        raise SystemExit(f"{key}: dtypes {wm['dtype']} / {sm['dtype']} (expected F8_E4M3 + F8_E8M0)")
    n, k = wm["shape"]
    if sm["shape"] != [(n + 31) // 32, (k + 31) // 32] or n % 32 or k % 32:
        raise SystemExit(f"{key}: weight {wm['shape']} with scale {sm['shape']} is not 32x32 blocks of whole rows")
    return OutTensor(gname, trunk_type, [k, n], "fp8", [w, s], {"n": n, "k": k, "trunk": trunk})


def layout(plan: list[OutTensor], src: Source) -> list[OutTensor]:
    """Data order = where each tensor's first source lies (shard, offset): the write pass reads the shards front to back."""
    def first(t: OutTensor):
        names = [x for pair in t.sources for x in (pair if isinstance(pair, tuple) else (pair,))]
        return min(src.pos(x) for x in names)
    order = sorted(plan, key=first)
    off = 0
    for t in order:
        t.off = off
        off = (off + t.nbytes + ALIGN - 1) // ALIGN * ALIGN
    return order


def out_kv(meta_kv, src_desc: str, trunk: str):
    kv = [(k, vt, v) for (k, vt, v) in meta_kv if not _META_DROP.match(k)]
    arch = kv_get(kv, "general.architecture")
    if arch != "deepseek41":
        raise SystemExit(f"--meta: general.architecture is {arch!r}, not 'deepseek41' (give a GSQ-RCO shard 00001)")
    for need in ("tokenizer.ggml.tokens", "deepseek41.block_count"):
        if kv_get(kv, need) is None:
            raise SystemExit(f"--meta: {need} missing (give the GSQ-RCO build's first shard, 00001-of-00005)")
    extra = [
        ("general.name", V_STR, f"DeepSeek-V4.1-Flash-1214 Official {'FP8' if trunk == 'fp8' else trunk.upper()} trunk + FP4 experts".encode()),
        ("general.quantized_by", V_STR, b"Strata tools/ds4/official_to_gguf.py (repack of the official checkpoint)"),
        ("general.alignment", V_U32, ALIGN),
        ("strata.repack.tool_version", V_STR, TOOL_VERSION.encode()),
        ("strata.repack.source", V_STR, src_desc.encode()),
        ("strata.repack.trunk", V_STR, trunk.encode()),
        ("strata.repack.experts", V_STR, b"mxfp4-lossless"),
        ("strata.repack.engram", V_STR, b"official-shards"),
    ]
    head = [x for x in kv if x[0] == "general.architecture"]
    rest = [x for x in kv if x[0] != "general.architecture"]
    return head + extra + rest


def check_config(src_dir: Path | None, meta_kv) -> None:
    """The official config.json against the --meta geometry (the same model, or stop)."""
    if src_dir is None or not (Path(src_dir) / "config.json").is_file():
        return
    cfg = json.loads((Path(src_dir) / "config.json").read_text(encoding="utf-8"))
    tc = cfg.get("text_config", cfg)
    pairs = [("num_hidden_layers", "deepseek41.block_count"), ("hidden_size", "deepseek41.embedding_length"),
             ("n_routed_experts", "deepseek41.expert_count"), ("num_experts_per_tok", "deepseek41.expert_used_count"),
             ("moe_intermediate_size", "deepseek41.expert_feed_forward_length")]
    for ck, gk in pairs:
        a, b = tc.get(ck), kv_get(meta_kv, gk)
        if a is not None and b is not None and int(a) != int(b):
            raise SystemExit(f"config.json {ck}={a} but --meta {gk}={b}: not the same model")
    q = cfg.get("quantization_config") or {}
    if q and (q.get("quant_method") != "fp8" or list(q.get("weight_block_size") or []) != [32, 32] or
              q.get("scale_fmt") != "ue8m0"):
        raise SystemExit(f"config.json quantization_config {q}: this tool takes fp8 with 32x32 ue8m0 blocks")


# ---------------------------------------------------------------------------------------------------- writing
CHUNK = 64 << 20


def _check_fp8_codes(codes: np.ndarray, where: str) -> None:
    # E4M3 NaN codes (0x7f / 0xff): the engine's fast decode maps codes to FP16 by shifting bits and does not keep NaN
    if np.any((codes & 0x7F) == 0x7F):
        raise SystemExit(f"{where}: an E4M3 NaN code in the weights")


def _check_scales(scales: np.ndarray, where: str) -> None:
    if np.any(scales == 0xFF):
        raise SystemExit(f"{where}: a ue8m0 NaN scale (0xff)")


def _expert_blocks(src: Source, w: str, s: str, n: int, k: int) -> bytes:
    codes = np.frombuffer(src.read(w), np.uint8).reshape(n, k // 2)
    scales = np.frombuffer(src.read(s), np.uint8).reshape(n, k // 32)
    _check_scales(scales, s)
    return fp4_rows_to_mxfp4(codes, scales).tobytes()


def write_tensor(f, data_start: int, t: OutTensor, src: Source, stats: dict, pool: ThreadPoolExecutor | None = None) -> None:
    f.seek(data_start + t.off)
    if t.kind == "copy":
        name = t.sources[0]
        n = src.where[name].nbytes(name)
        if n != t.nbytes:
            raise SystemExit(f"{name}: {n} bytes, the plan says {t.nbytes}")
        for a in range(0, n, CHUNK):
            f.write(src.read(name, a, min(CHUNK, n - a)))
        stats["copy"] += n
        return
    if t.kind == "experts":
        n, k = t.info["n"], t.info["k"]
        # (numpy drops the GIL in the nibble shuffles: a pool of threads converts the next experts while one writes;
        #  results are written in expert order, at most 2 x workers matrices - ~13 MB each - held at once)
        if pool is None:
            for w, s in t.sources:
                f.write(_expert_blocks(src, w, s, n, k))
        else:
            step = max(1, pool._max_workers * 2)             # noqa: SLF001 - the pool's own size
            for a in range(0, len(t.sources), step):
                futs = [pool.submit(_expert_blocks, src, w, s, n, k) for w, s in t.sources[a:a + step]]
                for fu in futs:
                    f.write(fu.result())
        stats["experts"] += t.nbytes
        return
    if t.kind == "fp8":
        n, k, trunk = t.info["n"], t.info["k"], t.info["trunk"]
        w, s = t.sources
        scales = np.frombuffer(src.read(s), np.uint8).reshape((n + 31) // 32, (k + 31) // 32)
        _check_scales(scales, s)
        rows = max(32, (CHUNK // max(1, k)) // 32 * 32)
        for r0 in range(0, n, rows):
            nr = min(rows, n - r0)
            codes = np.frombuffer(src.read(w, r0 * k, nr * k), np.uint8).reshape(nr, k)
            _check_fp8_codes(codes, w)
            if trunk == "fp8":
                f.write(fp8_rows_to_mxfp8(codes, scales, r0).tobytes())
            elif trunk == "bf16":
                f.write(f32_to_bf16(fp8_values(codes, scales, r0)).tobytes())
            else:
                f.write(f32_to_q8_0(fp8_values(codes, scales, r0)).tobytes())
        stats["trunk"] += t.nbytes
        return
    raise AssertionError(t.kind)


def repack(src: Source, meta_path: Path, out: Path, trunk: str = "fp8", src_dir: Path | None = None,
           progress=print, threads: int = 0) -> dict:
    meta_kv, meta_tensors, _ = read_gguf(meta_path)
    if meta_tensors:
        progress(f"note: --meta has {len(meta_tensors)} tensors; only its metadata is used")
    check_config(src_dir, meta_kv)
    plan = layout(build_plan(src, trunk), src)
    kv = out_kv(meta_kv, "deepseek-ai/DeepSeek-V4.1-Flash-1214", trunk)
    hdr = header_bytes(kv, plan)
    data_start = (len(hdr) + ALIGN - 1) // ALIGN * ALIGN
    total = data_start + (plan[-1].off + plan[-1].nbytes if plan else 0)
    part = out.with_name(out.name + ".part")
    stats = {"copy": 0, "experts": 0, "trunk": 0, "tensors": len(plan), "bytes": total}
    t0 = time.time()
    with open(part, "wb") as f:
        f.write(hdr)
        f.write(b"\0" * (data_start - len(hdr)))
        f.truncate(total)
        by_shard: dict[int, list[OutTensor]] = {}
        for t in plan:                                        # (plan is in source order already; grouped for the log)
            names = [x for pair in t.sources for x in (pair if isinstance(pair, tuple) else (pair,))]
            by_shard.setdefault(min(src.pos(x) for x in names)[0], []).append(t)
        done_b = 0
        workers = threads if threads > 0 else min(8, os.cpu_count() or 1)
        pool = ThreadPoolExecutor(workers) if workers > 1 else None
        for si in sorted(by_shard):
            for t in by_shard[si]:
                write_tensor(f, data_start, t, src, stats, pool)
                done_b += t.nbytes
            src.shards[si].close()
            el = max(1e-6, time.time() - t0)
            progress(f"  shard {src.shards[si].path.name}: {done_b / 2**30:7.1f} / {total / 2**30:.1f} GiB "
                     f"({done_b / el / 1e6:.0f} MB/s)")
        if pool is not None:
            pool.shutdown()
        f.flush()
        os.fsync(f.fileno())
    src.close()
    os.replace(part, out)
    stats["seconds"] = round(time.time() - t0, 1)
    return stats


# ---------------------------------------------------------------------------------------------------- verify
def verify(src: Source, out: Path, trunk: str = "fp8", samples: int = 64, everything: bool = False, seed: int = 1214,
           progress=print) -> dict:
    """Dequantise tensors from the official bytes and from the GGUF bytes (decoders of their own) and compare bit patterns;
    copied tensors byte for byte.  Raises SystemExit on the first difference."""
    plan = {t.name: t for t in build_plan(src, trunk)}
    _kv, tensors, data_start = read_gguf(out)
    size = out.stat().st_size
    have = {t["name"]: t for t in tensors}
    missing = sorted(set(plan) - set(have))
    extra = sorted(set(have) - set(plan))
    if missing or extra:
        raise SystemExit(f"verify: tensor set differs (missing {missing[:5]}, extra {extra[:5]})")
    for name, p in plan.items():
        g = have[name]
        if g["type"] != p.gtype or [int(d) for d in g["dims"]] != p.dims:
            raise SystemExit(f"verify: {name} is type {g['type']} dims {g['dims']}, expected {p.gtype} {p.dims}")
        if data_start + g["off"] + p.nbytes > size:
            raise SystemExit(f"verify: {name} lies past the end of {out.name} (truncated?)")
    rng = random.Random(seed)
    checked = {"copy": 0, "fp8": 0, "experts": 0, "values": 0}
    lossy = trunk == "q8_0"
    worst = 0.0
    with open(out, "rb") as f:
        def gbytes(name: str, start: int, length: int) -> bytes:
            f.seek(data_start + have[name]["off"] + start)
            return _read_exact(f, length)

        names = sorted(plan)
        for name in names:
            p = plan[name]
            if p.kind == "copy":
                sname = p.sources[0]
                n = p.nbytes
                spans = [(0, n)] if (everything or n <= (256 << 20)) else [(0, 1 << 20), (n // 2, 1 << 20), (n - (1 << 20), 1 << 20)]
                for a, ln in spans:
                    if src.read(sname, a, ln) != gbytes(name, a, ln):
                        raise SystemExit(f"verify: {name} differs from {sname} at bytes {a}..{a + ln}")
                checked["copy"] += 1
            elif p.kind == "fp8":
                n, k = p.info["n"], p.info["k"]
                w, s = p.sources
                scales = np.frombuffer(src.read(s), np.uint8).reshape((n + 31) // 32, (k + 31) // 32)
                row_sets = [range(0, n)] if (everything or n * k <= (64 << 20)) else [range(0, 64), range(n - 64, n)]
                for rr in row_sets:
                    r0, nr = rr.start, len(rr)
                    ref = fp8_values(np.frombuffer(src.read(w, r0 * k, nr * k), np.uint8).reshape(nr, k), scales, r0)
                    if p.gtype == T_MXFP8:
                        rb = k // 32 * 33
                        got = decode_mxfp8(np.frombuffer(gbytes(name, r0 * rb, nr * rb), np.uint8), k)
                    elif p.gtype == T_BF16:
                        got = (np.frombuffer(gbytes(name, r0 * k * 2, nr * k * 2), np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(nr, k)
                    else:
                        rb = k // 32 * 34
                        b = np.frombuffer(gbytes(name, r0 * rb, nr * rb), np.uint8).reshape(nr, k // 32, 34)
                        d = b[:, :, 0:2].copy().view(np.float16).astype(np.float32)
                        got = (d * b[:, :, 2:].view(np.int8).astype(np.float32)).reshape(nr, k)
                    if lossy:
                        den = float(np.abs(ref).max()) or 1.0
                        worst = max(worst, float(np.abs(got - ref).max()) / den)
                    elif not np.array_equal(ref.view(np.uint32), got.view(np.uint32)):
                        bad = int(np.argmax(ref.view(np.uint32) != got.view(np.uint32)))
                        raise SystemExit(f"verify: {name} value {bad} differs from the official FP8 ({w})")
                    checked["values"] += ref.size
                checked["fp8"] += 1
        expert_jobs = []
        for name in names:
            p = plan[name]
            if p.kind == "experts":
                ids = range(p.info["n_exp"]) if everything else []
                expert_jobs += [(name, e) for e in ids]
        if not everything:
            ex_names = [nm for nm in names if plan[nm].kind == "experts"]
            for _ in range(samples if ex_names else 0):
                nm = rng.choice(ex_names)
                expert_jobs.append((nm, rng.randrange(plan[nm].info["n_exp"])))
        for name, e in expert_jobs:
            p = plan[name]
            n, k = p.info["n"], p.info["k"]
            w, s = p.sources[e]
            ref = decode_fp4_official(np.frombuffer(src.read(w), np.uint8).reshape(n, k // 2),
                                      np.frombuffer(src.read(s), np.uint8).reshape(n, k // 32))
            mb = n * (k // 32) * 17
            got = decode_mxfp4(np.frombuffer(gbytes(name, e * mb, mb), np.uint8), k)
            if not np.array_equal(ref.view(np.uint32), got.view(np.uint32)):
                raise SystemExit(f"verify: {name} expert {e} differs from the official FP4 ({w})")
            checked["experts"] += 1
            checked["values"] += ref.size
    if lossy:
        checked["q8_0_worst_rel_err"] = worst
    progress(f"verify: OK - {checked['copy']} copied tensors, {checked['fp8']} trunk matrices, {checked['experts']} expert "
             f"matrices, {checked['values']:,} values bit-identical" + (" (trunk q8_0: lossy, compared to tolerance)" if lossy else ""))
    return checked


# ---------------------------------------------------------------------------------------------------- CLI
def plan_summary(plan: list[OutTensor]) -> dict:
    gib = lambda b: round(b / 2**30, 3)                     # noqa: E731
    by = {"experts": 0, "trunk": 0, "copy": 0}
    for t in plan:
        by["experts" if t.kind == "experts" else "trunk" if t.kind == "fp8" else "copy"] += t.nbytes
    return {"tensors": len(plan), "experts_gib": gib(by["experts"]), "fp8_trunk_gib": gib(by["trunk"]),
            "copied_gib": gib(by["copy"]), "total_gib": gib(sum(by.values()))}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Repack the official DeepSeek-V4.1-Flash-1214 FP8/FP4 checkpoint into one GGUF for strata-dsv41.")
    ap.add_argument("--src", required=True, help="folder of the official model-000NN-of-00048.safetensors shards")
    ap.add_argument("--meta", required=True, help="a GSQ-RCO build's first shard (…-00001-of-00005.gguf: tokenizer + Engram metadata)")
    ap.add_argument("--out", required=True, help="the GGUF to write (written as <out>.part, renamed when complete)")
    ap.add_argument("--trunk", choices=("fp8", "bf16", "q8_0"), default="fp8",
                    help="fp8 (default): lossless MXFP8 rows; bf16: lossless, twice the bytes; q8_0: lossy fallback")
    ap.add_argument("--verify", action="store_true", help="after writing, check sample tensors bit for bit")
    ap.add_argument("--verify-only", action="store_true", help="check an existing --out, write nothing")
    ap.add_argument("--verify-all", action="store_true", help="check every tensor (reads the whole output again)")
    ap.add_argument("--verify-samples", type=int, default=64, help="expert matrices checked (default 64)")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and sizes, write nothing")
    ap.add_argument("--threads", type=int, default=0, help="expert conversion threads (default: min(8, CPUs))")
    a = ap.parse_args(argv)
    src_dir, out = Path(a.src), Path(a.out)
    src = Source.open_dir(src_dir)
    if a.dry_run:
        plan = layout(build_plan(src, a.trunk), src)
        print(json.dumps(plan_summary(plan), indent=2))
        return 0
    if not a.verify_only:
        if out.exists():
            raise SystemExit(f"{out} exists: delete it first, or use --verify-only")
        free = _free_bytes(out.parent)
        need = sum(t.nbytes for t in build_plan(src, a.trunk)) + (64 << 20)
        if free is not None and free < need:
            raise SystemExit(f"not enough free space in {out.parent}: {need / 2**30:.1f} GiB needed, {free / 2**30:.1f} GiB free")
        print(f"official_to_gguf: {src_dir} -> {out} (trunk {a.trunk})")
        stats = repack(src, Path(a.meta), out, a.trunk, src_dir, threads=a.threads)
        print(f"wrote {stats['bytes'] / 2**30:.2f} GiB ({stats['tensors']} tensors) in {stats['seconds']:.0f} s")
        src = Source.open_dir(src_dir)
    if a.verify or a.verify_only or a.verify_all:
        verify(src, out, a.trunk, a.verify_samples, a.verify_all)
    src.close()
    return 0


def _free_bytes(p: Path) -> int | None:
    try:
        import shutil
        return shutil.disk_usage(p if p.exists() else p.parent).free
    except OSError:
        return None


if __name__ == "__main__":
    sys.exit(main())
