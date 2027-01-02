#!/usr/bin/env python3
"""Tests of tools/ds4/official_to_gguf.py (the official DeepSeek-V4.1-Flash-1214 FP8/FP4 checkpoint -> one GGUF).

Synthetic: a tiny official-style checkpoint (2 layers, 4 experts, hidden 64, the real tensor names and dtypes, random
bytes, two shards, one expert split across them) and a tiny --meta GGUF; the repack's output parsed back and checked
against decoders written here independently of the tool, --verify passing on it and failing on a flipped byte.

Real bytes (tools/ds4/fixtures, 16 KB, fetched with HTTP Range requests from the public files on 2027-01-02):
  official_mtp0_e0_w1_row0.fp4 / .ue8m0   deepseek-ai/DeepSeek-V4.1-Flash-1214 model-00044-of-00048.safetensors,
                                          mtp.0.ffn.experts.0.w1.weight row 0 (2560 B) and .scale row 0 (160 B)
  dspark_mtp0_e0_gate_row0.mxfp4          ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF
                                          dspark-DeepSeek-V4.1-Flash-1214-MXFP4.gguf, blk.0.ffn_gate_exps.weight expert 0
                                          row 0 (2720 B): the same expert as ggml MXFP4 - the repack must give these bytes
  official_l0_wkv_row0.e4m3 / blockrow0.ue8m0   model-00003-of-00048.safetensors layers.0.attn.wkv.weight row 0 (5120 B)
                                          and .scale row 0 (160 B: the 32x32 blocks of rows 0..31)
  gsq_iq2xxs_l0_attn_kv_row0.q8_0         GSQ-RCO-IQ2_XXS-00002-of-00005.gguf blk.0.attn_kv.weight row 0 (Q8_0, 5440 B):
                                          an independent rounding of the same weights - checks the FP8 scale meaning
                                          (2^(e-127), 32x32 blocks) to within Q8_0's error

Run: python -I -m pytest tools/ds4/test_official_to_gguf.py   (or python -I tools/ds4/test_official_to_gguf.py)
"""
from __future__ import annotations

import importlib.util
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("official_to_gguf", HERE / "official_to_gguf.py")
o2g = importlib.util.module_from_spec(_spec)
sys.modules["official_to_gguf"] = o2g
_spec.loader.exec_module(o2g)
FIX = HERE / "fixtures"


# ---------------------------------------------------------------------------------------------------- helpers
def write_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
    hdr, blobs, off = {}, [], 0
    for name, (dt, shape, data) in tensors.items():
        hdr[name] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + len(data)]}
        blobs.append(data)
        off += len(data)
    hdr["__metadata__"] = {"format": "pt"}
    hb = json.dumps(hdr).encode()
    hb += b" " * ((8 - len(hb) % 8) % 8)
    path.write_bytes(struct.pack("<Q", len(hb)) + hb + b"".join(blobs))


def write_meta_gguf(path: Path, layers: int, experts: int, hidden: int, ff: int) -> None:
    S, U32 = o2g.V_STR, o2g.V_U32
    kv = [("general.architecture", S, b"deepseek41"), ("general.name", S, b"meta test"),
          ("general.file_type", U32, 19), ("split.count", o2g.V_U16, 5),
          ("deepseek41.block_count", U32, layers), ("deepseek41.embedding_length", U32, hidden),
          ("deepseek41.expert_count", U32, experts), ("deepseek41.expert_used_count", U32, 2),
          ("deepseek41.expert_feed_forward_length", U32, ff),
          ("deepseek41.engram.token_map", o2g.V_ARR, (o2g.V_I32, [0, 1, 2, 3])),
          ("tokenizer.ggml.tokens", o2g.V_ARR, (S, ["<｜begin▁of▁sentence｜>".encode(), b"a", b"b"])),
          ("tokenizer.chat_template", S, b"{{ x }}")]
    path.write_bytes(o2g.header_bytes(kv, []))


def rand_fp8(rng, n, k):
    codes = rng.integers(0, 256, (n, k), dtype=np.uint8)
    codes[(codes & 0x7F) == 0x7F] &= 0xFE                    # no NaN codes
    scales = rng.integers(127 - 20, 127 + 5, ((n + 31) // 32, (k + 31) // 32), dtype=np.uint8)
    return codes, scales


def ref_e4m3(c: int) -> float:
    e, m = (c >> 3) & 15, c & 7
    v = m * 2.0 ** -9 if e == 0 else (1 + m / 8) * 2.0 ** (e - 7)
    return -v if c & 0x80 else v


E2M1_REF = [0, 0.5, 1, 1.5, 2, 3, 4, 6]


def ref_fp4(c: int) -> float:
    return (-1 if c & 8 else 1) * E2M1_REF[c & 7]


def ref_mxfp4_block(scale: int, codes16: bytes) -> bytes:
    """ggml MXFP4 block from an official 32-value block, value by value (slow, independent of the tool's vector code)."""
    vals = []
    for b in codes16:
        vals += [b & 15, b >> 4]
    return bytes([scale] + [vals[j] | (vals[j + 16] << 4) for j in range(16)])


class SynthModel:
    """A small official-style checkpoint: names, dtypes and shapes as the real one, random contents."""

    def __init__(self, root: Path, layers=2, experts=4, hidden=64, ff=64, vocab=96, seed=5):
        rng = np.random.default_rng(seed)
        self.root, self.L, self.E, self.D, self.F = root, layers, experts, hidden, ff
        bf = lambda *s: ("BF16", list(s), rng.integers(0, 65536, s, dtype=np.uint16).tobytes())   # noqa: E731
        f32 = lambda *s: ("F32", list(s), rng.standard_normal(s).astype(np.float32).tobytes())    # noqa: E731
        self.fp8 = {}
        t: dict[str, tuple] = {}

        def fp8(name, n, k):
            c, s = rand_fp8(rng, n, k)
            self.fp8[name] = (c, s)
            t[name + ".weight"] = ("F8_E4M3", [n, k], c.tobytes())
            t[name + ".scale"] = ("F8_E8M0", list(s.shape), s.tobytes())

        t["embed.weight"] = bf(vocab, hidden)
        t["head.weight"] = bf(vocab, hidden)
        t["norm.weight"] = bf(hidden)
        t["vision.norm.weight"] = bf(32)                 # skipped (mmproj companion)
        t["aligner.w1.weight"] = bf(hidden, 32)
        t["image_newline"] = bf(hidden)
        t["mtp.0.attn_norm.weight"] = bf(hidden)        # skipped (DSpark companion)
        self.experts = {}
        for il in range(layers):
            p = f"layers.{il}."
            for nm in ("attn_norm.weight", "ffn_norm.weight", "attn.q_norm.weight", "attn.kv_norm.weight"):
                t[p + nm] = bf(hidden)
            t[p + "attn.attn_sink"] = f32(8)
            fp8(p + "attn.wq_a", 32, hidden)
            fp8(p + "attn.wq_b", 64, 32)
            fp8(p + "attn.wkv", 32, hidden)
            fp8(p + "attn.wo_a", 64, 32)
            fp8(p + "attn.wo_b", hidden, 64)
            for hc in ("hc_attn_fn", "hc_ffn_fn"):
                t[p + hc] = f32(24, 4 * hidden)
            for hc in ("hc_attn_base", "hc_ffn_base"):
                t[p + hc] = f32(24)
            for hc in ("hc_attn_scale", "hc_ffn_scale"):
                t[p + hc] = f32(3)
            t[p + "ffn.gate.weight"] = bf(experts, hidden)
            t[p + "ffn.gate.bias"] = f32(experts)
            t[p + "ffn.gate.bias_vl"] = f32(experts)
            fp8(p + "ffn.shared_experts.w1", ff, hidden)
            fp8(p + "ffn.shared_experts.w3", ff, hidden)
            fp8(p + "ffn.shared_experts.w2", hidden, ff)
            if il == 1:                                   # a compressor / indexer / engram layer
                t[p + "attn.compressor.wkv.weight"] = bf(32, hidden)
                t[p + "attn.compressor.wgate.weight"] = bf(32, hidden)
                t[p + "attn.compressor.norm.weight"] = bf(32)
                fp8(p + "attn.indexer.wq_b", 64, 32)
                t[p + "attn.indexer.wk.weight"] = bf(32, 32)
                t[p + "attn.indexer.k_norm.weight"] = bf(32)
                t[p + "attn.indexer.weights_proj.weight"] = bf(8, hidden)
                t[p + "engram.q_weight"] = bf(4, hidden)
                t[p + "engram.k_weight"] = bf(4, hidden)
                fp8(p + "engram.wkv", 5 * hidden, 64)
                t[p + "engram.embed.weight"] = ("F8_E4M3", [64, 32], rng.integers(0, 120, (64, 32), dtype=np.uint8).tobytes())
                t[p + "engram.embed.scale"] = ("F8_E8M0", [64, 1], rng.integers(100, 120, (64, 1), dtype=np.uint8).tobytes())
            for e in range(experts):
                for role, (n, k) in (("w1", (ff, hidden)), ("w3", (ff, hidden)), ("w2", (hidden, ff))):
                    codes = rng.integers(0, 256, (n, k // 2), dtype=np.uint8)
                    sc = rng.integers(110, 135, (n, k // 32), dtype=np.uint8)
                    self.experts[(il, e, role)] = (codes, sc)
                    t[f"{p}ffn.experts.{e}.{role}.weight"] = ("I8", [n, k // 2], codes.tobytes())
                    t[f"{p}ffn.experts.{e}.{role}.scale"] = ("F8_E8M0", [n, k // 32], sc.tobytes())
        names = list(t)
        cut = names.index("layers.1.ffn.experts.2.w3.weight")   # layer 1's experts (and the .scale of e2 w3) span two shards
        self.src = root / "src"
        self.src.mkdir()
        write_safetensors(self.src / "model-00001-of-00002.safetensors", {k: t[k] for k in names[:cut]})
        write_safetensors(self.src / "model-00002-of-00002.safetensors", {k: t[k] for k in names[cut:]})
        (self.src / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {
            k: ("model-00001-of-00002.safetensors" if i < cut else "model-00002-of-00002.safetensors") for i, k in enumerate(names)}}))
        (self.src / "config.json").write_text(json.dumps({
            "quantization_config": {"quant_method": "fp8", "weight_block_size": [32, 32], "scale_fmt": "ue8m0", "expert_dtype": "fp4"},
            "text_config": {"num_hidden_layers": layers, "hidden_size": hidden, "n_routed_experts": experts,
                            "num_experts_per_tok": 2, "moe_intermediate_size": ff}}))
        self.tensors = t
        self.meta = root / "meta.gguf"
        write_meta_gguf(self.meta, layers, experts, hidden, ff)


def gguf_tensor(path: Path, name: str):
    kv, tensors, ds = o2g.read_gguf(path)
    t = next(x for x in tensors if x["name"] == name)
    nb = o2g.tensor_bytes(t["type"], t["dims"])
    with open(path, "rb") as f:
        f.seek(ds + t["off"])
        return t, f.read(nb)


# ---------------------------------------------------------------------------------------------------- tests
class RealBytes(unittest.TestCase):
    def test_official_expert_row_repacks_to_dspark_mxfp4_bytes(self):
        codes = np.frombuffer((FIX / "official_mtp0_e0_w1_row0.fp4").read_bytes(), np.uint8).reshape(1, 2560)
        sc = np.frombuffer((FIX / "official_mtp0_e0_w1_row0.ue8m0").read_bytes(), np.uint8).reshape(1, 160)
        want = (FIX / "dspark_mtp0_e0_gate_row0.mxfp4").read_bytes()
        self.assertEqual(o2g.fp4_rows_to_mxfp4(codes, sc).tobytes(), want)
        # and the two decoders agree on it value for value
        a = o2g.decode_fp4_official(codes, sc)
        b = o2g.decode_mxfp4(np.frombuffer(want, np.uint8), 5120)
        self.assertTrue(np.array_equal(a.view(np.uint32), b.view(np.uint32)))

    def test_official_fp8_row_matches_an_independent_q8_0_rounding(self):
        codes = np.frombuffer((FIX / "official_l0_wkv_row0.e4m3").read_bytes(), np.uint8).reshape(1, 5120)
        sc = np.frombuffer((FIX / "official_l0_wkv_blockrow0.ue8m0").read_bytes(), np.uint8).reshape(1, 160)
        self.assertFalse(np.any((codes & 0x7F) == 0x7F))
        vals = o2g.fp8_values(codes, sc, 0)[0].astype(np.float64)
        q = np.frombuffer((FIX / "gsq_iq2xxs_l0_attn_kv_row0.q8_0").read_bytes(), np.uint8).reshape(160, 34)
        d = q[:, :2].copy().view(np.float16).astype(np.float64)
        g = (d * q[:, 2:].view(np.int8).astype(np.float64)).reshape(-1)
        cos = float(vals @ g / np.sqrt((vals @ vals) * (g @ g)))
        self.assertGreater(cos, 0.9999)                           # a wrong scale bias (x2) or block shape would not be
        self.assertAlmostEqual(float(np.abs(g).sum() / np.abs(vals).sum()), 1.0, delta=0.01)
        # MXFP8 rows keep the values exactly
        mx = o2g.fp8_rows_to_mxfp8(codes, sc, 0)
        self.assertTrue(np.array_equal(o2g.decode_mxfp8(mx, 5120).view(np.uint32), o2g.fp8_values(codes, sc, 0).view(np.uint32)))


class Numerics(unittest.TestCase):
    def test_e4m3_table_is_exact(self):
        for c in range(256):
            if (c & 0x7F) == 0x7F:
                self.assertTrue(np.isnan(o2g.E4M3[c]))
            else:
                self.assertEqual(float(o2g.E4M3[c]), ref_e4m3(c))

    def test_fp4_to_mxfp4_matches_the_value_by_value_reference(self):
        rng = np.random.default_rng(1)
        codes = rng.integers(0, 256, (5, 64), dtype=np.uint8)
        sc = rng.integers(0, 255, (5, 4), dtype=np.uint8)
        got = o2g.fp4_rows_to_mxfp4(codes, sc)
        for r in range(5):
            for b in range(4):
                self.assertEqual(got[r, b].tobytes(), ref_mxfp4_block(int(sc[r, b]), codes[r, b * 16:(b + 1) * 16].tobytes()))

    def test_fp4_decoders_value_order(self):
        codes = np.array([[0x21] + [0] * 15], np.uint8)          # value 0 = code 1 (0.5), value 1 = code 2 (1.0)
        sc = np.array([[127]], np.uint8)
        v = o2g.decode_fp4_official(codes, sc)[0]
        self.assertEqual((float(v[0]), float(v[1]), float(v[2])), (0.5, 1.0, 0.0))
        m = o2g.decode_mxfp4(o2g.fp4_rows_to_mxfp4(codes, sc), 32)[0]
        self.assertTrue(np.array_equal(v, m))

    def test_bf16_trunk_is_exact(self):
        rng = np.random.default_rng(2)
        codes, sc = rand_fp8(rng, 64, 96)
        v = o2g.fp8_values(codes, sc, 0)
        back = (o2g.f32_to_bf16(v).astype(np.uint32) << 16).view(np.float32)
        self.assertTrue(np.array_equal(back.view(np.uint32), v.view(np.uint32)))

    def test_ue8m0(self):
        e = np.array([0, 1, 127, 128, 254, 255], np.uint8)
        s = o2g.ue8m0(e)
        self.assertEqual(float(s[0]), 2.0 ** -127)
        self.assertEqual(float(s[1]), 2.0 ** -126)
        self.assertEqual(float(s[2]), 1.0)
        self.assertEqual(float(s[3]), 2.0)
        self.assertEqual(float(s[4]), 2.0 ** 127)
        self.assertTrue(np.isnan(s[5]))


class Repack(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.m = SynthModel(Path(cls.tmp.name))
        cls.out = Path(cls.tmp.name) / "out.gguf"
        src = o2g.Source.open_dir(cls.m.src)
        cls.stats = o2g.repack(src, cls.m.meta, cls.out, "fp8", cls.m.src, progress=lambda *_: None)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_no_part_left_and_size(self):
        self.assertTrue(self.out.is_file())
        self.assertFalse(self.out.with_name(self.out.name + ".part").exists())
        self.assertEqual(self.out.stat().st_size, self.stats["bytes"])

    def test_metadata(self):
        kv, tensors, _ = o2g.read_gguf(self.out)
        keys = [k for k, _, _ in kv]
        self.assertEqual(keys[0], "general.architecture")
        self.assertEqual(o2g.kv_get(kv, "general.architecture"), "deepseek41")
        self.assertIn("Official", o2g.kv_get(kv, "general.name"))
        self.assertNotIn("split.count", keys)
        self.assertNotIn("general.file_type", keys)
        self.assertEqual(o2g.kv_get(kv, "deepseek41.engram.token_map"), (o2g.V_I32, [0, 1, 2, 3]))
        toks = o2g.kv_get(kv, "tokenizer.ggml.tokens")
        self.assertEqual(toks[1][0], "<｜begin▁of▁sentence｜>".encode())
        self.assertEqual(o2g.kv_get(kv, "strata.repack.trunk"), "fp8")

    def test_tensor_set(self):
        _, tensors, _ = o2g.read_gguf(self.out)
        names = {t["name"] for t in tensors}
        for want in ("token_embd.weight", "output.weight", "output_norm.weight", "blk.0.attn_q_a.weight",
                     "blk.0.attn_output_a.weight", "blk.1.indexer.attn_q_b.weight", "blk.1.engram_kv.weight",
                     "blk.1.engram_q.weight", "blk.1.engram_k.weight", "blk.0.ffn_gate_exps.weight",
                     "blk.1.ffn_down_exps.weight", "blk.0.exp_probs_b_vl.bias", "blk.0.hc_ffn_scale.weight",
                     "blk.1.attn_compressor_gate.weight", "blk.1.indexer.proj.weight"):
            self.assertIn(want, names)
        for gone in names:
            self.assertFalse(gone.startswith(("v.", "mtp", "vision", "aligner")), gone)
            self.assertNotIn("engram_embd", gone)
        self.assertEqual(len(names), len(tensors))

    def test_types_and_dims(self):
        t, _ = gguf_tensor(self.out, "blk.0.attn_wkv.weight".replace("attn_wkv", "attn_kv"))
        self.assertEqual((t["type"], t["dims"]), (o2g.T_MXFP8, [64, 32]))
        t, _ = gguf_tensor(self.out, "blk.0.ffn_down_exps.weight")
        self.assertEqual((t["type"], t["dims"]), (o2g.T_MXFP4, [64, 64, 4]))
        t, _ = gguf_tensor(self.out, "token_embd.weight")
        self.assertEqual((t["type"], t["dims"]), (o2g.T_BF16, [64, 96]))
        t, _ = gguf_tensor(self.out, "blk.0.attn_sinks.weight")
        self.assertEqual((t["type"], t["dims"]), (o2g.T_F32, [8]))
        _, tensors, _ = o2g.read_gguf(self.out)
        self.assertTrue(all(x["off"] % o2g.ALIGN == 0 for x in tensors))

    def test_fp8_rows_bytes(self):
        for off_name, g_name in (("layers.0.attn.wq_b", "blk.0.attn_q_b.weight"), ("layers.1.engram.wkv", "blk.1.engram_kv.weight"),
                                 ("layers.1.ffn.shared_experts.w2", "blk.1.ffn_down_shexp.weight")):
            codes, sc = self.m.fp8[off_name]
            n, k = codes.shape
            _, data = gguf_tensor(self.out, g_name)
            blocks = np.frombuffer(data, np.uint8).reshape(n, k // 32, 33)
            for r in range(n):
                for b in range(k // 32):
                    self.assertEqual(int(blocks[r, b, 0]), int(sc[r // 32, b]))
                    self.assertEqual(blocks[r, b, 1:].tobytes(), codes[r, b * 32:(b + 1) * 32].tobytes())

    def test_expert_bytes_across_shards(self):
        n, k = self.m.F, self.m.D
        _, data = gguf_tensor(self.out, "blk.1.ffn_up_exps.weight")     # e2's weight and scale are in different shards
        mb = n * (k // 32) * 17
        for e in range(self.m.E):
            codes, sc = self.m.experts[(1, e, "w3")]
            blk = np.frombuffer(data[e * mb:(e + 1) * mb], np.uint8).reshape(n, k // 32, 17)
            for r in (0, n - 1):
                for b in range(k // 32):
                    self.assertEqual(blk[r, b].tobytes(), ref_mxfp4_block(int(sc[r, b]), codes[r, b * 16:(b + 1) * 16].tobytes()))

    def test_copies_byte_for_byte(self):
        for off_name, g_name in (("embed.weight", "token_embd.weight"), ("layers.1.hc_attn_fn", "blk.1.hc_attn_fn.weight"),
                                 ("layers.0.ffn.gate.bias", "blk.0.exp_probs_b.bias")):
            _, data = gguf_tensor(self.out, g_name)
            self.assertEqual(data, self.m.tensors[off_name][2])

    def test_verify_passes_then_catches_a_flipped_byte(self):
        src = o2g.Source.open_dir(self.m.src)
        got = o2g.verify(src, self.out, "fp8", samples=8, everything=True, progress=lambda *_: None)
        self.assertGreater(got["experts"], 0)
        src.close()
        bad = Path(self.tmp.name) / "bad.gguf"
        bad.write_bytes(self.out.read_bytes())
        t, _ = gguf_tensor(bad, "blk.0.ffn_gate_exps.weight")
        _, _, ds = o2g.read_gguf(bad)
        with open(bad, "r+b") as f:
            f.seek(ds + t["off"] + 17 * 3 + 5)
            b = f.read(1)
            f.seek(-1, 1)
            f.write(bytes([b[0] ^ 0x10]))
        src = o2g.Source.open_dir(self.m.src)
        with self.assertRaises(SystemExit):
            o2g.verify(src, bad, "fp8", samples=8, everything=True, progress=lambda *_: None)
        src.close()

    def test_control_gguf_reader_reads_the_output(self):
        # the Control's header reader (terminal/tools/gguf_reader.py: whole-file checks) knows type 200 and its byte count
        spec = importlib.util.spec_from_file_location("gguf_reader", HERE.parents[1] / "terminal" / "tools" / "gguf_reader.py")
        gr = importlib.util.module_from_spec(spec)
        sys.modules.setdefault("gguf_reader", gr)   # (its dataclasses look their module up)
        spec.loader.exec_module(gr)
        g = gr.GGUFFile(self.out)
        t = next(x for x in g.tensors if x.name == "blk.0.attn_kv.weight")
        self.assertEqual(t.expected_bytes(), 32 * (64 // 32) * 33)
        end = max(x.offset + (x.expected_bytes() or 0) for x in g.tensors)
        self.assertLessEqual(g.data_start + end, self.out.stat().st_size)

    def test_cli_dry_run_and_verify_only(self):
        self.assertEqual(o2g.main(["--src", str(self.m.src), "--meta", str(self.m.meta), "--out", str(self.out), "--dry-run"]), 0)
        self.assertEqual(o2g.main(["--src", str(self.m.src), "--meta", str(self.m.meta), "--out", str(self.out),
                                   "--verify-only", "--verify-samples", "4"]), 0)
        with self.assertRaises(SystemExit):   # refuses to overwrite
            o2g.main(["--src", str(self.m.src), "--meta", str(self.m.meta), "--out", str(self.out)])

    def test_bf16_trunk_option_is_exact(self):
        out = Path(self.tmp.name) / "bf16.gguf"
        o2g.repack(o2g.Source.open_dir(self.m.src), self.m.meta, out, "bf16", self.m.src, progress=lambda *_: None)
        codes, sc = self.m.fp8["layers.0.attn.wo_b"]
        t, data = gguf_tensor(out, "blk.0.attn_output_b.weight")
        self.assertEqual(t["type"], o2g.T_BF16)
        got = (np.frombuffer(data, np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(codes.shape)
        self.assertTrue(np.array_equal(got.view(np.uint32), o2g.fp8_values(codes, sc, 0).view(np.uint32)))
        src = o2g.Source.open_dir(self.m.src)
        o2g.verify(src, out, "bf16", samples=4, everything=True, progress=lambda *_: None)
        src.close()


class Refusals(unittest.TestCase):
    def test_unknown_tensor_stops_the_plan(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            write_safetensors(p / "model-00001-of-00001.safetensors",
                              {"layers.0.attn.something_new.weight": ("BF16", [4], b"\0" * 8),
                               "embed.weight": ("BF16", [2, 2], b"\0" * 8)})
            src = o2g.Source.open_dir(p)
            with self.assertRaises(SystemExit):
                o2g.build_plan(src)
            src.close()

    def test_nan_code_refused(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            c = np.zeros((32, 32), np.uint8)
            c[3, 4] = 0x7F
            write_safetensors(p / "model-00001-of-00001.safetensors",
                              {"layers.0.attn.wkv.weight": ("F8_E4M3", [32, 32], c.tobytes()),
                               "layers.0.attn.wkv.scale": ("F8_E8M0", [1, 1], bytes([120]))})
            write_meta_gguf(p / "meta.gguf", 1, 1, 32, 32)
            with self.assertRaises(SystemExit):
                o2g.repack(o2g.Source.open_dir(p), p / "meta.gguf", p / "o.gguf", "fp8", None, progress=lambda *_: None)

    def test_incomplete_download_refused(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            write_safetensors(p / "model-00001-of-00001.safetensors", {"embed.weight": ("BF16", [2, 2], b"\0" * 8)})
            (p / "model-00001-of-00001.safetensors.part").write_bytes(b"")
            with self.assertRaises(SystemExit):
                o2g.Source.open_dir(p)


if __name__ == "__main__":
    unittest.main()
