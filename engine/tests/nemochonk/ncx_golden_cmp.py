"""A/B of two `ncx golden` output folders (BM v100-bigmodels, docs/v100-bigmodels/nemochonk.md).

    python -I ncx_golden_cmp.py --make-prompts prompts.json        # write the A/B prompt set (token ids, no tokenizer needed)
    python -I ncx_golden_cmp.py BASE_DIR NEW_DIR [--json out.json] # compare: byte identity, top-1 agreement, truncated KL

`ncx golden` writes <id>.bin per prompt: int32 count, then per position float LSE, 64 int32 ids, 64 float logits, 64 float teacher logits.
A switch that claims bit identity must give byte-identical files. An FP16 tensor-core path (BM-V5a / BM-V5b) is judged by the top-1 agreement
with the base run and the KL of the new distribution from the base one over the base run's top-64 (a lower bound on the full KL).
Exit code: 0 identical, 1 different (the report says by how much), 2 usage / missing files.
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from pathlib import Path

ROW = struct.Struct("<f64i64f64f")


def make_prompts(path: Path) -> None:
    # the synthetic scheme of engine/tests/nemochonk/test_ncx_prefill.py, six lengths across one to several prefill chunks
    base = [1, 3] + [1000 + (i * 137) % 17011 for i in range(8190)]
    lens = {"p84": 84, "p655": 655, "p1403": 1403, "p2397": 2397, "p4096": 4096, "p6000": 6000}
    rows = []
    for k, (name, n) in enumerate(lens.items()):
        ids = base[:2] + base[2 + 97 * k: 2 + 97 * k + n - 2]
        rows.append({"id": name, "ids": ids})
    path.write_text(json.dumps(rows))
    print(f"wrote {path} ({len(rows)} prompts, {sum(len(r['ids']) for r in rows)} tokens)")


def read(path: Path):
    data = path.read_bytes()
    n = struct.unpack_from("<i", data)[0]
    if len(data) != 4 + ROW.size * n:
        raise ValueError(f"{path}: size {len(data)} does not match {n} rows")
    return data, [ROW.unpack_from(data, 4 + i * ROW.size) for i in range(n)]


def compare(a_dir: Path, b_dir: Path) -> dict:
    files = sorted(p.name for p in a_dir.glob("*.bin"))
    if not files:
        raise FileNotFoundError(f"no .bin files in {a_dir}")
    tot = {"files": 0, "identical_files": 0, "positions": 0, "top1_agree": 0, "kl_sum": 0.0, "kl_max": 0.0}
    per = {}
    for name in files:
        pb = b_dir / name
        if not pb.exists():
            raise FileNotFoundError(f"{pb} missing")
        da, ra = read(a_dir / name)
        db, rb = read(pb)
        tot["files"] += 1
        same = da == db
        tot["identical_files"] += same
        n = min(len(ra), len(rb))
        agree, kl_sum, kl_max = 0, 0.0, 0.0
        for i in range(n):
            la, ida, sa = ra[i][0], ra[i][1:65], ra[i][65:129]
            lb, idb, sb = rb[i][0], rb[i][1:65], rb[i][65:129]
            agree += ida[max(range(64), key=lambda j: sa[j])] == idb[max(range(64), key=lambda j: sb[j])]
            qmap = {idb[j]: sb[j] - lb for j in range(64)}
            floor = min(sb) - lb
            kl = 0.0
            for j in range(64):
                lp = sa[j] - la
                kl += math.exp(lp) * (lp - qmap.get(ida[j], floor))
            kl_sum += kl
            kl_max = max(kl_max, kl)
        per[name] = {"identical": same, "positions": n, "top1_agree": agree / max(n, 1), "kl_mean": kl_sum / max(n, 1), "kl_max": kl_max}
        tot["positions"] += n
        tot["top1_agree"] += agree
        tot["kl_sum"] += kl_sum
        tot["kl_max"] = max(tot["kl_max"], kl_max)
    tot["top1_agree_pct"] = 100.0 * tot["top1_agree"] / max(tot["positions"], 1)
    tot["kl_mean"] = tot["kl_sum"] / max(tot["positions"], 1)
    return {"total": tot, "files": per}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="*")
    ap.add_argument("--make-prompts", type=Path)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args(argv)
    if a.make_prompts:
        make_prompts(a.make_prompts)
        return 0
    if len(a.dirs) != 2:
        ap.print_usage()
        return 2
    try:
        res = compare(Path(a.dirs[0]), Path(a.dirs[1]))
    except (OSError, ValueError) as e:
        print(f"error: {e}")
        return 2
    t = res["total"]
    for name, r in res["files"].items():
        print(f"  {name:14s} {'IDENTICAL' if r['identical'] else 'differs  '} pos={r['positions']:5d} top1={100 * r['top1_agree']:7.3f}% "
              f"KL mean={r['kl_mean']:.3e} max={r['kl_max']:.3e}")
    ident = t["identical_files"] == t["files"]
    print(f"{'BYTE-IDENTICAL' if ident else 'DIFFERENT'}: {t['identical_files']}/{t['files']} files identical, {t['positions']} positions, "
          f"top-1 agreement {t['top1_agree_pct']:.3f}%, KL mean {t['kl_mean']:.3e} max {t['kl_max']:.3e}")
    if a.json:
        a.json.write_text(json.dumps(res, indent=1))
    return 0 if ident else 1


if __name__ == "__main__":
    sys.exit(main())
