#!/usr/bin/env python3
"""Token ids for strata-dsv41's `--ids` mode, and text back from its output (the V100 Run B checks, docs/v100-bigmodels/ds-official.md).

    python -I tools/ds4/ds41_tokens.py encode --gguf MODEL.gguf --text "The capital of France is" [--bos]   -> 0,671,...
    python -I tools/ds4/ds41_tokens.py encode --gguf MODEL.gguf --file prompt.txt --bos --max 4096
    python -I tools/ds4/ds41_tokens.py decode --gguf MODEL.gguf --ids 671,6102,...   (or --ids-file out.txt)

The tokenizer is the GGUF's own (terminal/tools/strata_tokenizer.py reads only its header); BOS is id 0.
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("strata_tokenizer", HERE.parents[1] / "terminal" / "tools" / "strata_tokenizer.py")
st = importlib.util.module_from_spec(_spec)
sys.modules["strata_tokenizer"] = st
_spec.loader.exec_module(st)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("encode")
    e.add_argument("--gguf", required=True)
    e.add_argument("--text")
    e.add_argument("--file")
    e.add_argument("--bos", action="store_true", help="start with id 0 (<｜begin▁of▁sentence｜>)")
    e.add_argument("--max", type=int, default=0, help="keep at most this many ids (the first ones)")
    d = sub.add_parser("decode")
    d.add_argument("--gguf", required=True)
    d.add_argument("--ids")
    d.add_argument("--ids-file")
    a = ap.parse_args(argv)
    tk = st.Tokenizer.from_gguf(a.gguf)
    if a.cmd == "encode":
        text = a.text if a.text is not None else Path(a.file).read_text(encoding="utf-8")
        ids = ([0] if a.bos else []) + tk.encode(text)
        if a.max > 0:
            ids = ids[:a.max]
        print(",".join(str(i) for i in ids))
        return 0
    raw = a.ids if a.ids is not None else Path(a.ids_file).read_text(encoding="utf-8")
    ids = [int(x) for x in raw.replace("\n", ",").split(",") if x.strip()]
    sys.stdout.reconfigure(encoding="utf-8")
    print(tk.decode(ids))
    return 0


if __name__ == "__main__":
    sys.exit(main())
