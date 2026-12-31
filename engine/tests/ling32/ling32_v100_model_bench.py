#!/usr/bin/env python3
"""ling32_v100_model_bench.py - end-to-end timing of the real Ling-3.2-Air model: prefill and decode, with and without the expanded-form
MLA prefill, and how the prefill GPU time splits by section (so the share of MLA attention is measured, not guessed).

    python -I ling32_v100_model_bench.py STRATA_LING32_EXE MODEL.strata WORKDIR [options]

options:
    --lens 2048,8192,16384   prompt lengths (tokens)
    --reps 2                 timed prefills per length and leg (the summary takes the median)
    --gen 32                 greedy decode steps after each prompt (the stop ids are disabled, so every job decodes all of them)
    --tokens FILE            real token ids (comma or whitespace separated, e.g. from terminal/tools/ling32_tokenizer.py), tiled to each
                             length; default: deterministic pseudo-random ids (fine for timing, but the expert routing differs from text)
    --alt NAME=EXE           one more expanded leg run with another build of strata-ling32 (repeatable), e.g. --alt exp2=build-ling32-exp2/...
    --legs absorbed,expanded the legs to run (default both)
    --extra "ARGS"           extra strata-ling32 arguments for every leg (for example "--chunk 1024")

Legs (each one model load per pass):
    absorbed   the runner's default on sm_70: the scalar latent-attention kernel for prefill (what the model does on a V100 today)
    expanded   --mla-prefill expanded: every prefill chunk takes the expanded-form MLA (mla_exp_prefill, the sm_70 fragment kernel)
    <alt>      --mla-prefill expanded with the --alt build

Each leg runs two passes: a timing pass (no --profile: prefill seconds, decode tok/s) and a profile pass (--profile, no decode: GPU ms per
section of each prefill).  Every job writes its last-position logits (STRATA_L32_DUMP_LAST), which the summary compares:
    - repeats of one leg must be bit-identical (the run is deterministic), and the profile pass must match the timing pass;
    - expanded against absorbed is not bit-identical by design (a different summation order): the summary gives max |dlogit|, whether
      the argmax agrees, and how many generated ids agree.
A leg also fails if a log shows NaN / Inf, or if an expanded leg's log lacks the sm_70 fragment-kernel line (the expanded form did not run).

Writes WORKDIR/summary.md and WORKDIR/summary.json.  Exit code 0 = every leg ran, no NaN, repeats bit-identical.
"""
import array
import json
import math
import os
import random
import re
import statistics
import subprocess
import sys

FRAG_LINE = "sm_70 expanded-MLA attention: fragment kernel"
PROF_HEAD = re.compile(r"^\[(\S+): prefill of (\d+) tokens\]$")
PROF_LINE = re.compile(r"^  (.+?)\s+([0-9.]+) ms\s+([0-9.]+) %\s+([0-9.]+) ms / token$")
PROF_TOT = re.compile(r"^profile: (\d+) forward calls, (\d+) tokens, ([0-9.]+) ms GPU")


def parse_args(argv):
    if len(argv) < 3:
        print(__doc__)
        sys.exit(2)
    a = {"exe": argv[0], "model": argv[1], "work": argv[2], "lens": [2048, 8192, 16384], "reps": 2, "gen": 32, "tokens": None,
         "alts": [], "legs": ["absorbed", "expanded"], "extra": []}
    i = 3
    while i < len(argv):
        k = argv[i]
        v = argv[i + 1] if i + 1 < len(argv) else None
        if v is None:
            sys.exit("missing value for " + k)
        if k == "--lens":
            a["lens"] = [int(x) for x in v.split(",") if x]
        elif k == "--reps":
            a["reps"] = max(1, int(v))
        elif k == "--gen":
            a["gen"] = max(0, int(v))
        elif k == "--tokens":
            a["tokens"] = v
        elif k == "--alt":
            name, exe = v.split("=", 1)
            a["alts"].append((name, exe))
        elif k == "--legs":
            a["legs"] = [x for x in v.split(",") if x]
        elif k == "--extra":
            a["extra"] = v.split()
        else:
            sys.exit("unknown option " + k)
        i += 2
    return a


def make_ids(n, base):
    if base:
        out = []
        while len(out) < n:
            out.extend(base)
        return out[:n]
    rnd = random.Random(20270101 + n)
    return [rnd.randrange(1000, 100000) for _ in range(n)]


def write_jobs(path, a, base, gen, reps):
    with open(path, "w") as f:
        warm = make_ids(1024, base)   # first job of every pass: allocations, probes and caches settle before the timed jobs
        f.write(json.dumps({"id": "warm", "prompt_ids": warm, "gen": min(gen, 4)}) + "\n")
        for n in a["lens"]:
            ids = make_ids(n, base)
            for r in range(1, reps + 1):
                f.write(json.dumps({"id": "p%d_r%d" % (n, r), "prompt_ids": ids, "gen": gen}) + "\n")


def run_pass(a, leg, exe, flags, jobs, profile):
    name = leg + ("-prof" if profile else "-time")
    out = os.path.join(a["work"], name)
    os.makedirs(out, exist_ok=True)
    ctx = max(a["lens"]) + a["gen"] + 256
    ctx = (ctx + 1023) // 1024 * 1024
    cmd = [exe, "--model", a["model"], "--jobs", jobs, "--fast-jobs", "--out", out, "--ctx", str(ctx), "--stop", "999999"] + flags + a["extra"]
    if profile:
        cmd.append("--profile")
    env = dict(os.environ)
    env["STRATA_L32_DUMP_LAST"] = "1"
    for k in ("STRATA_L32_MLA_EXPANDED", "STRATA_L32_MLA_FRAG", "STRATA_L32_MLA_WARPS70", "STRATA_L32_MLA_SPLITX"):
        env.pop(k, None)
    print("[%s] %s" % (name, " ".join(cmd)), flush=True)
    p = subprocess.run(cmd, capture_output=True, text=True, errors="replace", env=env)
    log = p.stdout + p.stderr
    with open(os.path.join(a["work"], name + ".log"), "w", encoding="utf-8") as f:
        f.write(log)
    return out, log, p.returncode


def parse_profile(log):
    prof, cur = {}, None
    for line in log.splitlines():
        m = PROF_HEAD.match(line)
        if m:
            cur = {"tokens": int(m.group(2)), "total_ms": None, "sections": {}}
            prof[m.group(1)] = cur
            continue
        if cur is None:
            continue
        m = PROF_TOT.match(line)
        if m:
            cur["total_ms"] = float(m.group(3))
            continue
        m = PROF_LINE.match(line)
        if m:
            cur["sections"][m.group(1).strip()] = float(m.group(2))
        elif line and not line.startswith(" "):
            cur = None
    return prof


def read_f32(path):
    if not os.path.exists(path):
        return None
    v = array.array("f")
    with open(path, "rb") as f:
        v.frombytes(f.read())
    return v


def argmax(v):
    best, bi = -math.inf, 0
    for i, x in enumerate(v):
        if x > best:
            best, bi = x, i
    return bi


def logits_diff(x, y):
    if x is None or y is None or len(x) != len(y):
        return None
    if x.tobytes() == y.tobytes():
        return {"identical": True, "max_abs": 0.0, "argmax_same": True}
    d = max(abs(p - q) for p, q in zip(x, y))
    return {"identical": False, "max_abs": d, "argmax_same": argmax(x) == argmax(y)}


def load_gen(out, jid):
    p = os.path.join(out, jid + ".gen.json")
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def main():
    a = parse_args(sys.argv[1:])
    os.makedirs(a["work"], exist_ok=True)
    base = None
    if a["tokens"]:
        with open(a["tokens"]) as f:
            base = [int(x) for x in re.split(r"[\s,]+", f.read()) if x]
    legs = []
    for leg in a["legs"]:
        if leg == "absorbed":
            legs.append(("absorbed", a["exe"], []))
        elif leg == "expanded":
            legs.append(("expanded", a["exe"], ["--mla-prefill", "expanded"]))
        else:
            sys.exit("unknown leg " + leg)
    for name, exe in a["alts"]:
        legs.append((name, exe, ["--mla-prefill", "expanded"]))

    jobs_t = os.path.join(a["work"], "jobs-time.jsonl")
    jobs_p = os.path.join(a["work"], "jobs-prof.jsonl")
    write_jobs(jobs_t, a, base, a["gen"], a["reps"])
    write_jobs(jobs_p, a, base, 0, 1)

    ok = True
    res = {"lens": a["lens"], "reps": a["reps"], "gen": a["gen"], "tokens": "file" if base else "pseudo-random", "legs": {}}
    for leg, exe, flags in legs:
        r = {"errors": []}
        out_t, log_t, rc_t = run_pass(a, leg, exe, flags, jobs_t, False)
        out_p, log_p, rc_p = run_pass(a, leg, exe, flags, jobs_p, True)
        if rc_t != 0:
            r["errors"].append("timing pass exit %d" % rc_t)
        if rc_p != 0:
            r["errors"].append("profile pass exit %d" % rc_p)
        if "NaN/Inf IN LOGITS" in log_t or "NaN/Inf IN LOGITS" in log_p:   # the fast-jobs line of a job whose logits went non-finite
            r["errors"].append("NaN / Inf in the logits")
        frag = FRAG_LINE in log_t
        r["fragment_kernel"] = frag
        if flags and not frag:
            r["errors"].append("the sm_70 fragment-kernel line is missing: the expanded form did not run")
        if not flags and frag:
            r["errors"].append("the expanded form ran in the absorbed leg")
        prof = parse_profile(log_p)
        r["per_len"] = {}
        for n in a["lens"]:
            e = {"prefill_s": [], "decode_tok_s": [], "median_step_ms": [], "repeats_identical": True}
            first = None
            for k in range(1, a["reps"] + 1):
                jid = "p%d_r%d" % (n, k)
                g = load_gen(out_t, jid)
                if g is None:
                    r["errors"].append("no result for " + jid)
                    continue
                e["prefill_s"].append(g["prefill_s"])
                e["decode_tok_s"].append(g["decode_tok_s"])
                e["median_step_ms"].append(g["median_step_ms"])
                lg = read_f32(os.path.join(out_t, jid + ".last.f32"))
                if first is None:
                    first = lg
                    e["gen_ids"] = g.get("gen_ids", [])
                elif lg is None or first is None or lg.tobytes() != first.tobytes():
                    e["repeats_identical"] = False
                    r["errors"].append("p%d: repeat %d differs from repeat 1" % (n, k))
            pl = read_f32(os.path.join(out_p, "p%d_r1.last.f32" % n))
            e["profile_pass_identical"] = pl is not None and first is not None and pl.tobytes() == first.tobytes()
            if not e["profile_pass_identical"]:
                r["errors"].append("p%d: the profile pass's logits differ from the timing pass's" % n)
            if e["prefill_s"]:
                e["prefill_s_med"] = statistics.median(e["prefill_s"])
                e["prefill_tok_s"] = n / e["prefill_s_med"]
                e["decode_tok_s_med"] = statistics.median(e["decode_tok_s"])
            e["profile"] = prof.get("p%d_r1" % n)
            e["logits"] = first
            r["per_len"][n] = e
        if r["errors"]:
            ok = False
        res["legs"][leg] = r

    # cross-leg comparisons against the absorbed leg
    ref = res["legs"].get("absorbed")
    for leg, r in res["legs"].items():
        if leg == "absorbed" or ref is None:
            continue
        for n, e in r["per_len"].items():
            re_ = ref["per_len"].get(n)
            if re_ is None:
                continue
            e["vs_absorbed"] = logits_diff(e.get("logits"), re_.get("logits"))
            ga, gb = e.get("gen_ids", []), re_.get("gen_ids", [])
            same = 0
            for x, y in zip(ga, gb):
                if x != y:
                    break
                same += 1
            e["gen_ids_common_prefix"] = same
            if e.get("prefill_s_med") and re_.get("prefill_s_med"):
                e["prefill_speedup"] = re_["prefill_s_med"] / e["prefill_s_med"]

    # summary
    L = []
    L.append("# Ling-3.2-Air end-to-end timing (sm_70)")
    L.append("")
    L.append("Prompt ids: %s; %d timed prefills per length (median), %d decode steps." % (res["tokens"], a["reps"], a["gen"]))
    L.append("")
    L.append("## Prefill and decode")
    L.append("")
    L.append("| Leg | Tokens | Prefill s | Prefill tok/s | vs absorbed | Decode tok/s | Repeats identical |")
    L.append("| --- | ---: | ---: | ---: | ---: | ---: | --- |")
    for leg, r in res["legs"].items():
        for n in a["lens"]:
            e = r["per_len"].get(n, {})
            if "prefill_s_med" not in e:
                L.append("| %s | %d | - | - | - | - | - |" % (leg, n))
                continue
            sp = e.get("prefill_speedup")
            L.append("| %s | %d | %.2f | %.0f | %s | %.2f | %s |" % (leg, n, e["prefill_s_med"], e["prefill_tok_s"], "%.2fx" % sp if sp else "",
                                                                      e["decode_tok_s_med"], "yes" if e["repeats_identical"] else "**no**"))
    L.append("")
    L.append("## Prefill GPU time by section (profile pass)")
    for leg, r in res["legs"].items():
        for n in a["lens"]:
            pr = (r["per_len"].get(n) or {}).get("profile")
            if not pr or not pr["sections"]:
                continue
            tot = sum(pr["sections"].values())
            L.append("")
            L.append("**%s, %d tokens** (%.0f ms GPU in sections)" % (leg, n, tot))
            L.append("")
            L.append("| Section | ms | % |")
            L.append("| --- | ---: | ---: |")
            for sec, ms in sorted(pr["sections"].items(), key=lambda kv: -kv[1]):
                if ms > 0:
                    L.append("| %s | %.1f | %.1f |" % (sec, ms, 100.0 * ms / tot if tot else 0.0))
    L.append("")
    L.append("## Outputs against the absorbed leg (last prompt position)")
    L.append("")
    L.append("| Leg | Tokens | Bit-identical | max abs dlogit | Argmax same | Generated ids in common |")
    L.append("| --- | ---: | --- | ---: | --- | ---: |")
    for leg, r in res["legs"].items():
        if leg == "absorbed":
            continue
        for n in a["lens"]:
            e = r["per_len"].get(n, {})
            d = e.get("vs_absorbed")
            if not d:
                continue
            L.append("| %s | %d | %s | %.3e | %s | %d of %d |" % (leg, n, "yes" if d["identical"] else "no", d["max_abs"], "yes" if d["argmax_same"] else "**no**",
                                                                 e.get("gen_ids_common_prefix", 0), len(e.get("gen_ids", []))))
    L.append("")
    L.append("## Checks")
    L.append("")
    for leg, r in res["legs"].items():
        L.append("- %s: %s" % (leg, "ok" if not r["errors"] else "; ".join(r["errors"])))
    L.append("")
    L.append("**%s**" % ("PASS" if ok else "FAIL"))
    with open(os.path.join(a["work"], "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    for r in res["legs"].values():
        for e in r["per_len"].values():
            e.pop("logits", None)
    with open(os.path.join(a["work"], "summary.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print("\n".join(L))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
