#!/usr/bin/env python3
"""Strata Fox releases: the fork's full release on ONE Windows x64 PC, with upstream's own release tools (tools/packaging/release).

What a Fox release is (tools/fork/fork.json):
  * upstream's app version and tag with the fork suffix: app 0.2.48, tag v0.2.48-Fox (a second fork build of the same upstream release: engine_revision 2 ->
    v0.2.48-Fox.2);
  * engines and Control one version part above upstream's (0.1.100 -> 0.1.100.1), so the updater prefers them over upstream's equal numbers;
  * rebuilt here: the Windows installer (NSIS setup.exe + .sig), the Windows Control zip, and every Windows CUDA engine family that has a build script in the
    tree (strata-engine, q4-lite, ling32, nemochonk, glimmer, dsv41, hy4), each for cuda12 and cuda13;
  * carried from upstream's release of the same version, by url and hash: every other engine package (Linux, Mac, AMD, Intel, aarch64, and Inkling).
    Upstream's feed key stays trusted for them (tools/fork/fork_keys.py);
  * opt-in (BM-P1): `plan --with-inkling` rebuilds the Windows CUDA Inkling packages too (tools/packaging/inkling/build_windows.py, cuda12 and cuda13) instead of
    carrying upstream's; the plan records it (fox_with_inkling) and build / assemble follow the plan.  Without the flag nothing changes;
  * not in a Fox release: the AppImage, the dmg, the Mac app and the Linux / Mac Control (this PC cannot build them; those users keep upstream's Strata).
  * signed with the fork's own feed key and app updater key.

Steps (run from the repository root; every step but prepare needs --key-dir, the folder fork_keys.py made):

  python -I tools/fork/release_fox.py prepare                    # bump versions + docs/data/release.json, commit "release: <tag>" (then PR it into main)
  python -I tools/fork/release_fox.py doctor  --key-dir K        # every tool, toolkit, key and the tree: what is missing
  python -I tools/fork/release_fox.py plan    --key-dir K        # release worktree, source gate, upstream's feeds, the release plan
  python -I tools/fork/release_fox.py build   --key-dir K        # engines, Control, installer (hours; resumable, --only / --force)
  python -I tools/fork/release_fox.py assemble --key-dir K       # sign, feeds, sums; check_release, key checks, asset lists, release body
  python -I tools/fork/release_fox.py publish --key-dir K        # tag + DRAFT release + upload + verify (gh)
  python -I tools/fork/release_fox.py publish --key-dir K --flip # after you reviewed the draft: make it public and "latest"

The work folder (--work, default ../strata-fox-release/<tag>) holds the release worktree, the builds, the logs (logs/<step>.log) and the upload folder.
Every step writes logs/<step>.log and a done/<step>.ok marker; a step that is done is skipped (--force <step> runs it again).
Standard library only.  Nothing here reads a private key except through feed_tool (assemble_release.py) and `tauri signer sign`.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
FORK = json.loads((REPO / "tools" / "fork" / "fork.json").read_text(encoding="utf-8"))
RELEASE_JSON = "docs/data/release.json"
CMAKE = "engine/CMakeLists.txt"
CMAKE_RE = re.compile(r"^(\s*project\(\s*strata\s+VERSION\s+)([0-9]+(?:\.[0-9]+)*)", re.M)
VARIANTS = ("cuda12", "cuda13")
CUDA_RELEASE = {"cuda12": "12.9", "cuda13": "13.0"}
#: family -> (feed archive prefix, how it is built).  Inkling has no Windows build script in the tree: it is carried.
FAMILIES = {
    "engine": "strata-engine",
    "q4-lite": "strata-q4-lite",
    "ling32": "strata-ling32",
    "nemochonk": "strata-nemochonk",
    "glimmer": "strata-glimmer",
    "dsv41": "strata-dsv41",
    "hy4": "strata-hy4",
}
#: families rebuilt only when the plan asks for them (`plan --with-inkling`): without the flag they stay carried from upstream, as before
OPT_FAMILIES = {
    "inkling": "strata-inkling",
}


def families(plan: dict | None = None) -> dict:
    """The families this release rebuilds: FAMILIES, plus the opt-in ones the plan names (fox_with_inkling)."""
    fams = dict(FAMILIES)
    if plan and plan.get("fox_with_inkling"):
        fams["inkling"] = OPT_FAMILIES["inkling"]
    return fams


HARNESS_REPO = "https://github.com/deepseek-ai/deepseek-harness.git"
UA = {"User-Agent": "strata-fox-release"}


# ------------------------------------------------------------------------------------------------ small helpers
def die(msg: str):
    print("\nSTOP: " + msg, flush=True)
    sys.exit(1)


def git(*args, cwd=REPO, check=True) -> str:
    r = subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, text=True)
    if check and r.returncode:
        die("git %s: %s" % (" ".join(args), (r.stderr or r.stdout).strip()[:400]))
    return r.stdout.strip()


def read(rel: str, root: Path = REPO) -> str:
    with open(root / rel, encoding="utf-8", newline="") as f:
        return f.read()


def write(rel: str, text: str, root: Path = REPO):
    with open(root / rel, "w", encoding="utf-8", newline="") as f:
        f.write(text)


def manifest(root: Path = REPO) -> dict:
    return json.loads(read(RELEASE_JSON, root))


def cmake_version(root: Path = REPO) -> str:
    m = CMAKE_RE.search(read(CMAKE, root))
    if not m:
        die("no `project(strata VERSION` line in %s" % CMAKE)
    return m.group(2)


def tag_suffix() -> str:
    rev = str(FORK.get("engine_revision", "1"))
    return FORK["tag_suffix"] + ("" if rev == "1" else "." + rev)


def fetch(url: str, dest: Path | None = None, optional: bool = False):
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
            data = r.read()
    except urllib.error.HTTPError as e:
        if optional and e.code == 404:
            return None
        die("download %s: HTTP %s" % (url, e.code))
    except OSError as e:
        die("download %s: %s" % (url, e))
    if dest:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    return data


class Work:
    """The work folder of one release."""

    def __init__(self, a):
        m = manifest()
        self.tag = m["tag"]
        self.root = Path(a.work).resolve() if a.work else (REPO.parent / "strata-fox-release" / self.tag).resolve()
        self.key_dir = Path(a.key_dir).resolve() if getattr(a, "key_dir", None) else None
        for d in ("logs", "done"):
            (self.root / d).mkdir(parents=True, exist_ok=True)
        self.src = self.root / "src"                  # the release worktree (git worktree, detached at the release commit)
        self.plan = self.root / "plan.json"
        self.force = set(getattr(a, "force", None) or [])

    def done(self, step: str) -> bool:
        return (self.root / "done" / (step + ".ok")).exists() and step not in self.force and "all" not in self.force

    def mark(self, step: str):
        (self.root / "done" / (step + ".ok")).write_text(datetime.datetime.now().isoformat() + "\n", encoding="utf-8")

    def log(self, step: str) -> Path:
        return self.root / "logs" / (step + ".log")

    def plan_data(self) -> dict:
        if not self.plan.exists():
            die("no release plan yet: run `release_fox.py plan --key-dir ...` first")
        return json.loads(self.plan.read_text(encoding="utf-8"))


def run(cmd, log: Path, cwd: Path, env: dict | None = None, shell_line: str | None = None):
    """Run a command with its output going to the log file (and a short tail on failure)."""
    shown = shell_line or subprocess.list2cmdline([str(c) for c in cmd])
    print("  + %s" % shown[:300], flush=True)
    with open(log, "a", encoding="utf-8", errors="replace") as lf:
        lf.write("\n\n===== %s\n+ %s\n" % (datetime.datetime.now().isoformat(), shown))
        lf.flush()
        if shell_line:
            p = subprocess.run(shell_line, cwd=cwd, env=env, stdout=lf, stderr=subprocess.STDOUT, shell=True)
        else:
            p = subprocess.run([str(c) for c in cmd], cwd=cwd, env=env, stdout=lf, stderr=subprocess.STDOUT)
    if p.returncode:
        tail = log.read_text(encoding="utf-8", errors="replace").splitlines()[-25:]
        die("exit %d: %s\n--- last lines of %s:\n%s" % (p.returncode, shown[:200], log, "\n".join(tail)))


def which(*names) -> str | None:
    for n in names:
        p = shutil.which(n)
        if p:
            return p
    return None


def vcvars() -> str | None:
    for ed in ("BuildTools", "Community", "Professional", "Enterprise"):
        for base in (os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"), os.environ.get("ProgramFiles", r"C:\Program Files")):
            p = Path(base) / "Microsoft Visual Studio" / "2022" / ed / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
            if p.exists():
                return str(p)
    return None


def cuda_root(variant: str) -> Path | None:
    rel = CUDA_RELEASE[variant]
    env = os.environ.get("CUDA_PATH_V" + rel.replace(".", "_"))
    cands = [Path(env)] if env else []
    cands.append(Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "NVIDIA GPU Computing Toolkit" / "CUDA" / ("v" + rel))
    for c in cands:
        if (c / "bin" / "nvcc.exe").exists():
            return c
    return None


def nvcc_release(root: Path) -> str:
    r = subprocess.run([str(root / "bin" / "nvcc.exe"), "--version"], capture_output=True, text=True)
    m = re.search(r"release (\d+\.\d+)", r.stdout)
    return m.group(1) if m else "?"


def cuda_env(variant: str) -> dict:
    root = cuda_root(variant)
    if root is None:
        die("CUDA %s is not installed (needed for the %s packages): install it side by side with the other toolkit" % (CUDA_RELEASE[variant], variant))
    env = dict(os.environ)
    env["CUDA_PATH"] = str(root)
    env["CUDA_PATH_V" + CUDA_RELEASE[variant].replace(".", "_")] = str(root)
    env["CUDACXX"] = str(root / "bin" / "nvcc.exe")
    env["PATH"] = str(root / "bin") + os.pathsep + env.get("PATH", "")
    return env


def single_package(out: Path, version: str, variant: str) -> Path:
    want = "%s-windows-x86_64-cuda-%s" % (version, variant)
    found = [p for p in out.iterdir() if p.is_dir() and p.name == want] if out.exists() else []
    if len(found) != 1:
        die("expected one package folder %s in %s, found %s" % (want, out, [p.name for p in out.iterdir()] if out.exists() else "nothing"))
    return found[0]


# ------------------------------------------------------------------------------------------------ prepare
def planned_assets(m: dict, version: str) -> list[str]:
    app = m["product_version"]
    names = ["SHA256SUMS.txt", "install-manifest.txt", "install.ps1", "install.sh", "latest.json",
             "strata-feed.json", "strata-feed.json.sig", "strata-feed-linux-aarch64.json", "strata-feed-linux-aarch64.json.sig",
             "Strata-%s-windows-x64-setup.exe" % app, "Strata-%s-windows-x64-setup.exe.sig" % app,
             "strata-control-%s-windows-x86_64.zip" % version]
    for prefix in FAMILIES.values():
        for v in VARIANTS:
            names.append("%s-%s-windows-x86_64-cuda-%s.tar.gz" % (prefix, version, v))
    return sorted(names)


def cmd_prepare(a):
    if git("status", "--porcelain", "--untracked-files=no"):
        die("the tree has uncommitted changes: commit or stash them first")
    m = manifest()
    suffix = tag_suffix()
    cur = cmake_version()
    if m.get("tag_suffix") == suffix and m["tag"] == "v%s%s" % (m["product_version"], suffix):
        print("already prepared: %s, engines and Control %s" % (m["tag"], cur))
        return 0
    if m["tag"] != "v" + m["product_version"] or len(cur.split(".")) != 3 or cur != m["engine_version"]:
        die("docs/data/release.json / %s are not an upstream release (tag %s, product %s, engine %s, CMake %s): merge upstream main first" % (
            CMAKE, m["tag"], m["product_version"], m["engine_version"], cur))
    new = "%s.%s" % (cur, FORK.get("engine_revision", "1"))
    tag = "v%s%s" % (m["product_version"], suffix)
    text = read(CMAKE)
    write(CMAKE, CMAKE_RE.sub(lambda mm: mm.group(1) + new, text, count=1))
    app = m["product_version"]
    m.update({"tag": tag, "tag_suffix": suffix, "published": datetime.date.today().isoformat(), "control_version": new, "engine_version": new,
              "engines_from": tag, "assets": planned_assets(m, new),
              "held_installers": ["Strata-%s-linux-x86_64.AppImage" % app, "Strata-%s-macos-arm64.dmg" % app]})
    raw = read(RELEASE_JSON)
    write(RELEASE_JSON, json.dumps(m, indent=1, ensure_ascii=False) + ("\r\n" if "\r\n" in raw else "\n"))
    for mode in ("--write", "--check"):
        r = subprocess.run([sys.executable, "-I", "tools/release_manifest.py", mode], cwd=REPO, capture_output=True, text=True)
        print(r.stdout.strip())
        if r.returncode:
            die("tools/release_manifest.py %s failed (the version bump is left in the tree for you to look at; `git checkout -- .` undoes it)" % mode)
    git("add", "-u")
    git("commit", "-q", "-m", "release: %s (engines and Control %s)\n\nFork release of upstream v%s: tools/fork/release_fox.py prepare." % (tag, new, app))
    print("committed %s: release %s, app %s, engines and Control %s" % (git("rev-parse", "--short=12", "HEAD"), tag, app, new))
    print("Next: push this branch, merge it into main (the release commit must be main's HEAD), then run `doctor` on main.")
    return 0


# ------------------------------------------------------------------------------------------------ doctor
def cmd_doctor(a) -> int:
    rows = []

    def row(ok, what, detail=""):
        rows.append((ok, what, detail))

    m = manifest()
    row(m["tag"].endswith(tag_suffix()) and m.get("tag_suffix") == tag_suffix(), "release prepared (docs/data/release.json)", m["tag"])
    row(cmake_version() == m["engine_version"], "engine/CMakeLists.txt version = release.json engine_version", cmake_version())
    row(not git("status", "--porcelain", "--untracked-files=no"), "no uncommitted changes to tracked files")
    git("fetch", "-q", "origin", check=False)
    head, main = git("rev-parse", "HEAD"), git("rev-parse", "origin/main", check=False)
    row(head == main, "HEAD is origin/main (the release commit is main's head)", "HEAD %s, origin/main %s" % (head[:12], main[:12]))
    for script, args in (("tools/fork/apply_identity.py", ["--check"]), ("tools/fork/fork_keys.py", ["--key-dir", str(a.key_dir), "--check"])):
        r = subprocess.run([sys.executable, "-I", script, *args], cwd=REPO, capture_output=True, text=True)
        row(r.returncode == 0, script, (r.stdout.strip().splitlines() or ["?"])[-1])
    kd = Path(a.key_dir)
    row((kd / "feed" / "feed-key.json").exists(), "feed key (secret) present", str(kd / "feed"))
    row((kd / "tauri" / "strata-fox-updater.key").exists(), "app updater key (secret) present", str(kd / "tauri"))
    vc = vcvars()
    row(bool(vc), "Visual Studio 2022 vcvars64.bat", vc or "install VS 2022 Build Tools with the C++ workload")
    if vc:
        r = subprocess.run('call "%s" >nul && where cmake && where ninja' % vc, shell=True, capture_output=True, text=True)
        row(r.returncode == 0, "cmake + ninja inside the VS environment", (r.stdout.strip().splitlines() or ["missing"])[0])
    for v in VARIANTS:
        root = cuda_root(v)
        rel = nvcc_release(root) if root else "not installed"
        row(rel == CUDA_RELEASE[v], "CUDA %s for %s (exactly; build_cuda_windows.py insists)" % (CUDA_RELEASE[v], v), "%s: %s" % (root or "-", rel))
    row(bool(which("py")), "Python launcher `py` (build_vision_windows.bat calls `py -3`)", which("py") or "install python.org Python with the launcher")
    row(sys.version_info >= (3, 10), "Python 3.10+", sys.version.split()[0])
    for tool, hint in (("node", "Node.js"), ("npm", "Node.js"), ("cargo", "Rust (rustup)"), ("gh", "GitHub CLI"), ("git", "Git")):
        p = which(tool + ".cmd", tool + ".exe", tool)
        row(bool(p), tool, p or "install " + hint)
    pn = which("pnpm.cmd", "pnpm") or which("corepack.cmd", "corepack")
    row(bool(pn), "pnpm (or corepack) for the Harness build", pn or "npm i -g pnpm  (or corepack enable)")
    sz = which("7z.exe", "7z") or next((str(p) for p in (Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "7-Zip" / "7z.exe",) if p.exists()), None)
    row(bool(sz), "7-Zip (check_harness reads inside setup.exe)", sz or "install 7-Zip")
    if which("gh"):
        r = subprocess.run(["gh", "auth", "status"], capture_output=True, text=True)
        row(r.returncode == 0, "gh is logged in", ((r.stdout + r.stderr).strip().splitlines() or ["?"])[0][:100])
    w = Path(a.work).resolve() if a.work else REPO.parent
    free = shutil.disk_usage(w if w.exists() else REPO.parent).free / 2 ** 30
    row(free > 250, "free disk space for the builds (about 250 GB)", "%.0f GB free on %s" % (free, w.anchor or w))
    bad = 0
    for ok, what, detail in rows:
        print("%s  %-62s %s" % ("ok  " if ok else "MISS", what, detail))
        bad += not ok
    print("\nDOCTOR: %s" % ("everything is in place" if not bad else "%d item(s) missing" % bad))
    return 1 if bad else 0


# ------------------------------------------------------------------------------------------------ plan
def carried_rules(feeds: list[dict], up_repo: str, up_tag: str, fams: dict | None = None) -> list[dict]:
    """One exact rule (the whole file name as the prefix) per upstream package this release does not rebuild: its repo and release from its url."""
    rebuilt = tuple("%s-" % p for p in (fams or FAMILIES).values())
    rules = {}
    for f in feeds:
        for member in ("engine", "shape_engines"):
            for p in f.get(member, {}).get("packages", []):
                name = p["url"].rsplit("/", 1)[-1]
                if p.get("platform") == "windows-x86_64" and p.get("backend") == "cuda" and name.startswith(rebuilt):
                    continue                               # rebuilt here at the fork's version
                m = re.match(r"^https://github\.com/([\w.-]+/[\w.-]+)/releases/download/([^/]+)/", p["url"])
                repo, tag = (m.group(1), m.group(2)) if m else (up_repo, up_tag)
                rules[name] = {"prefix": name, "tag": tag, "version": p["version"], "repo": repo}
    return [rules[k] for k in sorted(rules)]


def cmd_plan(a):
    w = Work(a)
    m = manifest()
    if not m["tag"].endswith(tag_suffix()):
        die("run `prepare` first (docs/data/release.json is not a Fox release)")
    if git("status", "--porcelain", "--untracked-files=no"):
        die("uncommitted changes to tracked files")
    commit = git("rev-parse", "HEAD")
    version = m["engine_version"]
    # the release worktree
    if w.src.exists():
        if git("rev-parse", "HEAD", cwd=w.src) != commit:
            die("%s is at another commit: remove it (git worktree remove --force %s) or use another --work" % (w.src, w.src))
    else:
        git("worktree", "add", "--detach", str(w.src), commit)
    # the source gate (git archive of the commit, whole-tree hash)
    stage = w.root / "stage"
    if not (stage / "GATE-SRC.txt").exists():
        run([sys.executable, "-I", "tools/packaging/release/stage_src.py", "--repo", str(w.src), "--commit", commit, "--root", str(stage),
             "--expect-engine-version", version], w.log("plan"), REPO)
    tree_hash = re.search(r"[0-9a-f]{64}", (stage / "GATE-SRC.txt").read_text(encoding="utf-8")).group(0)
    # upstream's release of the same version: the packages carried from it, and the sequences to go above
    up, up_tag = FORK["upstream_repo"], "v" + m["product_version"]
    live = w.root / "live-feeds"
    feeds = []
    for name in ("strata-feed.json", "strata-feed-linux-aarch64.json", "install-manifest.txt"):
        fetch("https://github.com/%s/releases/download/%s/%s" % (up, up_tag, name), live / name)
    for name in ("strata-feed.json", "strata-feed-linux-aarch64.json"):
        feeds.append(json.loads((live / name).read_text(encoding="utf-8")))
    seq = {}
    for name, f in zip(("strata-feed.json", "strata-feed-linux-aarch64.json"), feeds):
        ours = fetch("https://github.com/%s/releases/latest/download/%s" % (FORK["repo"], name), optional=True)
        fork_seq = json.loads(ours)["sequence"] if ours else 0
        seq[name] = max(int(f["sequence"]), int(fork_seq)) + 1
    keys = json.loads((w.key_dir / "feed" / "feed-key.pub.json").read_text(encoding="utf-8"))["keys"]
    fams = families({"fox_with_inkling": True} if getattr(a, "with_inkling", False) else None)
    required = ["%s-{engine_version}-windows-x86_64-cuda-%s.tar.gz" % (p, v) for p in fams.values() for v in VARIANTS]
    plan = {
        "_about": "Strata Fox release plan, written by tools/fork/release_fox.py plan. Carried rules: upstream's packages by url and hash.",
        "app_version": m["product_version"], "terminal_version": m.get("terminal_version", m["product_version"]),
        "control_version": m["control_version"], "engine_version": version,
        "commit": commit, "tree_hash": tree_hash, "repo": FORK["repo"], "tag_suffix": m["tag_suffix"], "tag": m["tag"],
        "tagger": FORK.get("tagger") or {"name": FORK["repo"].split("/")[0], "email": "%s@users.noreply.github.com" % FORK["repo"].split("/")[0]},
        "previous": {"tag": up_tag, "feeds_dir": str(live)},
        "feed_sequence_min": seq,
        "carried": carried_rules(feeds, up, up_tag, fams),
        "required_packages": required,
        "planned_families": m.get("planned_families", []),
        "release_key_id": keys[0]["key_id"],
        "without": ["appimage", "dmg", "macapp"],
        "forbidden_name_parts": ["noavx2", "llama"],
        "body_forbidden_words": ["basalt", "llama.cpp"],
        "expected_main": [git("rev-parse", "origin/main", check=False) or commit],
        "docker_flavors": [],
    }
    if getattr(a, "with_inkling", False):
        plan["fox_with_inkling"] = True           # build and assemble read it: the Windows CUDA Inkling packages are rebuilt, not carried
    w.plan.write_text(json.dumps(plan, indent=1) + "\n", encoding="utf-8")
    run([sys.executable, "-I", "tools/packaging/release/release_plan.py", str(w.plan), "--manifest", str(w.src / RELEASE_JSON)], w.log("plan"), w.src)
    w.mark("plan")
    print("plan written: %s\n  %s, engines/Control %s, commit %s, %d carried upstream packages, feed sequences %s" % (
        w.plan, plan["tag"], version, commit[:12], len(plan["carried"]), seq))
    return 0


# ------------------------------------------------------------------------------------------------ build
def engine_step(w: Work, plan: dict, family: str, variant: str, live_feed: dict):
    step = "engine-%s-%s" % (family, variant)
    if w.done(step):
        print("[%s] done" % step)
        return
    print("[%s]" % step, flush=True)
    log, env = w.log(step), cuda_env(variant)
    out, bld = w.root / "pkgs" / step, w.root / "build" / step
    if out.exists():
        shutil.rmtree(out)                            # package_engine.py refuses an existing package folder
    vc = vcvars() or die("Visual Studio 2022 not found")
    root = env["CUDA_PATH"]
    c12 = plan["commit"][:12]
    py = [sys.executable, "-I"]
    if family in ("engine", "q4-lite"):
        env.update({"OUT": str(out), "BUILD": str(bld), "BUILD_VISION_DIR": str(w.root / "build" / (step + "-vision")), "COMMIT": plan["commit"],
                    "SYMBOLS_DIR": str(w.root / "symbols")})
        if family == "q4-lite":
            env["SHAPE"] = "q4_lite"
            mr = next((p.get("min_runtime") for p in live_feed.get("shape_engines", {}).get("packages", [])
                       if p.get("shape") == "q4_lite" and p.get("platform") == "windows-x86_64" and p.get("variant") == variant and p.get("min_runtime")), None)
            if mr:
                env["MIN_RUNTIME"] = mr
        run(["py", "-3", "tools/packaging/build_cuda_windows.py", variant], log, w.src, env)
    elif family == "ling32":
        run(py + ["tools/packaging/ling32/build_windows.py", "--backend", "cuda", "--cuda-variant", variant, "--vcvars", vc, "--cuda-root", root,
                  "--out", str(out), "--build-dir", str(bld)], log, w.src, env)
    elif family in ("nemochonk", "glimmer", "dsv41"):
        run(py + ["tools/packaging/%s/build.py" % family, "--backend", "cuda", "--variant", variant, "--platform", "windows-x86_64", "--vcvars", vc,
                  "--cuda-root", root, "--out", str(out), "--build-dir", str(bld), "--commit", c12], log, w.src, env)
    elif family == "hy4":
        line = 'call "%s" >nul && %s' % (vc, subprocess.list2cmdline([sys.executable, "-I", "tools/packaging/hy4/build_cuda.py", "--variant", variant,
                                                                           "--platform", "windows-x86_64", "--out", str(out), "--build-dir", str(bld)]))
        run(None, log, w.src, env, shell_line=line)
    elif family == "inkling":
        run(py + ["tools/packaging/inkling/build_windows.py", "--variant", variant, "--vcvars", vc, "--cuda-root", root,
                  "--out", str(out), "--build-dir", str(bld), "--commit", c12], log, w.src, env)
    pkg = single_package(out, plan["engine_version"], variant)
    run(py + ["tools/packaging/release/verify_pkg_manifest.py", str(pkg), "--plan", str(w.plan)], log, w.src)
    w.mark(step)


def control_step(w: Work, plan: dict):
    step = "control"
    if w.done(step):
        print("[control] done")
        return
    print("[control]", flush=True)
    log, v = w.log(step), plan["control_version"]
    term, ctl, x = w.root / "term", w.root / "ctl", w.root / "term-x"
    for d in (term, ctl, x):
        if d.exists():
            shutil.rmtree(d)
    run([sys.executable, "-I", "tools/packaging/package_terminal.py", "--out", str(term), "--commit", plan["commit"]], log, w.src)
    z = term / ("strata-terminal-%s-windows-x86_64.zip" % v)
    if not z.exists():
        die("package_terminal.py made no %s" % z.name)
    with zipfile.ZipFile(z) as zf:
        zf.extractall(x)
    run([sys.executable, "-I", "tools/packaging/feed_tool.py", "pack-control", str(x / ("strata-terminal-%s-windows-x86_64" % v)), "--version", v,
         "--platform", "windows-x86_64", "--format", "zip", "--out", str(ctl), "--url-prefix="], log, w.src)
    w.mark(step)


def app_step(w: Work, plan: dict):
    step = "app"
    if w.done(step):
        print("[app] done")
        return
    print("[app]", flush=True)
    log, app = w.log(step), w.src / "app" / "desktop"
    npm, npx = which("npm.cmd", "npm") or "npm", which("npx.cmd", "npx") or "npx"
    term = w.root / "term" / ("strata-terminal-%s-windows-x86_64.zip" % plan["control_version"])
    if not term.exists():
        die("build the Control first (%s is missing)" % term)
    run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "scripts\\fetch-node.ps1"], log, app)
    run([npm, "ci", "--prefix", "..\\host"], log, app)
    run([npm, "--prefix", "..\\host", "run", "build"], log, app)
    run([sys.executable, "scripts\\stage-control.py", "--archive", str(term)], log, app)
    run([sys.executable, "scripts\\stage-control.py", "--check"], log, app)
    # the pinned Harness: a clone at the pin, built with pnpm, staged by the app's own script
    pin = json.loads((app / "harness-pin.json").read_text(encoding="utf-8"))
    hz = w.root / "harness"
    if not hz.exists():
        run(["git", "clone", HARNESS_REPO, str(hz)], log, w.root)
    run(["git", "-C", str(hz), "checkout", "-q", "--detach", pin["commit"]], log, w.root)
    pnpm = which("pnpm.cmd", "pnpm")
    pn = [pnpm] if pnpm else [which("corepack.cmd", "corepack") or "corepack", "pnpm"]
    run(pn + ["install", "--frozen-lockfile"], log, hz)
    run(pn + ["run", "build:artifacts"], log, hz)
    staged = app / "src-tauri" / "resources" / "harness"
    if staged.exists():
        shutil.rmtree(staged)
    run(["node", "scripts\\stage-harness.mjs", "--src", str(hz)], log, app)
    run([npm, "ci"], log, app)
    run([npx, "tauri", "build", "--bundles", "nsis", "--config", "src-tauri/tauri.update.conf.json"], log, app)
    built = sorted((app / "src-tauri" / "target" / "release" / "bundle" / "nsis").glob("*setup.exe"), key=lambda p: p.stat().st_mtime)
    if not built:
        die("tauri build made no NSIS setup.exe")
    out = w.root / "app"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir()
    exe = out / ("Strata-%s-windows-x64-setup.exe" % plan["app_version"])
    shutil.copy2(built[-1], exe)
    env = dict(os.environ, TAURI_SIGNING_PRIVATE_KEY_PASSWORD="")
    run([npx, "tauri", "signer", "sign", "-f", str(w.key_dir / "tauri" / "strata-fox-updater.key"), "-p", "", str(exe)], log, app, env)
    if not Path(str(exe) + ".sig").exists():
        die("tauri signer sign wrote no %s.sig" % exe.name)
    run([sys.executable, "-I", "tools/packaging/check_harness_bundle.py", "--platform", "win32", str(exe)], log, w.src)
    run([sys.executable, "-I", "tools/packaging/release/verify_embedded_keys.py", "--release-pub", str(w.key_dir / "tauri" / "strata-fox-updater.key.pub"), str(exe)],
        log, w.src)
    w.mark(step)


def cmd_build(a):
    w = Work(a)
    plan = w.plan_data()
    live = json.loads((Path(plan["previous"]["feeds_dir"]) / "strata-feed.json").read_text(encoding="utf-8"))
    only = set(a.only.split(",")) if a.only else None
    variants = a.variants.split(",") if a.variants else list(VARIANTS)
    for fam in families(plan):
        for v in variants:
            if only is None or fam in only or "engines" in only:
                engine_step(w, plan, fam, v, live)
    if only is None or "control" in only:
        control_step(w, plan)
    if only is None or "app" in only:
        app_step(w, plan)
    print("\nBUILD: done (%s)" % w.root)
    return 0


# ------------------------------------------------------------------------------------------------ assemble
BODY = """# Strata {app} (Fox build)

**{tag}** is upstream Strata {app} (`v{app}` of {upstream}) with the Fox changes, built and signed by {repo_owner}.
Engines and Control: **{version}** (upstream {base} plus one fork revision).

## What is different from upstream {app}

- **Tesla V100 (sm_70): a tensor-core expanded-MLA prefill kernel** for Ling-3.2-Air: 2.35x faster than the fork's starting point on a
  2,048-token chunk at 16k context, bit-identical to the reference since run 4. On sm_70 it is opt-in: `--mla-prefill expanded`.
- Engine fixes: the batched GDN state commit for every build (F3), Volta defaults for the 512-wide gate/up path (F4), router kernels without
  local-memory arrays (F5), and the prompt-attention padding block skipped on small groups (F8).
- Every Windows CUDA engine (cuda12 and cuda13), the Windows Control and the Windows installer are rebuilt from the release commit and signed
  with the fork's keys. Linux, Mac, AMD and Intel engines are upstream's own {app} packages, offered through the fork's signed feed.

Details: the README of the repository and `docs/V100_CLAUDE_FIXES_TESTING.md`.

## Install

- **Windows:** run the installer below, or in PowerShell:
  `irm -TimeoutSec 120 https://github.com/{repo}/releases/latest/download/install.ps1 | iex`
- **Linux and macOS:** this fork ships no Linux or Mac app or Control. Use upstream Strata: https://github.com/{upstream}/releases/latest

Updates of a Fox install come from this repository's releases (`strata update`, or Settings in the app).

## Downloads

[table of files and sizes, filled in by fill_body.py]

SHA256SUMS.txt lists every file. The feed and every package are signed with the fork's feed key `{key_id}`.
"""


def cmd_assemble(a):
    w = Work(a)
    plan = w.plan_data()
    if w.done("assemble"):
        print("[assemble] done (use --force assemble to rebuild the upload folder)")
        return 0
    log = w.log("assemble")
    out = w.root / "out"
    for d in (out, Path(str(out) + ".work")):
        if d.exists():
            shutil.rmtree(d)
    pkgs = []
    for fam in families(plan):
        for v in VARIANTS:
            step = "engine-%s-%s" % (fam, v)
            if not w.done(step):
                die("%s is not built" % step)
            pkgs += ["--pkg", str(single_package(w.root / "pkgs" / step, plan["engine_version"], v))]
    ctl = w.root / "ctl" / ("strata-control-%s-windows-x86_64.zip" % plan["control_version"])
    tpub = w.key_dir / "tauri" / "strata-fox-updater.key.pub"
    rel = "tools/packaging/release/"
    run([sys.executable, "-I", rel + "assemble_release.py", "--plan", str(w.plan), "--key-dir", str(w.key_dir / "feed"), "--out", str(out),
         *pkgs, "--ctl", str(ctl), "--app-dir", str(w.root / "app"), "--tauri-pub", str(tpub), "--src", str(w.src), "--real",
         "--manifest", str(w.src / RELEASE_JSON)], log, w.src)
    up = out / "UPLOAD"
    run([sys.executable, "-I", rel + "check_release.py", "--plan", str(w.plan), "--upload", str(up), "--src", str(w.src), "--heads",
         "--manifest", str(w.src / RELEASE_JSON)], log, w.src)
    run([sys.executable, "-I", rel + "verify_control_keys.py", "--src", str(w.src), "--commit", plan["commit"],
         "--release-pub", str(w.key_dir / "feed" / "feed-key.pub.json"), str(up / ctl.name)], log, w.src)
    run([sys.executable, "-I", rel + "finalize_assets.py", str(out)], log, w.src)
    base = ".".join(plan["engine_version"].split(".")[:3])
    body = w.root / "release-body.md"
    body.write_text(BODY.format(app=plan["app_version"], tag=plan["tag"], upstream=FORK["upstream_repo"], repo=FORK["repo"], repo_owner=FORK["repo"].split("/")[0],
                                version=plan["engine_version"], base=base, key_id=plan["release_key_id"]), encoding="utf-8", newline="\n")
    run([sys.executable, "-I", rel + "fill_body.py", str(out / "ASSETS.txt"), str(body)], log, w.src)
    w.mark("assemble")
    print("\nASSEMBLE: %s is ready (check_release OK); the release body is %s: read it before publishing" % (up, body))
    return 0


# ------------------------------------------------------------------------------------------------ publish
def cmd_publish(a):
    w = Work(a)
    plan = w.plan_data()
    if not w.done("assemble"):
        die("run `assemble` first")
    log = w.log("publish")
    base = [sys.executable, "-I", "tools/packaging/release/publish_github.py", "--plan", str(w.plan), "--root", str(w.root / "out"),
            "--notes", str(w.root / "release-body.md"), "--src", str(w.src)]
    stages = ["flip", "verify"] if a.flip else ["check", "git", "draft", "upload", "verify"]
    for st in stages:
        extra = [] if st in ("check", "verify") else ["--confirm-stage", st]
        run(base + ["--stage", st] + extra, log, w.src)
    if a.flip:
        print("\nPUBLISHED: %s is public and the latest release of %s" % (plan["tag"], FORK["repo"]))
    else:
        print("\nDRAFT READY: https://github.com/%s/releases (%s, a draft: nobody sees it yet).\nReview it, then: release_fox.py publish --key-dir %s --flip" % (
            FORK["repo"], plan["tag"], w.key_dir))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("prepare", "doctor", "plan", "build", "assemble", "publish"):
        p = sub.add_parser(name)
        p.add_argument("--work", default=None, help="the work folder (default ../strata-fox-release/<tag>)")
        if name != "prepare":
            p.add_argument("--key-dir", required=True, help="the folder tools/fork/fork_keys.py made (outside the repository)")
            p.add_argument("--force", action="append", default=[], help="run a step again even though it is marked done (a step name, or all)")
        if name == "build":
            p.add_argument("--only", default="", help="comma list of: " + ", ".join(list(FAMILIES) + ["engines", "control", "app"]) + " (and inkling when the plan was made with --with-inkling)")
            p.add_argument("--variants", default="", help="cuda12,cuda13 (default both)")
        if name == "plan":
            p.add_argument("--with-inkling", action="store_true", help="opt-in: rebuild the Windows CUDA Inkling packages (tools/packaging/inkling/build_windows.py) instead of carrying upstream's; build and assemble follow the plan")
        if name == "publish":
            p.add_argument("--flip", action="store_true", help="make the reviewed draft public and latest")
    a = ap.parse_args(argv)
    os.chdir(REPO)
    return {"prepare": cmd_prepare, "doctor": cmd_doctor, "plan": cmd_plan, "build": cmd_build, "assemble": cmd_assemble, "publish": cmd_publish}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
