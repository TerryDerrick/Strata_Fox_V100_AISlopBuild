#!/usr/bin/env python3
"""Build the Windows CUDA package of the Inkling-2-Mini engine (strata-inkling.exe, shape `inkling2`, component `strata-inkling`).  Local only: nothing is uploaded or signed.

    python -I tools/packaging/inkling/build_windows.py --variant cuda12 --vcvars "C:/Program Files (x86)/Microsoft Visual Studio/2022/BuildTools/VC/Auxiliary/Build/vcvars64.bat"
    python -I tools/packaging/inkling/build_windows.py --variant cuda12 --archs 70 --cuda-root "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.8" --vcvars ...   # a V100-only build
    python -I tools/packaging/inkling/build_windows.py --dry-run

Upstream ships this package (strata-inkling-<version>-windows-x86_64-cuda-<variant>.tar.gz) from its own release machinery; the tree had only the Linux
engine/src/inkling2/cuda/build_cuda.sh, so a Fox release carried upstream's.  This script is the Windows equivalent of tools/packaging/ling32/build_windows.py
and takes the same command line as the other engine scripts tools/fork/release_fox.py drives (--cuda-root, --vcvars, --out, --build-dir, --commit):

  1. configure + build the target `strata-inkling` from the standalone CMake project engine/src/inkling2 (Ninja, Release, STRATA_ENABLE_CUDA=ON,
     STRATA_INK_CUDA_ARCHS); the CUDA backend plug-in (engine/src/inkling2/cuda) is linked into the one program, cudart and cuBLAS are DLLs;
  2. stage the program + BUILD.json + licences and check that it names itself: `strata-inkling --version` must say `strata-inkling <engine version>`
     (engine/src/inkling2/CMakeLists.txt reads the version from engine/CMakeLists.txt, as this script does; it used to say the 0.1.83 fallback);
  3. package it with package_engine.py --shape inkling2 (the id strata-inkling and the entrypoint strata-inkling.exe come from the shape, as in upstream's
     package), bundling the CUDA DLLs it imports (cudart64_12 / cublas64_12 / cublasLt64_12 of --cuda-root) and the Visual C++ runtime (VCRUNTIME140,
     MSVCP140 and VCOMP140, the OpenMP runtime of the host expert loops) from the Visual Studio of --vcvars;
  4. check the folder against its manifest (tools/packaging/release/verify_pkg_manifest.py).

CUDA archs default to the ones engine/src/inkling2/cuda/CMakeLists.txt picks for the toolkit of the variant (upstream's package): "60;61;70;75;80;86;89;120" for
cuda12 (CUDA 12.8 / 12.9; sm_120 adds the sm_120a SASS of the Blackwell FP4 kernels) and "75;80;86;89;120" for cuda13 (CUDA 13 cannot compile for sm_60..sm_70).
On the owner PC (one V100, CUDA 12.8) `--archs 70` builds in a fraction of the time.
--cmake-arg passes more configure arguments (repeatable), for example the cuBLAS import-library workaround of a toolkit without cuBLAS;
--lib-dir adds a folder of DLLs to the package search and to the PATH of the --version check.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
PACK = REPO / "tools" / "packaging"
SHAPE = "inkling2"
PROGRAM = "strata-inkling"
CUDA_ARCHS = {"cuda12": "60;61;70;75;80;86;89;120", "cuda13": "75;80;86;89;120"}
MIN_DRIVER = {"cuda12": "575.51", "cuda13": "580.65"}
CUDA_RELEASE = {"cuda12": ("12_9", "12_8"), "cuda13": ("13_0",)}
VERSION_RE = re.compile(r"^\s*project\(\s*strata\s+VERSION\s+([0-9]+(?:\.[0-9]+)*)", re.MULTILINE)


def engine_version(repo: Path = REPO) -> str:
    """The shared engine version: `project(strata VERSION x.y.z[.w]` of engine/CMakeLists.txt (the same line the inkling2 CMake project reads)."""
    cmake = repo / "engine" / "CMakeLists.txt"
    found = VERSION_RE.search(cmake.read_text(encoding="utf-8"))
    if not found:
        raise SystemExit(f"build_windows.py: no `project(strata VERSION x.y.z` line in {cmake}")
    return found.group(1)


def run(cmd: list[str], vcvars: str | None, cwd: Path | None = None) -> None:
    if vcvars:
        line = 'call "{}" >nul && '.format(str(vcvars).replace("/", "\\")) + subprocess.list2cmdline(cmd)
        print("+", line, flush=True)
        subprocess.run('cmd /d /s /c "' + line + '"', check=True, cwd=cwd)      # one string: cmd's own quoting (/s strips the outer pair), not Python's list quoting
    else:
        print("+", subprocess.list2cmdline(cmd), flush=True)
        subprocess.run(cmd, check=True, cwd=cwd)


def vc_redist_dirs(vcvars: str) -> list[str]:
    """The Visual C++ runtime folders of the Visual Studio of `vcvars`: <VS>/VC/Redist/MSVC/<newest>/x64/Microsoft.VC14x.CRT (VCRUNTIME140, MSVCP140) and
    .../Microsoft.VC14x.OpenMP (VCOMP140: strata-inkling's host loops use OpenMP).  A clean PC may not have them, so they travel in the package."""
    if not vcvars:
        return []
    vc = Path(vcvars).resolve().parents[2]                     # .../VC/Auxiliary/Build/vcvars64.bat -> .../VC
    out = []
    for kind in ("CRT", "OpenMP"):
        found = sorted((vc / "Redist" / "MSVC").glob(f"*/x64/Microsoft.VC*.{kind}"))
        if found:
            out.append(str(found[-1]))
    return out


def default_cuda_root(variant: str) -> str:
    for rel in CUDA_RELEASE[variant]:
        env = os.environ.get("CUDA_PATH_V" + rel)
        cand = Path(env) if env else Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "NVIDIA GPU Computing Toolkit" / "CUDA" / ("v" + rel.replace("_", "."))
        if (cand / "bin" / "nvcc.exe").is_file():
            return str(cand)
    return ""


def arch_list(archs: str) -> list[str]:
    return [x.strip() for x in archs.replace(",", ";").split(";") if x.strip()]


def manifest_arch_args(archs: list[str]) -> list[str]:
    nums = []
    for a in archs:
        m = re.match(r"(\d+)", a)
        if m and m.group(1) not in nums:
            nums.append(m.group(1))
    return [t for n in nums for t in ("--arch", f"sm_{n}")] + ["--arch", f"compute_{max(nums, key=int)}"]


def configure_cmd(build: Path, archs: list[str], cuda_root: str, version: str, extra: list[str]) -> list[str]:
    cmd = ["cmake", "-G", "Ninja", "-S", str(REPO / "engine" / "src" / "inkling2"), "-B", str(build), "-DCMAKE_BUILD_TYPE=Release",
           "-DSTRATA_ENABLE_CUDA=ON", f"-DSTRATA_INK_CUDA_ARCHS={';'.join(archs)}", f"-DSTRATA_INK_VERSION={version}"]
    if cuda_root:
        root = Path(cuda_root).as_posix()
        cmd += [f"-DCMAKE_CUDA_COMPILER={root}/bin/nvcc.exe", f"-DCUDAToolkit_ROOT={root}"]
    return cmd + extra


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--variant", choices=("cuda12", "cuda13"), default="cuda12")
    ap.add_argument("--archs", default="", help="CUDA architectures (default: %s for cuda12, %s for cuda13)" % (CUDA_ARCHS["cuda12"], CUDA_ARCHS["cuda13"]))
    ap.add_argument("--cuda-root", default="", help="the CUDA toolkit folder (default: CUDA_PATH_V12_9 / v12.8 for cuda12, CUDA_PATH_V13_0 for cuda13)")
    ap.add_argument("--vcvars", default="", help="vcvars64.bat of Visual Studio, when this is not an x64 Native Tools prompt")
    ap.add_argument("--build-dir", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--commit", default="", help="the release commit (12+ hex): goes into BUILD.json and the build id")
    ap.add_argument("--version", default="", help="not needed: the version is the shared engine version (engine/CMakeLists.txt); if given it must equal it")
    ap.add_argument("--cmake-arg", action="append", default=[], help="one more configure argument (repeatable)")
    ap.add_argument("--lib-dir", action="append", default=[], help="a folder of DLLs for the package search and the --version check (repeatable)")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--dry-run", action="store_true", help="print the configure / build / package plan as JSON and stop")
    a = ap.parse_args(argv)

    ver = engine_version()
    if a.version and a.version != ver:
        ap.error(f"--version {a.version} is not the engine version {ver} (engine/CMakeLists.txt): the version is not taken by hand")
    archs = arch_list(a.archs or CUDA_ARCHS[a.variant])
    if a.variant == "cuda13" and any(re.match(r"(\d+)", x) and int(re.match(r"(\d+)", x).group(1)) < 75 for x in archs):
        ap.error("CUDA 13 cannot compile for sm_60 .. sm_70: use --variant cuda12 for %s" % ";".join(archs))
    if a.commit and not re.match(r"^[0-9a-f]{7,40}$", a.commit):
        ap.error("--commit must be hex")
    root = a.cuda_root or default_cuda_root(a.variant)
    build = a.build_dir or REPO / f"build-inkling-win-{a.variant}"
    out = a.out or REPO / f"out-inkling-win-{a.variant}"
    cfg = configure_cmd(build, archs, root, ver, a.cmake_arg)
    bld = ["cmake", "--build", str(build), "--target", PROGRAM, "-j", str(a.jobs)]
    # the build id starts with the release commit when one is named (the form the release checks look for: <12 hex>+<toolchain>-<row>)
    build_id = f"{a.commit[:12]}+{a.variant}-windows-x86_64" if a.commit else f"release-{ver}-inkling-win-{a.variant}"
    if a.dry_run:
        print(json.dumps({"shape": SHAPE, "id": PROGRAM, "version": ver, "variant": a.variant, "archs": archs, "cuda_root": root,
                          "configure": cfg, "build": bld, "manifest_archs": manifest_arch_args(archs), "min_driver": MIN_DRIVER[a.variant],
                          "build_id": build_id, "package": f"{PROGRAM}-{ver}-windows-x86_64-cuda-{a.variant}"}, indent=2))
        return 0
    if not root or not (Path(root) / "bin" / "nvcc.exe").is_file():
        ap.error(f"no nvcc.exe in {root or '(no CUDA toolkit found)'}: install the CUDA toolkit of {a.variant} or name it with --cuda-root")
    os.environ["CUDA_PATH"] = root                                   # a PATH with another toolkit first must not decide
    os.environ["CUDACXX"] = str(Path(root) / "bin" / "nvcc.exe")
    os.environ["PATH"] = os.pathsep.join([str(Path(root) / "bin"), *a.lib_dir, os.environ.get("PATH", "")])

    run(cfg, a.vcvars or None)
    run(bld, a.vcvars or None)
    exe = next((p for p in (build / f"{PROGRAM}.exe", *build.rglob(f"{PROGRAM}.exe")) if p.is_file()), None)
    if exe is None:
        print(f"build_windows.py: {PROGRAM}.exe was not built in {build}", file=sys.stderr)
        return 1

    stage = Path(tempfile.mkdtemp(prefix="strata-inkling-stage-"))
    try:
        shutil.copy2(exe, stage / f"{PROGRAM}.exe")
        (stage / "BUILD.json").write_text(json.dumps({"version": ver, "source": "tools/packaging/inkling/build_windows.py", "shape": SHAPE, "backend": "cuda",
                                                      "variant": a.variant, "archs": ";".join(archs), "commit": a.commit}, indent=2) + "\n", encoding="utf-8")
        (stage / "licenses").mkdir()
        if (REPO / "LICENSE").is_file():
            shutil.copy2(REPO / "LICENSE", stage / "licenses" / "LICENSE-strata.txt")
        # the licence texts of the bundled libraries (CUDA, the VC runtime) are added by package_engine.py (lib_notices.py / the VC runtime notice)
        r = subprocess.run([str(stage / f"{PROGRAM}.exe"), "--version"], capture_output=True, text=True, timeout=120)
        first = (r.stdout.strip().splitlines() or [""])[0].strip()
        if first != f"{PROGRAM} {ver}":
            print(f"build_windows.py: {PROGRAM}.exe --version said {first!r} (exit {r.returncode}, stderr {r.stderr.strip()[:300]!r}), not '{PROGRAM} {ver}'", file=sys.stderr)
            return 1
        print("build_windows.py:", first)
        out.mkdir(parents=True, exist_ok=True)
        search = []
        for d in (Path(root) / "bin", Path(root) / "bin" / "x64", *map(Path, a.lib_dir), *map(Path, vc_redist_dirs(a.vcvars))):
            search += ["--search", str(d)]
        cmd = [a.python, str(PACK / "package_engine.py"), "--src", str(stage), "--backend", "cuda", "--version", ver, "--out", str(out),
               *manifest_arch_args(archs), "--min-driver", f"nvidia={MIN_DRIVER[a.variant]}", "--variant", a.variant, "--platform", "windows-x86_64",
               "--build-id", build_id, "--shape", SHAPE, "--include", "licenses/*", *search]
        print("+", subprocess.list2cmdline(cmd), flush=True)
        subprocess.run(cmd, check=True)
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    want = f"{ver}-windows-x86_64-cuda-{a.variant}"
    folders = [p for p in out.iterdir() if p.is_dir() and p.name == want]
    if len(folders) != 1:
        print(f"build_windows.py: expected the package folder {want} in {out}", file=sys.stderr)
        return 1
    subprocess.run([a.python, "-I", str(PACK / "release" / "verify_pkg_manifest.py"), str(folders[0])], check=True)
    print("built:", folders[0])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
