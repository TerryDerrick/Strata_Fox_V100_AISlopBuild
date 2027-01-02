#!/usr/bin/env python3
"""BM-P1: the Windows Inkling build script and the opt-in Inkling family of tools/fork/release_fox.py (no build, no network, no GPU).

    python -I -m unittest discover -s tools/packaging/inkling -p "test_*.py" -v
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import re
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


bw = load("inkling_build_windows", HERE / "build_windows.py")
rf = load("release_fox", REPO / "tools" / "fork" / "release_fox.py")


def dry(*args) -> dict:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        assert bw.main(["--dry-run", *args]) == 0
    return json.loads(buf.getvalue())


class BuildWindows(unittest.TestCase):
    def test_version_is_the_engine_version(self):
        text = (REPO / "engine" / "CMakeLists.txt").read_text(encoding="utf-8")
        want = re.search(r"project\(strata VERSION ([0-9.]+)", text).group(1)
        self.assertEqual(bw.engine_version(), want)
        self.assertIn(f"-DSTRATA_INK_VERSION={want}", dry()["configure"])

    def test_inkling_cmake_reads_the_same_line(self):
        cm = (REPO / "engine" / "src" / "inkling2" / "CMakeLists.txt").read_text(encoding="utf-8")
        self.assertIn("project(strata_inkling VERSION ${STRATA_INK_VERSION}", cm)
        self.assertIn('INKLING_VERSION="${STRATA_INK_VERSION}"', cm)

    def test_package_names_match_upstream(self):
        d = dry("--variant", "cuda12", "--commit", "0123456789abcdef")
        self.assertEqual(d["id"], "strata-inkling")
        self.assertEqual(d["shape"], "inkling2")
        self.assertEqual(d["package"], f"strata-inkling-{bw.engine_version()}-windows-x86_64-cuda-cuda12")
        self.assertTrue(d["build_id"].startswith("0123456789ab+"))
        self.assertEqual(d["min_driver"], "575.51")

    def test_default_archs_follow_the_cmake_defaults(self):
        self.assertEqual(dry("--variant", "cuda12")["archs"], ["60", "61", "70", "75", "80", "86", "89", "120"])
        self.assertEqual(dry("--variant", "cuda13")["archs"], ["75", "80", "86", "89", "120"])
        d = dry("--variant", "cuda12", "--archs", "70")
        self.assertIn("-DSTRATA_INK_CUDA_ARCHS=70", d["configure"])
        self.assertEqual(d["manifest_archs"], ["--arch", "sm_70", "--arch", "compute_70"])

    def test_cuda13_refuses_volta(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            bw.main(["--dry-run", "--variant", "cuda13", "--archs", "70"])

    def test_extra_cmake_args_and_target(self):
        d = dry("--cmake-arg=-DX=1", "--cmake-arg=-DY=2")          # the = form: a value that starts with - is not an option
        self.assertEqual(d["configure"][-2:], ["-DX=1", "-DY=2"])
        self.assertEqual(d["build"][3:5], ["--target", "strata-inkling"])


def feed() -> dict:
    def pk(name, platform, backend):
        return {"url": f"https://github.com/up/strata/releases/download/v0.2.48/{name}", "platform": platform, "backend": backend, "version": "0.1.100"}
    return {"engine": {"packages": [pk("strata-engine-0.1.100-windows-x86_64-cuda-cuda13.tar.gz", "windows-x86_64", "cuda"),
                                    pk("strata-engine-0.1.100-linux-x86_64-cuda-cuda13.tar.gz", "linux-x86_64", "cuda")]},
            "shape_engines": {"packages": [pk("strata-inkling-0.1.100-windows-x86_64-cuda-cuda12.tar.gz", "windows-x86_64", "cuda"),
                                           pk("strata-inkling-0.1.100-windows-x86_64-cuda-cuda13.tar.gz", "windows-x86_64", "cuda"),
                                           pk("strata-inkling-0.1.100-linux-x86_64-cuda-cuda13.tar.gz", "linux-x86_64", "cuda"),
                                           pk("strata-inkling-0.1.100-windows-x86_64-sycl.tar.gz", "windows-x86_64", "sycl"),
                                           pk("strata-hy4-0.1.100-windows-x86_64-cuda-cuda12.tar.gz", "windows-x86_64", "cuda")]}}


class ReleaseFoxOptIn(unittest.TestCase):
    def test_default_families_unchanged(self):
        self.assertEqual(rf.families(None), rf.FAMILIES)
        self.assertEqual(rf.families({}), rf.FAMILIES)
        self.assertEqual(rf.families({"commit": "x"}), rf.FAMILIES)
        self.assertNotIn("inkling", rf.FAMILIES)

    def test_default_carried_rules_unchanged(self):
        names = [r["prefix"] for r in rf.carried_rules([feed()], "up/strata", "v0.2.48")]
        self.assertEqual(names, [r["prefix"] for r in rf.carried_rules([feed()], "up/strata", "v0.2.48", rf.families(None))])
        self.assertIn("strata-inkling-0.1.100-windows-x86_64-cuda-cuda12.tar.gz", names)          # carried, as before
        self.assertNotIn("strata-engine-0.1.100-windows-x86_64-cuda-cuda13.tar.gz", names)

    def test_with_inkling_rebuilds_only_the_windows_cuda_packages(self):
        fams = rf.families({"fox_with_inkling": True})
        self.assertEqual(fams["inkling"], "strata-inkling")
        names = [r["prefix"] for r in rf.carried_rules([feed()], "up/strata", "v0.2.48", fams)]
        self.assertNotIn("strata-inkling-0.1.100-windows-x86_64-cuda-cuda12.tar.gz", names)
        self.assertNotIn("strata-inkling-0.1.100-windows-x86_64-cuda-cuda13.tar.gz", names)
        self.assertIn("strata-inkling-0.1.100-linux-x86_64-cuda-cuda13.tar.gz", names)
        self.assertIn("strata-inkling-0.1.100-windows-x86_64-sycl.tar.gz", names)

    def test_flag_only_on_plan(self):
        ns = {}
        real = rf.cmd_plan
        try:
            rf.cmd_plan = lambda a: ns.setdefault("a", a) and 0
            rf.main(["plan", "--key-dir", "K"])
            self.assertFalse(ns.pop("a").with_inkling)
            rf.main(["plan", "--key-dir", "K", "--with-inkling"])
            self.assertTrue(ns.pop("a").with_inkling)
        finally:
            rf.cmd_plan = real
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            rf.main(["build", "--key-dir", "K", "--with-inkling"])


if __name__ == "__main__":
    unittest.main()
