"""The Official build of DeepSeek-V4.1-Flash-1214 (FP8 trunk + FP4 experts, DeepSeek's own precision): its catalog entry,
download list and sizes, the repack step's command, the whole-PC plan (trunk on the GPU, DSpark auto and CPU vision on
<= 32 GB cards, experts VRAM -> RAM -> SSD) and the launch arguments (its own Engram shards)."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from strata_control import dsv41_family as fam  # noqa: E402
from strata_control import dsv41_fit as fit  # noqa: E402

OFF = fam.OFFICIAL_BUILD


class OfficialCatalog(unittest.TestCase):
    def test_named_not_recommended(self):
        self.assertEqual(fam.BUILDS, ("GSQ-RCO-IQ1_S", "GSQ-RCO-IQ1_M", "GSQ-RCO-IQ2_XXS"))   # (the GSQ-RCO menu as it was)
        self.assertIn(OFF, fam.ALL_BUILDS)
        for alias in ("Official-FP8", "official", "OFFICIAL_FP8", "fp8"):
            self.assertEqual(fam.resolve_build(alias), OFF)
        for vram, ram in ((12, 64), (24, 128), (32, 192), (80, 512)):
            self.assertNotEqual(fit.recommend(vram, ram), OFF)
        self.assertTrue(fam.is_official("official"))
        self.assertFalse(fam.is_official("IQ2_XXS"))

    def test_sizes_are_the_real_ones(self):
        self.assertEqual(len(fam.OFFICIAL_SHARDS), 48)
        self.assertEqual(sum(fam.OFFICIAL_SHARD_BYTES.values()), fam.OFFICIAL_DOWNLOAD_BYTES)
        self.assertEqual(fam.size_of("model-00010-of-00048.safetensors"), 7_415_462_408)
        self.assertEqual(fam.size_of("model-00047-of-00048.safetensors") + fam.size_of("model-00048-of-00048.safetensors"),
                         203_073_077_576)                           # the Engram table, 189.13 GiB
        self.assertAlmostEqual(fam.OFFICIAL_GGUF_DATA_BYTES / 2**30, fam.OFFICIAL_GGUF_GIB, places=2)
        self.assertEqual(fam.BUILD_SIZE_GIB[OFF], 278.31)
        self.assertEqual(fam.BUILD_EXPERTS_GIB[OFF], 268.95)
        self.assertEqual(fam.trunk_gib(OFF), 8.13)
        self.assertEqual(fam.trunk_gib("GSQ-RCO-IQ1_S"), fam.DENSE_TRUNK_GIB)

    def test_download_list_and_sources(self):
        files = fam.official_download_files()
        self.assertEqual(files[:48], list(fam.OFFICIAL_SHARDS))
        self.assertIn("config.json", files)
        self.assertIn("model.safetensors.index.json", files)
        self.assertEqual(files[-1], fam.OFFICIAL_META_FILE)
        base = f"https://huggingface.co/{fam.OFFICIAL_REPO}/resolve/main/"
        self.assertEqual(fam.urls_for("model-00003-of-00048.safetensors"), [base + "model-00003-of-00048.safetensors"])
        self.assertEqual(fam.urls_for("model.safetensors.index.json"), [base + "model.safetensors.index.json"])
        self.assertTrue(fam.urls_for(fam.OFFICIAL_META_FILE)[0].startswith(f"https://huggingface.co/{fam.GSQ_REPO}/"))
        self.assertEqual(fam.urls_for(fam.OFFICIAL_GGUF), [])       # made locally, never fetched
        self.assertEqual(fam.build_repo(OFF)[0], fam.OFFICIAL_REPO)

    def test_runtime_files_and_local_detection(self):
        self.assertEqual(fam.shards_of(OFF), (fam.OFFICIAL_GGUF,))
        self.assertEqual(fam.build_file(OFF), fam.OFFICIAL_GGUF)
        self.assertEqual(fam.build_of_file(fam.OFFICIAL_GGUF), OFF)
        self.assertEqual(fam.files_of(OFF), [fam.OFFICIAL_GGUF, *fam.OFFICIAL_ENGRAM_SHARDS, fam.DSPARK_FILE, fam.MMPROJ_FILE])
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            gguf = root / fam.OFFICIAL_GGUF
            (root / (fam.OFFICIAL_GGUF + ".part")).write_bytes(b"GGUF")      # a repack still running
            self.assertIsNone(fam.local_model_in(root, OFF))
            gguf.write_bytes(b"GGUF")
            self.assertIsNone(fam.local_model_in(root, OFF))                 # (its .part is still there)
            (root / (fam.OFFICIAL_GGUF + ".part")).unlink()
            self.assertEqual(fam.local_model_in(root, OFF), gguf)
            self.assertEqual(fam.local_model_in(root), gguf)

    def test_repack_command_and_disk(self):
        tool = fam.repack_tool()
        self.assertIsNotNone(tool)
        self.assertEqual(tool.name, "official_to_gguf.py")
        cmd = fam.repack_command("py", "S", "M", "O", tool=tool)
        self.assertEqual(cmd[:2], ["py", "-I"])                              # isolated: it reads downloaded files
        self.assertEqual(cmd[3:], ["--src", "S", "--meta", "M", "--out", "O", "--verify"])
        self.assertEqual(fam.repack_command("py", "S", "M", "O", tool=tool, verify=False, threads=4)[-2:], ["--threads", "4"])
        full = fam.official_disk_need_bytes()
        self.assertGreater(full, fam.OFFICIAL_DOWNLOAD_BYTES + fam.OFFICIAL_GGUF_DATA_BYTES)
        self.assertLess(fam.official_disk_need_bytes(fam.OFFICIAL_DOWNLOAD_BYTES), full - fam.OFFICIAL_DOWNLOAD_BYTES)


class OfficialPlacement(unittest.TestCase):
    def test_v100_32gb_192gb(self):
        p = fit.plan(32.0, 192.0, build=OFF)
        self.assertTrue(p.eligible)
        self.assertEqual(p.context, fam.DEFAULT_CONTEXT)            # trunk + KV + drafter + reserve fit at 131,072
        self.assertEqual(p.dspark_mode, "auto")
        self.assertEqual(p.vision_mode, "cpu")
        self.assertEqual(p.engram_format, "mxfp8")
        # 32 - 0.9 reserve - 8.13 trunk - 1.18 drafter trunk - 1.0 KV = 20.79 GiB of experts in VRAM
        self.assertAlmostEqual(p.vram_hot_gib, 20.8, places=1)
        self.assertAlmostEqual(p.vram_hot_gib + p.ram_overflow_gib + p.ssd_overflow_gib, fam.OFFICIAL_EXPERTS_GIB, delta=0.2)
        self.assertGreater(p.ssd_overflow_gib, 0.0)                 # experts VRAM -> RAM -> SSD
        self.assertIn("SSD", p.note)

    def test_card_limits(self):
        self.assertFalse(fit.plan(12.0, 64.0, build=OFF).eligible)   # an 8.1 GiB trunk: 16 GB cards and up
        self.assertTrue(fit.plan(16.0, 64.0, build=OFF).eligible)
        big = fit.plan(48.0, 256.0, build=OFF)
        self.assertEqual(big.dspark_mode, "on")
        self.assertEqual(big.vision_mode, "gpu")
        self.assertEqual(fit.plan(48.0, 256.0, build=OFF, vision_mode="cpu").vision_mode, "cpu")
        self.assertEqual(fit.fit_row(OFF, 32.0, 192.0)["min_vram_gb"], 16)
        self.assertEqual(fit.fit_row(OFF, 32.0, 192.0)["placement"]["vram_gb"], round(8.13 + 20.8, 1))

    def test_context_comes_down_only_when_experts_get_no_room(self):
        p = fit.plan(16.0, 64.0, build=OFF, context=1_048_576)       # 16 - 0.9 - 8.13 - 1.18 - 2.5 KV < 2 GiB of experts
        self.assertLess(p.context, 1_048_576)
        self.assertGreaterEqual(p.context, 32768)
        self.assertEqual(fit.plan(32.0, 192.0, build=OFF, context=262_144).context, 262_144)

    def test_gsq_builds_plan_as_before(self):
        p = fit.plan(32.0, 192.0, build="GSQ-RCO-IQ2_XXS")
        self.assertEqual((p.dspark_mode, p.vision_mode, p.engram_format, p.context), ("on", "gpu", "iq4_nl", 131072))
        self.assertAlmostEqual(p.vram_hot_gib, 15.9, places=1)


class OfficialLaunch(unittest.TestCase):
    def test_launch_args_use_the_official_engram_shards(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            gguf = root / fam.OFFICIAL_GGUF
            gguf.write_bytes(b"GGUF")
            off = fam.official_folder(root)
            off.mkdir()
            for n in fam.OFFICIAL_ENGRAM_SHARDS:
                (off / n).write_bytes(b"x")
            (root / fam.DSPARK_FILE).write_bytes(b"GGUF")
            (root / fam.MMPROJ_FILE).write_bytes(b"GGUF")
            (root / fam.ENGRAM_IQ4_FILE).write_bytes(b"GGUF")           # a GSQ-RCO Engram beside it is not taken
            args = fit.launch_plan(gguf, 32.0, 192.0, build=OFF)
            self.assertEqual(args[:2], ["--model", str(gguf)])
            eg = args[args.index("--engram") + 1]
            self.assertEqual(eg, ",".join(str(off / n) for n in fam.OFFICIAL_ENGRAM_SHARDS))
            self.assertEqual(args[args.index("--dspark") + 1], "auto")
            self.assertEqual(args[args.index("--vision-mode") + 1], "cpu")
            self.assertEqual(args[args.index("--max-context") + 1], str(fam.DEFAULT_CONTEXT))
            # an Engram shard still downloading: no --engram (the engine would fail on a short file)
            (off / (fam.OFFICIAL_ENGRAM_SHARDS[1] + ".part")).write_bytes(b"")
            self.assertNotIn("--engram", fit.launch_plan(gguf, 32.0, 192.0, build=OFF))


if __name__ == "__main__":
    unittest.main()
