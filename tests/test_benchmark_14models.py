"""End-to-end verification tests for the 14-model microcalcification segmentation benchmark."""
from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = REPO_ROOT / "benchmark"
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import bench
import metrics

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_HDOG_DEPS = (
    importlib.util.find_spec("skimage") is not None
    and importlib.util.find_spec("cv2") is not None
)

EXPECTED_14_MODELS = {
    "unet", "nnunet2d", "frunet", "efficientnet_b5", "mammo_clip_b5",
    "swin_t", "swinunet", "medsam_b", "dinov3_s", "dinov3_l",
    "dinounet_s", "dinounet_l", "deepmica", "hdogreg",
}


class Benchmark14ModelsTests(unittest.TestCase):
    def test_validate_splits_and_checksums(self):
        res = subprocess.run(
            [sys.executable, "-B", str(REPO_ROOT / "scripts" / "validate_splits.py")],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, f"validate_splits.py failed:\n{res.stdout}\n{res.stderr}")
        self.assertIn("PASS: metadata checksums and split membership", res.stdout)

    def test_benchmark_config_and_fivefold_loader(self):
        b = bench.Benchmark(REPO_ROOT / "pyproject.example.toml")
        self.assertEqual(len(b.models), 12)
        self.assertEqual(set(b.models) | {"deepmica", "hdogreg"}, EXPECTED_14_MODELS)
        self.assertEqual(b.model_recipe("swinunet")["patch"], 224)
        self.assertEqual(b.model_recipe("swinunet")["stride"], 112)
        self.assertEqual(b.model_recipe("unet")["patch"], 256)

        folds, expert, hashes = b.splits()
        self.assertEqual(len(folds), 5)
        self.assertEqual([len(folds[f][1]) for f in range(1, 6)], [44, 52, 43, 48, 50])
        self.assertEqual(sum(len(folds[f][1]) for f in range(1, 6)), 237)
        self.assertEqual(len(expert), 26)
        self.assertEqual(len(hashes), 13)

    def test_pixel_and_component_metrics(self):
        gt = np.zeros((64, 64), dtype=bool)
        pred = np.zeros((64, 64), dtype=bool)
        gt[10:14, 10:14] = True
        pred[10:14, 10:14] = True
        gt[30:34, 30:34] = True
        pred[50:52, 50:52] = True

        px = metrics.pixels(gt, pred)
        comp = metrics.dense_components(gt, pred)
        self.assertEqual((px["tp"], px["fp"], px["fn"]), (16, 4, 16))
        self.assertAlmostEqual(px["iou"], 16 / 36, places=9)
        self.assertEqual(comp["components"], 2)
        self.assertEqual(comp["matched"], 1)
        self.assertEqual(comp["unmatched"], 1)
        self.assertEqual(comp["coverage"], [1, 1, 1, 1])

    def test_14model_tables_integrity(self):
        summary_csv = REPO_ROOT / "data" / "contour_quality_14models_summary.csv"
        with summary_csv.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual({r["model_key"] for r in rows}, EXPECTED_14_MODELS)

        overall_csv = REPO_ROOT / "data" / "speck_patterns_14models" / "overall-by-label-type.csv"
        with overall_csv.open(encoding="utf-8-sig") as f:
            orows = list(csv.DictReader(f))
        self.assertEqual({r["model"] for r in orows}, EXPECTED_14_MODELS)

    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed in lightweight CI")
    def test_unet_cpu_smoke_and_native_tiling(self):
        res = subprocess.run(
            [
                sys.executable, "-B", str(BENCH_DIR / "bench.py"),
                "--config", str(REPO_ROOT / "pyproject.example.toml"),
                "smoke", "--model", "unet", "--device", "cpu",
                "--microbatch", "2", "--inference-batch", "2",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, f"CPU smoke failed:\n{res.stdout}\n{res.stderr}")
        payload = json.loads(res.stdout)
        self.assertEqual(payload["model"], "unet")
        self.assertTrue(np.isfinite(payload["loss"]))

    @unittest.skipUnless(HAS_HDOG_DEPS, "scikit-image/opencv not installed in lightweight CI")
    def test_hdog_multiscale_blob_detector(self):
        from specialists import hdog
        img = np.zeros((96, 96), dtype=np.float64)
        img[:, 16:] = 0.20
        yy, xx = np.ogrid[:96, :96]
        spot = np.exp(-((yy - 48) ** 2 + (xx - 56) ** 2) / (2.0 * 1.6 ** 2))
        img = np.clip(img + 0.55 * spot, 0.0, 1.0)
        blob, breast, _, no_peaks = hdog.proposals(img)
        self.assertFalse(no_peaks)
        self.assertEqual(blob.shape, img.shape)
        self.assertEqual(breast.shape, img.shape)
        self.assertTrue(bool(blob[48, 56]))


if __name__ == "__main__":
    unittest.main()
