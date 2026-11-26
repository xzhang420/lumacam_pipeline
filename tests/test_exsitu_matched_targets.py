"""Exercise accepted target fits and matched exposure-defined signals through CLI."""

from collections import defaultdict
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import tifffile

from test_exsitu_resolution import BOUNDS, FWHM_FACTOR, synthetic


SRC = Path(__file__).resolve().parents[1] / "src"


class ExsituMatchedTargetTests(unittest.TestCase):
    def test_retained_counts_per_second_and_width_matched_by_frame_then_run(self):
        with TemporaryDirectory() as temporary:
            folder = Path(temporary)
            targets = [
                {"name": "circle", "type": "circle", "bounds": BOUNDS},
                {"name": "edge", "type": "edge", "bounds": [BOUNDS[0] + 54, BOUNDS[1], BOUNDS[2] + 54, BOUNDS[3]],
                 "exclude_bounds": [[64, 1, 66, 47]]},
            ]
            variants = {"a": (0.85, 1500), "b": (1.55, 2400)}
            frames = (("run-1", "frame-1", 30), ("run-1", "frame-2", 45), ("run-2", "frame-1", 55))
            expected = {}
            recipe = {"schema_version": 1, "targets": targets, "samples": []}
            for variant, (sigma, bright) in variants.items():
                records = []
                for i, (run, frame, exposure) in enumerate(frames):
                    image = np.column_stack([
                        synthetic("circle", sigma, seed=201 + i, bright=bright + 100 * i),
                        synthetic("edge", sigma, seed=211 + i, bright=bright + 100 * i),
                    ]).astype(np.uint16)
                    name = f"{variant}-{run}-{frame}.tiff"
                    tifffile.imwrite(folder / name, image, metadata=None)
                    records.append(dict(path=name, run_id=run, frame_id=frame, exposure_s=exposure))
                    for target in targets:
                        x0, y0, x1, y1 = target["bounds"]
                        counts = image[y0:y1, x0:x1].sum(dtype=np.int64)
                        if target["type"] == "edge":
                            counts -= image[1:47, 64:66].sum(dtype=np.int64)
                        expected[variant, run, frame, target["name"]] = (int(counts), exposure)
                recipe["samples"].append({
                    "sample": "paired pattern", "variant": variant, "cohort_id": "paired exposures",
                    "quantity_kind": "reconstructed_counts", "count_statistic": "native", "unit": "counts",
                    "pixel_size_um": 2.5, "scale_basis": "synthetic 2.5 μm grid", "images": records,
                })
            recipe_path = folder / "comparison.json"
            recipe_path.write_text(json.dumps(recipe), encoding="utf-8")
            output = folder / "analysis"
            cmd = [sys.executable, "-m", "lumacam_pipeline", "exsitu", "--recipe", str(recipe_path), "--output", str(output)]
            env = {**os.environ, "PYTHONPATH": str(SRC), "OPENBLAS_NUM_THREADS": "1", "MPLBACKEND": "Agg",
                   "MPLCONFIGDIR": str(folder / "matplotlib"), "PYTHONDONTWRITEBYTECODE": "1"}
            validation = subprocess.run([*cmd, "--validate-only"], env=env, capture_output=True, text=True, check=False)
            self.assertEqual(validation.returncode, 0, validation.stderr + validation.stdout)
            readiness = json.loads(validation.stdout)
            self.assertEqual(readiness["status"], "ready")
            self.assertEqual(len(readiness["fit_statuses"]), len(expected))
            self.assertTrue(all(row["status"] == "ok" for row in readiness["fit_statuses"]), readiness)
            self.assertFalse(output.exists())
            run = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
            self.assertEqual(run.returncode, 0, run.stderr + run.stdout)
            result = json.loads(run.stdout)
            self.assertEqual(result["status"], "complete")
            self.assertEqual(result["images"], 6)

            means = defaultdict(list)
            supports = defaultdict(set)
            with Path(result["artifacts"]["target_fits"]).open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), len(expected))
            for row in rows:
                variant, run_id, frame_id, target_name = (row[k] for k in ("variant", "run_id", "frame_id", "target"))
                counts, exposure = expected[variant, run_id, frame_id, target_name]
                with self.subTest(variant=variant, run=run_id, frame=frame_id, target=target_name):
                    self.assertEqual(row["status"], "ok")
                    self.assertEqual(row["comparison_status"], "matched")
                    self.assertEqual(float(row["retained_counts"]), counts)
                    self.assertEqual(float(row["exposure_s"]), exposure)
                    self.assertAlmostEqual(float(row["counts_per_second"]), counts / exposure)
                    px_width = float(row["fwhm_px"])
                    physical_width = float(row["fwhm_um"])
                    self.assertAlmostEqual(px_width, FWHM_FACTOR * variants[variant][0], delta=0.10)
                    self.assertAlmostEqual(physical_width, 2.5 * px_width)
                    self.assertGreater(float(row["fwhm_local_error_px"]), 0)
                    self.assertAlmostEqual(float(row["fwhm_local_error_um"]), 2.5 * float(row["fwhm_local_error_px"]))
                    means[variant, run_id, target_name].append((counts / exposure, physical_width))
                    supports[target_name].add(row["support_id"])
            self.assertTrue(all(len(ids) == 1 and "" not in ids for ids in supports.values()))

            with Path(result["artifacts"]["matched_signal_runs"]).open(encoding="utf-8", newline="") as stream:
                matched = {(r["variant"], r["run_id"], r["target"]): r for r in csv.DictReader(stream)}
            self.assertEqual(matched.keys(), means.keys())
            for key, measurements in means.items():
                row = matched[key]
                rate, width = np.mean(measurements, axis=0)
                self.assertEqual(row["signal_unit"], "counts/s")
                self.assertEqual(row["width_unit"], "µm")
                self.assertEqual(int(row["n_frames"]), len(measurements))
                self.assertAlmostEqual(float(row["signal"]), rate)
                self.assertAlmostEqual(float(row["fwhm"]), width)


if __name__ == "__main__":
    unittest.main()
