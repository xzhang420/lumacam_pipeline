"""Producer round trips and scientific identity checks for ex situ inputs."""

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from astropy.io import fits
import numpy as np
import tifffile

from lumacam_pipeline import dose_normalization
from lumacam_pipeline.exsitu_analysis import run_exsitu
from lumacam_pipeline.exsitu_sources import frames
from lumacam_pipeline.handover import MANIFEST, file_digest, load_processed_images
from lumacam_pipeline.section import PipelineSession, SectionState
from lumacam_pipeline.sections.images import ImageLoadSection


class ExsituSourcesTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def _publication(self, name, method, **options):
        source_root = self.root / "raw"
        source_root.mkdir(exist_ok=True)
        products, windows = [], []
        start = datetime(2026, 1, 1, tzinfo=timezone.utc)
        for index in range(4):
            path = source_root / f"frame_{index}.tiff"
            moment = start + timedelta(seconds=index * 10)
            tifffile.imwrite(path, np.full((4, 4), index + 1, dtype=np.uint16), metadata=None,
                             description=f"AcquisitionTime:{moment.isoformat()}")
            products.append(SimpleNamespace(path=path, run=f"run{index}", aggregate=False))
            windows.append([{"start": moment, "end": moment + timedelta(seconds=3)}])
        result = self.root / name
        session = PipelineSession([ImageLoadSection()], {
            "workflow": {"role": "processing", "scientific_policy": "v3"},
            "project": {"variant": "synthetic"},
            "corrections": {"enabled": False},
            "background": {"enabled": False},
            "reports": {"enabled": False},
            "images": {
                "frames_per_merge": 2, "merge_method": method, "spatial_pixel_merge": 1,
                "pixel_size_um": 2.5, "quantity_kind": "reconstructed_counts", "unit": "counts",
                **options,
            },
        }, preset="exsitu")
        for key, value in {
            "dataset": SimpleNamespace(run=lambda _: None), "source_products": products,
            "experiment": "fixture", "results_dir": result, "image_exposure_windows": windows,
        }.items():
            session.artifacts.put(key, value, "fixture")
        outcome = session.run("images")
        self.assertEqual(outcome.state, SectionState.COMPLETED, outcome.message)
        manifest = result / MANIFEST
        return manifest, json.loads(manifest.read_text(encoding="utf-8"))

    def test_published_frames_require_exact_support_aggregation_and_duration(self):
        manifest, payload = self._publication("published", "sum")
        raw_manifest = manifest.read_bytes()
        manifest_recipe = {"manifest": str(manifest), "quantity_kind": "reconstructed_counts", "count_statistic": "sum"}
        from_manifest = list(frames(manifest_recipe, self.root))
        paths = [row[0] for row in from_manifest]
        self.assertEqual([row[1]["exposure_s"] for row in from_manifest], [6, 6])
        self.assertTrue(all("run_id" not in row[1] for row in from_manifest))
        self.assertEqual([row[4]["recorded_count_statistic"] for row in from_manifest], ["sum", "sum"])
        self.assertEqual([row[4]["pixel_size_um"] for row in from_manifest], [2.5, 2.5])
        self.assertEqual([row[5]["quantity_evidence"] for row in from_manifest], ["published_manifest"] * 2)
        self.assertEqual([row[5]["companions"][0]["sha256"] for row in from_manifest],
                         [frame["support"]["sha256"] for frame in payload["frames"]])
        self.assertEqual([row[2].mean() for row in from_manifest], [3, 7])
        selected_recipe = {
            "images": [{"path": str(path), "run_id": f"declared{index}"} for index, path in enumerate(paths)],
            "quantity_kind": "reconstructed_counts", "count_statistic": "sum",
        }
        with patch("lumacam_pipeline.exsitu_sources.load_processed_images", wraps=load_processed_images) as loader:
            from_paths = list(frames(selected_recipe, self.root))
            self.assertEqual(loader.call_count, 1)
        self.assertEqual([row[1]["run_id"] for row in from_paths], ["declared0", "declared1"])
        self.assertEqual([row[5]["manifest_sha256"] for row in from_paths], [file_digest(manifest)] * 2)
        selected_recipe["images"][0]["exposure_s"] = 13
        with self.assertRaisesRegex(ValueError, "exposure_s"):
            list(frames(selected_recipe, self.root))
        del selected_recipe["images"][0]["exposure_s"]
        with self.assertRaisesRegex(ValueError, "count_statistic"):
            list(frames(dict(selected_recipe, count_statistic="native"), self.root))

        for field, value, message in (
            ("count_window_binding", {"derived_tiff_sha256": "0" * 64}, "count_window_binding"),
            ("total_effective_exposure_s", 13, "total_effective_exposure_s"),
        ):
            with self.subTest(field=field):
                changed = json.loads(raw_manifest)
                changed["frames"][0][field] = value
                manifest.write_text(json.dumps(changed), encoding="utf-8")
                for recipe in (manifest_recipe, selected_recipe):
                    with self.assertRaisesRegex(ValueError, message):
                        list(frames(recipe, self.root))
        changed = json.loads(raw_manifest)
        changed["unit"] = "µm"
        manifest.write_text(json.dumps(changed, ensure_ascii=False), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Conflicting unit"):
            list(frames(selected_recipe, self.root))
        manifest.write_bytes(raw_manifest)
        support_path = manifest.parent.parent / payload["frames"][0]["support"]["path"]
        support_path.write_bytes(b"replaced validity sidecar")
        with self.assertRaisesRegex(ValueError, "support changed"):
            list(frames(selected_recipe, self.root))

    def test_averaged_products_and_loose_evidence_are_not_native_counts(self):
        manifest, _ = self._publication("average", "mean", spatial_pixel_merge=2)
        recipe = {"manifest": str(manifest), "quantity_kind": "reconstructed_counts"}
        averaged = list(frames(recipe, self.root))
        self.assertTrue(all("exposure_s" not in row[1] for row in averaged))
        self.assertEqual(averaged[0][4]["recorded_count_statistic"], "mean")
        self.assertIn("spatial_average", averaged[0][4]["count_transforms"])
        self.assertEqual(averaged[0][4]["pixel_size_um"], 5)
        self.assertEqual(averaged[0][5]["recorded_effective_exposure_s"], 6)
        with self.assertRaisesRegex(ValueError, "count_statistic"):
            list(frames(dict(recipe, count_statistic="native"), self.root))

        image = self.root / "corrected.tiff"
        correction = {"ReferenceThicknessUm": 3.0, dose_normalization.FIELD: dose_normalization.basis(120)}
        tifffile.imwrite(image, np.ones((4, 4), dtype=np.uint16), description=json.dumps(correction),
                         metadata=None, extratags=[(65004, "d", 1, 3.0, False)])
        chosen = {"images": [{"path": "  corrected.tiff  "}], "quantity_kind": "calibrated_thickness"}
        result, = list(frames(chosen, self.root))
        self.assertEqual(result[4]["reference_thickness_um"], 3.0)
        self.assertNotIn("quantity_kind", result[4])
        self.assertEqual(result[5]["quantity_evidence"], "recipe_only")
        with self.assertRaisesRegex(ValueError, "Normalized dose evidence"):
            list(frames(dict(chosen, quantity_kind="reconstructed_counts"), self.root))
        specimen = {
            **chosen, "sample": "s", "variant": "v", "unit": "µm",
            "calibration": {"reference_thickness_um": 2.0, "basis": "existing reference standard"},
            "rois": [{"name": "sample", "region": "whole"}],
        }
        declared = self.root / "declared.json"
        config = {"schema_version": 1, "samples": [specimen]}
        declared.write_text(json.dumps(config), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Recorded reference thickness disagrees"):
            run_exsitu(declared, self.root / "output", validate_only=True)
        specimen["calibration"]["reference_thickness_um"] = 3.0
        declared.write_text(json.dumps(config), encoding="utf-8")
        self.assertEqual(run_exsitu(declared, self.root / "output", validate_only=True)["status"], "ready")
        tifffile.imwrite(image, np.ones((4, 4), dtype=np.uint16), description="ReferenceThicknessUm:3.0",
                         metadata=None, extratags=[(65004, "d", 1, 4.0, False)])
        with self.assertRaisesRegex(ValueError, "Conflicting reference_thickness_um"):
            list(frames(chosen, self.root))

    def test_fits_primary_aliases_share_a_canonical_index(self):
        path = self.root / "planes.fits"
        fits.HDUList([fits.PrimaryHDU(np.ones((2, 2))), fits.ImageHDU(np.zeros((2, 2)))]).writeto(path)
        selected = {"images": [{"path": path.name, "fits_hdu": value} for value in (0, "PRIMARY", 1, -1)]}
        loaded = list(frames(selected, self.root))
        self.assertEqual([row[5]["resolved_hdu"] for row in loaded], [0, 0, 1, 1])


if __name__ == "__main__":
    unittest.main()
