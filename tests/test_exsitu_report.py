import re
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from lumacam_pipeline.exsitu_report import draw_fit, draw_overlay, publish_report
from lumacam_pipeline.exsitu_roi import measure_rois, summarize_repeats


def _fit_row(sample, run, frame, width, **fields):
    return {
        "sample": sample, "variant": "5to1000", "run_id": run, "frame_id": frame,
        "cohort_id": "cohort 1", "target": "circle 1", "target_definition": "circle-window",
        "type": "circle", "method": "test fit", "quantity_kind": "reconstructed_counts",
        "unit": "counts", "normalization_basis": "reconstructed_counts",
        "pixel_size_um": None, "scale_basis": None,
        "fwhm_px": width, "fwhm_um": None, "retained_counts": 1000, "counts_per_second": 100,
        "exposure_s": 10, "status": "ok", "comparison_status": "matched", "support_id": "pixel-mask",
        "reason": "", **fields,
    }


def _matched_fixture():
    return [
        _fit_row(sample, run, frame, width + offset, retained_counts=1000 + offset * 100,
                 counts_per_second=100 + offset * 10)
        for sample, offset in (("Sample alpha", 0), ("Sample beta", 1))
        for run, frame, width in (("r1", "a", 1), ("r1", "b", 3), ("r2", "a", 8))
    ]


class ExsituReportTests(unittest.TestCase):
    def test_roi_comparison_uses_matching_geometry_exposure_and_scale(self):
        measurements = [
            ("Alpha", "r1", 4, "native, 10 s", "roi-a", 1),
            ("Alpha", "r2", 8, "native, 10 s", "roi-a", 1),
            ("Beta", None, 9, "native, 10 s", "roi-a", 1),
            ("Other exposure", "r1", 12, "native, 20 s", "roi-a", 1),
            ("Other geometry", "r1", 14, "native, 10 s", "roi-b", 1),
            ("Other scale", "r1", 16, "native, 10 s", "roi-a", 2),
            ("Exposure unspecified 1", "r1", 100, "mean, exposure unspecified", "roi-a", 1),
            ("Exposure unspecified 2", "r1", 200, "mean, exposure unspecified", "roi-a", 1),
        ]
        records = []
        for sample, run, value, basis, geometry, scale in measurements:
            row, = measure_rois(np.full((3, 3), value), [{"name": "whole"}],
                                quantity_kind="reconstructed_counts", unit="counts")
            statistic, exposure = basis.split(", ")
            records.append({**row, "sample": sample, "variant": "counts", "run_id": run,
                            "normalization_basis": "reconstructed_counts", "acquisition_basis": basis,
                            "roi_definition": geometry, "pixel_size_um": scale, "count_statistic": statistic,
                            "exposure_s": None if exposure == "exposure unspecified" else float(exposure.split()[0])})
        frames = pd.DataFrame(records)
        basis_keys = ["acquisition_basis", "roi_definition", "pixel_size_um"]
        summary = pd.concat([summarize_repeats(group).assign(**dict(zip(basis_keys, keys)))
                             for keys, group in frames.groupby(basis_keys)], ignore_index=True)
        with tempfile.TemporaryDirectory() as folder:
            stage = Path(folder)
            artifacts = publish_report(stage, frames, summary, pd.DataFrame(), [])
            figures = [path for label, path in artifacts.items() if label.startswith("figure_")]
            self.assertEqual(figures, ["figures/roi_mean_comparison_001.png"])
            text = (stage / artifacts["overview_md"]).read_text()
            self.assertIn("Acquisition basis native, 10 s.", text)
            self.assertIn("Open points summarize eligible images", text)

    def test_width_signal_matches_frames_and_averages_within_each_run(self):
        signals = pd.DataFrame([
            *_matched_fixture(),
            _fit_row("Review", "r1", "a", 20, status="review", reason="structured residuals",
                     comparison_status="fit_requires_review", target="circle 2"),
            _fit_row("Review", "r2", "a", None, status="failed", reason="parameter bound",
                     comparison_status="fit_requires_review", target="circle 2", nonfinite_pixels=3),
            _fit_row("Scale changes", "r1", "a", 9, pixel_size_um=2, fwhm_um=18, scale_basis="calibration 1"),
            _fit_row("Basis changes", "r1", "a", 10, normalization_basis="other count basis"),
            _fit_row("Sample alpha", "dependent aggregate", "a", 100, independent_run=False,
                     target="circle 3", comparison_status="single_series"),
            _fit_row("Sample alpha", "r1", "a", 8, target="circle 3", comparison_status="single_series"),
        ])
        with tempfile.TemporaryDirectory() as folder:
            stage = Path(folder)
            artifacts = publish_report(stage, pd.DataFrame(), pd.DataFrame(), signals, [])
            match = pd.read_csv(stage / artifacts["matched_signal_runs"])
            runs = match.set_index(["sample", "run_id"])
            self.assertEqual(len(runs), 4)
            self.assertEqual(runs.loc[("Sample alpha", "r1"), "n_frames"], 2)
            self.assertEqual(runs.loc[("Sample alpha", "r1"), "fwhm"], 2)
            self.assertEqual(runs.loc[("Sample alpha", "r1"), "signal"], 100)
            self.assertEqual(runs.loc[("Sample beta", "r2"), "signal"], 110)
            self.assertEqual(set(runs["signal_unit"]), {"counts/s"})
            self.assertEqual(set(runs["width_unit"]), {"px"})
            fits = pd.read_csv(stage / artifacts["target_fits"])
            self.assertEqual(len(fits), len(signals))
            self.assertEqual(fits.loc[fits["status"].eq("failed"), "reason"].item(), "parameter bound")
            summary = pd.read_csv(stage / artifacts["target_summary"])
            alpha = summary.loc[summary["sample"].eq("Sample alpha") & summary["target"].eq("circle 1")].iloc[0]
            self.assertEqual(alpha["width_mean"], 5)
            self.assertAlmostEqual(alpha["width_run_sd"], np.sqrt(18))
            self.assertEqual(alpha["width_frame_mean"], 4)
            review = summary.loc[summary["sample"].eq("Review")].iloc[0]
            self.assertEqual(review["status"], "no_accepted_widths")
            self.assertEqual(review["n_partial_support"], 1)
            self.assertEqual(review["qc_reasons"], "structured residuals | parameter bound")
            dependent = summary.loc[summary["target"].eq("circle 3")].iloc[0]
            self.assertEqual(dependent["n_runs"], 1)
            self.assertEqual(dependent["width_mean"], 8)
            self.assertTrue(np.isnan(dependent["width_run_sd"]))
            self.assertTrue((stage / artifacts["overview_pdf"]).read_bytes().startswith(b"%PDF"))
            text = (stage / artifacts["overview_md"]).read_text()
            self.assertIn("1 compatible group", text)
            self.assertIn("1 estimate for review and 1 failed fit", text)
            self.assertIn("figures/matched_width_signal_001.png", text)

    def test_unmatched_support_withholds_plot_and_preserves_frame_rows(self):
        rows = _matched_fixture()
        rows[-1]["support_id"] = "different retained pixels"
        with tempfile.TemporaryDirectory() as folder:
            stage = Path(folder)
            artifacts = publish_report(stage, pd.DataFrame(), pd.DataFrame(), pd.DataFrame(rows), [])
            self.assertNotIn("matched_signal_runs", artifacts)
            self.assertFalse(any(key.startswith("figure_") for key in artifacts))
            self.assertEqual(len(pd.read_csv(stage / artifacts["target_fits"])), 6)

    def test_unknown_exposure_keeps_fit_counts_without_signal_plot(self):
        rows = _matched_fixture()
        for row in rows:
            row["exposure_s"] = row["counts_per_second"] = None
        with tempfile.TemporaryDirectory() as folder:
            stage = Path(folder)
            artifacts = publish_report(stage, pd.DataFrame(), pd.DataFrame(), pd.DataFrame(rows), [])
            self.assertNotIn("matched_signal_runs", artifacts)
            fits = pd.read_csv(stage / artifacts["target_fits"])
            self.assertEqual(fits["retained_counts"].tolist(), [1000] * 3 + [1100] * 3)
            self.assertTrue(fits["counts_per_second"].isna().all())

    def test_roi_only_with_long_names_and_all_invalid_rows(self):
        image = np.full((5, 5), np.nan)
        roi = {"name": "invalid frame " + "W" * 120, "region": "whole"}
        frame_rows = measure_rois(image, [roi], quantity_kind="reconstructed_counts", unit="counts")
        table = pd.DataFrame([
            {**frame_rows[0], "sample": f"Sample {index:02d} " + "W" * 120,
             "variant": "5to1000", "run_id": None}
            for index in range(25)
        ])
        with tempfile.TemporaryDirectory() as folder:
            stage = Path(folder)
            illustration = draw_overlay(
                stage, 0, table.iloc[0]["sample"], "5to1000", image, [roi], None,
                unit="counts", source_label="frame_001.tiff",
            )
            summary = summarize_repeats(table).assign(acquisition_basis="mean, exposure unspecified")
            artifacts = publish_report(stage, table, summary, pd.DataFrame(), [illustration])
            self.assertNotIn("target_fits", artifacts)
            self.assertTrue((stage / artifacts["figure_001"]).read_bytes().startswith(b"\x89PNG"))
            self.assertGreater(len(re.findall(rb"/Type /Page\b", (stage / "overview.pdf").read_bytes())), 4)
            text = (stage / "overview.md").read_text()
            self.assertIn("0/25 image–ROI rows", text)
            self.assertIn("No valid frames", text)
            self.assertIn(roi["name"], text)
            self.assertIn("Source frame_001.tiff. Image values are in counts.", text)
            self.assertIn("Acquisition basis mean, exposure unspecified.", text)

    def test_target_profile_and_failed_fit_render_as_distinct_figures(self):
        counts = np.arange(24, dtype=float).reshape(4, 6)
        keep = np.ones_like(counts, dtype=bool)
        keep[:, -1] = False
        diagnostic = {
            "observed": counts, "mask": keep, "expected": counts + .5,
            "residual": counts - (counts + .5), "distance_px": np.tile(np.arange(-2, 3), 4),
            "counts": counts[keep], "predicted": counts[keep] + .5,
        }
        passing = {"name": "Edge A", "status": "ok", "reason": ""}
        failed = {"name": "Edge B", "status": "failed", "reason": "insufficient transition support"}
        with tempfile.TemporaryDirectory() as folder:
            stage = Path(folder)
            first = draw_fit(stage, 0, 0, "Sample", "5to1000", passing, diagnostic,
                             source_label="frame_001.tiff (r1)")
            second = draw_fit(stage, 0, 1, "Sample", "5to1000", failed, {})
            self.assertTrue((stage / first[1]).is_file())
            self.assertTrue((stage / second[1]).is_file())
            self.assertIn("Source frame_001.tiff (r1).", first[0])
            self.assertIn("insufficient transition support", second[0])


if __name__ == "__main__":
    unittest.main()
