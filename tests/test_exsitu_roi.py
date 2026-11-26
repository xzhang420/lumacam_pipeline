import unittest

import numpy as np
import pandas as pd

from lumacam_pipeline.exsitu_roi import measure_rois, summarize_repeats
from lumacam_pipeline.measurements import measure_stack


class NamedRoiTests(unittest.TestCase):
    def test_rectangle_mask_signed_counts_and_valid_zero(self):
        image = np.array([[-2, 0, 4, 100], [50, 60, 70, 80]])
        roi = {
            "name": "strip", "region": "rectangle",
            "roi": {"x_min": 0, "x_max": 3, "y_min": 0, "y_max": 1},
            "mask": np.array([[True, True, False, True], [True, True, True, True]]),
            "methods": ["median"],
        }
        result, zero = measure_rois(
            image,
            [roi, {**roi, "name": "zero", "roi": {**roi["roi"], "x_min": 1, "x_max": 2}}],
            quantity_kind="reconstructed_counts", unit="counts",
        )
        self.assertEqual(result["roi_name"], "strip")
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["mean"], -1)
        self.assertEqual(result["image_median_value"], -1)
        self.assertEqual(result["primary_method"], "median")
        self.assertEqual(result["total_counts"], -2)
        self.assertEqual(result["eligible_pixels"], 2)
        self.assertEqual(result["configured_mask_excluded_pixels"], 1)
        self.assertEqual(result["nominal_support_fraction"], 2 / 3)
        self.assertEqual(result["valid_fraction"], 1)
        self.assertEqual(result["unit"], "counts")
        self.assertEqual(zero["status"], "ok")
        self.assertEqual(zero["mean"], 0)
        self.assertEqual(zero["total_counts"], 0)
        self.assertIn("all_zero_region", zero["quality_flags"])

    def test_masks_invalid_and_imputed_pixels_keep_distinct_denominators(self):
        image = np.array([[0, -3, 5, 11, np.nan]])
        states = np.array([["valid", "valid", "imputed_reference", "invalid", "masked_out"]])
        rois = [
            {"name": "included", "active_threshold": 0, "include_imputed": True},
            {"name": "excluded", "active_threshold": 0},
        ]
        included, excluded = measure_rois(
            image, rois, quantity_kind="normalized_counts", unit="counts per reference-minute dose",
            pixel_states=states,
        )
        self.assertEqual(included["mean"], 2 / 3)
        self.assertEqual(included["active_mean"], 5)
        self.assertEqual(included["coverage_fraction"], 1 / 3)
        self.assertEqual(included["remaining_roi_pixels"], 4)
        self.assertEqual(included["valid_fraction"], 3 / 4)
        self.assertEqual(included["nominal_support_fraction"], 3 / 5)
        self.assertEqual(included["invalid_pixels"], 1)
        self.assertEqual(included["eligible_imputed_pixels"], 1)
        self.assertTrue(np.isnan(included["total_counts"]))
        self.assertEqual(excluded["mean"], -1.5)
        self.assertTrue(np.isnan(excluded["active_mean"]))
        self.assertEqual(excluded["coverage_fraction"], 0)
        self.assertEqual(excluded["valid_fraction"], 1 / 2)
        self.assertEqual(excluded["imputed_pixels"], 1)
        self.assertEqual(excluded["eligible_imputed_pixels"], 0)

    def test_counts_report_incomplete_support_without_discarding_measured_mean(self):
        image = np.array([[2, 6, 7]])
        states = {"invalid": [[False, True, False]], "masked_out": [[False, False, True]]}
        roi = {"name": "all"}
        result, = measure_rois(image, [roi], quantity_kind="reconstructed_counts",
                               unit="counts", pixel_states=states)
        self.assertEqual(result["mean"], 2)
        self.assertEqual(result["valid_fraction"], 0.5)
        self.assertEqual(result["total_counts_status"], "incomplete_roi_support")
        self.assertTrue(np.isnan(result["total_counts"]))

        states = {"incomplete_area_support": [[True, False, False]]}
        result, = measure_rois(image, [roi], quantity_kind="reconstructed_counts",
                               unit="counts", pixel_states=states)
        self.assertEqual(result["valid_fraction"], 1)
        self.assertEqual(result["total_counts_status"], "incomplete_roi_support")
        self.assertTrue(np.isnan(result["total_counts"]))
        roi["mask"] = [[False, True, True]]
        result, = measure_rois(image, [roi], quantity_kind="reconstructed_counts",
                               unit="counts", pixel_states=states)
        self.assertEqual(result["total_counts"], 13)
        self.assertEqual(result["total_counts_status"], "ok")

    def test_explicit_imputation_changes_the_mean_without_creating_count_totals(self):
        image = np.array([[0, 6, 12]])
        states = {"imputed": [[False, True, False]]}
        included, default, masked = measure_rois(
            image,
            [{"name": "imputed", "include_imputed": True}, {"name": "default"},
             {"name": "masked", "include_imputed": True, "mask": [[True, False, True]]}],
            quantity_kind="reconstructed_counts", unit="counts", pixel_states=states,
        )
        self.assertEqual(included["valid_fraction"], 1)
        self.assertEqual(included["mean"], 6)
        self.assertTrue(np.isnan(included["total_counts"]))
        self.assertFalse(default["include_imputed"])
        self.assertEqual(default["eligible_pixels"], 2)
        self.assertTrue(np.isnan(default["total_counts"]))
        self.assertEqual(masked["total_counts"], 12)

    def test_area_contribution_preserves_physical_denominator_and_fractional_area(self):
        image = np.array([[-2, 8, 4]])
        states = {"spatial_area_fraction": [[0.5, 0.25, 1]]}
        roi = {"name": "part", "mask": [[True, False, True]], "electrode_area_mm2": 6}
        row, = measure_rois(image, [roi], quantity_kind="calibrated_thickness", unit="um",
                            pixel_size_um=1000, pixel_states=states)
        self.assertEqual(row["unit"], "µm")
        self.assertEqual(row["mean"], 1)
        self.assertEqual(row["nci_mean_um"], 1)
        self.assertEqual(row["remaining_roi_area_mm2"], 1.5)
        self.assertEqual(row["electrode_area_mm2"], 6)
        self.assertEqual(row["area_normalized"], 0.5)
        self.assertEqual(row["nci_area_normalized_um"], 0.5)
        self.assertTrue(np.isnan(row["total_counts"]))
        states["invalid"] = [[True, False, False]]
        row, = measure_rois(image, [roi], quantity_kind="calibrated_thickness", unit="um",
                            pixel_size_um=1000, pixel_states=states)
        self.assertEqual(row["mean"], 4)
        self.assertTrue(np.isnan(row["area_normalized"]))
        self.assertEqual(row["area_normalized_status"], "INCOMPLETE_ROI_SUPPORT")

    def test_empty_geometry_empty_mask_and_no_valid_pixels_are_explicit(self):
        outside = {"name": "outside", "region": "circle", "roi": {"x0": 10, "y0": 10, "r0": 1}}
        masked = {"name": "masked", "mask": [[False, False]]}
        image = np.array([[np.nan, np.inf]])
        rows = measure_rois(image, [outside, masked, {"name": "invalid"}],
                            quantity_kind="reconstructed_counts", unit="counts")
        self.assertEqual([row["status"] for row in rows], ["empty_roi", "empty_roi", "no_valid_pixels"])
        for row in rows:
            self.assertTrue(np.isnan(row["mean"]))
            self.assertTrue(np.isnan(row["total_counts"]))
            self.assertEqual(row["eligible_pixels"], 0)
        self.assertEqual(rows[0]["nominal_roi_pixels"], 0)
        self.assertTrue(np.isnan(rows[0]["nominal_support_fraction"]))
        self.assertEqual(rows[1]["configured_mask_excluded_pixels"], 2)
        self.assertTrue(np.isnan(rows[1]["valid_fraction"]))
        self.assertEqual(rows[2]["valid_fraction"], 0)
        for config in (outside, masked):
            with self.subTest(config=config["name"]), self.assertRaisesRegex(ValueError, "no image pixel centres"):
                measure_stack([image], [], config)

    def test_duplicate_roi_names_and_invalid_config_are_rejected(self):
        image = np.ones((1, 1))
        with self.assertRaisesRegex(ValueError, "Duplicate ROI name"):
            measure_rois(image, [{"name": "A"}, {"name": " A "}],
                         quantity_kind="reconstructed_counts", unit="counts")
        with self.assertRaisesRegex(ValueError, "boolean mask"):
            measure_rois(image, [{"name": "A", "mask": [[0]]}],
                         quantity_kind="reconstructed_counts", unit="counts")
        with self.assertRaisesRegex(ValueError, "declared calibrated thickness"):
            measure_rois(image, [{"name": "A", "electrode_area_mm2": 1}],
                         quantity_kind="unknown", unit="um", pixel_size_um=1000)


class RepeatSummaryTests(unittest.TestCase):
    @staticmethod
    def frame(run_id, mean, **fields):
        return {
            "sample": "sample A", "variant": "v1", "roi_name": "centre", "run_id": run_id,
            "quantity_kind": "reconstructed_counts", "unit": "counts", "status": "ok",
            "mean": mean, "count_statistic": "native", "exposure_s": 10, **fields,
        }

    def test_repeat_frames_are_weighted_once_per_named_run(self):
        frame = self.frame
        table = pd.DataFrame([
            frame("run1", 0), frame("run1", 2), frame("run1", 4), frame("run2", 8),
            frame(None, 100), frame("run3", 999, status="no_valid_pixels"),
            frame("aggregate", 200, independent_run=False),
        ])
        row = summarize_repeats(table).iloc[0]
        self.assertEqual(row["status"], "ok")
        self.assertEqual(row["n_runs"], 2)
        self.assertEqual(row["n_named_runs"], 3)
        self.assertEqual(row["n_frames"], 7)
        self.assertEqual(row["n_valid_frames"], 6)
        self.assertEqual(row["n_anonymous_frames"], 1)
        self.assertEqual(row["n_nonindependent_frames"], 1)
        self.assertEqual(row["mean"], 5)
        self.assertAlmostEqual(row["run_to_run_sd"], np.sqrt(18))
        self.assertAlmostEqual(row["frame_mean"], 314 / 6)

    def test_single_run_anonymous_images_and_invalid_rows_have_no_repeat_sd(self):
        frame = self.frame
        table = pd.DataFrame([
            frame("a", 0), frame("a", 2),
            frame(None, 7, sample="anonymous single"),
            frame(" ", 3, sample="anonymous multiple"),
            frame(None, 5, sample="anonymous multiple"),
            frame("a", np.nan, sample="missing"),
            frame("b", np.inf, sample="missing"),
        ])
        result = summarize_repeats(table).set_index("sample")
        self.assertTrue(result["run_to_run_sd"].isna().all())
        self.assertEqual(result.loc["sample A", "status"], "single_named_run")
        self.assertEqual(result.loc["sample A", "mean"], 1)
        self.assertEqual(result.loc["anonymous single", "status"], "single_anonymous_image")
        self.assertEqual(result.loc["anonymous single", "frame_mean"], 7)
        self.assertEqual(result.loc["anonymous multiple", "status"], "anonymous_frames_only")
        self.assertEqual(result.loc["anonymous multiple", "frame_mean"], 4)
        self.assertTrue(np.isnan(result.loc["anonymous multiple", "mean"]))
        self.assertEqual(result.loc["missing", "status"], "no_valid_frames")
        self.assertTrue(np.isnan(result.loc["missing", "frame_mean"]))

    def test_quantity_unit_and_normalization_basis_separate_repeat_groups(self):
        frame = self.frame
        normalized = {"quantity_kind": "normalized_counts", "unit": "counts per reference-minute dose"}
        table = pd.DataFrame([
            frame("a", 1, **normalized, normalization_basis="dose A"),
            frame("b", 3, **normalized, normalization_basis="dose A"),
            frame("c", 10, **normalized, normalization_basis="dose B"),
            frame("a", 25, **normalized), frame("b", 30, **normalized),
            frame("a", 4, normalization_basis="dose A"),
            frame("b", 5, quantity_kind="normalized_counts", unit="counts",
                  normalization_basis="dose A"),
        ])
        result = summarize_repeats(table)
        self.assertEqual(len(result), 5)
        valid = result.loc[result["status"].eq("ok")].iloc[0]
        self.assertEqual(valid["normalization_basis"], "dose A")
        self.assertEqual(valid["mean"], 2)
        self.assertAlmostEqual(valid["run_to_run_sd"], np.sqrt(2))
        unknown = result.loc[result["normalization_basis"].eq("")].iloc[0]
        self.assertEqual(unknown["status"], "unverified_basis")
        self.assertEqual(unknown["n_named_runs"], 2)
        self.assertTrue(np.isnan(unknown["mean"]))
        self.assertTrue(np.isnan(unknown["frame_mean"]))
        self.assertTrue(np.isnan(unknown["run_to_run_sd"]))

    def test_counts_do_not_pool_across_unverified_or_different_acquisitions(self):
        frame = self.frame
        table = pd.DataFrame([
            frame("a", 4), frame("b", 8), frame("a", 20, exposure_s=20), frame("b", 24, exposure_s=20),
            frame("a", 100, count_statistic="mean"), frame("b", 200, count_statistic="mean"),
            frame("a", 22, exposure_s=None), frame("b", 88, exposure_s=None),
            frame(None, 104, count_statistic="unspecified", exposure_s=None),
        ])
        result = summarize_repeats(table)
        comparable = result.loc[result["status"].eq("ok")].set_index(["count_statistic", "exposure_s"])
        self.assertEqual(comparable.loc[("native", 10), "mean"], 6)
        self.assertEqual(comparable.loc[("native", 20), "mean"], 22)
        self.assertEqual(comparable.loc[("mean", 10), "mean"], 150)
        unidentified = result.loc[result["status"].eq("unverified_exposure")].set_index("count_statistic")
        self.assertTrue(unidentified["mean"].isna().all())
        self.assertTrue(unidentified["run_to_run_sd"].isna().all())
        self.assertTrue(np.isnan(unidentified.loc["native", "frame_mean"]))
        self.assertEqual(unidentified.loc["unspecified", "frame_mean"], 104)
        legacy = summarize_repeats(table.iloc[:2].drop(columns=["exposure_s", "count_statistic"])).iloc[0]
        self.assertEqual(legacy["status"], "unverified_exposure")
        self.assertTrue(np.isnan(legacy["frame_mean"]))


if __name__ == "__main__":
    unittest.main()
