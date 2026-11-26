import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import tifffile

from lumacam_pipeline.legacy_backend.operando_data import correct_and_save_tiff
from lumacam_pipeline.handover import publish_processed_dataset
from lumacam_pipeline.reports import _processed
from lumacam_pipeline.section import PipelineSession, SectionState
from lumacam_pipeline.sections.images import AveragingSection, ImageMeasurementSection
from lumacam_pipeline.visualization import open_visualization
from lumacam_pipeline.visualization_gui import VisualizationGUI

from test_ob_footprint_support import MARKER, STAMP, masks


class OBConsumerTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        raw = self.root / "raw.tiff"
        tifffile.imwrite(raw, np.array([[2., 100.], [75., 76.]], dtype=np.float32))
        self.corrected = self.root / "corrected.tiff"
        measured = np.array([[1, 0], [0, 0]], bool)
        estimated = np.array([[0, 1], [0, 0]], bool)
        correct_and_save_tiff(raw, self.corrected, 1., STAMP, reference_image=np.ones((2, 2)),
                              scientific_policy="v3", reference_footprint=masks(measured, measured, estimated),
                              footprint_metadata=MARKER)

    def view(self):
        return open_visualization(self.corrected, preset="operando_nci", config={
            "input":{"unit":"um", "pixel_size_um":100.},
            "reports":{"enabled":False},
            "nci_plating_metrics":{"enabled":True, "roi":{"x0":.5, "y0":.5, "r0":1.}},
        })

    def test_operando_notebook_plating_metrics_follow_coverage_and_record_it(self):
        view = self.view()
        for policy, count, mean, threshold in (("measured", 1, 2., .1), ("include_exploratory", 2, 51., 5.)):
            view.configure("image_measurements", ob_support_policy=policy)
            outcome = view.run("nci_plating_metrics")
            self.assertEqual(outcome.state, SectionState.COMPLETED, outcome.message)
            row = pd.read_csv(outcome.outputs["plating_metrics_path"]).iloc[0]
            self.assertEqual(row["ob_support_policy"], policy)
            self.assertEqual(row["nominal_anode_area_px"], 4)
            self.assertEqual(row["ob_eligible_pixels"], count)
            self.assertEqual(row["ob_inferred_pixels_included"], count - 1)
            self.assertEqual(row["ob_eligible_inferred_pixels_excluded"], 2 - count)
            self.assertAlmostEqual(row["ob_eligible_area_mm2"], .01 * count)
            self.assertAlmostEqual(row["ob_eligible_fraction"], count / 4)
            self.assertEqual(row["mean_nominal"], mean)
            self.assertEqual(row["threshold_value"], threshold)
            self.assertEqual(row["active_fraction_of_eligible"], 1/count)
            self.assertTrue(np.isnan(row["f_plate"]))
            self.assertTrue(np.isnan(row["sum_nominal"]))
            self.assertIn("Positive-rectified", row["ob_mean_basis"])
            record = view.artifacts.require("evidence_records")["nci_plating_metrics"]
            export = json.loads((view.artifacts.require("results_dir") / record["path"]).read_text())
            self.assertEqual(export["context"]["settings"]["image_measurements"]["ob_support_policy"], policy)

    def test_invalid_plating_policies_fail_before_reduction(self):
        view = self.view()
        section = view.sections["nci_plating_metrics"]
        with patch("lumacam_pipeline.sections.nci.backends.nci_plots") as backend:
            for invalid_policy in ("legacy", "exploratory", None, ["measured"]):
                view.config["image_measurements"]["ob_support_policy"] = invalid_policy
                with self.subTest(policy=invalid_policy), self.assertRaisesRegex(ValueError, "OB support policy"):
                    section.run(view, view.section_config("nci_plating_metrics"))
        backend.assert_not_called()
        self.assertFalse(list(view.artifacts.require("results_dir").rglob("plating_metrics_*.csv")))

    def test_plating_counts_only_otherwise_eligible_inferred_pixels_as_excluded(self):
        view = self.view()
        state = view.artifacts.require("image_pixel_states")[0]
        state["imputed"] = np.array([[False, True], [False, False]])
        view.configure("image_measurements", ob_support_policy="measured", include_imputed=False)
        outcome = view.run("nci_plating_metrics")
        self.assertEqual(outcome.state, SectionState.COMPLETED, outcome.message)
        row = outcome.outputs["plating_metrics_table"].iloc[0]
        self.assertEqual(row["ob_eligible_pixels"], 1)
        self.assertEqual(row["ob_inferred_pixels_included"], 0)
        self.assertEqual(row["ob_eligible_inferred_pixels_excluded"], 0)

    def test_direct_measurement_section_dispatches_to_footprint_support(self):
        view = self.view()
        session = PipelineSession([ImageMeasurementSection()], {"workflow":{"scientific_policy":"v3"},
                                  "image_measurements":{"region":"whole"}})
        for name in ("image_stack", "image_times", "image_pixel_states", "image_quantity", "image_unit"):
            session.artifacts.put(name, view.artifacts.require(name), "dataset")
        outcome = session.run("image_measurements")
        self.assertEqual(outcome.state, SectionState.COMPLETED, outcome.message)
        self.assertEqual(outcome.outputs["image_metric_values"], [2.])
        self.assertEqual(outcome.outputs["image_metrics_table"].iloc[0]["ob_extension_inclusive_mean"], 51.)

    def test_preview_region_hides_inferred_support_and_declares_policy(self):
        gui = VisualizationGUI(preset="operando_nci")
        gui.session = self.view()
        with patch.object(gui, "_sync"), patch.object(gui, "_show_error") as error, patch.object(gui, "display") as display:
            gui.preview_region()
        error.assert_not_called()
        display.assert_called_once()
        axis = display.call_args.args[0].axes[0]
        self.assertTrue(np.ma.is_masked(axis.images[0].get_array()[0, 1]))
        self.assertIn("measured OB", axis.get_title())

    def test_center_fit_withholds_incomplete_measured_images_in_exploratory_view(self):
        gui = VisualizationGUI(preset="operando_nci")
        gui.session = self.view()
        gui.session.configure("image_measurements", ob_support_policy="include_exploratory")
        gui.region.value = "circle"
        with patch.object(gui, "_sync"), patch.object(gui, "_show_error") as error, patch(
                "lumacam_pipeline.geometry.estimate_electrode_center") as estimate:
            gui.estimate_center()
        estimate.assert_not_called()
        error.assert_called_once()
        self.assertIn("fully measured, non-imputed", str(error.call_args.args[0]))

    def test_processing_report_uses_measured_only_average_statistics(self):
        view = self.view()
        root = self.root / "processed"
        (root / "processing").mkdir(parents=True)
        (root / "processing/config_used.ini").write_text("")
        (root / "processing/recipes.json").write_text("{}")
        session = PipelineSession([], {"workflow":{"scientific_policy":"v3"}})
        for name in ("image_stack", "image_times", "image_pixel_states", "image_quantity", "image_paths"):
            session.artifacts.put(name, view.artifacts.require(name), "dataset")
        for name, value in {"results_dir":root, "experiment":"demo", "image_source_groups":[[{"ob_footprint":MARKER}]]}.items():
            session.artifacts.put(name, value, "test")
        average = AveragingSection().run(session, {}).outputs["average_image_path"]
        session.artifacts.put("average_image_path", average, "average")
        publish_processed_dataset(session)
        rendered = self.root / "report_work"
        rendered.mkdir()
        report = _processed(root, rendered)
        self.assertEqual(dict(report.facts)["Average-image pixel min / mean / max"], "2 / 2 / 2 (stored image units; 1 measured OB pixels)")
        Path(str(average) + ".validity.npz").unlink()
        report = _processed(root, rendered)
        self.assertNotIn("Average-image pixel min / mean / max", dict(report.facts))
        self.assertTrue(any("Saved average withheld" in warning for warning in report.warnings))


if __name__ == "__main__":
    unittest.main()
