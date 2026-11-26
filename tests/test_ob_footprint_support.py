from datetime import datetime, timezone
from pathlib import Path
import json
import tempfile
import unittest

import numpy as np
import pandas as pd
import tifffile

from lumacam_pipeline.average_collection import copy_average
from lumacam_pipeline.beam_contract import correct_array
from lumacam_pipeline.exsitu_analysis import run_exsitu
from lumacam_pipeline.handover import load_processed_images, publish_processed_dataset
from lumacam_pipeline.legacy_backend.operando_data import correct_and_save_tiff
from lumacam_pipeline.measurements import measure_stack
from lumacam_pipeline.ob_support import combine_ob_footprint, footprint_state, subtract_ob_first_measured
from lumacam_pipeline.pixel_states import image_beam_evidence, read_pixel_states, result_pixel_states
from lumacam_pipeline.reducers import aggregate_frames, spatial_average
from lumacam_pipeline.section import PipelineSession
from lumacam_pipeline.sections.images import AveragingSection
from lumacam_pipeline.sections.outputs import _ob_display
from lumacam_pipeline.white_spots import filter_footprint_frame


MEASURED = {"region": "whole", "methods": ["mean"]}
EXPLORATORY = {**MEASURED, "ob_support_policy": "include_exploratory"}
MARKER = {"identity": "synthetic-reference", "artifact": "effective_reference.tiff", "mode": "exploratory"}
STAMP = datetime(2026, 11, 26, tzinfo=timezone.utc)


def masks(first, measured, estimated, checked=None):
    return {"ob_target": np.ones_like(measured, dtype=bool), "ob_first_measured": first,
            "ob_measured": measured, "ob_extrapolated": estimated,
            "ob_externally_checked": estimated if checked is None else checked}


def paired_example():
    sample = np.array([[0., 20., 60., 1000., 70.]])
    reference = np.array([[10., 10., 20., 250., 2.]])
    control = np.array([[5., 5., np.nan, np.nan, np.nan]])
    support = masks(np.isfinite(control), np.array([[1, 1, 1, 0, 0]], bool),
                    np.array([[0, 0, 0, 1, 0]], bool))
    return sample, reference, control, support


def write_demo_inputs(base):
    """Create two heterogeneous images with partly different actual measured support."""
    shape = (42, 46)
    y, x = np.indices(shape)
    target = (x - 23.0) ** 2 + (y - 21.0) ** 2 < 18 ** 2
    first = target & (x < 21)
    measured = target & (x < 28)
    rim = target & (x >= 28) & (x < 33)
    checked = rim & (y < 21)
    reference = np.where(measured, np.where(x % 2, 27., 18.), np.where(rim, 30., np.nan))
    control = np.where(first, 21., np.nan)
    paths = []
    for index, sample_name in enumerate(("Cell A", "Cell B")):
        raw = base / f"raw_{index}.tiff"
        sample = (x + 3 * y + 11 * index).astype(np.float32)
        sample[(y < 16) & (x < 20) & (index == 1)] = np.nan
        tifffile.imwrite(raw, sample)
        target_path = base / f"corrected_{index}.tiff"
        correct_and_save_tiff(raw, target_path, 1., STAMP, reference_image=reference,
            scientific_policy="v3", reference_footprint={
                **masks(first, measured, rim, checked), "ob_target": target},
            reference_first_measured=control, footprint_metadata=MARKER)
        paths.append((sample_name, target_path))
    recipe = base / "comparison.json"
    recipe.write_text(json.dumps({"schema_version": 1, "samples": [
        {"sample": name, "variant": "synthetic", "cohort_id": "matched synthetic cells",
         "quantity_kind": "calibrated_thickness", "unit": "um", "pixel_size_um": 100.,
         "scale_basis": "synthetic detector grid", "ob_comparison_grid": "registered-synthetic-grid",
         "calibration": {"reference_thickness_um": 1., "basis": "synthetic known denominator"},
         "images": [{"path": path.name, "run_id": f"run-{index}"}]}
        for index, (name, path) in enumerate(paths)
    ], "rois": [{"name": "foil target", "region": "whole"}]}))
    return recipe


class FootprintSupportTests(unittest.TestCase):
    def test_independent_first_control_and_arithmetic_roi_means(self):
        sample, reference, control, support = paired_example()
        result = correct_array(sample, 1., reference=reference, reference_footprint=support,
                               reference_first_measured=control)
        image = result["image"]
        state = result_pixel_states(result)
        np.testing.assert_array_equal(image, [[0., 2., 3., 4., np.nan]])
        np.testing.assert_array_equal(state["ob_first_measured_values"], [[0., 4., np.nan, np.nan, np.nan]])
        self.assertFalse(state["imputed"].any())
        self.assertTrue(state["reason_OB_EXTRAPOLATED"][0, 3])
        self.assertTrue(state["reason_OB_UNSUPPORTED"][0, 4])
        row = measure_stack([image], [], MEASURED, pixel_states=[state], pixel_size_um=100.)[0].iloc[0]
        self.assertEqual(row.value, 5/3)
        self.assertNotEqual(row.value, sample[0, :3].sum()/reference[0, :3].sum())
        self.assertEqual(row.ob_first_measured_mean, 2)
        self.assertEqual(row.ob_extension_inclusive_mean, 2.25)
        self.assertAlmostEqual(row.ob_remaining_fraction, .2)
        self.assertAlmostEqual(row.ob_measured_union_area_mm2, .03)
        self.assertEqual(row.ob_externally_checked_pixels, 1)
        row = measure_stack([image], [], {**EXPLORATORY, "include_imputed": False}, pixel_states=[state])[0].iloc[0]
        self.assertEqual(row.value, 2.25)
        self.assertIn("exploratory", row.label)

    def test_generic_imputation_is_distinct_and_common_area_uses_same_pixels(self):
        sample, reference, control, support = paired_example()
        result = correct_array(sample, 1., reference=reference, reference_footprint=support,
                               reference_first_measured=control, reference_imputed=np.array([[0, 1, 0, 0, 0]], bool),
                               reference_first_imputed=np.array([[1, 0, 0, 0, 0]], bool))
        second = correct_array(sample*3, 1., reference=reference, reference_footprint=support,
                               reference_first_measured=control, source_states={"invalid":np.array([[1, 0, 0, 0, 0]], bool)})
        table = measure_stack([result["image"], second["image"]], [], {**MEASURED, "include_imputed": False},
                              pixel_states=[result_pixel_states(result), result_pixel_states(second)])[0]
        self.assertEqual(table.ob_first_measured_mean.iloc[0], 4.)
        self.assertEqual(table.ob_extrapolated_pixels.iloc[0], 1)
        self.assertEqual(table.eligible_pixels.tolist(), [2, 2])
        self.assertEqual(table.ob_common_measured_pixels.tolist(), [1, 1])
        self.assertEqual(table.ob_common_measured_mean.tolist(), [3., 9.])

    def test_temporal_spatial_and_background_dependencies(self):
        image = np.tile([2., 4., 6., 8.], (2, 1))
        measured = np.tile([1, 1, 0, 0], (2, 1)).astype(bool)
        control = np.where(measured, image * 2, np.nan)
        initial = footprint_state(np.ones_like(image), control, np.zeros_like(measured), measured,
                                  ~measured, externally_checked=True)
        changed = footprint_state(np.ones_like(image), control + 2, np.zeros_like(measured), measured,
                                  ~measured, externally_checked=False)
        result, state = aggregate_frames([image, image + 2], [initial, changed])
        np.testing.assert_array_equal(state["ob_measured"], measured)
        np.testing.assert_array_equal(state["ob_extrapolated"], ~measured)
        self.assertFalse(state["ob_externally_checked"].any())
        np.testing.assert_array_equal(state["ob_first_measured_values"], control + 1)
        spatial, binned, _ = spatial_average(result.values, state, 2)
        np.testing.assert_array_equal(spatial, [[4., 8.]])
        np.testing.assert_array_equal(binned["ob_first_measured_values"], [[7., np.nan]])
        np.testing.assert_array_equal(binned["reason_OB_EXTRAPOLATED"], [[False, True]])
        mixed = footprint_state(np.ones_like(image), control, False, measured[:, ::-1], measured)
        mixed_result, mixed_state = aggregate_frames([image, image], [initial, mixed])
        self.assertTrue(mixed_state["ob_extrapolated"].all())
        self.assertFalse(mixed_state["ob_measured"].any())
        crossed = footprint_state(np.ones_like(image), control, False, measured[:, [0, 2, 1, 3]], measured[:, [3, 1, 2, 0]])
        spatial, binned, _ = spatial_average(image, crossed, 2)
        self.assertTrue(np.isnan(spatial).all())
        self.assertTrue(binned["ob_unsupported"].all())
        difference = combine_ob_footprint(initial, mixed)
        difference.update(subtract_ob_first_measured(image, initial, image + 2, changed, difference))
        self.assertTrue(difference["ob_extrapolated"].all())
        np.testing.assert_array_equal(difference["ob_first_measured_values"], np.where(measured, -2., np.nan))
        self.assertTrue(np.isfinite(mixed_result.values).all())

    def test_filter_cannot_borrow_estimated_neighbors_for_measured_result(self):
        image = np.full((5, 5), 100.)
        measured = np.zeros_like(image, bool)
        measured[2, 2] = True
        image[~measured] = 1.
        state = footprint_state(np.ones_like(image), np.where(measured, image, np.nan), False, measured, ~measured)
        filtered, changed, _, result = filter_footprint_frame(image, state, method="abs", threshold=1.)
        self.assertEqual(filtered[2, 2], 100)
        self.assertFalse(changed[2, 2])
        self.assertEqual(result["ob_first_measured_values"][2, 2], 100)

    def test_default_display_excludes_inferred_pixels_and_preserves_storage(self):
        sample, reference, control, support = paired_example()
        result = correct_array(sample, 1., reference=reference, reference_footprint=support,
                               reference_first_measured=control)
        for policy, expected in ((MEASURED, np.nan), (EXPLORATORY, 4.)):
            session = PipelineSession([], {"image_measurements":policy})
            session.artifacts.put("image_stack", [result["image"]], "test")
            session.artifacts.put("image_pixel_states", [result_pixel_states(result)], "test")
            images, label = _ob_display(session, "Thickness")
            self.assertEqual(np.isnan(images[0][0, 3]), np.isnan(expected))
            self.assertEqual(result["image"][0, 3], 4.)
            self.assertIn("measured OB" if np.isnan(expected) else "includes inferred OB", label)

    def test_valid_zero_in_measured_group_and_no_support_warning(self):
        image = np.array([[0., 5., 12., np.nan]])
        measured = np.array([[1, 1, 0, 0]], bool)
        state = footprint_state(np.ones_like(image), np.where(measured, image, np.nan), False,
                                measured, np.array([[0, 0, 1, 0]], bool))
        state["imputed"] = np.array([[0, 1, 0, 0]], bool)
        row = measure_stack([image], [], {**MEASURED, "include_imputed":False,
                            "zero_policy":"legacy_zero_invalid"}, pixel_states=[state])[0].iloc[0]
        self.assertEqual(row.ob_measured_union_mean, 0.)
        self.assertEqual(row.ob_extrapolated_pixels, 1)
        row = measure_stack([image], [], {**MEASURED, "mask":[[False, False, False, True]]},
                            pixel_states=[state])[0].iloc[0]
        self.assertTrue(np.isnan(row.value))
        self.assertIn("OB_NO_ACCEPTED_EXTENSION", row.quality_flags)
        self.assertIn("OB_NO_MEASURED_SUPPORT", row.quality_flags)

    def test_processed_manifest_and_average_collection_keep_the_same_support(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            write_demo_inputs(base)
            path = base / "corrected_0.tiff"
            array = tifffile.imread(path)
            state = read_pixel_states(path, array)
            root = base / "processed"
            (root / "processing").mkdir(parents=True)
            for filename in ("config_used.ini", "recipes.json"):
                (root / "processing" / filename).write_text("{}")
            session = PipelineSession([], {"workflow":{"scientific_policy":"v3"}, "project":{"data_path":str(base)}})
            for name, value in {"results_dir":root, "experiment":"synthetic", "image_stack":[array], "image_times":[STAMP],
                                "image_paths":[path], "image_pixel_states":[state], "image_quantity":{"kind":"calibrated_thickness","unit":"um"},
                                "image_source_groups":[[{"ob_footprint":MARKER}]]}.items():
                session.artifacts.put(name, value, "test")
            manifest = publish_processed_dataset(session)
            restored = load_processed_images(manifest, scientific_policy="v3")
            self.assertEqual(image_beam_evidence(restored["paths"][0])["ob_footprint"], MARKER)
            for key in ("ob_target", "ob_first_measured_values", "ob_measured", "ob_extrapolated", "ob_externally_checked"):
                np.testing.assert_array_equal(state[key], restored["pixel_states"][0][key])
            average = AveragingSection().run(session, {})
            path = average.outputs["average_image_path"]
            collected = copy_average(path, base / "collection", "synthetic", "default")
            np.testing.assert_array_equal(read_pixel_states(collected, tifffile.imread(collected))["ob_measured"], state["ob_measured"])
            Path(str(collected) + ".validity.npz").unlink()
            with self.assertRaisesRegex(ValueError, "requires its validity sidecar"):
                read_pixel_states(collected, tifffile.imread(collected))

    def test_exsitu_report_contains_paired_results_and_common_comparison(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            recipe = write_demo_inputs(base)
            result = run_exsitu(recipe, base / "report")
            frames = pd.read_csv(result["artifacts"]["roi_frames"])
            self.assertEqual(frames["ob_common_support_id"].nunique(), 1)
            self.assertEqual(frames["ob_common_measured_pixels"].nunique(), 1)
            self.assertTrue((frames.ob_extension_inclusive_pixels > frames.ob_measured_union_pixels).all())
            self.assertGreater(frames.iloc[0].ob_measured_union_pixels, frames.iloc[1].ob_measured_union_pixels)
            summary = pd.read_csv(result["artifacts"]["roi_summary"])
            self.assertTrue(summary["ob_summary_basis"].str.startswith("common:").all())
            self.assertEqual(summary["ob_common_measured_pixels"].tolist(), [547, 547])
            report = Path(result["artifacts"]["overview_md"]).read_text()
            self.assertIn("Initial measured", report)
            self.assertIn("Exploratory extension inclusive", report)
            self.assertIn("Common measured OB footprint", report)
            self.assertTrue((base / "report" / "figures" / "roi_mean_comparison_001.png").is_file())


if __name__ == "__main__":
    unittest.main()
