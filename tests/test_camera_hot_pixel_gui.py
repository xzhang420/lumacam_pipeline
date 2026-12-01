"""Exercise notebook review/approval with synthetic original per-run counts."""

from copy import deepcopy
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from hashlib import sha256
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lumacam_pipeline.config import save_config
from lumacam_pipeline.gui import LumacamPipelineGUI
from lumacam_pipeline.camera_hot_pixels import load_camera_mask
from test_lumacam_pipeline import make_markerless_proposal


class CameraMaskGuiTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.proposal, self.layout, self.experiment, self.runs = make_markerless_proposal(
            self.root, variants=("3to1000", "other"), values=(2, 2, 2))
        self.paths = tuple(sorted((self.layout / "final" / self.experiment / "3to1000").glob("*.tiff")))
        self.paths = tuple(path for path in self.paths if "sumAllRuns" not in path.name)
        for index, path in enumerate(self.paths):
            image = np.full((20, 20), 2, np.uint16)
            image[2:4, 2:4] = 100  # Multi-pixel recurring candidate, explicitly selected in tests.
            image[15, 15] = 80  # Real-feature counterexample: remains an unapproved candidate.
            if index == 0:
                image[10, 10] = 150  # Isolated one-time spike does not meet 60% recurrence.
            tifffile.imwrite(path, image)
        self.originals = {path: path.read_bytes() for path in self.paths}
        self.gui = LumacamPipelineGUI("exsitu", workspace="processing")
        self.gui.display = lambda figure: None
        self.gui.data_path.value = str(self.proposal)
        self.gui.experiment.value = self.experiment
        self.gui.variant.value = "3to1000"

    def inspect(self):
        self.gui.camera_alignment.value = True
        return self.gui._inspect_camera_counts()

    def candidates(self):
        self.inspect()
        self.gui.camera_population.value = "positive_only"
        self.gui.camera_percentile.value = "95"
        self.gui.camera_multiplier.value = "5"
        self.gui.camera_recurrence.value = "60"
        return self.gui._find_camera_candidates()

    def selected_preview(self):
        self.gui.analysis_name.value = "reviewed-mask"
        self.candidates()
        self.gui.camera_regions.value = (1,)
        return self.gui._preview_camera_regions()

    def approved(self):
        preview = self.selected_preview()
        self.gui.camera_confirm.value = True
        return preview, self.gui._approve_camera_regions()

    def test_inspect_requires_grid_confirmation_and_shows_both_populations_without_cutoffs(self):
        with self.assertRaisesRegex(ValueError, "alignment"):
            self.gui._inspect_camera_counts()
        inspection = self.inspect()
        self.assertEqual(inspection.paths, self.paths)
        self.assertEqual(len(inspection.rows), 3)
        self.assertIn("all_valid P90 (counts)", self.gui.camera_table.value)
        self.assertIn("positive_only P99 (counts)", self.gui.camera_table.value)
        self.assertIn("zero_fraction", self.gui.camera_table.value)
        self.assertEqual(self.gui.camera_population.value, "")
        for control in (self.gui.camera_percentile, self.gui.camera_multiplier, self.gui.camera_recurrence,
                        self.gui.camera_minimum_hits, self.gui.camera_minimum_population):
            self.assertEqual(control.value, "")
        with self.assertRaisesRegex(ValueError, "explicitly"):
            self.gui._find_camera_candidates()
        self.assertFalse((self.proposal / "analysis").exists())

    def test_candidate_and_selected_previews_are_read_only_and_render_shared_core(self):
        from lumacam_pipeline.camera_hot_pixels import render_camera_mask
        displayed = []
        self.gui.display = displayed.append
        with patch("lumacam_pipeline.camera_hot_pixels.render_camera_mask", wraps=render_camera_mask) as render:
            preview = self.candidates()
            self.assertEqual(render.call_count, 1)
            self.assertEqual(len(preview.regions), 2)
            self.assertEqual(int(preview.mask.sum()), 5)
            self.assertFalse(preview.mask[10, 10])
            self.assertEqual(self.gui.camera_regions.value, ())
            self.assertTrue(self.gui.camera_approve_btn.disabled)
            self.gui.camera_regions.value = (1,)
            selected = self.gui._preview_camera_regions()
            self.assertEqual(render.call_count, 2)
        self.assertEqual(int(selected.mask.sum()), 4)
        self.assertFalse(selected.mask[15, 15])
        tables = " ".join(item.value for item in displayed if isinstance(item, self.gui.w.HTML))
        self.assertIn("Minimum recurrence (hits/eligible frames)", tables)
        self.assertIn("3/3 (100%)", tables)
        self.assertFalse((self.proposal / "analysis").exists())
        self.assertEqual(self.originals, {path: path.read_bytes() for path in self.paths})

    def test_approval_requires_named_alternative_and_explicit_confirmation(self):
        self.candidates()
        self.gui.camera_regions.value = (1,)
        self.gui._preview_camera_regions()
        self.gui.camera_confirm.value = True
        with self.assertRaisesRegex(ValueError, "named"):
            self.gui._approve_camera_regions()
        self.gui.analysis_name.value = "reviewed-mask"
        with self.assertRaisesRegex(ValueError, "Preview"):
            self.gui._approve_camera_regions()
        self.gui._preview_camera_regions()
        with self.assertRaisesRegex(ValueError, "confirm"):
            self.gui._approve_camera_regions()
        self.assertFalse((self.proposal / "analysis").exists())

    def test_approval_is_unique_and_off_keeps_verified_review(self):
        preview, values = self.approved()
        path = Path(values["camera_hot_pixel_mask_path"])
        self.assertEqual(path.parent, self.proposal / "analysis" / "camera_hot_pixel_masks")
        self.assertEqual(sha256(path.read_bytes()).hexdigest(), values["camera_hot_pixel_mask_sha256"])
        actual, _ = load_camera_mask(path, values["camera_hot_pixel_mask_sha256"],
                                    paths=self.paths, experiment=self.experiment, variant="3to1000")
        np.testing.assert_array_equal(actual, preview.mask)
        self.assertFalse(self.gui.camera_confirm.value)
        self.assertTrue(self.gui.camera_approve_btn.disabled)
        self.gui.camera_hot_pixel_enabled.value = False
        images = self.gui.session.config["images"]
        self.assertFalse(images["camera_hot_pixel_enabled"])
        self.assertEqual({key: images[key] for key in values}, values)
        self.assertIn("Masking off", self.gui.camera_active_status.value)
        self.assertTrue(path.is_file())
        self.assertEqual(self.gui._load_camera_mask(), values)
        self.assertTrue(self.gui.camera_hot_pixel_enabled.value)
        self.gui.camera_regions.value = (2,)
        self.assertEqual(self.gui.session.config["images"]["camera_hot_pixel_mask_path"], str(path))
        self.assertIn(str(path), self.gui.camera_active_status.value)
        self.gui._preview_camera_regions()
        self.gui.camera_confirm.value = True
        second = self.gui._approve_camera_regions()
        self.assertNotEqual(values["camera_hot_pixel_mask_path"], second["camera_hot_pixel_mask_path"])
        self.assertTrue(path.is_file())
        self.assertEqual(self.originals, {source: source.read_bytes() for source in self.paths})

    def test_each_rule_or_region_change_invalidates_pending_approval(self):
        self.selected_preview()
        for control, changed in ((self.gui.camera_population, "all_valid"), (self.gui.camera_percentile, "90"),
                                 (self.gui.camera_multiplier, "6"), (self.gui.camera_recurrence, "30"),
                                 (self.gui.camera_minimum_hits, "2"), (self.gui.camera_minimum_population, "20"),
                                 (self.gui.camera_regions, (2,))):
            with self.subTest(control=control.description):
                self.selected_preview()
                self.gui.camera_confirm.value = True
                control.value = changed
                self.assertIsNone(self.gui._camera_preview)
                self.assertFalse(self.gui.camera_confirm.value)
                self.assertTrue(self.gui.camera_approve_btn.disabled)
                with self.assertRaisesRegex(ValueError, "Preview"):
                    self.gui._approve_camera_regions()

    def test_selection_change_clears_inspection_and_stale_content_blocks_save(self):
        self.selected_preview()
        self.gui.variant.value = "other"
        self.assertIsNone(self.gui._camera_inspection)
        self.assertEqual(self.gui.camera_table.value, "")
        self.assertIsNone(self.gui._camera_preview)
        self.gui.variant.value = "3to1000"
        self.selected_preview()
        self.gui.camera_confirm.value = True
        tifffile.imwrite(self.paths[0], np.full((20, 20), 2, np.uint16))
        with self.assertRaisesRegex(ValueError, "Stale"):
            self.gui._approve_camera_regions()
        self.assertFalse(list((self.proposal / "analysis").rglob("*.json")))
        self.assertFalse(self.gui.session.config["images"].get("camera_hot_pixel_mask_path"))

    def test_off_roundtrip_and_automatic_selection_preserve_saved_evidence(self):
        self.gui._sync_config()
        self.assertTrue(self.gui.session.config["images"]["camera_hot_pixel_enabled"])
        self.assertIn("Automatic", self.gui.camera_active_status.value)
        self.assertTrue(self.gui.camera_automatic_btn.disabled)
        _, values = self.approved()
        self.gui.camera_hot_pixel_enabled.value = False
        self.gui._sync_config()
        target = self.proposal / "analysis" / "lumacam_pipeline.ini"
        save_config(target, self.gui.preset.value, self.gui.session.config)
        reopened = LumacamPipelineGUI("exsitu", workspace="processing")
        reopened.config_path.value = str(target)
        reopened._load_config(None)
        self.assertFalse(reopened.camera_hot_pixel_enabled.value)
        self.assertEqual(reopened.camera_saved_path.value, values["camera_hot_pixel_mask_path"])
        self.assertIn(values["camera_hot_pixel_mask_sha256"], reopened.camera_active_status.value)
        reopened.camera_hot_pixel_enabled.value = True
        self.assertIn("Reviewed mask", reopened.camera_active_status.value)
        self.assertFalse(reopened.camera_automatic_btn.disabled)
        reopened._use_automatic_camera_mask()
        reopened._sync_config()
        self.assertTrue(reopened.session.config["images"]["camera_hot_pixel_enabled"])
        self.assertFalse(reopened.session.config["images"].get("camera_hot_pixel_mask_path"))
        self.assertIn("Automatic", reopened.camera_active_status.value)
        self.assertTrue(Path(values["camera_hot_pixel_mask_path"]).is_file())

    def test_loaded_mask_rejects_different_variant_without_mutating_config(self):
        _, values = self.approved()
        self.gui.camera_hot_pixel_enabled.value = False
        self.gui.variant.value = "other"
        before = deepcopy(self.gui.session.config)
        with self.assertRaisesRegex(ValueError, "scope differs"):
            self.gui._load_camera_mask()
        self.assertEqual(self.gui.session.config, before)
        self.assertTrue(Path(values["camera_hot_pixel_mask_path"]).is_file())

    def test_enable_and_disable_invalidate_loaded_images_and_downstream_average(self):
        self.selected_preview()
        self.gui.camera_confirm.value = True
        store = self.gui.session.artifacts
        store.put("image_stack", [np.ones((2, 2))], "images")
        store.put("average_image", np.ones((2, 2)), "average")
        self.gui._approve_camera_regions()
        self.assertFalse(store.has("image_stack"))
        self.assertFalse(store.has("average_image"))
        store.put("image_stack", [np.ones((2, 2))], "images")
        store.put("average_image", np.ones((2, 2)), "average")
        self.gui.camera_hot_pixel_enabled.value = False
        self.assertFalse(store.has("image_stack"))
        self.assertFalse(store.has("average_image"))

    def test_reload_active_path_keeps_saved_digest_and_rejects_changed_file(self):
        _, values = self.approved()
        path = Path(values["camera_hot_pixel_mask_path"])
        path.chmod(0o600)
        path.write_bytes(path.read_bytes() + b"\n")
        before = deepcopy(self.gui.session.config)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.gui._load_camera_mask()
        self.assertEqual(self.gui.session.config, before)

    def test_button_errors_are_visible_without_callback_traceback(self):
        capture = io.StringIO()
        with redirect_stdout(capture), redirect_stderr(capture):
            self.gui.camera_inspect_btn.click()
        self.assertIn("Blocked:", self.gui.camera_status.value)
        self.assertIn("alignment", self.gui.camera_status.value)
        self.assertNotIn("Traceback", capture.getvalue())

    def test_gui_uses_processing_product_kind_selection_and_rejects_later_changes(self):
        from lumacam_pipeline.preflight import selected_processing_products
        image = np.full((20, 20), 2, np.uint16)
        image[2:4, 2:4] = 100
        derived = self.layout / "derived" / self.experiment / self.runs[0] / "reconstructed_pixel.tiff"
        derived.parent.mkdir(parents=True)
        tifffile.imwrite(derived, image)
        final = self.layout / "final" / self.experiment / "default" / (self.runs[0] + "_sumImage_default.tiff")
        final.parent.mkdir(parents=True)
        tifffile.imwrite(final, image)
        self.gui.variant.value = "default"
        self.gui.session.configure("project", product_kinds="derived_pixel")
        inspection = self.inspect()
        config = self.gui._discovery_config()
        config["project"].update(experiment=self.experiment, variant="default")
        _, products = selected_processing_products(config)
        self.assertEqual(inspection.paths, tuple(product.path for product in products))
        self.assertEqual(inspection.paths, (derived,))
        self.gui.camera_population.value = "positive_only"
        self.gui.camera_percentile.value = "95"
        self.gui.camera_multiplier.value = "5"
        self.gui.camera_recurrence.value = "60"
        self.gui._find_camera_candidates()
        self.gui.camera_regions.value = (1,)
        self.gui.analysis_name.value = "derived-review"
        self.gui._preview_camera_regions()
        self.gui.camera_confirm.value = True
        self.gui.session.configure("project", product_kinds="final")
        with self.assertRaisesRegex(ValueError, "Inspect"):
            self.gui._camera_parameters()
        with self.assertRaisesRegex(ValueError, "Preview"):
            self.gui._approve_camera_regions()
        self.assertFalse((self.proposal / "analysis").exists())

    def test_approval_explicitly_rechecks_cached_inspection_scope(self):
        self.selected_preview()
        original = self.gui._camera_inspection
        for changed in (replace(original, experiment="other"), replace(original, variant="other"),
                        replace(original, paths=original.paths[::-1]), replace(original)):
            with self.subTest(experiment=changed.experiment, variant=changed.variant, paths=changed.paths):
                self.gui._camera_inspection = changed
                self.gui.camera_confirm.value = True
                with self.assertRaisesRegex(ValueError, "Inspect|Preview"):
                    self.gui._approve_camera_regions()
                self.assertFalse((self.proposal / "analysis").exists())
                self.assertFalse(self.gui.session.config["images"].get("camera_hot_pixel_mask_path"))

    def test_multiplier_preserves_user_decimal_text_for_core(self):
        self.candidates()
        exact = "5.0000000000000000000000000000001"
        self.gui.camera_multiplier.value = exact
        preview = self.gui._find_camera_candidates()
        self.assertEqual(preview.settings["multiplier"], exact)

    def test_frame_statistics_show_known_exposure_duration_and_unknown(self):
        image = tifffile.imread(self.paths[0])
        tifffile.imwrite(self.paths[0], image, metadata={"exposure_duration_s": 12.5})
        displayed = []
        self.gui.display = displayed.append
        preview = self.candidates()
        self.assertEqual(preview.inspection.rows[0]["duration_s"], 12.5)
        self.assertIsNone(preview.inspection.rows[1]["duration_s"])
        frame_tables = [item.value for item in displayed if isinstance(item, self.gui.w.HTML)
                        and "Area, count removal and retained support" in item.value]
        self.assertEqual(len(frame_tables), 1)
        self.assertIn("Exposure duration (s)", frame_tables[0])
        self.assertIn("12.5", frame_tables[0])
        self.assertIn("unknown", frame_tables[0])


if __name__ == "__main__":
    unittest.main()
