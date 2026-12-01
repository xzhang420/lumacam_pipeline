"""Retired white-spot processing with compatibility for historical settings."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import tifffile

from lumacam_pipeline import create_session
from lumacam_pipeline.batch import validate_batch
from lumacam_pipeline.cli import _parser
from lumacam_pipeline.config import load_config, save_config
from lumacam_pipeline.gui import LumacamPipelineGUI
from lumacam_pipeline.handover import load_processed_images
from lumacam_pipeline.presets import PRESETS
from lumacam_pipeline.processed_variant import derive_background_variant
from lumacam_pipeline.provenance import recipe_for
from lumacam_pipeline.section import SectionState
from lumacam_pipeline.white_spots import DEFAULTS, effective_image_settings, filter_settings
from test_lumacam_pipeline import make_markerless_proposal


class WhiteSpotCompatibilityTests(unittest.TestCase):
    def fixture(self, root, experiment="exp101_sample"):
        proposal, layout, name, _ = make_markerless_proposal(root, experiment=experiment, values=(10, 20))
        paths = sorted(path for path in (layout / "final" / name / "3to1000").glob("*.tiff")
                       if "sumAllRuns" not in path.name)
        originals = {}
        image = tifffile.imread(paths[0])
        image[2, 2] = 10000
        tifffile.imwrite(paths[0], image)
        for path in paths:
            originals[path] = path.read_bytes()
        config = {"project": {"data_path": str(proposal), "experiment": name, "variant": "3to1000"},
                  "corrections": {"enabled": False},
                  "reports": {"enabled": False},
                  "images": {"frames_per_merge": 1}}
        return proposal, name, originals, config

    def run_sections(self, session, sections):
        for section in sections:
            outcome = session.run(section)
            self.assertEqual(outcome.state, SectionState.COMPLETED, outcome.message)

    def test_legacy_enabled_config_is_readable_and_cannot_run_images(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _, _, originals, config = self.fixture(root)
            config["images"].update(white_spot_enabled=True, white_spot_method="abs", white_spot_threshold=50)
            path = save_config(root / "legacy.ini", "exsitu", config)
            preset, loaded = load_config(path)
            self.assertTrue(loaded["images"]["white_spot_enabled"])
            self.assertEqual(filter_settings(loaded["images"])["threshold"], 50)
            session = create_session(preset, loaded)
            self.run_sections(session, ("project",))
            outcome = session.run("images")
            self.assertEqual(outcome.state, SectionState.FAILED)
            self.assertIn("WHITE_SPOT_FILTER_RETIRED", outcome.message)
            self.assertFalse(session.artifacts.require("results_dir").exists())
            self.assertEqual(originals, {source: source.read_bytes() for source in originals})

    def test_retired_filter_validation_blocks_batch_before_outputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            proposal, experiment, _, config = self.fixture(Path(temporary))
            config["images"]["white_spot_enabled"] = True
            report = validate_batch(proposal, (experiment,), config=config, sections=("average",))
            self.assertFalse(report.valid)
            self.assertTrue(any("WHITE_SPOT_FILTER_RETIRED" in message for message in report.common_errors))
            self.assertFalse((proposal / "analysis").exists())

    def test_inactive_historical_settings_keep_previous_recipe(self):
        session = create_session("exsitu")
        self.assertTrue(set(DEFAULTS).isdisjoint(session.config["images"]))
        old = recipe_for(session, "average")
        session.configure("images", **DEFAULTS)
        self.assertEqual(recipe_for(session, "average"), old)
        self.assertEqual(effective_image_settings({"frames_per_merge": 1, "camera_hot_pixel_enabled": False,
                          "camera_hot_pixel_mask_path": "review.json", "camera_hot_pixel_mask_sha256": "a" * 64}),
                         {"frames_per_merge": 1})
        historical = effective_image_settings({"white_spot_enabled": True, "white_spot_method": "ABS",
                                               "white_spot_threshold": 50})
        self.assertEqual(historical, {"white_spot_enabled": True, "white_spot_size": 3,
                                      "white_spot_method": "abs", "white_spot_threshold": 50.0})

    def test_old_off_settings_keep_source_signal_and_crop_origin(self):
        with tempfile.TemporaryDirectory() as temporary:
            _, _, originals, config = self.fixture(Path(temporary))
            config["images"].update(DEFAULTS, crop_roi={"x0": 3, "y0": 3, "r0": 1})
            session = create_session("exsitu", config)
            self.run_sections(session, ("project", "images"))
            image = session.artifacts.require("image_stack")[0]
            self.assertEqual(image.shape, (2, 2))
            self.assertEqual(image.crop_origin_xy, (2, 2))
            self.assertEqual(image[0, 0], 10000)
            result = session.artifacts.require("results_dir")
            self.assertFalse((result / "images" / "white_spot_filtered_frames").exists())
            self.assertEqual(originals, {source: source.read_bytes() for source in originals})

    def test_enabled_old_filter_cannot_replace_existing_results(self):
        with tempfile.TemporaryDirectory() as temporary:
            _, _, _, config = self.fixture(Path(temporary))
            session = create_session("exsitu", config)
            self.run_sections(session, ("project", "images", "average"))
            result = session.artifacts.require("results_dir")
            before = {path: path.read_bytes() for path in result.rglob("*") if path.is_file()}
            session.configure("images", white_spot_enabled=True)
            outcome = session.run("images")
            self.assertEqual(outcome.state, SectionState.FAILED)
            self.assertIn("WHITE_SPOT_FILTER_RETIRED", outcome.message)
            self.assertEqual(before, {path: path.read_bytes() for path in result.rglob("*") if path.is_file()})

    def test_gui_and_cli_expose_no_replacement_control(self):
        for mode in PRESETS:
            with self.subTest(mode=mode):
                gui = LumacamPipelineGUI(mode)
                self.assertFalse(hasattr(gui, "white_spot_enabled"))
                self.assertFalse(hasattr(gui, "white_spot_preview_btn"))
        parser = _parser()
        derive = next(action for action in parser._actions if action.dest == "command").choices["derive-background"]
        self.assertNotIn("white-spot", derive.format_help())

    def test_derivation_preserves_transient_bright_pixel_and_rejects_old_opt_in(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "sample.tiff"
            bright = np.full((10, 10), 8, np.float32)
            bright[2, 2] = 1000
            tifffile.imwrite(source, bright)
            background = root / "background.tiff"
            tifffile.imwrite(background, np.full_like(bright, 2))
            output = root / "variant"
            inputs = (source, background, output)
            options = {"experiment": "sample", "variant": "difference"}
            before = {path: path.read_bytes() for path in (source, background)}
            with self.assertRaisesRegex(ValueError, "WHITE_SPOT_FILTER_RETIRED"):
                derive_background_variant(*inputs, **options, white_spots={"white_spot_enabled": True})
            self.assertFalse(output.exists())
            derive_background_variant(*inputs, **options, white_spots={"white_spot_enabled": False})
            data = load_processed_images(output)
            np.testing.assert_array_equal(data["images"][0], bright - 2)
            self.assertNotIn("imputed_white_spot", data["pixel_states"][0])
            metadata = json.loads((output / "processing/derivation.json").read_text())
            self.assertNotIn("white_spot_settings", metadata)
            self.assertNotIn("replaced_pixels", metadata["frames"][0])
            self.assertEqual(before, {path: path.read_bytes() for path in before})


if __name__ == "__main__":
    unittest.main()
