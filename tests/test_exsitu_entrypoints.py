"""Synthetic smoke tests for the command and notebook entry points."""

from base64 import b64decode
import csv
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import ipywidgets as widgets
import numpy as np
import tifffile

from lumacam_pipeline.exsitu_gui import ExsituGUI
from lumacam_pipeline.visualization_gui import VisualizationGUI


def _button(widget, description):
    for child in widget.children:
        if isinstance(child, widgets.Button) and child.description == description:
            return child
        if hasattr(child, "children"):
            found = _button(child, description)
            if found is not None:
                return found
    return None


class ExsituEntrypointsTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.recipe = self.root / "recipe.json"
        self.images = []
        for index, value in enumerate((7, 11, 13), start=1):
            image = self.root / f"image {index}.tif"
            tifffile.imwrite(image, np.full((16, 16), value, dtype=np.uint16), metadata=None)
            self.images.append(image)

    def _cli(self, output, *flags):
        return subprocess.run(
            [sys.executable, "-m", "lumacam_pipeline", "exsitu", "--recipe", str(self.recipe),
             "--output", str(output), *flags],
            check=False, capture_output=True, text=True,
        )

    def _fill_sample(self, form, name, images):
        form.sample.value = name
        form.variant.value = "native"
        form.quantity.value = "reconstructed_counts"
        form.count_statistic.value = "native"
        form.region.value = "rectangle"
        form.roi_name.value = "test region"
        for field, value in zip(form.rectangle_fields.values(), ("2", "2", "8", "8")):
            field.value = value
        for index, image in enumerate(images):
            if index:
                _button(form.widget, "Add TIFF").click()
            path, run_id, exposure = form.image_rows[index]
            path.value, run_id.value, exposure.value = str(image), f"run-{index + 1}", "60"

    def test_dashboard_mode_controls_visibility(self):
        gui = VisualizationGUI("exsitu")
        self.assertIn(gui.exsitu.widget, gui.accordion.children)
        gui.mode.value = "operando_nci"
        self.assertNotIn(gui.exsitu.widget, gui.accordion.children)
        gui.mode.value = "tof"
        self.assertNotIn(gui.exsitu.widget, gui.accordion.children)
        gui.mode.value = "exsitu"
        self.assertIn(gui.exsitu.widget, gui.accordion.children)

    def test_notebook_recipe_runs_from_cli_and_gui_with_matching_roi_tables(self):
        panel = ExsituGUI(widgets)
        panel.recipe.value = str(self.recipe)
        first = panel.samples[0]
        self._fill_sample(first, "first sample", self.images[:2])
        first.image_rows[0][0].value = ""
        _button(first.image_list.children[0], "Browse").click()
        panel.browser.location.value = str(self.images[0])
        panel.browser.go_button.click()
        self.assertEqual(first.image_rows[0][0].value, str(self.images[0]))
        _button(panel.widget, "Add sample or variant").click()
        self._fill_sample(panel.samples[1], "second sample", self.images[2:])
        save = _button(panel.widget, "Save new recipe")
        save.click()
        self.assertTrue(self.recipe.is_file(), panel.status.value)
        saved_recipe = self.recipe.read_bytes()
        self.assertEqual(
            json.loads(saved_recipe)["samples"][0]["images"],
            [{"path": path.name, "run_id": f"run-{index}", "exposure_s": 60.0}
             for index, path in enumerate(self.images[:2], start=1)],
        )
        save.click()
        self.assertIn("Blocked", panel.status.value)
        self.assertEqual(self.recipe.read_bytes(), saved_recipe)
        before = {path: path.read_bytes() for path in self.root.iterdir()}

        cli_output = self.root / "CLI output"
        validation = self._cli(cli_output, "--validate-only")
        self.assertEqual(validation.returncode, 0, (validation.stdout, validation.stderr))
        self.assertEqual(json.loads(validation.stdout)["status"], "ready")
        panel.output.value = str(self.root / "Notebook output")
        panel.validate_button.click()
        self.assertIn("Ready", panel.status.value)
        self.assertEqual({path: path.read_bytes() for path in self.root.iterdir()}, before)

        cli = self._cli(cli_output)
        self.assertEqual(cli.returncode, 0, (cli.stdout, cli.stderr))
        cli_record = json.loads(cli.stdout)
        self.assertEqual(cli_record["status"], "complete")
        panel.run_button.click()
        self.assertIn("Complete", panel.status.value)
        self.assertEqual(panel.downloads.layout.display, "")
        gui_artifacts = {label: Path(path) for label, path in panel.artifact.options}

        roi_rows = None
        for path in map(Path, cli_record["artifacts"].values()):
            if path.suffix == ".csv":
                self.assertEqual(path.read_bytes(), gui_artifacts[path.name].read_bytes(), path.name)
                with path.open(encoding="utf-8", newline="") as stream:
                    table = csv.DictReader(stream)
                    if {"roi_name", "total_counts"}.issubset(table.fieldnames or ()):
                        roi_rows = list(table)
        self.assertIsNotNone(roi_rows, "No per-image ROI table was returned.")
        self.assertCountEqual([float(row["mean"]) for row in roi_rows], [7, 11, 13])
        self.assertCountEqual([float(row["total_counts"]) for row in roi_rows], [36 * 7, 36 * 11, 36 * 13])

        panel.artifact.value = str(next(iter(gui_artifacts.values())))
        _button(panel.downloads, "Prepare download").click()
        self.assertIn("download=", panel.link.value)
        encoded = panel.link.value.partition("base64,")[2].partition('"')[0]
        self.assertEqual(b64decode(encoded), Path(panel.artifact.value).read_bytes())
        self.assertTrue(all(path.read_bytes() == contents for path, contents in before.items()))

    def test_invalid_recipe_is_blocked_in_both_entrypoints(self):
        self.recipe.write_text("{", encoding="utf-8")
        output = self.root / "output"
        cli = self._cli(output, "--validate-only")
        self.assertEqual(cli.returncode, 1, (cli.stdout, cli.stderr))
        self.assertIn("error", json.loads(cli.stdout))
        panel = ExsituGUI(widgets)
        panel.recipe.value = str(self.recipe)
        panel.output.value = str(output)
        panel.validate_button.click()
        self.assertIn("Blocked", panel.status.value)
        self.assertFalse(output.exists())

    def test_target_form_requires_count_statistic_and_records_geometry_and_scale(self):
        panel = ExsituGUI(widgets)
        panel.recipe.value = str(self.recipe)
        form = panel.samples[0]
        self._fill_sample(form, "circle sample", self.images[:1])
        form.target.value = "circle"
        form.target_name.value = "resolution circle"
        form.pixel_size.value = "3.25"
        form.scale_basis.value = "synthetic calibration"
        form.saturation.value = "1000"
        for field, value in zip(form.target_bounds, ("1", "2", "13", "14")):
            field.value = value
        form.count_statistic.value = "mean"
        save = _button(panel.widget, "Save new recipe")
        save.click()
        self.assertIn("native or summed", panel.status.value)
        self.assertFalse(self.recipe.exists())
        form.count_statistic.value = "native"
        save.click()
        sample, = json.loads(self.recipe.read_bytes())["samples"]
        self.assertEqual(sample["pixel_size_um"], 3.25)
        self.assertEqual(sample["scale_basis"], "synthetic calibration")
        self.assertEqual(sample["count_statistic"], "native")
        self.assertEqual(sample["targets"], [
            {"name": "resolution circle", "type": "circle", "bounds": [1, 2, 13, 14], "saturation_counts": 1000.0},
        ])


if __name__ == "__main__":
    unittest.main()
