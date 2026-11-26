"""Notebook controls for creating and running an ex situ analysis recipe."""

from base64 import b64encode
from html import escape
import json
from math import isfinite
import os
from pathlib import Path

from .path_browser import InlinePathBrowser
from .paths import resolve_local_path


_TIFF = (".tif", ".tiff")
_QUANTITIES = {
    "reconstructed_counts": ("Reconstructed counts", "counts"),
    "normalized_counts": ("Normalized counts", "counts per reference-minute dose"),
    "calibrated_thickness": ("Calibrated thickness", "µm"),
}


def _required(field):
    value = field.value.strip()
    if not value:
        raise ValueError(f"Enter {field.description.lower()}.")
    return value


def _number(field, *, positive=False):
    try:
        value = float(_required(field))
    except ValueError as exc:
        raise ValueError(f"Enter a number for {field.description.lower()}.") from exc
    if not isfinite(value) or (positive and value <= 0):
        requirement = "a positive finite number" if positive else "a finite number"
        raise ValueError(f"Enter {requirement} for {field.description.lower()}.")
    return value


def _path(field):
    return Path(resolve_local_path(_required(field), Path.cwd(), field=field.description))


class ExsituGUI:
    def __init__(self, widgets):
        self.w = widgets
        self.browser = InlinePathBrowser(widgets)
        self.browser_row = None
        self.recipe = self._text("Recipe JSON file")
        self.output = self._text("Output folder")
        self.output.placeholder = "Browse to a parent folder, then append a new folder name"
        self.status = widgets.HTML()
        self.validate_button = self._button("Validate recipe", lambda: self.run(validate_only=True))
        self.run_button = self._button("Run analysis", self.run)
        self.artifact = self._choice("Result file", ())
        self.link = widgets.HTML()
        self.downloads = widgets.VBox([
            self._row(self.artifact, self._button("Prepare download", self._prepare_download)),
            self.link,
        ], layout=widgets.Layout(display="none"))
        self.artifact.observe(lambda _: setattr(self.link, "value", ""), names="value")
        self.samples = []
        self.sample_panels = widgets.Accordion()
        self._add_sample()
        creator = widgets.Accordion(children=[widgets.VBox([
            self.sample_panels,
            self._button("Add sample or variant", self._add_sample),
            widgets.HTML("Enter a new JSON filename in Recipe JSON file above to save these settings for reuse."),
            self._button("Save new recipe", self.save_recipe),
        ])])
        creator.set_title(0, "Create a recipe from TIFFs")
        creator.selected_index = None
        self.widget = widgets.VBox([
            widgets.HTML("Analyze a saved recipe or create one from selected TIFFs."),
            self._browse(self.recipe, "file", (".json",)),
            self._browse(self.output, "directory"),
            creator,
            self._row(self.validate_button, self.run_button),
            self.status,
            self.downloads,
        ])

    def _text(self, label):
        return self.w.Text(description=label, style={"description_width": "initial"},
                           layout=self.w.Layout(width="auto", flex="1 1 235px"))

    def _choice(self, label, options):
        return self.w.Dropdown(description=label, options=options,
                               style={"description_width": "initial"},
                               layout=self.w.Layout(width="100%"))

    def _row(self, *children):
        return self.w.HBox(children, layout=self.w.Layout(flex_flow="row wrap", width="100%"))

    def _button(self, label, action):
        button = self.w.Button(description=label, layout=self.w.Layout(width="auto"))

        def clicked(_):
            try:
                action()
            except (ValueError, OSError, RuntimeError, TypeError, KeyError) as exc:
                self.status.value = f"<p><strong>Blocked.</strong> {escape(str(exc))}</p>"
        button.on_click(clicked)
        return button

    def _browse(self, field, mode, extensions=()):
        def open_browser():
            if self.browser_row is not None:
                self.browser_row.children = self.browser_row.children[:1]
            self.browser.show(field, mode=mode, extensions=extensions)
            container.children += (self.browser.widget,)
            self.browser_row = container

        container = self.w.VBox([self._row(field, self._button("Browse", open_browser))])
        return container

    def _add_sample(self):
        sample = _SampleForm(self)
        self.samples.append(sample)
        self._refresh_samples()
        self.sample_panels.selected_index = len(self.samples) - 1

    def _remove_sample(self, sample):
        if len(self.samples) == 1:
            raise ValueError("Keep at least one sample or variant in the recipe.")
        self.samples.remove(sample)
        self._refresh_samples()

    def _refresh_samples(self, _=None):
        self.sample_panels.children = tuple(sample.widget for sample in self.samples)
        for index, sample in enumerate(self.samples):
            name = sample.sample.value.strip() or f"Sample {index + 1}"
            variant = sample.variant.value.strip()
            self.sample_panels.set_title(index, f"{name} ({variant})" if variant else name)

    def save_recipe(self):
        destination = _path(self.recipe)
        if destination.suffix.lower() != ".json":
            raise ValueError("Use a .json filename for the new recipe.")
        recipe = {"schema_version": 1, "samples": [sample.recipe_entry(destination) for sample in self.samples]}
        payload = json.dumps(recipe, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        try:
            stream = destination.open("x", encoding="utf-8")
        except FileExistsError as exc:
            raise FileExistsError(f"Choose a new recipe filename. {destination} already exists.") from exc
        try:
            with stream:
                stream.write(payload)
        except OSError:
            destination.unlink(missing_ok=True)
            raise
        self.recipe.value = str(destination)
        self.downloads.layout.display = "none"
        self.status.value = f"<p>Recipe saved to <code>{escape(str(destination))}</code>.</p>"
        return destination

    def run(self, *, validate_only=False):
        from .exsitu_analysis import run_exsitu

        self.downloads.layout.display = "none"
        self.link.value = ""
        recipe, output = _required(self.recipe), _required(self.output)
        self.status.value = "<p>Validating recipe…</p>" if validate_only else "<p>Running analysis…</p>"
        result = run_exsitu(recipe, output, validate_only=validate_only)
        if result["status"] == "ready":
            message = f"<p><strong>Ready.</strong> {result['samples']} sample entries and {result['images']} images checked.</p>"
            fits = result.get("fit_statuses", ())
            if fits:
                details = []
                for fit in fits:
                    subject = " / ".join(fit[key] for key in ("sample", "variant", "image", "target") if fit.get(key))
                    line = f"{subject} — {fit['status']}"
                    if fit.get("reason"):
                        line += f" ({fit['reason']})"
                    details.append(f"<li>{escape(line)}</li>")
                message += "<details><summary>Resolution checks</summary><ul>" + "".join(details) + "</ul></details>"
            self.status.value = message
        elif result["status"] == "complete":
            folder = escape(str(Path(output).expanduser().resolve()))
            self.status.value = f"<p><strong>Complete.</strong> Results in <code>{folder}</code>.</p>"
            self.artifact.options = [(Path(path).name, str(path)) for path in result.get("artifacts", {}).values()]
            self.downloads.layout.display = "" if self.artifact.options else "none"
        else:
            raise ValueError(f"Analysis returned status {result['status']!r}.")
        return result

    def _prepare_download(self):
        path = Path(self.artifact.value)
        data = b64encode(path.read_bytes()).decode("ascii")
        name = escape(path.name, quote=True)
        self.link.value = f'<a href="data:application/octet-stream;base64,{data}" download="{name}">Download {name}</a>'


class _SampleForm:
    """A single sample/variant's declaration in the notebook recipe builder."""

    def __init__(self, dashboard):
        self.dashboard = dashboard
        self.w = dashboard.w
        text = dashboard._text
        choice = dashboard._choice
        row = dashboard._row
        button = dashboard._button
        self.sample = text("Sample name")
        self.variant = text("Image variant")
        self.cohort_id = text("Cohort ID (optional)")
        self.cohort_id.tooltip = "Use matching cohort and run IDs for variants of the same acquisitions."
        self.sample.observe(dashboard._refresh_samples, names="value")
        self.variant.observe(dashboard._refresh_samples, names="value")
        self.quantity = choice("Image quantity", [("Select a quantity", ""), *[
            (label, kind) for kind, (label, _) in _QUANTITIES.items()
        ]])
        self.unit = text("Image unit")
        self.count_statistic = choice("Count statistic", [
            ("Unspecified", ""), ("Native counts from one exposure", "native"),
            ("Sum of counts from disjoint exposures", "sum"), ("Mean of count images", "mean"),
        ])
        self.pixel_size = text("Pixel size (µm, optional)")
        self.scale_basis = text("Pixel-size calibration source")
        self.normalization_basis = text("Normalization basis")
        self.reference_thickness = text("Reference thickness (µm)")
        self.calibration_basis = text("Thickness calibration basis")
        self.calibration_row = self.w.VBox([self.reference_thickness, self.calibration_basis])
        self.quantity.observe(self._quantity_changed, names="value")

        self.image_rows = []
        self.image_list = self.w.VBox()
        self._add_image()
        self.image_preview = self.w.Output()

        self.region = choice("ROI", [
            ("No ROI", ""), ("Whole image", "whole"), ("Circle", "circle"), ("Rectangle", "rectangle"),
        ])
        self.roi_name = text("ROI name")
        self.roi_threshold = text("Active threshold (image unit, optional)")
        self.roi_area = text("Electrode area (mm², optional)")
        self.circle_fields = {key: text(label) for key, label in (
            ("x0", "Centre x"), ("y0", "Centre y"), ("r0", "Radius"),
        )}
        self.rectangle_fields = {key: text(label) for key, label in (
            ("x_min", "Left x"), ("y_min", "Top y"), ("x_max", "Right x"), ("y_max", "Bottom y"),
        )}
        self.roi_circle = row(*self.circle_fields.values())
        self.roi_rectangle = row(*self.rectangle_fields.values())
        self.roi_fields = self.w.VBox([self.roi_name, self.roi_circle, self.roi_rectangle,
                                       self.roi_threshold, self.roi_area])
        self.region.observe(self._geometry_changed, names="value")

        self.target = choice("Resolution target", [
            ("No resolution target", ""), ("Circle", "circle"), ("Straight edge", "edge"),
        ])
        self.target_name = text("Target name")
        self.target_bounds = [text(label) for label in (
            "Target left x", "Target top y", "Target right x", "Target bottom y",
        )]
        self.saturation = text("Known saturation level (counts, optional)")
        self.target_fields = self.w.VBox([
            self.target_name,
            self.w.HTML("Use native or summed reconstructed counts. Choose a crop containing one target. "
                        "Right and bottom bounds are exclusive."),
            row(*self.target_bounds),
            self.saturation,
        ])
        self.target.observe(self._geometry_changed, names="value")
        self._quantity_changed()
        self._geometry_changed()

        self.widget = self.w.VBox([
            row(self.sample, self.variant, self.cohort_id),
            self.quantity, self.unit, self.count_statistic, self.normalization_basis, self.calibration_row,
            row(self.pixel_size, self.scale_basis),
            self.w.HTML("Add each TIFF individually. Use the same run ID for repeated images from the same acquisition."),
            self.image_list, row(button("Add TIFF", self._add_image),
                                 button("Preview first TIFF", self._preview_first_image)),
            self.image_preview,
            self.w.HTML("Enter geometry in the original image's pixel coordinates, with x increasing right and y increasing down."),
            self.region, self.roi_fields, self.target, self.target_fields,
            button("Remove sample or variant", lambda: dashboard._remove_sample(self)),
        ])

    def _quantity_changed(self, _=None):
        quantity = self.quantity.value
        self.unit.value = _QUANTITIES.get(quantity, ("", ""))[1]
        self.count_statistic.layout.display = "" if quantity == "reconstructed_counts" else "none"
        self.normalization_basis.layout.display = "" if quantity == "normalized_counts" else "none"
        self.calibration_row.layout.display = "" if quantity == "calibrated_thickness" else "none"
        self.roi_area.layout.display = "" if quantity == "calibrated_thickness" else "none"

    def _geometry_changed(self, _=None):
        self.roi_circle.layout.display = "" if self.region.value == "circle" else "none"
        self.roi_rectangle.layout.display = "" if self.region.value == "rectangle" else "none"
        self.roi_fields.layout.display = "" if self.region.value else "none"
        self.target_fields.layout.display = "" if self.target.value else "none"

    def _add_image(self):
        ui = self.dashboard
        row = (ui._text("TIFF image"), ui._text("Run ID (optional)"), ui._text("Exposure (s, optional)"))
        remove = ui._button("Remove TIFF", lambda: self._remove_image(row))
        self.image_rows.append(row)
        self.image_list.children += (self.w.VBox([ui._browse(row[0], "file", _TIFF),
                                                  ui._row(row[1], row[2], remove)]),)

    def _remove_image(self, row):
        index = self.image_rows.index(row)
        self.image_rows.pop(index)
        self.image_list.children = self.image_list.children[:index] + self.image_list.children[index + 1:]

    @staticmethod
    def _tiff_path(field):
        path = _path(field)
        if path.suffix.lower() not in _TIFF or not path.is_file():
            raise ValueError(f"Select an existing TIFF image for {path}.")
        return path

    def _preview_first_image(self):
        from IPython.display import display
        import matplotlib.pyplot as plt

        from .image_io import read_image

        if not self.image_rows:
            raise ValueError("Add a TIFF to preview.")
        path = self._tiff_path(self.image_rows[0][0])
        image, _ = read_image(path)
        fig, ax = plt.subplots(constrained_layout=True)
        try:
            ax.imshow(image, cmap="gray", origin="upper")
            ax.set(xlabel="x (pixels)", ylabel="y (pixels)", title=path.name)
            with self.image_preview:
                self.image_preview.clear_output(wait=True)
                display(fig)
        finally:
            plt.close(fig)

    def recipe_entry(self, destination):
        sample = {
            "sample": _required(self.sample),
            "variant": _required(self.variant),
            "quantity_kind": _required(self.quantity),
            "unit": _required(self.unit),
            "images": [],
        }
        if self.cohort_id.value.strip():
            sample["cohort_id"] = self.cohort_id.value.strip()
        if sample["quantity_kind"] == "reconstructed_counts" and self.count_statistic.value:
            sample["count_statistic"] = self.count_statistic.value
        if self.pixel_size.value.strip() or self.scale_basis.value.strip():
            sample.update(pixel_size_um=_number(self.pixel_size, positive=True),
                          scale_basis=_required(self.scale_basis))
        if sample["quantity_kind"] == "normalized_counts":
            sample["normalization_basis"] = _required(self.normalization_basis)
        if sample["quantity_kind"] == "calibrated_thickness":
            sample["calibration"] = {
                "reference_thickness_um": _number(self.reference_thickness, positive=True),
                "basis": _required(self.calibration_basis),
            }
        for path_field, run_field, exposure_field in self.image_rows:
            path = self._tiff_path(path_field)
            try:
                recipe_path = Path(os.path.relpath(path, destination.parent)).as_posix()
            except ValueError:
                recipe_path = str(path)
            image = {"path": recipe_path}
            if run_field.value.strip():
                image["run_id"] = run_field.value.strip()
            if exposure_field.value.strip():
                image["exposure_s"] = _number(exposure_field, positive=True)
            sample["images"].append(image)
        if not sample["images"]:
            raise ValueError("Add at least one TIFF image.")
        if self.region.value:
            roi = {"name": _required(self.roi_name), "region": self.region.value}
            fields = {"circle": self.circle_fields, "rectangle": self.rectangle_fields}.get(self.region.value)
            if fields:
                roi["roi"] = {key: _number(field, positive=(key == "r0")) for key, field in fields.items()}
            if self.roi_threshold.value.strip():
                roi["active_threshold"] = _number(self.roi_threshold)
            if sample["quantity_kind"] == "calibrated_thickness" and self.roi_area.value.strip():
                roi["electrode_area_mm2"] = _number(self.roi_area, positive=True)
            sample["rois"] = [roi]
        if self.target.value:
            if sample.get("count_statistic") not in {"native", "sum"}:
                raise ValueError("Resolution targets require native or summed reconstructed counts.")
            bounds = []
            for field in self.target_bounds:
                try:
                    bounds.append(int(_required(field)))
                except ValueError as exc:
                    raise ValueError(f"Enter a whole pixel coordinate for {field.description.lower()}.") from exc
            target = {"name": _required(self.target_name), "type": self.target.value, "bounds": bounds}
            if self.saturation.value.strip():
                target["saturation_counts"] = _number(self.saturation, positive=True)
            sample["targets"] = [target]
        if not ("rois" in sample or "targets" in sample):
            raise ValueError("Select an ROI or a resolution target.")
        return sample
