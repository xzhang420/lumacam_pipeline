"""Optional NCI-specific analysis sections."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .. import backends
from ..measurements import declared_pixel_mask, ob_measurement_policy, ob_roi_support
from ..quality import quality_policy
from ..section import PipelineSection, SectionOutcome, SectionState


_PLATING_COVERAGE = {
    "measured": ("measured_union", "Directly measured OB union"),
    "include_exploratory": ("extension_inclusive", "Exploratory coverage including accepted inferred OB"),
}


def _plating_support(array, state, roi_mask, selected_mask, measurement, pixel_size):
    policy = ob_measurement_policy(measurement)
    group, label = _PLATING_COVERAGE[policy]
    include_imputed, zero_policy = quality_policy({}, measurement)
    result = ob_roi_support(array, state, selected_mask, include_imputed=include_imputed, zero_policy=zero_policy)
    if result is None:
        raise ValueError("OB_FOOTPRINT_SUPPORT_MIXED: plating metrics require footprint support on every selected frame.")
    target, groups, inferred, _, _ = result
    eligible = groups[group][1]
    coverage = float(target[eligible].sum())
    target_area = float(target.sum())
    complete = bool(roi_mask.any() and eligible[roi_mask].all() and np.all(target[roi_mask] == 1))
    details = {"ob_support_policy":policy, "ob_support_label":label,
        "ob_target_pixels":int(np.count_nonzero(target)), "ob_eligible_pixels":int(eligible.sum()),
        "ob_eligible_area_mm2":coverage * (pixel_size / 1000)**2,
        "ob_eligible_fraction":coverage/target_area if target_area else np.nan,
        "ob_measured_union_pixels":int(groups["measured_union"][1].sum()),
        "ob_inferred_pixels_included":int((inferred & eligible).sum()),
        "ob_eligible_inferred_pixels_excluded":int((inferred & ~eligible).sum()),
        "ob_complete_anode_support":complete,
        "ob_mean_basis":"Positive-rectified mean of eligible pixels"}
    return eligible, details


class PlatingMetricsSection(PipelineSection):
    id = "nci_plating_metrics"
    title = "NCI plating metrics"
    requires = ("image_stack", "image_times", "results_dir", "experiment")
    optional_inputs = ("image_pixel_states",)
    produces = ("plating_metrics_table", "plating_metrics_path")

    def is_configured(self, config):
        return bool(config.get("enabled", False))

    def run(self, session, config):
        images = session.artifacts.require("image_stack")
        times = session.artifacts.require("image_times")
        if not images:
            raise ValueError("No images are available for plating metrics.")
        shape = np.asarray(images[0]).shape
        roi = config.get("roi") or {}
        x0 = float(roi.get("x0", shape[1] / 2))
        y0 = float(roi.get("y0", shape[0] / 2))
        radius = float(roi.get("r0", min(shape) / 2))
        yy, xx = np.ogrid[:shape[0], :shape[1]]
        mask = (xx - x0) ** 2 + (yy - y0) ** 2 <= radius ** 2
        states = session.artifacts.get("image_pixel_states")
        footprint = states is not None and any(isinstance(state, dict) and "ob_target" in state for state in states)
        pixel_size = float(config.get("pixel_size_um", 55))
        if footprint:
            if len(states) != len(images):
                raise ValueError("OB image support must align with the image stack.")
            measurement = session.section_config("image_measurements")
            selected = mask & declared_pixel_mask(shape, measurement)
        rows = []
        for index, (time, image) in enumerate(zip(times, images)):
            support = {}
            eligible = mask
            if footprint:
                eligible, support = _plating_support(np.asarray(image, dtype=float), states[index],
                                                     mask, selected, measurement, pixel_size)
            metrics = backends.nci_plots().calculate_plating_metrics(
                image,
                eligible,
                pixel_size=pixel_size,
                center=(x0, y0),
                threshold=config.get("threshold"),
                threshold_fraction=float(config.get("threshold_fraction", 0.05)),
                anode_radius=radius,
            )
            if footprint:
                support.update(active_fraction_of_eligible=metrics["f_plate"],
                               nominal_anode_area_px=int(mask.sum()),
                               nominal_anode_area_mm2=int(mask.sum()) * (pixel_size/1000)**2)
                if not support["ob_complete_anode_support"]:
                    for name in ("f_plate", "CV_global", "rho_Li", "d_COM_norm", "sum_nominal"):
                        metrics[name] = np.nan
            rows.append({"image_index": index, "image_time": time, **metrics, **support})
        table = pd.DataFrame(rows)
        from .outputs import _category_dir
        output_dir = _category_dir(session, "tables")
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / f"plating_metrics_{session.artifacts.require('experiment')}.csv"
        table.to_csv(output_path, index=False)
        return SectionOutcome(
            self.id,
            SectionState.COMPLETED,
            f"Wrote plating metrics to {output_path}",
            {"plating_metrics_table": table, "plating_metrics_path": output_path},
        )
