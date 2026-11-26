"""Read-only spatial measurements. Masks and normalizing areas are explicit."""

import numpy as np
import pandas as pd
import hashlib

from .section import PipelineSection, SectionOutcome, SectionState
from .reducers import pixel_support, area_support
from .ob_support import first_control, ob_masks, target_area

METHODS = {
    "mean": "ROI mean", "area_normalized": "Electrode-area mean",
    "active_mean": "Active-area mean", "median": "ROI median", "trimmed_mean": "ROI trimmed mean",
}


def method_names(value):
    if isinstance(value, str):
        value = [part.strip() for part in value.split(",") if part.strip()]
    names = list(dict.fromkeys(value or ["mean"]))
    if set(names) - METHODS.keys():
        raise ValueError(f"Unknown measurement method; choose from {', '.join(METHODS)}.")
    return names


def declared_pixel_mask(shape,config):
    """Explicit geometric inclusion mask; booleans only, in image coordinates."""
    value=config.get('mask')
    if value is None:return np.ones(shape,bool)
    array=np.asarray(value)
    if array.dtype!=np.dtype(bool) or array.shape!=tuple(shape):
        raise ValueError('MEASUREMENT_MASK_INVALID: supply a 2D boolean mask matching the image shape; true includes and false geometrically excludes a pixel.')
    return array


def region_mask(shape, config, *, apply_mask=True, allow_empty=False):
    """Pixel centres in original array coordinates, excluding rectangle upper edges.

    Callers that report empty ROIs explicitly can opt in to empty masks.
    """
    if len(shape) != 2:
        raise ValueError("Measurements require 2D images.")
    roi = config.get("roi") or {}
    kind = config.get("region") or ("circle" if all(k in roi for k in ("x0", "y0", "r0")) else "whole")
    yy, xx = np.indices(shape)
    if kind == "whole":
        mask = np.ones(shape, bool)
    elif kind == "circle":
        x, y, radius = [float(roi[k]) for k in ("x0", "y0", "r0")]
        if not np.isfinite([x, y, radius]).all() or radius <= 0:
            raise ValueError("Circle coordinates must be finite; radius must be positive.")
        mask = (xx-x)**2 + (yy-y)**2 <= radius**2
    elif kind == "rectangle":
        x1, x2, y1, y2 = [float(roi[k]) for k in ("x_min", "x_max", "y_min", "y_max")]
        if not np.isfinite([x1, x2, y1, y2]).all() or x1 >= x2 or y1 >= y2:
            raise ValueError("Rectangle needs finite, increasing x/y bounds.")
        mask = (xx >= x1) & (xx < x2) & (yy >= y1) & (yy < y2)
    elif kind == "polygon":
        from matplotlib.path import Path
        points = np.asarray(roi.get("vertices", []), dtype=float)
        if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3 or not np.isfinite(points).all():
            raise ValueError("Polygon needs at least three finite [x, y] vertices.")
        # Include boundary pixel centres consistently for either winding order.
        signed = np.sum(points[:, 0]*np.roll(points[:, 1], -1)-points[:, 1]*np.roll(points[:, 0], -1))
        if abs(signed) < 1e-12:
            raise ValueError("Polygon has zero area; check vertex order.")
        if signed < 0:
            points = points[::-1]
        mask = Path(points).contains_points(np.c_[xx.ravel(), yy.ravel()], radius=1e-9).reshape(shape)
    else:
        raise ValueError("Region must be whole, circle, rectangle or polygon.")
    if apply_mask:mask &= declared_pixel_mask(shape,config)
    if not allow_empty and not mask.any():
        raise ValueError("The measurement region contains no image pixel centres.")
    return mask


def ob_measurement_policy(config):
    policy = config.get("ob_support_policy", "measured")
    if not isinstance(policy, str) or policy not in {"measured", "include_exploratory"}:
        raise ValueError("OB support policy must be measured or include_exploratory.")
    return policy


def ob_roi_support(array, state, roi_mask, *, include_imputed, zero_policy):
    """Apply the same ROI, generic imputation and zero rules to each OB basis."""
    footprint = ob_masks(state, np.shape(array))
    if footprint is None:
        return None
    target = np.where(roi_mask, target_area(state, footprint), 0.)
    valid, imputed, masked, _ = pixel_support(array, state)
    first_values, first_imputed = first_control(array, state, footprint)
    first = roi_mask & ~masked & footprint["ob_first_measured"]
    extended = roi_mask & valid
    measured = extended & footprint["ob_measured"]
    groups = {"first_measured": (first_values, first), "measured_union": (array, measured),
              "extension_inclusive": (array, extended)}
    zeros = {name for name, (values, mask) in groups.items() if mask.any() and np.all(values[mask] == 0)}
    if zero_policy == "legacy_zero_invalid":
        for name in zeros:
            groups[name][1][:] = False
    if not include_imputed:
        first &= ~first_imputed
        measured &= ~imputed
        extended &= ~imputed
    return target, groups, footprint["ob_extrapolated"] & extended, footprint["ob_externally_checked"] & extended, zeros


def _add_ob_roi_statistics(row, target, groups, extrapolated, checked, *, area_px, policy, unit):
    target_area_px = float(target.sum())
    row.update(ob_support_policy=policy, ob_mean_unit=unit, ob_target_pixels=int(np.count_nonzero(target)),
               ob_target_area_mm2=target_area_px * area_px,
               ob_shared_reference_error="correlated across frames sharing the reference",
               ob_extrapolated_pixels=int(extrapolated.sum()), ob_externally_checked_pixels=int(checked.sum()))
    for name, (values, mask) in groups.items():
        row['ob_' + name + '_mean'] = float(values[mask].mean()) if mask.any() else np.nan
        row['ob_' + name + '_pixels'] = int(mask.sum())
        area = float(target[mask].sum())
        row['ob_' + name + '_fraction'] = area / target_area_px if target_area_px else np.nan
        row['ob_' + name + '_area_mm2'] = area * area_px
    extended_area = float(target[groups["extension_inclusive"][1]].sum())
    inferred_area = float(target[extrapolated].sum())
    row.update(ob_extrapolated_fraction=inferred_area / target_area_px if target_area_px else np.nan,
               ob_extrapolated_fraction_of_eligible=inferred_area / extended_area if extended_area else np.nan,
               ob_externally_checked_fraction=float(target[checked].sum()) / target_area_px if target_area_px else np.nan,
               ob_remaining_fraction=1 - row["ob_extension_inclusive_fraction"],
               ob_remaining_measured_fraction=1 - row["ob_measured_union_fraction"],
               ob_measured_support_sha256=hashlib.sha256(groups["measured_union"][1].tobytes()).hexdigest(),
               ob_primary_support_sha256=hashlib.sha256(groups[
                   "measured_union" if policy == "measured" else "extension_inclusive"][1].tobytes()).hexdigest())


def measure_stack(images, times, config, *, pixel_size_um=None, unit="", calibrated=False, pixel_states=None,
                  quantity_kind=None, allow_empty=False):
    if not len(images):
        raise ValueError("No images to measure.")
    names = method_names(config.get("methods"))
    primary = str(config.get("primary_method") or names[0])
    if primary not in names:
        raise ValueError("The primary method must be among the calculated methods.")
    mask = region_mask(np.shape(images[0]), config, apply_mask=False, allow_empty=allow_empty)
    selected_mask = region_mask(np.shape(images[0]), config, allow_empty=allow_empty)
    declared_masked=mask&~selected_mask
    if len(times) not in {0, len(images)}:
        raise ValueError("Image timestamps must match the image count.")
    roi = config.get("roi") or {}
    kind = config.get("region") or ("circle" if all(k in roi for k in ("x0", "y0", "r0")) else "whole")
    unit_text=str(unit).strip().casefold()
    micrometres=unit_text in {'um','µm','μm'}
    if (calibrated or quantity_kind=='calibrated_thickness') and unit_text and not micrometres:
        raise ValueError('CALIBRATION_UNIT_CONFLICT: calibrated thickness requires micrometre units; the explicitly supplied unit is contradictory.')
    non_thickness={'reconstructed_counts','normalized_counts','reference_ratio','generic_signal'}
    if calibrated and quantity_kind in non_thickness:
        raise ValueError('QUANTITY_CALIBRATION_CONFLICT: a declared non-thickness quantity cannot acquire NCI thickness calibration from a flag.')
    thickness=(calibrated or quantity_kind=='calibrated_thickness' or micrometres) and quantity_kind not in non_thickness
    area_px = np.nan
    if pixel_size_um is not None:
        size = float(pixel_size_um)
        if not np.isfinite(size) or size <= 0:
            raise ValueError("Pixel size must be positive and finite.")
        area_px = (size/1000)**2
    area = config.get("electrode_area_mm2")
    if "area_normalized" in names:
        if not thickness or not np.isfinite(area_px):
            raise ValueError("Electrode-area thickness requires known micrometre units and pixel size.")
        if area in (None, "") or not np.isfinite(float(area)) or float(area) <= 0:
            raise ValueError("Supply a positive electrode area in mm².")
        area = float(area)
    threshold = config.get("active_threshold")
    if "active_mean" in names and threshold in (None, ""):
        raise ValueError("Active-area mean requires an explicit threshold in the image units.")
    threshold = None if threshold in (None, "") else float(threshold)
    if threshold is not None and not np.isfinite(threshold):
        raise ValueError("Active threshold must be finite.")
    trim = float(config.get("trim_fraction", .1))
    if not np.isfinite(trim) or not 0 <= trim < .5:
        raise ValueError("Trim fraction must be between 0 and 0.5 (excluded), per tail.")
    columns = {name: f"nci_{name}_um" if thickness else f"image_{name}_value" for name in names}
    display_unit = "µm" if thickness else (unit or "a.u.")
    ob_policy = ob_measurement_policy(config)
    footprints = pixel_states is not None and any(
        isinstance(state, dict) and "ob_target" in state for state in pixel_states)
    labels = {name: f"{METHODS[name]} ({display_unit})" for name in names}
    if footprints:
        coverage = "measured OB coverage" if ob_policy == "measured" else "exploratory OB coverage"
        labels = {name: f"{label} · {coverage}" for name, label in labels.items()}
    rows = []
    if pixel_states is not None and len(pixel_states) != len(images):
        raise ValueError('Pixel states must align with the image stack.')
    include_imputed = config.get('include_imputed', True)
    if not isinstance(include_imputed, bool):
        raise ValueError('include_imputed must be a boolean.')
    zero_policy = config.get('zero_policy', 'valid')
    if zero_policy not in {'valid', 'legacy_zero_invalid'}:
        raise ValueError('Zero policy must be valid or legacy_zero_invalid.')
    count = int(mask.sum())
    common_measured = None
    for index, image in enumerate(images):
        if np.shape(image) != mask.shape:
            raise ValueError("All measurement images must have the same shape.")
        array = np.asarray(image, dtype=float)
        state = None if pixel_states is None else pixel_states[index]
        eligible, imputed, masked_out, invalid = pixel_support(array, state, include_imputed=include_imputed)
        paired = ob_roi_support(array, state, selected_mask, include_imputed=include_imputed, zero_policy=zero_policy)
        masked_out=masked_out|declared_masked
        eligible=eligible&~declared_masked
        finite_roi = array[mask & np.isfinite(array) & ~masked_out & ~invalid]
        flags = []
        if paired is not None:
            target, groups, extrapolated, checked, zero_groups = paired
            group = "measured_union" if ob_policy == "measured" else "extension_inclusive"
            eligible = groups[group][1]
            measured = groups["measured_union"][1]
            if measured.any():
                common_measured = measured.copy() if common_measured is None else common_measured & measured
            if group in zero_groups:
                flags.append('all_zero_region')
                if zero_policy == 'legacy_zero_invalid':
                    flags.append('LEGACY_ZERO_INVALID')
            if not extrapolated.any() and target.any():
                flags.append('OB_NO_ACCEPTED_EXTENSION')
            if not measured.any() and target.any():
                flags.append('OB_NO_MEASURED_SUPPORT')
        elif footprints and eligible.any():
            raise ValueError("OB_FOOTPRINT_SUPPORT_MIXED: measurement cannot mix footprint and unclassified frames.")
        elif len(finite_roi) and np.all(finite_roi == 0):
            flags.append('all_zero_region')
            if zero_policy == 'legacy_zero_invalid':
                eligible[:] = False
                flags.append('LEGACY_ZERO_INVALID')
        fraction, incomplete_area = area_support(array, state)
        fraction=np.where(declared_masked,0.,fraction)
        remaining = mask & ~masked_out
        area_bad = bool((remaining & incomplete_area).any())
        finite = array[mask & eligible]
        bad = int((remaining & ~eligible).sum())
        nonfinite = int((mask & ~np.isfinite(array)).sum())
        active = finite[finite > threshold] if threshold is not None else np.array([])
        if nonfinite:
            flags.append('nonfinite_pixels')
        if bad:
            flags.append('unsupported_pixels')
        if 'area_normalized' in names and (bad or area_bad):
            flags.append('INCOMPLETE_ROI_SUPPORT')
        if not len(finite):
            flags.append('no_valid_pixels')
        if threshold is not None and not len(active):
            flags.append('empty_active_area')
        from .quality import pixel_diagnostics
        diagnostics, extra_flags = pixel_diagnostics(finite)
        flags.extend(extra_flags)
        row = {"frame": index, "time": times[index] if len(times) else None,
               "region": kind, "active_threshold": threshold,
               "trim_fraction_per_tail": trim if "trimmed_mean" in names else np.nan,
               "region_pixels": count, "nominal_roi_pixels": count,
               "configured_mask_excluded_pixels":int(declared_masked.sum()),
               "masked_pixels": int((mask & masked_out).sum()), "remaining_roi_pixels": int(remaining.sum()),
               "eligible_pixels": len(finite), "valid_pixels": len(finite), "nonfinite_pixels": nonfinite,
               "invalid_pixels": int((mask & invalid & ~masked_out).sum()),
               "imputed_pixels": int((mask & imputed & ~invalid & ~masked_out).sum()),
               "eligible_imputed_pixels": int((mask & imputed & eligible).sum()),
               "nominal_support_fraction": len(finite)/count if count else np.nan,
               "remaining_roi_support_fraction": len(finite)/int(remaining.sum()) if remaining.any() else np.nan,
               "imputed_fraction_of_eligible": int((mask & imputed & eligible).sum())/len(finite) if len(finite) else np.nan,
               "include_imputed": include_imputed, "zero_policy": zero_policy,
               "region_area_mm2": count*area_px, "remaining_roi_area_mm2": float(fraction[mask].sum())*area_px,
               "incomplete_area_support_pixels":int((mask & incomplete_area).sum()),
               "geometric_masked_area_mm2":float((1-fraction[mask]).sum())*area_px, "valid_area_mm2": np.nan if area_bad else float(fraction[mask & eligible].sum())*area_px,
               "active_pixels": len(active) if threshold is not None else np.nan,
               "active_area_mm2": float(fraction[mask & eligible & (array > threshold)].sum())*area_px if threshold is not None and not area_bad else np.nan,
               "active_fraction_of_valid": len(active)/len(finite) if threshold is not None and len(finite) else np.nan,
               "electrode_area_mm2": area if "area_normalized" in names else np.nan,
               "area_normalized_status": 'INCOMPLETE_ROI_SUPPORT' if 'area_normalized' in names and (bad or area_bad) else ('NO_ELIGIBLE_ROI' if 'area_normalized' in names and not len(finite) else 'supported'),
               "quality_flags": ";".join(flags)}
        row.update(diagnostics)
        if paired is not None:
            _add_ob_roi_statistics(row, target, groups, extrapolated, checked, area_px=area_px, policy=ob_policy, unit=display_unit)
        for name in names:
            value = np.nan
            if len(finite):
                if name == "mean":
                    value = finite.mean()
                elif name == "median":
                    value = np.median(finite)
                elif name == "trimmed_mean":
                    ordered = np.sort(finite); k = int(len(ordered)*trim)
                    value = ordered[k:len(ordered)-k].mean()
                elif name == "active_mean" and len(active):
                    value = active.mean()
                elif name == "area_normalized" and not bad and not area_bad:
                    # Do not silently treat unmeasured/nonfinite pixels as zero.
                    value = float((array[mask & eligible]*fraction[mask & eligible]).sum())*area_px/area
            row[columns[name]] = float(value)
        row.update(value=row[columns[primary]], label=labels[primary], primary_method=primary)
        rows.append(row)
    if footprints:
        common_count = int(common_measured.sum()) if common_measured is not None else 0
        for row, image in zip(rows, images):
            present = bool(row.get("ob_measured_union_pixels", 0))
            row.update(ob_common_measured_pixels=common_count if present else 0,
                       ob_common_measured_area_mm2=(common_count if present else 0) * area_px,
                       ob_common_measured_mean=float(np.asarray(image)[common_measured].mean()) if present and common_count else np.nan)
    return pd.DataFrame(rows), selected_mask, columns, labels


class SpatialMeasurementsSection(PipelineSection):
    id = "image_measurements"
    title = "Thickness / ROI measurements"
    requires = ("image_stack", "image_times")
    optional_inputs = ("nci_calibrated", "pixel_size_um", "image_unit", "image_pixel_states")
    produces = ("image_metric_values", "image_metric_label", "measurement_roi", "measurement_mask",
                "image_metrics_table", "measurement_columns", "measurement_labels")

    def run(self, session, config):
        table, mask, columns, labels = measure_stack(session.artifacts.require("image_stack"),
            session.artifacts.require("image_times"), config,
            pixel_size_um=session.artifacts.get("pixel_size_um"), unit=session.artifacts.get("image_unit", ""),
            calibrated=bool(session.artifacts.get("nci_calibrated", False)),
            pixel_states=session.artifacts.get("image_pixel_states"),
            quantity_kind=(session.artifacts.get("image_quantity") or {}).get("kind") if session.config.get("workflow",{}).get("scientific_policy")=="v3" else None)
        # Preserve explicitly saved legacy labels for the legacy default mean.
        label = labels[table.primary_method.iloc[0]]
        if not config.get("methods") and config.get("label") and "ob_support_policy" not in table:
            label = config["label"]; table["label"] = label
        return SectionOutcome(self.id, SectionState.COMPLETED,
            f"Measured {len(table)} frames using {', '.join(columns)}. Nonfinite and empty regions are flagged; images are unchanged.",
            {"image_metric_values": table.value.tolist(), "image_metric_label": label,
             "measurement_roi": config.get("roi") or {}, "measurement_mask": mask,
             "image_metrics_table": table, "measurement_columns": columns, "measurement_labels": labels})
