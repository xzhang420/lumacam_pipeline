"""Footprint evidence and the independent first-reference control on derived images."""

import numpy as np

from .time_contract import ContractError


OB_MASKS = ("ob_target", "ob_first_measured", "ob_measured", "ob_extrapolated", "ob_unsupported", "ob_externally_checked")
OB_DETAILS = frozenset((*OB_MASKS, "ob_first_measured_values", "ob_first_imputed", "ob_target_area_fraction"))


def ob_masks(state, shape, *, saved=False):
    """Validate aligned support classes. The initial region uses its own control."""
    if not isinstance(state, dict) or not OB_DETAILS.intersection(state):
        return None
    required = OB_DETAILS if saved else OB_MASKS[:4]
    if any(name not in state for name in required):
        raise ContractError("OB_FOOTPRINT_SUPPORT_INVALID", "OB footprint support arrays are incomplete.")
    masks = {}
    for name in OB_MASKS:
        if name not in state:
            continue
        value = np.asarray(state[name])
        if value.dtype != np.dtype(bool) or value.shape != shape:
            raise ContractError("OB_FOOTPRINT_SUPPORT_INVALID", f"{name} must be boolean and match the image.")
        masks[name] = value
    target, first, measured, estimated = (masks[name] for name in OB_MASKS[:4])
    unsupported = target & ~(measured | estimated)
    if np.any((first | measured | estimated) & ~target) or np.any(measured & estimated):
        raise ContractError("OB_FOOTPRINT_SUPPORT_INVALID", "OB support classes disagree with the target or overlap.")
    if "ob_unsupported" in masks and not np.array_equal(masks["ob_unsupported"], unsupported):
        raise ContractError("OB_FOOTPRINT_SUPPORT_INVALID", "Unsupported area disagrees with the measured and estimated masks.")
    if "ob_externally_checked" in masks and np.any(masks["ob_externally_checked"] & ~estimated):
        raise ContractError("OB_FOOTPRINT_SUPPORT_INVALID", "External checks apply only to inferred support.")
    if "ob_target_area_fraction" in state:
        fraction = np.asarray(state["ob_target_area_fraction"])
        if (fraction.shape != shape or not np.issubdtype(fraction.dtype, np.floating)
                or not np.isfinite(fraction).all() or np.any((fraction < 0) | (fraction > 1))
                or not np.array_equal(fraction > 0, target)):
            raise ContractError("OB_FOOTPRINT_SUPPORT_INVALID", "OB target area fractions must match the target and lie in [0,1].")
    if "ob_first_imputed" in state:
        imputed = np.asarray(state["ob_first_imputed"])
        if imputed.dtype != np.dtype(bool) or imputed.shape != shape or np.any(imputed & ~first):
            raise ContractError("OB_FOOTPRINT_SUPPORT_INVALID", "The first-reference imputation mask must lie within its measured support.")
    if "ob_first_measured_values" in state:
        values = np.asarray(state["ob_first_measured_values"])
        if (values.shape != shape or not np.issubdtype(values.dtype, np.floating)
                or not np.array_equal(np.isfinite(values), first) or np.any(np.isinf(values))):
            raise ContractError("OB_FOOTPRINT_SUPPORT_INVALID", "The first-reference control must be finite exactly on its measured support.")
    masks["ob_unsupported"] = unsupported
    masks.setdefault("ob_externally_checked", np.zeros(shape, bool))
    return masks


def footprint_state(target_area, first_values, first_imputed, measured, estimated, *, externally_checked=False):
    """Build consistent, serializable state and cause masks on the current grid."""
    target_area = np.asarray(target_area, dtype=float)
    target = target_area > 0
    first = np.isfinite(first_values) & target
    measured = np.asarray(measured, bool) & target
    estimated = np.asarray(estimated, bool) & target & ~measured
    unsupported = target & ~(measured | estimated)
    return {"ob_target": target, "ob_target_area_fraction": target_area,
            "ob_first_measured": first, "ob_first_measured_values": np.where(first, first_values, np.nan),
            "ob_first_imputed": np.asarray(first_imputed, bool) & first,
            "ob_measured": measured, "ob_extrapolated": estimated, "ob_unsupported": unsupported,
            "ob_externally_checked": estimated & externally_checked,
            "reason_OB_EXTRAPOLATED": estimated, "reason_OB_UNSUPPORTED": unsupported}


def target_area(state, masks):
    return np.asarray(state.get("ob_target_area_fraction", masks["ob_target"]), dtype=float)


def first_control(image, state, masks):
    """Return the control values and generic imputation status for first support."""
    values = state.get("ob_first_measured_values", image)
    imputed = state.get("ob_first_imputed", state.get("imputed", False))
    return (np.where(masks["ob_first_measured"], values, np.nan),
            np.broadcast_to(np.asarray(imputed, dtype=bool), np.shape(image)))


def combine_ob_footprint(source_states, background_states, *, valid=None):
    """Classify supported differences by the weakest OB dependency."""
    states = [state for state in (source_states, background_states)
              if isinstance(state, dict) and OB_DETAILS.intersection(state)]
    if not states:
        return {}
    shape = np.shape(states[0].get("ob_target"))
    masks = [ob_masks(state, shape) for state in states]
    target = masks[0]["ob_target"]
    supported = target if valid is None else target & valid
    measured = supported & np.logical_and.reduce([mask["ob_measured"] for mask in masks])
    supported &= np.logical_and.reduce([mask["ob_measured"] | mask["ob_extrapolated"] for mask in masks])
    estimated = supported & ~measured
    unchecked = np.logical_or.reduce([mask["ob_extrapolated"] & ~mask["ob_externally_checked"] for mask in masks])
    unsupported = target & ~supported
    return {"ob_target": target, "ob_target_area_fraction": target_area(states[0], masks[0]),
            "ob_measured": measured, "ob_extrapolated": estimated, "ob_unsupported": unsupported,
            "ob_externally_checked": estimated & ~unchecked,
            "reason_OB_EXTRAPOLATED": estimated, "reason_OB_UNSUPPORTED": unsupported}


def subtract_ob_first_measured(source_image, source_states, background_image, background_states, output_states,
                               *, clip_negatives=False):
    """Subtract the BG in the first-reference control's own calibrated basis."""
    if "ob_target" not in output_states:
        return {}
    shape = np.shape(source_image)
    values, imputations = [], []
    for image, state in ((source_image, source_states), (background_image, background_states)):
        masks = ob_masks(state, shape)
        if masks:
            control, imputed = first_control(image, state, masks)
        else:
            from .reducers import pixel_support
            valid, imputed, _, _ = pixel_support(image, state)
            control = np.where(valid, image, np.nan)
        values.append(control)
        imputations.append(imputed)
    with np.errstate(over="ignore", invalid="ignore"):
        difference = values[0] - values[1]
    first = np.isfinite(difference) & output_states["ob_target"]
    if clip_negatives:
        difference = np.maximum(difference, 0)
    return {"ob_first_measured": first, "ob_first_measured_values": np.where(first, difference, np.nan),
            "ob_first_imputed": (imputations[0] | imputations[1]) & first}
