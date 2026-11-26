"""Guarded, detector-native open-beam denominators and support maps."""
from collections import deque
from dataclasses import dataclass

import numpy as np

from .ob_footprint_recipe import Circle, FootprintRecipe, load_recipe, parse_recipe, radial_grid
from .ob_footprint_stats import SpatialBlocks, overlap_metrics
from .time_contract import ContractError


ALGORITHM_VERSION = "ob-footprint-5"


@dataclass(frozen=True)
class ReferencePosition:
    acquisition_id: str
    frames: tuple
    frame_ids: tuple[str, ...]
    valid_masks: tuple | None = None
    acquisition_groups: tuple[str, ...] | None = None
    dose_evidence: dict | None = None


@dataclass(frozen=True)
class FootprintResult:
    denominator: np.ndarray
    first_measured_control: np.ndarray
    measured_control: np.ndarray
    first_measured: np.ndarray
    measured: np.ndarray
    estimated: np.ndarray
    externally_checked: np.ndarray
    target: np.ndarray
    unsupported: np.ndarray
    imputed: np.ndarray
    causes: dict
    maps: dict
    diagnostics: dict


@dataclass
class _Position:
    source: ReferencePosition
    geometry: object
    native: np.ndarray
    available: np.ndarray
    trusted: np.ndarray
    guard: np.ndarray
    radial: np.ndarray
    group_means: dict
    group_available: dict

    @property
    def id(self):
        return self.source.acquisition_id

    @property
    def frame_count(self):
        return len(self.source.frames)


def _failure(code, message, **details):
    return ContractError("OB_FOOTPRINT_" + code, message, **details)


def _position(recipe, geometry, source, dtype):
    if source.acquisition_id != geometry.acquisition_id:
        raise _failure("SOURCE_ID_MISMATCH", "Reference acquisition ID differs from its geometry declaration.")
    if len(source.frames) != len(source.frame_ids) or not len(source.frames):
        raise _failure("SOURCE_INCOMPLETE", "Each reference acquisition requires all frames and stable source IDs.")
    if any(not isinstance(key, str) or not key for key in source.frame_ids) or len(set(source.frame_ids)) != len(source.frame_ids):
        raise _failure("SOURCE_ID_INVALID", "Reference frame IDs must be unique nonempty strings.")
    groups = source.acquisition_groups
    if groups is None:
        groups = (source.acquisition_id,) * len(source.frames)
    if isinstance(groups, str) or len(groups) != len(source.frames) or any(not isinstance(key, str) or not key for key in groups):
        raise _failure("GROUPS_INVALID", "Physical acquisition group IDs must align with all frames.")
    images = [np.asarray(image, dtype=dtype) for image in source.frames]
    if any(image.shape != recipe.grid_shape for image in images):
        raise _failure("GRID_MISMATCH", "Reference frames must match the declared native detector grid.")
    stack = np.stack(images)
    valid = np.isfinite(stack) & (stack >= 0)
    if source.valid_masks is not None:
        if len(source.valid_masks) != len(stack):
            raise _failure("SOURCE_STATE_INVALID", "Reference frame states must align with all selected frames.")
        for index, mask in enumerate(source.valid_masks):
            mask = np.asarray(mask)
            if mask.shape != recipe.grid_shape or mask.dtype != np.dtype(bool):
                raise _failure("SOURCE_STATE_INVALID", "Reference validity masks must be boolean and match the detector grid.")
            valid[index] &= mask
    available = valid.all(axis=0) & ~recipe.exclusions & (recipe.segments > 0)
    if geometry.valid_mask is not None:
        available &= geometry.valid_mask
    radial = radial_grid(recipe.grid_shape, geometry.circle)
    interior = radial <= geometry.trusted_radius
    trusted = available & interior
    guard = ~interior & (radial <= geometry.circle.radius + geometry.margin)
    with np.errstate(invalid="ignore", over="ignore"):
        native = np.mean(stack, dtype=dtype, axis=0)
    available &= np.isfinite(native)
    trusted &= available
    native[~trusted] = np.nan
    group_means, group_available = {}, {}
    for group in dict.fromkeys(groups):
        indices = [i for i, identity in enumerate(groups) if identity == group]
        with np.errstate(invalid="ignore", over="ignore"):
            mean = np.mean(stack[indices], dtype=dtype, axis=0)
        supported = valid[indices].all(axis=0) & np.isfinite(mean) & ~recipe.exclusions & (recipe.segments > 0)
        if geometry.valid_mask is not None:
            supported &= geometry.valid_mask
        mean[~(supported & interior)] = np.nan
        group_means[group] = (len(indices), mean)
        group_available[group] = supported
    return _Position(source, geometry, native, available, trusted, guard, radial, group_means, group_available)


def _verified_measured_dose(source):
    evidence = source.dose_evidence
    if not isinstance(evidence, dict):
        return False
    target = evidence.get("target")
    contributors = evidence.get("frames")
    if (not isinstance(target, (int, float)) or isinstance(target, bool)
            or not np.isfinite(target) or target <= 0
            or not isinstance(evidence.get("common_basis_id"), str) or not evidence["common_basis_id"]
            or evidence.get("estimated_dose") is not False
            or evidence.get("duplicate_exposure_conflict")
            or evidence.get("compatible") is False
            or not isinstance(contributors, list) or len(contributors) != len(source.frames)):
        return False
    for row in contributors:
        integral = row.get("dose") if isinstance(row, dict) else None
        if (not isinstance(integral, (int, float)) or isinstance(integral, bool)
                or not np.isfinite(integral) or integral <= 0 or row.get("verification") != "verified_measured"):
            return False
    return True


def _rejection(position, primary, accepted):
    source, geometry = position.source, position.geometry
    doses = (source.dose_evidence, primary.source.dose_evidence)
    if geometry.basis_id != primary.geometry.basis_id or any(not isinstance(item, dict) or not item for item in doses):
        return "unverified_common_reference_or_dose_basis"
    if any(item.get("estimated_dose") for item in doses):
        return "estimated_dose"
    if any(item.get("duplicate_exposure_conflict") for item in doses):
        return "conflicting_duplicate_exposure_evidence"
    if any(item.get("compatible") is False for item in doses):
        return "failed_dose_equivalence"
    if not all(_verified_measured_dose(pos) for pos in (source, primary.source)):
        return "unverified_common_reference_or_dose_basis"
    if any(doses[0][key] != doses[1][key] for key in ("common_basis_id", "target")):
        return "failed_dose_equivalence"
    for contributor in accepted:
        if (
            source.acquisition_id == contributor.id
            or set(source.frame_ids) & set(contributor.source.frame_ids)
            or position.group_means.keys() & contributor.group_means.keys()
        ):
            return "source_or_acquisition_group_not_independent"
    if not np.any(position.trusted & (position.native > 0)):
        return "no_acquired_positive_trusted_reference"
    return None


def _admit_independent_reference(recipe, validation, primary, attempted, dtype):
    """Check the witness against the primary and every attempted construction source."""
    if recipe.validation is None:
        return None, "no_independent_reference_declared"
    if validation is None:
        return None, "source_unavailable_or_acquisition_qc_failed"
    try:
        external = _position(recipe, recipe.validation, validation, dtype)
    except ContractError as exc:
        return None, exc.code
    status = _rejection(external, primary, attempted)
    if status is not None:
        return None, status
    if recipe.rim.dose_relative_uncertainty is None:
        return None, "dose_relative_uncertainty_missing"
    return external, "eligible_for_independent_comparison"


def _describe(position):
    return {
        "acquisition_id": position.id,
        "frame_ids": list(position.source.frame_ids),
        "acquisition_groups": {name: count for name, (count, _) in position.group_means.items()},
        "dose_evidence": position.source.dose_evidence,
        "trusted_pixels": int(position.trusted.sum()),
        "trusted_zero_observations": int((position.trusted & (position.native == 0)).sum()),
    }


def _pair_tests(a, b):
    pairs = [("position_mean", "position_mean", a.native, b.native)]
    for group, (_, image) in a.group_means.items():
        if len(a.group_means) > 1:
            pairs.append((group, "position_mean", image, b.native))
    for group, (_, image) in b.group_means.items():
        if len(b.group_means) > 1:
            pairs.append(("position_mean", group, a.native, image))
    return pairs


def _overlap_paths(positions, edges, margin):
    """Audit connectivity, cycles and accumulated uncertainty without altering images."""
    connectivity = [[] for _ in positions]
    tree = [[] for _ in positions]
    links = set()
    for (i, j), (estimate, lower, upper) in edges.items():
        connectivity[i].append((j, estimate, lower, upper))
        connectivity[j].append((i, -estimate, -upper, -lower))
    offsets = {0: 0.}
    pending = deque([0])
    while pending:
        i = pending.popleft()
        for j, estimate, lower, upper in connectivity[i]:
            if j in offsets:
                continue
            offsets[j] = offsets[i] + estimate
            tree[i].append((j, estimate, lower, upper))
            tree[j].append((i, -estimate, -upper, -lower))
            links.add(tuple(sorted((i, j))))
            pending.append(j)

    loops = []
    for (i, j), (estimate, _, _) in edges.items():
        if (i, j) in links or i not in offsets or j not in offsets:
            continue
        discrepancy = float(np.expm1(estimate - (offsets[j] - offsets[i])))
        passed = np.isfinite(discrepancy) and abs(discrepancy) <= margin
        loops.append({"pair": [positions[i].id, positions[j].id],
                      "relative_cycle_residual": discrepancy if np.isfinite(discrepancy) else None,
                      "status": "passed" if passed else "cycle_residual_failed"})

    # Accumulate direct confidence intervals along each detector-position
    # path. Common prefix edges cancel rather than contributing uncertainty twice.
    paths = []
    for start in sorted(offsets):
        pending = [(start, None, 0., 0., 0., [positions[start].id])]
        while pending:
            i, parent, estimate, lower, upper, route = pending.pop()
            if i > start:
                spread = float(np.expm1(max(-lower, upper)))
                paths.append({
                    "positions": [positions[start].id, positions[i].id], "tree_path": route,
                    "log_response_ratio": estimate, "log_ratio_bounds_including_dose": [lower, upper],
                    "relative_scale_difference": float(np.expm1(estimate)),
                    "relative_scale_spread_upper": spread if np.isfinite(spread) else None,
                    "status": "passed" if np.isfinite(spread) and spread <= margin else "cumulative_scale_drift_failed",
                })
            for j, step, step_lower, step_upper in tree[i]:
                if parent != j:
                    pending.append((j, i, estimate + step, lower + step_lower, upper + step_upper,
                                    [*route, positions[j].id]))
    return offsets, paths, loops


def _union(positions, recipe):
    policy = recipe.overlap
    if len(positions) < 2:
        return positions, {"status": "no_additional_reference", "pairs": [], "loops": []}
    if policy.dose_relative_uncertainty is None:
        return positions[:1], {"status": "dose_relative_uncertainty_missing", "pairs": [], "loops": []}
    lattice = SpatialBlocks(recipe.grid_shape, policy.block_y, policy.block_x, policy.buffer_px)
    family = 0
    for index, a in enumerate(positions):
        for b in positions[index + 1:]:
            family += 1 + sum(len(pos.group_means) for pos in (a, b) if len(pos.group_means) > 1)
    edges = {}
    pairs = []
    conflicts = untested_intersections = False
    for index, a in enumerate(positions):
        for j, b in enumerate(positions[index + 1:], start=index + 1):
            intersection = a.trusted & b.trusted
            area = int(intersection.sum())
            pair = {"positions": [a.id, b.id], "overlap_pixels": area, "tests": []}
            pairs.append(pair)
            if not area:
                pair["status"] = "disjoint"
                continue
            if area < policy.min_overlap_pixels:
                pair["status"] = "insufficient_overlap_pixels"
                untested_intersections = True
                continue
            selected = lattice.complete(intersection)
            x, y = lattice.coordinates(selected)
            for a_name, b_name, a_image, b_image in _pair_tests(a, b):
                a_means = lattice.means(a_image, selected)
                b_means = lattice.means(b_image, selected)
                spectral = (a_means > 0) & (b_means > 0) & np.isfinite(a_means) & np.isfinite(b_means)
                retained = selected.copy()
                retained[np.flatnonzero(retained)] = spectral
                usable = int(np.count_nonzero(lattice.mask(retained) & (a_image > 0) & (b_image > 0)))
                if usable < policy.min_overlap_pixels:
                    pair["tests"].append({"groups": [a_name, b_name], "usable_overlap_pixels": usable,
                                          "status": "insufficient_positive_overlap_pixels"})
                    continue
                metrics = overlap_metrics(a_means[spectral], b_means[spectral],
                                          {"x": x[spectral], "y": y[spectral]}, policy, family)
                pair["tests"].append({
                    "groups": [a_name, b_name], "usable_overlap_pixels": usable,
                    "nonpositive_or_nonfinite_blocks": int((~spectral).sum()), **metrics,
                })
            statuses = {test["status"] for test in pair["tests"]}
            if statuses == {"passed"}:
                pair["status"] = "passed"
                main_test = pair["tests"][0]
                symmetric_error = main_test["mean_symmetric_relative_residual"]
                estimate = float(np.log1p(symmetric_error / 2) - np.log1p(-symmetric_error / 2))
                edges[index, j] = (estimate, *main_test["log_response_ratio_interval_with_dose"])
            elif statuses & {"equivalence_failed", "directional_residual_failed", "local_residual_failed"}:
                pair["status"] = "overlap_conflict"
                conflicts = True
            else:
                pair["status"] = "insufficient_overlap_evidence"
                untested_intersections = True

    offsets, paths, loops = _overlap_paths(positions, edges, policy.equivalence_margin)
    status = "passed"
    if conflicts or any(loop["status"] != "passed" for loop in loops):
        status = "inconsistent_overlap"
    elif untested_intersections:
        status = "unverified_intersecting_pair"
    elif len(offsets) != len(positions):
        status = "disconnected_or_insufficient_overlap"
    elif any(path["status"] != "passed" for path in paths):
        status = "cumulative_scale_drift_failed"
    diagnostics = {
        "status": status, "pairs": pairs, "loops": loops, "scale_paths": paths,
        "log_offsets_from_primary": {positions[i].id: offset for i, offset in offsets.items()},
        "scale_spread_margin": policy.equivalence_margin,
        "scale_policy": "Conservative spanning-tree bounds with fixed common dose. Every overlapping pair must pass directly.",
    }
    return (positions if status == "passed" else positions[:1]), diagnostics


def _native_union(positions, shape, dtype):
    total = np.zeros(shape, np.float64)
    contributors = np.zeros(shape, np.int32)
    for position in positions:
        total[position.trusted] += position.native[position.trusted] * np.float64(position.frame_count)
        contributors[position.trusted] += position.frame_count
    measured = np.divide(total, contributors, out=np.full(shape, np.nan), where=contributors > 0).astype(dtype)
    return measured, contributors


def _binned(values, available, positions, segments, bin_y, bin_x):
    """Smooth only full homogeneous blocks; split all mixed blocks into native pixels."""
    shape = values.shape
    by, bx = shape[0] // bin_y, shape[1] // bin_x

    def blocks(array):
        return array.reshape(by, bin_y, bx, bin_x)

    selection = blocks(available).all(axis=(1, 3))
    segment_blocks = blocks(segments)
    selection &= (segment_blocks == segment_blocks[:, :1, :, :1]).all(axis=(1, 3))
    for position in positions:
        supported = blocks(position.trusted)
        selection &= (supported == supported[:, :1, :, :1]).all(axis=(1, 3))
    means = blocks(values).mean(axis=(1, 3))
    expand = lambda array: np.repeat(np.repeat(array, bin_y, axis=0), bin_x, axis=1)
    return np.where(expand(selection), expand(means), values), selection, expand


def _prepared(positions, shape, segments, bin_y, bin_x, dtype, clip_roi, clip_percentile):
    native, contributors = _native_union(positions, shape, dtype)
    observed = (contributors > 0) & np.isfinite(native)
    positive = observed & (native > 0)
    global_mean = float(np.mean(native[positive], dtype=np.float64)) if positive.any() else None
    floored = positive & (native < global_mean) if global_mean is not None else positive
    prepared = native.copy()
    if global_mean is not None:
        prepared[floored] = global_mean
    prepared, full, expand = _binned(prepared, observed, positions, segments, bin_y, bin_x)
    imputed = np.where(expand(full), expand(floored.reshape(full.shape[0], bin_y, full.shape[1], bin_x).any(axis=(1, 3))), floored)
    valid = observed & np.isfinite(prepared) & (prepared > 0)
    threshold = None
    if clip_percentile is not None:
        if not isinstance(clip_roi, dict):
            raise _failure("CLIP_INVALID", "Reference percentile clipping requires a circular ROI in trusted support.")
        geometry = {
            "x": clip_roi.get("x", clip_roi.get("x0")),
            "y": clip_roi.get("y", clip_roi.get("y0")),
            "radius": clip_roi.get("radius", clip_roi.get("r0")),
        }
        circle = Circle.parse(geometry)
        if (circle.x - circle.radius < 0 or circle.y - circle.radius < 0
                or circle.x + circle.radius > shape[1] - 1 or circle.y + circle.radius > shape[0] - 1):
            raise _failure("CLIP_OUTSIDE_SUPPORT", "The complete clipping ROI must lie within the trusted detector region.")
        roi = radial_grid(shape, circle) <= circle.radius
        if not roi.any() or (roi & ~valid).any():
            raise _failure("CLIP_OUTSIDE_SUPPORT", "The complete clipping ROI must lie within positive trusted reference support.")
        if not np.isfinite(clip_percentile) or not 0 <= clip_percentile <= 100:
            raise _failure("CLIP_INVALID", "Reference clipping percentile must lie in [0, 100].")
        threshold = float(np.percentile(prepared[roi], clip_percentile))
        changed = valid & (prepared < threshold)
        prepared[changed] = threshold
        imputed |= changed
    prepared[~valid] = np.nan
    return prepared, valid, (imputed & valid), contributors, {
        "operator": "trusted_positive_mean_floor_then_homogeneous_block_mean",
        "global_positive_mean": global_mean,
        "percentile_floor": threshold,
        "trusted_source_pixels": int(observed.sum()),
        "positive_denominator_pixels": int(valid.sum()),
        "mixed_block_pixels_at_native_resolution": int((~expand(full) & observed).sum()),
        "floor_imputed_pixels": int((imputed & valid).sum()),
        "mean_floor_changed_pixels": int(floored.sum()),
    }


def build_footprint(
    recipe: FootprintRecipe, primary: ReferencePosition, *, additional=(), validation=None,
    bin_y=1, bin_x=1, clip_roi=None, clip_percentile=None, compute_dtype=np.float32,
    legacy_control=None,
):
    """Freeze measured denominators before estimating any unobserved response."""
    shape = recipe.grid_shape
    if any(isinstance(b, bool) or not isinstance(b, (int, np.integer)) or b < 1 for b in (bin_y, bin_x)):
        raise _failure("BINS_INVALID", "Reference bin sizes must be positive integers.")
    if shape[0] % bin_y or shape[1] % bin_x:
        raise _failure("GRID_MISMATCH", "Reference bin dimensions must divide the declared native grid.")
    dtype = np.dtype(compute_dtype)
    if dtype.kind != "f":
        raise _failure("DTYPE_INVALID", "Reference computation requires a floating-point output type.")
    primary = _position(recipe, recipe.primary, primary, dtype)
    additional = tuple(additional)
    if len({source.acquisition_id for source in additional}) != len(additional):
        raise _failure("SOURCE_ID_INVALID", "Supplemental reference data must have unique acquisition IDs.")
    supplied = {source.acquisition_id: source for source in additional}
    if validation is not None and recipe.validation is None:
        raise _failure("UNDECLARED_SOURCE", "The external validation reference has no recipe declaration.")
    if set(supplied) - {position.acquisition_id for position in recipe.additional}:
        raise _failure("UNDECLARED_SOURCE", "A supplemental reference has no recipe declaration.")
    attempted = [primary]
    positions = [primary]
    rejected = []
    for declaration in recipe.additional:
        source = supplied.get(declaration.acquisition_id)
        reason = "source_unavailable_or_acquisition_qc_failed"
        if source is not None:
            try:
                position = _position(recipe, declaration, source, dtype)
            except ContractError as exc:
                reason = exc.code
            else:
                reason = _rejection(position, primary, attempted)
                attempted.append(position)
                if reason is None:
                    positions.append(position)
        if reason is not None:
            rejected.append({"acquisition_id": declaration.acquisition_id, "reason": reason})
    if rejected:
        admitted = positions[:1]
        overlap = {"status": "supplemental_source_rejected", "pairs": [], "loops": []}
    else:
        admitted, overlap = _union(positions, recipe)
    overlap["rejected_sources"] = rejected

    first_control, first_valid, first_imputed, first_contributors, first_preparation = _prepared(
        positions[:1], shape, recipe.segments, bin_y, bin_x, dtype, clip_roi, clip_percentile,
    )
    if len(admitted) == 1:
        control, valid, floor_imputed, contributors, preparation = (
            first_control, first_valid, first_imputed, first_contributors, first_preparation,
        )
    else:
        control, valid, floor_imputed, contributors, preparation = _prepared(
            admitted, shape, recipe.segments, bin_y, bin_x, dtype, clip_roi, clip_percentile,
        )
    measured = valid & recipe.target
    first_measured = first_valid & recipe.target
    estimated = np.zeros(shape, bool)
    checked = np.zeros(shape, bool)
    inferred = np.full(shape, np.nan, dtype=dtype)
    causes = {
        "outside_target": ~recipe.target,
        "excluded_or_unauthorized_segment": recipe.target & (recipe.exclusions | (recipe.segments == 0)),
        "primary_guard": recipe.target & primary.guard & ~measured,
        "primary_data_unavailable": recipe.target & ~primary.available & ~measured,
        "zero_observed_denominator": recipe.target & (contributors > 0) & ~measured,
    }
    maps = {
        "primary_trusted": primary.trusted,
        "primary_guard": primary.guard,
        "segments": recipe.segments,
        "exclusions": recipe.exclusions,
        "contributors": contributors,
        "first_measured_control": first_control,
        "first_measured_imputed": first_imputed & first_measured,
        "measured_control": control,
        "admitted_position_masks": np.stack([position.trusted for position in admitted]),
        "attempted_position_masks": np.stack([position.trusted for position in attempted]),
    }
    multiplier = np.full(shape, np.nan, dtype=dtype)
    np.divide(control, first_control, out=multiplier, where=first_measured & measured)
    maps["first_measured_multiplier"] = multiplier
    rim_diagnostics = None
    if recipe.rim is not None:
        from .ob_footprint_rim import bounded_rim

        external, external_status = _admit_independent_reference(recipe, validation, primary, attempted, dtype)
        rim = bounded_rim(recipe, primary, measured, external, dtype,
                          measured_group_dose_verified=_verified_measured_dose(primary.source))
        inferred, estimated, checked = rim.values, rim.accepted, rim.checked
        causes.update(rim.causes)
        maps.update(rim.maps)
        rim_diagnostics = {**rim.diagnostics, "independent_reference_status": external_status,
                           "independent_reference": _describe(external) if external is not None else None}
    denominator = np.where(measured, control, inferred)
    if not np.array_equal(denominator[measured], control[measured]):
        raise AssertionError("Measured control values changed while adding OB estimates.")
    unsupported = recipe.target & ~(measured | estimated)
    causes["unsupported"] = unsupported
    counts = {
        "target": int(recipe.target.sum()), "first_measured": int(first_measured.sum()),
        "measured": int(measured.sum()), "estimated": int(estimated.sum()),
        "externally_checked": int(checked.sum()), "unsupported": int(unsupported.sum()),
    }
    old_overlap = None
    external_conflicts = any(
        row.get("independent_validation", {}).get("dose_classification") == "contradicted"
        for row in (rim_diagnostics or {}).get("strata", [])
    )
    if legacy_control is not None:
        previous = np.asarray(legacy_control)
        if previous.shape != shape:
            raise _failure("GRID_MISMATCH", "Comparative legacy control must match the declared native detector grid.")
        common = first_measured & np.isfinite(previous) & (previous > 0)
        difference = first_control[common].astype(float) - previous[common]
        old_overlap = {
            "overlap_pixels": int(common.sum()),
            "changed_pixels": int(np.count_nonzero(difference)),
            "target_pixels_only_with_positive_legacy_control": int((recipe.target & ~first_measured & np.isfinite(previous) & (previous > 0)).sum()),
            "mean_signed_relative_change": float(np.mean(difference / previous[common])) if common.any() else None,
            "max_absolute_change": float(np.max(np.abs(difference))) if common.any() else None,
        }
    diagnostics = {
        "algorithm_version": ALGORITHM_VERSION,
        "recipe": recipe.provenance(),
        "positions": [_describe(pos) for pos in attempted],
        "admitted_positions": [pos.id for pos in admitted],
        "overlap": overlap,
        "rim": rim_diagnostics,
        "first_preparation": first_preparation,
        "measured_preparation": preparation,
        "off_mode_overlap_comparison": old_overlap,
        "counts": counts,
        "fractions": {key: value / counts["target"] if counts["target"] else None
                      for key, value in counts.items() if key != "target"},
        "warnings": [
            message for condition, message in (
                (not counts["first_measured"], "Original footprint mean is unavailable on the target."),
                (counts["unsupported"], "Part of the target has unknown response."),
                (recipe.mode == "rim" and not counts["estimated"], "No target pixels qualify for an exploratory estimate."),
                (rim_diagnostics and rim_diagnostics["held_out_acquisition_basis_status"] != "eligible",
                 "Combined runs require verified common measured dose and a relative dose uncertainty bound. Select a single physical run to use a spatial holdout."),
                (counts["estimated"], "Predicted response has shared error across frames. Internal spatial holdouts describe model behavior."),
                (overlap["status"] == "dose_relative_uncertainty_missing",
                 "The measured union requires a declared relative dose uncertainty. Only primary measured support is used."),
                (external_conflicts or (rim_diagnostics and rim_diagnostics["witness_contradicted_block_pixels"]),
                 "An independent reference disagreed beyond tolerance across the allowable dose scales."),
                (rim_diagnostics and rim_diagnostics["witness_unconfirmed_block_pixels"],
                 "Some compared exploratory pixels lack external confirmation within the declared error and dose bounds."),
            ) if condition
        ],
    }
    return FootprintResult(
        denominator, first_control, control, first_measured, measured, estimated, checked,
        recipe.target, unsupported, (floor_imputed & measured) | estimated, causes, maps, diagnostics,
    )
