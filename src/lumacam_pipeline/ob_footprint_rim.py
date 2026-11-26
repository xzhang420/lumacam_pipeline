"""Inward-only local-constant rim estimates and spatial holdout qualification."""
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .ob_footprint_stats import (
    SpatialBlocks, donor_metrics, inverse_error_bounds_under_dose, prediction_metrics, within_relative_error_limit,
)


@dataclass(frozen=True)
class _Rim:
    values: np.ndarray
    accepted: np.ndarray
    checked: np.ndarray
    causes: dict
    maps: dict
    diagnostics: dict


def _clear_rays(region, start_y, start_x, end_y, end_x):
    """Mask rays that traverse an unauthorized pixel or cross a blocked corner."""
    dy, dx = end_y - start_y, end_x - start_x
    n_steps = max(1, int(2 * np.max(np.maximum(np.abs(dy), np.abs(dx)), initial=0)))
    visible = np.ones(len(start_y), bool)
    previous_y, previous_x = start_y, start_x
    for step in range(1, n_steps + 1):
        y = np.rint(start_y + step / n_steps * dy).astype(int)
        x = np.rint(start_x + step / n_steps * dx).astype(int)
        visible &= region[y, x] & region[previous_y, x] & region[y, previous_x]
        previous_y, previous_x = y, x
    return visible


def _reach(region, donors, candidate, maximum):
    output = np.full(region.shape, np.inf, dtype=float)
    if not donors.any() or not candidate.any():
        return output
    distances, nearest = ndimage.distance_transform_edt(~donors, return_indices=True)
    y, x = np.nonzero(candidate & (distances <= maximum))
    ny, nx = nearest[:, y, x]
    visible = _clear_rays(region, y, x, ny, nx)
    output[y[visible], x[visible]] = distances[y[visible], x[visible]]
    return output


def _sample_coordinates(lattice, selection, circle, sector_midpoint):
    x, y = lattice.coordinates(selection)
    x, y = x - circle.x, y - circle.y
    return {
        "radial": np.hypot(x, y),
        "tangential": -x * np.sin(sector_midpoint) + y * np.cos(sector_midpoint),
        "x": x, "y": y,
    }


def _training_and_holdout(primary):
    groups = primary.group_means
    if len(groups) == 1:
        return primary.native, primary.available, primary.native, primary.available, None
    # The last physical acquisition group in the source order is withheld
    # whole. No values or validity from that group select training donor blocks.
    held = next(reversed(groups))
    train_groups = [key for key in groups if key != held]
    train_eligible = np.logical_and.reduce([primary.group_available[key] for key in train_groups])
    weight = sum(groups[key][0] for key in train_groups)
    train_native = sum(groups[key][1].astype(float) * groups[key][0] for key in train_groups) / weight
    return train_native, train_eligible, groups[held][1], primary.group_available[held], held


def _donors(lattice, region, radius, limit, edge_range, circle, midpoint, image, policy):
    valid = region & (radius <= limit) & (radius > limit - policy.donor_width_px)
    selected = lattice.complete(valid)
    # An occluded donor is excluded even if it would share a connected
    # component around the barrier. Its outward normal must be in the safe area.
    if selected.any():
        centers_x, centers_y = lattice.coordinates(selected)
        angle = np.arctan2(centers_y - circle.y, centers_x - circle.x)
        outward_x = np.rint(circle.x + edge_range * np.cos(angle)).astype(int)
        outward_y = np.rint(circle.y + edge_range * np.sin(angle)).astype(int)
        shape = region.shape
        inside = (outward_x >= 0) & (outward_x < shape[1]) & (outward_y >= 0) & (outward_y < shape[0])
        # For circles cropped by the detector, stop the ray at the boundary.
        # Clipping each endpoint can turn a radial ray, so shorten it along its
        # original direction before rounding the final detector coordinate.
        for i in np.flatnonzero(~inside):
            direction_x, direction_y = np.cos(angle[i]), np.sin(angle[i])
            bounds = [edge_range]
            if direction_x > 0:
                bounds.append((shape[1] - 1 - circle.x) / direction_x)
            elif direction_x < 0:
                bounds.append(-circle.x / direction_x)
            if direction_y > 0:
                bounds.append((shape[0] - 1 - circle.y) / direction_y)
            elif direction_y < 0:
                bounds.append(-circle.y / direction_y)
            reach = min(bounds)
            outward_x[i] = np.clip(np.rint(circle.x + reach * direction_x), 0, shape[1] - 1)
            outward_y[i] = np.clip(np.rint(circle.y + reach * direction_y), 0, shape[0] - 1)
        keep = _clear_rays(region, np.rint(centers_y).astype(int), np.rint(centers_x).astype(int), outward_y, outward_x)
        selected[np.flatnonzero(selected)] = keep
    metrics = donor_metrics(lattice.means(image, selected), _sample_coordinates(lattice, selected, circle, midpoint), policy)
    return lattice.mask(selected), metrics


def _inside_stratum(reach, lower, upper):
    return (reach > lower) & (reach <= upper)


def _score_internal(
    lattice, geometric_band, holdout_band, holdout_values, hold_reach, mean,
    lower, upper, circle, midpoint, policy, family_size, dose_uncertainty,
):
    potential = lattice.complete(geometric_band)
    eligible = lattice.complete(holdout_band & _inside_stratum(hold_reach, lower, upper))
    values = lattice.means(holdout_values, eligible)
    positive = np.isfinite(values) & (values > 0)
    eligible[np.flatnonzero(eligible)] = positive
    values = values[positive]
    expected = int(potential.sum())
    count = len(values)
    fraction = count / expected if expected else 0.
    detail = {
        "possible_geometric_holdout_blocks": expected,
        "positive_holdout_blocks": count,
        "holdout_fraction_of_geometric_band": fraction,
        "nonpositive_or_nonfinite_holdout_blocks": int((~positive).sum()),
    }
    if fraction < policy.min_validation_fraction:
        return {**detail, "status": "insufficient_holdout_coverage"}, eligible, 0.
    metrics = prediction_metrics(
        values, np.full(count, mean), _sample_coordinates(lattice, eligible, circle, midpoint), policy, family_size,
        dose_relative_uncertainty=dose_uncertainty,
    )
    reach = float(np.max(hold_reach.ravel()[lattice.indices(eligible)], initial=0))
    return {**detail, **metrics, "maximum_validated_reach_px": reach}, eligible, reach


def _score_external(lattice, candidate, mean, external, circle, midpoint, policy, family_size):
    possible = lattice.complete(candidate)
    selected = lattice.complete(candidate & external.trusted)
    observed = lattice.means(external.native, selected)
    valid = np.isfinite(observed) & (observed > 0)
    selected[np.flatnonzero(selected)] = valid
    observed = observed[valid]
    coverage = len(observed) / possible.sum() if possible.any() else 0.
    detail = {"possible_blocks": int(possible.sum()), "observed_blocks": int(len(observed)), "fraction": float(coverage)}
    dose = policy.dose_relative_uncertainty
    if coverage < policy.min_validation_fraction:
        score = {"status": "insufficient_independent_coverage", "dose_classification": "unconfirmed"}
    else:
        score = prediction_metrics(
            observed, np.full(len(observed), mean),
            _sample_coordinates(lattice, selected, circle, midpoint), policy, family_size,
            dose_relative_uncertainty=dose,
        )

    best_error, worst_error = inverse_error_bounds_under_dose(observed / mean, dose)
    best_within = within_relative_error_limit(best_error, policy.max_tail_error)
    robust = within_relative_error_limit(worst_error, policy.max_tail_error)
    # Block errors can withhold qualification. Only confidence bounds on the
    # stratum can establish disagreement, even for a large local exceedance.
    contradicts = np.full(len(observed), score.get("dose_classification") == "contradicted", dtype=bool)
    verified = robust & (score["status"] == "passed")
    unconfirmed = ~(contradicts | verified)
    selected_ids = np.flatnonzero(selected)

    def block_mask(selection):
        return lattice.mask(selected_ids[selection]) & external.trusted & (external.native > 0)

    contradicted_pixels = block_mask(contradicts)
    unconfirmed_pixels = block_mask(unconfirmed)
    checked_pixels = block_mask(verified)
    return ({
        **detail, "dose_classification": "unconfirmed", **score,
        "block_inverse_denominator_limit": policy.max_tail_error,
        "contradicted_blocks": int(contradicts.sum()),
        "contradicted_pixels": int(contradicted_pixels.sum()),
        "best_dose_exceedance_blocks": int((~best_within).sum()),
        "dose_ambiguous_blocks": int((best_within & ~robust).sum()),
        "unconfirmed_blocks": int(unconfirmed.sum()),
        "unconfirmed_pixels": int(unconfirmed_pixels.sum()),
        "qualified_pixels": int(checked_pixels.sum()),
    }, checked_pixels, contradicted_pixels, unconfirmed_pixels)


def bounded_rim(recipe, primary, measured, external, dtype, *, measured_group_dose_verified):
    """Build a bounded exploratory layer in detector coordinates."""
    policy = recipe.rim
    lattice = SpatialBlocks(recipe.grid_shape, policy.block_y, policy.block_x, policy.buffer_px)
    circle = primary.geometry.circle
    trusted_limit = primary.geometry.trusted_radius
    guard_width = max(2 * primary.geometry.margin, float(policy.buffer_px))
    maximum_reach = policy.distance_edges_px[-1]
    hidden_limit = trusted_limit - maximum_reach
    radial = primary.radial
    y, x = np.ogrid[:radial.shape[0], :radial.shape[1]]
    angle = np.mod(np.arctan2(y - circle.y, x - circle.x), 2 * np.pi)
    sectors = np.floor(angle * policy.sectors / (2 * np.pi)).astype(np.int32).clip(0, policy.sectors - 1)
    segments = np.unique(recipe.segments[recipe.segments > 0])
    family_size = max(1, len(segments)) * policy.sectors * len(policy.distance_edges_px)
    values = np.full(recipe.grid_shape, np.nan, dtype=dtype)
    accepted = np.zeros(recipe.grid_shape, bool)
    checked = np.zeros_like(accepted)
    witness_contradicted = np.zeros_like(accepted)
    witness_unconfirmed = np.zeros_like(accepted)
    all_donors = np.zeros_like(accepted)
    training_donors = np.zeros_like(accepted)
    holdout_pixels = np.zeros_like(accepted)
    all_reach = np.full(recipe.grid_shape, np.nan)
    diagnostic_reach = np.full(recipe.grid_shape, np.nan)
    candidate_all = recipe.target & ~measured & primary.available & (radial > trusted_limit + guard_width)
    training_native, training_available, holdout_native, holdout_available, held_group = _training_and_holdout(primary)
    holdout_dose_uncertainty = policy.dose_relative_uncertainty if held_group is not None else 0.
    group_basis_status = "eligible"
    if held_group is not None and not measured_group_dose_verified:
        group_basis_status = "unverified_common_reference_or_dose_basis"
    elif holdout_dose_uncertainty is None:
        group_basis_status = "dose_relative_uncertainty_missing"
    records = []
    bounds = tuple(zip((0., *policy.distance_edges_px[:-1]), policy.distance_edges_px))

    potentially_reachable = candidate_all & (radial <= trusted_limit + maximum_reach)

    def components():
        for segment in segments:
            segment_mask = recipe.segments == segment
            for sector in range(policy.sectors):
                wedge = (sectors == sector) & segment_mask
                relevant = potentially_reachable & wedge
                if not relevant.any():
                    continue
                midpoint = 2 * np.pi * (sector + 0.5) / policy.sectors
                labels, _ = ndimage.label(wedge & primary.available)
                for component_id in np.unique(labels[relevant]):
                    yield segment, sector, wedge, midpoint, labels, component_id

    actual_components = sum(1 for _ in components())
    family_size = max(family_size, actual_components * len(bounds))

    for segment, sector, wedge, midpoint, labels, component_id in components():
        component = labels == component_id
        candidates = candidate_all & component
        # The ray to the start of the prediction band must be clear for
        # every donor. A target ray is checked again to its actual pixel.
        full_donors, full_stats = _donors(
            lattice, component, radial, trusted_limit, trusted_limit + guard_width,
            circle, midpoint, primary.native, policy,
        )
        all_donors |= full_donors
        real_reach = _reach(component, full_donors, candidates, maximum_reach)
        identified = np.isfinite(real_reach)
        all_reach[identified] = real_reach[identified]
        if held_group is None:
            training_region = component
        else:
            # A physically separate acquisition can have its own missing
            # data; only its native safe component selects training.
            training_labels, _ = ndimage.label(wedge & training_available)
            anchor_ids = np.unique(training_labels[component & training_available])
            training_region = np.isin(training_labels, anchor_ids[anchor_ids > 0])
        train_donors, train_stats = _donors(
            lattice, training_region, radial, hidden_limit, hidden_limit + guard_width,
            circle, midpoint, training_native, policy,
        )
        training_donors |= train_donors
        nominal_holdout = wedge & (radial > hidden_limit + guard_width) & (radial <= trusted_limit)
        hold_local = nominal_holdout & holdout_available & training_region
        hold_reach = _reach(training_region, train_donors, hold_local, maximum_reach)
        hold_has_reach = np.isfinite(hold_reach)
        diagnostic_reach[hold_has_reach] = hold_reach[hold_has_reach]
        lower_passed = True
        for stratum, (lower, upper) in enumerate(bounds):
            proposal = candidates & _inside_stratum(real_reach, lower, upper)
            record = {
                "segment": int(segment), "sector": sector, "component": component_id, "stratum": stratum,
                "inner_reach_px_exclusive": lower, "outer_reach_px_inclusive": upper,
                "candidate_pixels": int(proposal.sum()), "accepted_pixels": 0,
                "donor": full_stats, "holdout_training_donor": train_stats,
            }
            records.append(record)
            if upper <= guard_width:
                record["status"] = "reach_inside_guard_or_buffer"
                continue
            if not lower_passed:
                record["status"] = "nearer_stratum_withheld"
                continue
            if group_basis_status != "eligible":
                record["status"] = group_basis_status
                lower_passed = False
                continue
            if full_stats["status"] != "passed" or train_stats["status"] != "passed":
                record["status"] = "donor_evidence_withheld"
                lower_passed = False
                continue
            geometric_band = nominal_holdout & (radial > hidden_limit + lower) & (radial <= hidden_limit + upper)
            score, hold_selection, validation_reach = _score_internal(
                lattice, geometric_band, hold_local, holdout_native, hold_reach, train_stats["mean"],
                lower, upper, circle, midpoint, policy, family_size, holdout_dose_uncertainty,
            )
            holdout_pixels |= lattice.mask(hold_selection)
            record["holdout"] = score
            record["status"] = score["status"]
            if score["status"] != "passed":
                lower_passed = False
                continue
            qualified = proposal & (real_reach <= validation_reach)
            accepted |= qualified
            actual_value = dtype.type(full_stats["mean"])
            values[qualified] = actual_value
            record["accepted_pixels"] = int(qualified.sum())
            record["insufficient_tested_reach_pixels"] = int((proposal & ~qualified).sum())
            if external is not None:
                score, verified, contradicted, unconfirmed = _score_external(
                    lattice, qualified, float(actual_value), external, circle, midpoint, policy, family_size,
                )
                record["independent_validation"] = score
                checked |= verified
                witness_contradicted |= contradicted
                witness_unconfirmed |= unconfirmed
            # A farther stratum must not be offered behind a shortfall.
            if (proposal & ~qualified).any():
                lower_passed = False

    accepted_records = [record for record in records if record["accepted_pixels"]]
    accepted_scores = [record["holdout"] for record in accepted_records]
    envelope = None
    if accepted_scores:
        inverse = [score["signed_inverse_denominator_bias"] for score in accepted_scores]
        envelope = {
            "strata_with_accepted_pixels": len(accepted_scores),
            "signed_inverse_bias_range": [min(inverse), max(inverse)],
            "largest_abs_inverse_bias_upper": max(score["inverse_denominator_abs_bias_upper"] for score in accepted_scores),
            "largest_inverse_error_p95_upper": max(score["inverse_denominator_abs_error_p95_upper"] for score in accepted_scores),
        }
    return _Rim(values, accepted, checked, {
        "rim_no_visible_donor_within_reach": candidate_all & ~np.isfinite(all_reach),
        "rim_evidence_withheld": candidate_all & np.isfinite(all_reach) & ~accepted,
        "rim_witness_contradicted_block": witness_contradicted,
        "rim_witness_unconfirmed_block": witness_unconfirmed,
    }, {
        "rim_sector": sectors,
        "rim_donor_pixels": all_donors,
        "rim_holdout_training_donor_pixels": training_donors,
        "rim_holdout_pixels": holdout_pixels,
        "rim_reach_px": all_reach,
        "rim_holdout_reach_px": diagnostic_reach,
    }, {
        "held_out_acquisition_group": held_group,
        "held_out_acquisition_basis_status": group_basis_status,
        "held_out_dose_relative_uncertainty": holdout_dose_uncertainty,
        "witness_contradicted_block_pixels": int(witness_contradicted.sum()),
        "witness_unconfirmed_block_pixels": int(witness_unconfirmed.sum()),
        "held_out_spatial_strip_width_px": maximum_reach,
        "train_donor_limit_radius_px": hidden_limit,
        "minimum_geometric_donor_gap_px": guard_width,
        "sector_origin": "positive detector column axis, increasing toward positive row axis",
        "block_origin": [0, 0],
        "confidence_family_strata": int(family_size),
        "accepted_spatial_holdout_error_envelope": envelope,
        "strata": records,
    })
