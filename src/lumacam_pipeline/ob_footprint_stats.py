"""Spatial sampling and prespecified diagnostics for OB footprint comparisons."""
import math

import numpy as np
from scipy.stats import binom


class SpatialBlocks:
    """A fixed detector-anchored lattice of equal-area, separated rectangles."""

    def __init__(self, shape, block_y, block_x, buffer_px):
        self.shape = shape
        self.block_y = block_y
        self.block_x = block_x
        self.buffer_px = buffer_px
        yy, xx = np.ogrid[:block_y, :block_x]
        self._offsets = (yy * shape[1] + xx).ravel()
        starts_y = np.arange(0, shape[0] - block_y + 1, block_y + buffer_px)
        starts_x = np.arange(0, shape[1] - block_x + 1, block_x + buffer_px)
        yy, xx = np.meshgrid(starts_y, starts_x, indexing="ij")
        self._starts = (yy * shape[1] + xx).ravel()
        self.x = xx.ravel() + (block_x - 1) / 2
        self.y = yy.ravel() + (block_y - 1) / 2

    def indices(self, selection=slice(None)):
        return self._starts[selection, None] + self._offsets[None, :]

    def complete(self, mask):
        return np.all(mask.ravel()[self.indices()], axis=1)

    def means(self, values, selection):
        return np.mean(values.ravel()[self.indices(selection)], axis=1, dtype=np.float64)

    def mask(self, selection):
        result = np.zeros(self.shape, bool)
        result.ravel()[self.indices(selection)] = True
        return result

    def coordinates(self, selection):
        return self.x[selection], self.y[selection]


def _bootstrap(samples, resamples, seed, *, tail=False):
    """Resample independent units with fixed seed and bounded working memory."""
    if np.ptp(samples) == 0:
        return np.full(resamples, samples[0]), np.full(resamples, abs(samples[0])) if tail else None
    rng = np.random.default_rng(seed)
    count = len(samples)
    size = max(1, min(resamples, 200000 // count))
    means = np.empty(resamples, float)
    tails = np.empty(resamples, float) if tail else None
    tail_index = math.ceil(0.95 * count) - 1
    for start in range(0, resamples, size):
        stop = min(start + size, resamples)
        batch = samples[rng.integers(count, size=(stop - start, count))]
        means[start:stop] = batch.mean(axis=1)
        if tail:
            tails[start:stop] = np.partition(np.abs(batch), tail_index, axis=1)[:, tail_index]
    return means, tails


def _quantile(values, probability, *, lower=False):
    return float(np.quantile(values, probability, method="lower" if lower else "higher"))


def _empirical_tail(values):
    index = math.ceil(0.95 * len(values)) - 1
    return float(np.partition(np.abs(values), index)[index])


def directional_spans(residual, coordinates):
    """Report each fitted change across its observed coordinate span."""
    spans = {}
    for key, coordinate in coordinates.items():
        axis = np.asarray(coordinate, float)
        centered = axis - axis.mean()
        ss = centered @ centered
        if ss <= np.finfo(float).eps:
            spans[key] = None
            continue
        spans[key] = float(((centered @ residual) / ss) * np.ptp(axis))
    return spans


def _passes_direction(spans, threshold, required):
    return all(spans.get(key) is not None for key in required) and all(
        value is None or abs(value) <= threshold for value in spans.values()
    )


def _symmetric_ratio(relative):
    return (2 + relative) / (2 - relative)


def _symmetric_relative(ratio):
    return 2 * (ratio - 1) / (ratio + 1)


def _absolute_error_bounds(low_ratio, high_ratio):
    """Minimum and maximum |ratio - 1| across a closed ratio interval."""
    distance_to_interval = np.maximum(0., np.maximum(low_ratio - 1., 1. - high_ratio))
    farthest_endpoint = np.maximum(np.abs(low_ratio - 1.), np.abs(high_ratio - 1.))
    return distance_to_interval, farthest_endpoint


def inverse_error_bounds_under_dose(observed_ratio, dose):
    """Best and worst possible inverse-denominator error at the declared dose bound."""
    return _absolute_error_bounds(observed_ratio * (1 - dose), observed_ratio * (1 + dose))


def within_relative_error_limit(error, limit):
    """Compare on the unit-ratio scale to keep an exact tolerance inclusive."""
    return 1. + error <= 1. + limit


def overlap_metrics(a, b, coordinates, policy, family_size):
    """Check equivalence with fixed normalization and explicit dose uncertainty."""
    alpha = (1 - policy.confidence) / (2 * family_size)
    evidence = {"blocks": int(len(a)), "adjusted_one_sided_alpha": alpha}
    if policy.dose_relative_uncertainty is None:
        return {**evidence, "status": "dose_relative_uncertainty_missing"}
    if len(a) < policy.min_blocks:
        return {**evidence, "status": "insufficient_blocks"}
    if (policy.resamples + 1) * alpha < 1:
        return {**evidence, "status": "insufficient_resampling_resolution"}
    xy = np.column_stack([coordinates["x"], coordinates["y"]])
    if np.linalg.matrix_rank(xy - xy.mean(axis=0)) < 2:
        return {**evidence, "status": "insufficient_directional_support"}
    residual = 2 * (b - a) / (a + b)
    means, _ = _bootstrap(residual, policy.resamples, policy.seed)
    dose = policy.dose_relative_uncertainty
    low_ratio = _symmetric_ratio(_quantile(means, alpha, lower=True)) * (1 - dose)
    high_ratio = _symmetric_ratio(_quantile(means, 1 - alpha)) * (1 + dose)
    lower, upper = _symmetric_relative(low_ratio), _symmetric_relative(high_ratio)
    directions = directional_spans(residual, coordinates)
    within = lower >= -policy.equivalence_margin and upper <= policy.equivalence_margin
    spatial = _passes_direction(directions, policy.max_directional_residual, ("x", "y"))
    block_tail = _empirical_tail(residual)
    low_local = _symmetric_relative(_symmetric_ratio(residual) * (1 - dose))
    high_local = _symmetric_relative(_symmetric_ratio(residual) * (1 + dose))
    worst_local_tail = _empirical_tail(np.maximum(np.abs(low_local), np.abs(high_local)))
    local_agreement = worst_local_tail <= policy.equivalence_margin
    status = "passed"
    if not within:
        status = "equivalence_failed"
    elif not spatial:
        status = "directional_residual_failed"
    elif not local_agreement:
        status = "local_residual_failed"
    return {
        **evidence,
        "status": status,
        "absolute_symmetric_relative_residual_p95": block_tail,
        "abs_symmetric_relative_residual_p95_with_dose": worst_local_tail,
        "dose_relative_uncertainty": dose,
        "log_response_ratio_interval_with_dose": [float(np.log(low_ratio)), float(np.log(high_ratio))],
        "mean_symmetric_relative_residual": float(residual.mean()),
        "interval_including_relative_dose_uncertainty": [lower, upper],
        "directional_residual_spans": directions,
    }


def prediction_metrics(observed, predicted, coordinates, policy, family_size, *, dose_relative_uncertainty=0.):
    """Report error bounds for qualification and the signed inverse bias for disagreement."""
    alpha = (1 - policy.confidence) / (3 * family_size)
    evidence = {"blocks": int(len(observed)), "adjusted_one_sided_alpha": alpha}
    dose = dose_relative_uncertainty
    evidence["dose_relative_uncertainty"] = dose
    # The bootstrap cannot reveal a tail beyond the largest observed error.
    # Require the 95th percentile to have a finite one-sided order-statistic
    # confidence bound at the same family-adjusted alpha.
    tail_rank = int(binom.isf(alpha, len(observed), .95)) if len(observed) else 0
    evidence["inverse_tail_upper_order_rank"] = tail_rank + 1
    if len(observed) < max(20, policy.min_validation_blocks) or tail_rank >= len(observed):
        return {**evidence, "status": "insufficient_effective_blocks_or_tail_resolution"}
    if np.mean(observed) < policy.min_donor_mean:
        return {**evidence, "status": "holdout_signal_below_declared_minimum"}
    if (policy.resamples + 1) * alpha < 1:
        return {**evidence, "status": "insufficient_resampling_resolution"}
    relative = (predicted - observed) / observed
    inverse = observed / predicted - 1
    errors = np.isfinite(relative) & np.isfinite(inverse)
    if not errors.all():
        return {**evidence, "status": "nonfinite_relative_error"}
    rel_means, _ = _bootstrap(relative, policy.resamples, policy.seed)
    inverse_means, _ = _bootstrap(inverse, policy.resamples, policy.seed)
    _, worst_relative_bias = _absolute_error_bounds(
        (rel_means + 1) / (1 + dose), (rel_means + 1) / (1 - dose),
    )
    _, worst_inverse_bias = inverse_error_bounds_under_dose(inverse_means + 1, dose)
    _, worst_inverse_errors = inverse_error_bounds_under_dose(inverse + 1, dose)
    _, tails = _bootstrap(worst_inverse_errors, policy.resamples, policy.seed, tail=True)
    rel_bound = _quantile(worst_relative_bias, 1 - alpha)
    inv_bound = _quantile(worst_inverse_bias, 1 - alpha)
    tail_bound = max(_quantile(tails, 1 - alpha), float(np.partition(worst_inverse_errors, tail_rank)[tail_rank]))
    # The signed inverse error is linear in the witness observation. The
    # reciprocal error and absolute tail spread can reflect witness noise.
    # Split the disagreement error budget over both tails in every stratum.
    bias_alpha = (1 - policy.confidence) / (2 * family_size)
    inv_lower = None
    inv_interval = None
    if (policy.resamples + 1) * bias_alpha >= 1:
        low = (_quantile(inverse_means, bias_alpha, lower=True) + 1) * (1 - dose) - 1
        high = (_quantile(inverse_means, 1 - bias_alpha) + 1) * (1 + dose) - 1
        inv_interval = [low, high]
        inv_lower = max(0., low, -high)
    directions = directional_spans(inverse, coordinates)
    bounded_directions = {key: None if value is None else value * (1 + dose) for key, value in directions.items()}
    within_bias = (within_relative_error_limit(rel_bound, policy.max_abs_bias)
                   and within_relative_error_limit(inv_bound, policy.max_abs_bias))
    within_tail = within_relative_error_limit(tail_bound, policy.max_tail_error)
    spatial = _passes_direction(bounded_directions, policy.max_directional_residual, ("radial", "tangential"))
    status = "passed"
    if not within_bias:
        status = "absolute_bias_bound_failed"
    elif not within_tail:
        status = "tail_error_bound_failed"
    elif not spatial:
        status = "directional_residual_failed"
    contradiction = (inv_lower is not None and math.isfinite(inv_lower)
                     and not within_relative_error_limit(inv_lower, policy.max_abs_bias))
    dose_classification = ("robustly_within_tolerance" if status == "passed"
                           else "contradicted" if contradiction else "unconfirmed")
    return {
        **evidence,
        "status": status,
        "dose_classification": dose_classification,
        "adjusted_signed_bias_lower_tail_alpha": bias_alpha,
        "signed_relative_denominator_bias": float(relative.mean()),
        "signed_inverse_denominator_bias": float(inverse.mean()),
        "relative_denominator_abs_bias_upper": rel_bound,
        "inverse_denominator_abs_bias_upper": inv_bound,
        "inverse_denominator_signed_bias_interval_with_dose": inv_interval,
        "inverse_denominator_abs_bias_lower_for_best_dose": inv_lower,
        "relative_denominator_abs_error_p95": _empirical_tail(relative),
        "inverse_denominator_abs_error_p95": _empirical_tail(inverse),
        "inverse_denominator_abs_error_p95_upper": tail_bound,
        "directional_residual_spans": directions,
        "directional_residual_spans_with_dose": bounded_directions,
    }


def donor_metrics(values, coordinates, policy):
    evidence = {"blocks": int(len(values))}
    if len(values) < policy.min_donor_blocks:
        return {**evidence, "status": "insufficient_donor_blocks"}
    mean = float(values.mean())
    if mean <= 0 or not math.isfinite(mean):
        return {**evidence, "status": "nonpositive_donor_mean"}
    if mean < policy.min_donor_mean:
        return {**evidence, "mean": mean, "status": "donor_signal_below_declared_minimum"}
    cv = float(np.std(values, ddof=1) / mean)
    directions = directional_spans(values / mean - 1, coordinates)
    spatial = _passes_direction(directions, policy.max_directional_residual, ("radial", "tangential"))
    return {
        **evidence, "mean": mean, "cv": cv, "directional_residual_spans": directions,
        "zero_blocks": int((values == 0).sum()),
        "status": "donor_noise_failed" if cv > policy.max_donor_cv else ("passed" if spatial else "donor_direction_failed"),
    }
