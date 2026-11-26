"""Fit target resolution using uncorrected reconstructed count images.

Both forward models integrate over square native pixels. Their FWHM is the
width of the fitted Gaussian before pixel integration, in native pixel units.
The disk fit models isotropic blur. The edge fit measures blur normal to the
declared or fitted edge. Both assume spatially constant plateau rates on either
side of the target. Pixel coordinates refer to integer pixel centers.
"""

from collections.abc import Mapping
from numbers import Integral

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, label
from scipy.optimize import least_squares
from scipy.special import ndtr, xlogy
from scipy.stats import ncx2


FWHM_PER_SIGMA = float(np.sqrt(8 * np.log(2)))
METHODS = {
    "circle": "finite_disk_gaussian_poisson",
    "edge": "slanted_edge_gaussian_poisson",
}
MIN_SIGMA_PX = 0.15
_SIGMA_FLOOR_TOLERANCE_PX = 0.005
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(7)
_X_OFFSETS, _Y_OFFSETS = np.meshgrid(_NODES / 2, _NODES / 2)
_X_OFFSETS = _X_OFFSETS.ravel()
_Y_OFFSETS = _Y_OFFSETS.ravel()
_PIXEL_WEIGHTS = np.multiply.outer(_WEIGHTS / 2, _WEIGHTS / 2).ravel()


def _bounds(value):
    if len(value) != 4 or any(isinstance(part, bool) or not isinstance(part, Integral) for part in value):
        raise ValueError("bounds require four integer pixel indices [x0, y0, x1, y1]")
    x0, y0, x1, y1 = map(int, value)
    if x0 < 0 or y0 < 0 or x1 <= x0 or y1 <= y0:
        raise ValueError("bounds require nonnegative indices and positive width and height")
    return x0, y0, x1, y1


def _positive(value, name):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be positive and finite")
    value = float(value)
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")
    return value


def _poisson_residual(counts, expected):
    delta = counts - expected
    close = np.abs(delta) < expected * 1e-4
    result = np.empty_like(expected)
    # The series prevents cancellation when y and its mean are almost equal.
    result[close] = delta[close] / np.sqrt(expected[close]) * (1 - delta[close] / (6 * expected[close]))
    difference = delta[~close]
    deviance = 2 * (xlogy(counts[~close], counts[~close] / expected[~close]) - difference)
    result[~close] = np.sign(difference) * np.sqrt(np.maximum(deviance, 0))
    return result


def _disk_fraction(x, y, cx, cy, radius, sigma):
    distance = np.hypot(x - cx, y - cy)
    close = np.abs(distance - radius) <= 9 * sigma + np.sqrt(0.5)
    fraction = (distance < radius).astype(float)
    # In the transition use the exact circular Gaussian convolution, whose
    # radial response is the CDF of a noncentral chi-squared variate. Tabulate
    # it on a 0.02 px radial grid, then integrate within each square pixel.
    step = 0.02
    first = max(0, int(np.floor((radius - 9 * sigma - 2 * np.sqrt(0.5)) / step)))
    last = int(np.ceil((radius + 9 * sigma + 2 * np.sqrt(0.5)) / step))
    grid = np.arange(first, last + 1) * step
    radial_response = ncx2.cdf((radius / sigma) ** 2, 2., (grid / sigma) ** 2)
    for start in range(0, x.size, 8192):
        indices = np.flatnonzero(close[start:start + 8192]) + start
        q_distance = np.hypot(x[indices, None] - cx + _X_OFFSETS, y[indices, None] - cy + _Y_OFFSETS)
        integrated = np.interp(q_distance, grid, radial_response) * _PIXEL_WEIGHTS
        fraction[indices] = np.sum(integrated, axis=1)
    return fraction


def _edge_distance(x, y, angle, offset):
    return -np.sin(angle) * x + np.cos(angle) * y - offset


def _edge_fraction(distance, angle, sigma):
    # Integrate analytically along the more nearly normal pixel axis. A
    # one-dimensional quadrature integrates what remains along the other one.
    normal_x, normal_y = abs(np.sin(angle)), abs(np.cos(angle))
    across, along = max(normal_x, normal_y), min(normal_x, normal_y)
    coordinates = distance[:, None] + along * _NODES / 2
    hi = (coordinates + across / 2) / sigma
    lo = (coordinates - across / 2) / sigma
    primitive = hi * ndtr(hi) - lo * ndtr(lo)
    primitive += (np.exp(-hi**2 / 2) - np.exp(-lo**2 / 2)) / np.sqrt(2 * np.pi)
    return np.clip(np.sum(primitive * (_WEIGHTS / 2), axis=1) * sigma / across, 0, 1)


def _seed_image(observed, mask):
    indices = distance_transform_edt(~mask, return_distances=False, return_indices=True)
    return gaussian_filter(observed[tuple(indices)], 1.0)


def _circle_seed(geometry, bounds, observed, mask):
    x0, y0, x1, y1 = bounds
    if geometry is not None:
        center_x = float(geometry["center_x"])
        center_y = float(geometry["center_y"])
        radius = _positive(geometry["radius_px"], "radius_px")
    else:
        smoothed = _seed_image(observed, mask)
        values = smoothed[mask]
        hist, bin_edges = np.histogram(values, bins=128)
        centers = (bin_edges[1:] + bin_edges[:-1]) / 2
        below = np.cumsum(hist)[:-1]
        above = values.size - below
        weighted = np.cumsum(hist * centers)
        separation = np.divide((weighted[:-1] * values.size - weighted[-1] * below) ** 2,
                               below * above, out=np.zeros_like(centers[1:]), where=(below * above) > 0)
        split = bin_edges[np.argmax(separation) + 1]
        candidates = []
        for polarity in (smoothed >= split, smoothed < split):
            components, _ = label(polarity)
            sizes = np.bincount(components.ravel())
            border_labels = np.unique(np.concatenate((components[0], components[-1], components[:, 0], components[:, -1])))
            sizes[border_labels] = 0
            sizes[0] = 0
            for component in np.flatnonzero(sizes >= 30):
                y, x = np.nonzero(components == component)
                radius = np.sqrt(x.size / np.pi)
                regularity = np.std(np.hypot(x - x.mean(), y - y.mean())) / radius
                if regularity < 0.35 and 0.6 < np.ptp(x) / max(np.ptp(y), 1) < 1.67:
                    candidates.append((x.size, x.mean() + x0, y.mean() + y0, radius))
        if not candidates:
            raise ValueError("no isolated disk found inside this window; check contrast, bounds or provide geometry")
        candidates.sort(reverse=True)
        if len(candidates) > 1 and candidates[1][0] >= candidates[0][0] / 3:
            raise ValueError("multiple disk candidates in this window; tighten the bounds or provide geometry")
        _, center_x, center_y, radius = candidates[0]
    if not (x0 <= center_x < x1 and y0 <= center_y < y1 and 2 <= radius <= max(x1 - x0, y1 - y0)):
        raise ValueError("circle seed requires a center in the target window and radius from 2 px to the window size")
    return np.array([center_x, center_y, radius])


def _edge_seed(geometry, observed, mask, x, y, origin_x, origin_y):
    if geometry is not None:
        point_x, point_y = map(float, geometry["point"])
        angle = np.deg2rad(float(geometry["angle_deg"]))
        if not np.isfinite([point_x, point_y, angle]).all():
            raise ValueError("edge seed point and angle must be finite")
        angle %= np.pi
        return np.array([angle, _edge_distance(point_x - origin_x, point_y - origin_y, angle, 0)])
    dy, dx = np.gradient(_seed_image(observed, mask))
    gradients = np.stack((dx[mask], dy[mask]), axis=1)
    magnitude = np.linalg.norm(gradients, axis=1)
    strongest = magnitude > np.percentile(magnitude, 85)
    gradients = gradients[strongest]
    if gradients.shape[0] < 8:
        raise ValueError("no dominant straight transition found inside this window")
    eigenvalues, vectors = np.linalg.eigh(gradients.T @ gradients)
    if eigenvalues[-1] <= 2 * eigenvalues[0]:
        raise ValueError("no dominant straight transition found inside this window; provide geometry or tighten the bounds")
    nx, ny = vectors[:, -1]
    angle = np.arctan2(-nx, ny) % np.pi
    projection = _edge_distance(x[strongest], y[strongest], angle, 0)
    offset = np.average(projection, weights=magnitude[strongest] ** 2)
    return np.array([angle, offset])


def _plateaus(counts, distance, margin):
    neg = counts[distance < -margin]
    pos = counts[distance > margin]
    if min(neg.size, pos.size) < 20:
        raise ValueError("insufficient support for both count plateaus (at least 20 pixels each required)")
    levels = np.array([neg.mean(), pos.mean()])
    # Test two independent Poisson plateau means against their shared mean.
    observed = np.array([neg.sum(), pos.sum()])
    if observed.sum() <= 0:
        raise ValueError("insufficient count contrast between the target plateaus")
    expected = observed.sum() * np.array([neg.size, pos.size]) / (neg.size + pos.size)
    if np.linalg.norm(_poisson_residual(observed, expected)) < 6:
        raise ValueError("insufficient count contrast between the target plateaus")
    return levels, [int(neg.size), int(pos.size)]


def _edge_sampling(x, y, angle, offset, near):
    nx, ny = -np.sin(angle), np.cos(angle)
    x, y = x[near], y[near]
    if abs(nx) >= abs(ny):
        phases = ((offset - ny * np.unique(y)) / nx) % 1
    else:
        phases = ((offset - nx * np.unique(x)) / ny) % 1
    gap = float(np.diff(np.r_[np.sort(phases), phases.min() + 1]).max())
    span = float(np.ptp(x * np.cos(angle) + y * np.sin(angle)))
    slant_deg = float(abs((np.rad2deg(angle) + 45) % 90 - 45))
    return slant_deg, gap, span


def _width_error(jacobian, width_index):
    # The deviance residual Jacobian yields the local curvature at the fit.
    # Explicitly remove directions confounded with the other fitted parameters.
    slope = jacobian[:, width_index]
    others = np.delete(jacobian, width_index, axis=1)
    coefficients = np.linalg.lstsq(others, slope, rcond=None)[0]
    independent_slope = np.linalg.norm(slope - others @ coefficients)
    return 1 / independent_slope if independent_slope > 0 else np.inf


def _structured_residual(counts, predicted, groups):
    observed = np.bincount(groups, weights=counts)
    expected = np.bincount(groups, weights=predicted)
    occupied = expected > 0
    return float(np.max(np.abs(_poisson_residual(observed[occupied], expected[occupied]))))


def fit_target(image, target, *, pixel_size_um=None):
    """Return a fit row and diagnostics for a circle or straight-edge target.

    ``target`` declares ``name``, ``type`` and half-open ``bounds`` in
    ``[x0,y0,x1,y1]`` order. An optional circle ``geometry`` contains full-image
    ``center_x``, ``center_y``, ``radius_px``. Straight-edge ``geometry`` uses a
    full-image ``point`` (x, y) and tangent ``angle_deg`` from +x toward +y.
    Geometry seeds are refined. ``exclude_bounds`` masks fixed regions such as
    known seams. A declared ``saturation_counts`` invalidates a fit if reached
    outside those regions. The caller verifies native count and calibration
    provenance. Only an explicitly supplied positive scale yields micrometers.

    Diagnostic arrays ``observed``, ``expected``, ``residual``, and ``mask``
    share the ROI shape. The 1-D arrays ``distance_px``, ``counts``, and
    ``predicted`` correspond to ``mask`` in row-major order after optimization.
    A failed fit withholds widths and geometry. A review status carries an
    estimate with diagnostic caveats. The local FWHM error is a one-standard-
    error approximation conditional on the model and retained pixels.
    """
    if not isinstance(target, Mapping):
        raise TypeError("target must be a mapping")
    kind = target.get("type")
    row = {"name": target.get("name"), "type": kind, "method": METHODS.get(kind) if isinstance(kind, str) else None,
           "status": "failed", "reason": "", "fwhm_px": None, "fwhm_um": None,
           "fwhm_local_error_px": None, "fwhm_local_error_um": None}
    diagnostic = {}
    try:
        _fit_target(image, target, pixel_size_um, row, diagnostic)
    except (KeyError, ValueError, TypeError, FloatingPointError, np.linalg.LinAlgError) as error:
        row["reason"] = str(error)
    return row, diagnostic


def _fit_target(image, target, pixel_size_um, row, diagnostic):
    kind = row["type"]
    if not isinstance(kind, str) or kind not in METHODS:
        raise ValueError("target type must be circle or edge")
    if not isinstance(row["name"], str) or not row["name"].strip():
        raise ValueError("target name must be a nonempty string")
    if pixel_size_um is not None:
        pixel_size_um = _positive(pixel_size_um, "pixel_size_um")
    row["pixel_size_um"] = pixel_size_um
    image = np.asarray(image)
    bounds = _bounds(target["bounds"])
    x0, y0, x1, y1 = bounds
    if image.ndim != 2 or image.dtype.kind not in "uif" or x1 > image.shape[1] or y1 > image.shape[0]:
        raise ValueError("target bounds require a two-dimensional count image and a window inside it")
    observed = np.asarray(image[y0:y1, x0:x1], dtype=float)
    grid_y, grid_x = np.mgrid[y0:y1, x0:x1]
    mask = np.isfinite(observed)
    row["nonfinite_pixels"] = int(mask.size - mask.sum())
    finite_pixels = int(mask.sum())
    for exclusion in target.get("exclude_bounds", ()):
        left, top, right, bottom = _bounds(exclusion)
        mask &= ~((left <= grid_x) & (grid_x < right) & (top <= grid_y) & (grid_y < bottom))
    diagnostic.update(bounds=bounds, observed=observed, mask=mask)
    counts = observed[mask]
    row.update(n_pixels=int(counts.size), total_counts=float(counts.sum()), excluded_finite_pixels=finite_pixels - counts.size)
    if counts.size < 100 or min(observed.shape) < 5:
        raise ValueError("insufficient target support (at least 100 finite pixels in a window at least 5 px wide and high)")
    if np.any(counts < 0) or np.any(counts != np.rint(counts)) or not np.isfinite(row["total_counts"]):
        raise ValueError("Poisson target fits require finite nonnegative integer counts on the retained pixels")
    saturation = target.get("saturation_counts")
    if saturation is not None and counts.max() >= _positive(saturation, "saturation_counts"):
        raise ValueError("retained pixels reach the declared saturation threshold")
    if np.ptp(counts) == 0:
        raise ValueError("target has no count contrast")

    geometry = target.get("geometry")
    if geometry is not None and not isinstance(geometry, Mapping):
        raise ValueError("geometry must be a mapping")
    row["geometry_source"] = "declared seed" if geometry is not None else "automatic seed"
    origin_x, origin_y = (x0 + x1 - 1) / 2, (y0 + y1 - 1) / 2
    x, y = grid_x[mask].astype(float), grid_y[mask].astype(float)
    if kind == "circle":
        seed = _circle_seed(geometry, bounds, observed, mask)
        cx, cy, radius = seed
        shift = max(2.0, 0.20 * radius)
        lower = [max(cx - shift, x0), max(cy - shift, y0), max(1.5, radius - shift)]
        upper = [min(cx + shift, x1), min(cy + shift, y1), radius + shift]
        max_sigma = min(30.0, 0.55 * radius, min(observed.shape) / 5)
        geom_names = ("center_x", "center_y", "radius_px")

        def distance(geom):
            return np.hypot(x - geom[0], y - geom[1]) - geom[2]

        def fraction(geom, sigma):
            return 1 - _disk_fraction(x, y, *geom, sigma)

    else:
        x, y = x - origin_x, y - origin_y
        seed = _edge_seed(geometry, observed, mask, x, y, origin_x, origin_y)
        angle, offset = seed
        displacement = max(2.0, min(observed.shape) / 6)
        lower = [angle - np.deg2rad(15), offset - displacement]
        upper = [angle + np.deg2rad(15), offset + displacement]
        max_sigma = min(30.0, min(observed.shape) / 5)
        geom_names = ("tangent_angle_rad", "offset_px")

        def distance(geom):
            return _edge_distance(x, y, *geom)

        def fraction(geom, sigma):
            return _edge_fraction(distance(geom), geom[0], sigma)

    seed_distance = distance(seed)
    plateau_levels, _ = _plateaus(counts, seed_distance, 2.0)
    initial = np.r_[seed, min(1.3, max_sigma / 2), np.maximum(plateau_levels, 1e-7)]
    lower = np.r_[lower, MIN_SIGMA_PX, 1e-9, 1e-9]
    upper = np.r_[upper, max_sigma, np.inf, np.inf]
    parameters = (*geom_names, "sigma_px", "negative_plateau_counts", "positive_plateau_counts")
    row["sigma_min_px"] = MIN_SIGMA_PX
    row["sigma_max_px"] = max_sigma
    diagnostic["parameter_bounds"] = {
        name: (float(lo), float(hi) if np.isfinite(hi) else None)
        for name, lo, hi in zip(parameters, lower, upper)
    }

    def model(params):
        response = fraction(params[:-3], params[-3])
        return params[-2] * (1 - response) + params[-1] * response

    fit = least_squares(lambda params: _poisson_residual(counts, model(params)),
                        np.maximum(lower, np.minimum(initial, upper)), bounds=(lower, upper),
                        x_scale="jac", max_nfev=100, ftol=1e-7, gtol=1e-7, xtol=1e-7, diff_step=1e-5)
    params = fit.x
    predicted = model(params)
    distances = distance(params[:-3])
    expected = np.full_like(observed, np.nan)
    expected[mask] = predicted
    residual = np.full_like(observed, np.nan)
    residual[mask] = fit.fun
    candidate = dict(zip(parameters, map(float, params)))
    diagnostic.update(expected=expected, residual=residual, distance_px=distances, counts=counts,
                      predicted=predicted, candidate_parameters=candidate)
    dof = counts.size - len(params)
    row.update(poisson_deviance_per_dof=float(np.dot(fit.fun, fit.fun) / dof), optimizer_nfev=int(fit.nfev))
    if not fit.success:
        raise ValueError(f"target optimization failed to converge ({fit.message.strip()})")
    constrained = []
    for name, lo, hi, value in zip(parameters[:-2], lower, upper, params):
        bound_margin = 0.002 * (hi - lo)
        lower_margin = _SIGMA_FLOOR_TOLERANCE_PX if name == "sigma_px" else bound_margin
        if value - lo <= lower_margin or hi - value <= bound_margin:
            constrained.append(name)
    if constrained:
        raise ValueError(f"fit reached its supported parameter bounds ({', '.join(constrained)})")

    sigma = float(params[-3])
    _, plateau_sizes = _plateaus(counts, distances, 3 * sigma + 0.5)
    row.update(negative_plateau_pixels=plateau_sizes[0], positive_plateau_pixels=plateau_sizes[1])
    near = np.abs(distances) <= max(1.0, 2 * sigma)
    row["transition_pixels"] = int(near.sum())
    if near.sum() < 40:
        raise ValueError("insufficient transition support (at least 40 pixels required)")
    if kind == "circle":
        angle = np.arctan2(y[near] - params[1], x[near] - params[0]) % (2 * np.pi)
        sectors = np.floor(angle / (np.pi / 6)).astype(int)
        coverage = int(np.unique(sectors).size * 30)
        row["angular_coverage_deg"] = coverage
        if coverage < 270:
            raise ValueError("insufficient circle boundary support (at least nine of twelve 30-degree sectors required)")
        groups = sectors
    else:
        angle, offset = params[:2]
        slant, gap, span = _edge_sampling(x, y, angle, offset, near)
        row.update(slant_deg=slant, phase_max_gap_px=gap, tangent_span_px=span)
        candidate.update(angle_deg=float(np.rad2deg(angle) % 180), point_x=float(origin_x - offset * np.sin(angle)),
                         point_y=float(origin_y + offset * np.cos(angle)))
        if slant < 1 or gap > 0.30 or span < 12:
            raise ValueError("insufficient slanted-edge sampling (need at least 1 degree, 12 px along-edge support and phase gap no larger than 0.30 px)")
        tangent = x[near] * np.cos(angle) + y[near] * np.sin(angle)
        groups = np.minimum((6 * (tangent - tangent.min()) / span).astype(int), 5)

    width_error = _width_error(fit.jac, len(params) - 3)
    if not 0 < width_error <= 0.4 * sigma:
        raise ValueError("width is too weakly constrained by the retained count data")
    if sigma - MIN_SIGMA_PX <= width_error:
        raise ValueError("width is within one local error of the supported sigma floor")
    groups = 2 * groups + (distances[near] >= 0)
    residual_structure = _structured_residual(counts[near], predicted[near], groups)
    row["max_group_deviance_residual"] = residual_structure
    warnings = []
    if row["poisson_deviance_per_dof"] > 2:
        warnings.append("Poisson deviance per degree of freedom exceeds 2")
    if residual_structure > 5:
        warnings.append("structured transition residuals exceed five Poisson standard deviations")
    fwhm = FWHM_PER_SIGMA * sigma
    fwhm_error = FWHM_PER_SIGMA * width_error
    row.update(candidate)
    row.update(status="review" if warnings else "ok", reason=". ".join(warnings), fwhm_px=fwhm,
               fwhm_um=None if pixel_size_um is None else fwhm * pixel_size_um,
               sigma_local_error_px=float(width_error), fwhm_local_error_px=float(fwhm_error),
               fwhm_local_error_um=None if pixel_size_um is None else float(fwhm_error * pixel_size_um))
