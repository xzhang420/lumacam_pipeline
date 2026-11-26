"""Read-only, reviewed camera exclusions in original reconstructed coordinates.

No brightness or recurrence cutoff is chosen here. A candidate is evidence for
human review, and does not establish that a camera pixel is defective. Images are
streamed one frame at a time; only coordinate-sized vote arrays are retained.
"""
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
from scipy.ndimage import find_objects, label

from .image_io import read_image
from .pixel_states import image_beam_evidence, read_pixel_states
from .reducers import pixel_support


SCHEMA = 'lumacam.camera_hot_pixel_mask.v1'
SIDECARS = ('.validity.npz', '.normalization.json', '.metadata.json')


@dataclass
class CameraCountInspection:
    paths: tuple
    experiment: str
    variant: str
    shape: tuple
    sources: list
    rows: list
    alignment_confirmed: bool


@dataclass
class CameraMaskPreview:
    inspection: CameraCountInspection
    settings: dict
    regions: list
    mask: np.ndarray
    candidates: np.ndarray
    hits: np.ndarray
    eligible_frames: np.ndarray
    required_hits: np.ndarray
    statistics: dict
    frame_only_coordinates_yx: dict = field(default_factory=dict)


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _source(path):
    return {'path': str(path), 'sha256': _sha(path), 'sidecars': [
        {'path': str(path) + suffix,
         'sha256': _sha(str(path) + suffix) if Path(str(path) + suffix).is_file() else None}
        for suffix in SIDECARS]}


def _read(path):
    image, metadata = read_image(path)
    state = read_pixel_states(path, image)
    eligible = pixel_support(image, state, include_imputed=False)[0]
    if 'spatial_area_fraction' in state:
        eligible &= state['spatial_area_fraction'] == 1
    if 'incomplete_area_support' in state:
        eligible &= ~state['incomplete_area_support']
    if np.any(image[eligible] < 0):
        raise ValueError('Camera mask requires original nonnegative reconstructed counts.')
    evidence = image_beam_evidence(path)
    if evidence.get('normalization_basis') or evidence.get('camera_hot_pixel_mask'):
        raise ValueError('Camera mask inspection requires original reconstructed counts, before corrections.')
    # Unknown duration stays unknown; a count ranking is never a rate ranking.
    def positive_duration(value):
        if isinstance(value, (bool, np.bool_)):
            return None
        try:
            value = float(value)
            return value if np.isfinite(value) and value > 0 else None
        except (ValueError, TypeError, OverflowError):
            return None
    duration = next((value for value in (
        positive_duration(evidence.get('included_effective_exposure_s')),
        positive_duration(evidence.get('exposure_duration_s')),
        positive_duration(metadata.get('duration_s')),
        positive_duration(metadata.get('exposure_duration_s'))) if value is not None), None)
    if duration is None and Path(path).suffix.lower() in {'.fits', '.fit', '.fts'}:
        from astropy.io import fits
        with fits.open(path, memmap=False) as hdus:
            duration = positive_duration(hdus[metadata['fits_hdu']].header.get('EXPTIME'))
    if metadata.get('unit') and metadata['unit'].strip().lower() not in {'count', 'counts', 'reconstructed counts'}:
        raise ValueError('Camera mask inspection requires count units.')
    return np.asarray(image, dtype=float), eligible, duration


def inspect_camera_counts(paths, *, experiment, variant, alignment_confirmed):
    """Inspect an exact ordered selection; alignment is an explicit declaration.

    Unknown image units inherit the caller's original-count input contract. No
    spatial alignment is inferred from dimensions. Ambiguous FITS HDUs fail.
    """
    if alignment_confirmed is not True:
        raise ValueError('Camera-grid alignment must be explicitly confirmed.')
    if not str(experiment).strip() or not str(variant).strip():
        raise ValueError('Experiment and image variant must be explicitly selected.')
    paths = tuple(Path(path).expanduser().resolve(strict=True) for path in paths)
    if not paths:
        raise ValueError('Select at least one reconstructed count image.')
    if len(set(paths)) != len(paths):
        raise ValueError('Duplicate source paths cannot count as distinct frames.')
    rows, sources, shape, hashes = [], [], None, {}
    for index, path in enumerate(paths):
        name = path.stem.lower().replace('_', '').replace('-', '')
        if any(token in name for token in ('sumallruns', 'sumallimages', 'aggregate', 'preview')):
            raise ValueError('Aggregate previews are not per-run reconstructed count inputs.')
        source = _source(path)
        image, eligible, duration = _read(path)
        if shape is not None and image.shape != shape:
            raise ValueError('Selected camera coordinate grids have different shapes.')
        shape = image.shape
        values = image[eligible]
        positive = values[values > 0]
        row = {'index': index, 'path': str(path), 'eligible_pixels': int(values.size),
               'positive_pixels': int(positive.size),
               'zero_fraction': float(np.count_nonzero(values == 0) / values.size) if values.size else None,
               'original_mean_counts': float(values.mean()) if values.size else None,
               'duration_s': duration, 'diagnostics': [], 'percentiles': {}}
        for population, selected in (('all_valid', values), ('positive_only', positive)):
            row['percentiles'][population] = {
                f'P{percentile}': float(np.percentile(selected, percentile, method='linear')) if selected.size else None
                for percentile in (90, 95, 99)}
            if selected.size < 100:
                row['diagnostics'].append(f'{population}: small population ({selected.size}); tail evidence is limited.')
        row['identical_content_to_frame'] = hashes.get(source['sha256'])
        hashes.setdefault(source['sha256'], index)
        if row['identical_content_to_frame'] is not None:
            row['diagnostics'].append('Identical image bytes in distinct selected observations; paths remain distinct votes.')
        if source != _source(path):
            raise ValueError('Source changed during camera-count inspection.')
        rows.append(row)
        sources.append(source)
    return CameraCountInspection(paths, str(experiment), str(variant), shape, sources, rows, True)


def _check_sources(inspection):
    if [_source(path) for path in inspection.paths] != inspection.sources:
        raise ValueError('Stale camera mask: source image or support sidecar changed.')


def _decimal(value, name, low, high=None, *, low_inclusive=True):
    try:
        result = Decimal(str(value))
    except (ValueError, InvalidOperation) as exc:
        raise ValueError(f'{name} must be a finite number.') from exc
    if not result.is_finite() or (result < low if low_inclusive else result <= low) or (high is not None and result > high):
        raise ValueError(f'{name} is outside its allowed range.')
    return result


def _guard(value, name):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f'{name} must be a positive integer or None.')
    return int(value)


def _required_hits(denominators, recurrence, minimum_hits, strict_recurrence=False):
    numerator, divisor = recurrence.as_integer_ratio()
    divisor *= 100
    required = np.array([(int(n) * numerator // divisor + 1 if strict_recurrence else
                          (int(n) * numerator + divisor - 1) // divisor) for n in denominators.flat],
                        dtype=np.int64).reshape(denominators.shape)
    return np.maximum(required, minimum_hits) if minimum_hits is not None else required


def _brightness_cutoff(multiplier, quantile):
    """Exactly classify float64 pixels against a decimal multiplier product.

    NumPy supplies the actual linear-percentile float. Preserve that value as an
    exact rational, multiply by the exact declared decimal, and round only once
    for vectorized comparison. Equality to the rounded float passes precisely
    when that float lies strictly above the exact product.
    """
    exact = Fraction(multiplier) * Fraction.from_float(quantile)
    try:
        cutoff = float(exact)
    except OverflowError as exc:
        raise ValueError('Brightness threshold overflow; choose finite supported settings.') from exc
    if not np.isfinite(cutoff):
        raise ValueError('Brightness threshold overflow; choose finite supported settings.')
    return cutoff, Fraction.from_float(cutoff) > exact


def _review_regions(labels, count, selected_ids, hits, denominators, frame_count):
    review = []
    selected_ids = set(selected_ids)
    for region_id, slices in enumerate(find_objects(labels, max_label=count), 1):
        positions = labels[slices] == region_id
        local_hits, local_denominators = hits[slices], denominators[slices]
        yy, xx = np.where(positions)
        rates = local_hits[positions] / local_denominators[positions]
        extrema = {}
        for name, index in (('minimum', int(np.argmin(rates))), ('maximum', int(np.argmax(rates)))):
            y, x = int(yy[index]) + slices[0].start, int(xx[index]) + slices[1].start
            extrema[name] = {'coordinate_yx': [y, x], 'hits': int(hits[y, x]),
                            'eligible_frames': int(denominators[y, x]), 'percent': float(rates[index] * 100)}
        review.append({'id': region_id, 'selected': region_id in selected_ids, 'pixels': int(positions.sum()),
                       'pixel_count': int(positions.sum()),
                       'bounds_yx': [slices[0].start, slices[0].stop, slices[1].start, slices[1].stop],
                       'minimum_hits': int(local_hits[positions].min()), 'minimum_eligible_frames': int(local_denominators[positions].min()),
                       'minimum_coverage': float(local_denominators[positions].min() / frame_count),
                       'recurrence_extrema': extrema,
                       'low_coverage': bool(np.any(local_denominators[positions] < frame_count))})
    return review


def preview_camera_mask(inspection, *, population, percentile, multiplier,
                        recurrence_percent, minimum_hits=None, minimum_population=None, regions=None,
                        strict_recurrence=False, single_frame_multiplier=None):
    """Propose fixed and optional frame-only exclusions using strict brightness.

    ``regions=None`` previews all candidates; pass explicit region IDs to review
    a subset of fixed candidates. Recurrence is inclusive unless explicitly
    strict. The optional single-frame rule uses the same frame percentile and
    eligible population, and applies independently of fixed-region selection.
    """
    population = {'all': 'all_valid', 'positive': 'positive_only'}.get(population, population)
    if population not in {'all_valid', 'positive_only'}:
        raise ValueError('Population must be all_valid or positive_only.')
    percentile = _decimal(percentile, 'Percentile', 0, 100)
    multiplier = _decimal(multiplier, 'Multiplier', 0, low_inclusive=False)
    recurrence = _decimal(recurrence_percent, 'Recurrence percentage', 0, 100, low_inclusive=False)
    if type(strict_recurrence) is not bool:
        raise ValueError('Strict recurrence must be a boolean.')
    if single_frame_multiplier is not None:
        single_frame_multiplier = _decimal(single_frame_multiplier, 'Single-frame multiplier', 0, low_inclusive=False)
    minimum_hits = _guard(minimum_hits, 'Minimum hits')
    minimum_population = _guard(minimum_population, 'Minimum population')
    _check_sources(inspection)
    hits = np.zeros(inspection.shape, np.int64)
    denominators = np.zeros_like(hits)
    thresholds = []
    frame_only_coordinates = {}
    all_min, all_max, integral = np.inf, -np.inf, True
    for index, path in enumerate(inspection.paths):
        image, eligible, _ = _read(path)
        values = image[eligible]
        if values.size:
            all_min, all_max = min(all_min, float(values.min())), max(all_max, float(values.max()))
            integral &= bool(np.all(values == np.floor(values)))
        selected = values[values > 0] if population == 'positive_only' else values
        quantile = float(np.percentile(selected, float(percentile), method='linear')) if selected.size else None
        reason = ('empty_population' if not selected.size else
                  'minimum_population' if minimum_population is not None and selected.size < minimum_population else
                  'nonpositive_percentile' if quantile <= 0 else None)
        threshold, includes_equal_float = _brightness_cutoff(multiplier, quantile) if reason is None else (None, False)
        tail = float(selected.size * (1 - float(percentile) / 100))
        thresholds.append({'index': index, 'population_size': int(selected.size),
                           'expected_tail_pixels': tail,
                           'percentile_value': quantile, 'threshold': threshold, 'unavailable_reason': reason,
                           'threshold_includes_equal_float': includes_equal_float,
                           'diagnostics': ([reason] if reason else []) +
                               (['insufficient_tail_population: fewer than one expected pixel above percentile'] if tail < 1 else [])})
        if threshold is not None:
            denominators += eligible
            hits += eligible & ((image >= threshold) if includes_equal_float else (image > threshold))
            if single_frame_multiplier is not None:
                frame_threshold, frame_equal = _brightness_cutoff(single_frame_multiplier, quantile)
                frame_only_coordinates[str(index)] = np.argwhere(
                    eligible & ((image >= frame_threshold) if frame_equal else (image > frame_threshold))).tolist()
                thresholds[-1].update(single_frame_threshold=frame_threshold,
                                      single_frame_threshold_includes_equal_float=frame_equal)
    # Decimal.as_integer_ratio avoids floating ceil errors (e.g. 30% of 10).
    required = _required_hits(denominators, recurrence, minimum_hits, strict_recurrence)
    candidates = (denominators > 0) & (hits >= required)
    labels, count = label(candidates, structure=np.ones((3, 3), dtype=int))
    if regions is None:
        selected_ids = list(range(1, count + 1))
    else:
        raw_ids = list(regions)
        if any(isinstance(value, bool) or not isinstance(value, (int, np.integer)) for value in raw_ids):
            raise ValueError('Selected region IDs must be integers.')
        selected_ids = sorted(set(int(value) for value in raw_ids))
        if any(value < 1 or value > count for value in selected_ids):
            raise ValueError('Selected region ID is not a candidate region.')
    mask = np.isin(labels, selected_ids) if selected_ids else np.zeros(inspection.shape, bool)
    frame_only_coordinates = {index: [point for point in points if not mask[tuple(point)]]
                              for index, points in frame_only_coordinates.items()}
    frame_only_coordinates = {index: points for index, points in frame_only_coordinates.items() if points}
    review = _review_regions(labels, count, selected_ids, hits, denominators, len(inspection.paths))
    # A bounded number of integer-aligned bins; zeros always remain included.
    if not np.isfinite(all_min):
        edges = np.array([-.5, .5])
    elif integral:
        width = max(1, int(np.ceil((all_max - all_min + 1) / 256)))
        edges = np.arange(all_min - .5, all_max + width + .5, width)
        if all_min == 0 and width > 1:
            edges = np.r_[-.5, np.arange(.5, all_max + width + .5, width)]
    else:
        edges = np.linspace(all_min, all_max if all_max > all_min else all_min + 1, 101)
    histograms = {name: np.zeros(len(edges) - 1, np.int64) for name in ('original', 'retained', 'excluded')}
    frame_stats = []
    for index, path in enumerate(inspection.paths):
        image, eligible, duration = _read(path)
        frame_mask = _frame_mask(mask, frame_only_coordinates, index)
        removed, retained = eligible & frame_mask, eligible & ~frame_mask
        for name, selection in (('original', eligible), ('retained', retained), ('excluded', removed)):
            histograms[name] += np.histogram(image[selection], bins=edges)[0]
        total, lost = float(image[eligible].sum()), float(image[removed].sum())
        frame_stats.append({'index': index, 'eligible_pixels': int(eligible.sum()),
                            'excluded_pixels': int(removed.sum()), 'retained_pixels': int(retained.sum()),
                            'original_counts': total, 'excluded_counts': lost, 'retained_counts': total - lost,
                            'excluded_area_fraction': float(removed.sum() / eligible.sum()) if eligible.any() else None,
                            'removed_count_fraction': lost / total if total > 0 else None,
                            'original_mean_counts': float(image[eligible].mean()) if eligible.any() else None,
                            'duration_s': duration,
                            'retained_mean_counts': float(image[retained].mean()) if retained.any() else None})
        if single_frame_multiplier is not None:
            frame_stats[-1]['frame_only_pixels'] = len(frame_only_coordinates.get(str(index), []))
    peak = sorted(range(len(frame_stats)), key=lambda i: (-(frame_stats[i]['original_mean_counts'] or 0), i))[:2]
    indices = {neighbor for index in peak for neighbor in (index - 1, index, index + 1) if 0 <= neighbor < len(frame_stats)}
    if frame_stats:
        indices.add(max(range(len(frame_stats)), key=lambda i: frame_stats[i]['removed_count_fraction'] or 0))
    settings = {'population': population, 'percentile': str(percentile), 'multiplier': str(multiplier),
                'recurrence_percent': str(recurrence), 'minimum_hits': minimum_hits,
                'minimum_population': minimum_population, 'regions': selected_ids,
                'percentile_method': 'linear', 'brightness_comparison': 'strictly_greater', 'connectivity': 8}
    # Preserve the original artifact/settings representation for default callers.
    if strict_recurrence:
        settings['strict_recurrence'] = True
    if single_frame_multiplier is not None:
        settings['single_frame_multiplier'] = str(single_frame_multiplier)
    statistics = {'selected_frames': len(inspection.paths), 'thresholds': thresholds,
                  'diagnostics': ([] if denominators.any() else ['No selected frame has a usable threshold and eligible voting support.']),
                  'candidate_pixels': int(candidates.sum()), 'selected_pixels': int(mask.sum()),
                  'selected_area_fraction': float(mask.mean()), 'unavailable_coordinates': int((denominators == 0).sum()),
                  'low_coverage_candidate_pixels': int((candidates & (denominators < len(inspection.paths))).sum()),
                  'frames': frame_stats, 'display_frame_indices': sorted(indices), 'highest_mean_frame_indices': peak,
                  'ranking': 'original eligible mean reconstructed counts; not exposure-normalized',
                  'histogram': {'edges': edges.tolist(), **{key: value.tolist() for key, value in histograms.items()}}}
    _check_sources(inspection)
    return CameraMaskPreview(inspection, settings, review, mask, candidates, hits, denominators, required,
                             statistics, frame_only_coordinates)


def _frame_mask(fixed, coordinates, index):
    """Materialize one frame's union without retaining a stack of dense masks."""
    mask = fixed.copy()
    points = coordinates.get(str(index), [])
    if points:
        yy, xx = np.asarray(points).T
        mask[yy, xx] = True
    return mask


def render_camera_mask(preview):
    """Yield candidate review and per-frame before/after figures with shared bins."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    _check_sources(preview.inspection)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8), constrained_layout=True)
    axes[0].imshow(preview.candidates, cmap='gray_r', vmin=0, vmax=1)
    axes[0].set_title(f'All candidate regions: {len(preview.regions)}')
    for region in preview.regions[:80]:
        y0, y1, x0, x1 = region['bounds_yx']
        axes[0].text((x0 + x1 - 1) / 2, (y0 + y1 - 1) / 2, str(region['id']), color='tab:red')
    if len(preview.regions) > 80:
        axes[0].set_title(f'All {len(preview.regions)} candidate regions\nFirst 80 IDs shown; all regions in review table')
    axes[1].imshow(preview.mask, cmap=ListedColormap(['white', '#d35c9b']), vmin=0, vmax=1)
    axes[1].set_title(f'Selected footprint: {int(preview.mask.sum())} pixels')
    coverage = preview.eligible_frames / len(preview.inspection.paths)
    artist = axes[2].imshow(coverage, vmin=0, vmax=1, cmap='viridis')
    axes[2].set_title('Eligible voting coverage')
    fig.colorbar(artist, ax=axes[2], label='Fraction of selected frames', shrink=.86)
    for axis in axes:
        axis.set_xlabel('Camera x (pixel)'); axis.set_ylabel('Camera y (pixel)')
    settings = preview.settings
    comparison = '>' if settings.get('strict_recurrence', False) else '≥'
    transient_text = (f'; frame-only counts > {settings["single_frame_multiplier"]} × same percentile'
                      if settings.get('single_frame_multiplier') is not None else '')
    fig.suptitle('Candidate exclusions pending review; recurring features can be real\n'
                 f'Counts > {settings["multiplier"]} × {settings["population"]} P{settings["percentile"]}; '
                 f'recurrence {comparison} {settings["recurrence_percent"]}% of eligible frames{transient_text}')
    yield fig
    for index in preview.statistics['display_frame_indices']:
        if _source(preview.inspection.paths[index]) != preview.inspection.sources[index]:
            raise ValueError('Stale camera mask source while rendering review.')
        image, eligible, duration = _read(preview.inspection.paths[index])
        if _source(preview.inspection.paths[index]) != preview.inspection.sources[index]:
            raise ValueError('Camera mask source changed while rendering review.')
        frame_mask = _frame_mask(preview.mask, preview.frame_only_coordinates_yx, index)
        retained = eligible & ~frame_mask
        limits = image[retained]
        if not limits.size:
            limits = image[eligible]
        low, high = np.percentile(limits, [1, 99], method='linear') if limits.size else (0., 1.)
        if high <= low:
            high = low + 1.
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), constrained_layout=True)
        for axis, selection, title in ((axes[0], eligible, 'Before'), (axes[1], retained, 'After selected exclusions')):
            shown = np.where(selection, image, np.nan)
            artist = axis.imshow(shown, vmin=low, vmax=high, cmap='viridis')
            if axis is axes[1]:
                overlay = np.ma.masked_where(~(eligible & frame_mask), np.ones(image.shape))
                axis.imshow(overlay, cmap=ListedColormap(['#d35c9b']), vmin=0, vmax=1, alpha=.8)
            saturated = int(np.count_nonzero(selection & ((image < low) | (image > high))))
            axis.set_title(f'{title}\n{saturated} pixels outside retained-robust limits')
            axis.set_xlabel('Camera x (pixel)'); axis.set_ylabel('Camera y (pixel)')
            fig.colorbar(artist, ax=axis, label='Reconstructed counts per pixel')
        edges = np.asarray(preview.statistics['histogram']['edges'])
        for name, selection, color, style in (
                ('Retained', retained, 'tab:blue', '-'),
                ('Excluded (original values)', eligible & frame_mask, '#d35c9b', '-'),
                ('All eligible', eligible, 'black', '--')):
            counts = np.histogram(image[selection], bins=edges)[0]
            axes[2].stairs(counts, edges, label=name, color=color, linestyle=style)
        axes[2].set_xlabel('Reconstructed counts per pixel (zero included)')
        axes[2].set_yscale('log')
        axes[2].set_ylim(bottom=.7)
        axes[2].set_ylabel('Number of pixels (log scale)'); axes[2].legend(fontsize=8)
        stats = preview.statistics['frames'][index]
        duration_text = f'{duration:g} s' if duration is not None else 'unknown exposure'
        mean = stats['retained_mean_counts']
        mean_text = f'{mean:.4g}' if mean is not None else 'unavailable'
        original_mean = stats['original_mean_counts']
        original_text = f'{original_mean:.4g}' if original_mean is not None else 'unavailable'
        fraction = stats['removed_count_fraction']
        fraction_text = f'{fraction:.1%}' if fraction is not None else 'unavailable'
        roles = []
        peaks = preview.statistics['highest_mean_frame_indices']
        if index in peaks:
            roles.append('highest original count mean')
        elif any(abs(index - peak) == 1 for peak in peaks):
            roles.append('temporal neighbor of count peak')
        impact = max(range(len(preview.statistics['frames'])),
                     key=lambda i: preview.statistics['frames'][i]['removed_count_fraction'] or 0)
        if index == impact:
            roles.append('highest removed-count fraction')
        fig.suptitle(f'Frame {index}: {preview.inspection.paths[index].name}; {duration_text}\n'
                     f'{"; ".join(roles)}\n'
                     f'Count mean {original_text} → {mean_text}; excluded {stats["excluded_pixels"]} eligible pixels, '
                     f'{fraction_text} of counts')
        yield fig


def _artifact(preview):
    records = []
    for source in preview.inspection.sources:
        records.append({'role': 'image', 'path': source['path'], 'sha256': source['sha256']})
        records.extend({'role': 'support' if record['path'].endswith('.validity.npz') else 'metadata', **record}
                       for record in source['sidecars'] if record['sha256'] is not None)
    artifact = {'schema': SCHEMA, 'experiment': preview.inspection.experiment, 'variant': preview.inspection.variant,
            'alignment_confirmed': True, 'shape': list(preview.mask.shape), 'sources': preview.inspection.sources,
            'settings': preview.settings, 'regions': preview.regions, 'statistics': preview.statistics,
            'source_content_records': records,
            'selected_coordinates_yx': np.argwhere(preview.mask).tolist(),
            'mask_sha256': hashlib.sha256(np.ascontiguousarray(preview.mask).tobytes()).hexdigest(),
            'candidates_sha256': hashlib.sha256(np.ascontiguousarray(preview.candidates).tobytes()).hexdigest(),
            'hits': preview.hits.tolist(), 'eligible_frames': preview.eligible_frames.tolist(),
            'required_hits': preview.required_hits.tolist()}
    if preview.settings.get('single_frame_multiplier') is not None or preview.frame_only_coordinates_yx:
        artifact['frame_only_coordinates_yx'] = preview.frame_only_coordinates_yx
    return artifact


def _validated_preview(preview):
    fresh = preview_camera_mask(preview.inspection, **{key: preview.settings[key] for key in
        ('population', 'percentile', 'multiplier', 'recurrence_percent', 'minimum_hits', 'minimum_population', 'regions',
         'strict_recurrence', 'single_frame_multiplier') if key in preview.settings})
    if _artifact(fresh) != _artifact(preview):
        raise ValueError('Preview/settings changed; regenerate the camera mask review.')
    if not fresh.mask.any() and not fresh.frame_only_coordinates_yx:
        raise ValueError('Cannot approve an empty camera mask selection.')
    if not any(row['excluded_pixels'] for row in fresh.statistics['frames']):
        raise ValueError('Camera mask excludes no eligible measured support.')
    if any(row['eligible_pixels'] and not row['retained_pixels'] for row in fresh.statistics['frames']):
        raise ValueError('Camera mask would leave an observed frame with empty usable support.')
    return fresh


def approve_camera_mask(preview, path):
    """Publish an immutable approval with exclusive atomic creation; never overwrite."""
    fresh = _validated_preview(preview)
    path = Path(path).expanduser().absolute()
    content = (json.dumps(_artifact(fresh), sort_keys=True, indent=2, allow_nan=False) + '\n').encode()
    # No destination directory is implicitly selected or created.
    descriptor, temporary = tempfile.mkstemp(prefix='.camera-mask-', dir=path.parent)
    try:
        with os.fdopen(descriptor, 'wb') as handle:
            handle.write(content); handle.flush(); os.fsync(handle.fileno())
        os.chmod(temporary, 0o444)
        _check_sources(fresh.inspection)
        os.link(temporary, path)  # atomic, and fails if an approval already exists
    finally:
        os.unlink(temporary)
    return {'camera_hot_pixel_mask_path': str(path),
            'camera_hot_pixel_mask_sha256': hashlib.sha256(content).hexdigest()}


def load_camera_mask(path, expected_sha256, *, paths, experiment, variant):
    """Rehash exact sources and validate the approved proof, without image decoding.

    Approval recomputes the numerical preview. Reopening checks its bound bytes
    and the coordinate/vote/settings proof, so repeated processing admission does
    not rescan every image for percentiles and histograms. Returned evidence is
    compact: full coordinate vote arrays stay in the immutable approval file.
    """
    content = Path(path).read_bytes()
    actual = hashlib.sha256(content).hexdigest()
    if not isinstance(expected_sha256, str) or actual != expected_sha256:
        raise ValueError('Approved camera mask SHA-256 differs or is missing.')
    try:
        saved = json.loads(content)
        if saved['schema'] != SCHEMA or saved['alignment_confirmed'] is not True:
            raise ValueError('Invalid camera mask approval schema or alignment declaration.')
        if saved['experiment'] != str(experiment) or saved['variant'] != str(variant):
            raise ValueError('Camera mask experiment/variant scope differs.')
        resolved = [Path(source).expanduser().resolve(strict=True) for source in paths]
        if not resolved or len(set(resolved)) != len(resolved):
            raise ValueError('Exact ordered source selection must be nonempty and distinct.')
        sources = [_source(source) for source in resolved]
        if saved['sources'] != sources:
            raise ValueError('Stale camera mask: exact ordered sources/support differ.')
        shape = saved['shape']
        if not isinstance(shape, list) or len(shape) != 2 or any(type(n) is not int or n < 1 for n in shape):
            raise ValueError('Malformed camera mask shape.')
        settings = saved['settings']
        if settings['population'] not in {'all_valid', 'positive_only'} or settings['percentile_method'] != 'linear' or \
                settings['brightness_comparison'] != 'strictly_greater' or settings['connectivity'] != 8:
            raise ValueError('Malformed camera mask scientific settings.')
        _decimal(settings['percentile'], 'Percentile', 0, 100)
        _decimal(settings['multiplier'], 'Multiplier', 0, low_inclusive=False)
        recurrence = _decimal(settings['recurrence_percent'], 'Recurrence percentage', 0, 100, low_inclusive=False)
        minimum_hits = _guard(settings['minimum_hits'], 'Minimum hits')
        _guard(settings['minimum_population'], 'Minimum population')
        strict_recurrence = settings.get('strict_recurrence', False)
        if type(strict_recurrence) is not bool:
            raise ValueError('Malformed camera mask strict recurrence setting.')
        single_frame_multiplier = settings.get('single_frame_multiplier')
        if single_frame_multiplier is not None:
            _decimal(single_frame_multiplier, 'Single-frame multiplier', 0, low_inclusive=False)
        arrays = {}
        for name in ('hits', 'eligible_frames', 'required_hits'):
            array = np.asarray(saved[name])
            if array.shape != tuple(shape) or array.dtype.kind not in 'iu' or np.any(array < 0):
                raise ValueError('Malformed camera mask integer vote arrays.')
            arrays[name] = array
        hits, denominators, required = (arrays[name] for name in ('hits', 'eligible_frames', 'required_hits'))
        if np.any(hits > denominators) or np.any(denominators > len(resolved)):
            raise ValueError('Malformed camera mask distinct-frame voting evidence.')
        expected = _required_hits(denominators, recurrence, minimum_hits, strict_recurrence)
        if not np.array_equal(expected, required):
            raise ValueError('Malformed camera mask recurrence requirements.')
        candidates = (denominators > 0) & (hits >= required)
        candidate_digest = hashlib.sha256(np.ascontiguousarray(candidates).tobytes()).hexdigest()
        if saved['candidates_sha256'] != candidate_digest:
            raise ValueError('Malformed camera mask candidate proof.')
        labels, count = label(candidates, structure=np.ones((3, 3), int))
        selected = settings['regions']
        if not isinstance(selected, list) or any(type(n) is not int or not 1 <= n <= count for n in selected) or \
                selected != sorted(set(selected)):
            raise ValueError('Malformed camera mask selected-region IDs.')
        mask = np.isin(labels, selected)
        if saved['selected_coordinates_yx'] != np.argwhere(mask).tolist() or \
                saved['mask_sha256'] != hashlib.sha256(np.ascontiguousarray(mask).tobytes()).hexdigest():
            raise ValueError('Malformed camera mask selected coordinates or digest.')
        if single_frame_multiplier is not None and 'frame_only_coordinates_yx' not in saved:
            raise ValueError('Malformed camera mask missing frame-only coordinates.')
        frame_only = saved.get('frame_only_coordinates_yx', {})
        if not isinstance(frame_only, dict) or (frame_only and single_frame_multiplier is None):
            raise ValueError('Malformed camera mask frame-only coordinates/settings.')
        source_indices = {str(i) for i in range(len(resolved))}
        for index, points in frame_only.items():
            if index not in source_indices or not isinstance(points, list) or not points:
                raise ValueError('Malformed camera mask frame-only source index or coordinates.')
            for point in points:
                if not isinstance(point, list) or len(point) != 2 or \
                        any(type(n) is not int or not 0 <= n < shape[axis] for axis, n in enumerate(point)) or \
                        mask[tuple(point)]:
                    raise ValueError('Malformed camera mask frame-only coordinates.')
            if points != sorted([list(point) for point in set(map(tuple, points))]):
                raise ValueError('Malformed camera mask duplicate or unordered frame-only coordinates.')
        if not mask.any() and not frame_only:
            raise ValueError('Malformed camera mask empty selection.')
        if saved['regions'] != _review_regions(labels, count, selected, hits, denominators, len(resolved)):
            raise ValueError('Malformed camera mask region evidence.')
        stats = saved['statistics']
        if stats['selected_frames'] != len(resolved) or stats['selected_pixels'] != int(mask.sum()) or \
                stats['candidate_pixels'] != int(candidates.sum()) or len(stats['frames']) != len(resolved):
            raise ValueError('Malformed camera mask preview statistics.')
        if single_frame_multiplier is not None:
            for index, row in enumerate(stats['frames']):
                count = len(frame_only.get(str(index), []))
                if type(row.get('frame_only_pixels')) is not int or row['frame_only_pixels'] != count or \
                        row['excluded_pixels'] < count or (not mask.any() and row['excluded_pixels'] != count):
                    raise ValueError('Malformed camera mask frame-only statistics.')
        if not any(row['excluded_pixels'] for row in stats['frames']) or \
                any(row['eligible_pixels'] and not row['retained_pixels'] for row in stats['frames']):
            raise ValueError('Malformed camera mask: empty usable support.')
        records = []
        for source in sources:
            records.append({'role': 'image', 'path': source['path'], 'sha256': source['sha256']})
            records.extend({'role': 'support' if record['path'].endswith('.validity.npz') else 'metadata', **record}
                           for record in source['sidecars'] if record['sha256'] is not None)
        if records != saved['source_content_records']:
            raise ValueError('Malformed camera mask source content records.')
    except (KeyError, TypeError, json.JSONDecodeError, OverflowError) as exc:
        raise ValueError('Malformed camera mask approval evidence.') from exc
    compact = {key: value for key, value in saved.items() if key not in
               {'hits', 'eligible_frames', 'required_hits', 'selected_coordinates_yx'}}
    return mask, {**compact, 'approval_path': str(Path(path).absolute()), 'approval_sha256': actual}
