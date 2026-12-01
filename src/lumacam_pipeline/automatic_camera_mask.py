"""Fixed detector-coordinate exclusion from original per-run count images."""
from collections import Counter
from fractions import Fraction
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import stat
from zipfile import BadZipFile

import numpy as np
import tifffile

from .image_io import IMAGE_SUFFIXES
from .products import is_all_runs_sum
from .time_contract import ContractError


ALGORITHM_ID = 'positive-p95-10x-recurrence-over-10pct-min-2-v1'
SCHEMA = 'lumacam.automatic_camera_mask.v1'
SETTINGS = {
    'population': 'positive_only',
    'percentile': 95,
    'percentile_method': 'linear',
    'multiplier': 10,
    'brightness_comparison': 'strictly_greater',
    'recurrence_percent': 10,
    'strict_recurrence': True,
    'minimum_hits': 2,
}
_COMPANIONS = (
    ('.validity.npz', 'support'),
    ('.normalization.json', 'metadata'),
    ('.metadata.json', 'metadata'),
)
_TRANSFORMS = {
    'normalization_basis', 'ob_footprint', 'ob_footprint_identity',
    'BeamCorrectionFactor', 'ReferenceThicknessUm', 'beam_gap_audit',
    'beam_gap_audits', 'beam_disruption', 'camera_hot_pixel_mask',
}
_COUNT_UNITS = {'count', 'counts', 'reconstructed counts'}


class _ScanEvidence(dict):
    """JSON evidence with file fingerprints available during the current run."""


class _UnreadableSource(OSError):
    """A source whose bytes could not be interpreted as an image or companion."""


def _stamp(info):
    return (info.st_dev, info.st_ino, info.st_mode, info.st_size,
            info.st_mtime_ns, info.st_ctime_ns)


def _file_stamp(path):
    try:
        return _stamp(path.stat())
    except FileNotFoundError:
        return None
    except OSError as exc:
        return ('unavailable', exc.errno)


def _changed(path):
    return ContractError('SOURCE_CONTENT_CHANGED', f'Automatic camera mask source changed: {path}.')


def _check_stamps(stamps):
    for path, expected in stamps.items():
        if _file_stamp(path) != expected:
            raise _changed(path)


def _check_targets(targets):
    for path, expected in targets.items():
        if path.resolve() != expected:
            raise _changed(path)


def _read_bytes(path, expected):
    if expected is not None and expected[0] != 'unavailable' and not stat.S_ISREG(expected[2]):
        raise _UnreadableSource(f'Expected a regular file: {path}.')
    try:
        with path.open('rb') as handle:
            if _stamp(os.fstat(handle.fileno())) != expected:
                raise _changed(path)
            content = handle.read()
            if len(content) != expected[3] or _stamp(os.fstat(handle.fileno())) != expected:
                raise _changed(path)
    except OSError:
        if _file_stamp(path) != expected:
            raise _changed(path) from None
        raise
    return content


def _source_paths(path):
    return (path, *(Path(str(path) + suffix) for suffix, _ in _COMPANIONS))


def _read_source(path, index, stamps, targets, records):
    payloads, identities, failures = [], [], []
    for item, role in zip(_source_paths(path), ('image', *[role for _, role in _COMPANIONS])):
        payload, digest, availability = None, None, 'missing'
        expected = stamps[item]
        if expected is not None:
            try:
                payload = _read_bytes(item, expected)
            except OSError as exc:
                failures.append(exc)
                availability = 'unreadable'
            else:
                digest = hashlib.sha256(payload).hexdigest()
                availability = 'present'
                records.append({'path': str(item), 'sha256': digest, 'role': role})
        payloads.append(payload)
        identity = {'path': str(item), 'sha256': digest, 'availability': availability}
        if targets[item] != item:
            identity['resolved_target'] = {'path': str(targets[item])}
        identities.append(identity)
    source = {'index': index, **identities[0], 'sidecars': identities[1:]}
    if source['availability'] == 'missing':
        return source, payloads, FileNotFoundError(f'Automatic camera mask source is missing: {path}.')
    return source, payloads, failures[0] if failures else None


def _metadata_object(content):
    try:
        metadata = json.loads(content or '{}')
    except (UnicodeError, ValueError):
        return {}
    return metadata if isinstance(metadata, dict) else {}


def _check_original(path, metadata, experiment, variant):
    quantity = metadata.get('image_quantity') or {}
    kind = quantity.get('kind') if isinstance(quantity, dict) else quantity
    unit = quantity.get('unit') if isinstance(quantity, dict) else None
    if (_TRANSFORMS.intersection(metadata)
            or (kind or metadata.get('quantity_kind')) not in (None, '', 'unknown', 'reconstructed_counts')
            or str(unit or metadata.get('unit') or '').strip().lower() not in {'', *_COUNT_UNITS}):
        raise ContractError('CAMERA_MASK_ORIGINAL_COUNTS_REQUIRED',
                            f'Use original reconstructed counts before corrections: {path}.')
    for key, expected in (('experiment', experiment), ('variant', variant)):
        if metadata.get(key) not in (None, '', expected):
            raise ContractError('CAMERA_MASK_SOURCE_SCOPE_MISMATCH',
                                f'Source {key} differs from the selected {key}: {path}.')


def _decode_image(path, content):
    try:
        if path.suffix.lower() in {'.tif', '.tiff'}:
            with tifffile.TiffFile(BytesIO(content), name=path.name) as handle:
                if not len(handle.pages):
                    raise _UnreadableSource(f'TIFF contains no image pages: {path}.')
                if len(handle.pages) != 1 or len(handle.series) != 1:
                    raise ContractError('CAMERA_MASK_GRID_MISMATCH',
                                        f'Expected one native 2-D detector image: {path}.')
                page = handle.pages[0]
                orientation = page.tags.get('Orientation')
                if orientation is not None and int(orientation.value) != 1:
                    raise ContractError('CAMERA_MASK_GRID_MISMATCH',
                                        f'Non-native TIFF orientation in automatic camera mask source: {path}.')
                if 65001 in page.tags or 65004 in page.tags:
                    raise ContractError('CAMERA_MASK_ORIGINAL_COUNTS_REQUIRED',
                                        f'Correction tags are present in the count source: {path}.')
                metadata = _metadata_object(page.description)
                image = handle.asarray()
        else:
            from astropy.io import fits

            with fits.open(BytesIO(content), memmap=False) as handle:
                images = [hdu for hdu in handle if hdu.is_image and hdu.header.get('NAXIS', 0)]
                if len(images) != 1:
                    raise ContractError('CAMERA_MASK_GRID_MISMATCH',
                                        f'Expected one native 2-D FITS image HDU: {path}.')
                hdu = images[0]
                image = hdu.data
                metadata = {'unit': hdu.header.get('BUNIT')}
    except (ContractError, _UnreadableSource):
        raise
    except (tifffile.TiffFileError, OSError, ValueError, RuntimeError, IndexError, EOFError) as exc:
        raise _UnreadableSource(f'Count image cannot be decoded: {path}.') from exc
    if image is None or image.ndim != 2 or not image.size or image.dtype.kind not in 'uif':
        raise ContractError('CAMERA_MASK_GRID_MISMATCH',
                            f'Expected nonempty real 2-D detector counts: {path}.')
    return image, metadata


def _pixel_eligibility(path, image, content, digest, declarations):
    required = False
    for metadata in declarations:
        bound_digest = metadata.get('validity_sha256')
        if bound_digest and bound_digest != digest:
            raise ContractError('SOURCE_CONTENT_CHANGED', f'Count image validity digest differs: {path}.')
        required |= bool(metadata.get('validity_required') or bound_digest)
    if required and content is None:
        raise ContractError('SOURCE_STATE_REQUIRED', f'Count image requires a validity companion: {path}.')
    eligible = np.isfinite(image)
    if content is not None:
        rules = {'valid': True, 'invalid': False, 'masked_out': False, 'imputed': False,
                 'spatial_area_fraction': 1, 'incomplete_area_support': False}
        try:
            with np.load(BytesIO(content), allow_pickle=False) as saved:
                if {'ob_measured', 'ob_target', 'ob_extrapolated', 'nominal_count'}.intersection(saved.files):
                    raise ContractError('CAMERA_MASK_ORIGINAL_COUNTS_REQUIRED',
                                        f'Processed support is present for the count source: {path}.')
                for name, keep in rules.items():
                    if name not in saved:
                        continue
                    values = saved[name]
                    if values.shape != image.shape or (type(keep) is bool and values.dtype != np.dtype(bool)):
                        raise ContractError('SOURCE_STATE_INVALID',
                                            f'Count image validity field {name!r} must match the native grid: {path}.',
                                            required=required)
                    if name == 'spatial_area_fraction' and (
                        values.dtype.kind not in 'uif' or not np.isfinite(values).all()
                        or np.any(values < 0) or np.any(values > 1)
                    ):
                        raise ContractError('SOURCE_STATE_INVALID',
                                            f'Invalid spatial area fractions for count image: {path}.',
                                            required=required)
                    eligible &= values == keep
        except ContractError:
            raise
        except (OSError, ValueError, EOFError, BadZipFile, TypeError) as exc:
            raise ContractError('SOURCE_STATE_INVALID',
                                f'Count image validity companion cannot be decoded: {path}.',
                                required=required) from exc
    if image.dtype.kind != 'u' and np.any((image < 0) & eligible):
        raise ContractError('CAMERA_MASK_ORIGINAL_COUNTS_REQUIRED',
                            f'Eligible reconstructed counts must be nonnegative: {path}.')
    return eligible


def _threshold(image, eligible):
    # Boolean indexing makes one private positive population, which partition
    # reorders in place. Exact interpolation preserves strict ties in any dtype.
    positive = image[eligible & (image > 0)]
    count = positive.size
    if not count:
        return count, None
    lower, remainder = divmod((count - 1) * SETTINGS['percentile'], 100)
    upper = lower + bool(remainder)
    positive.partition((lower, upper))
    as_number = int if image.dtype.kind in 'ui' else float
    left, right = (Fraction(as_number(positive[index])) for index in (lower, upper))
    return count, (left * (100 - remainder) + right * remainder) / 100


def _brightness_hits(image, eligible, quantile):
    exact = quantile * SETTINGS['multiplier']
    try:
        cutoff = float(exact)
    except OverflowError:
        # All stored values are finite and the exact cutoff exceeds float64.
        return np.zeros(image.shape, bool), None
    if image.dtype.kind in 'ui':
        boundary = exact.numerator // exact.denominator
        bright = image > boundary if boundary < np.iinfo(image.dtype).max else np.zeros(image.shape, bool)
    else:
        # The array operand prevents NumPy rounding the comparison to float32.
        boundary = np.array([cutoff], dtype=np.float64)
        bright = image >= boundary if Fraction(cutoff) > exact else image > boundary
    bright &= eligible
    return bright, cutoff


def _source_identity(experiment, variant, sources):
    # Preserve source order and file identity across relocation of the stack.
    inventory = [
        [Path(row['path']).name, row['status'], row['sha256'],
         [[sidecar['availability'], sidecar['sha256']] for sidecar in row['sidecars']]]
        for row in sources
    ]
    content = json.dumps([experiment, variant, inventory], separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(content.encode()).hexdigest()


def _selected_paths(paths):
    return tuple(Path(path).expanduser().absolute() for path in paths)


def _is_aggregate(path):
    name = path.stem.lower().replace('_', '').replace('-', '')
    return is_all_runs_sum(path) or any(
        token in name for token in ('sumallruns', 'sumallimages', 'aggregate', 'preview'))


def compute_automatic_camera_mask(paths, *, experiment, variant, allow_partial=False):
    """Vote on the selected, aligned native detector grid one source at a time.

    The caller declares one experiment, variant and aligned acquisition stack.
    Measurable shape, orientation, quantity and scope contradictions always fail.
    Missing and unreadable slots can be omitted from voting in partial mode.
    An entirely unavailable stack has an empty (0, 0) grid and insufficient status.
    """
    if not isinstance(experiment, str) or not experiment.strip() or not isinstance(variant, str) or not variant.strip():
        raise ValueError('Select one experiment and one image variant for automatic camera masking.')
    selected = _selected_paths(paths)
    # A selected path can be a symlink. Its companions sit beside the selected
    # name, while resolved paths and inode identities bind the actual payloads.
    targets = {item: item.resolve() for path in selected for item in _source_paths(path)}
    if len({targets[path] for path in selected}) != len(selected):
        raise ContractError('CAMERA_MASK_DUPLICATE_SOURCE', 'One count source cannot vote as multiple frames.')
    stamps = {item: _file_stamp(item) for item in targets}
    distinct_files = set()
    for path in selected:
        if _is_aggregate(path) or _is_aggregate(targets[path]):
            raise ContractError('CAMERA_MASK_ORIGINAL_COUNTS_REQUIRED', f'Aggregate preview is not a per-run count source: {path}.')
        if path.suffix.lower() not in IMAGE_SUFFIXES:
            raise ContractError('CAMERA_MASK_ORIGINAL_COUNTS_REQUIRED', f'Unsupported count-image format: {path}.')
        stamp = stamps[path]
        if stamp is not None and stamp[0] != 'unavailable' and stamp[1] and stat.S_ISREG(stamp[2]):
            if stamp[:2] in distinct_files:
                raise ContractError('CAMERA_MASK_DUPLICATE_SOURCE', f'Hard-linked count source cannot vote as a second frame: {path}.')
            distinct_files.add(stamp[:2])

    sources, records = [], []
    denominators = hits = None
    for index, path in enumerate(selected):
        row, payloads, failure = _read_source(path, index, stamps, targets, records)
        sources.append(row)
        row.update(eligible_pixels=0, positive_pixels=0, p95=None, threshold=None, qualifying_pixels=0)
        try:
            content, support, normalization, companion_metadata = payloads
            if content is None:
                raise failure
            if normalization is not None:
                raise ContractError('CAMERA_MASK_ORIGINAL_COUNTS_REQUIRED',
                                    f'A normalization companion is present for the count source: {path}.')
            image, metadata = _decode_image(path, content)
            if denominators is None:
                denominators = np.zeros(image.shape, dtype=np.min_scalar_type(len(selected)))
                hits = np.zeros_like(denominators)
            if image.shape != denominators.shape:
                raise ContractError('CAMERA_MASK_GRID_MISMATCH',
                                    f'Count grid {image.shape} differs from {denominators.shape}: {path}.')
            declarations = (metadata, _metadata_object(companion_metadata))
            for declaration in declarations:
                _check_original(path, declaration, experiment, variant)
            eligible = _pixel_eligibility(path, image, support, row['sidecars'][0]['sha256'], declarations)
            if failure is not None:
                raise failure
        except (OSError, ContractError) as exc:
            optional_bad_state = (isinstance(exc, ContractError) and exc.code == 'SOURCE_STATE_INVALID'
                                  and not exc.details['required'])
            if not allow_partial or not (isinstance(exc, OSError) or optional_bad_state):
                raise
            row['status'] = 'missing' if row['availability'] == 'missing' else 'unreadable'
            row['unavailable_reason'] = ('SOURCE_STATE_INVALID' if optional_bad_state
                                         else 'SOURCE_MISSING' if row['status'] == 'missing'
                                         else 'SOURCE_UNREADABLE')
            image = eligible = None
            continue
        finally:
            del payloads, content, support, normalization, companion_metadata

        count, quantile = _threshold(image, eligible)
        row.update(eligible_pixels=int(np.count_nonzero(eligible)), positive_pixels=count)
        if quantile is None:
            row['status'] = 'no_positive_population'
        else:
            bright, cutoff = _brightness_hits(image, eligible, quantile)
            row.update(status='eligible', p95=float(quantile), threshold=cutoff,
                       qualifying_pixels=int(np.count_nonzero(bright)))
            hits += bright
            denominators += eligible
            del bright
        del image, eligible

    _check_stamps(stamps)
    _check_targets(targets)
    if denominators is None:
        denominators = np.zeros((0, 0), np.uint8)
        hits = np.zeros_like(denominators)
    minimum_support = denominators >= SETTINGS['minimum_hits']
    mask = minimum_support & (hits >= SETTINGS['minimum_hits']) & (hits > denominators // 10)
    coordinates = np.argwhere(mask).tolist()
    frame_counts = Counter(row['status'] for row in sources)
    evidence = _ScanEvidence(
        schema=SCHEMA, mode='automatic', algorithm_id=ALGORITHM_ID,
        status='applied' if coordinates else 'clean' if minimum_support.any() else 'insufficient',
        experiment=experiment, variant=variant, shape=list(mask.shape), settings=dict(SETTINGS),
        source_identity=_source_identity(experiment, variant, sources),
        sources=sources, source_content_records=records,
        selected_coordinates_yx=coordinates,
        selected_coordinate_votes=[
            {'coordinate_yx': yx, 'qualifying_frames': int(hits[tuple(yx)]),
             'eligible_frames': int(denominators[tuple(yx)])} for yx in coordinates
        ],
        mask_sha256=hashlib.sha256(memoryview(mask)).hexdigest(),
        statistics={
            'selected_frames': len(selected), 'readable_frames': frame_counts['eligible'] + frame_counts['no_positive_population'],
            'eligible_frames': frame_counts['eligible'], 'empty_positive_population_frames': frame_counts['no_positive_population'],
            'missing_frames': frame_counts['missing'], 'unreadable_frames': frame_counts['unreadable'],
            'selected_pixels': len(coordinates),
            'qualifying_pixel_observations': sum(row['qualifying_pixels'] for row in sources),
            'coordinates_with_qualifying_observations': int(np.count_nonzero(hits)),
            'coordinates_without_eligible_frames': int(np.count_nonzero(denominators == 0)),
            'coordinates_with_insufficient_support': int(mask.size - np.count_nonzero(minimum_support)),
            'max_eligible_frames_at_coordinate': int(denominators.max()) if denominators.size else 0,
        },
    )
    evidence.file_stamps = stamps
    evidence.file_targets = targets
    return mask, evidence


def verify_automatic_camera_mask_sources(evidence, *, paths):
    """Check the bound stack before publishing, including absent sidecars."""
    selected = _selected_paths(paths)
    sources = evidence['sources']
    if [str(path) for path in selected] != [row['path'] for row in sources]:
        raise ContractError('SOURCE_CONTENT_CHANGED', 'The ordered automatic camera mask source selection changed.')
    stamps = getattr(evidence, 'file_stamps', None)
    # On Windows, st_ctime can be the creation time, so recheck bytes there.
    if stamps is not None and os.name != 'nt':
        _check_stamps(stamps)
        _check_targets(evidence.file_targets)
        return

    stamps = {item: _file_stamp(item) for path in selected for item in _source_paths(path)}
    targets = {}
    for path, row in zip(selected, sources):
        items = _source_paths(path)
        identities = (row, *row['sidecars'])
        if [str(item) for item in items] != [identity['path'] for identity in identities]:
            raise _changed(path)
        for item, identity in zip(items, identities):
            target = Path(identity.get('resolved_target', identity)['path'])
            targets[item] = target
            if item.resolve() != target:
                raise _changed(item)
            before = stamps[item]
            if before is None:
                availability, digest = 'missing', None
            else:
                try:
                    content = _read_bytes(item, before)
                except OSError:
                    availability, digest = 'unreadable', None
                else:
                    availability, digest = 'present', hashlib.sha256(content).hexdigest()
                    del content
            if (availability, digest) != (identity['availability'], identity['sha256']):
                raise _changed(item)
    _check_stamps(stamps)
    _check_targets(targets)
