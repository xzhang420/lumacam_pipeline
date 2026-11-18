"""Declared electrochemistry units, counter semantics and finite time matching.

These helpers do not infer scientific choices from filenames, potential sign or
counter decreases. The legacy plotting API keeps its separate compatibility path.
"""
from pathlib import Path
import re

import numpy as np
import pandas as pd


class ECContractError(ValueError):
    def __init__(self, code, message):
        self.code = code
        super().__init__(f'{code}: {message}')


def _fail(code, message):
    raise ECContractError(code, message)


UNIT_FACTORS = {
    'current': {'a': 1000., 'ma': 1., 'ua': .001, 'na': .000001},
    'capacity': {'ah': 1000., 'mah': 1., 'uah': .001, 'c': 1/3.6},
    'potential': {'v': 1., 'mv': .001, 'uv': .000001},
}


def _unit_key(value):
    return re.sub(r'[\s.·*_<>\[\]()]', '', str(value).replace('µ', 'u').replace('μ', 'u').lower())


def numeric_unit_conversion(values, role, header, *, mapping=None, strict=True):
    """Numerically convert a recognized header/mapping to mA, mAh or V."""
    table = UNIT_FACTORS[role]
    supplied = (mapping or {}).get(role)
    if supplied is not None:
        unit = _unit_key(supplied)
    else:
        # Only parse an explicit unit suffix; a bare 'current' is not a unit.
        text = str(header).replace('µ', 'u').replace('μ', 'u')
        suffix = re.search(r'(?:/|\[|\()\s*([^\]\)]+)[\]\)]?\s*$', text)
        unit = _unit_key(suffix.group(1)) if suffix else ''
        if not unit:
            candidate = re.search(r'\b(mA\s*[.·*]?\s*h|A\s*[.·*]?\s*h|uA\s*[.·*]?\s*h|mAh|Ah|uAh|mA|uA|nA|A|mV|uV|V|C)\s*$', text)
            unit = _unit_key(candidate.group(1)) if candidate else ''
    if unit not in table:
        if strict:
            _fail('EC_UNIT_MAPPING_REQUIRED', f'Declare the {role} unit for column {header!r}; supported units are {list(table)}.')
        factor, origin = 1., 'legacy_assumed_canonical'
    else:
        factor, origin = table[unit], 'user_mapping' if supplied is not None else 'header'
    converted = np.asarray(pd.to_numeric(values, errors='coerce'), dtype=float) * factor
    return converted, {'column': str(header), 'source_unit': unit or None, 'factor': factor,
                       'unit': {'current':'mA', 'capacity':'mAh', 'potential':'V'}[role], 'source': origin}


def validate_capacity_policy(policy, *, requested=True):
    """Validate flat config fields without reading files or writing results."""
    policy = dict(policy or {})
    overrides = policy.get('file_boundary_overrides')
    if overrides is None: overrides = {}
    if (not isinstance(overrides, dict) or
            any(not isinstance(key,str) or not key.strip() for key in overrides) or
            any(not isinstance(value,str) or value not in {'continuation','restart'} for value in overrides.values())):
        _fail('FILE_BOUNDARY_INVALID', 'Each file boundary override needs a nonempty source identity and continuation or restart.')
    semantics = policy.get('capacity_semantics')
    if not requested and semantics in (None, '', 'disabled'):
        return {**policy, 'capacity_semantics': 'disabled'}
    if semantics in (None, ''):
        _fail('CAPACITY_SEMANTICS_REQUIRED', 'Declare resetting_counter, signed_cumulative, or disabled for quantitative EC thickness.')
    if semantics not in {'resetting_counter', 'signed_cumulative', 'disabled'}:
        _fail('CAPACITY_SEMANTICS_INVALID', 'Capacity semantics must be resetting_counter, signed_cumulative or disabled.')
    if semantics == 'disabled':
        if requested:
            _fail('CAPACITY_SEMANTICS_REQUIRED', 'Quantitative EC thickness was requested but capacity conversion is disabled; declare its semantics and calibration.')
        return policy
    if policy.get('file_boundary_policy') not in {'continuation', 'restart'}:
        _fail('FILE_BOUNDARY_REQUIRED', 'Declare whether capacity continues or restarts at file boundaries.')
    if policy.get('capacity_anchor') not in {'zero_at_first', 'include_initial'}:
        _fail('CAPACITY_ANCHOR_REQUIRED', 'Choose zero_at_first or include_initial, the latter relative to a declared earlier origin.')
    if policy.get('capacity_anchor') == 'include_initial' and not (isinstance(policy.get('earlier_origin'),str) and policy['earlier_origin'].strip()):
        _fail('CAPACITY_ORIGIN_REQUIRED', 'Describe the earlier counter origin for include_initial.')
    conversion = policy.get('capacity_to_thickness')
    try:
        conversion = float(conversion)
    except (TypeError, ValueError):
        conversion = np.nan
    if not np.isfinite(conversion) or conversion <= 0 or not (isinstance(policy.get('conversion_basis'),str) and policy['conversion_basis'].strip()):
        _fail('CAPACITY_CONVERSION_REQUIRED', 'Supply a positive finite capacity_to_thickness and its calibration basis.')
    segments = policy.get('segments') or []
    if not isinstance(segments, list):
        _fail('COUNTER_SEGMENTS_INVALID', 'segments must be a list of declared events indexed in the full sorted record.')
    seen = set()
    for segment in segments:
        if not isinstance(segment, dict) or not isinstance(segment.get('index'), int) or isinstance(segment.get('index'), bool) or segment['index'] < 0:
            _fail('COUNTER_SEGMENTS_INVALID', 'Each segment needs a nonnegative integer index in the full sorted record.')
        if segment['index'] in seen:
            _fail('COUNTER_SEGMENTS_INVALID', 'Only one segment event may occur at each index.')
        seen.add(segment['index'])
        if segment.get('event', 'restart') not in {'restart', 'continuation', 'anchor'}:
            _fail('COUNTER_SEGMENTS_INVALID', 'Segment events must be restart, continuation or anchor.')
        if segment.get('polarity') not in (None, 'adding', 'removing'):
            _fail('COUNTER_SEGMENTS_INVALID', 'Segment polarity must be adding or removing.')
    if semantics == 'resetting_counter':
        if policy.get('reset_policy') not in {'declared_segments', 'legacy_restart_on_decrease'}:
            _fail('COUNTER_RESET_POLICY_REQUIRED', 'Declare segment events or explicitly choose legacy_restart_on_decrease.')
        tolerance = policy.get('reset_tolerance_mah')
        try:
            tolerance = float(tolerance)
        except (TypeError, ValueError):
            tolerance = np.nan
        if not np.isfinite(tolerance) or tolerance < 0:
            _fail('COUNTER_RESET_TOLERANCE_REQUIRED', 'Declare a finite nonnegative reset_tolerance_mah.')
        if policy.get('adding_current_sign') not in {'negative', 'positive'}:
            _fail('COUNTER_POLARITY_REQUIRED', 'Declare which current sign adds capacity.')
        deadband = policy.get('zero_current_ma')
        try:
            deadband = float(deadband)
        except (TypeError, ValueError):
            deadband = np.nan
        if not np.isfinite(deadband) or deadband < 0:
            _fail('CURRENT_DEADBAND_REQUIRED', 'Declare a finite nonnegative current deadband in mA.')
        if not segments or segments[0]['index'] != 0 or segments[0].get('polarity') not in {'adding', 'removing'}:
            _fail('COUNTER_SEGMENT_REQUIRED', 'Declare initial segment index 0 and its adding/removing polarity.')
        policy.update(zero_current_ma=deadband, reset_tolerance_mah=tolerance)
    gaps = policy.get('gap_before_indices') or []
    if not isinstance(gaps, list) or any(not isinstance(index, int) or isinstance(index, bool) or index < 1 for index in gaps):
        _fail('EC_GAPS_INVALID', 'gap_before_indices must contain positive integer indices in the full sorted record.')
    policy.update(capacity_to_thickness=conversion, segments=segments, file_boundary_overrides=overrides, gap_before_indices=gaps)
    return policy


def _matched_boundary_overrides(overrides, sources, ec_path=None):
    """Bind every selector to one full source identity, rejecting silent fallback.

    Bare names remain compatibility selectors and must be unique. Relative paths
    with separators are EC-root relative when the selected EC path is supplied;
    revised session entry points resolve those paths before this calculation.
    """
    identities = set(map(str,sources))
    matched = {}
    for key,value in overrides.items():
        candidate = key
        if not Path(key).is_absolute() and ('/' in key or '\\' in key) and ec_path:
            root = Path(ec_path).expanduser().resolve()
            if root.is_file(): root = root.parent
            candidate = str((root/key).resolve())
        if candidate in identities:
            matches = [candidate]
        elif not Path(key).is_absolute() and '/' not in key and '\\' not in key:
            matches = sorted(source for source in identities if Path(source).name == key)
        else:
            matches = []
        if not matches:
            _fail('FILE_BOUNDARY_SOURCE_UNMATCHED', f'Boundary override {key!r} matches no selected EC source. Which exact EC-relative source file should use {value}?')
        if len(matches) != 1:
            _fail('FILE_BOUNDARY_SOURCE_AMBIGUOUS', f'Boundary override {key!r} matches multiple sources {matches}; supply an EC-relative path or full source identity.')
        source = matches[0]
        if source in matched and matched[source] != value:
            _fail('FILE_BOUNDARY_SOURCE_CONFLICT', f'Conflicting boundary overrides select {source!r}; keep one policy for that source.')
        matched[source] = value
    return matched


def convert_capacity(capacity, current=None, *, source_ids=None, policy):
    """Accumulate a declared counter on the full record, before presentation cuts.

    Missing samples remain missing. Resumption after missing data requires an
    explicit continuation assumption at that index or a new declared anchor.
    """
    policy = validate_capacity_policy(policy, requested=(policy or {}).get('capacity_semantics') != 'disabled')
    capacity = np.asarray(capacity, dtype=float)
    if capacity.ndim != 1:
        raise ValueError('Capacity samples must be one-dimensional.')
    output = np.full(capacity.shape, np.nan)
    semantics = policy['capacity_semantics']
    sources = ['']*len(capacity) if source_ids is None else list(source_ids)
    if len(sources) != len(capacity):
        raise ValueError('Source identities must align with capacity samples.')
    overrides = _matched_boundary_overrides(policy.get('file_boundary_overrides') or {},sources,policy.get('path'))
    if semantics == 'disabled':
        return output, {'capacity_semantics':'disabled', 'net_capacity_mAh':output, 'policy':policy}
    if semantics == 'resetting_counter':
        if current is None:
            _fail('EC_CURRENT_REQUIRED', 'Resetting-counter thickness requires current; potential sign is not a substitute.')
        current = np.asarray(current, dtype=float)
        if current.shape != capacity.shape:
            raise ValueError('Current and capacity samples must align.')
    events = {event['index']: event for event in policy.get('segments', [])}
    if any(index >= len(capacity) for index in events):
        _fail('COUNTER_SEGMENTS_INVALID', 'A declared segment lies outside the full sorted record.')
    previous = None
    total = 0.
    unknown = False
    polarity = None
    previous_source = None
    last_finite_index = None
    anchor = policy['capacity_anchor']
    applied_events = []
    pending_restart = False
    for index, value in enumerate(capacity):
        event = events.get(index, {})
        if event.get('polarity'):
            polarity = event['polarity']
        boundary = previous_source is not None and sources[index] != previous_source
        boundary_policy = overrides.get(str(sources[index]),policy['file_boundary_policy'])
        restart = (event.get('event') == 'restart' and last_finite_index is not None) or (boundary and boundary_policy == 'restart')
        new_anchor = event.get('event') == 'anchor'
        missing = not np.isfinite(value) or (semantics == 'resetting_counter' and not np.isfinite(current[index]))
        if missing:
            unknown = True
            previous_source = sources[index]
            continue
        if unknown and last_finite_index is not None:
            if new_anchor:
                previous, total, unknown, pending_restart = None, 0., False, False
                anchor = event.get('anchor', policy['capacity_anchor'])
            elif event.get('assume_missing_continuation') is True:
                unknown = False
                applied_events.append({'index':index, 'event':'assume_missing_continuation', 'after_index':last_finite_index})
            else:
                _fail('MISSING_CAPACITY_SEGMENT', f'Sample {index} resumes after missing data; declare a continuation assumption or new anchor.')
        if new_anchor:
            previous, total, pending_restart = None, 0., False
            anchor = event.get('anchor', policy['capacity_anchor'])
            if anchor not in {'zero_at_first', 'include_initial'}:
                _fail('CAPACITY_ANCHOR_REQUIRED', 'A new segment anchor must be zero_at_first or include_initial.')
        if semantics == 'signed_cumulative':
            if restart and previous is not None:
                _fail('SIGNED_COUNTER_RESTART', 'Signed cumulative capacity cannot restart without an explicit new anchor.')
            if previous is None:
                total = float(value) if anchor == 'include_initial' else 0.
            else:
                total += float(value)-previous
            previous = float(value)
        else:
            if value < -policy['reset_tolerance_mah']:
                _fail('COUNTER_NEGATIVE', f'Nonnegative resetting counter is negative at sample {index}.')
            value = max(0., float(value))
            sign = np.sign(current[index]) if abs(current[index]) > policy['zero_current_ma'] else 0
            adding_sign = -1 if policy['adding_current_sign'] == 'negative' else 1
            expected = adding_sign if polarity == 'adding' else -adding_sign
            if sign and sign != expected:
                _fail('COUNTER_POLARITY_CONFLICT', f'Current polarity conflicts with the declared {polarity} segment at sample {index}; declare a segment boundary.')
            if restart:
                previous, pending_restart = None, True
            first_observed = previous is None and not pending_restart
            if previous is None:
                increment = value if pending_restart or anchor == 'include_initial' else 0.
                # A rest at a later restart holds charge until the first active sample.
                if sign or not pending_restart:
                    previous = value
                if sign:
                    pending_restart = False
            elif sign:
                difference = value-previous
                if difference < -policy['reset_tolerance_mah']:
                    if policy['reset_policy'] == 'legacy_restart_on_decrease':
                        increment = value
                        applied_events.append({'index':index, 'event':'legacy_restart_on_decrease'})
                    else:
                        _fail('COUNTER_UNEXPECTED_DECREASE', f'Counter decreases at sample {index} without a declared restart.')
                else:
                    increment = max(0., difference)
                previous = value
            else:
                increment = 0.
            if sign or (first_observed and anchor == 'include_initial'):
                total += increment*(1 if polarity == 'adding' else -1)
        unknown = False
        output[index] = total
        if event:
            applied_events.append(dict(event))
        previous_source, last_finite_index = sources[index], index
    return output, {'capacity_semantics':semantics, 'policy':policy, 'net_capacity_mAh':output,
                    'events':applied_events, 'anchor_label':'since_first_observed_valid_sample' if policy['capacity_anchor']=='zero_at_first' else 'includes_declared_earlier_origin',
                    'missing_samples':int(np.count_nonzero(~np.isfinite(output)))}


def nearest_time_table(image_times, image_values, echem_times, echem_values, *, tolerance_seconds=30., direction='nearest', strict_time=True, source_timezone=None):
    """Finite nearest matching; retain image rows and never extrapolate values.

    time_offset_s describes an accepted match. nearest_echem_time and
    nearest_time_offset_s describe the nearest observation even when rejected;
    diagnostic proximity does not authorize using that observation's values.
    """
    try:
        tolerance = float(tolerance_seconds)
    except (TypeError, ValueError):
        tolerance = np.nan
    if not np.isfinite(tolerance) or tolerance <= 0:
        _fail('EC_MATCH_TOLERANCE_REQUIRED', 'Choose a finite positive EC matching tolerance in seconds.')
    if direction != 'nearest':
        _fail('EC_MATCH_DIRECTION_INVALID', 'The revised synchronization contract uses nearest-time matching.')
    image_times = list(image_times)
    echem_times = list(echem_times)
    if strict_time:
        from .time_contract import normalize_timestamp
        image_times = [None if value is None or pd.isna(value) else normalize_timestamp(value, source_timezone=source_timezone)[0] for value in image_times]
        echem_times = [None if value is None or pd.isna(value) else normalize_timestamp(value, source_timezone=source_timezone)[0] for value in echem_times]
    if len(image_times) != len(image_values):
        raise ValueError('Image timestamps and values must align.')
    images = pd.DataFrame({'image_index':np.arange(len(image_times)), 'image_time':pd.to_datetime(image_times, utc=True), 'image_metric':image_values})
    ec = pd.DataFrame({'echem_time':pd.to_datetime(list(echem_times), utc=True), **echem_values})
    ec = ec.dropna(subset=['echem_time']).sort_values('echem_time', kind='stable')
    images['match_status'] = 'missing_image_time'
    if ec.empty:
        images['echem_time'] = pd.NaT
        for column in echem_values:
            images[column] = np.nan
        images.loc[images.image_time.notna(), 'match_status'] = 'no_echem_support'
        images['time_offset_s'] = np.nan
        images['nearest_echem_time'] = pd.NaT
        images['nearest_time_offset_s'] = np.nan
        return images
    if ec.echem_time.duplicated().any():
        duplicate = ec[ec.echem_time.duplicated(keep=False)]
        if any(len(group.drop_duplicates()) > 1 for _, group in duplicate.groupby('echem_time')):
            _fail('EC_DUPLICATE_CONFLICT', 'Conflicting EC observations share a timestamp.')
        ec = ec.drop_duplicates('echem_time')
    timed = images.loc[images.image_time.notna()].drop(columns='match_status').sort_values('image_time', kind='stable')
    if timed.empty:
        images['echem_time'] = pd.NaT
        for column in echem_values:
            images[column] = np.nan
        images['time_offset_s'] = np.nan
        images['nearest_echem_time'] = pd.NaT
        images['nearest_time_offset_s'] = np.nan
        return images
    table = pd.merge_asof(timed, ec, left_on='image_time', right_on='echem_time', direction='nearest', tolerance=pd.Timedelta(seconds=tolerance))
    nearest = pd.merge_asof(timed[['image_index','image_time']], ec[['echem_time']],
        left_on='image_time',right_on='echem_time',direction='nearest')
    table['nearest_echem_time'] = nearest.echem_time
    table['nearest_time_offset_s'] = (nearest.image_time-nearest.echem_time).dt.total_seconds()
    outside = (table.image_time < ec.echem_time.min()) | (table.image_time > ec.echem_time.max())
    table['match_status'] = np.where(table.echem_time.notna(), 'matched', 'outside_tolerance')
    table.loc[outside, 'match_status'] = 'outside_ec_support'
    table.loc[outside, 'echem_time'] = pd.NaT
    for column in echem_values:
        table.loc[outside, column] = np.nan
    table['time_offset_s'] = (table.image_time-table.echem_time).dt.total_seconds()
    missing = images.loc[images.image_time.isna()].copy()
    for column in table.columns:
        if column not in missing:
            missing[column] = pd.NaT if column == 'echem_time' else np.nan
    if missing.empty:
        return table.sort_values('image_index',kind='stable').reset_index(drop=True)
    return pd.concat([table, missing], ignore_index=True).sort_values('image_index', kind='stable').reset_index(drop=True)
