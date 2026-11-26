"""Analytical v3 beam, exposure identity and pixel-validity contracts."""
import hashlib
import json
import math
import re
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .time_contract import ContractError, normalize_timestamp
from .beam_warnings import beam_operation, record_beam_averaging, normalized_beam_folds


def _positive(value, code, label):
    try:
        number = float(value)
    except (ValueError, TypeError):
        number = math.nan
    if not math.isfinite(number) or number <= 0:
        raise ContractError(code, f"{label} must be positive and finite.")
    return number


def normalize_beam_timestamp(value, **options):
    """Apply explicit clock interpretation while retaining supported ISO ns."""
    parse_value, remainder = value, 0
    if isinstance(value, str):
        fraction = re.search(r"\d{2}:\d{2}:\d{2}[.,](\d+)", value)
        if fraction:
            digits = fraction[1]
            if any(digit != "0" for digit in digits[9:]):
                raise ContractError("TIMESTAMP_PRECISION_UNSUPPORTED", "Beam timestamps support integer nanoseconds, not sub-nanosecond precision.")
            # Python 3.10's datetime parser supports only microseconds.
            parse_value = value[:fraction.start(1)] + digits[:6].ljust(6, "0") + value[fraction.end(1):]
            remainder = int(digits[:9].ljust(9, "0")) % 1000
    timestamp, detail = normalize_timestamp(parse_value, **options)
    timestamp = pd.Timestamp(timestamp) + pd.Timedelta(remainder, unit="ns")
    detail = {**detail, "original": value.isoformat() if isinstance(value, datetime) else str(value), "utc": timestamp.isoformat()}
    return timestamp, detail


def canonical_beam(beamhistory, *, source_timezone=None, folds=None):
    """Silently validate and average original rows at exactly equal UTC ns."""
    existing = beamhistory.attrs.get("beam_provenance", {})
    # Pandas propagates attrs through column operations, deep-copying potentially
    # large per-row provenance. Keep arithmetic metadata-free without changing
    # the caller or the complete attrs restored on returned canonical tables.
    numeric = pd.DataFrame(beamhistory, copy=False)
    timestamps = numeric["timestamp"]
    if (existing.get("duplicate_policy") == "arithmetic_mean_v1"
            and isinstance(timestamps.dtype, pd.DatetimeTZDtype)
            and folds is None and timestamps.notna().all()):
        # Loaded canonical logs are reused for each image. Aware typed stamps
        # already identify absolute instants; retain ns without reparsing every
        # row, while rechecking mutable observations and timestamp uniqueness.
        values = pd.to_numeric(numeric["beam_count"], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(values).all() or np.any(values < 0):
            raise ContractError("BEAM_VALUE_INVALID", "Every selected beam row must have a finite nonnegative value.")
        utc = pd.DatetimeIndex(timestamps).tz_convert("UTC").astype("datetime64[ns, UTC]")
        out = pd.DataFrame({"timestamp": utc, "beam_count": values})
        if out["timestamp"].duplicated().any():
            raise ContractError("BEAM_ALREADY_AVERAGED_DUPLICATES", "An already averaged beam table contains duplicate timestamps; provide original source rows.")
        out = out.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
        out.attrs.update(beamhistory.attrs)
        return out
    times, parse = [], []
    for index, value in enumerate(numeric["timestamp"]):
        fold = folds.get(index, folds.get(str(index))) if isinstance(folds, dict) else folds[index] if folds is not None else None
        timestamp, detail = normalize_beam_timestamp(value, source_timezone=source_timezone, fold=fold)
        times.append(pd.Timestamp(timestamp))
        parse.append(detail)
    values = pd.to_numeric(numeric["beam_count"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ContractError("BEAM_VALUE_INVALID", "Every selected beam row must have a finite nonnegative value.")
    out = pd.DataFrame({"timestamp": pd.to_datetime(times, utc=True), "beam_count": values})
    existing = beamhistory.attrs.get("beam_provenance", {})
    if existing.get("duplicate_policy") == "arithmetic_mean_v1" and out["timestamp"].duplicated().any():
        raise ContractError("BEAM_ALREADY_AVERAGED_DUPLICATES", "An already averaged beam table contains duplicate timestamps; provide original source rows.")
    if existing.get("duplicate_policy") == "arithmetic_mean_v1":
        out = out.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
        out.attrs.update(beamhistory.attrs)
        return out
    duplicate_count, averaged_count, averaged_rows = 0, 0, 0
    groups, samples = [], []
    for timestamp, group in out.groupby("timestamp", sort=True):
        numbers = sorted(group["beam_count"].tolist())
        maximum = numbers[-1]
        mean = maximum * (math.fsum(number / maximum for number in numbers) / len(numbers)) if maximum else 0.0
        samples.append((timestamp, mean))
        if len(numbers) > 1:
            multiplicities = group["beam_count"].value_counts().sort_index()
            differing = len(multiplicities) > 1
            if differing:
                averaged_count += 1
                averaged_rows += len(numbers)
            else:
                duplicate_count += len(numbers) - 1
            groups.append({"timestamp": timestamp.isoformat(), "source_row_count": len(numbers),
                           "mean": mean, "different_values": differing,
                           "value_multiplicities": [{"beam_count": float(value), "row_count": int(count)}
                                                    for value, count in multiplicities.items()]})
    identity = hashlib.sha256(json.dumps([(int(timestamp.value), float(value).hex()) for timestamp, value in
        sorted(zip(out["timestamp"], out["beam_count"]), key=lambda row: (row[0].value, row[1]))]).encode()).hexdigest()
    out = pd.DataFrame(samples, columns=["timestamp", "beam_count"])
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True)
    out.attrs.update(beamhistory.attrs)
    out.attrs["beam_provenance"] = {**existing, "identical_duplicate_count": duplicate_count + existing.get("identical_duplicate_count", 0),
                                     "duplicate_policy": "arithmetic_mean_v1",
                                     "raw_row_count": existing.get("raw_row_count", len(values)),
                                     "averaged_timestamp_count": averaged_count + existing.get("averaged_timestamp_count", 0),
                                     "averaged_source_row_count": averaged_rows + existing.get("averaged_source_row_count", 0),
                                     "duplicate_groups": existing.get("duplicate_groups", []) + groups,
                                     "data_identity": existing.get("data_identity", identity),
                                     "source_timezone": source_timezone if source_timezone is not None else existing.get("source_timezone"),
                                     "source_folds": normalized_beam_folds(folds if folds is not None else existing.get("source_folds")),
                                     "timestamp_parsing": existing.get("timestamp_parsing",parse)}
    return out


def canonical_windows(windows, *, source_timezone=None):
    """Validate nonoverlapping count-contributing windows on an absolute basis."""
    result = []
    for index, window in enumerate(windows):
        row = dict(window)
        endpoints = []
        for key in ("start", "end"):
            ns_key = f"{key}_unix_ns"
            if ns_key in row:
                number = row[ns_key]
                if isinstance(number, bool) or not isinstance(number, (int, np.integer)):
                    raise ContractError("EXPOSURE_WINDOW_INVALID", f"{ns_key} must be integer nanoseconds.")
                ns = int(number)
                if row.get(key) is not None:
                    dt, _ = normalize_timestamp(row[key], source_timezone=source_timezone, fold=row.get(f"{key}_fold"))
                    if abs(pd.Timestamp(dt).value - ns) > 1000:
                        raise ContractError("EXPOSURE_WINDOW_IDENTITY_MISMATCH", f"Conflicting timestamp and {ns_key}.")
            else:
                dt, _ = normalize_timestamp(row[key], source_timezone=source_timezone, fold=row.get(f"{key}_fold"))
                ns = int(pd.Timestamp(dt).value)
            endpoints.append(ns)
            row[ns_key] = ns
            row[key] = pd.Timestamp(ns, unit="ns", tz="UTC").to_pydatetime()
        duration = (endpoints[1] - endpoints[0]) / 1e9
        _positive(duration, "EXPOSURE_WINDOW_INVALID", "Exposure duration")
        supplied = row.get("duration_s", duration)
        if not math.isfinite(float(supplied)) or not math.isclose(float(supplied), duration, rel_tol=1e-10, abs_tol=1e-9):
            raise ContractError("EXPOSURE_DURATION_MISMATCH", "Declared duration does not match the exposure endpoints.")
        row["duration_s"] = duration
        row["original_index"] = index
        result.append(row)
    ordered = sorted(result, key=lambda row: row["start_unix_ns"])
    if any(a["end_unix_ns"] > b["start_unix_ns"] for a, b in zip(ordered, ordered[1:])):
        raise ContractError("EXPOSURE_WINDOWS_OVERLAP", "Count-contributing exposure windows overlap.")
    return result


def exposure_centroid(windows, *, source_timezone=None):
    rows = canonical_windows(windows, source_timezone=source_timezone)
    if not rows:
        return None
    origin = min(row["start_unix_ns"] for row in rows)
    total = sum(row["duration_s"] for row in rows)
    offset = sum(row["duration_s"] * ((row["start_unix_ns"] - origin) + (row["end_unix_ns"] - origin)) / 2
                 for row in rows) / total
    return pd.Timestamp(origin + int(round(offset)), unit="ns", tz="UTC").round("us").to_pydatetime()


@beam_operation
def integrate_windows(beamhistory, windows, *, source_timezone=None, acquisition_timezone=None,
                      max_interval_seconds=None, gap_policy="strict", gap_hold_seconds=None):
    """Integrate forward-held samples; unsupported partial dose is never used."""
    if gap_policy not in {"strict", "legacy_hold", "bounded_hold"}:
        raise ContractError("BEAM_GAP_POLICY_INVALID", "Select strict, bounded_hold or explicit legacy_hold.")
    maximum = None
    if gap_policy in {"strict", "bounded_hold"} or max_interval_seconds is not None:
        maximum = _positive(max_interval_seconds, "BEAM_INTERVAL_REQUIRED", "Maximum supported beam interval")
    bh = canonical_beam(beamhistory, source_timezone=source_timezone)
    record_beam_averaging(bh.attrs["beam_provenance"], data_identity=bh.attrs["beam_provenance"]["data_identity"])
    rows = canonical_windows(windows, source_timezone=acquisition_timezone)
    if not rows:
        raise ContractError("EXPOSURE_WINDOWS_REQUIRED", "Beam correction requires count-contributing windows.")
    if len(bh) < 2:
        raise ContractError("BEAM_COVERAGE_INCOMPLETE", "At least two distinct beam timestamps are needed.", cause="outside_beam_log_range")
    numeric = pd.DataFrame(bh, copy=False)
    ts = numeric["timestamp"].astype("int64").to_numpy()
    if gap_policy == 'bounded_hold':
        if isinstance(gap_hold_seconds, (bool, np.bool_)):
            raise ContractError('BEAM_GAP_LIMIT_REQUIRED', 'Beam gap hold limit must be an explicit positive finite number.')
        return _integrate_bounded(bh, rows, maximum,
            _positive(gap_hold_seconds, 'BEAM_GAP_LIMIT_REQUIRED', 'Beam gap hold limit'))
    starts, ends = ts[:-1], ts[1:]
    levels = numeric["beam_count"].to_numpy(dtype=float)[:-1]
    details = []
    supported_intervals = set()
    for row in rows:
        start, end = row["start_unix_ns"], row["end_unix_ns"]
        overlap = np.maximum(0, np.minimum(ends, end) - np.maximum(starts, start))
        used = overlap > 0
        if start < ts[0] or end > ts[-1] or int(overlap.sum()) != end - start:
            raise ContractError("BEAM_COVERAGE_INCOMPLETE", "Beam history does not fully support this exposure; no last-row extrapolation.", window=row)
        if gap_policy == "strict" and np.any(((ends - starts) / 1e9 > maximum) & used):
            raise ContractError("BEAM_UNSUPPORTED_INTERVAL", "An overlapping beam interval exceeds the declared maximum.", maximum_seconds=maximum, window=row)
        supported_intervals.update(np.flatnonzero(used).tolist())
        dose = float(np.sum(levels * (overlap / 1e9)))
        details.append({"file_name": row.get("file_name"), "start": row["start"].isoformat(), "end": row["end"].isoformat(),
                        "duration_s": row["duration_s"], "total_beam_integral": dose,
                        "beam_integral_per_minute": 60 * dose / row["duration_s"]})
    total_duration = sum(row["duration_s"] for row in rows)
    dose = sum(row["total_beam_integral"] for row in details)
    provenance = {**bh.attrs["beam_provenance"], "gap_policy": gap_policy, "max_interval_seconds": maximum,
                  "source_files": list(bh.attrs.get("beamhistory_source_files", ())),
                  "supporting_intervals": [{"start": numeric["timestamp"].iloc[i].isoformat(), "end": numeric["timestamp"].iloc[i+1].isoformat(),
                                             "beam_count": float(levels[i])} for i in sorted(supported_intervals)]}
    return {"beam_integral_per_minute": 60 * dose / total_duration, "total_beam_integral": dose,
            "total_effective_exposure_s": total_duration, "tpx3_beam_integrals": details,
            "beam_provenance": provenance}


def _integrate_bounded(bh, rows, maximum, limit):
    """Explicit hold budget: full gap AND cumulative exposure overlap are bounded.

    A missing log is an operational disruption flag, not proof of a physical
    beam trip. Rejected doses remain unknown; zero TIFFs are invalid placeholders.
    """
    numeric = pd.DataFrame(bh, copy=False)
    ts = numeric['timestamp'].astype('int64').to_numpy()
    levels = numeric['beam_count'].to_numpy(dtype=float)
    iso = lambda value: pd.Timestamp(int(value), unit='ns', tz='UTC').isoformat()
    gaps, details, support = [], [], []
    for row in rows:
        start, end = row['start_unix_ns'], row['end_unix_ns']
        if start < ts[0] or end > ts[-1]:
            raise ContractError('BEAM_COVERAGE_INCOMPLETE',
                'Beam history does not fully support this exposure; no endpoint extrapolation.',
                cause='outside_beam_log_range', window=row)
        dose = 0.
        lo = max(0, int(np.searchsorted(ts, start, side='right')) - 1)
        hi = min(len(ts)-1, int(np.searchsorted(ts, end, side='left')))
        for i in range(lo, hi):
            left, right = ts[i], ts[i+1]
            a, b = max(start, int(left)), min(end, int(right))
            if b <= a:
                continue
            value, following = float(levels[i]), float(levels[i+1])
            duration = (int(right)-int(left))/1e9
            dose += value * ((b-a)/1e9)
            interval = {'start': iso(a), 'end': iso(b), 'gap_start': iso(left),
                'gap_end': iso(right), 'gap_duration_s': duration,
                'overlap_duration_s': (b-a)/1e9, 'held_value': value,
                'previous_reading_utc': iso(left), 'following_reading_utc': iso(right),
                'following_value': following, 'kind': 'between_readings'}
            support.append(dict(interval))
            if duration > maximum:
                gaps.append(interval)
        details.append({'file_name': row.get('file_name'), 'start': iso(start), 'end': iso(end),
            'duration_s': row['duration_s'], 'total_beam_integral': dose,
            'beam_integral_per_minute': 60*dose/row['duration_s']})
    total_gap = math.fsum(item['overlap_duration_s'] for item in gaps)
    longest = max((item['gap_duration_s'] for item in gaps), default=0.)
    rejected = (any(item['held_value'] is None for item in gaps)
                or longest > limit or total_gap > limit)
    action = 'beam_disruption' if rejected else 'held' if gaps else 'observed'
    for item in gaps:
        item['action'] = 'excluded_with_image' if rejected else 'held_previous_value'
    duration = math.fsum(row['duration_s'] for row in rows)
    dose = math.fsum(row['total_beam_integral'] for row in details)
    audit = {'policy': 'bounded_hold', 'action': action, 'hold_limit_seconds': limit,
        'normal_max_interval_seconds': maximum, 'total_gap_seconds': total_gap,
        'longest_gap_seconds': longest, 'intervals': gaps,
        'cause_basis': 'missing_beam_history', 'estimated_dose': bool(gaps) and not rejected,
        'held_dose_span': math.fsum(item['overlap_duration_s'] * abs(item['following_value']-item['held_value']) for item in gaps),
        'total_beam_integral': None if rejected else dose,
        'supporting_intervals': support,
        'exposure_windows': [{'start_unix_ns': row['start_unix_ns'], 'end_unix_ns': row['end_unix_ns'],
                              'duration_s': row['duration_s']} for row in rows]}

    provenance = {**bh.attrs['beam_provenance'], 'gap_policy': 'bounded_hold',
        'max_interval_seconds': maximum, 'gap_hold_seconds': limit,
        'source_files': list(bh.attrs.get('beamhistory_source_files', ())),
        'supporting_intervals': support, 'gap_audit': audit}
    if rejected:
        # Do not present a partially supported or invented zero dose as measured.
        for item in details:
            item['total_beam_integral'] = item['beam_integral_per_minute'] = None
    return {'beam_integral_per_minute': None if rejected else 60*dose/duration,
        'total_beam_integral': None if rejected else dose, 'total_effective_exposure_s': duration,
        'tpx3_beam_integrals': details, 'beam_provenance': provenance, 'beam_gap_audit': audit}


def validate_bounded_audit(audit, windows, *, dose=None, expected=None):
    """Rebuild bounded evidence from full observed endpoints, never cached totals."""
    try:
        maximum = _positive(audit.get('normal_max_interval_seconds'), 'DOSE_CONTRACT_INVALID', 'Recorded normal interval')
        limit = _positive(audit.get('hold_limit_seconds'), 'DOSE_CONTRACT_INVALID', 'Recorded hold limit')
        if expected is not None and (expected.get('policy') != 'bounded_hold'
                or float(expected.get('normal_max_interval_seconds')) != maximum
                or float(expected.get('hold_limit_seconds')) != limit):
            raise ValueError('Active beam recipe differs from recorded audit')
        endpoints = {}
        for interval in audit['supporting_intervals']:
            for time_key, value_key in (('previous_reading_utc', 'held_value'), ('following_reading_utc', 'following_value')):
                stamp = pd.Timestamp(interval[time_key])
                value = float(interval[value_key])
                if stamp.tzinfo is None or not math.isfinite(value) or value < 0:
                    raise ValueError('Unknown or invalid full interval endpoint')
                if stamp.value in endpoints and endpoints[stamp.value] != value:
                    raise ValueError('Conflicting endpoint observations')
                endpoints[stamp.value] = value
        bh = canonical_beam(pd.DataFrame({'timestamp': [pd.Timestamp(t, unit='ns', tz='UTC') for t in sorted(endpoints)],
                                         'beam_count': [endpoints[t] for t in sorted(endpoints)]}))
        if len(bh) < 2:
            raise ValueError('Full observed endpoints required')
        rebuilt = _integrate_bounded(bh, canonical_windows(windows), maximum, limit)
        computed = rebuilt['beam_gap_audit']
        # Comparing the canonical structure also checks clipped spans, support,
        # preceding values, the held-dose diagnostic, and accepted-row actions.
        for key in ('policy', 'action', 'total_gap_seconds', 'longest_gap_seconds', 'estimated_dose',
                    'held_dose_span', 'cause_basis', 'intervals', 'supporting_intervals', 'exposure_windows', 'total_beam_integral'):
            if audit.get(key) != computed[key]:
                raise ValueError('Inconsistent bounded audit field: ' + key)
        actual = rebuilt['total_beam_integral']
        if (actual is None) != (dose is None) or actual is not None and not math.isclose(float(dose), actual, rel_tol=1e-10, abs_tol=0.):
            raise ValueError('Dose disagrees with observed endpoint evidence')
        return computed
    except (KeyError, TypeError, ValueError, ContractError) as exc:
        raise ContractError('DOSE_CONTRACT_INVALID', 'Bounded beam audit cannot establish the recorded integration: ' + str(exc)) from exc


def correction_factor(beam_level, reference_level, duration, nominal_duration):
    """Retained nominal-target compatibility helper; current v3 beam-active
    execution uses ``dose_normalization.factor(D_i, D0)`` instead.
    """
    reference_level = _positive(reference_level, "BEAM_REFERENCE_INVALID", "Reference beam level")
    duration = _positive(duration, "EXPOSURE_WINDOW_INVALID", "Included exposure")
    nominal_duration = _positive(nominal_duration, "EXPOSURE_TARGET_INVALID", "Nominal target exposure")
    if duration > nominal_duration and not math.isclose(duration, nominal_duration, rel_tol=1e-10, abs_tol=1e-9):
        raise ContractError("EXPOSURE_TARGET_MISMATCH", "Included exposure exceeds its declared nominal target.")
    value = float(beam_level) / reference_level * duration / nominal_duration
    # Zero/invalid factors are returned as NaN so the frame retains missing state.
    return value if math.isfinite(value) and value > 0 else math.nan


def correct_array(image, factor, *, reference=None, reference_thickness=1.0, reference_imputed=None,
                  source_states=None, reference_footprint=None, reference_first_measured=None,
                  reference_first_imputed=None):
    from .reducers import pixel_support
    from .pixel_states import state_details
    from .ob_support import combine_ob_footprint, first_control, ob_masks, target_area
    image = np.asarray(image, dtype=float)
    valid, imputed, masked, invalid = pixel_support(image, source_states)
    reasons = {"SOURCE_NONFINITE": ~np.isfinite(image)}
    details = state_details(source_states)
    reasons.update({name.removeprefix('reason_'): value for name, value in details.items() if name.startswith('reason_')})
    if source_states is not None:
        reasons['SOURCE_INVALID'] = invalid & ~masked
    try:
        usable_factor = math.isfinite(float(factor)) and float(factor) > 0
    except (TypeError, ValueError):
        usable_factor = False
    if not usable_factor:
        reasons["BEAM_FACTOR_INVALID"] = np.ones(image.shape, bool)
        valid[...] = False
    result = np.full(image.shape, np.nan)
    if usable_factor:
        np.divide(image, float(factor), out=result, where=valid)
    source_masks = ob_masks(source_states, image.shape)
    reference_masks = ob_masks(reference_footprint, image.shape)
    if reference_masks is not None and reference is None:
        raise ContractError("OB_FOOTPRINT_SUPPORT_INVALID", "Footprint support requires its calibrated denominator.")
    if source_masks is not None or reference_masks is not None:
        first = result.copy()
        first_imputation = imputed.copy()
        if source_masks is not None:
            control, source_imputation = first_control(image, source_states, source_masks)
            first = np.where(~masked & usable_factor, control, np.nan)
            if usable_factor:
                first /= float(factor)
            first_imputation = np.array(source_imputation, dtype=bool, copy=True)
    if reference is not None:
        ref = np.asarray(reference, dtype=float)
        if ref.shape != image.shape:
            raise ContractError("REFERENCE_SHAPE_MISMATCH", "Reference and sample shapes differ.")
        reference_thickness = _positive(reference_thickness, "REFERENCE_CALIBRATION_INVALID", "Reference calibration")
        bad_ref = ~np.isfinite(ref) | (ref <= 0)
        reasons["REFERENCE_INVALID"] = bad_ref
        valid &= ~bad_ref
        if reference_masks is not None:
            valid &= reference_masks["ob_measured"] | reference_masks["ob_extrapolated"]
        np.divide(result, ref, out=result, where=valid)
        result *= reference_thickness
        if source_masks is not None or reference_masks is not None:
            first_ref = ref
            first_supported = np.isfinite(first) & ~masked
            if reference_masks is not None:
                if reference_first_measured is None and np.any(reference_masks["ob_measured"] & ~reference_masks["ob_first_measured"]):
                    raise ContractError("OB_FOOTPRINT_SUPPORT_INVALID", "A measured union requires the independent first-reference denominator.")
                if reference_first_measured is not None:
                    first_ref = np.asarray(reference_first_measured, dtype=float)
                    if first_ref.shape != image.shape:
                        raise ContractError("OB_FOOTPRINT_SUPPORT_INVALID", "The first-reference denominator must match the image.")
                first_supported &= reference_masks["ob_first_measured"]
            first_supported &= np.isfinite(first_ref) & (first_ref > 0)
            first = np.divide(first, first_ref, out=np.full(image.shape, np.nan), where=first_supported)
            first *= reference_thickness
            first_floor = reference_imputed if reference_first_imputed is None else reference_first_imputed
            if first_floor is not None:
                first_floor = np.asarray(first_floor, dtype=bool)
                if first_floor.shape != image.shape:
                    raise ContractError("REFERENCE_STATE_INVALID", "First-reference imputation must match the sample shape.")
                first_imputation |= first_floor
        if reference_imputed is not None:
            reference_imputed = np.asarray(reference_imputed, dtype=bool)
            if reference_imputed.shape != image.shape:
                raise ContractError('REFERENCE_STATE_INVALID', 'Reference imputation must match the sample shape.')
            imputed |= reference_imputed
            details['imputed_reference'] = reference_imputed & valid
    overflow = valid & ~np.isfinite(result)
    reasons["CORRECTION_NONFINITE"] = overflow
    valid &= ~overflow
    support = combine_ob_footprint(source_states, reference_masks, valid=valid)
    if support:
        valid &= support["ob_measured"] | support["ob_extrapolated"]
        first_valid = np.isfinite(first) & support["ob_target"]
        support.update(ob_first_measured=first_valid, ob_first_measured_values=np.where(first_valid, first, np.nan),
                       ob_first_imputed=first_imputation & first_valid)
        details.update(support)
        reasons.update({name.removeprefix("reason_"): value for name, value in support.items() if name.startswith("reason_")})
    result[~valid] = np.nan
    return {"image": result, "valid_mask": valid, "imputed_mask": imputed & valid,
            "masked_out_mask": masked, "pixel_state_details": details,
            "invalid_reasons": {k:v for k,v in reasons.items() if v.any()},
            "status": "valid" if valid.all() else "invalid" if not valid.any() else "partial"}


def validate_nominal_exposures(records):
    """Reject mismatched nominal targets unless every record declares one basis."""
    records = list(records)
    if not records:
        return None
    declarations = [row.get("normalization_basis") for row in records]
    if all(declarations) and len(set(declarations)) == 1:
        return {"normalization_basis": declarations[0], "status": "declared_compatible"}
    values = [_positive(row.get("nominal_effective_exposure_s"), "EXPOSURE_TARGET_REQUIRED", "Nominal target exposure") for row in records]
    if any(not math.isclose(value, values[0], rel_tol=1e-10, abs_tol=1e-9) for value in values[1:]):
        raise ContractError("EXPOSURE_TARGET_MISMATCH", "Sample/reference/background nominal target exposures differ.")
    return {"nominal_effective_exposure_s": values[0], "status": "compatible"}


def load_count_window_binding(source_path):
    """Read the explicitly named, versioned adjacent reduction binding, if any."""
    path = Path(str(source_path) + ".count_windows.json")
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ContractError("COUNT_WINDOW_IDENTITY_MISMATCH", f"Cannot read reduction binding {path}.") from exc
    if not isinstance(payload, dict) or payload.get("schema") != "lumacam-count-window-binding" or payload.get("schema_version") != 1:
        raise ContractError("COUNT_WINDOW_IDENTITY_MISMATCH", f"Unsupported reduction binding schema: {path}.")
    return payload


def validate_count_window_identity(source_path, windows, *, binding=None, legacy_attestation=None):
    """Verify exact TIFF bytes and included/excluded identities, or record attestation."""
    included = [str(row.get("file_name")) for row in windows]
    excluded = sorted({str(name) for row in windows for name in row.get("excluded_tpx_files", [])})
    if binding is None:
        binding = load_count_window_binding(source_path)
    if binding is None:
        if str(legacy_attestation or "").strip():
            return {"status": "legacy_attested", "attestation": str(legacy_attestation), "independently_verified": False,
                    "included_records": included, "excluded_records": excluded}
        raise ContractError("COUNT_WINDOW_IDENTITY_REQUIRED", "Provide TIFF-generation binding or explicit legacy count/window attestation.", source=str(source_path))
    sha = hashlib.sha256()
    with open(source_path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            sha.update(block)
    rows = canonical_windows(windows)
    expected_windows = [{"file_name": row.get("file_name"), "start_unix_ns": row["start_unix_ns"],
                         "end_unix_ns": row["end_unix_ns"]} for row in rows]
    if (binding.get("source_sha256") != sha.hexdigest() or binding.get("included_records") != included
            or binding.get("included_windows") != expected_windows
            or sorted(binding.get("excluded_records", [])) != excluded):
        raise ContractError("COUNT_WINDOW_IDENTITY_MISMATCH", "TIFF bytes or count-contributing records differ from the reduction binding.", source=str(source_path))
    return {"status": "verified", "source_sha256": sha.hexdigest(), "included_records": included,
            "excluded_records": excluded, "included_windows": expected_windows}
