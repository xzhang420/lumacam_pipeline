"""Versioned reference-minute dose arithmetic and portable evidence checks.

Monitor units remain those declared by the caller. A reference minute is a
software count scale, not a claim of calibrated physical fluence.
"""
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .time_contract import ContractError

DOSE_CONTRACT = "own-dose-reference-minute-v1"
FIELD = "dose_normalization"
UNIT = "counts per reference-minute dose"


def active(config):
    correction = config.get("corrections", {})
    return (config.get("workflow", {}).get("scientific_policy") == "v3"
            and correction.get("enabled", True) and correction.get("beam_enabled") is not False
            and bool(correction.get("beamhistory_path")))


def positive(value, label):
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = math.nan
    if not math.isfinite(number) or number <= 0:
        raise ContractError("DOSE_CONTRACT_INVALID", f"{label} must be positive and finite; rebuild under a new Preparation name.")
    return number


def close(left, right):
    """Compare recorded scales relatively; arbitrary monitor units have no floor.

    Exact zero (weights or explicit invalid-dose states) is handled separately
    from positive scales, including subnormal positive floating-point values.
    """
    try:
        left, right = float(left), float(right)
        return math.isfinite(left) and math.isfinite(right) and math.isclose(left, right, rel_tol=1e-10, abs_tol=0.0)
    except (TypeError, ValueError):
        return False


def factor(dose, target):
    target = positive(target, "Reference-minute dose")
    value = float(dose) / target
    return value if math.isfinite(value) and value > 0 else math.nan


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def frame_records(rows, target, *, allow_missing=False):
    """Capture exact selected source/window identities; no nominal is invented."""
    records = []
    for row in rows:
        path = str(Path(row["source_path"]).resolve())
        read_path=str(Path(row.get('source_read_path',row['source_path'])).absolute())
        observed=Path(read_path).is_file()
        if not observed and not allow_missing:
            raise ContractError('DOSE_REFERENCE_SOURCE_MISSING',
                f'Selected reference payload is missing: {read_path}. Restore its verified source or explicitly select a new reference/preparation; partial permission cannot invent its observed identity.')
        metrics = row.get("beam_metrics", row)
        dose = metrics.get("total_beam_integral")
        duration = metrics.get("total_effective_exposure_s")
        windows = row.get("windows", row.get("exposure_windows", []))
        gap_audit = metrics.get('beam_gap_audit') or row.get('beam_provenance',{}).get('gap_audit')
        disrupted = (gap_audit or {}).get('action') == 'beam_disruption'
        applied_factor = math.nan if disrupted else factor(dose, target)
        records.append({"source_path": path, "source_sha256": sha256(read_path) if observed else None,
            "payload_status":"observed" if observed else "missing",
            "expected_source_sha256":(row.get('count_window_identity') or {}).get('expected_source_sha256'),
            "source_validity_path":str(Path(read_path+'.validity.npz').resolve()),
            "count_window_binding_path":str(Path(read_path+'.count_windows.json').resolve()),
            "source_validity_sha256":sha256(read_path+'.validity.npz') if Path(read_path+'.validity.npz').is_file() else None,
            "count_window_binding_sha256":sha256(read_path+'.count_windows.json') if Path(read_path+'.count_windows.json').is_file() else None,
            "total_beam_integral": dose, "included_effective_exposure_s": duration,
            "nominal_effective_exposure_s": row.get("nominal_effective_exposure_s"),
            "nominal_exposure_source": row.get("nominal_exposure_source", "unknown_acquisition_nominal_origin"),
            "factor": applied_factor if math.isfinite(applied_factor) else None,
            "factor_semantics":"planned_own_dose" if not observed else "source_own_dose",
            "beam_source_sha256":sorted((row.get('beam_provenance',metrics.get('beam_provenance',{})).get('source_sha256') or {}).values()),
            "status": "beam_disruption" if disrupted else "valid_dose" if math.isfinite(applied_factor) else "invalid_dose",
            **({'beam_gap_audit':gap_audit} if gap_audit else {}),
            "timing_classes": sorted({str(w.get("timing_quality", w.get("timing_source", "unknown"))) for w in windows}),
            "windows": [{key: (value.isoformat() if hasattr(value, "isoformat") else value)
                         for key, value in w.items() if key in
                         {"start", "end", "start_unix_ns", "end_unix_ns", "duration_s", "file_name", "timing_source", "timing_quality"}}
                        for w in windows],
            "count_window_identity": row.get("count_window_identity")})
    return records


def basis(target, reference_rows=None):
    target = positive(target, "Reference-minute dose")
    frames=frame_records(reference_rows,target) if reference_rows is not None else []
    result = {"schema": "lumacam-dose-normalization", "schema_version": 1,
            "algorithm": DOSE_CONTRACT, "target_duration_s": 60.0,
            "target_dose": target, "reference_beam_integral_per_minute": target,
            "dose_unit": "declared monitor units times seconds", "factor_definition": "D_i/D0",
            "reference_aggregation": "equal_arithmetic_mean_after_individual_dose_normalization",
            "reference_scale_source": "selected_reference_images" if reference_rows is not None else "explicit_reference_minute",
            "reference_frames": frames,
            "timing_summary":timing_summary(frames,scope='reference_scale'),
            "reference_frame_count":len(reference_rows) if reference_rows is not None else 0,
            "reference_weights": ([{"source_path":str(Path(r['source_path']).resolve()), "weight":1/len(reference_rows)}
                for r in reference_rows] if reference_rows else [])}
    if any(r.get('beam_gap_audit') for r in frames):
        audit = next(r['beam_gap_audit'] for r in frames if r.get('beam_gap_audit'))
        result['beam_gap_contract'] = {key:audit[key] for key in ('policy','normal_max_interval_seconds','hold_limit_seconds')}
        result['reference_dose_estimated'] = any(r['beam_gap_audit'].get('estimated_dose', False) for r in frames)
    return result


def _validate_frames(records, target, *, allow_invalid_dose=False, allow_missing_payload=False, beam_gap_contract=None):
    from .beam_contract import canonical_windows, validate_bounded_audit
    if not isinstance(records, list) or not records:
        raise ContractError("DOSE_CONTRACT_INVALID", "Dose evidence needs its selected source frames; rebuild under a new Preparation name.")
    identities, unavailable = set(), []
    for row in records:
        if not isinstance(row, dict):
            raise ContractError("DOSE_CONTRACT_INVALID", "Malformed dose frame evidence.")
        source, digest = row.get("source_path"), row.get("source_sha256")
        if not isinstance(source, str) or not source or source in identities:
            raise ContractError("DOSE_CONTRACT_INVALID", "Dose frame sources must be unique and identified.")
        identities.add(source)
        missing_payload=(allow_missing_payload and digest is None and row.get('payload_status')=='missing' and not Path(source).is_file())
        if not missing_payload and (not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest)):
            raise ContractError("DOSE_CONTRACT_INVALID", "Dose frame source SHA-256 is missing or malformed.")
        dose = row.get("total_beam_integral")
        audit = row.get('beam_gap_audit') or {}
        if beam_gap_contract and beam_gap_contract.get('policy') == 'bounded_hold' and not audit:
            raise ContractError('DOSE_CONTRACT_INVALID', 'Active bounded policy requires every frame audit.')
        if audit:
            validate_bounded_audit(audit, row.get('windows', []), dose=dose, expected=beam_gap_contract)
        disruption = (allow_invalid_dose and dose is None and row.get('status') == 'beam_disruption'
            and row.get('factor') is None and audit.get('policy') == 'bounded_hold'
            and audit.get('action') == 'beam_disruption' and bool(audit.get('intervals')))
        invalid_dose = disruption or (allow_invalid_dose and dose == 0 and row.get("status") == "invalid_dose" and row.get("factor") is None)
        if not invalid_dose:
            dose = positive(dose, "Recorded source dose")
        duration = positive(row.get("included_effective_exposure_s"), "Recorded included duration")
        if not invalid_dose:
            recorded_factor=positive(row.get("factor"), "Recorded source factor")
            if not close(recorded_factor, dose / target):
                raise ContractError("DOSE_CONTRACT_INVALID", "Recorded dose factor disagrees with D_i/D0.")
        windows = canonical_windows(row.get("windows", []))
        if not windows or not close(sum(w["duration_s"] for w in windows), duration):
            raise ContractError("DOSE_CONTRACT_INVALID", "Recorded windows do not support the included duration.")
        if not isinstance(row.get("timing_classes"), list) or not row["timing_classes"]:
            raise ContractError("DOSE_CONTRACT_INVALID", "Dose frame timing class is missing.")
        path = Path(source)
        if path.is_file():
            if sha256(path) != digest:
                raise ContractError("DOSE_SOURCE_CHANGED", "Available source bytes differ from prepared dose evidence; rebuild under a new Preparation name.")
            for suffix,key in (('.validity.npz','source_validity_sha256'),('.count_windows.json','count_window_binding_sha256')):
                companion=Path(row.get('source_validity_path' if suffix=='.validity.npz' else 'count_window_binding_path',source+suffix))
                if (sha256(companion) if companion.is_file() else None) != row.get(key):
                    raise ContractError("DOSE_SOURCE_CHANGED", "Available source support/count binding changed; rebuild under a new Preparation name.")
        else:
            unavailable.append(source)
    return unavailable


def validate_basis(contract):
    if not isinstance(contract, dict):
        raise ContractError("DOSE_CONTRACT_REQUIRED", "Rebuild this input with own-dose normalization under a new Preparation name.")
    expected = basis(contract.get("target_dose"))
    for key in ("schema", "schema_version", "algorithm", "target_duration_s", "factor_definition", "reference_aggregation", "dose_unit"):
        if contract.get(key) != expected[key]:
            raise ContractError("DOSE_CONTRACT_INVALID", "Unknown or inconsistent normalization contract; rebuild under a new Preparation name.")
    target = positive(contract["target_dose"], "Reference-minute dose")
    if not close(contract.get("reference_beam_integral_per_minute"), target):
        raise ContractError("DOSE_CONTRACT_INVALID", "Conflicting reference-minute dose fields.")
    source = contract.get("reference_scale_source")
    frames = contract.get("reference_frames")
    if not isinstance(frames,list) or contract.get('reference_frame_count') != len(frames):
        raise ContractError("DOSE_CONTRACT_INVALID", "Reference scale frame count is inconsistent.")
    unavailable = []
    if source == "selected_reference_images":
        if any(r.get("beam_gap_audit") for r in frames) and not contract.get("beam_gap_contract"):
            raise ContractError("DOSE_CONTRACT_INVALID", "Bounded reference evidence requires its beam recipe binding.")
        unavailable = _validate_frames(frames, target, beam_gap_contract=contract.get("beam_gap_contract"))
        computed = 60 * math.fsum(r["total_beam_integral"] for r in frames) / math.fsum(r["included_effective_exposure_s"] for r in frames)
        if not close(computed, target):
            raise ContractError("DOSE_CONTRACT_INVALID", "Reference frames do not support the recorded reference-minute dose.")
        weights = contract.get("reference_weights")
        if not isinstance(weights,list) or len(weights)!=len(frames):
            raise ContractError("DOSE_CONTRACT_INVALID", "Reference weights are missing.")
        nonzero=[r.get('weight') for r in weights if isinstance(r,dict) and r.get('weight') != 0]
        if not nonzero:
            raise ContractError("DOSE_CONTRACT_INVALID", "Reference has no successful mean contributor.")
        for row,frame in zip(weights,frames):
            if not isinstance(row,dict) or row.get('source_path')!=frame['source_path'] or not (row.get('weight') == 0 or close(row.get('weight'),1/len(nonzero))):
                raise ContractError("DOSE_CONTRACT_INVALID", "Reference weights are not an equal arithmetic mean.")
    elif source != "explicit_reference_minute" or frames != []:
        raise ContractError("DOSE_CONTRACT_INVALID", "Unknown reference scale provenance.")
    if any(r.get('beam_gap_audit') for r in frames):
        estimated = any(r['beam_gap_audit'].get('estimated_dose', False) for r in frames)
        if contract.get('reference_dose_estimated') is not estimated:
            raise ContractError('DOSE_CONTRACT_INVALID', 'Reference dose estimation provenance is inconsistent.')
    return unavailable


def validate_metadata(metadata, *, verified):
    contract = metadata.get(FIELD)
    if not verified or metadata.get("beam_correction_applied") is not True:
        raise ContractError("DOSE_CONTRACT_REQUIRED", "A verified byte-bound own-dose prepared input is required; rebuild under a new Preparation name. Config declarations/free text cannot establish this transform.")
    unavailable = validate_basis(contract)
    target = contract["target_dose"]
    frames = metadata.get("dose_input_records")
    if metadata.get("role") in {"reference","background"} and any((r.get("beam_gap_audit") or {}).get("action")=="beam_disruption" for r in (frames or [])):
        raise ContractError("BEAM_REFERENCE_DISRUPTION", "A prepared reference/background cannot contain a selected beam-disrupted source.")
    if any(r.get("beam_gap_audit") for r in (frames or [])) and not metadata.get("beam_gap_contract"):
        raise ContractError("DOSE_CONTRACT_INVALID", "Bounded evidence requires its active beam recipe binding.")
    incomplete=(metadata.get('source_inventory',{}).get('status')=='incomplete' or metadata.get('upstream_inventory',{}).get('status')=='incomplete')
    unavailable += _validate_frames(frames, target, allow_invalid_dose=metadata.get("role") != "reference",
        allow_missing_payload=metadata.get('role')!='reference' and incomplete,
        beam_gap_contract=metadata.get('beam_gap_contract'))
    if metadata.get("dose_input_frame_count") != len(frames):
        raise ContractError("DOSE_CONTRACT_INVALID", "Dose frame count is inconsistent.")
    if not close(metadata.get("reference_beam_integral_per_minute"), target):
        raise ContractError("DOSE_CONTRACT_INVALID", "Prepared input and executed target dose disagree.")
    if metadata.get("role") == "reference":
        weights = metadata.get("reference_weights")
        if not isinstance(weights, list) or len(weights) != len(frames):
            raise ContractError("DOSE_CONTRACT_INVALID", "Reference weights do not match selected reference frames.")
        inventory = metadata.get("source_inventory", {})
        selected = inventory.get("selected_sources", [])
        successful = inventory.get("successful_sources", [])
        if selected != [r["source_path"] for r in frames] or not successful or len(set(successful)) != len(successful) or not set(successful).issubset(set(selected)):
            raise ContractError("DOSE_CONTRACT_INVALID", "Reference inventory does not match dose evidence.")
        for weight, frame in zip(weights, frames):
            expected = 1 / len(successful) if frame["source_path"] in successful else 0
            if not isinstance(weight, dict) or weight.get("source_path") != frame["source_path"] or not close(weight.get("weight"), expected):
                raise ContractError("DOSE_CONTRACT_INVALID", "Reference mean weights must be equal over successful payloads.")
        if contract.get("reference_scale_source") != "selected_reference_images" or contract["reference_frames"] != frames:
            raise ContractError("DOSE_CONTRACT_INVALID", "Reference scale evidence differs from prepared reference frame evidence.")
        if weights != contract.get("reference_weights"):
            raise ContractError("DOSE_CONTRACT_INVALID", "Executed and prepared reference weights differ.")
    return sorted(set(unavailable))


def evidence(rows, contract, *, successful=None, reference=False):
    frames = frame_records(rows, contract["target_dose"],allow_missing=not reference)
    result = {FIELD: contract, "dose_input_records": frames, "dose_input_frame_count": len(frames),
              'timing_summary':timing_summary(frames+contract.get('reference_frames',[]),scope='inputs_and_reference')}
    audits = [r['beam_gap_audit'] for r in frames if r.get('beam_gap_audit')]
    if audits:
        result['beam_gap_contract'] = {key: audits[0][key] for key in ('policy','normal_max_interval_seconds','hold_limit_seconds')}
        result['reference_dose_estimated'] = contract.get('reference_dose_estimated', False)
        result['beam_gap_summary'] = {action: [{'source_path':row['source_path'],
            'exposure_windows':row['windows'], 'total_gap_seconds':row['beam_gap_audit']['total_gap_seconds'],
            'longest_gap_seconds':row['beam_gap_audit']['longest_gap_seconds']}
            for row in frames if row.get('beam_gap_audit',{}).get('action') == action]
            for action in ('held','beam_disruption')}
    if reference:
        successful = [str(Path(path).resolve()) for path in successful] if successful is not None else [r["source_path"] for r in frames]
        result["reference_weights"] = [{"source_path": r["source_path"],
            "weight": 1 / len(successful) if r["source_path"] in successful else 0} for r in frames]
    return result


def timing_summary(records, *, scope):
    classes=sorted({str(value) for row in records for value in row.get('timing_classes',['unknown'])})
    return {'scope':scope,'classes':classes,'mixed_classes':len(classes)>1,
        'has_estimated':'estimated' in classes,'has_run_envelope':'run_envelope' in classes,
        'has_unknown':any(value in {'unknown','None',''} for value in classes),
        'conditional_on_recorded_windows':True}


def timing_notice(summary):
    labels=summary.get('classes',[])
    if summary.get('has_estimated') or summary.get('has_run_envelope') or summary.get('has_unknown') or summary.get('mixed_classes'):
        return ' Timing limitation: '+', '.join(labels)+'; dose normalization is conditional on these recorded windows, which may include estimated timing or run overhead.'
    return ''


def compatible(left, right):
    validate_basis(left); validate_basis(right)
    if not close(left["target_dose"], right["target_dose"]):
        raise ContractError("DOSE_BASIS_MISMATCH", "Reference-minute dose differs; rebuild under a new Preparation name.")


def advertises_new_input(path, declaration=None):
    sidecar = Path(str(path) + ".normalization.json")
    metadata={}
    if sidecar.is_file():
        try:metadata=json.loads(sidecar.read_text())
        except (OSError,ValueError):pass  # Prepared readers own malformed-sidecar errors.
    return ((isinstance(metadata,dict) and FIELD in metadata)
        or (isinstance(declaration,dict) and FIELD in declaration) or FIELD in inline_image_basis(path))


def reject_new_input(path, declaration=None):
    if advertises_new_input(path,declaration):
        raise ContractError("DOSE_CONSUMER_INCOMPATIBLE", "This prepared input uses the new reference-minute dose contract. Use v3 with beam correction enabled; legacy/beam-disabled correction cannot reuse it.")


def image_basis(path):
    path = Path(path)
    if path.suffix.lower() not in {".tif", ".tiff"}:
        return {}
    sidecar = Path(str(path) + ".normalization.json")
    if sidecar.is_file():
        value = json.loads(sidecar.read_text())
        if FIELD in value:
            if value.get("image_sha256") != sha256(path):
                raise ContractError("DOSE_CONTRACT_INVALID", "Image bytes differ from dose sidecar.")
            return value
    return inline_image_basis(path)


def inline_image_basis(path):
    """Inspect advertised TIFF metadata; payload failures belong to inventory.

    Sidecar validation happens separately. An old sidecar/declaration must not
    conceal a newer inline contract. Corrupt payloads without advertised evidence
    are left to the existing selected-source failure/partial-publication policy.
    """
    import tifffile
    path=Path(path)
    if path.suffix.lower() not in {'.tif','.tiff'}:
        return {}
    try:
        with tifffile.TiffFile(path) as tif:
            description = tif.pages[0].description
    except (OSError, ValueError, tifffile.TiffFileError):
        return {}  # Inventory readers retain responsibility for unreadable payloads.
    try:
        value = json.loads(description or "{}")
    except (ValueError, TypeError):
        return {}
    if not isinstance(value,dict):
        return {}
    if FIELD in value:
        return value
    recorded=value.get('normalization_basis',{})
    return recorded if isinstance(recorded,dict) else {}


def check_count_bases(bases):
    bases = list(bases)
    new = [item for item in bases if FIELD in item]
    checked = set()
    for item in new:
        identity=execution_id(item[FIELD])
        if identity not in checked:
            validate_basis(item[FIELD])
            checked.add(identity)
    if not any(item.get("quantity_kind") in {"normalized_counts", "reconstructed_counts"} for item in new):
        return
    if len(new) != len(bases):
        raise ContractError("DOSE_AGGREGATION_MISMATCH", "Count-like images mix new reference-minute and old/unidentified bases; select compatible inputs.")
    for item in new[1:]:
        if not close(new[0][FIELD]['target_dose'], item[FIELD]['target_dose']):
            raise ContractError("DOSE_BASIS_MISMATCH", "Reference-minute dose differs; select compatible count-like inputs.")
        if (item.get("quantity_kind"), item.get("unit")) != (new[0].get("quantity_kind"), new[0].get("unit")):
            raise ContractError("DOSE_AGGREGATION_MISMATCH", "Count-like quantities/units differ.")


def check_images(paths):
    values = [image_basis(path) for path in paths]
    check_count_bases(values)
    return next((value for value in values if FIELD in value), {})


def image_metadata(value):
    """Keep the executed scale on each frame, without repeating sample-series rows."""
    return {key:value[key] for key in (FIELD,"quantity_kind","unit","reference_identity",
            "reference_clipping","reference_thickness_um",'timing_summary',
            'beam_gap_contract','reference_dose_estimated') if key in value}


def array_identity(value):
    array=np.ascontiguousarray(value)
    return {'shape':list(array.shape),'dtype':str(array.dtype),'sha256':hashlib.sha256(array.tobytes()).hexdigest()}


def protect_artifacts(paths, receipt, identity):
    paths=[Path(path) for path in paths];receipt=Path(receipt)
    if not receipt.exists() and not any(path.exists() for path in paths):
        return False
    try:
        saved=json.loads(receipt.read_text())
        if (saved.get('contract')==DOSE_CONTRACT and saved.get('execution_id')==identity
                and saved.get('status') in {'complete','incomplete'}
                and all(path.is_file() and saved.get('artifacts',{}).get(path.name)==sha256(path) for path in paths)):
            return True
    except (OSError,ValueError):pass
    raise ContractError('DOSE_OUTPUT_CONFLICT','Existing generated scientific artifacts have a different or unproved execution. Choose a new Analysis name; existing files are preserved.')


def write_artifact_receipt(paths,receipt,identity,status):
    Path(receipt).write_text(json.dumps({'contract':DOSE_CONTRACT,'execution_id':identity,'status':status,
        'artifacts':{Path(path).name:sha256(path) for path in paths}},sort_keys=True)+'\n')


def guard_temporal_sum(method, *, normalization_basis=None, paths=(), result_directory=None):
    """A sum needs a new exposure contract; do not stamp it with the input D0."""
    if str(method).lower() != 'sum':
        return
    recorded=normalization_basis or {}
    if FIELD not in recorded:
        recorded=check_images([path for path in paths if Path(path).is_file()])
    if FIELD not in recorded and result_directory is not None:
        manifest=Path(result_directory)/'processing/processed_dataset.json'
        if manifest.is_file():
            recorded=json.loads(manifest.read_text()).get('normalization_basis') or {}
    if FIELD in recorded:
        validate_basis(recorded[FIELD])
        raise ContractError('DOSE_TEMPORAL_SUM_UNSUPPORTED',
            'Temporal sum would change the reference-minute count basis. Choose mean or median; a derived summed-exposure contract is not implemented.')


def execution_id(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def scientific_execution_id(payload):
    """Bind scientific content/settings without binding a storage root.

    Full source paths remain in retained evidence. For execution comparison,
    source bytes, window identities, ordered inventories and weights identify
    the input; paths are only display names. This permits a verified completed
    result to move with its proposal without authorizing changed input bytes.
    """
    path_fields={'source_path','source_read_path','source_identity','source_validity_path',
        'count_window_binding_path','path','source','expected_output','output_path'}
    path_lists={'selected_sources','successful_sources','loaded_sources','selected_sample_sources'}
    def content(value,key=None):
        if isinstance(value,dict):
            return {k:content(v,k) for k,v in value.items() if not (key=='failed_source' and k=='reason')}
        if isinstance(value,(list,tuple)):
            return [content(v,'source_path' if key in path_lists else 'failed_source' if key=='failed_sources' else None) for v in value]
        if key in path_fields and isinstance(value,(str,Path)):return Path(value).name
        return value
    return execution_id(content(payload))


def protect_directory(directory, identity=None):
    """Fail closed on existing unknown/different scientific outputs."""
    directory = Path(directory)
    if not directory.exists():
        return
    receipt = directory / "dose_execution.json"
    if identity and receipt.is_file():
        try:
            saved = json.loads(receipt.read_text())
            if saved.get("contract") == DOSE_CONTRACT and saved.get("execution_id") == identity:
                return
        except (ValueError, OSError):
            pass
    files = [p for p in directory.rglob("*") if p.is_file() and p.suffix.lower() not in {".log", ".txt"}]
    if files:
        raise ContractError("DOSE_OUTPUT_CONFLICT", "Existing scientific outputs have an old, different or unknown normalization contract. Choose a new Analysis name; existing files are preserved.")


def has_current_receipt(directory):
    try:
        return json.loads((Path(directory)/'dose_execution.json').read_text()).get('contract') == DOSE_CONTRACT
    except (OSError,ValueError):
        return False


def write_receipt(directory, identity):
    path = Path(directory) / "dose_execution.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"contract": DOSE_CONTRACT, "execution_id": identity}, sort_keys=True) + "\n")
