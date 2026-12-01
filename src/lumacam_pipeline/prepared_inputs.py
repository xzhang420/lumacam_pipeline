"""Prepared OB files are correction inputs, not source stacks to process again."""
import json
import hashlib
import math
import os
from pathlib import Path
import tempfile

import numpy as np
import tifffile

from .products import is_all_runs_sum
from .beam_warnings import beam_operation
from .time_contract import ContractError
from .beam_contract import validate_nominal_exposures, validate_count_window_identity, integrate_windows
from . import dose_normalization as dose_contract


def is_v3(config):
    return config.get("workflow", {}).get("scientific_policy") == "v3"


def correction_contract_options(config):
    timing = config.get("timing", {})
    corrections = config.get("corrections", {})
    options = {"beam_timezone": timing.get("beam_timezone") or None,
            "acquisition_timezone": timing.get("acquisition_timezone") or None,
            "beam_max_interval_seconds": timing.get("beam_max_interval_seconds"),
            "beam_gap_policy": timing.get("beam_gap_policy", "strict"),
            "beam_folds": timing.get("beam_folds"), "acquisition_folds": timing.get("acquisition_folds"),
            "count_window_attestation": timing.get("count_window_attestation")
                or corrections.get("count_window_attestation") or config.get("shared_setup", {}).get("count_window_attestation") or None}
    if options['beam_gap_policy'] == 'bounded_hold':
        options['beam_gap_hold_seconds'] = timing.get('beam_gap_hold_seconds')
    return options


def _validate_active_gap_recipe(metadata, options):
    """A prepared input may not smuggle a different active beam-gap decision."""
    expected = {'policy': options.get('beam_gap_policy', 'strict'),
                'normal_max_interval_seconds': options.get('beam_max_interval_seconds'),
                'hold_limit_seconds': options.get('beam_gap_hold_seconds')}
    recorded = metadata.get('beam_gap_contract')
    if expected['policy'] == 'bounded_hold' or recorded:
        if recorded != expected:
            raise ContractError('DOSE_CONTRACT_INVALID', 'Prepared bounded beam policy/limits differ from the active recipe; use a new compatible preparation.')
        from .beam_contract import validate_bounded_audit
        rows = list(metadata.get('dose_input_records', []))
        rows += list((metadata.get(dose_contract.FIELD) or {}).get('reference_frames', []))
        for row in rows:
            validate_bounded_audit(row.get('beam_gap_audit') or {}, row.get('windows', []),
                                  dose=row.get('total_beam_integral'), expected=expected)


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_prepared_normalization(path, metadata):
    """Write an adjacent portable binding; no acquisition source is changed."""
    path = Path(path)
    payload = {**metadata, "schema": "lumacam-prepared-normalization", "schema_version": 1,
               "image_sha256": _sha256(path),
               "validity_sha256":_sha256(str(path)+".validity.npz") if Path(str(path)+".validity.npz").is_file() else None}
    target = Path(str(path) + ".normalization.json")
    fd, temporary = tempfile.mkstemp(prefix=target.name + ".", dir=target.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.flush(); os.fsync(handle.fileno())
        os.replace(temporary, target)
    finally:
        if os.path.exists(temporary): os.unlink(temporary)
    return payload


def prepared_normalization(path, *, role, declaration=None, beam_enabled=None):
    """Validate a prepared input's exact bytes or explicit legacy declaration."""
    path = Path(path)
    inline_basis = dose_contract.inline_image_basis(path)
    inline_new_contract = dose_contract.FIELD in inline_basis
    if beam_enabled is False and inline_new_contract:
        dose_contract.reject_new_input(path, declaration)
    sidecar = Path(str(path) + ".normalization.json")
    if sidecar.is_file():
        try:
            metadata = json.loads(sidecar.read_text(encoding="utf-8"))
        except (ValueError, OSError) as exc:
            raise ContractError("PREPARED_NORMALIZATION_INVALID", f"Cannot read {sidecar}.") from exc
        if (metadata.get("schema") != "lumacam-prepared-normalization" or metadata.get("schema_version") != 1
                or metadata.get("image_sha256") != _sha256(path)):
            raise ContractError("PREPARED_NORMALIZATION_INVALID", f"Prepared normalization does not bind the current image: {path}.")
        status = "verified"
    elif declaration:
        metadata = dict(declaration)
        status = "legacy_declared"
    else:
        if beam_enabled:
            raise ContractError("DOSE_CONTRACT_REQUIRED", "Rebuild a verified own-dose input under a new Preparation name; config declarations cannot establish the transform.")
        raise ContractError("PREPARED_NORMALIZATION_REQUIRED", f"Declare quantity, nominal target exposure and normalization for prepared {role}: {path}.")
    if beam_enabled and (status != "verified" or dose_contract.FIELD not in metadata):
        raise ContractError("DOSE_CONTRACT_REQUIRED", "Rebuild a verified own-dose input under a new Preparation name; config declarations/free text cannot establish the transform.")
    if inline_new_contract and dose_contract.FIELD not in metadata:
        raise ContractError("DOSE_CONTRACT_REQUIRED", "This TIFF advertises own-dose normalization. Its new contract requires a verified matching sidecar; a legacy sidecar/declaration cannot hide it. Rebuild under a new Preparation name.")
    validity_path=Path(str(path)+".validity.npz")
    validity_sha=_sha256(validity_path) if validity_path.is_file() else None
    if status=="verified" and metadata.get("validity_sha256")!=validity_sha:
        raise ContractError("PREPARED_NORMALIZATION_INVALID","Prepared validity bytes changed or are missing.")
    if validity_path.is_file():
        shape=tifffile.imread(path).shape
        with np.load(validity_path,allow_pickle=False) as states:
            if any(key not in states or states[key].shape!=shape or states[key].dtype!=np.dtype(bool)
                   for key in ("valid","imputed","masked_out")):
                raise ContractError("PREPARED_NORMALIZATION_INVALID","Prepared pixel masks must be boolean arrays matching the image shape.")
    if metadata.get("role", role) != role:
        raise ContractError("PREPARED_NORMALIZATION_INVALID", f"Prepared input role differs from {role}.")
    kind = metadata.get("quantity_kind")
    if kind not in {"reconstructed_counts", "normalized_counts", "reference_ratio", "calibrated_thickness", "generic_signal", "unknown"} or kind == "unknown":
        raise ContractError("PREPARED_QUANTITY_REQUIRED", "Declare the prepared input quantity kind.")
    if role == "reference" and kind not in {"reconstructed_counts", "normalized_counts"}:
        raise ContractError("PREPARED_QUANTITY_INCOMPATIBLE", "A direct-intensity reference must be a count-like denominator.")
    nominal = metadata.get("nominal_effective_exposure_s", metadata.get("nominal_exposure_seconds"))
    if nominal is not None:
        metadata["nominal_effective_exposure_s"] = nominal
    archived_sources = []
    if dose_contract.FIELD in metadata:
        archived_sources = dose_contract.validate_metadata(metadata, verified=status == "verified")
        if inline_new_contract:
            dose_contract.compatible(metadata[dose_contract.FIELD],inline_basis[dose_contract.FIELD])
    else:
        validate_nominal_exposures([metadata])
    from .ob_footprint_io import FOOTPRINT_MASKS, has_footprint, read_artifact
    binding = metadata.get("ob_footprint")
    if role == "reference" and (binding or has_footprint(path)):
        if status != "verified" or not binding or not validity_path.is_file():
            raise ContractError("PREPARED_OB_FOOTPRINT_INVALID", "A prepared footprint reference requires verified normalization and validity masks.")
        _, maps = read_artifact(path, expected=binding)
        with np.load(validity_path, allow_pickle=False) as states:
            if (any(key not in states or not np.array_equal(states[key], maps[key]) for key in FOOTPRINT_MASKS)
                    or not np.array_equal(states["valid"], maps["ob_measured"] | maps["ob_extrapolated"])
                    or not np.array_equal(states["masked_out"], ~maps["ob_target"])
                    or not np.array_equal(states["imputed"], maps["ob_reference_imputed"])):
                raise ContractError("PREPARED_OB_FOOTPRINT_INVALID", "Prepared reference validity and footprint maps disagree.")
    if role == "background" and binding:
        from .pixel_states import read_pixel_states

        if status != "verified" or not validity_path.is_file():
            raise ContractError("PREPARED_OB_FOOTPRINT_INVALID", "Footprint BG requires verified per-pixel support.")
        states = read_pixel_states(path, tifffile.imread(path))
        with tifffile.TiffFile(path) as handle:
            marker = json.loads(handle.pages[0].description or "{}").get("ob_footprint") or {}
        if "ob_target" not in states or marker.get("identity") != binding.get("identity"):
            raise ContractError("PREPARED_OB_FOOTPRINT_INVALID", "Footprint BG is not bound to the advertised reference.")
    completeness=metadata.get("source_inventory",{}).get("status",metadata.get("completeness","complete"))
    return {**metadata, "status": status, "completeness":completeness,"image_sha256": _sha256(path),
            "validity_sha256":validity_sha,"path": str(path),
            "archived_dose_sources": archived_sources}


def validate_prepared_beam_basis(metadata, *, beam_enabled, normalization_compatibility=None, role="reference"):
    """Require a compatible prepared count basis when every new factor is one.

    A compatibility declaration attests that the input sample counts already
    share the prepared basis; it does not rescale or alter either input.
    """
    if beam_enabled:
        dose_contract.validate_metadata(metadata, verified=metadata.get("status") == "verified")
        return {"beam_correction_applied": True, "status": "verified_own_dose"}
    if dose_contract.FIELD in metadata:
        raise ContractError("DOSE_CONSUMER_INCOMPATIBLE", "A reference-minute prepared input requires v3 beam correction. Use a compatible pre-contract input for beam-disabled correction.")
    normalized=metadata.get("quantity_kind")=="normalized_counts"
    applied=metadata.get("beam_correction_applied")
    if applied is None:
        applied=normalized or (role=="background" and metadata.get("reference_beam_integral_per_minute") is not None)
    needs_declaration=not beam_enabled and (bool(applied) or normalized)
    if needs_declaration and not str(normalization_compatibility or "").strip():
        raise ContractError("REFERENCE_BEAM_BASIS_CONFLICT",
            f"Beam-disabled samples use f=1, but the prepared {role} records beam-normalized counts. "
            "Use an unnormalized compatible input or explicitly declare normalization_compatibility for counts already sharing that basis.")
    return {"beam_correction_applied":bool(beam_enabled),"prepared_beam_normalized":bool(applied or normalized),
            "status":"declared_compatible" if needs_declaration else "compatible",
            "normalization_compatibility":normalization_compatibility if needs_declaration else None}


def reference_clipping_contract(corrections):
    """Canonical effective operation; inactive retained settings have no effect."""
    operator = ("trusted_measured_floor_to_circular_roi_percentile" if corrections.get("ob_footprint_recipe")
                else "full_image_floor_to_circular_roi_percentile")
    operation={"operator":operator,"enabled":bool(corrections.get("clip_reference",False))}
    if not operation["enabled"]:
        return operation
    roi=corrections.get("reference_clip_roi") or {}
    try:
        selected={key:float(roi[key]) for key in ("x0","y0","r0")}
        percentile=float(corrections.get("reference_clip_percentile",5))
    except (KeyError,TypeError,ValueError) as exc:
        raise ContractError("REFERENCE_CLIP_INVALID","Reference clipping requires a declared circular ROI and percentile.") from exc
    if not all(math.isfinite(value) for value in selected.values()) or selected["r0"]<=0 or not math.isfinite(percentile) or not 0<=percentile<=100:
        raise ContractError("REFERENCE_CLIP_INVALID","Reference clipping requires finite ROI coordinates, positive radius and percentile in [0,100].")
    return {**operation,"roi":selected,"percentile":percentile}


def effective_prepared_reference_identity(metadata, clipping):
    """Bind use of an immutable prepared image to its active extra floor."""
    base=metadata.get("reference_identity") or metadata["image_sha256"]
    if metadata.get("ob_footprint") or not clipping["enabled"]:
        return base
    payload={"identity_contract":"effective-prepared-reference-clipping-v1","base_reference_identity":base,
        "image_sha256":metadata["image_sha256"],"validity_sha256":metadata.get("validity_sha256"),"reference_clipping":clipping}
    return hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def reference_preparation_identity(config, records):
    """Relocatable identity of the selected reference counts and preparation."""
    settings=config.get("corrections",{})
    payload={"reference_preparation_contract":"v3-reference-support-r1",
             "source_sha256":[{"image":_sha256(row["source_path"]),
                               "validity":_sha256(row["source_path"]+".validity.npz") if Path(row["source_path"]+".validity.npz").is_file() else None} for row in records],
             "normalization":[{"nominal_effective_exposure_s":row.get("nominal_effective_exposure_s"),
                               "beam_metrics":{key:row.get("beam_metrics",{}).get(key) for key in
                                   ("beam_integral_per_minute","total_effective_exposure_s")}} for row in records],
             "preparation":{key:settings.get(key,default) for key,default in
                 (("reference_bin_x",2),("reference_bin_y",2),("clip_reference",False),
                  ("reference_clip_roi",None),("reference_clip_percentile",5))}}
    if dose_contract.active(config):
        target = settings.get("reference_beam_integral_per_minute")
        if target is None:
            target = 60 * sum(r["beam_metrics"]["total_beam_integral"] for r in records) / sum(r["beam_metrics"]["total_effective_exposure_s"] for r in records)
        payload["dose_contract"] = dose_contract.basis(target, records)
        payload["count_bindings"] = [r.get("count_window_identity") for r in records]
    return hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(",",":"),default=str).encode()).hexdigest()


def _source_records(source, config, *, beam_path=None, file_filter=None, source_role='sample'):
    """Exact metadata-only records used by preflight and correction execution."""
    from . import backends
    module = backends.nci_data()
    options = correction_contract_options(config)
    corrections = config.get("corrections", {})
    if corrections.get("beam_enabled") is False or not corrections.get("enabled",True):
        beam_path=None
    if isinstance(source, (str, Path)) and Path(source).is_file():
        if corrections.get("ob_footprint_recipe") and is_all_runs_sum(source):
            raise ContractError("OB_FOOTPRINT_AGGREGATE_INPUT", "Select individual native OB acquisitions.")
        records = [{"source_path": str(Path(source).resolve()),
                    "nominal_effective_exposure_s": corrections.get("nominal_exposure_seconds"),
                    "windows": []}]
        if beam_path:
            raise ContractError("EXPOSURE_WINDOWS_REQUIRED", "A raw reference TIFF needs count-contributing windows for beam normalization.")
        validate_nominal_exposures(records)
        return records
    layout = module.resolve_nci_experiment(source, final_subfolder=str(corrections.get("reference_final_subfolder", "final")))
    bh = module.load_beamhistory(beam_path, scientific_policy="v3", source_timezone=options["beam_timezone"],
        dst_folds=config.get("timing",{}).get("beam_folds")) if beam_path else None
    records = []
    footprint_reference = source_role == "reference" and bool(corrections.get("ob_footprint_recipe"))
    for run in layout["runs"]:
        manifest = module.load_exposure_manifest(run.get("metadata_dir")) if footprint_reference else None
        paths = module._run_image_paths(run, file_filter=file_filter, include_missing=True)
        _, groups = module._exposure_groups_for_images(run, len(paths), int(corrections.get("n_tpx_per_image",30)),
            tpx_time=float(corrections.get("tpx_time",2)),scientific_policy="v3", acquisition_timezone=options["acquisition_timezone"],
            acquisition_folds=options["acquisition_folds"])
        for index, source_path in enumerate(paths):
            windows = groups[index] if index < len(groups) else []
            nominal = (module.exposure_group_provenance(windows)["nominal_effective_exposure_s"]
                       if windows else corrections.get("nominal_exposure_seconds"))
            record = {"source_path": str(Path(source_path).resolve()),'source_read_path':str(Path(source_path).absolute()), "nominal_effective_exposure_s":nominal, "windows": windows,
                      "nominal_exposure_source": windows[0].get("nominal_exposure_source", "unknown_acquisition_nominal_origin") if windows else "explicit_config"}
            if footprint_reference and run.get("metadata_dir"):
                group = Path(run["metadata_dir"]).resolve()
                if group.is_dir():
                    record["acquisition_group"] = str(group)
            if footprint_reference and windows and Path(str(source_path) + ".count_windows.json").is_file():
                record["count_window_identity"] = validate_count_window_identity(source_path, windows)
                if manifest and all(isinstance(manifest.get(key), str) and manifest[key].strip()
                                    for key in ("proposal", "experiment", "run")):
                    record["verified_manifest_run"] = [manifest[key] for key in ("proposal", "experiment", "run")]
            if bh is not None:
                if not windows:
                    raise ContractError("EXPOSURE_WINDOWS_REQUIRED", f"No timing metadata with count-contributing windows for {source_path}.")
                if "count_window_identity" not in record:
                    record["count_window_identity"] = module._planned_count_identity(source_path,windows,
                        legacy_attestation=options["count_window_attestation"],source_role=source_role)
                record["beam_metrics"] = integrate_windows(bh,windows,max_interval_seconds=options["beam_max_interval_seconds"],
                    gap_policy=options["beam_gap_policy"], gap_hold_seconds=options.get('beam_gap_hold_seconds'))
                module._bind_beam_gap_audit(record['beam_metrics'], source_path, windows,
                    record['count_window_identity'], module._corrected_output_filename(run['name'], source_path, len(paths)))
                if (source_role != 'sample' and
                        record['beam_metrics'].get('beam_gap_audit',{}).get('action') == 'beam_disruption'):
                    raise ContractError('BEAM_REFERENCE_DISRUPTION',
                        'A selected reference/background has an unsupported beam-history gap. '
                        'Restore its log or explicitly select valid preparation sources.', source=str(source_path))
            records.append(record)
    return records


@beam_operation
def validate_processing_correction_inputs(config, dataset, products):
    """Read-only scientific input contract shared by preflight and run.

    No inferred timing, directory mutation, config save, reference preparation or
    correction is performed. Returned records retain their source identity.
    """
    from .inspection import processing_layout
    from .background import shared_background_path
    corrections = config.get("corrections", {})
    options = correction_contract_options(config)
    beam_enabled = corrections.get("beam_enabled")
    active = corrections.get("enabled",True)
    beam = corrections.get("beamhistory_path") if active and beam_enabled is not False else None
    if active and beam_enabled is True and not beam:
        raise ContractError("BEAM_SOURCE_REQUIRED", "Beam correction is enabled; select its history.")
    reference_enabled = corrections.get("reference_enabled")
    reference = corrections.get("prepared_reference_path") if uses_prepared_ob(corrections) else corrections.get("reference_dir")
    reference = reference if active and reference_enabled is not False else None
    if active and reference_enabled is True and not reference:
        raise ContractError("REFERENCE_REQUIRED", "Reference correction is enabled; select its source or prepared file.")
    from .ob_footprint_io import plan_reference, recipe_inputs, validate_binding
    footprint_recipe = corrections.get("ob_footprint_recipe")
    if footprint_recipe and not reference:
        raise ContractError("OB_FOOTPRINT_REFERENCE_REQUIRED", "Selected footprint recipe requires an enabled raw or prepared OB reference.")
    if (footprint_recipe and config.get("images", {}).get("camera_hot_pixel_enabled", True)
            and config.get("images", {}).get("camera_hot_pixel_mask_path")):
        from .preflight import validate_camera_hot_pixel_scope

        camera = validate_camera_hot_pixel_scope(config, dataset=dataset, products=products)
        recipe, _ = recipe_inputs(footprint_recipe)
        defects = camera[0]
        if defects.shape != recipe.grid_shape or np.any(defects & ~recipe.exclusions):
            raise ContractError("OB_FOOTPRINT_DETECTOR_EXCLUSION_REQUIRED",
                                "Include the approved detector-wide bad pixels in the native footprint recipe exclusion mask.")
    sample = _source_records(processing_layout(dataset,products),config,beam_path=beam)
    clipping=reference_clipping_contract(corrections if reference else {})
    evidence = {"sample_records":sample,"reference_records":[],"background_records":[],"reference_clipping":clipping}
    beam_active = bool(beam)
    if beam_active and (corrections.get("normalization_compatibility") or config.get("shared_setup", {}).get("normalization_compatibility")):
        evidence["ignored_normalization_compatibility"] = True
    # Nominal target compatibility is required only for operations combining
    # separately acquired count bases; image-only passthrough needs no target.
    compared = list(sample) if reference else []
    if reference:
        if uses_prepared_ob(corrections):
            prepared = prepared_normalization(reference,role="reference",declaration=corrections.get("prepared_reference_metadata"),beam_enabled=bool(beam))
            if bool(footprint_recipe) != bool(prepared.get("ob_footprint")):
                raise ContractError("PREPARED_OB_FOOTPRINT_INVALID", "The active recipe and prepared reference must both declare the same footprint operation.")
            if footprint_recipe:
                validate_binding(reference, prepared["ob_footprint"], config)
            if beam:
                _validate_active_gap_recipe(prepared, options)
            evidence["prepared_reference"] = prepared
            evidence["prepared_reference_beam_basis"]=validate_prepared_beam_basis(prepared,beam_enabled=bool(beam),
                normalization_compatibility=corrections.get("normalization_compatibility") or config.get("shared_setup",{}).get("normalization_compatibility"))
            if prepared["completeness"]=="incomplete" and not corrections.get("allow_partial",False):
                raise ContractError("SOURCE_INVENTORY_INCOMPLETE","Prepared reference is incomplete; explicit partial permission is required.")
            reference_records = [prepared]
            explicit = corrections.get("reference_beam_integral_per_minute")
            recorded = prepared.get("reference_beam_integral_per_minute")
            if beam and (recorded is None or not math.isfinite(float(recorded)) or float(recorded)<=0):
                raise ContractError("BEAM_REFERENCE_INVALID", "Prepared reference lacks its positive recorded beam normalization.")
            if beam and explicit is not None and not dose_contract.close(explicit,recorded):
                raise ContractError("REFERENCE_BEAM_BASIS_CONFLICT", "Override conflicts with the prepared reference normalization.")
        else:
            reference_records = _source_records(reference,config,
                beam_path=(corrections.get("reference_beamhistory_path") or beam) if beam else None,
                file_filter=corrections.get("file_filter") or config.get("project",{}).get("variant") or None,source_role='reference')
            supported = [row["beam_metrics"] for row in reference_records if row.get("beam_metrics")]
            if supported:
                computed = sum(row["total_beam_integral"] for row in supported)*60/sum(row["total_effective_exposure_s"] for row in supported)
                explicit = corrections.get("reference_beam_integral_per_minute")
                if computed <= 0:
                    raise ContractError("BEAM_REFERENCE_INVALID", "Selected reference beam normalization is zero.")
                if explicit is not None and not dose_contract.close(explicit,computed):
                    raise ContractError("REFERENCE_BEAM_BASIS_CONFLICT", "Override conflicts with the computed raw reference normalization.")
                evidence["reference_beam_integral_per_minute"] = computed
        evidence["reference_records"] = reference_records
        if uses_prepared_ob(corrections):
            evidence["reference_identity"] = effective_prepared_reference_identity(prepared, clipping)
        elif footprint_recipe:
            plan = plan_reference(config, reference,
                beam_path=(corrections.get("reference_beamhistory_path") or beam) if beam else None,
                target_dose=evidence.get("reference_beam_integral_per_minute"),
                file_filter=corrections.get("file_filter") or config.get("project", {}).get("variant") or None,
                primary_records=reference_records)
            evidence["reference_identity"] = plan.identity
        else:
            evidence["reference_identity"] = reference_preparation_identity(config, reference_records)
        compared.extend(reference_records)
    elif beam:
        level = corrections.get("reference_beam_integral_per_minute")
        if level is None or not math.isfinite(float(level)) or float(level)<=0:
            raise ContractError("BEAM_REFERENCE_INVALID", "Beam-only normalization requires a declared positive reference beam integral per minute.")
    if beam_active:
        target = (evidence.get("prepared_reference") or {}).get("reference_beam_integral_per_minute",
            evidence.get("reference_beam_integral_per_minute", corrections.get("reference_beam_integral_per_minute")))
        executed = ((evidence.get("prepared_reference") or {}).get(dose_contract.FIELD)
            or dose_contract.basis(target, evidence["reference_records"] if reference else None))
        dose_contract.validate_basis(executed)
        evidence[dose_contract.FIELD] = executed
    if config.get("background",{}).get("enabled"):
        bgconfig = config["background"]
        background_path = shared_background_path(bgconfig)
        if background_path:
            path = Path(background_path)
            if not path.is_file():
                raise ContractError("PREPARED_BACKGROUND_REQUIRED", "A shared background must be prepared in the same normalization basis before reuse.")
            prepared = prepared_normalization(path,role="background",declaration=bgconfig.get("prepared_metadata"),beam_enabled=bool(beam))
            if beam:
                _validate_active_gap_recipe(prepared, options)
            evidence["prepared_background"] = prepared
            if prepared["completeness"]=="incomplete" and not bgconfig.get("allow_partial",False):
                raise ContractError("SOURCE_INVENTORY_INCOMPLETE","Prepared background is incomplete; explicit partial permission is required.")
            evidence["background_records"] = [prepared]
            compared.extend(sample if not compared else [])
            compared.append(prepared)
            expected_kind = output_quantity(config, bool(reference), bool(beam))["kind"]
            if prepared["quantity_kind"] != expected_kind:
                raise ContractError("PREPARED_QUANTITY_INCOMPATIBLE", "Prepared background and corrected sample quantities differ.")
            evidence["prepared_background_beam_basis"]=validate_prepared_beam_basis(prepared,beam_enabled=bool(beam),role="background",
                normalization_compatibility=bgconfig.get("normalization_compatibility") or corrections.get("normalization_compatibility")
                    or config.get("shared_setup",{}).get("normalization_compatibility"))
            if beam:
                reference_level = (evidence.get("prepared_reference") or {}).get("reference_beam_integral_per_minute",
                    evidence.get("reference_beam_integral_per_minute",corrections.get("reference_beam_integral_per_minute")))
                bg_level = prepared.get("reference_beam_integral_per_minute")
                if reference_level is not None and (bg_level is None or not dose_contract.close(bg_level,reference_level)):
                    raise ContractError("REFERENCE_BEAM_BASIS_CONFLICT", "Prepared background and sample beam normalization bases differ.")
            compatibility = None if beam_active else (bgconfig.get("normalization_compatibility") or corrections.get("normalization_compatibility") or config.get("shared_setup",{}).get("normalization_compatibility"))
            if beam_active:
                dose_contract.compatible(evidence[dose_contract.FIELD], prepared.get(dose_contract.FIELD))
                if prepared.get("unit") != output_quantity(config, bool(reference), True)["unit"]:
                    raise ContractError("PREPARED_QUANTITY_INCOMPATIBLE", "Prepared background and sample units differ.")
            if reference:
                recorded_clipping=prepared.get("reference_clipping")
                if recorded_clipping is not None and recorded_clipping!=clipping:
                    raise ContractError("NORMALIZATION_IDENTITY_MISMATCH","Prepared BG and sample use different effective reference clipping operations. Rebuild explicitly in the selected basis.")
                if recorded_clipping is None and uses_prepared_ob(corrections) and not compatibility:
                    raise ContractError("NORMALIZATION_IDENTITY_REQUIRED","Prepared BG lacks its effective reference clipping operation; declare verified legacy compatibility or prepare it in the selected basis.")
            if footprint_recipe and not prepared.get("ob_footprint"):
                raise ContractError("NORMALIZATION_IDENTITY_REQUIRED", "A footprint reference requires a separately verified background in the same footprint basis.")
            if not footprint_recipe and prepared.get("ob_footprint"):
                raise ContractError("NORMALIZATION_IDENTITY_MISMATCH", "The prepared footprint background requires the matching reference recipe.")
            if reference and (footprint_recipe or not compatibility):
                if not prepared.get("reference_identity"):
                    raise ContractError("NORMALIZATION_IDENTITY_REQUIRED","Prepared BG must identify its reference preparation or carry an explicit legacy compatibility attestation.")
                if prepared["reference_identity"] != evidence["reference_identity"]:
                    raise ContractError("NORMALIZATION_IDENTITY_MISMATCH","Prepared BG and sample use different reference preparations.")
                if expected_kind=="calibrated_thickness" and not (dose_contract.close(
                        prepared.get("reference_thickness_um"),corrections.get("reference_thickness_um")) if beam_active else math.isclose(
                        float(prepared.get("reference_thickness_um",math.nan)),float(corrections.get("reference_thickness_um",math.nan)),rel_tol=1e-10,abs_tol=1e-12)):
                    raise ContractError("REFERENCE_CALIBRATION_MISMATCH","Prepared BG and sample use different physical reference calibration.")
    if compared and not beam_active:
        declaration = corrections.get("normalization_compatibility") or config.get("shared_setup",{}).get("normalization_compatibility")
        if declaration:
            for row in compared: row["normalization_basis"] = declaration
        evidence["nominal_compatibility"] = validate_nominal_exposures(compared)
    return evidence


def output_quantity(config, reference_enabled, beam_enabled):
    corrections = config.get("corrections", {})
    declared = corrections.get("quantity_kind", "unknown")
    if declared=="unknown": declared=config.get("images",{}).get("quantity_kind",config.get("input",{}).get("quantity_kind","unknown"))
    if declared == "calibrated_thickness":
        unit = str(corrections.get("unit") or "").strip()
        if unit and unit not in {"um", "µm", "μm"}:
            raise ContractError("CALIBRATION_UNIT_CONFLICT", "Equivalent thickness requires micrometre units.")
        if not reference_enabled:
            raise ContractError("REFERENCE_CALIBRATION_REQUIRED", "Processing reconstructed images into thickness requires a reference. Open already calibrated images directly in analysis.")
    if reference_enabled:
        kind = "calibrated_thickness" if declared == "calibrated_thickness" else "reference_ratio"
        if kind == "calibrated_thickness":
            value = corrections.get("reference_thickness_um")
            origin = getattr(config, "origins", {}).get("corrections.reference_thickness_um", "")
            if (isinstance(value, bool) or not isinstance(value, (int, float)) or
                    not math.isfinite(value) or value <= 0 or origin.startswith(("builtin_", "legacy_default"))):
                raise ContractError("REFERENCE_CALIBRATION_REQUIRED", "Declare the known positive reference thickness in µm.")
        if kind == "reference_ratio" and corrections.get("unit") not in (None, "", "1"):
            raise ContractError("REFERENCE_UNIT_CONFLICT", "Reference-ratio output is dimensionless (unit 1).")
        return {"kind":kind,"unit": corrections.get("unit") or ("um" if kind=="calibrated_thickness" else "1")}
    if beam_enabled:
        return {"kind":"normalized_counts","unit":dose_contract.UNIT}
    return {"kind": declared, "unit":corrections.get("unit") or ""}


def input_content_records(paths):
    """Bind local inputs and their state/normalization sidecars for handover."""
    records=[]
    for role,value in paths:
        if not value:
            continue
        path=Path(value).resolve()
        if not path.is_file():
            continue
        records.append({'role':role,'path':str(path),'sha256':_sha256(path)})
        for suffix,label in (('.validity.npz','mask'),('.normalization.json','normalization_metadata'),
                             ('.footprint.json','ob_footprint_metadata'),('.footprint.npz','ob_footprint_maps'),
                             ('.footprint.png','ob_footprint_qc')):
            sidecar=Path(str(path)+suffix)
            if sidecar.is_file():
                records.append({'role':label,'path':str(sidecar),'sha256':_sha256(sidecar)})
    return records


def verify_input_content_records(records):
    """Fail rather than publish an identity that changed during computation."""
    for record in records:
        path=Path(record['path'])
        if not path.is_file() or _sha256(path)!=record['sha256']:
            raise ContractError('SOURCE_CONTENT_CHANGED','An input changed while it was being used; preserve this run and choose stable inputs.',source=str(path))


def first_background_sources(correction_result, n_images):
    """Map the first selected acquisitions to outputs, preserving failed slots."""
    inventory=correction_result.get("source_inventory",correction_result)
    selected=inventory.get("selected_sources",[])[:int(n_images)]
    mapping=dict(zip(inventory.get("successful_sources",[]),inventory.get("successful_outputs",[])))
    for failure in inventory.get("failed_sources",[]):
        if failure.get("expected_output"):
            mapping[failure["source"]]=failure["expected_output"]
    missing=[path for path in selected if path not in mapping]
    if missing:
        raise ContractError("SOURCE_INVENTORY_INCOMPLETE","A selected baseline acquisition has no known corrected output identity.",failed_sources=missing)
    return [Path(mapping[path]) for path in selected],selected


def uses_prepared_ob(config):
    return config.get("reference_input_mode") == "prepared" or (
        bool(config.get("prepared_reference_path")) and not config.get("reference_dir")
    )


def validate_prepared_ob(value, *, allow_dose_contract=False):
    path = Path(value).expanduser()
    if not allow_dose_contract:
        dose_contract.reject_new_input(path)
    if not path.is_file() or path.suffix.lower() not in {".tif", ".tiff"}:
        raise ValueError(f"Prepared OB must be an existing TIFF file: {path}")
    if is_all_runs_sum(path):
        raise ValueError("Select a processed, averaged OB TIFF, not an all-runs preview sum.")
    with tifffile.TiffFile(path) as tif:
        if len(tif.series[0].shape) != 2:
            raise ValueError("Prepared OB must be a single 2D TIFF image.")
    return path


def prepared_ob_integral(value):
    """Recover normalization from our preparation sidecar, when available."""
    path = Path(value).expanduser()
    metadata = path.with_name("ob_preparation.json")
    if path.name != "ob.tiff" or not metadata.is_file():
        return None
    settings = json.loads(metadata.read_text(encoding="utf-8"))
    integral = settings.get("reference_beam_integral_per_minute")
    if integral is None:
        return None
    integral = float(integral)
    return integral if np.isfinite(integral) and integral > 0 else None
