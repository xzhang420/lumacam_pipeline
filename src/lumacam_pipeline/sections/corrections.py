"""Optional image correction sections."""

from __future__ import annotations

from ..proposal_paths import raw_root_for_layout

from pathlib import Path

from ..background import background_frame_count, shared_background_path

import numpy as np
import tifffile

from .. import backends
from ..products import is_all_runs_sum
from ..prepared_inputs import (uses_prepared_ob, validate_prepared_ob, prepared_ob_integral,
    is_v3, correction_contract_options, validate_processing_correction_inputs,
    output_quantity, prepared_normalization, write_prepared_normalization)
from ..prepared_inputs import first_background_sources, input_content_records, verify_input_content_records
from ..time_contract import ContractError
from .. import dose_normalization as dose_contract
from ..section import PipelineSection, SectionOutcome, SectionState


def _optional_path(value):
    text = str(value or "").strip()
    return str(Path(text).expanduser().resolve()) if text else None


def _recorded_sample_failure_persists(path, inventory):
    """Reconfirm a historical unreadable/invalid slot without producing output.

    Earlier inactive producers did not retain failed payload byte identities.
    Absence of a hash alone must not invalidate their unchanged partial result.
    A readable restored payload is a different execution, not a retry license.
    """
    import io
    failures=[]
    def visit(value):
        if isinstance(value,dict):
            for key,item in value.items():
                if key=='failed_sources' and isinstance(item,list):
                    failures.extend(row for row in item if isinstance(row,dict)
                        and row.get('source') and str(Path(row['source']).resolve())==path)
                elif isinstance(item,(dict,list)):visit(item)
        elif isinstance(value,list):
            for item in value:visit(item)
    visit(inventory)
    if not failures:
        return False
    module=backends.nci_data()
    read_path=failures[0]['source']
    try:
        # Failure diagnostics can embed the spelling passed by the producer,
        # including a symlinked root. Match identities with resolved paths,
        # while reproducing the read using that retained spelling.
        raw=Path(read_path).read_bytes()
        with tifffile.TiffFile(io.BytesIO(raw)) as handle:
            image=np.asarray(handle.asarray(),dtype=np.float32)
        states,_=module.read_pixel_states(read_path,image,return_content_records=True)
        result=module.correct_array(image,1.,source_states=states)
        if not result['valid_mask'].any():
            raise ContractError('FRAME_ALL_INVALID','Correction leaves no valid pixel.')
    except Exception as exc:
        code=getattr(exc,'code','SOURCE_UNREADABLE')
        return any(row.get('code','SOURCE_UNREADABLE')==code and row.get('reason')==str(exc)
                   for row in failures)
    return False


def _protect_inactive_publication(session):
    """Reject changed v3 upstream work before touching a published result.

    This preserves the historical beam-disabled arithmetic and identities. A
    missing archived external dependency is still recorded as unavailable;
    reachable changed bytes and changed correction/BG recipes are conflicts.
    """
    if not is_v3(session.config) or dose_contract.active(session.config):
        return
    from ..handover import MANIFEST, source_dependency_status, dependency_path
    from ..provenance import check_recipe, recipe_for
    import json
    root=Path(session.artifacts.require('results_dir'))
    manifest=root/MANIFEST
    if not manifest.is_file():
        return
    try:
        # BG settings matter before corrections too: checking only the current
        # section would permit intermediate rewrites before a later BG conflict.
        check_recipe(session,'corrections')
        # An unrequested BG check would conflict with a valid correction-only
        # average. Disabling a previously published BG is already caught by
        # the correction recipe's finished-chain check.
        if session.section_config('background').get('enabled',False):
            check_recipe(session,'background')
        payload=json.loads(manifest.read_text())
        records=json.loads((root/'processing/recipes.json').read_text())
        stage='background' if session.section_config('background').get('enabled',False) else 'corrections'
        for section in ('images','average'):
            if section in records and records[section]!=recipe_for(session,section,source_stage=stage):
                raise ValueError('The prospective published '+section+' chain or settings changed.')
        dependencies=payload['source_dependencies']
        if not isinstance(dependencies,list) or not dependencies:
            raise ValueError('Published source dependencies are missing.')
        for record in source_dependency_status(root,dependencies):
            if record['status']=='changed' or (record.get('required') and record['status']=='unavailable'):
                raise ValueError('Published input content changed: '+record['path'])
        bound_content={str(dependency_path(root,record)):record['sha256'] for record in dependencies}
        for product in session.artifacts.require('source_products'):
            source=Path(product.path)
            if (getattr(product,'aggregate',False) or not source.is_file()
                    or str(source.resolve()) not in bound_content):
                continue
            companion=Path(str(source)+'.validity.npz')
            expected=bound_content.get(str(companion.resolve()))
            if (companion.is_file()!=(expected is not None)
                    or companion.is_file() and dose_contract.sha256(companion)!=expected):
                raise ValueError('Selected sample companion is changed or unproved: '+str(companion))
        # Hash checks alone cannot see a newly selected acquisition or a failed
        # slot that has since become readable. Preserve the original selection,
        # including its unproduced slots, before rewriting first-N BG evidence.
        selected=payload['source_inventory']['selected_sources']
        if not isinstance(selected,list) or not selected:
            raise ValueError('Published acquisition selection is unproved.')
        observed=[str(Path(product.path).resolve()) for product in session.artifacts.require('source_products')
                  if not getattr(product,'aggregate',False)]
        admitted=[str(Path(value).resolve()) for value in selected]
        if observed!=admitted:
            raise ValueError('The selected acquisition inventory changed.')
        bound={str(dependency_path(root,record)) for record in dependencies}
        for path in admitted:
            if path in bound:
                unchanged=Path(path).is_file()
            else:
                unchanged=_recorded_sample_failure_persists(path,payload['source_inventory'])
            if not unchanged:
                raise ValueError('Selected acquisition availability/content is changed or unproved: '+path)
    except (OSError,ValueError,KeyError,TypeError) as exc:
        raise ContractError('DOSE_OUTPUT_CONFLICT',
            'Existing published inputs or correction/background settings changed or are unproved. '
            'Choose a new Analysis name; existing scientific files are preserved.') from exc


def _v3_corrections(session, config, dataset, results_dir, *, plan_only=False):
    _protect_inactive_publication(session)
    from ..inspection import processing_layout
    module = backends.nci_data()
    products = session.artifacts.require("source_products")
    evidence = validate_processing_correction_inputs(session.config,dataset,products)
    planned_footprint = session.artifacts.get("expected_footprint_identity")
    if planned_footprint and evidence.get("reference_identity") != planned_footprint:
        raise ContractError("SOURCE_CONTENT_CHANGED", "The admitted batch footprint reference changed before correction.")
    options = correction_contract_options(session.config)
    beam = _optional_path(config.get("beamhistory_path")) if config.get("beam_enabled") is not False else None
    enabled_reference = config.get("reference_enabled") is not False
    prepared = _optional_path(config.get("prepared_reference_path")) if enabled_reference and uses_prepared_ob(config) else None
    reference = _optional_path(config.get("reference_dir")) if enabled_reference and not prepared else None
    dependencies=input_content_records([('beam_history',beam),('beam_history',(_optional_path(config.get('reference_beamhistory_path')) or beam) if reference and beam else None)])
    normalization = evidence.get("prepared_reference",{})
    reference_level = normalization.get("reference_beam_integral_per_minute",
        evidence.get("reference_beam_integral_per_minute",config.get("reference_beam_integral_per_minute")))
    if not beam:reference_level=None
    quantity = output_quantity(session.config,bool(reference or prepared),bool(beam))
    intermediate = results_dir/"processing/intermediate"
    corrected_dir = intermediate/"beam_ob_corrected" if session.section_config("background").get("enabled") else results_dir/"images/corrected_frames"
    result = module.run_operando_pipeline(
        processing_layout(dataset,products),beamhistory_path=beam,
        reference_dir=reference,processed_reference_path=prepared,
        reference_beamhistory_path=(_optional_path(config.get("reference_beamhistory_path")) or beam) if reference and beam else None,
        reference_beam_integral_per_minute=reference_level,
        reference_bin_y=int(config.get("reference_bin_y",2)),reference_bin_x=int(config.get("reference_bin_x",2)),
        reference_final_subfolder=str(config.get("reference_final_subfolder","final")),
        reference_thickness_um=float(config["reference_thickness_um"]) if (reference or prepared) and quantity["kind"]=="calibrated_thickness" else 1,
        clip_ob_to_small_roi_p5=bool(config.get("clip_reference",False)),
        ob_clip_roi=config.get("reference_clip_roi"),ob_clip_percentile=float(config.get("reference_clip_percentile",5)),
        tpx_time=float(config.get("tpx_time",2)),n_tpx_per_image=int(config.get("n_tpx_per_image",30)),
        file_filter=str(config.get("file_filter") or dataset.selected_variant or "") or None,
        results_dir=str(results_dir),corrected_dir=str(corrected_dir),uncorrected_dir=str(intermediate/"uncorrected"),
        metadata_path=str(results_dir/"processing/processing_metadata.json"),
        prepared_reference_metadata=config.get("prepared_reference_metadata"),
        nominal_exposure_seconds=config.get("nominal_exposure_seconds"),
        normalization_compatibility=config.get("normalization_compatibility") or session.config.get("shared_setup",{}).get("normalization_compatibility"),
        scientific_policy="v3",beam_enabled=bool(beam),output_quantity_kind=quantity['kind'],allow_partial=bool(config.get("allow_partial",False)),
        plan_only=plan_only,expected_execution_id=session.artifacts.get('expected_dose_execution_id'),
        ob_footprint_recipe=config.get("ob_footprint_recipe"),
        expected_footprint_identity=evidence.get("reference_identity") if config.get("ob_footprint_recipe") else None,
        footprint_config=session.config if config.get("ob_footprint_recipe") else None,
        compact_beam_log=session.artifacts.get('compact_beam_log', True),**options)
    if plan_only:
        verify_input_content_records(dependencies)
        return result
    inventory = result["source_inventory"]
    verify_input_content_records(dependencies+inventory.get('source_content_records',[]))
    inventory.setdefault('source_content_records',[]).extend(dependencies)
    if normalization.get("completeness")=="incomplete":
        inventory["upstream_reference_inventory"]=normalization.get("source_inventory",{})
        inventory["status"]=result["status"]="incomplete"
        from ..legacy_backend.operando_data import _refresh_bounded_support_summary
        _refresh_bounded_support_summary(inventory)
        for key in ('quantitative_support_status','failed_source_count','upstream_reference_failed_source_count'):
            if key in inventory:result[key]=inventory[key]
    session.artifacts.put("source_failure_inventory",inventory,"corrections")
    if not result["publication_allowed"]:
        return SectionOutcome("corrections",SectionState.FAILED,
            f"SOURCE_INVENTORY_INCOMPLETE: {len(inventory['failed_sources'])} selected sources failed; strict publication is blocked.",
            metadata={"source_inventory":inventory})
    nominal = evidence.get("nominal_compatibility",{}).get("nominal_effective_exposure_s")
    if nominal is None:
        candidate = [row.get("nominal_effective_exposure_s") for row in evidence["sample_records"]]
        nominal = candidate[0] if candidate and all(value==candidate[0] for value in candidate) else None
    basis = {"reference_beam_integral_per_minute":result.get("reference_beam_integral_per_minute"),
             "beam_correction_applied":bool(beam),
             "nominal_effective_exposure_s":nominal,"quantity_kind":quantity["kind"],"unit":quantity["unit"],
             "reference_thickness_um":float(config["reference_thickness_um"]) if (reference or prepared) and quantity["kind"]=="calibrated_thickness" else None,
             "normalization_basis": None if beam else (config.get("normalization_compatibility") or normalization.get("normalization_basis")),
             "reference_image_sha256":normalization.get("image_sha256"),
             **({"reference_dose_estimated":True} if result.get("reference_dose_estimated") or normalization.get("reference_dose_estimated") else {})}
    basis["reference_identity"]=evidence.get("reference_identity")
    basis["reference_clipping"]=evidence["reference_clipping"]
    if beam:
        basis.pop("normalization_basis", None)
        basis.update({key: result[key] for key in (dose_contract.FIELD, "dose_input_records", "dose_input_frame_count",'timing_summary')})
        basis.update({key:result[key] for key in ('beam_gap_contract','reference_dose_estimated') if key in result})
    incomplete = result["status"]=="incomplete"
    support_notice=''
    if 'quantitative_support_status' in result:
        support_notice=(f" Quantitative support: {result['quantitative_support_status']}; "
            f"{result['valid_frame_count']} valid, {result['beam_disruption_placeholder_count']} black invalid placeholders, "
            f"{result['failed_source_count']} failed sample sources; "
            f"{result.get('upstream_reference_failed_source_count',0)} upstream reference omissions; "
            f"{result.get('incomplete_pixel_support_frame_count',0)} frames with incomplete pixel support.")
    if result.get("ob_footprint"):
        basis["ob_footprint"] = result["ob_footprint"]
        basis["reference_identity"] = result["ob_footprint"]["identity"]
    return SectionOutcome("corrections",SectionState.COMPLETED,
        ("INCOMPLETE: explicitly published successful subset. " if incomplete else "")+"Prepared exact corrected source inventory."+support_notice+dose_contract.timing_notice(basis.get('timing_summary',{})),
        {"processed_image_dir":corrected_dir,"corrected_image_paths":[Path(path) for path in result["successful_outputs"]],
         "correction_result":result,"nci_calibrated":quantity["kind"]=="calibrated_thickness",
         "image_quantity":quantity,"source_inventory":inventory,"image_pixel_states":result["image_pixel_states"],
         "image_exposure_windows":[row.get("exposure_windows",[]) for row in result["beam_log"]],
         "beam_gap_audits":[row.get("beam_gap_audit") or row.get("beam_provenance",{}).get("gap_audit") for row in result["beam_log"]],
         "nominal_exposure_seconds":nominal,"normalization_basis":basis,
         "source_content_records":inventory.get('source_content_records',[])},
        {"completeness":result["status"]})


def _v3_background(session, config):
    _protect_inactive_publication(session)
    module = backends.nci_data()
    input_dir = Path(session.artifacts.require("processed_image_dir"))
    sources = [Path(path) for path in session.artifacts.require("corrected_image_paths")]
    result_dir = Path(session.artifacts.require("results_dir"))
    validation=validate_processing_correction_inputs(session.config,session.artifacts.require("dataset"),
        session.artifacts.require("source_products"))
    output = result_dir/"images/corrected_frames"
    metadata_dir = result_dir/"processing"
    selected_basis=None
    generated_paths=[]
    generation_receipt=metadata_dir/'background_execution.json'
    path = _optional_path(shared_background_path(config))
    if path:
        metadata = prepared_normalization(path,role="background",declaration=config.get("prepared_metadata"))
        reference = session.artifacts.get("normalization_basis", {}).get("ob_footprint")
        if reference and not all((metadata.get("ob_footprint") or {}).get(key) == reference[key]
                                 for key in ("identity", "image_sha256", "maps_sha256")):
            raise ContractError("NORMALIZATION_IDENTITY_MISMATCH", "Prepared BG did not use the executed footprint denominator and support.")
        background_path = Path(path)
        selection = None
    else:
        baseline_sources,baseline_acquisitions=first_background_sources(session.artifacts.require("correction_result"),background_frame_count(config))
        selection = module.compute_background_image(str(input_dir),n_images=background_frame_count(config),
            scientific_policy="v3",return_details=True,selected_sources=baseline_sources,
            unavailable_sources=[row["expected_output"] for row in session.artifacts.require("source_inventory").get("failed_sources",[]) if row.get("expected_output")],
            allow_partial=bool(config.get("allow_partial",False)),zero_policy=config.get("zero_policy","valid"))
        selection["selected_sample_sources"]=baseline_acquisitions
        background_path=metadata_dir/"background.tiff"
        selected_basis=dict(session.artifacts.get("normalization_basis",{}))
        if dose_contract.FIELD in selected_basis:
            wanted={str(Path(path).resolve()) for path in baseline_acquisitions}
            selected_basis["dose_input_records"]=[row for row in selected_basis["dose_input_records"] if row["source_path"] in wanted]
            selected_basis["dose_input_frame_count"]=len(selected_basis["dose_input_records"])
            selected_basis['timing_summary']=dose_contract.timing_summary(selected_basis['dose_input_records']+
                selected_basis[dose_contract.FIELD].get('reference_frames',[]),scope='selected_background_and_reference')
        selected_basis={**selected_basis,
            "role":"background", "quantity_kind":session.artifacts.get("image_quantity",{}).get("kind","unknown"),
            "source_inventory":{key:selection[key] for key in ("selected_sources","successful_sources","failed_sources","status")}}
        generated_paths=[background_path,Path(str(background_path)+'.validity.npz'),Path(str(background_path)+'.normalization.json')]
    background_execution = None
    reuse_generated=False
    if dose_contract.active(session.config):
        background_identity=({'array':dose_contract.array_identity(selection['image']),
            'support':{key:dose_contract.array_identity(value) for key,value in module._pixel_validity_arrays(selection).items()},
            'metadata':selected_basis} if selection is not None else
            {'dependencies':input_content_records([('prepared_background',background_path)])})
        background_execution=dose_contract.scientific_execution_id({"basis":session.artifacts.require('normalization_basis'),
            "inputs":input_content_records([('corrected_sample',source) for source in sources]),
            "background":background_identity,"clip_negatives":bool(config.get('clip_negatives',False))})
        dose_contract.protect_directory(output,background_execution)
        if generated_paths:
            reuse_generated=dose_contract.protect_artifacts(generated_paths,generation_receipt,background_execution)
    if input_dir == output and (metadata_dir/'intermediate/beam_ob_corrected').exists():
        raise ContractError('OUTPUT_ALREADY_EXISTS','Pre-background frames already exist; choose a new Analysis name.')
    if selection is not None and not reuse_generated:
        metadata_dir.mkdir(parents=True,exist_ok=True)
        module.write_background_image(background_path, selection, footprint_binding=selected_basis.get("ob_footprint"))
        write_prepared_normalization(background_path,selected_basis)
    background_dependencies=input_content_records([('prepared_background',background_path)])
    if input_dir == output:
        intermediate=metadata_dir/"intermediate/beam_ob_corrected"
        if intermediate.exists():
            raise ContractError("OUTPUT_ALREADY_EXISTS","Pre-background frames already exist; choose a new Analysis name.")
        intermediate.parent.mkdir(parents=True,exist_ok=True)
        input_dir.rename(intermediate)
        sources=[intermediate/path.name for path in sources]
        input_dir=intermediate
        session.artifacts.put("processed_image_dir",intermediate,"corrections")
        session.artifacts.put("corrected_image_paths",sources,"corrections")
    result=module.background_subtract_directory(str(input_dir),str(output),str(background_path),
        clip_negatives=bool(config.get("clip_negatives",False)),skip_existing=False,
        scientific_policy="v3",allow_partial=bool(config.get("allow_partial",False)),selected_sources=sources,
        metadata_path=str(metadata_dir/"background_subtraction_metadata.json"))
    verify_input_content_records(background_dependencies)
    result['source_content_records']=background_dependencies+(selection.get('source_content_records',[]) if selection else [])
    source_windows=dict(zip([Path(path).name for path in sources],session.artifacts.get("image_exposure_windows",[])))
    result["image_exposure_windows"]=[source_windows.get(Path(path).name,[]) for path in result["successful_sources"]]
    result["image_quantity"]=session.artifacts.get("image_quantity",{})
    if selection and selection["status"]=="incomplete":
        result["status"]="incomplete"
        result["background_selection"]={key:selection[key] for key in ("selected_sources","successful_sources","failed_sources","status")}
    upstream=session.artifacts.get("source_inventory",{})
    result["upstream_inventory"]=upstream
    if upstream.get("status")=="incomplete": result["status"]="incomplete"
    prepared_background=validation.get("prepared_background",{})
    if prepared_background.get("completeness")=="incomplete":
        result["status"]="incomplete"
        # The local subtraction can succeed for every sample while consuming a
        # partial shared baseline. Preserve its failed slots as inherited evidence.
        if dose_contract.active(session.config):
            result["upstream_background_inventory"]={**prepared_background["source_inventory"],
                **({"upstream_inventory":prepared_background["upstream_inventory"]}
                    if prepared_background.get("upstream_inventory") else {})}
    session.artifacts.put("source_failure_inventory",result,"background")
    if not result["publication_allowed"]:
        return SectionOutcome("background",SectionState.FAILED,"SOURCE_INVENTORY_INCOMPLETE: strict BG publication is blocked.",metadata={"source_inventory":result})
    if background_execution:
        dose_contract.write_receipt(output,background_execution)
        if generated_paths:
            dose_contract.write_artifact_receipt(generated_paths,generation_receipt,background_execution,result['status'])
    return SectionOutcome("background",SectionState.COMPLETED,
        ("INCOMPLETE: " if result["status"]=="incomplete" else "")+"Background subtraction retains exact source identities.",
        {"analysis_image_dir":output,"analysis_image_paths":[Path(path) for path in result["successful_outputs"]],
         "background_path":background_path,"background_result":result,"image_pixel_states":result["image_pixel_states"],
         "image_exposure_windows":result["image_exposure_windows"],
         "source_content_records":session.artifacts.get('source_content_records',[])+result['source_content_records'],
         "source_inventory":{key:value for key,value in result.items() if key!="image_pixel_states"}},
        {"completeness":result["status"]})


class CorrectionSection(PipelineSection):
    id = "corrections"
    title = "Corrections"
    requires = ("dataset", "results_dir")
    produces = ("processed_image_dir", "correction_result", "nci_calibrated")

    def run(self, session, config):
        dataset = session.artifacts.require("dataset")
        results_dir = Path(session.artifacts.require("results_dir"))
        if is_v3(session.config):
            return _v3_corrections(session,config,dataset,results_dir)
        if config.get("ob_footprint_recipe"):
            raise ContractError("OB_FOOTPRINT_POLICY_REQUIRED", "Footprint correction requires scientific policy v3.")
        reference_dir = _optional_path(config.get("reference_dir"))
        beamhistory_path = _optional_path(config.get("beamhistory_path"))
        reference_beamhistory_path = _optional_path(config.get("reference_beamhistory_path"))
        prepared_reference_path = _optional_path(config.get("prepared_reference_path"))
        reference_integral = config.get("reference_beam_integral_per_minute") or None
        if uses_prepared_ob(config):
            reference_dir = None
            reference_beamhistory_path = None
            if prepared_reference_path:
                validate_prepared_ob(prepared_reference_path)
                if reference_integral in (None, ""):
                    reference_integral = prepared_ob_integral(prepared_reference_path)
        file_filter = str(config.get("file_filter") or dataset.selected_variant or "").strip() or None
        processing = session.config.get("workflow", {}).get("role") == "processing"
        normalized = None
        if processing:
            from ..processing import available_beamhistory
            from ..inspection import processing_layout
            beamhistory_path = available_beamhistory(beamhistory_path)
            reference_beamhistory_path = available_beamhistory(reference_beamhistory_path)
            normalized = processing_layout(dataset, session.artifacts.require("source_products"))
            if beamhistory_path:
                module = backends.nci_data()
                missing = [run["name"] for run in normalized["runs"]
                           if not module.get_run_exposure_windows(run, tpx_time=float(config.get("tpx_time", 2)))]
                if missing:
                    raise ValueError(f"Beam correction requires timing metadata for every selected run; missing: {missing}")
                if reference_dir and not reference_beamhistory_path:
                    reference_beamhistory_path = beamhistory_path
                if reference_integral is not None and (not np.isfinite(float(reference_integral)) or float(reference_integral) <= 0):
                    raise ValueError("Reference beam integral must be finite and positive.")
                if reference_integral is None and (prepared_reference_path or not reference_dir):
                    raise ValueError("Beam correction needs an explicit reference beam integral or reference measurement.")
            if reference_dir and reference_beamhistory_path:
                # Validate JSON timing before the legacy reference calculation
                # can fall back to raw file timestamps.
                module = backends.nci_data()
                reference_layout = module.resolve_nci_experiment(reference_dir)
                missing = [run["name"] for run in reference_layout["runs"]
                           if not module.get_exposure_windows(metadata_dir=run.get("metadata_dir"), tpx_folder=None,
                                                              tpx_time=float(config.get("tpx_time", 2)))]
                if missing:
                    raise ValueError(f"Reference beam correction requires JSON timing metadata; missing: {missing}")
        results_dir.mkdir(parents=True, exist_ok=True)
        intermediate = results_dir / "processing" / "intermediate"
        corrected_dir = (
            intermediate / "beam_ob_corrected"
            if session.section_config("background").get("enabled", False)
            else results_dir / "images" / "corrected_frames"
        )
        uncorrected_dir = intermediate / "uncorrected"

        common = {
            "beamhistory_path": beamhistory_path,
            "tpx_time": float(config.get("tpx_time", 2)),
            "n_tpx_per_image": int(config.get("n_tpx_per_image", 30)),
            "file_filter": file_filter,
            "reference_beam_integral_per_minute": reference_integral,
            "reference_thickness_um": float(config.get("reference_thickness_um", 1.0)),
            "compact_beam_log": session.artifacts.get("compact_beam_log", True),
        }
        if dataset.layout_type == "flat" and not processing:
            module = backends.exsitu_pipeline()
            result = module.run_exsitu_pipeline(
                str(dataset.input_path),
                ob_path=prepared_reference_path or reference_dir,
                results_dir=str(results_dir),
                ob_bin_y=1 if prepared_reference_path else int(config.get("reference_bin_y", 2)),
                ob_bin_x=1 if prepared_reference_path else int(config.get("reference_bin_x", 2)),
                background_correction=False,
                verbose=bool(config.get("verbose", True)),
                organized_output=True,
                output_paths={"corrected": corrected_dir, "uncorrected": uncorrected_dir},
                write_average=False,
                **common,
            )
            processed_dir = result["obint_corrected_dir"]
            calibrated = bool(result.get("ob_corrected"))
        else:
            module = backends.nci_data()
            image_root = results_dir / "images"
            processing_root = results_dir / "processing"
            experiment_input = dataset.input_path
            if dataset.layout_root is not None:
                candidates = (
                    dataset.layout_root / "metadata" / dataset.experiment,
                    dataset.layout_root / "final" / dataset.experiment,
                    raw_root_for_layout(dataset.layout_root) / dataset.experiment,
                )
                experiment_input = next(
                    (path for path in candidates if path.is_dir()), dataset.input_path
                )
            result = module.run_operando_pipeline(
                exp_dir=normalized if normalized is not None else str(experiment_input),
                reference_dir=reference_dir,
                reference_beamhistory_path=reference_beamhistory_path,
                reference_bin_y=int(config.get("reference_bin_y", 2)),
                reference_bin_x=int(config.get("reference_bin_x", 2)),
                reference_final_subfolder=str(config.get("reference_final_subfolder", "final")),
                clip_ob_to_small_roi_p5=bool(config.get("clip_reference", False)),
                ob_clip_roi=config.get("reference_clip_roi"),
                ob_clip_percentile=float(config.get("reference_clip_percentile", 5.0)),
                results_dir=str(results_dir),
                corrected_dir=str(corrected_dir),
                uncorrected_dir=str(uncorrected_dir),
                metadata_path=str(processing_root / "processing_metadata.json"),
                processed_reference_path=prepared_reference_path,
                **common,
            )
            processed_dir = result["corrected_dir"]
            calibrated = bool(result.get("reference_corrected"))

        applied = []
        if result.get("intensity_corrected"):
            applied.append("beam intensity")
        if result.get("reference_corrected") or result.get("ob_corrected"):
            applied.append("reference")
        message = "Prepared image stack"
        message += f" with {', '.join(applied)} correction." if applied else " without optional beam/reference correction."
        return SectionOutcome(
            self.id,
            SectionState.COMPLETED,
            message,
            {
                "processed_image_dir": Path(processed_dir),
                "correction_result": result,
                "nci_calibrated": calibrated,
            },
        )


class BackgroundSection(PipelineSection):
    id = "background"
    title = "Background correction"
    requires = ("processed_image_dir", "results_dir", "experiment")
    produces = ("analysis_image_dir", "background_path", "background_result")

    def is_configured(self, config):
        return bool(config.get("enabled", False))

    def run(self, session, config):
        if is_v3(session.config):
            return _v3_background(session,config)
        module = backends.nci_data()
        input_dir = Path(session.artifacts.require("processed_image_dir"))
        results_dir = Path(session.artifacts.require("results_dir"))
        experiment = session.artifacts.require("experiment")
        processing_dir = results_dir / "processing"
        output_dir = results_dir / "images" / "corrected_frames"
        processing_dir.mkdir(parents=True, exist_ok=True)
        background_path = processing_dir / "background.tiff"
        external_path = _optional_path(shared_background_path(config))
        if external_path:
            external = Path(external_path)
            if external.is_file():
                if is_all_runs_sum(external):
                    raise ValueError(f"All-runs sum is a preview, not an individual BG input: {external}")
                background = tifffile.imread(external)
                background_path = external
            elif external.is_dir():
                background = module.compute_background_image(
                    str(external),
                    n_images=background_frame_count(config),
                    compute_dtype=np.float32,
                )
            else:
                raise ValueError(f"Background path does not exist: {external}")
        else:
            background = module.compute_background_image(
                str(input_dir),
                n_images=background_frame_count(config),
                compute_dtype=np.float32,
                metadata_path=str(processing_dir / "background_metadata.json"),
            )
        if not external_path or not Path(external_path).is_file():
            tifffile.imwrite(background_path, np.asarray(background, dtype=np.float32))
        # Enabling BG after a no-BG run must not subtract in-place. Keep the
        # original corrected frames and update their provenance paths.
        if input_dir == output_dir:
            intermediate = processing_dir / "intermediate" / "beam_ob_corrected"
            if intermediate.exists():
                raise ValueError("Pre-background frames already exist. Use a new Analysis name.")
            intermediate.parent.mkdir(parents=True, exist_ok=True)
            input_dir.rename(intermediate)
            for metadata in processing_dir.glob("*.json"):
                text = metadata.read_text(encoding="utf-8")
                metadata.write_text(text.replace(str(input_dir), str(intermediate)), encoding="utf-8")
            result = session.artifacts.get("correction_result", {})
            for key in ("corrected_dir", "obint_corrected_dir"):
                if result.get(key) == str(input_dir):
                    result[key] = str(intermediate)
            input_dir = intermediate
            session.artifacts.put("processed_image_dir", input_dir, "corrections")
        result = module.background_subtract_directory(
            str(input_dir),
            str(output_dir),
            str(background_path),
            clip_negatives=bool(config.get("clip_negatives", True)),
            skip_existing=False,
            metadata_path=str(processing_dir / "background_subtraction_metadata.json"),
        )
        return SectionOutcome(
            self.id,
            SectionState.COMPLETED,
            f"Background-corrected images are in {output_dir}",
            {
                "analysis_image_dir": output_dir,
                "background_path": background_path,
                "background_result": result,
            },
        )
