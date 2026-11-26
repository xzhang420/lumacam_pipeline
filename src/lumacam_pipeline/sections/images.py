"""Load, combine, select, and measure image stacks."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from ..proposal_paths import analysis_root_for_proposal

from pathlib import Path

import numpy as np
import tifffile

from .. import backends
from ..average_collection import copy_average
from ..result_layout import average_filename
from ..products import is_all_runs_sum
from ..section import PipelineSection, SectionOutcome, SectionState
from ..white_spots import filter_settings, remove_white_spots, filter_footprint_frame
from ..reducers import pixel_support, aggregate_frames, spatial_average, validate_reducer
from ..ob_support import ob_masks, footprint_state, first_control, target_area


def preview_white_spots(session, index=0):
    """Read one pre-merge frame for a non-writing before/after preview."""
    chosen = session.artifacts.get("analysis_image_dir") or session.artifacts.get("processed_image_dir")
    exact=session.artifacts.get('analysis_image_paths')
    if exact is None:
        exact=session.artifacts.get('corrected_image_paths')
    if session.config.get('workflow',{}).get('scientific_policy')=='v3' and exact is not None:
        paths=list(map(Path,exact))
    elif chosen is not None:
        paths = sorted(path for path in Path(chosen).iterdir()
                       if path.is_file() and path.suffix.lower() in {".tif", ".tiff"} and not is_all_runs_sum(path))
    else:
        paths = [product.path for product in session.artifacts.require("source_products")
                 if not product.aggregate and not is_all_runs_sum(product.path)]
    if index < 0 or index >= len(paths):
        raise ValueError(f"Preview frame must be between 0 and {len(paths) - 1}; discover data first.")
    path = Path(paths[index])
    original = np.asarray(tifffile.imread(path), dtype=np.float32)
    state = None
    if session.config.get('workflow',{}).get('scientific_policy')=='v3':
        from ..handover import read_pixel_states
        state=read_pixel_states(path,original)
        _,_,masked,invalid=pixel_support(original,state)
        original[invalid | masked]=np.nan
    settings = filter_settings(session.section_config("images"))
    filtered, mask, stats, _ = filter_footprint_frame(original, state, **{k: v for k, v in settings.items() if k != "enabled"})
    return path, original, filtered, mask, stats


def _write_filtered_tiff(path, array, source, timestamp):
    """Keep acquisition/beam/calibration tags and pixel spacing on derived TIFFs."""
    with tifffile.TiffFile(source) as tif:
        page = tif.pages[0]
        tags = []
        for code in (65000, 65001, 65002, 65003, 65004):
            if code in page.tags:
                tag = page.tags[code]
                tags.append((code, tag.dtype, tag.count, tag.value, False))
        if 65002 not in page.tags and isinstance(timestamp, datetime):
            tags.append((65002, "s", 0, timestamp.strftime("%Y-%m-%d %H:%M:%S"), False))
        kwargs = {}
        for tag_name, key in (("DateTime", "datetime"), ("ResolutionUnit", "resolutionunit")):
            if tag_name in page.tags:
                kwargs[key] = page.tags[tag_name].value
        if "XResolution" in page.tags and "YResolution" in page.tags:
            kwargs["resolution"] = (page.tags["XResolution"].value, page.tags["YResolution"].value)
        # Prefix rather than append: a JSON-shaped source description followed
        # by free text makes tifffile attempt to decode invalid shaped metadata.
        description = "WhiteSpotFilter: bright outliers replaced with local median\n" + (page.description or "")
    from .. import dose_normalization as dose_contract
    recorded_basis=dose_contract.image_basis(source) if dose_contract.advertises_new_input(source) else {}
    if dose_contract.FIELD in recorded_basis:
        description=json.dumps({'WhiteSpotFilter':'bright outliers replaced with local median',
            'AcquisitionTime':timestamp.isoformat() if isinstance(timestamp,datetime) else None,
            'normalization_basis':dose_contract.image_metadata(recorded_basis)})
    tifffile.imwrite(path, array, metadata=None, description=description, extratags=tags, **kwargs)


def _filter_loaded_images(session, images, paths, times, settings):
    root = Path(session.artifacts.require("results_dir"))
    output = root / "images" / "white_spot_filtered_frames"
    destinations = [output / f"{i:05d}_{Path(path).stem}_despotted.tiff" for i, path in enumerate(paths)]
    if output.exists() and set(output.glob("*.tiff")) - set(destinations):
        raise ValueError("Filtered-frame inputs changed. Use a new Analysis name to preserve existing results.")
    output.mkdir(parents=True, exist_ok=True)
    records = []
    filtered = []
    for original, source, timestamp, destination in zip(images, paths, times, destinations):
        array, _, stats = remove_white_spots(original, **{k: v for k, v in settings.items() if k != "enabled"})
        _write_filtered_tiff(destination, array, source, timestamp)
        filtered.append(array)
        source_stat = Path(source).stat()
        records.append({"source": str(source), "output": str(destination),
                        "acquisition_time": timestamp.isoformat() if isinstance(timestamp, datetime) else None,
                        "source_size": source_stat.st_size, "source_mtime_ns": source_stat.st_mtime_ns,
                        **stats})
    report = root / "processing" / "white_spot_filter.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    total = sum(row["replaced_pixels"] for row in records)
    report.write_text(json.dumps({
        "algorithm": "local_median_bright_outliers_v1", "inspired_by": "pyerre/proc_functions/filters.py:ro_filter_2D",
        "created_at": datetime.now(timezone.utc).isoformat(), "settings": settings,
        "stage": "after_selected_corrections_before_crop_and_merge",
        "frame_count": len(records), "replaced_pixels": total, "frames": records,
    }, indent=2), encoding="utf-8")
    message = f"White-spot filter replaced {total} pixel(s) in {len(records)} TIFF(s); report: {report}."
    if any(row["replaced_fraction"] > 0.01 for row in records):
        message += " WARNING: over 1% replaced in at least one frame; preview and consider a higher threshold."
    print(message)
    return filtered, [str(path) for path in destinations], report, message


def _source_product_time(dataset, product, tpx_time=2.0, metadata_only=False):
    module = backends.nci_data()
    run = dataset.run(product.run)
    if run is not None:
        windows = module.get_exposure_windows(
            tpx_folder=str(run.tpx3_dir) if run.tpx3_dir and not metadata_only else None,
            metadata_dir=str(run.metadata_dir) if run.metadata_dir else None,
            tpx_time=tpx_time,
        )
        if windows:
            return module.mean_exposure_midpoint(windows)
    if metadata_only:
        from ..image_io import read_image
        return read_image(product.path)[1]["timestamp"]
    return module._source_image_datetime(str(product.path))


def _validate_camera_application_lineage(session, evidence, original_selected, selected,
                                         selected_indices, records, failed, allow_partial):
    """Bind actual corrected/BG contributors to approved original acquisition slots.

    Partial processing is admitted only when each missing stage input has an
    explicit failure record. A successful output silently omitted from the
    selected list, duplicate slots, and basename-only aliases are ambiguous.
    """
    from ..time_contract import ContractError
    def identity(path):return str(Path(path).expanduser().resolve())
    def reject(message):raise ContractError('CAMERA_MASK_LINEAGE_INVALID', message)
    approved=evidence['sources']
    originals=[identity(row['path']) for row in approved]
    if [identity(path) for path in original_selected]!=originals or len(set(originals))!=len(originals):
        reject('The processing inventory must retain the exact approved ordered original reconstructed sources.')
    if (any(not isinstance(index,int) or isinstance(index,bool) or not 0<=index<len(originals) for index in selected_indices)
            or len(set(selected_indices))!=len(selected_indices)):
        reject('Every selected corrected frame must have one unique in-range original acquisition slot.')
    artifacts=session.artifacts
    lineage=dict(zip(originals,range(len(originals))))
    correction=(artifacts.get('correction_result') or {}).get('source_inventory') or {}
    background=artifacts.get('background_result') or {}
    def stage(inventory, previous, label):
        inputs=[identity(path) for path in inventory.get('selected_sources',[])]
        if inputs!=list(previous):reject(label+' input selection differs from the declared upstream output lineage.')
        successes=[identity(path) for path in inventory.get('successful_sources',[])]
        outputs=[identity(path) for path in inventory.get('successful_outputs',[])]
        failures=inventory.get('failed_sources') or []
        if len(successes)!=len(outputs) or len(set(successes))!=len(successes) or len(set(outputs))!=len(outputs):
            reject(label+' successful source/output mapping is incomplete or duplicated.')
        failed_inputs=[]
        for failure in failures:
            if not isinstance(failure,dict) or not failure.get('source') or not failure.get('reason') or not failure.get('code'):
                reject(label+' omissions need explicit source, reason and code audit records.')
            failed_inputs.append(identity(failure['source']))
        if (len(set(failed_inputs))!=len(failed_inputs) or set(successes)&set(failed_inputs)
                or set(successes)|set(failed_inputs)!=set(inputs)):
            reject(label+' successful and audited failed inputs must partition the original selected inputs.')
        if failed_inputs and not allow_partial:reject(label+' omissions require explicit partial-processing authorization.')
        return {output:previous[source] for source,output in zip(successes,outputs)}
    if correction:
        lineage=stage(correction,lineage,'Correction')
    if background:
        # The BG implementation moves pre-BG frames into this fixed result-local
        # directory when it reuses the correction output directory. No arbitrary
        # same-basename pathname is a valid relocation.
        relocated={}
        background_inputs=[identity(path) for path in background.get('selected_sources',[])]
        root=Path(artifacts.require('results_dir')).resolve()
        for output,index in lineage.items():
            alternate=identity(root/'processing/intermediate/beam_ob_corrected'/Path(output).name)
            chosen=output if output in background_inputs else alternate
            if chosen!=output and (chosen not in background_inputs
                    or Path(output).parent!=Path(artifacts.require('analysis_image_dir')).resolve()):
                reject('Background input relocation does not match the audited native-frame route.')
            relocated[chosen]=index
        lineage=stage(background,relocated,'Background')
    chosen=[identity(path) for path in selected]
    if len(set(chosen))!=len(chosen) or set(chosen)!=set(lineage):
        reject('Actual image inputs must equal the exact successful processing output inventory.')
    for path,index in zip(chosen,selected_indices):
        if lineage[path]!=index:reject('A selected image is associated with a different approved original acquisition slot.')
    record_paths=[identity(record['path']) for record in records]
    if len(set(record_paths))!=len(record_paths):reject('Loaded image records duplicate a processing output.')
    omitted=set(chosen)-set(record_paths)
    audited={identity(row['source']) for row in failed if isinstance(row,dict) and row.get('source') and row.get('reason') and row.get('code')}
    if omitted and (not allow_partial or not omitted<=audited):
        reject('Unreadable processing outputs need explicit partial authorization and an omission audit.')
    for record in records:
        path=identity(record['path']);index=record['selected_index']
        if path not in lineage or not isinstance(index,int) or lineage[path]!=index:
            reject('Loaded image records do not retain their approved original acquisition slots.')
        record['original_source']=originals[index]
        record['original_source_sha256']=approved[index]['sha256']


def _reconcile_v3_image_inventory(session, config):
    """Read and reconcile selected sources without changing files or artifacts."""
    from ..image_io import read_image
    from ..handover import file_digest
    from ..pixel_states import read_pixel_states
    from ..prepared_inputs import verify_input_content_records
    from ..beam_contract import canonical_windows, exposure_centroid
    from ..time_contract import normalize_timestamp
    artifacts = session.artifacts
    source_inventory = dict(artifacts.get('source_inventory') or {})
    allow_partial = bool(config.get('allow_partial', False) or session.config.get('corrections',{}).get('allow_partial', False)
                         or session.config.get('background',{}).get('allow_partial', False))
    if source_inventory.get('publication_allowed') is False and not allow_partial:
        raise ValueError('SOURCE_INVENTORY_INCOMPLETE: selected correction sources failed; no strict publication is allowed.')
    exact = artifacts.get('analysis_image_paths')
    if exact is None:
        exact = artifacts.get('corrected_image_paths')
    if session.config.get('workflow',{}).get('role') == 'processing':
        if session.config.get('background',{}).get('enabled',False) and artifacts.get('analysis_image_paths') is None:
            raise ValueError('BACKGROUND_REQUIRED: run the enabled background correction before loading derived images.')
        if session.config.get('corrections',{}).get('enabled',False) and exact is None:
            raise ValueError('CORRECTIONS_REQUIRED: run enabled corrections before loading derived images.')
    products = [product for product in artifacts.require('source_products') if not product.aggregate and not is_all_runs_sum(product.path)]
    selected = list(exact) if exact is not None else [product.path for product in products]
    from .. import dose_normalization as dose_contract
    if not selected:
        raise ValueError('SOURCE_INVENTORY_EMPTY: no selected frame sources.')
    quantity = dict(artifacts.get('image_quantity') or {'kind':config.get('quantity_kind','unknown'), 'unit':config.get('unit','')})
    frame_merge = int(config.get('frames_per_merge',1))
    if frame_merge < 1:
        raise ValueError('frames_per_merge must be a positive integer.')
    zero_policy = config.get('zero_policy', 'valid')
    if zero_policy not in {'valid', 'legacy_zero_invalid'}:
        raise ValueError('ZERO_POLICY_INVALID: Choose valid or legacy_zero_invalid.')
    # Corrections/BG contain only successful outputs. Recover their acquisition
    # slots before grouping, including failures that produced no current TIFF.
    correction_inventory = artifacts.get('correction_result', {}).get('source_inventory', {})
    basis_inventory = correction_inventory or source_inventory
    original_selected = list(basis_inventory.get('selected_sources') or selected)
    slot_by_source = {str(Path(path)): index for index, path in enumerate(original_selected)}
    slot_by_output = {Path(output).name: slot_by_source[str(Path(source))]
        for source, output in zip(basis_inventory.get('successful_sources', []), basis_inventory.get('successful_outputs', []))
        if str(Path(source)) in slot_by_source}
    for failure in basis_inventory.get('failed_sources', []):
        if failure.get('expected_output') and str(Path(failure['source'])) in slot_by_source:
            slot_by_output[Path(failure['expected_output']).name] = slot_by_source[str(Path(failure['source']))]
    selected_indices = [slot_by_output.get(Path(path).name, slot_by_source.get(str(Path(path)))) for path in selected]
    if any(index is None for index in selected_indices):
        raise ValueError('SOURCE_METADATA_ALIGNMENT_REQUIRED: selected outputs must map to acquisition slots.')
    details = artifacts.get('background_result') if artifacts.get('analysis_image_paths') is not None else artifacts.get('correction_result')
    details = details or {}
    supplied_states = details.get('image_pixel_states') if details.get('image_pixel_states') is not None else artifacts.get('source_image_pixel_states',artifacts.get('image_pixel_states'))
    supplied_windows = details.get('image_exposure_windows') if details.get('image_exposure_windows') is not None else artifacts.get('source_image_exposure_windows',artifacts.get('image_exposure_windows'))
    logs = artifacts.get('correction_result',{}).get('beam_log',[])
    by_name = {row.get('corrected_filename'):row for row in logs}
    for name,payload in (('pixel states',supplied_states),('exposure windows',supplied_windows)):
        if payload is not None and len(payload)!=len(selected):
            from ..time_contract import ContractError
            raise ContractError('SOURCE_METADATA_ALIGNMENT_REQUIRED',f'{name} must align with exact selected paths.')
    records, failed = [], list(source_inventory.get('failed_sources') or [])
    dataset = artifacts.require('dataset')
    timezone_name = config.get('timestamp_timezone') or session.config.get('corrections',{}).get('timestamp_timezone') or session.config.get('timing',{}).get('acquisition_timezone') or None
    folds = config.get('timestamp_folds') or {}
    for index, source in enumerate(selected):
        path = Path(source)
        source_content=[]
        beam_evidence={}
        try:
            # Readiness stays read-only. Verify the source identity on both
            # sides of decoding, and bind exactly the mask bytes actually read.
            source_content=[{'role':'raw_sample' if exact is None else 'selected_input',
                'path':str(path.resolve()),'sha256':file_digest(path)}]
            row = by_name.get(path.name,{})
            stamp = row.get('time')
            source_index=selected_indices[index]
            fold = folds.get(source_index,folds.get(str(source_index))) if isinstance(folds,dict) else folds[source_index] if folds else None
            windows = supplied_windows[index] if supplied_windows is not None else row.get('exposure_windows') or []
            if not windows and exact is None:
                product = next((item for item in products if Path(item.path)==path),None)
                run = dataset.run(product.run) if product is not None else None
                if run is not None and sum(item.run==product.run for item in products)==1:
                    windows = backends.nci_data().get_exposure_windows(tpx_folder=None,
                        metadata_dir=str(run.metadata_dir) if run.metadata_dir else None,
                        tpx_time=float(config.get('tpx_time',2)),scientific_policy='v3',source_timezone=timezone_name)
            windows = canonical_windows(windows,source_timezone=timezone_name) if windows else []
            image, info = read_image(path, timestamp_timezone=timezone_name or '', strict_time=stamp is None and not windows, timestamp_fold=fold)
            # Check decoded bytes before another reader can obscure a concurrent
            # replacement with an unrelated TIFF/metadata parsing exception.
            verify_input_content_records(source_content)
            from ..pixel_states import is_beam_disruption, image_beam_evidence
            beam_evidence=image_beam_evidence(path)
            if stamp is not None:
                stamp = normalize_timestamp(stamp, source_timezone=timezone_name)[0]
            else:
                stamp = info['timestamp']
            state,state_content = read_pixel_states(path,image,return_content_records=True)
            source_content.extend(state_content)
            if supplied_states is not None:
                state = {**state,**supplied_states[index]} if isinstance(supplied_states[index],dict) else supplied_states[index]
            eligible, _, _, _ = pixel_support(image,state)
            if not eligible.any() and not (is_beam_disruption(state) and beam_evidence.get('beam_disruption')):
                raise ValueError('WHOLLY_INVALID_FRAME: no eligible pixels in selected source.')
            if zero_policy == 'legacy_zero_invalid' and np.all(np.asarray(image)[eligible] == 0):
                raise ValueError('LEGACY_ZERO_EXCLUDED: explicit legacy policy excludes a wholly zero eligible source.')
            image = np.asarray(image,dtype=float).copy()
            _, _, masked, invalid = pixel_support(image,state)
            image[masked | invalid] = np.nan
            if windows:
                stamp = exposure_centroid(windows)
            verify_input_content_records(source_content)
            records.append({'path':str(path),'image':image,'time':stamp,'state':state,'windows':windows,
                            'timestamp_semantics':'exposure_centroid' if windows else info.get('timestamp_semantics','unknown'),'selected_index':selected_indices[index], 'metadata_index':index,
                            'source_content_records':source_content, 'beam_gap_audits':beam_evidence.get('beam_gap_audits') or ([beam_evidence['beam_gap_audit']] if beam_evidence.get('beam_gap_audit') else []),
                            'ob_footprint':beam_evidence.get('ob_footprint')})
        except Exception as exc:
            # A permissive inventory covers failed payloads, never changed
            # content or broken advertised scientific support/evidence.
            if source_content:
                verify_input_content_records(source_content)
            required_support=bool(beam_evidence.get('validity_required') or beam_evidence.get('beam_disruption')
                or beam_evidence.get('validity_sha256') or beam_evidence.get('beam_gap_audit') or beam_evidence.get('beam_gap_audits'))
            if getattr(exc,'code',None)=='SOURCE_STATE_INVALID' and required_support:
                raise
            if getattr(exc,'code',None) in {'SOURCE_STATE_REQUIRED','SOURCE_STATE_CHANGED',
                    'BEAM_DISRUPTION_EVIDENCE_INVALID','BEAM_EVENT_TIMING_UNKNOWN','BEAM_EVENT_TIMING_INVALID','DOSE_CONTRACT_INVALID','OB_FOOTPRINT_SUPPORT_INVALID',
                    'TIMEZONE_REQUIRED','TIMEZONE_INVALID','DST_AMBIGUOUS','DST_NONEXISTENT','DST_FOLD_INVALID','EXPOSURE_WINDOW_INVALID','EXPOSURE_WINDOWS_OVERLAP','EXPOSURE_DURATION_MISMATCH','SOURCE_CONTENT_CHANGED'}:
                raise
            failed.append({'source':str(path),'reason':str(exc),'code':getattr(exc,'code',str(exc).split(':',1)[0])})
            if not allow_partial:
                from ..time_contract import ContractError
                raise ContractError('SOURCE_INVENTORY_INCOMPLETE',f'Cannot load selected source {path}: {exc}',
                    selected_sources=list(map(str,selected)),failed_sources=failed,status='incomplete',publication_allowed=False) from exc
    if not records:
        raise ValueError('SOURCE_INVENTORY_EMPTY: no successful selected frames.')
    # Compare actual contributors outside the per-file failure handler. Corrupt
    # payloads retain their selected slots/failures, while a valid but incompatible
    # advertised contract cannot be demoted to an allowed partial exclusion.
    loaded_dose_basis=dose_contract.check_images([record['path'] for record in records])
    if frame_merge>1:
        dose_contract.guard_temporal_sum(config.get('merge_method','mean'),
            normalization_basis=artifacts.get('normalization_basis') or loaded_dose_basis)
    if loaded_dose_basis:
        trusted={'kind':loaded_dose_basis.get('quantity_kind','unknown'),'unit':loaded_dose_basis.get('unit','')}
        if quantity.get('kind','unknown') not in {'unknown',trusted['kind']} or quantity.get('unit','') not in {'',trusted['unit']}:
            raise ValueError('DOSE_QUANTITY_MISMATCH: explicit quantity/unit contradicts the recorded reference-minute basis.')
        quantity=trusted
    method=validate_reducer(config.get('merge_method','mean'),quantity.get('kind'),strict_quantity=frame_merge>1)
    if len({record['image'].shape for record in records}) != 1:
        raise ValueError('Selected image shapes differ.')
    records.sort(key=lambda record:record['selected_index'])
    from ..preflight import validate_camera_hot_pixel_scope
    camera = validate_camera_hot_pixel_scope(session.config, dataset=dataset, products=products,
        experiment=artifacts.get('experiment'))
    camera_evidence = None
    if camera is not None:
        camera_mask, camera_evidence = camera
        _validate_camera_application_lineage(session,camera_evidence,original_selected,selected,
            selected_indices,records,failed,allow_partial)
        fixed_mask = np.asarray(camera_mask, dtype=bool)
        from ..time_contract import ContractError
        if fixed_mask.shape != records[0]['image'].shape:
            raise ContractError('CAMERA_MASK_GRID_MISMATCH', 'Approved camera coordinates do not match the native processing grid.')
        frame_only_coordinates = camera_evidence.get('frame_only_coordinates_yx', {})
        changed = []
        for record in records:
            image, state = record['image'], record['state']
            coordinates = frame_only_coordinates.get(str(record['selected_index']), [])
            camera_mask = fixed_mask.copy()
            if coordinates:
                y, x = np.asarray(coordinates, dtype=np.intp).T
                camera_mask[y, x] = True
            eligible, imputed, masked, invalid = pixel_support(image, state)
            record['original_state'] = state
            record['supported_before_camera_mask'] = bool(eligible.any())
            original_signal = float(np.sum(image[eligible], dtype=np.float64))
            removed_signal = float(np.sum(image[eligible & camera_mask], dtype=np.float64))
            changed.append({'source':record['path'], 'original_source':record['original_source'],
                'original_source_sha256':record['original_source_sha256'],'selected_source_index':record['selected_index'],
                'newly_excluded_measured_pixels':int((eligible & ~imputed & camera_mask).sum()),
                'eligible_pixels_before':int(eligible.sum()), 'eligible_pixels_after':int((eligible & ~camera_mask).sum()),
                'geometric_excluded_pixels':int(camera_mask.sum()), 'nominal_pixels':int(image.size),
                **({'fixed_excluded_pixels':int(fixed_mask.sum()),
                    'additional_frame_excluded_pixels':int((camera_mask & ~fixed_mask).sum())}
                   if frame_only_coordinates else {}),
                'removed_signal':removed_signal, 'original_eligible_signal':original_signal,
                'removed_signal_fraction':removed_signal / original_signal if original_signal else None})
            record['state'] = {**(state if isinstance(state, dict) else {}),
                'invalid':invalid, 'imputed':imputed, 'masked_out':masked | camera_mask,
                'reason_CAMERA_HOT_PIXEL':camera_mask}
            footprint = ob_masks(state, image.shape)
            if footprint is not None:
                first, first_imputed = first_control(image, state, footprint)
                kept = eligible & ~camera_mask
                record['state'].update(footprint_state(target_area(state, footprint), np.where(~(masked | camera_mask), first, np.nan),
                    first_imputed, kept & footprint['ob_measured'], kept & footprint['ob_extrapolated'],
                    externally_checked=footprint['ob_externally_checked']))
            image[camera_mask] = np.nan
        camera_evidence = {**camera_evidence, 'application':{
            'stage':'after_correction_before_gamma_crop_merge', 'reason':'CAMERA_HOT_PIXEL',
            'quantity':quantity, 'frames':changed}}
    groups = [[i for i, record in enumerate(records) if start <= record['selected_index'] < start + frame_merge]
              for start in range(0, len(original_selected), frame_merge)]
    return {'records':records,'failed':failed,'selected':selected,'quantity':quantity,'method':method,
            'frame_merge':frame_merge,'source_inventory':source_inventory,'allow_partial':allow_partial,
            'original_selected':original_selected, 'groups':groups,
            'camera_hot_pixel_mask':camera_evidence,
            'normalization_basis':artifacts.get('normalization_basis') or loaded_dose_basis}


def _validate_reconciled_image_declarations(inventory, config):
    """Validate every operation that could otherwise fail after an audit save."""
    from ..time_contract import ContractError
    from ..beam_contract import canonical_windows, exposure_centroid
    records=inventory['records'];frame_merge=inventory['frame_merge']
    weights=config.get('exposure_weights') or []
    if weights:
        try:
            valid_weights=len(weights)==len(inventory['original_selected']) and all(not isinstance(value,bool) and np.isfinite(float(value)) and float(value)>0 for value in weights)
        except (TypeError,ValueError):
            valid_weights=False
        if not valid_weights:
            raise ContractError('EXPOSURE_WEIGHTS_REQUIRED','Positive finite exposure weights must align with the original exact selected source inventory, including explicit exclusions.')
        weights=[float(weights[record['selected_index']]) for record in records]
    policy=config.get('merge_timestamp_policy','index')
    if policy not in {'index','legacy_middle','exposure_centroid'}:
        raise ContractError('MERGE_TIMESTAMP_POLICY_INVALID','Choose index, exposure_centroid, or explicit legacy_middle.')
    if config.get('white_spot_enabled',False):
        filter_settings(config)
    crop=config.get('crop_roi') or {}
    shape=records[0]['image'].shape
    if all(crop.get(key) is not None for key in ('r0','x0','y0')):
        radius,x0,y0=(int(crop[key]) for key in ('r0','x0','y0'))
        if radius<=0:
            raise ContractError('INVALID_ROI','Crop radius must be positive.')
        shape=records[0]['image'][max(0,y0-radius):y0+radius,max(0,x0-radius):x0+radius].shape
        if not all(shape):
            raise ContractError('INVALID_ROI','Crop contains no image pixels.')
    spatial_factor=int(config.get('spatial_pixel_merge',1))
    if spatial_factor<1 or min(shape)<spatial_factor:
        raise ContractError('SPATIAL_FACTOR_INVALID','Spatial merge factor must be positive and no larger than the selected image/crop.')
    if inventory.get('camera_hot_pixel_mask'):
        for record in records:
            image, state = record['image'], record['state']
            eligible = pixel_support(image, state)[0]
            if all(crop.get(key) is not None for key in ('r0','x0','y0')):
                eligible = eligible[max(0,y0-radius):y0+radius,max(0,x0-radius):x0+radius]
            height, width = eligible.shape
            eligible = eligible[:height-height % spatial_factor,:width-width % spatial_factor]
            if record.get('supported_before_camera_mask') and not eligible.any():
                raise ContractError('CAMERA_MASK_EMPTY_SUPPORT', 'The approved camera mask and crop/bin geometry empty an otherwise supported frame; choose a different processing alternative or review the mask.')
    planned_times=[]
    if frame_merge>1:
        for indices in inventory['groups']:
            group=[records[index] for index in indices]
            if not group:
                continue
            from ..reducers import area_support
            areas=np.asarray([area_support(record['image'],record['state'])[0] for record in group])
            if np.any(np.ptp(areas,axis=0)>1e-12):
                raise ContractError('GEOMETRIC_MASK_MISMATCH','Selected temporal frames must represent the same geometric pixel areas.')
            if all(record['windows'] for record in group):
                windows=canonical_windows([window for record in group for window in record['windows']])
                planned_times.append(exposure_centroid(windows))
            else:
                # This helper performs no filtering/reduction/export, only time arithmetic.
                try:
                    planned_times.append(backends.nci_plots()._merged_representative_time([record['time'] for record in group],
                        exposure_weights=[weights[index] for index in indices] if weights else None,timestamp_policy=policy))
                except ValueError as exc:
                    raise ContractError(str(exc).split(':',1)[0],str(exc)) from exc
    else:
        planned_times=[record['time'] for record in records]
    inventory['weights']=weights
    return planned_times


def validate_image_declarations(session, config=None):
    """Read-only runtime validation before snapshots, filtering or publication.

    This shares the exact inventory and declarations with ImageLoadSection;
    it never dispatches a section, creates a directory, or mutates artifacts.
    Missing exposure support may use the explicit index policy. A requested
    centroid requires actual windows or declared weights and trusted times.
    """
    config=session.config.get('images',{}) if config is None else config
    inventory=_reconcile_v3_image_inventory(session,config)
    times=_validate_reconciled_image_declarations(inventory,config)
    return {'selected_sources':list(map(str,inventory['selected'])),
        'successful_sources':[record['path'] for record in inventory['records']],
        'failed_sources':inventory['failed'],'representative_times':times,
        'quantity':inventory['quantity'],'read_only':True,
        **({'camera_hot_pixel_mask':inventory['camera_hot_pixel_mask']} if inventory.get('camera_hot_pixel_mask') else {})}


def _load_v3_images(session, config):
    """Reconcile and validate everything before any derived-image writes."""
    from ..handover import file_digest
    from ..beam_contract import canonical_windows, exposure_centroid
    inventory=_reconcile_v3_image_inventory(session,config)
    _validate_reconciled_image_declarations(inventory,config)
    normalization_basis=inventory['normalization_basis']
    artifacts=session.artifacts
    records,failed,selected=(inventory[key] for key in ('records','failed','selected'))
    quantity,method,frame_merge=(inventory[key] for key in ('quantity','method','frame_merge'))
    source_inventory,allow_partial=inventory['source_inventory'],inventory['allow_partial']
    source_content_records=list(artifacts.get('source_content_records',[]))+[
        row for record in records for row in record['source_content_records']]
    camera_evidence=inventory.get('camera_hot_pixel_mask')
    if camera_evidence:
        source_content_records.extend(camera_evidence.get('source_content_records', []))
        source_content_records.append({'role':'approved_camera_hot_pixel_mask',
            'path':str(Path(config['camera_hot_pixel_mask_path']).resolve()),
            'sha256':config['camera_hot_pixel_mask_sha256']})
    images=[record['image'] for record in records];times=[record['time'] for record in records]
    paths=[record['path'] for record in records];states=[record['state'] for record in records]
    source_groups=[[{'source_name':Path(record['path']).name,'sha256':file_digest(record['path']),
        'selected_source_index':record['selected_index'],
        **({'ob_footprint':record['ob_footprint']} if record.get('ob_footprint') else {}),
        **({'beam_gap_audits':record['beam_gap_audits']} if record.get('beam_gap_audits') else {})}] for record in records]
    windows=[record['windows'] for record in records];semantics=[record['timestamp_semantics'] for record in records]
    source_count=len(images)
    original_states=[record.get('original_state',record['state']) for record in records];original_windows=list(windows)
    report=None;filter_message=''
    if config.get('white_spot_enabled',False):
        settings=filter_settings(config)
        filtered=[];changed_records=[]
        for image,state,path in zip(images,states,paths):
            output,changed,stats,footprint=filter_footprint_frame(image,state,**{key:value for key,value in settings.items() if key!='enabled'})
            _,imputed,masked,invalid=pixel_support(image,state)
            output[invalid | masked]=np.nan
            states[len(filtered)]={**state,**footprint,'imputed':imputed | changed,'imputed_white_spot':changed,'invalid':invalid,'masked_out':masked}
            filtered.append(output);changed_records.append({'source':path,'changed_yx':np.argwhere(changed).tolist(),**stats})
        images=filtered
        # Audit follows completed inventory reconciliation; no invalid pixel is repaired.
        from ..handover import atomic_json
        report=Path(artifacts.require('results_dir'))/'processing/white_spot_filter.json'
        atomic_json(report,{'settings':settings,'frames':changed_records,'stage':'after_correction_before_crop_merge'})
        filter_message=f"White-spot filter imputed {sum(row['replaced_pixels'] for row in changed_records)} pixels."
    crop=config.get('crop_roi') or {}
    if all(crop.get(key) is not None for key in ('r0','x0','y0')):
        radius,x0,y0=(int(crop[key]) for key in ('r0','x0','y0'))
        if radius<=0:
            raise ValueError('Crop radius must be positive.')
        ys=slice(max(0,y0-radius),y0+radius);xs=slice(max(0,x0-radius),x0+radius)
        images=[image[ys,xs] for image in images]
        states=[{key:np.asarray(value)[ys,xs] for key,value in state.items()} for state in states]
        if any(not image.size for image in images):
            raise ValueError('Crop contains no image pixels.')
    counts=[];temporal_group_inventory=[]
    for image,state in zip(images,states):
        eligible,imputed,_,_=pixel_support(image,state)
        counts.append({'nominal_count':1,'valid_count':eligible.astype(int),'imputed_count':(eligible&imputed).astype(int)})
    if frame_merge>1:
        merged_images=[];merged_states=[];merged_times=[];merged_windows=[];merged_counts=[];merged_semantics=[];merged_groups=[]
        weights=inventory['weights']
        timestamp_policy=config.get('merge_timestamp_policy','index')
        for group_index,indices in enumerate(inventory['groups']):
            start=group_index*frame_merge
            end=min(start+frame_merge,len(inventory['original_selected']))
            temporal_group_inventory.append({'selected_group_index':group_index,
                'selected_source_indices':list(range(start,end)),
                'successful_source_indices':[records[index]['selected_index'] for index in indices],
                'status':'failed' if not indices else 'partial' if len(indices)<end-start else 'complete',
                'output_index':len(merged_images) if indices else None})
            if not indices:
                continue  # No derived observation is invented for a wholly failed group.
            group_images=[images[index] for index in indices];group_states=[states[index] for index in indices]
            group_times=[times[index] for index in indices]
            result,state=aggregate_frames(group_images,group_states,method,quantity_kind=quantity.get('kind'),nominal_count=end-start)
            if len(indices)<end-start:
                state['reason_SOURCE_UNAVAILABLE']=np.ones(result.values.shape,bool)
            group_windows=[window for index in indices for window in windows[index]]
            all_windows=all(windows[index] for index in indices)
            if all_windows:
                group_windows=canonical_windows(group_windows)
                time=exposure_centroid(group_windows);meaning='exposure_centroid'
            elif weights:
                time=backends.nci_plots()._merged_representative_time(group_times,exposure_weights=[weights[index] for index in indices],timestamp_policy='exposure_centroid')
                meaning='exposure_weighted_trusted_representative_times'
            else:
                time=backends.nci_plots()._merged_representative_time(group_times,timestamp_policy=timestamp_policy)
                meaning='index_only_unknown_exposure_support' if time is None else 'explicit_legacy_middle'
                group_windows=[]
            merged_images.append(result.values);merged_states.append(state);merged_times.append(time);merged_windows.append(group_windows)
            merged_counts.append({'nominal_count':result.nominal_count,'valid_count':result.valid_count,'imputed_count':result.imputed_count})
            merged_semantics.append(meaning)
            observed={records[index]['selected_index']:source_groups[index][0] for index in indices}
            merged_groups.append([observed.get(index,{'source_name':Path(inventory['original_selected'][index]).name,
                'selected_source_index':index,'status':'failed'}) for index in range(start,end)])
        images,states,times,windows,counts,semantics=merged_images,merged_states,merged_times,merged_windows,merged_counts,merged_semantics
        source_groups=merged_groups
        paths=[f'merged_{index:05d}' for index in range(len(images))]
        if method=='sum':
            quantity={**quantity,'aggregation':'temporal_sum','source_kind':quantity.get('kind'),'unit':quantity.get('unit',''),
                      'label':'aggregate '+quantity.get('kind','counts')}
    spatial_factor=int(config.get('spatial_pixel_merge',1))
    if spatial_factor>1:
        spatial=[spatial_average(image,state,spatial_factor,count) for image,state,count in zip(images,states,counts)]
        images,states,counts=map(list,zip(*spatial))
    inventory={**source_inventory,'selected_sources':list(map(str,inventory['original_selected'])),
        'source_content_records':source_content_records,
        'loaded_sources':[record['path'] for record in records],'failed_sources':failed,
        'status':'incomplete' if failed or source_inventory.get('status')=='incomplete' else 'complete',
        'allow_partial':allow_partial,'publication_allowed':not failed or allow_partial}
    if temporal_group_inventory:
        inventory['temporal_groups']=temporal_group_inventory
    bounds=[(min(window['start'] for window in group),max(window['end'] for window in group)) if group else None for group in windows]
    return SectionOutcome('images',SectionState.COMPLETED,
        f"Loaded {len(images)} image(s); source inventory {inventory['status']}. {filter_message}".strip(),
        {'image_stack':images,'image_times':times,'image_paths':paths,'source_tiff_count':source_count,
         'image_pixel_states':states,'image_contributor_counts':counts,'image_exposure_windows':windows,
         'image_exposure_bounds':bounds,'image_timestamp_semantics':semantics,'image_quantity':quantity,
         'source_image_pixel_states':original_states,'source_image_exposure_windows':original_windows,
         'source_inventory':inventory,'white_spot_report':report,'image_source_groups':source_groups,
         'source_content_records':source_content_records,
         **({'camera_hot_pixel_mask':camera_evidence} if camera_evidence else {}),
         **({'normalization_basis':normalization_basis} if normalization_basis else {}),
         'nci_calibrated':quantity.get('kind')=='calibrated_thickness','image_unit':quantity.get('unit','')})


class ImageLoadSection(PipelineSection):
    id = "images"
    title = "Image products"
    requires = ("dataset", "source_products")
    optional_inputs = ("processed_image_dir", "analysis_image_dir", "corrected_image_paths", "analysis_image_paths",
                       "image_pixel_states", "image_exposure_windows", "source_inventory", "image_quantity")
    produces = ("image_times", "image_stack", "image_paths", "source_tiff_count", "white_spot_report", "image_exposure_bounds", "image_pixel_states", "image_contributor_counts",
                "image_exposure_windows", "image_timestamp_semantics", "image_quantity", "image_source_groups", "source_inventory",
                "source_image_pixel_states", "source_image_exposure_windows", "normalization_basis", "image_unit", "camera_hot_pixel_mask")

    def run(self, session, config):
        from ..preflight import validate_camera_hot_pixel_scope
        validate_camera_hot_pixel_scope(session.config, dataset=session.artifacts.get('dataset'),
            products=session.artifacts.get('source_products'), experiment=session.artifacts.get('experiment'))
        from .. import dose_normalization as dose_contract
        if int(config.get('frames_per_merge',1))>1:
            paths=session.artifacts.get('analysis_image_paths') or session.artifacts.get('corrected_image_paths') or [p.path for p in session.artifacts.get('source_products',[])]
            dose_contract.guard_temporal_sum(config.get('merge_method','mean'),
                normalization_basis=session.artifacts.get('normalization_basis'),paths=paths)
        if session.config.get("workflow",{}).get("scientific_policy") == "v3":
            return _load_v3_images(session,config)
        dataset = session.artifacts.require("dataset")
        chosen_dir = session.artifacts.get("analysis_image_dir") or session.artifacts.get("processed_image_dir")
        crop = config.get("crop_roi") or {}
        r0, x0, y0 = crop.get("r0"), crop.get("x0"), crop.get("y0")
        filtering = bool(config.get("white_spot_enabled", False))
        processing = session.config.get("workflow", {}).get("role") == "processing"
        if processing and session.section_config("background").get("enabled", False) and not session.artifacts.has("analysis_image_dir"):
            raise ValueError("Background correction is enabled. Run Background correction before publishing images, or disable it.")
        settings = filter_settings(config) if filtering else None
        legacy_selected,legacy_failed=None,[]
        if chosen_dir is not None and processing:
            from ..image_io import read_image, natural_key
            records = []
            for path in sorted(Path(chosen_dir).iterdir(), key=natural_key):
                if path.suffix.lower() not in {".tif", ".tiff"} or is_all_runs_sum(path):
                    continue
                array, info = read_image(path, timestamp_timezone="")
                records.append((info["timestamp"], array, str(path)))
            times, images, paths = map(list, zip(*records)) if records else ([], [], [])
            # Correction TIFFs use historical local-naive tags. Prefer the
            # correction log, whose timestamp origin is validated JSON metadata.
            logs = session.artifacts.get("correction_result", {}).get("beam_log", [])
            by_name = {row["corrected_filename"]: row for row in logs}
            for i, path in enumerate(paths):
                row = by_name.get(Path(path).name, {})
                if row.get("exposure_window_count", 0) and row.get("time") is not None:
                    times[i] = row["time"]
        elif chosen_dir is not None:
            times, images, paths = backends.nci_plots().load_corrected_images_with_time(
                str(chosen_dir)
            )
        else:
            records = []
            legacy_selected=[]
            for product in session.artifacts.require("source_products"):
                if product.aggregate or is_all_runs_sum(product.path):
                    continue
                legacy_selected.append(str(product.path))
                try:
                    image = np.asarray(tifffile.imread(product.path), dtype=np.float32)
                except Exception as exc:
                    if config.get("skip_unreadable", True):
                        legacy_failed.append({'source':str(product.path),'reason':str(exc),'code':getattr(exc,'code','SOURCE_UNREADABLE')})
                        continue
                    raise ValueError(f"Cannot read {product.path}: {exc}") from exc
                if image.ndim != 2:
                    raise ValueError(f"Expected a 2D TIFF, got {image.shape}: {product.path}")
                timestamp = _source_product_time(dataset, product, float(config.get("tpx_time", 2)), processing)
                if processing and isinstance(timestamp, datetime) and timestamp.tzinfo is not None:
                    timestamp = timestamp.astimezone().replace(tzinfo=None)
                records.append((timestamp, image, str(product.path)))
            records.sort(key=lambda row: row[0] if isinstance(row[0], datetime) else datetime.min)
            times = [row[0] for row in records]
            images = [row[1] for row in records]
            paths = [row[2] for row in records]
        if not images:
            raise ValueError("No readable images were loaded.")
        # This boundary follows actual decoding/selection, outside payload-error
        # handling and before filters/crops/merges can create scientific files.
        legacy_dose_basis=(dose_contract.check_images(paths) if any(dose_contract.advertises_new_input(path) for path in paths) else {})
        legacy_dose_outputs={}
        if legacy_dose_basis:
            if int(config.get('frames_per_merge',1))>1:
                dose_contract.guard_temporal_sum(config.get('merge_method','mean'),normalization_basis=legacy_dose_basis)
            trusted_quantity={'kind':legacy_dose_basis.get('quantity_kind','unknown'),'unit':legacy_dose_basis.get('unit','')}
            inherited_inventory=session.artifacts.get('source_inventory') or {}
            failures=list(inherited_inventory.get('failed_sources') or [])+legacy_failed
            legacy_dose_outputs={'normalization_basis':legacy_dose_basis,'image_quantity':trusted_quantity,
                'image_unit':trusted_quantity['unit'],
                'source_inventory':{**inherited_inventory,
                    'selected_sources':legacy_selected if legacy_selected is not None else inherited_inventory.get('selected_sources',list(map(str,paths))),
                    'successful_sources':list(map(str,paths)),'loaded_sources':list(map(str,paths)),
                    'failed_sources':failures,'status':'incomplete' if failures or inherited_inventory.get('status')=='incomplete' else 'complete',
                    'allow_partial':bool(inherited_inventory.get('allow_partial') or config.get('allow_partial',False) or config.get('skip_unreadable',True)),
                    'publication_allowed':True}}
        exposure_bounds=[None]*len(images)
        if processing:
            if chosen_dir is not None:
                for i,path in enumerate(paths):
                    row=by_name.get(Path(path).name,{})
                    start,end=row.get('exposure_start_utc'),row.get('exposure_end_utc')
                    if start and end: exposure_bounds[i]=(datetime.fromisoformat(start),datetime.fromisoformat(end))
            else:
                products=session.artifacts.require('source_products')
                for i,path in enumerate(paths):
                    product=next((p for p in products if str(p.path)==path),None)
                    run=dataset.run(product.run) if product else None
                    if run is None or sum(p.run==product.run for p in products)!=1: continue
                    windows=backends.nci_data().get_exposure_windows(metadata_dir=str(run.metadata_dir) if run.metadata_dir else None,
                                                                    tpx_folder=None,tpx_time=float(config.get('tpx_time',2)))
                    if windows:
                        exposure_bounds[i]=(min(w['start'] for w in windows),max(w['end'] for w in windows))
        source_tiff_count = len(images)
        report, filter_message = None, ""
        if filtering:
            images, paths, report, filter_message = _filter_loaded_images(session, images, paths, times, settings)
        if None not in (r0, x0, y0):
            r0_i, x0_i, y0_i = int(r0), int(x0), int(y0)
            origin = (max(0, x0_i-r0_i), max(0, y0_i-r0_i))
            cropped = []
            for image in images:
                image = np.asarray(image[origin[1]:y0_i+r0_i, origin[0]:x0_i+r0_i]).view(backends.nci_plots().ImageArray)
                image.crop_origin_xy = origin
                cropped.append(image)
            images = cropped
        frame_merge = int(config.get("frames_per_merge", 1))
        if frame_merge > 1:
            groups=[exposure_bounds[i:i+frame_merge] for i in range(0,len(exposure_bounds),frame_merge)]
            exposure_bounds=[(min(row[0] for row in group),max(row[1] for row in group))
                             if all(row is not None for row in group) else None for group in groups]
            if processing and any(time is None for time in times):
                method = str(config.get("merge_method", "mean"))
                if method not in {"mean", "sum", "median"}:
                    raise ValueError("Merge method must be mean, sum or median.")
                reducer = {"mean": np.nanmean, "sum": np.nansum, "median": np.nanmedian}[method]
                images = [reducer(np.stack(images[i:i+frame_merge]), axis=0)
                          for i in range(0, len(images), frame_merge)]
                times = [None] * len(images)
            else:
                times, images = backends.nci_plots().merge_images_by_frame_count(
                    times, images, frame_merge, method=str(config.get("merge_method", "mean"))
                )
            paths = [f"merged_{index:05d}" for index in range(len(images))]
        spatial_merge = int(config.get("spatial_pixel_merge", 1))
        if spatial_merge > 1:
            images = backends.nci_plots().spatial_average_images(images, spatial_merge)
        return SectionOutcome(
            self.id,
            SectionState.COMPLETED,
            f"Loaded {len(images)} image(s)." + (f" {filter_message}" if filter_message else ""),
            {
                "image_times": list(times),
                "image_stack": list(images),
                "image_paths": list(paths),
                "source_tiff_count": source_tiff_count,
                "white_spot_report": report,
                "image_exposure_bounds": exposure_bounds,
                **legacy_dose_outputs,
            },
        )


class AveragingSection(PipelineSection):
    id = "average"
    title = "Average image"
    requires = ("image_stack", "results_dir", "experiment")
    optional_inputs = ("image_pixel_states", "image_quantity", "image_contributor_counts", "normalization_basis")
    produces = ("average_image", "average_image_path", "average_collection_path")

    def run(self, session, config):
        from .. import dose_normalization as dose_contract
        dose_contract.guard_temporal_sum(str(config.get('method','mean')).lower(),
            normalization_basis=session.artifacts.get('normalization_basis'),paths=session.artifacts.get('image_paths',[]),
            result_directory=session.artifacts.get('results_dir'))
        images = session.artifacts.require("image_stack")
        source_tiff_count = int(session.artifacts.get("source_tiff_count", len(images)))
        method = str(config.get("method", "mean")).lower()
        stack = np.stack([np.asarray(image, dtype=np.float32) for image in images], axis=0)
        revised=session.config.get('workflow',{}).get('scientific_policy')=='v3'
        average_state=None;average_counts=None
        if revised:
            states=session.artifacts.get('image_pixel_states') or [None]*len(images)
            quantity=session.artifacts.get('image_quantity') or {'kind':'unknown'}
            result,average_state=aggregate_frames(images,states,method,quantity_kind=quantity.get('kind'))
            average=result.values
            average_counts=result
        else:
            average = np.nanmedian(stack, axis=0) if method == 'median' else np.nanmean(stack, axis=0)
        output_dir = Path(session.artifacts.require("results_dir")) / "images"
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / str(
            config.get("filename") or average_filename(
                session.artifacts.require("experiment"),
                session.section_config("project").get("variant", ""),
                session.section_config("project").get("analysis_name", ""),
            )
        )
        from .. import dose_normalization as dose_contract
        saved_basis=session.artifacts.get('normalization_basis') or {}
        if dose_contract.FIELD in saved_basis:
            dose_contract.validate_basis(saved_basis[dose_contract.FIELD])
            if np.any(np.isinf(average)) or np.any(np.isfinite(average)&(np.abs(average)>np.finfo(np.float32).max)):
                from ..time_contract import ContractError
                raise ContractError('CORRECTION_DTYPE_RANGE','The normalized average exceeds the float32 export range; no average or comparison copy was written.')
        analysis_root=None
        if config.get('collect_in_proposal',False):
            dataset=session.artifacts.get('dataset')
            proposal=dataset.proposal_root if dataset is not None else None
            analysis_root=(analysis_root_for_proposal(proposal) if proposal is not None else
                Path(session.artifacts.get('analysis_root',Path(session.artifacts.require('results_dir')).parent)))
            from ..average_collection import validate_collection_basis
            validate_collection_basis(saved_basis,analysis_root,session.artifacts.require('experiment'),
                session.section_config('project').get('variant') or 'default',session.section_config('project').get('analysis_name',''))
        from ..pixel_states import is_beam_disruption, frame_footprint_evidence, image_beam_evidence, validate_saved_footprint
        members = [member for group in (session.artifacts.get('image_source_groups') or []) for member in group]
        average_audits=[audit for member in members for audit in member.get('beam_gap_audits',[])]
        footprint = (frame_footprint_evidence(members, fallback=saved_basis.get('ob_footprint'))
                     if average_state is not None and 'ob_target' in average_state else None)
        validate_saved_footprint(average_state, average.shape, footprint)
        average_disrupted=is_beam_disruption(average_state) and any(a.get('action')=='beam_disruption' for a in average_audits)
        average_storage=np.zeros_like(average) if average_disrupted else average
        if output_path.is_file():
            previous_basis=dose_contract.image_basis(output_path)
            previous_footprint=image_beam_evidence(output_path).get('ob_footprint')
            if footprint!=previous_footprint:
                raise ValueError('OB_FOOTPRINT_OUTPUT_CONFLICT: existing average uses different footprint evidence. Choose a new Analysis name.')
            if dose_contract.FIELD in saved_basis or dose_contract.FIELD in previous_basis or footprint:
                from ..time_contract import ContractError
                different_dose = (dose_contract.FIELD in saved_basis or dose_contract.FIELD in previous_basis) and (
                    dose_contract.FIELD not in saved_basis or dose_contract.FIELD not in previous_basis
                    or dose_contract.image_metadata(previous_basis)!=dose_contract.image_metadata(saved_basis))
                if different_dose or not np.array_equal(tifffile.imread(output_path),np.asarray(average_storage,np.float32),equal_nan=True):
                    raise ContractError('DOSE_OUTPUT_CONFLICT','Existing average has a different or unproved normalized result. Choose a new Analysis name; prior files are preserved.')
                expected_support=({**average_state,'nominal_count':np.asarray(average_counts.nominal_count),
                    'valid_count':average_counts.valid_count,'imputed_count':average_counts.imputed_count} if average_state is not None else None)
                support_path=Path(str(output_path)+'.validity.npz')
                if support_path.is_file():
                    with np.load(support_path,allow_pickle=False) as previous:
                        if expected_support is None or set(previous.files)!=set(expected_support) or any(not np.array_equal(previous[key],value,equal_nan=True) for key,value in expected_support.items()):
                            raise ContractError('DOSE_OUTPUT_CONFLICT','Existing average support differs; choose a new Analysis name.')
                elif expected_support is not None:
                    raise ContractError('DOSE_OUTPUT_CONFLICT','Existing average support is missing; choose a new Analysis name.')
        if average_state is not None:
            np.savez_compressed(str(output_path)+'.validity.npz',**average_state,
                nominal_count=np.asarray(average_counts.nominal_count),valid_count=average_counts.valid_count,imputed_count=average_counts.imputed_count)
        inline={'normalization_basis':dose_contract.image_metadata(saved_basis)} if dose_contract.FIELD in saved_basis else {}
        if average_audits:
            from ..handover import file_digest
            inline.update(beam_gap_audits=average_audits,validity_required=True,beam_disruption=average_disrupted,
                validity_sha256=file_digest(str(output_path)+'.validity.npz'))
        if footprint:
            from ..handover import file_digest
            inline.update(ob_footprint=footprint,validity_required=True,
                validity_sha256=file_digest(str(output_path)+'.validity.npz'))
        tifffile.imwrite(output_path, average_storage.astype(np.float32),**({'description':json.dumps(inline)} if inline else {}))
        collection = None
        if config.get("collect_in_proposal", False):
            collection = copy_average(
                output_path, analysis_root, session.artifacts.require("experiment"),
                session.section_config("project").get("variant") or "default",
                session.section_config("project").get("analysis_name", ""),
            )
        return SectionOutcome(
            self.id,
            SectionState.COMPLETED,
            f"Wrote {method} of {len(images)} loaded image(s) from "
            f"{source_tiff_count} source TIFF(s) to {output_path}"
            + (f"; comparison copy: {collection}" if collection else ""),
            {
                "average_image": average, "average_image_path": output_path,
                "average_collection_path": collection,
                "average_pixel_states":average_state, "average_contributor_counts":average_counts,
            },
            {
                "loaded_image_count": len(images),
                "source_tiff_count": source_tiff_count,
                "method": method,
            },
        )


class ImageMeasurementSection(PipelineSection):
    id = "image_measurements"
    title = "Image measurements"
    requires = ("image_stack",)
    optional_inputs = ("nci_calibrated", "image_pixel_states", "image_times", "pixel_size_um", "image_unit")
    produces = ("image_metric_values", "image_metric_label", "measurement_roi", "measurement_mask",
                "image_metrics_table", "measurement_columns", "measurement_labels")

    def run(self, session, config):
        images = session.artifacts.require("image_stack")
        states = session.artifacts.get("image_pixel_states") or []
        if any(isinstance(state, dict) and "ob_target" in state for state in states):
            from ..measurements import SpatialMeasurementsSection
            return SpatialMeasurementsSection().run(session, config)
        roi = config.get("roi") or {}
        r0, x0, y0 = roi.get("r0"), roi.get("x0"), roi.get("y0")
        values = []
        for image in images:
            array = np.asarray(image, dtype=float)
            if None not in (r0, x0, y0):
                values.append(
                    float(backends.nci_data().circular_roi_values(array, r0, x0, y0).mean())
                )
            else:
                values.append(float(np.nanmean(array)))
        calibrated = bool(session.artifacts.get("nci_calibrated", config.get("calibrated", False)))
        revised = session.config.get('workflow', {}).get('scientific_policy') == 'v3'
        if revised:
            label = str(config.get('label') or ('Thickness (μm)' if calibrated else 'Mean image intensity (a.u.)'))
        else:
            label = "Li thickness (μm)" if calibrated else str(config.get("label", "Mean image intensity (a.u.)"))
        return SectionOutcome(
            self.id,
            SectionState.COMPLETED,
            f"Calculated {len(values)} image measurements.",
            {"image_metric_values": values, "image_metric_label": label, "measurement_roi": roi},
        )


class SelectionSection(PipelineSection):
    id = "selection"
    title = "Image selection"
    requires = ("image_stack",)
    optional_inputs = ("event_image_indices",)
    produces = ("selected_image_indices",)

    def run(self, session, config):
        count = len(session.artifacts.require("image_stack"))
        raw = config.get("indices", ())
        if isinstance(raw, str):
            raw = [part.strip() for part in raw.replace(";", ",").split(",") if part.strip()]
        if raw:
            indices = backends.nci_plots().normalize_selected_image_indices([int(value) for value in raw], count)
        elif config.get("use_detected_events", True) and session.artifacts.has("event_image_indices"):
            indices = backends.nci_plots().normalize_selected_image_indices(
                session.artifacts.require("event_image_indices"), count
            )
        else:
            number = min(int(config.get("representative_count", 4)), count)
            indices = sorted(set(np.linspace(0, count - 1, number).round().astype(int).tolist()))
        return SectionOutcome(
            self.id,
            SectionState.COMPLETED,
            f"Selected image indices: {indices}",
            {"selected_image_indices": indices},
        )
