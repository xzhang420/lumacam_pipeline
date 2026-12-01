"""Read-only action readiness, with exact planned inputs and output targets.

No helper in this module runs a section, creates a directory, saves a profile,
or performs a write probe. Writability is diagnosed from existing ancestors.
"""
from __future__ import annotations

from .beam_warnings import beam_operation

from copy import deepcopy
import os
import json
from pathlib import Path

from .catalog import action_catalog, issue, validate_config, v3_defaults


def _positive(value):
    return isinstance(value,(int,float)) and not isinstance(value,bool) and 0 < value < float('inf')


def selected_processing_products(config, *, dataset=None, products=None):
    """Return the current ordered per-run selection shared by review and admission."""
    project = config.get('project', {})
    if dataset is None or project.get('data_path'):
        from .inspection import discover_for_config
        dataset = discover_for_config(config)
        products = None
    if products is None:
        kinds = project.get('product_kinds', 'final')
        if isinstance(kinds, str):
            kinds = [part.strip() for part in kinds.replace(';', ',').split(',') if part.strip()]
        products = dataset.image_products(variant=project.get('variant') or None, kinds=kinds, include_aggregates=False)
    from .products import is_all_runs_sum
    return dataset, [product for product in products if not product.aggregate and not is_all_runs_sum(product.path)]


def automatic_camera_mask_enabled(config):
    """Automatic inference is confined to native v3 sample processing."""
    workflow = config.get('workflow', {})
    options = config.get('images', {})
    corrections = config.get('corrections', {})
    transforms_counts = corrections.get('enabled', True) and (
        (corrections.get('reference_enabled') is not False and
         (corrections.get('reference_dir') or corrections.get('prepared_reference_path')))
        or (corrections.get('beam_enabled') is not False and corrections.get('beamhistory_path')))
    kinds = config.get('project', {}).get('product_kinds', 'final')
    if isinstance(kinds, str):
        kinds = [part.strip() for part in kinds.replace(';', ',').split(',')]
    if 'final' not in (kinds or []):
        return False
    declarations = [config.get('input', {})]
    if not transforms_counts:
        # For passthrough images, the declared output quantity also describes the input.
        declarations.append(options)
        if corrections.get('enabled', True):
            declarations.append(corrections)
    for declaration in declarations:
        if (declaration.get('quantity_kind') not in (None, '', 'unknown', 'reconstructed_counts')
                or str(declaration.get('unit') or '').strip().lower() not in
                   ('', 'count', 'counts', 'reconstructed counts')):
            return False
    return (workflow.get('role') == 'processing' and workflow.get('scientific_policy') == 'v3'
            and options.get('camera_hot_pixel_enabled', True)
            and not options.get('camera_hot_pixel_mask_path')
            and not options.get('camera_hot_pixel_mask_sha256')
            and not config.get('corrections', {}).get('input_already_beam_ob_corrected', False))


def validate_camera_hot_pixel_scope(config, *, dataset=None, products=None, experiment=None):
    """Verify approval against original selected counts without creating outputs."""
    options = config.get('images', {})
    path, digest = options.get('camera_hot_pixel_mask_path'), options.get('camera_hot_pixel_mask_sha256')
    if not options.get('camera_hot_pixel_enabled', True) or (not path and not digest):
        return None
    from .time_contract import ContractError
    if not path or not digest:
        raise ContractError('CAMERA_MASK_APPROVAL_REQUIRED', 'Set both the approved camera mask path and SHA-256.')
    workflow = config.get('workflow', {})
    if workflow.get('role') != 'processing' or workflow.get('scientific_policy') != 'v3':
        raise ContractError('CAMERA_MASK_STAGE_INVALID', 'Camera masking requires native-grid v3 processing.')
    project = config.get('project', {})
    if not str(project.get('analysis_name') or '').strip():
        raise ContractError('CAMERA_MASK_ALTERNATIVE_REQUIRED', 'Choose a named processing alternative for the approved camera mask.')
    dataset, products = selected_processing_products(config, dataset=dataset, products=products)
    paths = [product.path for product in products]
    from .camera_hot_pixels import load_camera_mask
    try:
        return load_camera_mask(path, digest, paths=paths,
            experiment=getattr(dataset, 'experiment', None) or experiment or project.get('experiment'),
            variant=project.get('variant', ''))
    except (ValueError, OSError) as exc:
        raise ContractError('CAMERA_MASK_APPROVAL_INVALID', str(exc)) from exc


def validate_action_settings(config, actions, role=None):
    """The lightweight shared validator used by batch/session/API dispatch."""
    actions = tuple(actions or ())
    if getattr(config,'migration_required',False):
        return [issue('MIGRATION_REQUIRED','Review migration_preview and explicitly migrate the legacy configuration before revised actions.')]
    issues = validate_config(config,actions=actions,role=role)
    if issues: return issues
    from .paths import validate_config_paths
    try: validate_config_paths(config)
    except ValueError as exc:
        return [issue(getattr(exc,'code','PATH_INVALID'),str(exc))]
    for action in actions:
        if action != 'time_window' and config.get(action,{}).get('enabled', True) is False:
            issues.append(issue('ACTION_DISABLED',f'{action} was selected but is disabled.',action=action))
    corrections = config.get('corrections',{})
    if 'corrections' in actions and corrections.get('enabled',True):
        reference = corrections.get('prepared_reference_path') or corrections.get('reference_dir')
        beam = corrections.get('beamhistory_path')
        reference_enabled = corrections.get('reference_enabled')
        beam_enabled = corrections.get('beam_enabled')
        reference_enabled = bool(reference) if reference_enabled is None else reference_enabled
        beam_enabled = bool(beam) if beam_enabled is None else beam_enabled
        from .prepared_inputs import output_quantity
        from .time_contract import ContractError
        try:
            output_quantity(config, bool(reference_enabled), bool(beam_enabled))
        except ContractError as exc:
            issues.append(issue(exc.code, str(exc), setting='corrections.quantity_kind'))
        if reference_enabled and not reference:
            issues.append(issue('REFERENCE_REQUIRED','Enabled reference correction has no reference input.',setting='corrections.prepared_reference_path',question='Which prepared reference or source reference should be used?'))
        if beam_enabled and not beam:
            issues.append(issue('BEAM_INPUT_REQUIRED','Enabled beam correction has no beam history.',setting='corrections.beamhistory_path',question='Which beam history contains the selected acquisition windows?'))
        # With no requested reference/beam operation this existing stage is a
        # passthrough. Explicitly enabled operations still require their inputs.
        if beam_enabled:
            timing = config.get('timing',{})
            if timing.get('beam_gap_policy','strict') != 'legacy_hold' and not _positive(timing.get('beam_max_interval_seconds')):
                issues.append(issue('BEAM_INTERVAL_REQUIRED','Beam support needs a declared maximum interval.',setting='timing.beam_max_interval_seconds',question='What maximum beam sampling interval is supported, in seconds, or is legacy_hold explicitly intended?'))
            if timing.get('beam_gap_policy') == 'bounded_hold' and not _positive(timing.get('beam_gap_hold_seconds')):
                issues.append(issue('BEAM_GAP_LIMIT_REQUIRED','Bounded hold requires an explicitly declared positive finite gap budget.',setting='timing.beam_gap_hold_seconds'))
            if not reference and not _positive(corrections.get('reference_beam_integral_per_minute')):
                issues.append(issue('BEAM_REFERENCE_REQUIRED','Beam correction needs an explicit positive reference beam integral or reference measurement.',setting='corrections.reference_beam_integral_per_minute',question='What positive reference beam integral should be used?'))
    if {'background','images','average'}.intersection(actions) and config.get('background',{}).get('enabled',False):
        from .background import background_source
        background = config['background']
        try: mode = background_source(background)
        except ValueError as exc: issues.append(issue('BACKGROUND_POLICY_INVALID',str(exc))); mode = None
        if mode == 'first_frames':
            from .background import background_frame_count
            try: background_frame_count(background)
            except ValueError as exc: issues.append(issue('BACKGROUND_SELECTION_REQUIRED',str(exc),setting='background.n_images',question='How many original first acquisition records define the baseline?'))
        if mode == 'shared' and not background.get('background_path'):
            issues.append(issue('BACKGROUND_REQUIRED','Enabled shared background needs an existing input.',setting='background.background_path',question='Which background was prepared in the same normalization basis?'))
    if (not issues and 'images' in actions and config.get('images',{}).get('merge_method') == 'sum'
            and int(config.get('images',{}).get('frames_per_merge',1)) > 1):
        kind = config.get('images',{}).get('quantity_kind','unknown')
        if 'corrections' in actions and corrections.get('enabled',True):
            reference_active = corrections.get('reference_enabled') is not False and bool(corrections.get('prepared_reference_path') or corrections.get('reference_dir'))
            beam_active = corrections.get('beam_enabled') is not False and bool(corrections.get('beamhistory_path'))
            if reference_active or beam_active:
                from .prepared_inputs import output_quantity
                kind = output_quantity(config,reference_active,beam_active)['kind']
        if kind not in {'reconstructed_counts','normalized_counts'}:
            issues.append(issue('QUANTITY_REDUCER_INCOMPATIBLE',f'Temporal sum is undefined for {kind}.',setting='images.merge_method',question='Use mean/median, or declare a supported count quantity from trusted metadata.'))
    if role != 'visualization' and config.get('images', {}).get('white_spot_enabled', False):
        issues.append(issue('WHITE_SPOT_FILTER_RETIRED',
            'White-spot replacement has been retired. Disable it before running a new processing recipe.',
            setting='images.white_spot_enabled'))
    ec_actions = {'electrochemistry','synchronization','combined_plot','combined_video','nci_event_outputs','cycle_summary'}
    if ec_actions.intersection(actions):
        ec = config.get('electrochemistry',{})
        requested = ec.get('thickness_requested',False) or ec.get('capacity_semantics','disabled') != 'disabled'
        if requested:
            from .ec_contracts import validate_capacity_policy, ECContractError
            try: validate_capacity_policy(ec,requested=True)
            except ECContractError as exc: issues.append(issue(exc.code,str(exc),action='electrochemistry',question=str(exc)))
    if {'synchronization','combined_plot','combined_video','cycle_summary'}.intersection(actions):
        sync = config.get('synchronization',{})
        if not _positive(sync.get('tolerance_seconds')):
            issues.append(issue('MATCH_TOLERANCE_REQUIRED','Nearest-time matching needs a finite positive tolerance in seconds.',setting='synchronization.tolerance_seconds',question='What finite nearest-time tolerance is justified?'))
        if sync.get('allow_extrapolation',False): issues.append(issue('EXTRAPOLATION_UNSUPPORTED','Revised matching cannot extrapolate beyond the acquisition range.'))
    return issues


def validate_processing_session(session, action, *, image_stage_will_validate=False):
    """Check applicable declarations against trusted artifacts before a save."""
    values = deepcopy(session.config)
    quantity = session.artifacts.get('image_quantity') or {}
    if quantity.get('kind'):
        values.setdefault('images',{})['quantity_kind'] = quantity['kind']
    issues = validate_action_settings(values,[action],'processing')
    if issues: return issues
    try:
        validate_camera_hot_pixel_scope(values, dataset=session.artifacts.get('dataset'),
            products=session.artifacts.get('source_products'), experiment=session.artifacts.get('experiment'))
    except (ValueError, OSError, KeyError, RuntimeError, TypeError) as exc:
        return [_exception(exc, action=action)]
    if action in {'images','average'}:
        from .reducers import validate_reducer
        options = values.get(action,{})
        kind = quantity.get('kind',values.get('images',{}).get('quantity_kind','unknown'))
        method = options.get('merge_method','mean') if action == 'images' else options.get('method','mean')
        if action=='average' or int(options.get('frames_per_merge',1))>1:
            from .dose_normalization import guard_temporal_sum
            paths=session.artifacts.get('image_paths') or session.artifacts.get('corrected_image_paths') or []
            try:
                guard_temporal_sum(method,normalization_basis=session.artifacts.get('normalization_basis'),paths=paths,
                    result_directory=session.artifacts.get('results_dir'))
            except ValueError as exc:
                issues.append(_exception(exc,action=action))
        try:
            validate_reducer(method,kind,strict_quantity=action == 'average' or int(options.get('frames_per_merge',1))>1)
        except ValueError as exc:
            issues.append(issue('QUANTITY_REDUCER_INCOMPATIBLE' if 'QUANTITY_REDUCER_INCOMPATIBLE' in str(exc) else 'INVALID_REDUCER',str(exc),action=action))
        if action == 'images':
            if values.get('background',{}).get('enabled',False) and not session.artifacts.has('analysis_image_paths'):
                issues.append(issue('BACKGROUND_REQUIRED','Run the explicitly enabled background action before image publication.',action=action))
            if values.get('corrections',{}).get('enabled',False) and not (session.artifacts.has('corrected_image_paths') or session.artifacts.has('analysis_image_paths')):
                issues.append(issue('CORRECTIONS_REQUIRED','Run the explicitly enabled correction action before image publication.',action=action))
            weights = options.get('exposure_weights') or []
            if any(not _positive(weight) for weight in weights):
                issues.append(issue('EXPOSURE_WEIGHTS_REQUIRED','Explicit exposure weights must be finite positive durations.',setting='images.exposure_weights'))
            crop = options.get('crop_roi') or {}
            if all(key in crop for key in ('x0','y0','r0')) and float(crop['r0']) <= 0:
                issues.append(issue('INVALID_ROI','Crop radius must be positive.',setting='images.crop_roi'))
            # The image stage repeats this read-only inventory check before its first write.
            # Avoid scanning the native detector stack twice in one dispatch.
            if not issues and not image_stage_will_validate:
                try:
                    from .sections.images import validate_image_declarations
                    validate_image_declarations(session,options)
                except (ValueError,OSError,KeyError,RuntimeError,TypeError) as exc:
                    issues.append(_exception(exc,action=action))
    return issues


def _report(stage,actions,values,origins):
    return {'schema_version':3,'policy_version':'portable-v3','valid':False,'stage':stage,'actions':list(actions),
            'effective_settings':deepcopy(dict(values)),'origins':dict(origins),'inputs':[],
            'output_targets':[],'issues':[],'next_actions':[], 'read_only':True}


def _exception(exc, action=None):
    code = getattr(exc,'code',None)
    if not code:
        text = str(exc)
        code = 'FITS_HDU_REQUIRED' if 'Select input.fits_hdu' in text else next((candidate for candidate in ('TIMEZONE_REQUIRED','DST_AMBIGUOUS','DST_NONEXISTENT','COUNT_WINDOW_IDENTITY_REQUIRED','EXPOSURE_TARGET_MISMATCH','EC_TIME_ORIGIN_REQUIRED') if candidate in text), 'INPUT_UNREADABLE')
    row = issue(code,str(exc),action=action)
    if code == 'FITS_HDU_REQUIRED':row['question']='Which FITS image HDU is the intended input? Set input.fits_hdu explicitly.'
    if getattr(exc,'details',None): row['details'] = deepcopy(exc.details)
    return row


def _target(report,path,kind):
    path = Path(path).expanduser().resolve()
    report['output_targets'].append({'path':str(path),'kind':kind,'planned_write':True})
    parent = path if path.is_dir() else path.parent
    while not parent.exists() and parent != parent.parent: parent = parent.parent
    if not os.access(parent,os.W_OK | os.X_OK):
        report['issues'].append(issue('OUTPUT_NOT_WRITABLE',f'Existing output ancestor is not writable: {parent}'))


def _read_image(path,report,role):
    import numpy as np
    import tifffile
    path = Path(path)
    report['inputs'].append({'path':str(path),'role':role,'planned_read':True})
    try:
        image = tifffile.imread(path)
        if image.ndim != 2 or not image.size: raise ValueError('A selected image must be a non-empty 2D image.')
        if not np.isfinite(image).any(): raise ValueError('Selected image has no finite support.')
        if not image.any():
            report['issues'].append({**issue('ZERO_SIGNAL',f'Genuine zero image remains eligible: {path}'),'severity':'warning'})
        return True
    except (ValueError,OSError,RuntimeError,tifffile.TiffFileError) as exc:
        entry = _exception(exc)
        settings = report['effective_settings']
        partial = (settings.get('images',{}).get('allow_partial',False) or
                   settings.get('corrections',{}).get('allow_partial',False) or
                   settings.get('background',{}).get('allow_partial',False))
        if partial and role in {'sample','reference'}:
            entry['severity'] = 'warning'
            report.setdefault('excluded_sources',[]).append({'path':str(path),'reason':str(exc)})
            report['incomplete'] = True
        report['issues'].append(entry)
        return False


def _finish(report):
    report['valid'] = not any(row.get('severity','error') == 'error' for row in report['issues'])
    if any(row['code'] == 'FFMPEG_UNAVAILABLE' for row in report['issues']):
        report['deliverable_status'] = 'incomplete'
    report['next_actions'] = [row.get('question') or row['message'] for row in report['issues'] if row.get('severity','error') == 'error']
    return json.loads(json.dumps(report,default=str))


@beam_operation
def preflight_processing(preset='operando_nci', config=None, sections=None, experiments=None):
    """Check the actual selected processing actions, including source decoding."""
    from .processing import PROCESSING_SECTIONS
    values,origins = v3_defaults(preset,config)
    values.setdefault('workflow',{})['role'] = 'processing'
    if not getattr(config,'migration_required',False): values['workflow']['scientific_policy'] = 'v3'
    if sections is None:
        sections = ['project']
        if values.get('corrections',{}).get('enabled',True): sections.append('corrections')
        if values.get('background',{}).get('enabled',False): sections.append('background')
        sections += ['images','average']
    report = _report('processing',sections,values,origins)
    supplied_workflow=(config or {}).get('workflow',{})
    if values.get('images',{}).get('camera_hot_pixel_enabled', True) and values.get('images',{}).get('camera_hot_pixel_mask_path') and (
            supplied_workflow.get('scientific_policy','v3')!='v3'
            or supplied_workflow.get('role','processing')!='processing'):
        report['issues'].append(issue('CAMERA_MASK_STAGE_INVALID','Camera masking requires native-grid v3 processing; an explicit legacy or visualization role cannot be upgraded for this operation.'))
    footprint = values.get('corrections', {}).get('ob_footprint_recipe')
    if footprint and {'corrections', 'background'}.intersection(sections):
        if (preset not in {'operando_nci', 'exsitu'} or
                supplied_workflow.get('scientific_policy', 'v3') != 'v3' or
                supplied_workflow.get('role', 'processing') != 'processing' or
                values['corrections'].get('reference_enabled') is False or
                not values['corrections'].get('enabled', True)):
            report['issues'].append(issue('OB_FOOTPRINT_STAGE_INVALID',
                'Partial OB coverage requires reference-enabled v3 NCI processing.',
                setting='corrections.ob_footprint_recipe'))
    report['issues'].extend(validate_action_settings(values,sections,'processing'))
    if getattr(config,'migration_required',False):
        report['issues'].append(issue('MIGRATION_REQUIRED','Review migration_preview and explicitly migrate the legacy configuration before revised processing.'))
    if not str(values.get('project',{}).get('data_path') or '').strip():
        report['issues'].append(issue('SOURCE_REQUIRED','Select the reconstructed-image source/proposal explicitly.',setting='project.data_path',question='Which source/proposal folder contains the intended reconstructed image inputs?'))
        return _finish(report)
    if any(row['code'].startswith(('UNKNOWN_','INVALID_','WORKFLOW_')) for row in report['issues']): return _finish(report)
    if experiments is not None:
        # Batch execution explicitly includes project and the existing declared
        # producers. Readiness must report that same expanded action sequence.
        from .batch import normalize_batch_sections
        sections = list(normalize_batch_sections(sections))
        report['actions'] = sections
        from .config import ConfigValues, footprint_batch_overrides
        from .batch import _batch_row_config
        try:
            overrides = footprint_batch_overrides(values, experiments)
        except (OSError, ValueError, KeyError) as exc:
            report['issues'].append(_exception(exc))
            return _finish(report)
        rows = []
        for experiment in (overrides or experiments):
            row_values = ConfigValues(deepcopy(values),origins=origins)
            row_values.setdefault('project',{})['experiment'] = experiment
            if overrides:
                row_values = _batch_row_config(row_values, experiment, overrides, values['project']['data_path'], sections)
            row = preflight_processing(preset,row_values,sections)
            rows.append({'experiment':experiment,**row})
        report['experiments'] = rows
        for row in rows:
            report['inputs'].extend(row['inputs']); report['output_targets'].extend(row['output_targets'])
            report['issues'].extend({**entry,'experiment':row['experiment']} for entry in row['issues'])
        return _finish(report)
    try:
        from .result_layout import result_directory
        from .proposal_paths import analysis_root_for_proposal, reduced_root_for_proposal
        dataset, products = selected_processing_products(values)
        project = values.get('project',{})
        if not products: raise ValueError('No per-frame images match the selected experiment/variant/products.')
        report['experiment'] = dataset.experiment
        report['selected_sources'] = [str(product.path) for product in products]
        camera = validate_camera_hot_pixel_scope(values, dataset=dataset, products=products)
        if camera is not None:
            report['camera_hot_pixel_mask'] = camera[1]
            report['inputs'].append({'path':str(values['images']['camera_hot_pixel_mask_path']),
                'role':'approved_camera_hot_pixel_mask','planned_read':True,
                'sha256':values['images']['camera_hot_pixel_mask_sha256']})
        elif automatic_camera_mask_enabled(values) and 'images' in sections:
            report['camera_hot_pixel_mask'] = {'mode':'automatic', 'status':'planned',
                'experiment':dataset.experiment, 'variant':project.get('variant')}
        if footprint and {'corrections', 'background'}.intersection(sections):
            from .ob_footprint_io import recipe_inputs
            from .paths import resolve_local_path
            footprint_path = resolve_local_path(footprint, project['data_path'], field='OB coverage recipe')
            recipe, inputs = recipe_inputs(footprint_path)
            report['ob_footprint'] = {'recipe': str(footprint_path), 'mode': recipe.mode,
                                      'grid_shape': list(recipe.grid_shape), 'dependencies': inputs}
        available = set()
        definitions = action_catalog()
        for action in sections:
            missing = set(definitions[action]['prerequisites']) - available
            if missing:
                report['issues'].append(issue('PREREQUISITE_REQUIRED',f'{action} needs {sorted(missing)}; include their producers in the planned actions.',action=action))
            elif values.get(action,{}).get('enabled',True):
                available.update(definitions[action]['products'])
        report['successful_sources'] = [str(product.path) for product in products if _read_image(product.path,report,'sample')]
        if not report['successful_sources']:
            report['issues'].append(issue('ALL_SOURCES_FAILED','No selected source can be read.'))
        output_root = project.get('result_root')
        if output_root:
            output_root = Path(output_root).expanduser()
            if not output_root.is_absolute(): output_root = (reduced_root_for_proposal(dataset.proposal_root) if dataset.proposal_root else dataset.input_path) / output_root
        else: output_root = analysis_root_for_proposal(dataset.proposal_root) if dataset.proposal_root else dataset.input_path.parent / 'analysis'
        result = result_directory(output_root,dataset.experiment,project.get('variant',''),project.get('analysis_name',''))
        if 'project' in sections: _target(report,Path(output_root)/'lumacam_pipeline.ini','config')
        if set(sections) - {'project'}:
            _target(report,result/'processing/config_used.ini','provenance')
            _target(report,result,'processing products')
        for action,keys in {'corrections':('prepared_reference_path','reference_dir','beamhistory_path','reference_beamhistory_path'),
                            'background':('background_path',),'tof_cube':('path',)}.items():
            if action not in sections or not values.get(action,{}).get('enabled',True): continue
            for key in keys:
                if action == 'corrections':
                    correction = values.get(action,{})
                    if key in {'reference_dir','prepared_reference_path','reference_beamhistory_path'} and correction.get('reference_enabled') is False: continue
                    if key in {'beamhistory_path','reference_beamhistory_path'} and correction.get('beam_enabled') is False: continue
                if action == 'background':
                    from .background import background_source
                    if background_source(values[action]) == 'first_frames': continue
                raw = values.get(action,{}).get(key)
                if not raw: continue
                path = Path(raw).expanduser()
                report['inputs'].append({'path':str(path),'role':f'{action}.{key}','planned_read':True})
                if not path.exists(): report['issues'].append(issue('INPUT_REQUIRED',f'Enabled input does not exist: {path}',setting=f'{action}.{key}'))
                elif key in {'prepared_reference_path','background_path'} and path.is_file(): _read_image(path,report,key)
                elif key == 'reference_dir' and path.is_file():
                    _read_image(path,report,'reference')
                elif key == 'reference_dir':
                    from .layout import discover_dataset
                    reference = discover_dataset(path,variant=project.get('variant') or None)
                    selected = reference.image_products(variant=project.get('variant') or None,include_aggregates=False)
                    if not selected: report['issues'].append(issue('REFERENCE_REQUIRED',f'No selected reference images: {path}'))
                    for product in selected: _read_image(product.path,report,'reference')
        # Read the identical scientific input adapter used during correction.
        # This validates exact TIFF/window identity, beam support and compatible
        # sample/reference/BG exposure targets without preparing any product.
        if (('corrections' in sections and values.get('corrections',{}).get('enabled',True)) or
                ('background' in sections and values.get('background',{}).get('enabled',False))):
            from .prepared_inputs import validate_processing_correction_inputs
            successful = set(report['successful_sources'])
            report['correction_evidence'] = validate_processing_correction_inputs(values,dataset,
                [product for product in products if str(product.path) in successful])
        if 'images' in sections:
            from types import SimpleNamespace
            from .section import ArtifactStore
            from .sections.images import validate_image_declarations
            from .prepared_inputs import output_quantity
            image_values = deepcopy(values)
            # Validate source declarations for the explicitly planned image
            # stage. Upstream products do not yet exist and are never executed
            # during readiness; their declared output quantity is carried in
            # this private artifact view only.
            if automatic_camera_mask_enabled(values):
                # This read-only surrogate consumes original counts before the planned
                # corrections. Output quantity and units remain in image_quantity below.
                image_values['images'] = {**image_values['images'], 'quantity_kind':'reconstructed_counts', 'unit':'counts'}
            image_values.setdefault('corrections',{})['enabled'] = False
            image_values.setdefault('background',{})['enabled'] = False
            artifacts = ArtifactStore()
            artifacts.put('read_only_source_plan', True, 'read_only_plan')
            for name,value in {'dataset':dataset,'source_products':products,'results_dir':result}.items():
                artifacts.put(name,value,'read_only_plan')
            sample_records = report.get('correction_evidence',{}).get('sample_records',[])
            if sample_records:
                windows = {str(Path(row['source_path']).resolve()):row.get('windows',[]) for row in sample_records}
                artifacts.put('source_image_exposure_windows',
                    [windows.get(str(Path(product.path).resolve()),[]) for product in products],'read_only_plan')
            if 'corrections' in sections and values.get('corrections',{}).get('enabled',True):
                correction = values['corrections']
                artifacts.put('image_quantity',output_quantity(values,
                    bool(correction.get('prepared_reference_path') or correction.get('reference_dir')) and correction.get('reference_enabled') is not False,
                    bool(correction.get('beamhistory_path')) and correction.get('beam_enabled') is not False),'read_only_plan')
            report['image_declaration_evidence'] = validate_image_declarations(
                SimpleNamespace(config=image_values,artifacts=artifacts),values.get('images',{}))
            report['image_declaration_evidence']['upstream_operations_executed'] = False
    except (ValueError,OSError,KeyError,RuntimeError,TypeError) as exc: report['issues'].append(_exception(exc))
    return _finish(report)


def _validate_visualization_session(session, actions, *, report=None):
    """Validate an existing session in memory before any profile/action write.

    For an explicit action sequence, prerequisite products are simulated. This
    function never dispatches a section or saves any settings or exports.
    """
    actions = list(actions)
    if report is None:
        report = {'issues':[], 'inputs':[], 'input_evidence':{}}
    report['issues'].extend(validate_action_settings(session.config,actions,'visualization'))
    if getattr(session.config,'migration_required',False):
        report['issues'].append(issue('MIGRATION_REQUIRED','Review and migrate legacy settings before revised actions.'))
    if report['issues']:
        return report['issues']
    dataset = session.artifacts.require('source_dataset')
    available = set(session.artifacts.names())
    from .visualization import TIMED_SECTIONS
    for action in actions:
        if action not in session.sections:
            continue
        section = session.sections[action]
        if not section.is_configured(session.config.get(action,{})):
            report['issues'].append(issue('ACTION_NOT_CONFIGURED',f'{action} is disabled or missing an enabled input.',action=action))
            continue
        missing = set(section.requires) - available
        if missing: report['issues'].append(issue('PREREQUISITE_REQUIRED',f'{action} needs {sorted(missing)}; include their producing actions first.',action=action))
        if action in TIMED_SECTIONS and not dataset['timing_available']:
            report['issues'].append(issue('TIMING_REQUIRED',f'{action} needs real acquisition timestamps.',action=action))
        if action == 'electrochemistry':
            path = Path(session.config['electrochemistry'].get('path') or '')
            if not path.exists(): report['issues'].append(issue('EC_INPUT_REQUIRED','Selected electrochemistry input must exist.',setting='electrochemistry.path'))
            else:
                from . import backends
                ec = session.config['electrochemistry']
                data = backends.nci_plots().load_echem_data(str(path),
                    conv_thickness=ec.get('capacity_to_thickness'),
                    time_column=ec.get('time_column','time/s'),report_summary=False,
                    include_cycle=True,include_current=True,include_capacity=True,include_provenance=True,
                    cycle_column=ec.get('cycle_column','cycle number'),capacity_policy=ec,
                    unit_mapping=ec.get('unit_mapping') or {},source_timezone=ec.get('timestamp_timezone') or None,
                    dst_folds=ec.get('timestamp_folds') or None,time_origin=ec.get('time_origin') or None,
                    strict_contract=True)
                provenance = data[6] if len(data) > 6 else {}
                for source_path in sorted(set(provenance.get('source_files', [str(path)]))):
                    report['inputs'].append({'path':str(source_path),'role':'electrochemistry','planned_read':True})
                report.setdefault('input_evidence',{})['electrochemistry'] = {
                    'points':len(data[0]),'first_time':str(min(data[0])),'last_time':str(max(data[0]))}
        if action in {'quality','inhomogeneity','image_measurements'}:
            from .measurements import region_mask, method_names
            measurement = session.config.get('image_measurements',{})
            region_mask(session.artifacts.require('image_stack')[0].shape, measurement)
        if action == 'image_measurements':
            methods = method_names(measurement.get('methods'))
            quantity=session.artifacts.get('image_quantity') or dataset.get('quantity') or {}
            kind=quantity.get('kind','unknown')
            unit=str(dataset.get('unit') or quantity.get('unit') or '').strip().casefold()
            micrometres=unit in {'um','µm','μm'}
            declared_thickness=kind=='calibrated_thickness' or dataset.get('nci_calibrated',False)
            if declared_thickness and unit and not micrometres:
                report['issues'].append(issue('CALIBRATION_UNIT_CONFLICT','Calibrated-thickness declaration conflicts with explicit non-micrometre units; no automatic conversion is performed.'))
            thickness=declared_thickness or (kind in {'unknown',None,''} and micrometres)
            if kind in {'reconstructed_counts','normalized_counts','reference_ratio','generic_signal'}:thickness=False
            if measurement.get('primary_method') and measurement['primary_method'] not in methods:
                report['issues'].append(issue('PRIMARY_METHOD_INVALID','Primary measurement must be among selected methods.'))
            if 'area_normalized' in methods:
                if not _positive(measurement.get('electrode_area_mm2')):
                    report['issues'].append(issue('ELECTRODE_AREA_REQUIRED','Area normalization requires explicit positive electrode area in mm2.',setting='image_measurements.electrode_area_mm2'))
                if not _positive(dataset.get('pixel_size_um')) or not thickness:
                    report['issues'].append(issue('CALIBRATION_REQUIRED','Area-normalized thickness requires known micrometre calibration and pixel size.'))
            if 'active_mean' in methods and measurement.get('active_threshold') in (None,''):
                report['issues'].append(issue('ACTIVE_THRESHOLD_REQUIRED','Active mean requires an explicit threshold in image units.',setting='image_measurements.active_threshold'))
        if action == 'inhomogeneity':
            from .inhomogeneity import validate_pattern_options
            options = validate_pattern_options(session.config.get(action,{}))
            if not 2 <= int(options.get('radial_bins',12)) <= 100:
                report['issues'].append(issue('INVALID_RANGE','Radial bins must be between 2 and 100.'))
        if action == 'selection':
            raw = session.config.get(action,{}).get('indices')
            if raw:
                indices = [int(item.strip()) for item in raw.replace(';',',').split(',') if item.strip()] if isinstance(raw,str) else list(raw)
                count = len(session.artifacts.require('image_stack'))
                if any(isinstance(index,bool) or int(index) != index or not 0 <= index < count for index in indices):
                    report['issues'].append(issue('SELECTION_INVALID','Frame indices must identify existing images.'))
        if action == 'time_window' or (action in {'image_plot','individual_image_plots','image_video','combined_plot','combined_video','nci_event_outputs','inhomogeneity'} and session.config.get('time_window',{}).get('enabled',False)):
            from .time_window import bounds
            bounds(session)
        if action.endswith('video'):
            import shutil
            if shutil.which('ffmpeg') is None:
                warning = issue('FFMPEG_UNAVAILABLE','Requested movie is unavailable without FFmpeg; numerical and figure actions can run.',action=action)
                warning['severity'] = 'warning'
                report['issues'].append(warning)
        available.update(section.produces)
    return [row for row in report['issues'] if row.get('severity','error') == 'error']


def validate_visualization_session(session, actions, *, report=None):
    """Read-only readiness for a copied config and an artifact read view."""
    from types import SimpleNamespace
    class ArtifactView:
        def names(self): return session.artifacts.names()
        def require(self,name): return session.artifacts.require(name)
        def get(self,name,default=None): return session.artifacts.get(name,default)
        def has(self,name): return session.artifacts.has(name)
    view = SimpleNamespace(config=deepcopy(session.config),sections=dict(session.sections),artifacts=ArtifactView())
    if report is None: report = {'issues':[],'inputs':[],'input_evidence':{}}
    try:
        _validate_visualization_session(view,actions,report=report)
    except (ValueError,OSError,KeyError,RuntimeError,TypeError,ImportError) as exc:
        report['issues'].append(_exception(exc))
    return [row for row in report['issues'] if row.get('severity','error') == 'error']


def preflight_visualization(source=None, *, preset='exsitu', config=None, sections=None,
                            profile='overview', output_root=None, cube=False, expected_manifest=None):
    """Open inputs in memory and simulate prerequisites without running actions."""
    values,origins = v3_defaults(preset,config)
    sections = list(sections or ['selection','image_plot'])
    report = _report('analysis/visualization',sections,values,origins)
    # Existing profiles are authoritative for decisions not explicitly supplied
    # here. Do not validate or overlay a fresh preset before loading that profile.
    report['issues'].extend(validate_config(config or {},actions=sections,role='visualization'))
    if getattr(config,'migration_required',False): report['issues'].append(issue('MIGRATION_REQUIRED','Explicitly migrate legacy visualization settings before revised actions.'))
    if report['issues']: return _finish(report)
    try:
        from .visualization import open_visualization, TIMED_SECTIONS
        source = source or values.get('input',{}).get('path')
        if not source: raise ValueError('An input image dataset is required.')
        session = open_visualization(source,preset=preset,config=config,profile=profile,output_root=output_root,cube=cube)
        dataset = session.artifacts.require('source_dataset')
        if expected_manifest is not None:
            from .handover import require_complete_manifest
            require_complete_manifest(dataset, expected_manifest)
        report['inputs'] += [{'path':str(path),'role':'processed image','planned_read':True} for path in dataset['paths']]
        report['selected_sources'] = [str(path) for path in dataset['paths']]
        target = session.artifacts.require('results_dir')
        _target(report,target/'settings.ini','profile settings')
        _target(report,target/'dataset.json','input identity')
        _target(report,target/'records','per-action provenance')
        # Include metadata-derived decoding/calibration values and their origins.
        report['effective_settings'] = deepcopy(dict(session.config))
        report['origins'] = dict(getattr(session.config,'origins',origins))
        for key in ('pixel_size_um','unit'):
            report['origins'][f'input.{key}'] = 'user_config' if key in (config or {}).get('input',{}) else 'input_metadata'
        validate_visualization_session(session,sections,report=report)
        for action in sections:
            if action.endswith('video'):
                _target(report,target/'videos','video outputs')
            elif action in {'image_plot','individual_image_plots','combined_plot','nci_event_outputs'}: _target(report,target/'figures','figure outputs')
            else: _target(report,target/'tables','tables/analysis outputs')
    except (ValueError,OSError,KeyError,RuntimeError,TypeError,ImportError) as exc: report['issues'].append(_exception(exc))
    return _finish(report)


def readable_preflight(report):
    lines = [f"{report['stage']}: {'READY' if report['valid'] else 'BLOCKED'}", 'Actions: '+', '.join(report['actions'])]
    lines += [f"{row['code']}: {row['message']}" for row in report['issues']]
    lines += ['Read: '+row['path'] for row in report['inputs']]
    lines += ['Planned write: '+row['path'] for row in report['output_targets']]
    return '\n'.join(lines)
