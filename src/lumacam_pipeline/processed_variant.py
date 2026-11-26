"""Create an explicit processing variant from existing beam/OB-corrected images."""
from pathlib import Path
from copy import deepcopy
import shutil
import tempfile

import numpy as np

from .config import save_config
from .handover import atomic_json, file_digest, load_processed_images, publish_processed_dataset, read_pixel_states,dependency_path
from .image_io import read_image
from .section import PipelineSession
from .white_spots import filter_footprint_frame, filter_settings
from .reducers import pixel_support
from .ob_support import combine_ob_footprint, subtract_ob_first_measured
from .pixel_states import image_beam_evidence


def derive_background_variant(source, background, output, *, experiment, variant,
                              timestamp_timezone='', pixel_size_um=None, unit='',
                              clip_negatives=False, white_spots=None, zero_policy='valid',
                              strict_contract=False, background_basis=None):
    """Subtract the selected saved BG and optionally replace bright outliers.

    Inputs are already beam/OB corrected. A new output directory is required;
    original files and processing history are never modified. No reference,
    geometry, physical calibration or exposure duration is inferred.
    """
    if zero_policy not in {'valid', 'legacy_zero_invalid'}:
        raise ValueError('Zero policy must be valid or legacy_zero_invalid.')
    output = Path(output).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f'Choose a new processing variant: {output}')
    dataset = load_processed_images(source, timestamp_timezone=timestamp_timezone,
        pixel_size_um=pixel_size_um, scientific_policy='v3' if strict_contract else 'legacy')
    quantity=deepcopy(dataset.get('quantity') or {'kind':'unknown','unit':dataset.get('unit','')})
    from . import dose_normalization as dose_contract
    inherited_basis=deepcopy(dataset.get('normalization_basis') or {})
    footprint = inherited_basis.get('ob_footprint')
    background_footprint = image_beam_evidence(background).get('ob_footprint')
    if footprint or background_footprint:
        from .prepared_inputs import prepared_normalization
        prepared_binding = prepared_normalization(background, role='background').get('ob_footprint') or {}
        if not strict_contract or not footprint or not background_footprint or not all(
                footprint.get(key) and footprint[key] == prepared_binding.get(key)
                for key in ('identity', 'image_sha256', 'maps_sha256')):
            raise ValueError('OB_FOOTPRINT_BACKGROUND_MISMATCH: derive in v3 with a background prepared on the same verified footprint.')
        from .ob_footprint_io import read_artifact
        reference_path = dataset['root'] / 'processing' / Path(footprint['artifact']).name
        read_artifact(reference_path, expected=footprint)
    advertised_background=dose_contract.image_basis(background)
    own_dose=dose_contract.FIELD in inherited_basis or dose_contract.FIELD in advertised_background
    if own_dose:
        from .prepared_inputs import prepared_normalization,validate_prepared_beam_basis
        prepared_bg=prepared_normalization(background,role='background')
        validate_prepared_beam_basis(prepared_bg,beam_enabled=True,role='background')
        dose_contract.compatible(inherited_basis.get(dose_contract.FIELD),prepared_bg.get(dose_contract.FIELD))
        for key in ('quantity_kind','unit','reference_identity','reference_clipping','reference_thickness_um'):
            expected=quantity.get('kind') if key=='quantity_kind' else quantity.get('unit') if key=='unit' else inherited_basis.get(key)
            if prepared_bg.get(key)!=expected:
                raise ValueError('DOSE_BACKGROUND_MISMATCH: prepared background quantity/reference/calibration differs; rebuild in the selected basis.')
    source_unit=str(quantity.get('unit') or dataset.get('unit') or '')
    equivalent=lambda value: str(value).strip().replace('µ','u').replace('μ','u')
    if dataset.get('manifest'):
        if unit and equivalent(unit)!=equivalent(source_unit):
            raise ValueError('QUANTITY_UNIT_CONFLICT: explicit unit contradicts the source manifest; derivation does not convert units or recalibrate values.')
    elif unit:
        source_unit=unit;quantity['unit']=unit
        # Preserve the intentional unversioned direct API calibration convention.
        if not strict_contract and equivalent(unit)=='um':quantity['kind']='calibrated_thickness'
    if strict_contract and not own_dose:
        valid_basis=isinstance(background_basis,str) and bool(background_basis.strip())
        if isinstance(background_basis,dict):
            valid_basis=(background_basis.get('compatible') is True
                and isinstance(background_basis.get('basis'),str) and bool(background_basis['basis'].strip())
                and background_basis.get('quantity_kind')==quantity.get('kind')
                and equivalent(background_basis.get('unit',''))==equivalent(source_unit))
        if not valid_basis:
            raise ValueError('PREPARED_BACKGROUND_BASIS_REQUIRED: declare compatible prepared background quantity, units and normalization basis; use an informed nonblank declaration or compatible=true, matching quantity_kind/unit, and basis text.')
    background = Path(background).expanduser().resolve()
    background_digest=file_digest(background)
    sidecar=Path(str(background)+'.validity.npz')
    sidecar_digest=file_digest(sidecar) if sidecar.is_file() else None
    bg, _ = read_image(background)
    if bg.shape != dataset['images'][0].shape:
        raise ValueError('Background must have the same shape as the sample images.')
    bg_state=read_pixel_states(background,bg)
    if file_digest(background)!=background_digest or (sidecar_digest is not None and file_digest(sidecar)!=sidecar_digest):
        raise ValueError('SOURCE_CONTENT_CHANGED: prepared background changed during reading.')
    bg_eligible,bg_imputed,bg_masked,bg_invalid=pixel_support(bg,bg_state)
    if not bg_eligible.any() or (not strict_contract and not np.isfinite(bg).all()):
        raise ValueError('Background must have supported finite pixels (legacy direct inputs must be entirely finite).')
    settings = dict(white_spots or {})
    selected = filter_settings(settings)
    rows, arrays, states, counts = [], [], [], []
    for index, image in enumerate(dataset['images']):
        source_state = dataset.get('pixel_states')
        state=deepcopy({} if source_state is None else source_state[index])
        eligible, imputed, masked, invalid = [np.array(value,copy=True) for value in pixel_support(image,state)]
        invalid |= bg_invalid;masked |= bg_masked;imputed |= bg_imputed
        changed=np.zeros(np.shape(image),bool)
        values = np.asarray(image, dtype=np.float32) - np.asarray(bg, dtype=np.float32)
        values[invalid | masked] = np.nan
        if clip_negatives: values = np.maximum(values, 0)
        row = {'frame': index, 'replaced_pixels': 0, 'negative_pixels': int(np.count_nonzero(values < 0))}
        if np.all(np.asarray(image) == 0):
            row['quality_flag'] = 'all_zero_input_warning'
            if zero_policy == 'legacy_zero_invalid':
                values = np.full_like(values, np.nan)
                invalid[:] = True
                row['quality_flag'] = 'all_zero_input_retained_as_invalid_legacy_policy'
        support=combine_ob_footprint(state,bg_state,valid=~(invalid | masked) & np.isfinite(values))
        if support:
            support.update(subtract_ob_first_measured(image,state,bg,bg_state,support,clip_negatives=clip_negatives))
            state.update(support)
        if selected['enabled']:
            values, mask, stats, filtered_support = filter_footprint_frame(values, state, filter_size=selected['filter_size'],
                                                                          method=selected['method'], threshold=selected['threshold'])
            state.update(filtered_support)
            row.update(stats)
            # Retain the exact changed coordinates for review and reproducibility.
            row['replaced_yx'] = np.argwhere(mask).tolist()
            imputed |= mask
            changed |= mask
        values[invalid | masked] = np.nan
        state.update(invalid=invalid,imputed=imputed,masked_out=masked)
        if 'incomplete_area_support' in bg_state:
            state['incomplete_area_support']=np.asarray(state.get('incomplete_area_support',False))|np.asarray(bg_state['incomplete_area_support'])
        if bg_invalid.any():state['reason_PREPARED_BACKGROUND_INVALID']=bg_invalid
        if changed.any():state['imputed_white_spot']=changed
        states.append(state)
        count=deepcopy(dataset['contributor_counts'][index])
        count['valid_count']=np.where(invalid|masked,0,count['valid_count'])
        count['imputed_count']=np.where(invalid|masked,0,
            np.where(bg_imputed|changed,count['valid_count'],count['imputed_count']))
        counts.append(count)
        arrays.append(values); rows.append(row)
    inventory=deepcopy(dataset.get('source_inventory') or {})
    if inventory.get('publication_allowed') is False:
        raise ValueError('SOURCE_INVENTORY_INCOMPLETE: the upstream source was not allowed to publish.')
    incomplete=dataset.get('status')=='incomplete' or inventory.get('status')=='incomplete'
    inventory.setdefault('selected_sources',[str(path) for path in dataset['paths']])
    inventory.setdefault('successful_sources',[str(path) for path in dataset['paths']])
    inventory.setdefault('failed_sources',[])
    inventory.update(status='incomplete' if incomplete else 'complete',publication_allowed=True,
        allow_partial=incomplete or bool(inventory.get('allow_partial',False)),upstream_dataset_id=dataset['dataset_id'],
        derived_frame_sources=deepcopy(dataset['records']))
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.derive-', dir=output.parent) as temp:
        stage = Path(temp) / 'result'
        config = {'workflow': {'role': 'processing',**({'scientific_policy':'v3'} if strict_contract else {})},
                  'project': {'data_path': str(dataset['root']), 'experiment': experiment, 'variant': variant},
                  'corrections': {'enabled': False, 'input_already_beam_ob_corrected': True},
                  'background': {'enabled': True, 'source_mode':'shared','background_path': 'processing/background.tiff', 'clip_negatives': bool(clip_negatives), 'zero_policy':zero_policy},
                  'images': {**settings, 'unit': source_unit, 'quantity_kind':quantity.get('kind','unknown'),
                      'pixel_size_um': dataset['pixel_size_um'], 'frames_per_merge': 1, 'spatial_pixel_merge': 1}}
        session = PipelineSession([], config)
        inherited=[{**record,'path':str(dependency_path(dataset['root'],record))} for record in dataset.get('source_dependencies',[])]
        used=[{'role':'processed_input','path':str(path),'sha256':record['sha256']} for path,record in zip(dataset['paths'],dataset['records'])]
        used.append({'role':'prepared_background','path':str(background),'sha256':background_digest})
        if sidecar_digest is not None:used.append({'role':'mask','path':str(sidecar),'sha256':sidecar_digest})
        for key, value in {'results_dir': stage, 'image_stack': arrays, 'image_times': dataset['times'],
                           'image_paths': dataset['paths'], 'experiment': experiment, 'image_pixel_states':states,
                           'image_exposure_bounds': dataset.get('exposure_bounds'),
                           'image_exposure_windows':dataset.get('exposure_windows'),
                           'image_timestamp_semantics':dataset.get('timestamp_semantics'),
                           'beam_gap_audits':dataset.get('beam_gap_audits'),
                           'image_source_groups':[group or [{'source_name':path.name,'sha256':record['sha256'],
                               'source_dataset_id':dataset['dataset_id']}] for group,path,record in
                               zip(dataset.get('source_groups',[[]]*len(arrays)),dataset['paths'],dataset['records'])],
                           'image_contributor_counts':counts,'image_quantity':quantity,'source_inventory':inventory,
                           'source_dependencies':inherited,'source_content_records':used,'provenance_proposal_root':dataset.get('proposal_root') or dataset['root'],
                           'normalization_basis':inherited_basis if own_dose or footprint else {'source':dataset.get('normalization_basis',{}),'prepared_background_basis':background_basis},
                           'source_tiff_count':dataset.get('source_image_count',len(inventory['selected_sources'])),
                           'nci_calibrated':quantity.get('kind')=='calibrated_thickness'}.items():
            session.artifacts.put(key, value, 'derivation')
        (stage / 'processing').mkdir(parents=True,exist_ok=True)
        shutil.copy2(background, stage / 'processing/background.tiff')
        background_sidecar=Path(str(background)+'.validity.npz')
        if background_sidecar.is_file():shutil.copy2(background_sidecar,stage/'processing/background.tiff.validity.npz')
        save_config(stage / 'processing/config_used.ini', 'operando_nci', config)
        atomic_json(stage / 'processing/recipes.json', {'derivation':{'operation':'prepared background subtraction',
            'source_dataset_id':dataset['dataset_id'],'source_inventory':inventory,'quantity':quantity,
            'background_sha256':file_digest(background),'background_basis':background_basis,
            'zero_policy':zero_policy,'clip_negatives':bool(clip_negatives)}})
        atomic_json(stage / 'processing/derivation.json', {
            'operation': 'existing beam/OB-corrected images minus saved background',
            'source': str(dataset['root']), 'source_records': dataset['records'],
            'source_dataset_id':dataset['dataset_id'],'source_inventory':inventory,'quantity':quantity,
            'background_source': str(background), 'background_sha256': file_digest(background),
            'clip_negatives': bool(clip_negatives), 'zero_policy':zero_policy, 'background_basis':background_basis,
            'white_spot_settings': selected, 'frames': rows,
            'total_replaced_pixels': sum(row['replaced_pixels'] for row in rows)})
        required={'derivation':'processing/derivation.json','prepared_background':'processing/background.tiff'}
        if background_sidecar.is_file():required['prepared_background_support']='processing/background.tiff.validity.npz'
        if footprint:
            reference_copy = stage / 'processing' / reference_path.name
            for role, suffix in (('ob_footprint_reference', ''), ('ob_footprint_metadata', '.footprint.json'),
                                 ('ob_footprint_maps', '.footprint.npz')):
                target = Path(str(reference_copy) + suffix)
                shutil.copy2(str(reference_path) + suffix, target)
                required[role] = str(target.relative_to(stage))
            read_artifact(reference_copy, expected=footprint)
        session.artifacts.put('processing_required_provenance',required,'derivation')
        publish_processed_dataset(session)
        if output.exists(): raise FileExistsError(output)
        stage.rename(output)
    return output
