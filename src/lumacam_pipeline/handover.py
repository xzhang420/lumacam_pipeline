"""Portable, versioned processed-image datasets independent of acquisition paths."""

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import tifffile

from .image_io import IMAGE_SUFFIXES, natural_key, parse_timestamp, read_image
from .products import is_all_runs_sum

SCHEMA_VERSION = 2
MANIFEST = "processing/processed_dataset.json"


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, allow_nan=False, default=str)
            handle.write("\n")
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def contained_path(root, relative):
    path = (Path(root) / relative).resolve()
    if Path(relative).is_absolute() or not path.is_relative_to(Path(root).resolve()):
        raise ValueError(f"Dataset path escapes its root: {relative}")
    return path



def read_pixel_states(path, array):
    """Use the same strict source-state parser as correction/reference/BG paths."""
    from .pixel_states import read_pixel_states as read_source_states
    return read_source_states(path,array)


def _json_value(value):
    if isinstance(value, dict):
        return {str(key):_json_value(item) for key,item in value.items()}
    if isinstance(value, (list,tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value,np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value,np.generic):
        return _json_value(value.item())
    if isinstance(value,datetime):
        return value.isoformat()
    if isinstance(value,float) and not np.isfinite(value):
        return None
    if isinstance(value,Path):
        return str(value)
    return value


def dependency_path(root,record):
    """Resolve an explicitly recorded upstream identity, without discovering inputs."""
    path=Path(record['path'])
    return path.resolve() if path.is_absolute() else (Path(root)/path).resolve()


def source_dependency_status(root,records):
    rows=[]
    for record in records:
        path=dependency_path(root,record)
        status='unavailable' if not path.is_file() else 'current' if file_digest(path)==record['sha256'] else 'changed'
        rows.append({**record,'status':status})
    return rows


def _stable_source_inventory(value):
    """Repeated reads may repeat identities; acquisition selection stays ordered."""
    if isinstance(value,dict):
        result={key:_stable_source_inventory(item) for key,item in value.items()}
        rows=result.get('source_content_records')
        if isinstance(rows,list):
            unique=[];seen=set()
            for row in rows:
                key=json.dumps(_json_value(row),sort_keys=True,default=str)
                if key not in seen:seen.add(key);unique.append(row)
            result['source_content_records']=unique
        return result
    if isinstance(value,(list,tuple)):return [_stable_source_inventory(item) for item in value]
    return value


def _source_dependencies(session,root):
    """Collect actual-read identities supplied by processing; never scan raw payloads."""
    root=Path(root).resolve()
    dataset=session.artifacts.get('dataset')
    proposal=session.artifacts.get('provenance_proposal_root') or getattr(dataset,'proposal_root',None)
    proposal=proposal or session.config.get('project',{}).get('data_path') or root
    proposal=Path(proposal).expanduser().resolve()
    if proposal.is_file():proposal=proposal.parent
    found=[]
    visited=set()
    def visit(value):
        if not isinstance(value,(dict,list,tuple)) or id(value) in visited:
            return
        # Frames can share large parsing records. Visit each container once
        # without losing source records inside any part of the correction audit.
        visited.add(id(value))
        if isinstance(value,dict):
            for key,item in value.items():
                if key=='source_content_records' and isinstance(item,(list,tuple)):found.extend(item)
                elif isinstance(item,(dict,list,tuple)):visit(item)
        else:
            for item in value:visit(item)
    explicit=session.artifacts.get('source_content_records') or []
    found.extend(explicit)
    for key in ('source_inventory','correction_result','background_result'):
        visit(session.artifacts.get(key,{}))
    for record in session.artifacts.get('source_dependencies') or []:
        found.append(dict(record))
    previous=root/MANIFEST
    if previous.is_file():
        for record in json.loads(previous.read_text()).get('source_dependencies',[]):
            found.append({**record,'path':str(dependency_path(root,record))})
    if not found:
        candidates=[*(session.artifacts.get('source_inventory') or {}).get('loaded_sources',[]),
            *(session.artifacts.get('image_paths') or [])]
        for path in candidates:
            path=Path(path)
            if path.is_file():found.append({'role':'selected_input','path':str(path.resolve()),
                'sha256':file_digest(path),'capture':'publication_fallback'})
    # A prepared/generated background inside this result is a required artifact,
    # including the first-frame median, not merely an external source pathname.
    background=session.artifacts.get('background_path')
    if background:
        path=Path(background).resolve()
        for suffix,role in (('','prepared_background'),('.validity.npz','mask'),('.normalization.json','normalization_metadata')):
            item=Path(str(path)+suffix)
            if item.is_file() and not any(Path(row.get('path','')).resolve()==item for row in found):
                found.append({'role':role,'path':str(item),'sha256':file_digest(item),'capture':'publication_fallback'})
    records=[];hashes={};seen=set()
    for record in found:
        if not isinstance(record,dict) or not record.get('path') or not record.get('sha256'):
            raise ValueError('SOURCE_CONTENT_RECORD_INVALID: used source identities require path and SHA-256.')
        path=Path(record['path']).expanduser().resolve();digest=str(record['sha256'])
        if len(digest)!=64 or any(letter not in '0123456789abcdef' for letter in digest.lower()):
            raise ValueError('SOURCE_CONTENT_RECORD_INVALID: invalid SHA-256 in used source identity.')
        if str(path) in hashes and hashes[str(path)]!=digest:
            raise ValueError('SOURCE_CONTENT_CHANGED: the same input path was used with different content identities.')
        hashes[str(path)]=digest
        if path.is_file() and file_digest(path)!=digest:
            raise ValueError('SOURCE_CONTENT_CHANGED: input bytes changed after processing read: '+str(path))
        role=record.get('role','selected_input');key=(role,str(path),digest)
        if key in seen:continue
        seen.add(key)
        local=path.is_relative_to(root);within_proposal=path.is_relative_to(proposal)
        portable=Path(os.path.relpath(path,root)).as_posix() if local or within_proposal else str(path)
        records.append({**{key:value for key,value in record.items() if key not in {'path','sha256','external','required'}},
            'role':role,'path':portable,'sha256':digest,'external':not(local or within_proposal),
            'required':bool(local and (record.get('required') or background and (path==Path(background).resolve() or str(path).startswith(str(Path(background).resolve())+'.'))))})
    return records,proposal


CAMERA_MASK_EVIDENCE = 'processing/camera_hot_pixel_mask.json'


def camera_mask_mode(config, *, imported_dose_basis=False):
    from .preflight import automatic_camera_mask_enabled

    options = config.get('images', {})
    if not options.get('camera_hot_pixel_enabled', True):
        return None
    if options.get('camera_hot_pixel_mask_path') or options.get('camera_hot_pixel_mask_sha256'):
        return 'manual'
    if not imported_dose_basis and automatic_camera_mask_enabled(config):
        return 'automatic'
    return None


def native_camera_mask_paths(config, products):
    """Select the original per-run inputs in their declared acquisition order."""
    from .time_contract import ContractError

    products = [product for product in products
                if not product.aggregate and not is_all_runs_sum(product.path)]
    if any(getattr(product, 'kind', 'final') != 'final' for product in products):
        raise ContractError('CAMERA_MASK_SOURCE_INVALID', 'Automatic masking requires final reconstructed per-run products.')
    known_runs = [product.run for product in products if product.run]
    if len(set(known_runs)) != len(known_runs):
        raise ContractError('CAMERA_MASK_SOURCE_INVALID', 'Select one reconstructed frame per acquisition run.')
    variants = {product.variant for product in products if getattr(product, 'variant', None)}
    variant = config.get('project', {}).get('variant') or ''
    if len(variants) > 1 or (variant and variants and variants != {variant}):
        raise ContractError('CAMERA_MASK_SOURCE_INVALID', 'Select final reconstructed frames matching one declared image variant.')
    return [product.path for product in products], variant or next(iter(variants), 'default')


def check_camera_mask_publication(root, mode):
    """Preserve published results if the camera-mask policy would change."""
    from .time_contract import ContractError

    if root is None:
        return None
    manifest = Path(root) / MANIFEST
    if not manifest.is_file():
        return None
    previous = json.loads(manifest.read_text(encoding='utf-8'))
    evidence = previous.get('camera_hot_pixel_mask') or {}
    saved_mode = evidence.get('mode', 'manual') if evidence else None
    if saved_mode != mode:
        raise ContractError('CAMERA_MASK_OUTPUT_CONFLICT',
            'The published camera-mask mode differs. Choose a new Analysis name.')
    return previous


def verify_published_automatic_mask(root, payload):
    """Read the proof once and bind its exact bytes and content to the manifest."""
    camera = payload.get('camera_hot_pixel_mask') or {}
    if camera.get('mode') != 'automatic':
        return None
    record = camera.get('published_evidence')
    if (not record or record.get('path') != CAMERA_MASK_EVIDENCE or
            payload.get('required_provenance', {}).get('camera_hot_pixel_mask') != record):
        raise ValueError('Automatic camera-mask evidence is missing its required provenance.')
    content = contained_path(root, record['path']).read_bytes()
    if hashlib.sha256(content).hexdigest() != record.get('sha256'):
        raise ValueError('Automatic camera-mask provenance changed.')
    if json.loads(content) != {key: value for key, value in camera.items() if key != 'published_evidence'}:
        raise ValueError('Automatic camera-mask evidence differs from the processed manifest.')
    return record


def camera_source_description(path, root):
    try:
        return Path(os.path.relpath(path, root)).as_posix()
    except ValueError:
        # Windows cannot express a relative path between different drives.
        return str(path)


def _portable_camera_evidence(value, root):
    """Leave source path descriptions relative to the published result."""
    if isinstance(value, dict):
        return {key: (
            camera_source_description(item, root)
            if key in {'path', 'source', 'original_source'} and isinstance(item, str) and Path(item).is_absolute()
            else _portable_camera_evidence(item, root)
        ) for key, item in value.items()}
    if isinstance(value, list):
        return [_portable_camera_evidence(item, root) for item in value]
    return value


def camera_publication_evidence(session, root, mode, previous, *, evidence=None):
    from .time_contract import ContractError

    if evidence is None:
        evidence = session.artifacts.get('camera_hot_pixel_mask')
    if mode is None:
        if evidence:
            raise ContractError('CAMERA_MASK_EVIDENCE_REQUIRED', 'Camera-mask settings changed. Rerun the image stage.')
        return None, None, None
    if not evidence or evidence.get('mode', 'manual' if evidence.get('approval_sha256') else None) != mode:
        raise ContractError('CAMERA_MASK_EVIDENCE_REQUIRED', 'Run the image stage with the current camera-mask settings before publication.')

    if mode == 'manual':
        from .preflight import validate_camera_hot_pixel_scope

        validate_camera_hot_pixel_scope(session.config, dataset=session.artifacts.get('dataset'),
            products=session.artifacts.get('source_products'), experiment=session.artifacts.get('experiment'))
        options = session.config['images']
        expected = options['camera_hot_pixel_mask_sha256']
        if evidence.get('approval_sha256') != expected:
            raise ContractError('CAMERA_MASK_EVIDENCE_REQUIRED', 'Loaded images use a different approval. Rerun the image stage.')
        content = Path(options['camera_hot_pixel_mask_path']).read_bytes()
        if hashlib.sha256(content).hexdigest() != expected:
            raise ContractError('CAMERA_MASK_APPROVAL_CHANGED', 'The camera mask approval changed before publication.')
        record_key = 'published_approval'
    else:
        evidence = {
            **_portable_camera_evidence(_json_value(evidence), root),
            'reason': 'CAMERA_HOT_PIXEL',
        }
        content = (json.dumps(evidence, indent=2, sort_keys=True, allow_nan=False) + '\n').encode('utf-8')
        expected = hashlib.sha256(content).hexdigest()
        record_key = 'published_evidence'

    record = {'path': CAMERA_MASK_EVIDENCE, 'sha256': expected}
    saved = (previous or {}).get('camera_hot_pixel_mask', {}).get(record_key)
    target = contained_path(root, CAMERA_MASK_EVIDENCE)
    if (previous is not None and (saved != record or not target.is_file())) or (
            target.exists() and (not target.is_file() or file_digest(target) != expected)):
        raise ContractError('CAMERA_MASK_OUTPUT_CONFLICT', 'The published camera-mask evidence differs. Choose a new Analysis name.')
    return {**_json_value(evidence), record_key: record, 'reason': 'CAMERA_HOT_PIXEL'}, record, content


def _verify_automatic_publication_sources(session):
    from .automatic_camera_mask import verify_automatic_camera_mask_sources
    from .preflight import selected_processing_products
    from .time_contract import ContractError

    artifacts = session.artifacts
    evidence = artifacts.require('camera_hot_pixel_mask')
    paths, variant = native_camera_mask_paths(session.config, artifacts.require('source_products'))
    if evidence.get('experiment') != str(artifacts.require('experiment')) or evidence.get('variant') != str(variant):
        raise ContractError('CAMERA_MASK_EVIDENCE_REQUIRED', 'Loaded images have a different automatic mask scope. Rerun the image stage.')
    try:
        verify_automatic_camera_mask_sources(evidence, paths=paths)
        if session.config.get('project', {}).get('data_path'):
            fresh_dataset, fresh_products = selected_processing_products(session.config)
            fresh_paths, fresh_variant = native_camera_mask_paths(session.config, fresh_products)
            observed = [Path(path).absolute() for path in fresh_paths if Path(path).is_file()]
            expected = [Path(path).absolute() for path in paths if Path(path).is_file()]
            if fresh_dataset.experiment != str(artifacts.require('experiment')) or fresh_variant != variant or observed != expected:
                raise ValueError('The discoverable native acquisition selection differs.')
    except (OSError, ValueError) as exc:
        raise ContractError('SOURCE_CONTENT_CHANGED', 'Automatic camera-mask inputs changed after the image stage.') from exc


def _install_camera_evidence(path, content):
    """Publish complete evidence without replacing a competing publication."""
    from .time_contract import ContractError

    def preserve_existing():
        if not path.exists():
            return False
        if path.is_file() and path.read_bytes() == content:
            return True
        raise ContractError('CAMERA_MASK_OUTPUT_CONFLICT', 'Different camera-mask evidence occupies the result path.')

    path.parent.mkdir(parents=True, exist_ok=True)
    if preserve_existing():
        return

    # Prepare on the destination filesystem. The directory lock serializes
    # cooperating publishers even on shares that do not support hard links.
    fd, name = tempfile.mkstemp(dir=path.parent, prefix='.camera-mask-')
    stage = Path(name)
    lock = path.with_name(f'.{path.name}.lock')
    try:
        with os.fdopen(fd, 'wb') as handle:
            handle.write(content)
        try:
            lock.mkdir()
        except FileExistsError as exc:
            if preserve_existing():
                return
            raise ContractError(
                'CAMERA_MASK_OUTPUT_BUSY',
                f'Camera-mask publication has a lock at {lock}. Retry after the publisher finishes. '
                'An interrupted publisher may leave this empty lock directory.',
            ) from exc
        try:
            if not preserve_existing():
                os.replace(stage, path)
        finally:
            lock.rmdir()
    finally:
        stage.unlink(missing_ok=True)


def publish_processed_dataset(session):
    """Publish values plus portable support; the final manifest is written last."""
    from . import __version__
    from .reducers import pixel_support, area_support
    from .beam_contract import canonical_windows
    from .beam_log_reference import PROVENANCE_KEY, session_beam_log_record, verify_beam_log_record
    from .time_contract import normalize_timestamp
    root=Path(session.artifacts.require('results_dir'))
    from . import dose_normalization as dose_contract
    published_basis=session.artifacts.get('normalization_basis') or {}
    if dose_contract.FIELD in published_basis:
        dose_contract.validate_basis(published_basis[dose_contract.FIELD])
    images=session.artifacts.require('image_stack');times=session.artifacts.require('image_times')
    paths=session.artifacts.require('image_paths')
    revised=session.config.get('workflow',{}).get('scientific_policy')=='v3'
    if not len(images) or len(times)!=len(images):
        raise ValueError('Cannot publish an empty or inconsistently timed image stack.')
    inventory=_stable_source_inventory(session.artifacts.get('source_inventory') or {'status':'complete','loaded_sources':list(map(str,paths)),'failed_sources':[]})
    if inventory.get('publication_allowed') is False or (inventory.get('status')=='incomplete' and not inventory.get('allow_partial',False)):
        raise ValueError('SOURCE_INVENTORY_INCOMPLETE: strict publication requires all selected sources.')
    imported_dose_basis = dose_contract.FIELD in published_basis and all(
        session.artifacts.get(key) is None for key in ('corrected_image_paths', 'analysis_image_paths'))
    mode = camera_mask_mode(session.config, imported_dose_basis=imported_dose_basis)
    if mode == 'automatic' and session.artifacts.get('source_products') is None:
        # Direct handovers and documented processed-input derivations have no
        # native discovery inventory on which to recompute an automatic mask.
        mode = None
    previous_payload = check_camera_mask_publication(root, mode)
    camera_evidence, camera_record, camera_bytes = camera_publication_evidence(
        session, root, mode, previous_payload)
    dependencies,proposal=_source_dependencies(session,root)
    if revised and not dependencies:
        raise ValueError('SOURCE_CONTENT_REQUIRED: publication requires content identities for the used reconstructed inputs.')
    provenance={}
    previous_log = (previous_payload or {}).get('required_provenance', {}).get(PROVENANCE_KEY)
    current_log = session_beam_log_record(root, session.artifacts.get('correction_result'))
    if previous_log is not None:
        if current_log is not None and current_log != previous_log:
            raise ValueError('Published beam correction log differs. Choose a new Analysis name.')
        if current_log is None:
            verify_beam_log_record(root, previous_log)
    if current_log is not None or previous_log is not None:
        provenance[PROVENANCE_KEY] = current_log or previous_log
    if camera_record:
        provenance['camera_hot_pixel_mask'] = camera_record
        local_record = {'role': 'published_camera_hot_pixel_mask', **camera_record, 'external': False, 'required': True}
        if local_record not in dependencies:
            dependencies.append(local_record)
    if revised:
        required={'config_snapshot':'processing/config_used.ini','recipes':'processing/recipes.json',
            **(session.artifacts.get('processing_required_provenance') or {})}
        for label,relative in required.items():
            path=contained_path(root,relative)
            if not path.is_file():
                raise ValueError(f'REQUIRED_PROVENANCE_MISSING: save {relative} successfully before final publication.')
            provenance[label]={'path':relative,'sha256':file_digest(path)}
        for index,record in enumerate(dependencies):
            if record.get('required'):
                path=contained_path(root,record['path'])
                if record['path'] != CAMERA_MASK_EVIDENCE or camera_record is None:
                    if not path.is_file():raise ValueError('REQUIRED_PROVENANCE_MISSING: '+record['path'])
                provenance['source_content_'+str(index)]={'path':record['path'],'sha256':record['sha256']}
    settings=dict(session.section_config('images'))
    pixel_size=settings.get('pixel_size_um')
    if pixel_size not in (None,''):
        pixel_size=float(pixel_size)*int(settings.get('spatial_pixel_merge',1))
        if not np.isfinite(pixel_size) or pixel_size<=0:
            raise ValueError('images.pixel_size_um must be positive when supplied.')
    else:
        pixel_size=None
    calibrated=bool(session.artifacts.get('nci_calibrated',False))
    quantity=dict(session.artifacts.get('image_quantity') or {'kind':'calibrated_thickness' if calibrated else settings.get('quantity_kind','unknown'),
        'unit':'um' if calibrated else settings.get('unit','')})
    states=session.artifacts.get('image_pixel_states')
    counts=session.artifacts.get('image_contributor_counts')
    windows=session.artifacts.get('image_exposure_windows')
    bounds=session.artifacts.get('image_exposure_bounds')
    semantics=session.artifacts.get('image_timestamp_semantics')
    source_groups=session.artifacts.get('image_source_groups')
    from .pixel_states import is_beam_disruption, beam_events_from_audits, frame_footprint_evidence, validate_saved_footprint
    from .ob_support import OB_DETAILS
    frame_audits=[]
    for label,value in (('states',states),('counts',counts),('windows',windows),('timestamp semantics',semantics),('source groups',source_groups)):
        if value is not None and len(value)!=len(images):
            raise ValueError(f'Published {label} must align with the exact image inventory.')
    output = root / 'images/processed_frames'
    staging_parent = output.parent.resolve()
    while not staging_parent.is_dir():
        staging_parent = staging_parent.parent
    frames=[]
    with tempfile.TemporaryDirectory(prefix='.publish-',dir=staging_parent) as temporary:
        stage=Path(temporary)/'frames';stage.mkdir()
        for index,(image,stamp) in enumerate(zip(images,times)):
            array=np.asarray(image,dtype=np.float32).copy()
            state=None if states is None else states[index]
            eligible,imputed,masked,invalid=pixel_support(array,state)
            fraction,incomplete=area_support(array,state)
            members = source_groups[index] if source_groups is not None else []
            footprint = frame_footprint_evidence(members, fallback=published_basis.get('ob_footprint')) if isinstance(state, dict) and 'ob_target' in state else None
            validate_saved_footprint(state, array.shape, footprint)
            audits=[audit for member in members for audit in member.get('beam_gap_audits',[])]
            if not audits:
                raw_audits=session.artifacts.get('beam_gap_audits') or []
                if len(raw_audits)==len(images) and raw_audits[index]:
                    audits=raw_audits[index] if isinstance(raw_audits[index],list) else [raw_audits[index]]
            frame_audits.append(audits)
            disruption=is_beam_disruption(state) and any(a.get('action')=='beam_disruption' for a in audits)
            if not eligible.any():
                selected=counts[index] if counts is not None else {}
                missing_aggregate=(int(selected.get('nominal_count',0))>1
                    and np.asarray(selected.get('valid_count',0)).shape==array.shape
                    and np.any(np.asarray(selected.get('valid_count',0))>0))
                if not missing_aggregate and not disruption:
                    raise ValueError(f'WHOLLY_INVALID_FRAME: derived frame {index} has no eligible support.')
            array[invalid | masked]=0. if disruption else np.nan
            if isinstance(stamp,datetime):
                if revised:
                    stamp=normalize_timestamp(stamp)[0]
                else:
                    stamp=stamp.astimezone(timezone.utc)
                timestamp=stamp.isoformat()
            else:
                timestamp=None
            filename=f'frame_{index:05d}.tiff';target=stage/filename
            description = (json.dumps({'AcquisitionTime':timestamp,'normalization_basis':_json_value(dose_contract.image_metadata(published_basis))})
                if dose_contract.FIELD in published_basis else (f'AcquisitionTime:{timestamp}' if timestamp else 'Time unavailable'))
            if audits or footprint:
                inline=json.loads(description) if description.startswith('{') else {'AcquisitionTime':timestamp}
                inline['validity_required']=True
                if audits:
                    inline.update(beam_gap_audits=_json_value(audits),beam_disruption=disruption)
                if footprint:
                    inline['ob_footprint']=_json_value(footprint)
                description=json.dumps(inline)
            tifffile.imwrite(target,array,metadata=None,description=description)
            frame={'path':f'images/processed_frames/{filename}','timestamp':timestamp,'shape':list(array.shape),
                'sha256':file_digest(target),'source':Path(paths[index]).name if index<len(paths) else '',
                'timestamp_semantics':semantics[index] if semantics else ('trusted_existing_representative_timestamp' if timestamp else 'unknown')}
            if audits:
                frame['beam_gap_audits']=_json_value(audits)
                frame['beam_disruption']=disruption
            if footprint:
                frame['ob_footprint']=_json_value(footprint)
            if source_groups is not None:
                frame['contributors']=_json_value(source_groups[index])
            elif index<len(paths) and Path(paths[index]).is_file():
                frame['contributors']=[{'source_name':Path(paths[index]).name,'sha256':file_digest(paths[index])}]
            selected_counts=counts[index] if counts is not None else {'nominal_count':1,'valid_count':eligible.astype(int),'imputed_count':(eligible&imputed).astype(int)}
            valid_count=np.asarray(selected_counts['valid_count']);imputed_count=np.asarray(selected_counts['imputed_count'])
            if valid_count.shape!=array.shape or imputed_count.shape!=array.shape:
                raise ValueError('Contributor count shape does not match the published frame.')
            support=stage/(filename+'.validity.npz')
            detail_masks={key:np.asarray(value,dtype=bool) for key,value in (state or {}).items() if key!='imputed_count' and key.startswith(('reason_','imputed_'))} if isinstance(state,dict) else {}
            footprint_arrays={key:state[key] for key in OB_DETAILS if key in state} if footprint else {}
            np.savez_compressed(support,**detail_masks,**footprint_arrays,invalid=invalid,imputed=imputed,masked_out=masked,
                valid=eligible,spatial_area_fraction=fraction,incomplete_area_support=incomplete,
                nominal_count=np.asarray(int(selected_counts['nominal_count'])),valid_count=valid_count,imputed_count=imputed_count)
            if audits or footprint:
                inline['validity_sha256']=file_digest(support)
                tifffile.imwrite(target,array,metadata=None,description=json.dumps(inline))
                frame['sha256']=file_digest(target)
            frame['support']={'path':f'images/processed_frames/{support.name}','sha256':file_digest(support),
                'nominal_count':int(selected_counts['nominal_count']),'count_axes':selected_counts.get('axes','selected temporal sources'),
                'valid_pixels':int(eligible.sum()),'imputed_pixels':int((eligible&imputed).sum()),'masked_pixels':int(masked.sum()),
                'invalid_pixels':int((invalid&~masked).sum()),'state_detail_counts':{key:int(value.sum()) for key,value in detail_masks.items()}}
            if footprint:
                frame['support'].update({key+'_pixels':int((state[key] & eligible).sum())
                                         for key in ('ob_measured','ob_extrapolated','ob_externally_checked')})
                frame['support'].update(ob_target_pixels=int(state['ob_target'].sum()),
                    ob_first_measured_pixels=int((state['ob_first_measured'] & ~masked).sum()),
                    ob_unsupported_pixels=int((state['ob_target'] & ~eligible).sum()))
            actual_windows=canonical_windows(windows[index]) if windows and windows[index] else []
            if actual_windows:
                frame['exposure_windows']=_json_value(actual_windows)
                frame['exposure_start_utc']=min(window['start'] for window in actual_windows).isoformat()
                frame['exposure_end_utc']=max(window['end'] for window in actual_windows).isoformat()
                frame['total_effective_exposure_s']=sum(window['duration_s'] for window in actual_windows)
                frame['count_window_binding']={'derived_tiff_sha256':frame['sha256'],'source_identity_provenance':'source_inventory'}
            elif bounds and bounds[index] is not None:
                start,end=bounds[index]
                if revised:
                    start,end=normalize_timestamp(start)[0],normalize_timestamp(end)[0]
                else:
                    start,end=start.astimezone(timezone.utc),end.astimezone(timezone.utc)
                if start>end:
                    raise ValueError('Exposure starts after its end.')
                frame.update(exposure_start_utc=start.isoformat(),exposure_end_utc=end.isoformat(),exposure_support='bounds_only_not_reconstructed_windows')
            frames.append(frame)
        output_exists = output.exists()
        if output_exists:
            expected={path.name for path in stage.iterdir()}
            existing={path.name for path in output.iterdir() if path.is_file()}
            if existing!=expected or any(file_digest(output/path.name)!=file_digest(path) for path in stage.iterdir()):
                raise ValueError('Published frames or support differ. Choose a new Analysis name; existing files were preserved.')
        payload={'schema_version':SCHEMA_VERSION,'software_version':__version__,
            'experiment':session.artifacts.require('experiment'),'variant':session.section_config('project').get('variant',''),
            'frames':frames,'frame_count':len(frames),'source_image_count':session.artifacts.get('source_tiff_count',len(frames)),
            'timestamp_convention':'aware UTC; null means unavailable, never filesystem mtime',
            'pixel_size_um':pixel_size,'unit':quantity.get('unit',''),'quantity':quantity,
            'nci_calibrated':quantity.get('kind')=='calibrated_thickness',
            'status':inventory.get('status','complete'),'source_inventory':_json_value(inventory),
            'source_dependencies':dependencies,'normalization_basis':_json_value(session.artifacts.get('normalization_basis') or {}),
            'proposal_root_relative':Path(os.path.relpath(proposal,root)).as_posix(),
            'processing_settings':{key:session.config.get(key,{}) for key in ('layout','corrections','background','images')},
            'config_snapshot':'processing/config_used.ini','required_provenance':provenance}
        if camera_evidence:
            payload['camera_hot_pixel_mask'] = camera_evidence
        else:
            payload['processing_settings']['images']={key:value for key,value in payload['processing_settings']['images'].items()
                if key not in {'camera_hot_pixel_mask_path','camera_hot_pixel_mask_sha256'}}
        if any(frame_audits):
            payload['beam_events']=beam_events_from_audits(frame_audits)
            payload['beam_placeholder_count']=sum(bool(frame.get('beam_disruption')) for frame in frames)
            payload['quantitatively_supported_frame_count']=sum(frame['support']['valid_pixels']>0 for frame in frames)
            payload['failed_source_count']=len(inventory.get('failed_sources',[]))
            payload['upstream_reference_failed_source_count']=len((inventory.get('upstream_reference_inventory') or {}).get('failed_sources',[]))
            payload['partial_support_frame_count']=sum(bool(isinstance(state,dict) and np.any(state.get('reason_BEAM_DISRUPTION',False))
                and not is_beam_disruption(state)) for state in (states or []))
            payload['incomplete_pixel_support_frame_count']=sum(frame['support']['invalid_pixels']>0 for frame in frames)
            payload['quantitative_support_status']=('none' if not payload['quantitatively_supported_frame_count'] else
                'partial' if payload['quantitatively_supported_frame_count']<len(frames) or payload['partial_support_frame_count']
                    or payload['incomplete_pixel_support_frame_count'] or payload['beam_placeholder_count'] or payload['failed_source_count']
                    or payload['upstream_reference_failed_source_count'] or inventory.get('status')=='incomplete' else 'complete')
        code_root=Path(__file__).parent
        code_paths=('handover.py','provenance.py','image_io.py','reducers.py','measurements.py','sections/images.py',
            'beam_contract.py','time_contract.py','pixel_states.py','legacy_backend/operando_data.py')
        if PROVENANCE_KEY in provenance:
            code_paths+=('beam_log.py','beam_log_reference.py')
        if 'derivation' in (session.artifacts.get('processing_required_provenance') or {}):
            code_paths+=('processed_variant.py',)
        if mode == 'automatic':
            code_paths += ('automatic_camera_mask.py',)
        elif mode == 'manual':
            code_paths += ('camera_hot_pixels.py',)
        if any(frame.get('ob_footprint') for frame in frames):
            code_paths+=('ob_footprint.py','ob_footprint_io.py','ob_footprint_recipe.py','ob_footprint_stats.py','ob_support.py')
        payload['producing_code']={'version':__version__,'sha256':{name:file_digest(code_root/name) for name in code_paths if (code_root/name).is_file()}}
        identity={key:payload[key] for key in ('frames','pixel_size_um','unit','quantity','nci_calibrated','status','source_inventory','source_dependencies','normalization_basis')}
        if 'beam_events' in payload:identity['beam_events']=payload['beam_events']
        if 'camera_hot_pixel_mask' in payload:identity['camera_hot_pixel_mask']=payload['camera_hot_pixel_mask']
        payload['dataset_id']=hashlib.sha256(json.dumps(identity,sort_keys=True,default=str).encode()).hexdigest()
        if previous_payload is not None and previous_payload.get('dataset_id')!=payload['dataset_id']:
            raise ValueError('Published dataset metadata differs. Use a new Analysis name; previous manifest was preserved.')
        average=session.artifacts.get('average_image_path')
        if average and Path(average).is_file() and Path(average).is_relative_to(root):
            payload['average']=Path(average).relative_to(root).as_posix()
        if mode == 'automatic':
            _verify_automatic_publication_sources(session)
        if camera_bytes is not None:
            _install_camera_evidence(contained_path(root, CAMERA_MASK_EVIDENCE), camera_bytes)
        if not output_exists:
            output.parent.mkdir(parents=True, exist_ok=True)
            stage.rename(output)
        atomic_json(root/MANIFEST,_json_value(payload))
    session.artifacts.put('processed_dataset_path',root/MANIFEST,'images')
    return root/MANIFEST


def require_complete_manifest(dataset, expected_sha256):
    if dataset.get("manifest_sha256") != expected_sha256 or not dataset.get("manifest"):
        raise ValueError("PROCESSING_HANDOFF_MISMATCH: expected the exact verified processing manifest.")
    inventory = dataset.get("source_inventory") or {}
    dependencies = [inventory.get(key) or {} for key in ("upstream_reference_inventory", "upstream_background_inventory")]
    if (dataset.get("status") != "complete" or inventory.get("status") != "complete"
            or inventory.get("failed_sources")
            or any(row.get("status") == "incomplete" or row.get("failed_sources") for row in dependencies)):
        raise ValueError("PROCESSING_HANDOFF_INCOMPLETE: inspect source exclusions before analyzing this subset.")


def load_processed_images(source, *, pattern="", fits_hdu=None, timestamp_timezone="",
                          pixel_size_um=None, unit="", start_time="", interval_seconds=None, scientific_policy="legacy", timestamp_folds=None, quantity_kind="unknown"):
    """Open a portable export or an explicitly selected TIFF/FITS collection.

    A plain directory is non-recursive by default, preventing accidental mixing
    of variants, averages, figures and intermediate frames. Use a deliberate
    pattern for other arrangements. Timing is optional for image-only work.
    """
    source = Path(source).expanduser().resolve()
    if not source.exists():
        raise FileNotFoundError(source)
    manifest = source if source.is_file() and source.name == "processed_dataset.json" else None
    if source.is_dir() and (source / MANIFEST).is_file():
        manifest = source / MANIFEST
    payload = {}
    manifest_sha256 = None
    if manifest:
        root = manifest.parent.parent
        raw_manifest = manifest.read_bytes()
        manifest_sha256 = hashlib.sha256(raw_manifest).hexdigest()
        payload = json.loads(raw_manifest.decode("utf-8"))
        if payload.get("schema_version") not in {1, SCHEMA_VERSION}:
            raise ValueError("Unsupported processed dataset schema; use a compatible pipeline version.")
        from .beam_log_reference import PROVENANCE_KEY, verify_beam_log_record
        for label,record in payload.get('required_provenance',{}).items():
            if label == PROVENANCE_KEY:
                verify_beam_log_record(root, record, verify_frames=True)
            else:
                required=contained_path(root,record['path'])
                if not required.is_file() or file_digest(required)!=record.get('sha256'):
                    raise ValueError(f'Required processing provenance changed or missing: {required}')
        verify_published_automatic_mask(root, payload)
        frames = payload.get("frames", [])
        paths = [contained_path(root, frame["path"]) for frame in frames]
        if len(set(paths)) != len(paths) or len(paths) != payload.get("frame_count"):
            raise ValueError("Processed manifest contains duplicate frames or an incorrect frame count.")
    else:
        root = source.parent if source.is_file() else source
        if source.is_file():
            paths = [source]
        else:
            if Path(pattern or ".").is_absolute() or ".." in Path(pattern or ".").parts:
                raise ValueError("Image pattern must stay inside the selected folder.")
            paths = sorted((path for path in root.glob(pattern or "*") if path.is_file()
                            and path.suffix.lower() in IMAGE_SUFFIXES and not is_all_runs_sum(path)), key=natural_key)
        frames = [{} for _ in paths]
    if not paths:
        raise ValueError("No images found. Select the experiment's frame folder or its processed_dataset.json.")
    from . import dose_normalization as dose_contract
    loaded_basis=dose_contract.check_images(paths)
    if not manifest and loaded_basis:
        payload['normalization_basis']=loaded_basis
        payload['quantity']={'kind':loaded_basis.get('quantity_kind','unknown'),'unit':loaded_basis.get('unit','')}
        payload['unit']=loaded_basis.get('unit','')
    images, times, units, records, pixel_states, contributor_counts, time_provenance = [], [], set(), [], [], [], []
    def manifest_time(value,index,field):
        if value in (None,''):return None,None
        from .time_contract import normalize_timestamp
        folds=timestamp_folds or {}
        fold=folds.get(index,folds.get(str(index))) if isinstance(folds,dict) else folds[index] if folds else None
        return normalize_timestamp(value,source_timezone=timestamp_timezone or None,fold=fold,source=str(manifest)+':'+field)
    for frame_index,(path, frame) in enumerate(zip(paths, frames)):
        if not path.resolve().is_relative_to(root.resolve()):
            raise ValueError(f"Image path escapes the selected folder: {path}")
        if not path.is_file():
            raise FileNotFoundError(f"Processed image missing: {path}")
        if is_all_runs_sum(path):
            raise ValueError(f"Preview sums are not frame inputs: {path}")
        digest = file_digest(path)
        if frame.get("sha256") and digest != frame["sha256"]:
            raise ValueError(f"Processed image changed since publication: {path}")
        folds=timestamp_folds or {}
        fold=folds.get(frame_index,folds.get(str(frame_index))) if isinstance(folds,dict) else folds[frame_index] if folds else None
        array, info = read_image(path, fits_hdu=fits_hdu, timestamp_timezone=timestamp_timezone,
            strict_time=scientific_policy=='v3' and not manifest,timestamp_fold=fold)
        if file_digest(path)!=digest:raise ValueError('SOURCE_CONTENT_CHANGED: image changed during reading: '+str(path))
        if frame.get("shape") and list(array.shape) != frame["shape"]:
            raise ValueError(f"Image shape disagrees with manifest: {path}")
        from .pixel_states import image_beam_evidence, validate_saved_footprint
        from .ob_support import OB_DETAILS
        inline_evidence=image_beam_evidence(path)
        footprint=inline_evidence.get('ob_footprint')
        if manifest and footprint!=frame.get('ob_footprint'):
            raise ValueError('Portable footprint metadata disagrees with image-bound evidence.')
        inline_audits=inline_evidence.get('beam_gap_audits') or ([inline_evidence['beam_gap_audit']] if inline_evidence.get('beam_gap_audit') else [])
        if manifest and inline_audits!=frame.get('beam_gap_audits',[]):
            raise ValueError('Portable beam audits disagree with image-bound evidence.')
        if inline_audits:
            from .beam_contract import validate_bounded_audit
            for audit in inline_audits:
                validate_bounded_audit(audit,audit.get('exposure_windows',[]),dose=audit.get('total_beam_integral'),
                    expected=payload.get('normalization_basis',{}).get('beam_gap_contract'))
            frame['beam_gap_audits']=inline_audits
        if frame.get('support'):
            support=frame['support'];sidecar=contained_path(root,support['path'])
            if not sidecar.is_file() or file_digest(sidecar)!=support.get('sha256'):
                raise ValueError(f'Processed support changed or missing: {sidecar}')
            if footprint and inline_evidence.get('validity_sha256')!=support.get('sha256'):
                raise ValueError('Footprint support digest disagrees with image-bound evidence.')
            with np.load(sidecar,allow_pickle=False) as saved:
                state={key:np.array(saved[key],copy=True) for key in saved.files if key!='imputed_count' and (key in OB_DETAILS or key in {'invalid','imputed','masked_out','spatial_area_fraction','incomplete_area_support'} or key.startswith(('reason_','imputed_')))}
                count={'nominal_count':int(saved['nominal_count']),'valid_count':np.array(saved['valid_count'],copy=True),'imputed_count':np.array(saved['imputed_count'],copy=True),'axes':support.get('count_axes','selected temporal sources')}
            if file_digest(sidecar)!=support.get('sha256'):raise ValueError('SOURCE_CONTENT_CHANGED: support changed during reading: '+str(sidecar))
            from .reducers import pixel_support
            pixel_support(array,state)
            validate_saved_footprint(state,array.shape,footprint)
            if count['valid_count'].shape!=array.shape or count['imputed_count'].shape!=array.shape:
                raise ValueError('Portable contributor-count shape differs from frame shape.')
            if count['nominal_count']<1 or np.any(count['valid_count']<0) or np.any(count['valid_count']>count['nominal_count']) or np.any(count['imputed_count']<0) or np.any(count['imputed_count']>count['valid_count']):
                raise ValueError('Portable contributor counts violate nominal/valid/imputed support ordering.')
        else:
            state=read_pixel_states(path,array)
            from .reducers import pixel_support
            eligible,imputed,_,_=pixel_support(array,state)
            count={'nominal_count':1,'valid_count':eligible.astype(int),'imputed_count':(eligible&imputed).astype(int),'provenance':'legacy_or_plain_source_finite_support'}
        from .reducers import pixel_support
        eligible,_,masked,invalid=pixel_support(array,state)
        array=np.asarray(array,dtype=float).copy()
        array[invalid | masked]=np.nan
        if inline_evidence.get('beam_disruption'):
            from .pixel_states import is_beam_disruption
            if not is_beam_disruption(state) or not any(a.get('action')=='beam_disruption' for a in inline_audits):
                raise ValueError('Portable placeholder requires matching rejection audit and all-invalid disruption masks.')
        pixel_states.append(state);contributor_counts.append(count)
        images.append(array)
        if manifest:
            stamp,provenance=manifest_time(frame.get('timestamp'),frame_index,'timestamp')
        else:stamp,provenance=info['timestamp'],info.get('timestamp_provenance')
        times.append(stamp);time_provenance.append(provenance)
        if info["unit"]:
            units.add(info["unit"])
        records.append({"path": path.relative_to(root).as_posix(), "sha256": digest})
    if len({array.shape for array in images}) != 1:
        raise ValueError("Selected images have different shapes. Select one compatible image stack.")
    if len(units) > 1:
        raise ValueError(f"Selected FITS images have inconsistent units: {sorted(units)}")
    if start_time:
        start = parse_timestamp(start_time, timestamp_timezone)
        if start is None or interval_seconds in (None, "") or float(interval_seconds) <= 0:
            raise ValueError("Explicit timing requires a timezone-qualified start and positive interval_seconds.")
        from datetime import timedelta
        times = [start + timedelta(seconds=i * float(interval_seconds)) for i in range(len(images))]
    size = pixel_size_um if pixel_size_um not in (None, "") else payload.get("pixel_size_um")
    if size is not None and (not np.isfinite(float(size)) or float(size) <= 0):
        raise ValueError("Pixel size must be positive, or blank when unknown.")
    known_times = all(time is not None for time in times)
    if known_times and times != sorted(times):
        if manifest:
            raise ValueError("Published frame timestamps are not chronological. Check the source manifest.")
        # Resumed legacy runs can have names that do not sort by acquisition
        # time. Keep every array, timestamp and provenance record aligned.
        order = sorted(range(len(times)), key=times.__getitem__)
        paths, images, times, records, pixel_states, contributor_counts, frames,time_provenance = ([values[i] for i in order]
                                        for values in (paths, images, times, records, pixel_states, contributor_counts, frames,time_provenance))
    from .pixel_states import beam_events_from_audits
    portable_events=beam_events_from_audits([frame.get('beam_gap_audits',[]) for frame in frames])
    if manifest and portable_events!=payload.get('beam_events',[]):
        raise ValueError('Portable beam events disagree with image-bound audits.')
    payload['beam_events']=portable_events
    identity = payload.get("dataset_id") or hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()
    exposures = []
    exposure_provenance=[]
    for frame_index,frame in enumerate(frames):
        start,start_prov=manifest_time(frame.get('exposure_start_utc'),frame_index,'exposure_start_utc')
        end,end_prov=manifest_time(frame.get('exposure_end_utc'),frame_index,'exposure_end_utc')
        if (start is None) != (end is None) or (start is not None and start>end):
            raise ValueError('Exposure metadata requires ordered start/end UTC bounds.')
        exposures.append((start,end) if start is not None else None)
        exposure_provenance.append({'start':start_prov,'end':end_prov})
    declared_quantity=payload.get('quantity') or {'kind':quantity_kind,'unit':str(unit or payload.get('unit') or next(iter(units),''))}
    calibrated_flag=bool(payload.get('nci_calibrated',False))
    if scientific_policy=='v3' and calibrated_flag and declared_quantity.get('kind') in {'generic_signal','reconstructed_counts','normalized_counts','reference_ratio'}:
        raise ValueError('QUANTITY_CALIBRATION_CONFLICT: manifest calibration flag contradicts its declared quantity kind.')
    effective_unit=str(unit or payload.get('unit') or next(iter(units),''))
    if scientific_policy=='v3' and calibrated_flag and effective_unit and effective_unit.strip().casefold() not in {'um','µm','μm'}:
        raise ValueError('CALIBRATION_UNIT_CONFLICT: manifest calibrated-thickness flag contradicts its explicit units.')
    return {"root": root, "paths": paths, "images": images, "times": times, "exposure_bounds": exposures,
            "pixel_size_um": float(size) if size is not None else None,
            "unit": str(unit or payload.get("unit") or next(iter(units), "")),
            "nci_calibrated": calibrated_flag,
            "experiment": payload.get("experiment") or root.name,
            "dataset_id": identity, "manifest": manifest, "manifest_sha256": manifest_sha256,
            "timing_available": known_times, "records": records,
            "timestamp_provenance":time_provenance,"exposure_timestamp_provenance":exposure_provenance,
            "pixel_states":pixel_states,"contributor_counts":contributor_counts,
            "exposure_windows":[frame.get('exposure_windows',[]) for frame in frames],
            "timestamp_semantics":[frame.get('timestamp_semantics','trusted_existing_representative_timestamp' if stamp else 'unknown') for frame,stamp in zip(frames,times)],
            "quantity":declared_quantity,
            "source_image_count":payload.get('source_image_count',len(paths)),
            "source_dependencies":payload.get('source_dependencies',[]),"normalization_basis":payload.get('normalization_basis',{}),
            **({'camera_hot_pixel_mask':payload['camera_hot_pixel_mask']} if payload.get('camera_hot_pixel_mask') else {}),
            "source_dependency_status":source_dependency_status(root,payload.get('source_dependencies',[])),
            "proposal_root":(root/payload['proposal_root_relative']).resolve() if payload.get('proposal_root_relative') is not None else None,
            "source_inventory":payload.get('source_inventory',{}),"status":payload.get('status','legacy_or_imported'),
            "beam_events":payload.get("beam_events",[]),
            "beam_gap_audits":[frame.get("beam_gap_audits",[]) for frame in frames],
            "schema_version":payload.get('schema_version'),"source_groups":[frame.get('contributors',[]) for frame in frames]}
