"""Scientific source support shared by correction and reference/BG preparation."""
from pathlib import Path
import hashlib
import io
import json

import numpy as np

from .reducers import pixel_support
from .time_contract import ContractError
from .ob_support import OB_DETAILS, ob_masks, combine_ob_footprint, subtract_ob_first_measured


def read_pixel_states(path, image, *, return_content_records=False):
    """Load boolean source states, retaining finite-invalid pixels and details."""
    shape = np.shape(image)
    state = {'invalid': ~np.isfinite(image), 'imputed': np.zeros(shape, bool),
             'masked_out': np.zeros(shape, bool)}
    sidecar = Path(str(path) + '.validity.npz')
    records=[]
    evidence = image_beam_evidence(path)
    footprint = evidence.get("ob_footprint")
    audits=evidence.get('beam_gap_audits') or ([evidence['beam_gap_audit']] if evidence.get('beam_gap_audit') else [])
    for audit in audits:
        if audit.get('policy')=='bounded_hold':
            from .beam_contract import validate_bounded_audit
            basis=evidence.get('normalization_basis') or {}
            validate_bounded_audit(audit,audit.get('exposure_windows',[]),dose=audit.get('total_beam_integral'),
                expected=basis.get('beam_gap_contract'))
    if (evidence.get('validity_required') or audits or footprint) and not sidecar.is_file():
        raise ContractError('SOURCE_STATE_REQUIRED', 'Image scientific evidence requires its validity sidecar.', source=str(path))
    if footprint and not evidence.get('validity_sha256'):
        raise ContractError('OB_FOOTPRINT_SUPPORT_INVALID', 'Footprint output requires an image-bound validity digest.', source=str(path))
    if sidecar.is_file():
        content=sidecar.read_bytes()
        if evidence.get('validity_sha256') and hashlib.sha256(content).hexdigest()!=evidence['validity_sha256']:
            raise ContractError('SOURCE_STATE_CHANGED','Required validity sidecar bytes changed.',source=str(path))
        records.append({'role':'mask','path':str(sidecar.resolve()),'sha256':hashlib.sha256(content).hexdigest()})
        try:
            with np.load(io.BytesIO(content), allow_pickle=False) as saved:
                for name in saved.files:
                    if name in OB_DETAILS:
                        state[name] = np.array(saved[name], copy=True)
                        continue
                    if name in {'valid', 'invalid', 'imputed', 'masked_out', 'incomplete_area_support', 'spatial_area_fraction'} or name.startswith(('reason_', 'imputed_')) and name != 'imputed_count':
                        values = np.array(saved[name], copy=True)
                        if values.shape != shape or (name != 'spatial_area_fraction' and values.dtype != np.dtype(bool)):
                            raise ContractError('SOURCE_STATE_INVALID', 'Source validity arrays must be boolean and match the image.', source=str(path), state=name)
                        state[name] = values
        except (OSError, ValueError, EOFError) as exc:
            if isinstance(exc,ContractError):raise
            raise ContractError('SOURCE_STATE_INVALID','Source validity companion cannot be decoded.',source=str(path)) from exc
        if 'valid' in state:
            state['invalid'] |= ~state.pop('valid') & ~state['masked_out']
    validate_saved_footprint(state, shape, footprint)
    if evidence.get('beam_disruption'):
        audit=evidence.get('beam_gap_audit') or {}
        audits=evidence.get('beam_gap_audits') or [audit]
        if not any(row.get('action')=='beam_disruption' for row in audits) or not is_beam_disruption(state):
            raise ContractError('BEAM_DISRUPTION_EVIDENCE_INVALID', 'Placeholder requires matching rejection audit and all-invalid disruption masks.', source=str(path))
    _, _, masked, invalid = pixel_support(image, state)
    state['invalid'] = invalid & ~masked
    return (state,records) if return_content_records else state


def validate_saved_footprint(state, shape, evidence):
    """Check that saved validity masks and OB evidence travel together."""
    masks = ob_masks(state, shape, saved=True)
    if bool(evidence) != (masks is not None):
        raise ContractError('OB_FOOTPRINT_SUPPORT_INVALID', 'The footprint declaration and support arrays must accompany each other.')
    if masks is not None:
        for reason, name in (('reason_OB_EXTRAPOLATED', 'ob_extrapolated'), ('reason_OB_UNSUPPORTED', 'ob_unsupported')):
            if not np.array_equal(np.asarray(state.get(reason, np.zeros(shape, bool))), masks[name]):
                raise ContractError('OB_FOOTPRINT_SUPPORT_INVALID', f'{reason} disagrees with its support mask.')


def frame_footprint_evidence(members, *, fallback=None):
    """Keep the reference evidence through a temporal merge or an average."""
    records = []
    for member in members:
        item = member.get("ob_footprint")
        if item and item not in records:
            records.append(item)
    if not records:
        return fallback
    return records[0] if len(records) == 1 else {"contributors": records}


def state_details(state):
    """Masks and area metadata beyond the three primary state classes."""
    return {key: np.array(value, copy=True) for key, value in (state.items() if isinstance(state,dict) else [])
            if key.startswith(('reason_', 'imputed_')) or key in OB_DETAILS or key in {'spatial_area_fraction', 'incomplete_area_support'}}


def result_pixel_states(result):
    """Convert correction result masks without losing diagnostic provenance."""
    masked = np.asarray(result['masked_out_mask'], bool)
    return {**result.get('pixel_state_details', {}),
            **{'reason_' + key: value for key, value in result['invalid_reasons'].items()},
            'invalid': ~np.asarray(result['valid_mask'], bool) & ~masked,
            'imputed': result['imputed_mask'], 'masked_out': masked}


def image_beam_evidence(path):
    """Read portable inline evidence without inventing metadata for legacy inputs."""
    path=Path(path)
    if path.suffix.lower() not in {'.tif','.tiff'}:
        return {}
    import tifffile
    with tifffile.TiffFile(path) as handle:
        try:
            value=json.loads(handle.pages[0].description or '{}')
        except (TypeError,ValueError):
            return {}
    return value if isinstance(value,dict) else {}


def is_beam_disruption(state):
    """Recognize only an intentional wholly invalid bounded rejection."""
    if not isinstance(state,dict) or 'reason_BEAM_DISRUPTION' not in state:
        return False
    reason=np.asarray(state['reason_BEAM_DISRUPTION'],bool)
    invalid=np.asarray(state.get('invalid',False),bool)
    masked=np.asarray(state.get('masked_out',np.zeros(reason.shape,bool)),bool)
    return bool(reason.size and reason.shape==invalid.shape and masked.shape==reason.shape
        and np.all(reason | masked) and np.all(invalid | masked)
        and not np.any(np.asarray(state.get('imputed',False),bool)))


def beam_events_from_audits(frame_audits):
    """Deduplicate full beam-log intervals; clipped exposure pieces remain evidence."""
    by_interval={}
    for frame_index,audits in enumerate(frame_audits):
        for audit in audits or []:
            if not audit or audit.get('policy')!='bounded_hold':continue
            for interval in audit.get('intervals',[]):
                left=interval.get('gap_start');right=interval.get('gap_end')
                if left is None or right is None:
                    raise ContractError('BEAM_EVENT_TIMING_UNKNOWN','Full beam-history interval endpoints are required.')
                start=event_timestamp(left);end=event_timestamp(right)
                if end<=start:raise ContractError('BEAM_EVENT_TIMING_INVALID','Beam-history event requires ordered full endpoints.')
                rejected=audit.get('action')=='beam_disruption'
                event_type='beam_history_missing' if rejected else 'beam_history_held'
                key=(start.value,end.value)
                event=by_interval.setdefault(key,{'event_type':event_type,
                    'action':audit.get('action'),
                    'reason':'BEAM_DISRUPTION' if rejected else 'BEAM_HISTORY_HELD',
                    'label':'Beam disruption (missing history)' if rejected else 'Missing beam history (accepted hold)',
                    'start':start.isoformat(),'end':end.isoformat(),'timing_confidence':'recorded_log_interval',
                    'constituents':[]})
                if rejected:
                    event.update(event_type='beam_history_missing',action='beam_disruption',reason='BEAM_DISRUPTION',
                        label='Beam disruption (missing history)')
                constituent={'frame_index':frame_index,'action':audit.get('action'),
                    'overlap_start':interval.get('start'),'overlap_end':interval.get('end'),
                    'overlap_duration_s':interval.get('overlap_duration_s')}
                if constituent not in event['constituents']:event['constituents'].append(constituent)
    return merge_history_events(list(by_interval.values()))


def merge_history_events(events):
    """Merge touching full spans of the same class before display thresholding."""
    output=[]
    for event in sorted(events,key=lambda item:(item['event_type'],event_timestamp(item['start']).value,event_timestamp(item['end']).value)):
        event={**event,'constituents':list(event.get('constituents',[]))}
        start=event_timestamp(event['start']);end=event_timestamp(event['end'])
        event.update(start=start.isoformat(),end=end.isoformat())
        previous=output[-1] if output else None
        if previous and previous['event_type']==event['event_type'] and start<=event_timestamp(previous['end']):
            previous['end']=max(event_timestamp(previous['end']),end).isoformat()
            for item in event['constituents']:
                if item not in previous['constituents']:previous['constituents'].append(item)
        else:output.append(event)
    for event in output:
        event['duration_seconds']=(event_timestamp(event['end']).value-event_timestamp(event['start']).value)/1e9
    return output


def event_timestamp(value):
    """Canonical aware UTC event instant, preserving integer nanoseconds."""
    import pandas as pd
    try:
        stamp=pd.Timestamp(value)
        if pd.isna(stamp) or stamp.tzinfo is None:raise ValueError('Aware event timestamp required')
        return stamp.tz_convert('UTC')
    except (TypeError,ValueError) as exc:
        raise ContractError('BEAM_EVENT_TIMING_INVALID','Event timestamp must be known and timezone-aware.') from exc
