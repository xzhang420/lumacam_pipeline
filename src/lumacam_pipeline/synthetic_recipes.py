"""Executable, local-only examples for the three documented task families.

`create` makes new tiny synthetic inputs. `validate` only reads. `run` executes
only its displayed preparation/processing or analysis plan. No raw reduction,
beamline access, network service or inferred scientific declaration is used.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import shutil

FAMILIES = {'exsitu':('shared','first_frames'), 'operando':('with_ec','without_ec'),
            'portable':('tiff','fits','generic','tof')}
START = datetime(2026,1,1,tzinfo=timezone.utc)
VARIANT = '3to1000'

# These choices are supplied by the synthetic author, never inferred for real data.
DECISION_VALUES = {
    'exsitu.reference_experiment':'exp001_OB', 'exsitu.background_experiment':'exp002_BG',
    'exsitu.sample_experiments':['exp003_sample_A','exp004_sample_B'],
    'exsitu.reference_thickness_um':2., 'exsitu.quantity_kind':'calibrated_thickness',
    'exsitu.nominal_exposure_seconds':4., 'exsitu.beam_max_interval_seconds':8.,
    'exsitu.beam_timezone':'Europe/Zurich',
    'exsitu.reference_bin_x':1, 'exsitu.reference_bin_y':1, 'exsitu.background_first_n':2,
    'operando.quantity_kind':'calibrated_thickness', 'operando.unit':'um',
    'operando.pixel_size_um':1000., 'operando.roi':{'x0':8,'y0':8,'r0':6},
    'operando.electrode_area_mm2':113., 'operando.active_threshold':.5,
    'ec.capacity_semantics':'resetting_counter', 'ec.file_boundary_policy':'continuation',
    'ec.reset_policy':'declared_segments', 'ec.reset_tolerance_mah':1e-10,
    'ec.capacity_anchor':'zero_at_first', 'ec.adding_current_sign':'negative',
    'ec.zero_current_ma':1., 'ec.capacity_to_thickness':.5,
    'ec.conversion_basis':'Synthetic author declaration: 0.5 um per mAh; no material claim.',
    'ec.segments':[{'index':0,'event':'anchor','polarity':'adding'},
                   {'index':3,'event':'restart','polarity':'removing'}],
    'ec.tolerance_seconds':30.,
    'portable.tiff.timestamp_timezone':'UTC', 'portable.fits.fits_hdu':'0',
    'portable.tiff.quantity_kind':'generic_signal', 'portable.tiff.unit':'a.u.',
    'portable.fits.quantity_kind':'generic_signal', 'portable.fits.unit':'a.u.',
    'portable.generic.quantity_kind':'generic_signal', 'portable.generic.unit':'a.u.',
    'portable.tof.axis_order':'CYX', 'portable.tof.axis_values':[1.,2.,3.],
    'portable.tof.axis_label':'Synthetic ToF channel',
}
QUESTIONS = {
    'timestamp_timezone':('TIMEZONE_REQUIRED','Which timezone interprets the naive image acquisition timestamps?'),
    'fits_hdu':('FITS_HDU_REQUIRED','Which image HDU is the intended FITS data product?'),
    'reference_experiment':('REFERENCE_REQUIRED','Which experiment is the declared shared reference?'),
    'background_experiment':('BACKGROUND_REQUIRED','Which separate experiment supplies the shared background?'),
    'sample_experiments':('SAMPLE_SELECTION_REQUIRED','Which exact sample experiments are authorized for this batch?'),
    'reference_thickness_um':('CALIBRATION_REQUIRED','What declared reference thickness in um applies to this direct-intensity calibration?'),
    'quantity_kind':('QUANTITY_DECLARATION_REQUIRED','What quantity kind is established by input metadata or your explicit declaration?'),
    'unit':('EC_UNIT_MAPPING_REQUIRED','What units are established for these already-processed image values?'),
    'nominal_exposure_seconds':('EXPOSURE_TARGET_REQUIRED','What compatible nominal exposure target in seconds applies to sample, reference and background?'),
    'beam_timezone':('TIMEZONE_REQUIRED','What timezone interprets the naive beam-history timestamps?'),
    'beam_max_interval_seconds':('BEAM_INTERVAL_REQUIRED','What maximum supported beam interval in seconds is declared?'),
    'reference_bin_x':('REFERENCE_PREPARATION_REQUIRED','What horizontal reference preparation block size is authorized?'),
    'reference_bin_y':('REFERENCE_PREPARATION_REQUIRED','What vertical reference preparation block size is authorized?'),
    'background_first_n':('BACKGROUND_SELECTION_REQUIRED','How many original first acquisition records define the baseline?'),
    'pixel_size_um':('CALIBRATION_REQUIRED','What positive calibrated pixel size in um is established?'),
    'roi':('ROI_REQUIRED','Which declared image ROI represents the region to measure?'),
    'electrode_area_mm2':('ELECTRODE_AREA_REQUIRED','What physical electrode area in mm2 is the area-integral denominator?'),
    'active_threshold':('ACTIVE_THRESHOLD_REQUIRED','What explicit active threshold in image units is authorized?'),
    'capacity_semantics':('CAPACITY_SEMANTICS_REQUIRED','Does capacity mean a resetting counter, signed cumulative capacity, or disabled thickness conversion?'),
    'file_boundary_policy':('FILE_BOUNDARY_REQUIRED','Does the capacity counter continue or restart at file boundaries?'),
    'reset_policy':('COUNTER_RESET_POLICY_REQUIRED','Which declared segment events or explicit legacy decrease policy identify resets?'),
    'reset_tolerance_mah':('COUNTER_RESET_TOLERANCE_REQUIRED','What nonnegative reset tolerance in mAh is declared?'),
    'capacity_anchor':('CAPACITY_ANCHOR_REQUIRED','Should zero be anchored at the first observed valid sample, or is an earlier origin declared?'),
    'adding_current_sign':('COUNTER_POLARITY_REQUIRED','Which current sign adds capacity?'),
    'zero_current_ma':('CURRENT_DEADBAND_REQUIRED','What current deadband in mA defines rest?'),
    'capacity_to_thickness':('CAPACITY_CONVERSION_REQUIRED','What positive capacity-to-thickness factor and calibration basis are declared?'),
    'conversion_basis':('CAPACITY_CONVERSION_REQUIRED','What calibration basis supports the declared capacity-to-thickness factor?'),
    'segments':('COUNTER_SEGMENT_REQUIRED','Which full-record segment indices, restart events and polarities are declared?'),
    'tolerance_seconds':('MATCH_TOLERANCE_REQUIRED','What finite nearest-time tolerance in seconds is authorized?'),
    'axis_order':('TOF_AXIS_REQUIRED','Which stored axis order is declared for this reconstructed cube?'),
    'axis_values':('TOF_AXIS_REQUIRED','What explicit axis values correspond to the reconstructed channels?'),
    'axis_label':('TOF_AXIS_REQUIRED','What physical axis label or explicitly generic channel label is established?'),
}


def _json(path, value):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(value,indent=2,sort_keys=True,default=str)+'\n',encoding='utf-8')


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def requirements(family,variant):
    if family not in FAMILIES or variant not in FAMILIES[family]:
        raise ValueError(f'Choose one documented family/variant: {FAMILIES}')
    if family=='exsitu':
        names=['reference_experiment','sample_experiments','reference_thickness_um','beam_max_interval_seconds','beam_timezone']
        if variant=='shared':names+=['background_experiment']
        else:names+=['background_first_n']
        return ['exsitu.'+name for name in names]
    if family=='operando':
        names=['pixel_size_um','roi','electrode_area_mm2','active_threshold']
        return ['operando.'+name for name in names]+([key for key in DECISION_VALUES if key.startswith('ec.')] if variant=='with_ec' else [])
    if variant=='tiff':return ['portable.tiff.timestamp_timezone']
    if variant=='fits':return ['portable.fits.fits_hdu']
    return []



def _decisions(root,family,variant,omit=None):
    payload=json.loads((Path(root)/'decisions.json').read_text(encoding='utf-8'))
    if payload.get('synthetic') is not True:
        raise ValueError('SYNTHETIC_FIXTURE_REQUIRED: use only a newly generated tiny fixture root.')
    decisions=payload['decisions']
    prefix=family+'.' if family!='portable' else f'portable.{variant}.'
    values={key:entry['value'] for key,entry in decisions.items() if key!=omit and (key.startswith(prefix) or family=='operando' and variant=='with_ec' and key.startswith('ec.')) and isinstance(entry,dict) and 'value' in entry and entry.get('source')}
    issues=[]
    for key in requirements(family,variant):
        if key not in values:
            code,question=QUESTIONS[key.rsplit('.',1)[-1]]
            issues.append({'code':code,'setting':key,'message':f'Required declaration missing: {key}.','question':question})
    return values,issues


def _experiment(layout,name,values,offset):
    import numpy as np
    import tifffile
    from .legacy_backend.operando_data import get_exposure_windows
    from .beam_contract import canonical_windows
    metadata=layout/'metadata'/name;metadata.mkdir(parents=True)
    runs=[f'{name}_{index:05d}' for index in range(len(values))]
    _json(metadata/'experiment.json',{'experiment':name,'expected_runs':runs,'runs':{run:{'status':'completed'} for run in runs},'synthetic':True})
    for index,(run,value) in enumerate(zip(runs,values)):
        start=START+timedelta(seconds=offset+8*index);end=start+timedelta(seconds=4)
        folder=metadata/run;folder.mkdir()
        _json(folder/'acquisition.json',{'run':run,'status':'completed','started_at':start.isoformat(),'ended_at':end.isoformat(),'synthetic':True})
        final=layout/'final'/name/VARIANT;final.mkdir(parents=True,exist_ok=True)
        path=final/f'{run}_sumImage_{VARIANT}.tiff'
        tifffile.imwrite(path,np.full((16,16),value,np.float32),metadata=None,description=f'Synthetic reconstructed counts\nAcquisitionTime:{(start+timedelta(seconds=2)).isoformat()}')
        windows=canonical_windows(get_exposure_windows(metadata_dir=folder,tpx_folder=None,scientific_policy='v3'))
        _json(str(path)+'.count_windows.json',{'schema':'lumacam-count-window-binding','schema_version':1,
            'source_sha256':_digest(path),'included_records':[str(row.get('file_name')) for row in windows],'excluded_records':[],
            'included_windows':[{'file_name':row.get('file_name'),'start_unix_ns':row['start_unix_ns'],'end_unix_ns':row['end_unix_ns']} for row in windows]})


def create_recipes(output):
    """Create an entirely new tiny example root; existing directories are refused."""
    import numpy as np
    import tifffile
    from astropy.io import fits
    from .config import initialize_config
    root=Path(output).expanduser().resolve();root.mkdir(parents=True,exist_ok=False)
    decisions={'schema_version':1,'synthetic':True,'source':'bundled synthetic fixture author; never real-data defaults',
        'decisions':{key:{'value':value,'source':'synthetic_fixture_author','rationale':'Known by construction of this tiny fixture.'} for key,value in DECISION_VALUES.items()}}
    _json(root/'decisions.json',decisions)
    proposal=root/'proposal';layout=proposal/'reduced/data/experiment'
    for name in ('derived','logs','.work'):(layout/name).mkdir(parents=True)
    for name,values,offset in [('exp001_OB',[20,20],0),('exp002_BG',[4,4],16),
                               ('exp003_sample_A',[10,20],32),('exp004_sample_B',[20,30],48)]:
        _experiment(layout,name,values,offset)
    beam=proposal/'reduced/data/beamhistory/beam.csv';beam.parent.mkdir(parents=True)
    from zoneinfo import ZoneInfo
    beam.write_text(''.join(f'{(START+timedelta(seconds=second)).astimezone(ZoneInfo("Europe/Zurich")).replace(tzinfo=None).isoformat()},2\n' for second in range(0,65,4)),encoding='utf-8')
    operando=root/'processed_operando';operando.mkdir()
    yy,xx=np.indices((16,16))
    for index,value in enumerate([.1,.4,.8,.7,.3,.05]):
        image=np.full((16,16),value,np.float32)+(xx-7.5)*.002
        if index==2:image[8,8]=np.nan  # Deliberately exercise missing ROI support.
        tifffile.imwrite(operando/f'frame_{index:03d}.tiff',image,metadata=None,
            description=f'Synthetic already-processed calibrated values; not material identification\nAcquisitionTime:{(START+timedelta(seconds=index*10)).isoformat()}')
    echem=root/'electrochemistry.txt'
    echem.write_text('time/s\tEwe/V\t<I>/A\tCapacity/A.h\tcycle number\n'+''.join(
        f'{(START+timedelta(seconds=index*10)).isoformat()}\t{potential}\t{current}\t{capacity}\t1\n'
        for index,(potential,current,capacity) in enumerate(zip([.2,.15,.1,.12,.18,.22],[-.005]*3+[.005]*3,[0,.001,.002,0,.001,.002]))),encoding='utf-8')
    for kind in ('tiff','fits','generic'):
        folder=root/f'portable_{kind}';folder.mkdir()
        for index,value in enumerate([0,2,4]):
            array=np.full((12,12),value,np.float32)
            stamp=(START+timedelta(seconds=index*20)).isoformat()
            if kind=='fits':
                header=fits.Header({'BUNIT':'a.u.','DATE-OBS':stamp})
                fits.HDUList([fits.PrimaryHDU(array,header=header),fits.ImageHDU(array+100,header=header,name='OTHER_PRODUCT')]).writeto(folder/f'frame_{index:03d}.fits')
            else:
                stored_stamp=stamp.replace('+00:00','') if kind=='tiff' else stamp
                tifffile.imwrite(folder/f'frame_{index:03d}.tiff',array,metadata=None,description=f'Synthetic already-processed generic values\nAcquisitionTime:{stored_stamp}')
    _json(root/'reconstructed_tof.metadata.json',{'synthetic':True,'axis_order':'CYX','axis_values':[1.,2.,3.],'axis_label':'Synthetic ToF channel','quantity_kind':'reconstructed_counts','unit':'counts'})
    np.save(root/'reconstructed_tof.npy',np.stack([np.ones((12,12),np.float32)*index for index in (1,2,3)]))
    for family,variants in FAMILIES.items():
        for variant in variants:
            values,_=_decisions(root,family,variant)
            _,config,_,_=_plan(root,family,variant,values)
            from .paths import resolve_config_paths
            template=root/'configs'/f'{family}_{variant}.ini'
            template_values=deepcopy(config)
            if family=='exsitu':
                template_values['project']['data_path']='../proposal'
                for key in ('reference_dir','beamhistory_path','reference_beamhistory_path'):
                    template_values['corrections'][key]=Path(template_values['corrections'][key]).relative_to(proposal).as_posix()
            else:
                template_values.setdefault('input',{}).update(path='../'+('processed_operando' if family=='operando' else 'reconstructed_tof.npy' if variant=='tof' else f'portable_{variant}'),cube=variant=='tof')
                template_values.setdefault('visualization',{})['output_root']='../analysis'
                if family=='operando':template_values['electrochemistry']['path']='../electrochemistry.txt'
                if variant=='tof':template_values['tof_cube']['path']='../reconstructed_tof.npy'
            # Verify the same public resolver used by real saved configs.
            resolve_config_paths(template_values,template,role='processing' if family=='exsitu' else 'visualization')
            initialize_config(template, 'operando_nci' if family=='operando' else 'tof' if variant in ('generic','tof') else 'exsitu',values=template_values)
    inputs={path.relative_to(root).as_posix():_digest(path) for path in root.rglob('*') if path.is_file()}
    _json(root/'fixture_manifest.json',{'synthetic':True,'inputs':inputs,
        'expected':{'shared_sample_A':[.6,1.6],'shared_sample_B':[1.6,2.6],
            'first_frames_change':[-.5,.5],'ec_net_capacity_mAh':[0,1,2,2,1,0],
            'ec_thickness_um':[0,.5,1,1,.5,0],'portable_mean':[0,2,4],
            'tof_integrated':6.,'tof_spectrum':[144,288,432]}})
    return root


def _plan(root,family,variant,decisions):
    root=Path(root).resolve();get=decisions.__getitem__
    reports={'enabled':True,'style':'concise'}
    if family=='exsitu':
        proposal=root/'proposal';reference=get('exsitu.reference_experiment')
        config={'workflow':{'role':'processing','scientific_policy':'v3'},
            'project':{'data_path':str(proposal),'variant':VARIANT,'analysis_name':f'recipe_{variant}'},
            'corrections':{'enabled':True,'beam_enabled':True,'reference_enabled':True,
                'reference_dir':str(proposal/'reduced/data/experiment/final'/reference),
                'reference_input_mode':'source','beamhistory_path':str(proposal/'reduced/data/beamhistory/beam.csv'),
                'reference_beamhistory_path':str(proposal/'reduced/data/beamhistory/beam.csv'),
                'quantity_kind':decisions.get('exsitu.quantity_kind','unknown'),'reference_thickness_um':get('exsitu.reference_thickness_um'),
                'nominal_exposure_seconds':decisions.get('exsitu.nominal_exposure_seconds'),
                'reference_bin_x':decisions.get('exsitu.reference_bin_x',2),'reference_bin_y':decisions.get('exsitu.reference_bin_y',2),
                'file_filter':VARIANT,'allow_partial':False},
            'timing':{'beam_max_interval_seconds':get('exsitu.beam_max_interval_seconds'),'beam_timezone':get('exsitu.beam_timezone'),'beam_gap_policy':'strict'},
            'background':{'enabled':True,'source_mode':'shared' if variant=='shared' else 'first_frames',
                'n_images':get('exsitu.background_first_n'),'clip_negatives':False,'allow_partial':False},
            'images':{'quantity_kind':decisions.get('exsitu.quantity_kind','unknown'),'unit':'um','pixel_size_um':1000.,'frames_per_merge':1},
            'shared_setup':{'reference_set':f'recipe_{variant}'},'reports':reports}
        return proposal,config,['corrections','background','images','average'],False
    if family=='operando':
        ec={key[3:]:value for key,value in decisions.items() if key.startswith('ec.') and key!='ec.tolerance_seconds'}
        ec.update(enabled=variant=='with_ec',path=str(root/'electrochemistry.txt'),report_summary=False,
            capacity_semantics=ec.get('capacity_semantics','disabled'),thickness_requested=variant=='with_ec')
        config={'workflow':{'role':'visualization','scientific_policy':'v3'},'input':{'quantity_kind':decisions.get('operando.quantity_kind','unknown'),'unit':decisions.get('operando.unit',''),'pixel_size_um':get('operando.pixel_size_um')},
            'image_measurements':{'region':'circle','roi':get('operando.roi'),'methods':['mean','median','area_normalized','active_mean'],
                'primary_method':'mean','electrode_area_mm2':get('operando.electrode_area_mm2'),'active_threshold':get('operando.active_threshold'),'include_imputed':True},
            'inhomogeneity':{'active_threshold':get('operando.active_threshold'),'include_imputed':True,'dpi':75},
            'electrochemistry':ec,'synchronization':{'tolerance_seconds':decisions.get('ec.tolerance_seconds',30.),'allow_extrapolation':False},
            'selection':{'indices':[0,2,5],'use_detected_events':False},'image_plot':{'dpi':75},
            'combined_plot':{'dpi':75,'show_current':True,'thickness_traces':'both'},
            'csv_export':{'include_comparison':variant=='with_ec','tolerance_seconds':decisions.get('ec.tolerance_seconds',30.)},
            'visualization':{'export_layout':'flat','profile':f'{family}_{variant}'},'reports':reports}
        actions=['image_measurements','quality']
        if variant=='with_ec':actions+=['electrochemistry','synchronization']
        actions+=['selection','inhomogeneity']
        if variant=='with_ec':actions+=['combined_plot']
        actions+=['image_plot','csv_export']
        return root/'processed_operando',config,actions,False
    cube=variant=='tof'
    config={'workflow':{'role':'visualization','scientific_policy':'v3'},'input':{'quantity_kind':decisions.get(f'portable.{variant}.quantity_kind','unknown'),
        'unit':decisions.get(f'portable.{variant}.unit','')},
        'visualization':{'export_layout':'flat','profile':f'{family}_{variant}'},'reports':reports,
        'image_measurements':{'region':'whole','methods':['mean','median'],'primary_method':'mean'},
        'selection':{'indices':[0,1,2],'use_detected_events':False},'image_plot':{'dpi':75}}
    for section in ('image_plot','individual_image_plots','image_video','combined_video','nci_event_outputs'):
        config.setdefault(section,{}).update(scalebar_length_um=0,scalebar_label='')
    if variant=='tiff':config['input']['timestamp_timezone']=get('portable.tiff.timestamp_timezone')
    if variant=='fits':config['input']['fits_hdu']=get('portable.fits.fits_hdu')
    if cube:
        metadata=json.loads((root/'reconstructed_tof.metadata.json').read_text())
        config['input'].update(quantity_kind=metadata['quantity_kind'],unit=metadata['unit'])
        config['tof_cube']={'enabled':True,'axis_order':decisions.get('portable.tof.axis_order',metadata['axis_order']),
            'axis_values':decisions.get('portable.tof.axis_values',metadata['axis_values']),'axis_label':decisions.get('portable.tof.axis_label',metadata['axis_label']),'bands':[[1,2]]}
    return root/'reconstructed_tof.npy' if cube else root/f'portable_{variant}',config,['tof_cube'] if cube else ['image_measurements','quality','selection','image_plot','csv_export'],cube


def validate_recipe(root,family,variant,*,omit=None):
    """Return read-only readiness; missing choices are questions, never defaults."""
    from .preflight import preflight_processing,preflight_visualization
    root=Path(root).expanduser().resolve();decisions,issues=_decisions(root,family,variant,omit)
    report={'schema_version':1,'synthetic':True,'family':family,'variant':variant,'read_only':True,
        'valid':False,'issues':issues,'decisions_source':str(root/'decisions.json'),
        'decision_sources':{key:'synthetic_fixture_author' for key in decisions}}
    complete_decisions,_=_decisions(root,family,variant)
    if issues:
        skeleton={**DECISION_VALUES,**complete_decisions}
        source,config,actions,cube=_plan(root,family,variant,skeleton)
    else:source,config,actions,cube=_plan(root,family,variant,decisions)
    missing=[issue['setting'] for issue in issues]
    settings_map={
        'exsitu.reference_experiment':('corrections','reference_dir',''),
        'exsitu.reference_thickness_um':('corrections','reference_thickness_um',None),
        'exsitu.beam_max_interval_seconds':('timing','beam_max_interval_seconds',None),
        'exsitu.beam_timezone':('timing','beam_timezone',''),
        'exsitu.background_first_n':('background','n_images',None),
        'operando.unit':('input','unit',''), 'operando.pixel_size_um':('input','pixel_size_um',None),
        'operando.roi':('image_measurements','roi',{}),
        'operando.electrode_area_mm2':('image_measurements','electrode_area_mm2',None),
        'operando.active_threshold':('image_measurements','active_threshold',None),
        'portable.tiff.timestamp_timezone':('input','timestamp_timezone',''),
        'portable.fits.fits_hdu':('input','fits_hdu',''),
    }
    for key in missing:
        if key.startswith('ec.'):
            section,name,value=('synchronization','tolerance_seconds',None) if key=='ec.tolerance_seconds' else ('electrochemistry',key[3:],'disabled' if key=='ec.capacity_semantics' else None)
        elif key in settings_map:section,name,value=settings_map[key]
        else:continue
        config.setdefault(section,{})[name]=value
    report['missing_decisions']=missing
    report['issues']=[]
    report.update(stage='processing' if family=='exsitu' else 'analysis/visualization',actions=actions,
        effective_settings=config,input=str(source))
    if family=='exsitu':
        # This validates the source preparation plan, not nonexistent prepared BG.
        # Actual prepared inputs are checked again before the explicit batch run.
        view=deepcopy(config);view['background']['enabled']='exsitu.background_experiment' in missing or 'exsitu.background_first_n' in missing
        experiments=complete_decisions.get('exsitu.sample_experiments',[]) + ([complete_decisions['exsitu.reference_experiment']] if complete_decisions.get('exsitu.reference_experiment') else [])
        if variant=='shared' and complete_decisions.get('exsitu.background_experiment'):experiments+=[complete_decisions['exsitu.background_experiment']]
        if 'exsitu.sample_experiments' in missing:experiments=None
        core=preflight_processing('exsitu',view,sections=['project','corrections','images','average'],experiments=experiments)
        report['ready_for']='explicit shared preparation, then prepared-input batch validation'
        report['planned_preparation']={'operation':'prepare_shared_ob_background','reference_experiment':complete_decisions.get('exsitu.reference_experiment'),
            'background_experiment':decisions.get('exsitu.background_experiment') if variant=='shared' else None,
            'prepare_background':variant=='shared','operations_executed':False}
    else:
        core=preflight_visualization(source,preset='operando_nci' if family=='operando' else 'tof' if variant in ('generic','tof') else 'exsitu',
            config=config,sections=actions,profile=f'{family}_{variant}',output_root=root/'analysis',cube=cube)
    report['core_preflight']=core;report['issues']+=core['issues'];report['valid']=core['valid']
    for issue in report['issues']:
        if missing:
            issue['missing_decisions']=missing
            issue['question']=' '.join(QUESTIONS[key.rsplit('.',1)[-1]][1] for key in missing)
        else:issue.setdefault('question',issue.get('message','Which missing declaration should be supplied?'))
    return report


def run_recipe(root,family,variant,*,video=False,replace_main_with_backup=False):
    """Execute the declared positive recipe; return actual products and statuses."""
    import numpy as np
    from .section import SectionState
    from .reports import create_report
    from .visualization import open_visualization
    root=Path(root).expanduser().resolve()
    readiness=validate_recipe(root,family,variant)
    if not readiness['valid']:
        raise ValueError('Recipe BLOCKED: '+json.dumps(readiness['issues']))
    decisions,_=_decisions(root,family,variant)
    source,config,actions,cube=_plan(root,family,variant,decisions)
    record={'family':family,'variant':variant,'synthetic':True,'stage':readiness['stage'],
        'decisions_sha256':_digest(root/'decisions.json'),'decisions_used':decisions,
        'planned_actions':actions,'actions':[],'outputs':[],'video':{'requested':bool(video),'status':'pending' if video else 'not_requested'},
        'observations':[],'limitations':['Synthetic deterministic examples only; frames are repeated observations, not independent cells.',
            'Image contrast alone does not identify material or establish a cause.']}
    if family=='exsitu':
        if video:record['video'].update(status='not_applicable_processing_recipe',
            reason='This processing recipe delivers corrected frames and QC reports; a movie requires a separate analysis profile.')
        from .batch import prepare_shared_ob_background,run_batch
        from .config import backup_config,initialize_config,load_config,save_config
        from .paths import resolve_config_paths
        from .preflight import preflight_processing
        from .proposal_paths import analysis_root_for_proposal
        from .handover import load_processed_images
        main_config=analysis_root_for_proposal(source)/'lumacam_pipeline.ini'
        # Check before preparation creates any output. Replacing an existing
        # editable config, including a legacy INI, requires this explicit choice.
        if main_config.exists() and not replace_main_with_backup:
            raise FileExistsError(f'CONFIG_EXISTS: {main_config}; reopen it to resume, or use --replace-main-with-backup to run these declared recipe settings and retain the existing bytes.')
        config['shared_setup'].update(ob_experiment=decisions['exsitu.reference_experiment'],
            background_experiment=decisions.get('exsitu.background_experiment','') if variant=='shared' else '')
        previous=backup_config(main_config) if main_config.exists() else None
        save_config(main_config,'exsitu',initialize_config(preset='exsitu',values=config),portable=True)
        _,saved_source=load_config(main_config)
        config=resolve_config_paths(saved_source,main_config,role='processing')
        record['main_config']=str(main_config)
        record['main_config_policy']={'existing':'replace_with_backup' if replace_main_with_backup else 'error',
            'backup':str(previous) if previous else None,'backup_sha256':_digest(previous) if previous else None,
            'saved_sha256':_digest(main_config)}
        record['actions'].append({'action':'save_main_config','status':'completed','phase':'source_preparation',
            'path':str(main_config),'backup':str(previous) if previous else None})
        _json(root/'recipe_records'/f'{family}_{variant}.json',record)
        prepared=prepare_shared_ob_background(source,decisions['exsitu.reference_experiment'],
            decisions.get('exsitu.background_experiment',''),preset='exsitu',config=config,prepare_background=variant=='shared')
        config['corrections'].update(reference_input_mode='prepared',prepared_reference_path=str(prepared.prepared_reference_path))
        if variant=='shared':config['background']['background_path']=str(prepared.prepared_background_path)
        record['actions'].append({'action':'prepare_shared_ob_background','status':'completed',
            'reference':str(prepared.prepared_reference_path),'background':str(prepared.prepared_background_path) if prepared.prepared_background_path else None})
        ready=preflight_processing('exsitu',config,['project']+actions,experiments=decisions['exsitu.sample_experiments'])
        if not ready['valid']:raise ValueError('Prepared batch BLOCKED: '+json.dumps(ready['issues']))
        # The main INI contains the actual prepared OB/BG and effective settings,
        # while per-result config_used.ini files remain immutable run evidence.
        main_values=initialize_config(preset='exsitu',values=config)
        save_config(main_config,'exsitu',main_values,portable=True)
        preset,saved=load_config(main_config)
        config=resolve_config_paths(saved,main_config,role='processing')
        record['main_config_policy']['saved_sha256']=_digest(main_config)
        record['actions'].append({'action':'update_main_config','status':'completed','phase':'prepared_batch',
            'path':str(main_config)})
        _json(root/'recipe_records'/f'{family}_{variant}.json',record)
        summary=run_batch(source,decisions['exsitu.sample_experiments'],preset=preset,config=config,
            sections=actions,batch_name=f'documented_{variant}')
        for result in summary.results:
            record['actions'].append({'action':'process-batch','experiment':result.experiment,'status':result.status,'message':result.message})
            if result.status not in {'completed','skipped'}:raise RuntimeError(result.message)
            dataset=load_processed_images(result.results_dir)
            record['outputs'].append({'result':str(result.results_dir),'manifest':str(dataset['manifest']),
                'frame_means':[float(np.nanmean(image)) for image in dataset['images']],
                'unit':dataset['unit'],'quantity':dataset['quantity'],'status':dataset['status'],
                'overview_md':str(result.results_dir/'overview.md'),'overview_pdf':str(result.results_dir/'overview.pdf')})
        if summary.report_error:raise RuntimeError('Report delivery incomplete: '+summary.report_error)
        record['observations']=['Known synthetic calibration and background produce the recorded signed frame means; compare with fixture_manifest.json.']
        record['batch_overview']=str(summary.batch_dir/'overview.pdf') if hasattr(summary,'batch_dir') else None
    else:
        preset='operando_nci' if family=='operando' else 'tof' if variant in ('generic','tof') else 'exsitu'
        session=open_visualization(source,preset=preset,config=config,profile=f'{family}_{variant}',output_root=root/'analysis',cube=cube)
        for action in actions:
            outcome=session.run(action)
            record['actions'].append({'action':action,'status':outcome.state.value,'message':outcome.message})
            if outcome.state!=SectionState.COMPLETED:raise RuntimeError(f'{action}: {outcome.message}')
            if 'Report refresh failed' in outcome.message:raise RuntimeError('Report delivery incomplete: '+outcome.message)
        target=Path(session.artifacts.require('results_dir'))
        # Explicit report refresh uses saved evidence only, never new science.
        report=create_report(target,style='concise')
        if not (target/'overview.md').is_file() or not (target/'overview.pdf').is_file():
            raise RuntimeError('Report delivery incomplete: overview.md/overview.pdf missing.')
        output={'profile':str(target),'settings':str(target/'settings.ini'),'overview_md':str(target/'overview.md'),'overview_pdf':str(target/'overview.pdf')}
        table=session.artifacts.get('image_metrics_table')
        if table is not None:
            output['measured_values']=table['value'].tolist();output['quality_flags']=table['quality_flags'].tolist()
            record['observations']=['The saved tables describe the selected finite image support; genuine zero values remain visible.']
        if family=='operando' and variant=='with_ec':
            output['ec_thickness_um']=session.artifacts.require('echem_thickness').tolist()
            output['matched_images']=int(session.artifacts.require('synchronized_table').echem_time.notna().sum())
            record['limitations']+=['Nearest EC matching is a point-time association with a finite tolerance, not an exposure-averaged EC measurement.',
                'One synthetic invalid pixel makes that frame area integral missing; the ROI mean still uses its recorded finite support.']
        if cube:
            output['tof_spectrum']=str(session.artifacts.require('tof_spectrum_path'))
            output['tof_features']={key:str(value) for key,value in session.artifacts.require('tof_feature_paths').items()}
        if video:
            if cube:record['video'].update(status='not_applicable_single_cube',reason='A single reconstructed cube has no image-series movie in this recipe.')
            elif shutil.which('ffmpeg') is None:
                from .video_timing import save_movie_status
                action='combined_video' if family=='operando' and variant=='with_ec' else 'image_video'
                reason='FFMPEG_REQUIRED; numerical/figure/report products retained'
                status_path=save_movie_status(session,action,'unavailable',reason=reason)
                create_report(target,style='concise')
                record['video'].update(status='unavailable',action=action,reason=reason,status_path=str(status_path))
            else:
                action='combined_video' if family=='operando' and variant=='with_ec' else 'image_video'
                if action=='image_video':session.configure(action,fps=3,dpi=55,timing_mode='image_sequence',dt_seconds=None)
                else:session.configure(action,fps=3,dpi=55,dt_seconds=10)
                outcome=session.run(action)
                record['video'].update(status='generated' if outcome.state==SectionState.COMPLETED else outcome.state.value,action=action,message=outcome.message)
                if outcome.state!=SectionState.COMPLETED:raise RuntimeError('Requested video delivery incomplete: '+outcome.message)
                record['video']['files']=[str(path) for path in target.rglob('*') if path.suffix.lower() in {'.mp4','.csv','.json','.png'} and ('video' in str(path.relative_to(target)))]
        record['outputs'].append(output)
    incomplete=bool(video and record['video']['status'] in {'unavailable','failed','waiting','pending'})
    record['delivery_status']='incomplete' if incomplete else 'complete'
    record['valid']=not incomplete
    record_path=root/'recipe_records'/f'{family}_{variant}.json'
    _json(record_path,record)
    record['record_path']=str(record_path)
    return record


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    create=sub.add_parser('create',help='Generate new tiny synthetic inputs and explicit decisions')
    create.add_argument('--output',required=True)
    for command in ('validate','run'):
        item=sub.add_parser(command);item.add_argument('--root',required=True)
        item.add_argument('--family',choices=tuple(FAMILIES),required=True);item.add_argument('--variant',required=True)
        if command=='validate':
            item.add_argument('--omit',help='Read-only omitted-decision test; no decision file is edited')
            item.add_argument('--full',action='store_true',help='Include complete typed core readiness, inventories and origins')
        else:
            item.add_argument('--video',action='store_true',help='Explicitly request optional movie generation')
            item.add_argument('--replace-main-with-backup',action='store_true',help='Explicitly replace an existing exsitu main INI, retaining its byte-exact backup')
    args=parser.parse_args(argv)
    from contextlib import redirect_stdout
    import sys
    try:
        with redirect_stdout(sys.stderr):
            if args.command=='create':value={'root':str(create_recipes(args.output))}
            elif args.command=='validate':value=validate_recipe(args.root,args.family,args.variant,omit=args.omit)
            else:value=run_recipe(args.root,args.family,args.variant,video=args.video,replace_main_with_backup=args.replace_main_with_backup)
        if args.command=='validate' and not args.full:
            value={key:item for key,item in value.items() if key not in {'core_preflight','effective_settings'}}
            value['full_readiness_available']='Repeat validate with --full for effective settings, origins, input inventory and targets.'
        print(json.dumps(value,indent=2,default=str,allow_nan=False))
        return 0 if value.get('valid',True) else 1
    except (ValueError,OSError,RuntimeError,KeyError) as exc:
        print(json.dumps({'error':type(exc).__name__,'message':str(exc)}));return 1


if __name__=='__main__':raise SystemExit(main())
