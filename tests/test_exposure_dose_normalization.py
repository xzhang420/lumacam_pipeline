"""Analytical counterexamples for the reference-minute own-dose contract.

All inputs are generated under TemporaryDirectory. Float32 serialized images use
rtol=1e-6, atol=1e-6 counts/ratio; float64 factors use rtol=1e-10, atol=1e-12.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np
import pandas as pd
import tifffile

from lumacam_pipeline import dose_normalization as contract
from lumacam_pipeline.legacy_backend import operando_data as data
from lumacam_pipeline.prepared_inputs import (prepared_normalization, validate_processing_correction_inputs,
    validate_prepared_beam_basis, write_prepared_normalization)
from lumacam_pipeline.presets import create_session
from lumacam_pipeline.section import SectionState
from lumacam_pipeline.batch import prepare_shared_ob_background, _sentinel_matches, _relocated_sentinel_matches, _dose_execution_basis, run_batch
from lumacam_pipeline.config import save_config
from lumacam_pipeline.batch import _prepare_reference_integral, _prepare_shared_reference, _reuse_shared
from lumacam_pipeline.prepared_inputs import _source_records
from lumacam_pipeline.handover import load_processed_images
from lumacam_pipeline.time_contract import ContractError
from test_lumacam_pipeline import make_markerless_proposal

BASE = pd.Timestamp('2026-01-01T00:00:00Z')


def inventory(root):
    return {str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in Path(root).rglob('*') if p.is_file()}


def fixture(root, durations=(2.,), values=(4.,), refs=(16.,32.), ref_durations=(4.,8.)):
    proposal,layout,sample,runs=make_markerless_proposal(root,experiment='exp001_sample',values=values)
    _,_,reference,ref_runs=make_markerless_proposal(root,experiment='exp002_OB',values=refs)
    for experiment,names,times in ((sample,runs,durations),(reference,ref_runs,ref_durations)):
        for name,seconds in zip(names,times):
            path=layout/'metadata'/experiment/name/'acquisition.json'
            path.write_text(json.dumps({'started_at':BASE.isoformat(),
                'ended_at':(BASE+pd.Timedelta(seconds=seconds)).isoformat()}))
    beam=root/'beam.csv';beam.write_text('2026-01-01T00:00:00Z,2\n2026-01-01T00:03:00Z,2\n')
    config={'workflow':{'role':'processing','scientific_policy':'v3'},
        'project':{'data_path':str(proposal),'variant':'3to1000','experiment':sample},
        'corrections':{'beam_enabled':True,'beamhistory_path':str(beam),'reference_dir':str(layout/'final'/reference),
            'reference_beamhistory_path':str(beam),'reference_bin_x':1,'reference_bin_y':1},
        'background':{'enabled':False},'reports':{'enabled':False},
        'timing':{'beam_max_interval_seconds':180,'count_window_attestation':'Synthetic exact counts and windows'}}
    return proposal,layout,sample,reference,config


def direct(layout,sample,reference,config,destination,**extra):
    return data.run_operando_pipeline(layout/'final'/sample,
        reference_dir=layout/'final'/reference if reference else None,
        beamhistory_path=config['corrections']['beamhistory_path'],
        reference_beamhistory_path=config['corrections']['beamhistory_path'] if reference else None,
        scientific_policy='v3',reference_bin_x=1,reference_bin_y=1,file_filter='3to1000',
        beam_max_interval_seconds=180,count_window_attestation='Synthetic exact counts and windows',
        results_dir=destination,**extra)


class ExposureDoseTests(unittest.TestCase):
    def test_actual_defect_duration_invariance_and_provenance(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);times=(2.,4.,4.000001,60.,90.)
            _,layout,sample,reference,config=fixture(root,times,tuple(2*t for t in times))
            result=direct(layout,sample,reference,config,root/'actual')
            for path in result['successful_outputs']:
                np.testing.assert_allclose(tifffile.imread(path),.5,rtol=1e-6,atol=1e-6)
            self.assertEqual(result[contract.FIELD]['target_dose'],120.)
            np.testing.assert_allclose([r['relative_factor'] for r in result['beam_log']],np.array(times)/60,rtol=1e-10,atol=1e-12)
            self.assertEqual([r['total_effective_exposure_s'] for r in result['beam_log']],list(times))
            self.assertEqual(result['dose_input_frame_count'],5)
            self.assertTrue(all(r['timing_classes'] for r in result['dose_input_records']))
            self.assertEqual([r['weight'] for r in result[contract.FIELD]['reference_weights']],[.5,.5])

    def test_actual_reference_estimator_discriminates_pooled_dose(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            _,layout,sample,reference,config=fixture(root,refs=(24.,32.))
            result=direct(layout,sample,reference,config,root/'actual')
            np.testing.assert_allclose(tifffile.imread(result['successful_outputs'][0]),.4,rtol=1e-6,atol=1e-6)
            self.assertNotAlmostEqual(.4,3/7)

    def test_unequal_beam_and_float64_microsecond_factor_with_stale_plan(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);_,layout,sample,reference,config=fixture(root,values=(8.,),refs=(8.,),ref_durations=(2.,))
            folder=next((layout/'metadata'/reference).glob('*/acquisition.json'))
            folder.write_text(json.dumps({'started_at':(BASE+pd.Timedelta(seconds=2)).isoformat(),
                'ended_at':(BASE+pd.Timedelta(seconds=4)).isoformat()}))
            Path(config['corrections']['beamhistory_path']).write_text('2026-01-01T00:00:00Z,4\n2026-01-01T00:00:02Z,2\n2026-01-01T00:03:00Z,2\n')
            result=direct(layout,sample,reference,config,root/'unequal_beam')
            np.testing.assert_allclose(tifffile.imread(result['successful_outputs'][0]),.5,rtol=1e-6,atol=1e-6)
            Path(config['corrections']['beamhistory_path']).write_text('2026-01-01T00:00:00Z,2\n2026-01-01T00:03:00Z,2\n')
            source=next((layout/'final'/sample/'3to1000').glob('*00000_sumImage*'))
            tifffile.imwrite(source,np.full((6,6),4.,np.float64))
            acquisition=next((layout/'metadata'/sample).glob('*/acquisition.json'))
            acquisition.write_text(json.dumps({'started_at':BASE.isoformat(),'ended_at':(BASE+pd.Timedelta(seconds=2.000001)).isoformat(),
                'planned_effective_exposure_s':.1}))
            result=direct(layout,sample,reference,config,root/'jitter',compute_dtype=np.float64,corrected_output_dtype=np.float64)
            factor=result['beam_log'][0]['relative_factor']
            self.assertAlmostEqual(factor/(2/60)-1,5e-7,delta=1e-12)
            self.assertEqual(result['beam_log'][0]['nominal_effective_exposure_s'],.1)
            self.assertEqual(result['beam_log'][0]['nominal_exposure_source'],'acquisition_planned_effective_exposure_s')
            np.testing.assert_allclose(tifffile.imread(result['successful_outputs'][0]),.5*2/2.000001,rtol=1e-10,atol=1e-12)

    def test_preflight_direct_shared_and_first_n_background(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            proposal,layout,sample,reference,config=fixture(root,(2.,4.),(4.,8.))
            original=deepcopy(config)
            raw=create_session('exsitu',config)
            self.assertEqual(raw.run('project').state,SectionState.COMPLETED)
            before=inventory(root)
            evidence=validate_processing_correction_inputs(raw.config,raw.artifacts.require('dataset'),raw.artifacts.require('source_products'))
            self.assertEqual(before,inventory(root))
            self.assertEqual(evidence[contract.FIELD]['target_dose'],120.)
            self.assertEqual(config,original)
            self.assertEqual(raw.run('corrections').state,SectionState.COMPLETED)
            shared=prepare_shared_ob_background(proposal,reference,config=config,prepare_background=False)
            normalized=prepared_normalization(shared.prepared_reference_path,role='reference')
            self.assertEqual(normalized['nominal_effective_exposure_s'] if 'nominal_effective_exposure_s' in normalized else None,None)
            self.assertEqual(normalized['dose_input_frame_count'],2)
            self.assertEqual(normalized[contract.FIELD],raw.artifacts.require('normalization_basis')[contract.FIELD])
            config['project']['analysis_name']='prepared'
            config['background']={'enabled':True,'source_mode':'first_frames','n_images':1,'clip_negatives':False}
            prepared=create_session('exsitu',config)
            self.assertEqual(prepared.run('project').state,SectionState.COMPLETED)
            outcome=prepared.run('corrections');self.assertEqual(outcome.state,SectionState.COMPLETED,outcome.message)
            for path in prepared.artifacts.require('corrected_image_paths'):
                np.testing.assert_allclose(tifffile.imread(path),.5,rtol=1e-6,atol=1e-6)
            outcome=prepared.run('background');self.assertEqual(outcome.state,SectionState.COMPLETED,outcome.message)
            bg=prepared_normalization(prepared.artifacts.require('background_path'),role='background')
            self.assertEqual(bg['dose_input_frame_count'],1)
            self.assertEqual(bg[contract.FIELD],normalized[contract.FIELD])
            for path in prepared.artifacts.require('analysis_image_paths'):
                np.testing.assert_allclose(tifffile.imread(path),0,rtol=1e-6,atol=1e-6)

    def test_verified_prepared_gate_tampering_and_archived_sources(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);proposal,layout,sample,reference,config=fixture(root)
            prepared=prepare_shared_ob_background(proposal,reference,config=config,prepare_background=False)
            path=Path(prepared.prepared_reference_path);sidecar=Path(str(path)+'.normalization.json')
            good=json.loads(sidecar.read_text())
            for change in ('missing','unknown','factor','target','weights','count','hash'):
                bad=deepcopy(good)
                if change=='missing':bad.pop(contract.FIELD)
                elif change=='unknown':bad[contract.FIELD]['algorithm']='other'
                elif change=='factor':bad['dose_input_records'][0]['factor']*=2
                elif change=='target':bad[contract.FIELD]['target_dose']*=2
                elif change=='weights':bad['reference_weights'][0]['weight']=.9
                elif change=='count':bad['dose_input_frame_count']=3
                else:bad['dose_input_records'][0]['source_sha256']='bad'
                sidecar.write_text(json.dumps(bad))
                with self.assertRaises(ContractError):
                    meta=prepared_normalization(path,role='reference')
                    validate_prepared_beam_basis(meta,beam_enabled=True,normalization_compatibility='cannot bypass')
            sidecar.write_text(json.dumps(good))
            conflicting=root/'inline-conflict.tiff'
            tifffile.imwrite(conflicting,tifffile.imread(path),description=json.dumps({'normalization_basis':{
                contract.FIELD:contract.basis(good[contract.FIELD]['target_dose']*2)}}))
            shutil.copy2(str(path)+'.validity.npz',str(conflicting)+'.validity.npz')
            changed=deepcopy(good);changed['image_sha256']=contract.sha256(conflicting)
            Path(str(conflicting)+'.normalization.json').write_text(json.dumps(changed))
            with self.assertRaisesRegex(ContractError,'DOSE_BASIS_MISMATCH'):
                prepared_normalization(conflicting,role='reference',beam_enabled=True)
            saved=sidecar.read_bytes();sidecar.unlink()
            with self.assertRaisesRegex(ContractError,'DOSE_CONTRACT_REQUIRED'):
                prepared_normalization(path,role='reference',declaration=good)
            sidecar.write_bytes(saved)
            for row in good['dose_input_records']:Path(row['source_path']).unlink()
            meta=prepared_normalization(path,role='reference')
            self.assertEqual(len(meta['archived_dose_sources']),2)
            for text in (None,'legacy assertion'):
                with self.assertRaisesRegex(ContractError,'DOSE_CONSUMER_INCOMPATIBLE'):
                    validate_prepared_beam_basis(meta,beam_enabled=False,normalization_compatibility=text)

    def test_old_prepared_block_and_existing_outputs_are_unchanged(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);_,layout,sample,_,config=fixture(root)
            old=root/'old.tiff';tifffile.imwrite(old,np.ones((6,6),np.float32)*8)
            write_prepared_normalization(old,{'role':'reference','quantity_kind':'reconstructed_counts',
                'nominal_effective_exposure_s':2,'reference_beam_integral_per_minute':120})
            destination=root/'existing';destination.mkdir()
            for name in ('config_used.ini','overview.md','old.tiff','batch_done.json'):(destination/name).write_bytes(b'preserve')
            before=inventory(root)
            for text in (None,'verified by user'):
                with self.assertRaisesRegex(ContractError,'DOSE_CONTRACT_REQUIRED'):
                    direct(layout,sample,None,config,destination,processed_reference_path=old,normalization_compatibility=text)
                self.assertEqual(before,inventory(root))
            with self.assertRaisesRegex(ContractError,'DOSE_OUTPUT_CONFLICT'):
                direct(layout,sample,None,config,destination,reference_beam_integral_per_minute=120)
            self.assertEqual(before,inventory(root))

    def test_beam_only_scale_integer_and_float_range_are_guarded(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);_,layout,sample,_,config=fixture(root)
            actual=direct(layout,sample,None,config,root/'actual',reference_beam_integral_per_minute=120)
            np.testing.assert_allclose(tifffile.imread(actual['successful_outputs'][0]),120,rtol=1e-6,atol=1e-6)
            basis=contract.image_basis(actual['successful_outputs'][0])
            self.assertEqual(basis['unit'],contract.UNIT)
            for dtype in (np.uint8,np.int16):
                with self.assertRaisesRegex(ContractError,'CORRECTION_DTYPE_INVALID'):
                    direct(layout,sample,None,config,root/np.dtype(dtype).name,
                        reference_beam_integral_per_minute=120,corrected_output_dtype=dtype)
            source=Path(actual['source_inventory']['successful_sources'][0])
            tifffile.imwrite(source,np.full((6,6),1e38,np.float64))
            with self.assertRaisesRegex(ContractError,'CORRECTION_DTYPE_RANGE'):
                direct(layout,sample,None,config,root/'overflow',reference_beam_integral_per_minute=120,compute_dtype=np.float64)

    def test_count_collection_rejects_mixed_or_different_scales(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);_,layout,sample,_,config=fixture(root)
            actual=direct(layout,sample,None,config,root/'actual',reference_beam_integral_per_minute=120)
            collection=root/'collection';collection.mkdir()
            shutil.copy2(actual['successful_outputs'][0],collection/'new.tiff')
            tifffile.imwrite(collection/'old.tiff',np.ones((6,6),np.float32))
            with self.assertRaisesRegex(ContractError,'DOSE_AGGREGATION_MISMATCH'):
                load_processed_images(collection)
            (collection/'old.tiff').unlink()
            self.assertEqual(load_processed_images(collection)['normalization_basis'][contract.FIELD]['target_dose'],120)
            other=direct(layout,sample,None,config,root/'other',reference_beam_integral_per_minute=240)
            shutil.copy2(other['successful_outputs'][0],collection/'other.tiff')
            with self.assertRaisesRegex(ContractError,'DOSE_BASIS_MISMATCH'):
                load_processed_images(collection)

    def test_scoped_completion_contract(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'done.json';path.write_text(json.dumps({'status':'completed','job_hash':'job'}))
            self.assertTrue(_sentinel_matches(path,'job'))
            self.assertFalse(_sentinel_matches(path,'job',contract.DOSE_CONTRACT))
            payload=json.loads(path.read_text());payload['dose_execution_contract']=contract.DOSE_CONTRACT;path.write_text(json.dumps(payload))
            self.assertTrue(_sentinel_matches(path,'job',contract.DOSE_CONTRACT))
            config={'workflow':{'role':'processing','scientific_policy':'v3'},'project':{'variant':'x'},
                'corrections':{'beam_enabled':True,'beamhistory_path':'synthetic.csv','reference_beam_integral_per_minute':120}}
            config_path=Path(temporary)/'config.ini';save_config(config_path,'exsitu',config)
            payload={'status':'completed','input_signature':'inputs','sections':['project','corrections'],
                'relocated_config_snapshot':str(config_path)}
            path.write_text(json.dumps(payload))
            self.assertFalse(_relocated_sentinel_matches(path,config_path,'inputs',payload['sections'],'exsitu',config))
            payload.update(dose_execution_contract=contract.DOSE_CONTRACT,dose_execution_basis=_dose_execution_basis(config))
            path.write_text(json.dumps(payload))
            self.assertTrue(_relocated_sentinel_matches(path,config_path,'inputs',payload['sections'],'exsitu',config))
            config['corrections']['reference_beam_integral_per_minute']=240
            self.assertFalse(_relocated_sentinel_matches(path,config_path,'inputs',payload['sections'],'exsitu',config))

    def test_active_batch_old_completion_preserves_scientific_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);proposal,_,sample,reference,config=fixture(root)
            shared=prepare_shared_ob_background(proposal,reference,config=config,prepare_background=False)
            session=create_session('exsitu',config);session.run('project')
            destination=Path(session.artifacts.require('results_dir'));(destination/'processing').mkdir(parents=True)
            (destination/'processing'/'config_used.ini').write_bytes(b'original scientific snapshot')
            (destination/'processing'/'batch_old.json').write_text(json.dumps({'status':'completed','job_hash':'old'}))
            (destination/'overview.md').write_bytes(b'original report')
            before=inventory(proposal)
            with self.assertRaisesRegex(ContractError,'DOSE_OUTPUT_CONFLICT'):
                run_batch(proposal,[sample],preset='exsitu',config=config,sections=['project','corrections'],batch_name='old')
            self.assertEqual(before,inventory(proposal))

    def test_active_batch_current_resume_and_changed_calibration_fail_closed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);proposal,_,sample,reference,config=fixture(root)
            prepare_shared_ob_background(proposal,reference,config=config,prepare_background=False)
            first=run_batch(proposal,[sample],preset='exsitu',config=config,sections=['project','corrections'],batch_name='current')
            self.assertEqual(first.results[0].status,'completed')
            second=run_batch(proposal,[sample],preset='exsitu',config=config,sections=['project','corrections'],batch_name='current')
            self.assertEqual(second.results[0].status,'skipped')
            before={key:value for key,value in inventory(proposal).items() if not key.endswith('.log')}
            config['corrections'].update(quantity_kind='calibrated_thickness',reference_thickness_um=2.)
            with self.assertRaisesRegex(ContractError,'DOSE_OUTPUT_CONFLICT'):
                run_batch(proposal,[sample],preset='exsitu',config=config,sections=['project','corrections'],batch_name='current')
            self.assertEqual(before,{key:value for key,value in inventory(proposal).items() if not key.endswith('.log')})

    def test_new_basis_sum_is_blocked_for_merge_and_average_even_if_relabelled(self):
        from lumacam_pipeline.sections.images import AveragingSection
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);proposal,layout,sample,_,config=fixture(root,(2.,2.),(4.,4.))
            second=sorted((layout/'metadata'/sample).glob('*/acquisition.json'))[1]
            second.write_text(json.dumps({'started_at':(BASE+pd.Timedelta(seconds=2)).isoformat(),
                'ended_at':(BASE+pd.Timedelta(seconds=4)).isoformat()}))
            config['corrections'].update(reference_enabled=False,reference_beam_integral_per_minute=120)
            config['corrections'].pop('reference_dir');config['corrections'].pop('reference_beamhistory_path')
            config['images']={'frames_per_merge':2,'merge_method':'sum'}
            session=create_session('exsitu',config);session.run('project')
            self.assertEqual(session.run('corrections').state,SectionState.COMPLETED)
            destination=Path(session.artifacts.require('results_dir'));before=inventory(destination)
            outcome=session.run('images');self.assertEqual(outcome.state,SectionState.FAILED)
            self.assertIn('DOSE_TEMPORAL_SUM_UNSUPPORTED',outcome.message);self.assertEqual(before,inventory(destination))
            session.configure('images',merge_method='mean')
            outcome=session.run('images');self.assertEqual(outcome.state,SectionState.COMPLETED,outcome.message)
            np.testing.assert_allclose(session.artifacts.require('image_stack')[0],120,rtol=1e-6,atol=1e-6)
            basis=session.artifacts.require('normalization_basis')
            for method in ('mean','median'):
                outcome=AveragingSection().run(session,{'method':method,'filename':method+'.tiff'})
                np.testing.assert_allclose(outcome.outputs['average_image'],120,rtol=1e-6,atol=1e-6)
                self.assertEqual(contract.image_basis(outcome.outputs['average_image_path'])[contract.FIELD]['target_dose'],120)
            session.config['workflow']['scientific_policy']='legacy'
            session.artifacts.put('image_quantity',{'kind':'reconstructed_counts','unit':'counts'},'test')
            session.artifacts.put('normalization_basis',{},'test')
            before=inventory(destination)
            with self.assertRaisesRegex(ContractError,'DOSE_TEMPORAL_SUM_UNSUPPORTED'):
                AveragingSection().run(session,{'method':'sum','filename':'sum.tiff'})
            self.assertEqual(before,inventory(destination))
            session.configure('average',method='sum')
            from unittest.mock import patch
            session.config['reports']['enabled']=True
            with patch('lumacam_pipeline.reports.refresh_session_report') as report_refresh:
                outcome=session.run('average')
            report_refresh.assert_not_called()
            self.assertEqual(outcome.state,SectionState.FAILED)
            self.assertIn('DOSE_TEMPORAL_SUM_UNSUPPORTED',outcome.message)
            self.assertEqual(before,inventory(destination))
            self.assertIsNone(contract.guard_temporal_sum('sum',normalization_basis={'nominal_effective_exposure_s':2}))

    def test_selected_legacy_groups_disjoint_windows_and_custom_subfolder(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);reference=root/'legacy_ref';run=reference/'run'
            images=run/'custom';images.mkdir(parents=True)
            metadata=run/'metadata';metadata.mkdir()
            frames=[]
            for index,start in enumerate((0,2,4,6,8,10)):
                frames.append({'frame_index':index,'file_name':f'{index}.tpx3','start_unix_ns':BASE.value+start*10**9,
                    'end_unix_ns':BASE.value+(start+1)*10**9,'timing_source':'synthetic_bound_window','timing_quality':'measured'})
            (metadata/'tpx3_exposure_manifest.json').write_text(json.dumps({'schema':'lumacam-tpx3-exposure-manifest','schema_version':1,'frames':frames}))
            # Forward-held levels 1,3 then 5,7 give selected doses 4 and 12.
            for name,value in (('0_keep.tiff',8.),('1_keep.tiff',24.),('9_other.tiff',999.)):
                tifffile.imwrite(images/name,np.full((6,6),value,np.float32))
            beam=root/'beam.csv';beam.write_text(''.join(f'{(BASE+pd.Timedelta(seconds=i)).isoformat()},{i+1}\n' for i in range(12)))
            config={'workflow':{'scientific_policy':'v3'},'project':{'variant':'keep'},
                'corrections':{'beamhistory_path':str(beam),'reference_beamhistory_path':str(beam),
                    'reference_dir':str(reference),'reference_final_subfolder':'custom','n_tpx_per_image':2,
                    'file_filter':'keep','reference_bin_x':1,'reference_bin_y':1},
                'timing':{'beam_max_interval_seconds':1,'count_window_attestation':'Synthetic exact selected groups'}}
            options={'scientific_policy':'v3','n_tpx_per_image':2,'file_filter':'keep','beam_max_interval_seconds':1,
                'count_window_attestation':'Synthetic exact selected groups'}
            target=data.compute_reference_beam_integral_per_minute(reference,beam,final_subfolder='custom',**options)
            self.assertEqual(target,240.)
            records=_source_records(reference,config,beam_path=beam,file_filter='keep')
            self.assertEqual([r['beam_metrics']['total_beam_integral'] for r in records],[4.,12.])
            self.assertTrue(all(r['nominal_exposure_source']=='inferred_from_actual_window_sum' for r in records))
            loaded=data.load_reference_image_series(reference,final_subfolder='custom',beamhistory_path=beam,
                reference_beam_integral_per_minute=target,return_details=True,**options)
            for image in loaded['images']:np.testing.assert_allclose(image,480.,rtol=1e-6,atol=1e-6)
            log=root/'prepare.log';self.assertEqual(_prepare_reference_integral(config,log),240.)
            prepared=_prepare_shared_reference(root,config,log)
            meta=prepared_normalization(prepared,role='reference')
            self.assertEqual(meta[contract.FIELD]['target_dose'],240.)
            np.testing.assert_allclose(tifffile.imread(prepared),480.,rtol=1e-6,atol=1e-6)

    def test_shared_background_subtracts_once_and_text_cannot_override_calibration(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);proposal,layout,sample,reference,config=fixture(root)
            _,_,bg,runs=make_markerless_proposal(root,experiment='exp003_BG',values=(2.,))
            (layout/'metadata'/bg/runs[0]/'acquisition.json').write_text(json.dumps({'started_at':BASE.isoformat(),'ended_at':(BASE+pd.Timedelta(seconds=2)).isoformat()}))
            config['background']={'enabled':True,'source_mode':'shared','n_images':1,'clip_negatives':False}
            shared=prepare_shared_ob_background(proposal,reference,bg,config=config)
            background=prepared_normalization(shared.prepared_background_path,role='background')
            self.assertEqual(background['dose_input_frame_count'],1)
            np.testing.assert_allclose(tifffile.imread(shared.prepared_background_path),.25,rtol=1e-6,atol=1e-6)
            session=create_session('exsitu',config);self.assertEqual(session.run('project').state,SectionState.COMPLETED)
            self.assertEqual(session.run('corrections').state,SectionState.COMPLETED)
            outcome=session.run('background');self.assertEqual(outcome.state,SectionState.COMPLETED,outcome.message)
            np.testing.assert_allclose(tifffile.imread(session.artifacts.require('analysis_image_paths')[0]),.25,rtol=1e-6,atol=1e-6)
            sidecar=Path(str(shared.prepared_background_path)+'.normalization.json')
            changed=json.loads(sidecar.read_text());changed['reference_identity']='different';sidecar.write_text(json.dumps(changed))
            config['corrections']['normalization_compatibility']='cannot waive known mismatch'
            config['project']['analysis_name']='changed'
            other=create_session('exsitu',config);other.run('project')
            before=inventory(root)
            outcome=other.run('corrections');self.assertEqual(outcome.state,SectionState.FAILED)
            self.assertIn('NORMALIZATION_IDENTITY_MISMATCH',outcome.message)
            self.assertEqual(before,inventory(root))

    def test_zero_dose_sample_remains_explicit_invalid_and_partial_can_reopen(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);proposal,layout,sample,reference,config=fixture(root,(2.,2.),(0.,4.))
            runs=sorted((layout/'metadata'/sample).glob('*/acquisition.json'))
            runs[1].write_text(json.dumps({'started_at':(BASE+pd.Timedelta(seconds=2)).isoformat(),'ended_at':(BASE+pd.Timedelta(seconds=4)).isoformat()}))
            config['corrections'].update(reference_enabled=False,reference_beam_integral_per_minute=120,allow_partial=True)
            config['corrections'].pop('reference_dir');config['corrections'].pop('reference_beamhistory_path')
            Path(config['corrections']['beamhistory_path']).write_text('2026-01-01T00:00:00Z,0\n2026-01-01T00:00:02Z,2\n2026-01-01T00:03:00Z,2\n')
            session=create_session('exsitu',config);session.run('project')
            outcome=session.run('corrections');self.assertEqual(outcome.state,SectionState.COMPLETED,outcome.message)
            records=session.artifacts.require('normalization_basis')['dose_input_records']
            self.assertEqual(records[0]['status'],'invalid_dose');self.assertIsNone(records[0]['factor'])
            self.assertEqual(len(session.artifacts.require('corrected_image_paths')),1)
            config['images']={'allow_partial':True}
            session.configure('images',allow_partial=True)
            outcome=session.run('images');self.assertEqual(outcome.state,SectionState.COMPLETED,outcome.message)
            loaded=load_processed_images(session.artifacts.require('results_dir'),scientific_policy='v3')
            self.assertEqual(loaded['status'],'incomplete')
            self.assertEqual(loaded['normalization_basis']['dose_input_records'][0]['status'],'invalid_dose')

    def test_reference_source_hash_work_is_deduplicated_per_collection(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);_,layout,sample,reference,config=fixture(root)
            result=direct(layout,sample,reference,config,root/'actual')
            basis={contract.FIELD:result[contract.FIELD],'quantity_kind':'normalized_counts','unit':contract.UNIT}
            with patch.object(contract,'sha256',wraps=contract.sha256) as measured:
                contract.check_count_bases([deepcopy(basis) for _ in range(50)])
            self.assertEqual(measured.call_count,2)

    def test_estimated_window_limit_is_recorded_without_invented_correction(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);_,layout,sample,reference,config=fixture(root,(60.,),(57.,),refs=(114.,),ref_durations=(57.,))
            for experiment,seconds,quality in ((sample,60,'estimated'),(reference,57,'measured')):
                folder=next((layout/'metadata'/experiment).glob('*/acquisition.json')).parent
                frame={'frame_index':0,'file_name':'frame.tpx3','start_unix_ns':BASE.value,'end_unix_ns':BASE.value+seconds*10**9,
                    'timing_quality':quality,'timing_source':'synthetic_window'}
                (folder/'tpx3_exposure_manifest.json').write_text(json.dumps({'schema':'lumacam-tpx3-exposure-manifest','schema_version':1,'frames':[frame]}))
            result=direct(layout,sample,reference,config,root/'actual')
            np.testing.assert_allclose(tifffile.imread(result['successful_outputs'][0]),.475,rtol=1e-6,atol=1e-6)
            self.assertEqual(result['dose_input_records'][0]['timing_classes'],['estimated'])
            self.assertEqual(result[contract.FIELD]['reference_frames'][0]['timing_classes'],['measured'])
            self.assertEqual(result['timing_summary']['classes'],['estimated','measured'])
            self.assertTrue(result['timing_summary']['mixed_classes'])
            self.assertTrue(result['timing_summary']['has_estimated'])
            self.assertEqual(result['dose_input_records'][0]['nominal_exposure_source'],'inferred_from_actual_window_sum')
            manifest={'planned_effective_exposure_s':7,'frames':[{'start_unix_ns':0,'end_unix_ns':4*10**9}]}
            self.assertEqual(data._nominal_effective_exposure_s(manifest,None,return_source=True),(7.,'manifest_planned_effective_exposure_s'))

    def test_reference_preparation_scale_cancels_with_floor_blocks_clip_and_support(self):
        image=np.array([[1.,2.,3.,4.],[2.,4.,6.,8.],[3.,6.,9.,12.],[4.,8.,12.,16.]],np.float64)
        states=[{'invalid':np.zeros((4,4),bool),'imputed':np.zeros((4,4),bool),'masked_out':np.zeros((4,4),bool)} for _ in range(2)]
        states[0]['invalid'][3,3]=True;states[1]['imputed'][0,0]=True
        outputs=[];supports=[]
        for scale in (1.,7.):
            result=data.process_reference_images([image*scale,image*3*scale],bin_x=2,bin_y=2,compute_dtype=np.float64,
                scientific_policy='v3',return_details=True,pixel_states=states)
            clipped,_=data.clip_image_to_circular_roi_percentile(result['image'],{'x0':1,'y0':1,'r0':2},percentile=20,compute_dtype=np.float64)
            outputs.append(np.divide(image*scale,clipped));supports.append(result)
        np.testing.assert_allclose(outputs[0],outputs[1],rtol=1e-10,atol=1e-12,equal_nan=True)
        np.testing.assert_equal(supports[0]['valid_mask'],supports[1]['valid_mask'])
        np.testing.assert_equal(supports[0]['imputed_mask'],supports[1]['imputed_mask'])
        self.assertFalse(supports[0]['valid_mask'][3,3]);self.assertTrue(supports[0]['imputed_mask'].any())

    def test_cache_contract_and_unchanged_reference_reuse(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);proposal,_,_,reference,config=fixture(root)
            prepared=prepare_shared_ob_background(proposal,reference,config=config,prepare_background=False)
            before=inventory(Path(prepared.prepared_reference_path).parent)
            repeated=prepare_shared_ob_background(proposal,reference,config=config,prepare_background=False)
            self.assertEqual(prepared.prepared_reference_path,repeated.prepared_reference_path)
            after=inventory(Path(prepared.prepared_reference_path).parent)
            self.assertEqual({k:v for k,v in before.items() if not k.endswith('.log')},{k:v for k,v in after.items() if not k.endswith('.log')})
            metadata=root/'legacy-settings.json';image=root/'legacy-image.tiff'
            image.write_bytes(b'old');metadata.write_text(json.dumps({'old':True}))
            self.assertTrue(_reuse_shared(image,metadata,{'old':True}))
            unchanged=inventory(root)
            with self.assertRaisesRegex(ContractError,'DOSE_CACHE_CONFLICT'):
                _reuse_shared(image,metadata,{'old':True,'dose_execution_contract':contract.DOSE_CONTRACT})
            self.assertEqual(unchanged,inventory(root))

    def test_inline_only_new_tiff_blocks_actual_legacy_and_disabled_consumers(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);proposal,layout,sample,_,config=fixture(root)
            actual=direct(layout,sample,None,config,root/'new_source',reference_beam_integral_per_minute=120)
            inline=root/'inline-only.tiff';shutil.copy2(actual['successful_outputs'][0],inline)
            self.assertFalse(Path(str(inline)+'.normalization.json').exists())
            legacy_declaration={'role':'reference','quantity_kind':'reconstructed_counts',
                'nominal_effective_exposure_s':2,'reference_beam_integral_per_minute':120}
            for old_sidecar in (False,True):
                if old_sidecar:write_prepared_normalization(inline,legacy_declaration)
                for policy in ('legacy','v3'):
                    for text in (None,'cannot hide inline dose basis'):
                        with self.subTest(sidecar=old_sidecar,policy=policy,text=text):
                            before=inventory(root)
                            destination=root/f'blocked-{old_sidecar}-{policy}-{bool(text)}'
                            with self.assertRaisesRegex(ContractError,'DOSE_CONSUMER_INCOMPATIBLE'):
                                data.run_operando_pipeline(layout/'final'/sample,scientific_policy=policy,
                                    processed_reference_path=inline,prepared_reference_metadata=legacy_declaration,
                                    normalization_compatibility=text,results_dir=destination)
                            self.assertEqual(before,inventory(root))
                            public_config=deepcopy(config)
                            public_config['workflow']['scientific_policy']=policy
                            public_config['corrections'].update(beam_enabled=False,reference_input_mode='prepared',
                                prepared_reference_path=str(inline),prepared_reference_metadata=legacy_declaration,
                                normalization_compatibility=text)
                            public_config['project']['analysis_name']=f'blocked-{old_sidecar}-{policy}-{bool(text)}'
                            session=create_session('exsitu',public_config)
                            self.assertEqual(session.run('project').state,SectionState.COMPLETED)
                            outcome=session.run('corrections')
                            self.assertEqual(outcome.state,SectionState.FAILED)
                            self.assertIn('DOSE_CONSUMER_INCOMPATIBLE',outcome.message)
                            self.assertEqual(before,inventory(root))
                before=inventory(root)
                with self.assertRaisesRegex(ContractError,'DOSE_CONSUMER_INCOMPATIBLE'):
                    data.background_subtract_directory(root/'new_source',root/'legacy_bg_out',inline)
                self.assertEqual(before,inventory(root))
            with self.assertRaisesRegex(ContractError,'DOSE_CONSUMER_INCOMPATIBLE'):
                prepared_normalization(inline,role='reference',declaration=legacy_declaration,beam_enabled=False)

    def test_small_positive_contract_identity_and_factor_are_strict(self):
        self.assertFalse(contract.close(1e-20,2e-20))
        self.assertFalse(contract.close(0,1e-20))
        self.assertTrue(contract.close(0,0))
        self.assertTrue(contract.close(1e-20,1e-20*(1+1e-11)))
        with self.assertRaisesRegex(ContractError,'DOSE_BASIS_MISMATCH'):
            contract.compatible(contract.basis(1e-20),contract.basis(2e-20))
        with self.assertRaisesRegex(ContractError,'DOSE_BASIS_MISMATCH'):
            contract.check_count_bases([{contract.FIELD:contract.basis(target),'quantity_kind':'normalized_counts','unit':contract.UNIT}
                for target in (1e-20,2e-20)])
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);_,layout,sample,_,config=fixture(root)
            Path(config['corrections']['beamhistory_path']).write_text('2026-01-01T00:00:00Z,2e-20\n2026-01-01T00:03:00Z,2e-20\n')
            actual=direct(layout,sample,None,config,root/'tiny_factor',reference_beam_integral_per_minute=1.,
                compute_dtype=np.float64,corrected_output_dtype=np.float64)
            self.assertAlmostEqual(actual['beam_log'][0]['relative_factor']/4e-20,1.,delta=1e-10)
            np.testing.assert_allclose(tifffile.imread(actual['successful_outputs'][0]),1e20,rtol=1e-10,atol=0)
            metadata={**{key:actual[key] for key in (contract.FIELD,'dose_input_records','dose_input_frame_count')},
                'role':'background','beam_correction_applied':True,'reference_beam_integral_per_minute':1.}
            self.assertEqual(contract.validate_metadata(metadata,verified=True),[])
            for forged in (0.,-1e-20,float('nan'),float('inf')):
                wrong=deepcopy(metadata);wrong['dose_input_records'][0]['factor']=forged
                with self.assertRaisesRegex(ContractError,'DOSE_CONTRACT_INVALID'):
                    contract.validate_metadata(wrong,verified=True)
            # Merely changing declared monitor units rescales dose and D0 equally.
            small=direct(layout,sample,None,config,root/'tiny_target',reference_beam_integral_per_minute=1.2e-18)
            np.testing.assert_allclose(tifffile.imread(small['successful_outputs'][0]),120,rtol=1e-6,atol=1e-6)
            reference=config['corrections']['reference_dir']
            before=inventory(root)
            with self.assertRaisesRegex(ContractError,'REFERENCE_BEAM_BASIS_CONFLICT'):
                data.run_operando_pipeline(layout/'final'/sample,reference_dir=reference,
                    beamhistory_path=config['corrections']['beamhistory_path'],reference_beamhistory_path=config['corrections']['beamhistory_path'],
                    reference_beam_integral_per_minute=2.4e-18,scientific_policy='v3',beam_max_interval_seconds=180,
                    count_window_attestation='Synthetic exact windows',reference_bin_x=1,reference_bin_y=1,file_filter='3to1000',results_dir=root/'tiny_override')
            self.assertEqual(before,inventory(root))
            prepare_shared_ob_background(layout.parents[1],Path(reference).name,config=config,prepare_background=False)
            config['corrections']['reference_beam_integral_per_minute']=2.4e-18
            session=create_session('exsitu',config);session.run('project');before=inventory(root)
            outcome=session.run('corrections');self.assertEqual(outcome.state,SectionState.FAILED)
            self.assertIn('REFERENCE_BEAM_BASIS_CONFLICT',outcome.message)
            self.assertEqual(before,inventory(root))

    def test_new_basis_partial_corrupt_and_missing_slots_agree_but_valid_mismatch_blocks(self):
        from types import SimpleNamespace
        from lumacam_pipeline.section import PipelineSession
        from lumacam_pipeline.sections.images import ImageLoadSection,_load_v3_images,validate_image_declarations
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);_,layout,sample,_,config=fixture(root)
            result=direct(layout,sample,None,config,root/'actual',reference_beam_integral_per_minute=120)
            good=root/'good.tiff';shutil.copy2(result['successful_outputs'][0],good)
            bad=root/'bad.tiff'
            def selected_session():
                session=PipelineSession([ImageLoadSection()],{'workflow':{'role':'processing','scientific_policy':'v3'},
                    'corrections':{'enabled':False},'background':{'enabled':False},'reports':{'enabled':False},
                    'images':{'quantity_kind':'normalized_counts','unit':contract.UNIT,'allow_partial':True,
                        'frames_per_merge':2,'merge_method':'mean','merge_timestamp_policy':'index'}},preset='exsitu')
                for key,value in {'dataset':SimpleNamespace(run=lambda name:None),
                    'source_products':[SimpleNamespace(path=path,run=str(i),aggregate=False) for i,path in enumerate((good,bad))],
                    'results_dir':root/'result','experiment':'synthetic'}.items():session.artifacts.put(key,value,'fixture')
                return session
            for missing in (False,True):
                if not missing:bad.write_bytes(b'unreadable synthetic selected payload')
                else:bad.unlink()
                session=selected_session();before=inventory(root)
                readiness=validate_image_declarations(session)
                self.assertEqual(len(readiness['successful_sources']),1)
                self.assertEqual(readiness['failed_sources'][0]['source'],str(bad))
                loaded=_load_v3_images(session,session.config['images']).outputs
                np.testing.assert_allclose(loaded['image_stack'][0],120,rtol=1e-6,atol=1e-6)
                self.assertEqual(loaded['source_inventory']['selected_sources'],list(map(str,(good,bad))))
                self.assertEqual(loaded['image_contributor_counts'][0]['nominal_count'],2)
                self.assertTrue(np.all(loaded['image_contributor_counts'][0]['valid_count']==1))
                self.assertEqual(before,inventory(root))
            other=direct(layout,sample,None,config,root/'other',reference_beam_integral_per_minute=240)
            shutil.copy2(other['successful_outputs'][0],bad)
            session=selected_session();before=inventory(root)
            with self.assertRaisesRegex(ContractError,'DOSE_BASIS_MISMATCH'):
                validate_image_declarations(session)
            with self.assertRaisesRegex(ContractError,'DOSE_BASIS_MISMATCH'):
                _load_v3_images(session,session.config['images'])
            self.assertEqual(before,inventory(root))

    def test_legacy_passthrough_checks_selected_new_basis_and_preserves_filtered_exports(self):
        from types import SimpleNamespace
        from lumacam_pipeline.section import PipelineSession
        from lumacam_pipeline.sections.images import ImageLoadSection,AveragingSection
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);_,layout,sample,_,config=fixture(root)
            first=direct(layout,sample,None,config,root/'actual',reference_beam_integral_per_minute=120)
            second=direct(layout,sample,None,config,root/'different',reference_beam_integral_per_minute=240)
            good=root/'selected-a.tiff';same=root/'selected-b.tiff';other=root/'unselected.tiff'
            for destination in (good,same):shutil.copy2(first['successful_outputs'][0],destination)
            shutil.copy2(second['successful_outputs'][0],other)
            def selected_session(paths,name,method='mean'):
                selected_config={'workflow':{'role':'processing','scientific_policy':'legacy'},
                    'corrections':{'enabled':False},'background':{'enabled':False},'reports':{'enabled':False},
                    'images':{'frames_per_merge':2,'merge_method':method,'skip_unreadable':True,'allow_partial':True,
                        'white_spot_enabled':True,'white_spot_method':'abs','white_spot_threshold':1e5,
                        'crop_roi':{'x0':2,'y0':2,'r0':2}}}
                session=PipelineSession([ImageLoadSection()],selected_config,preset='exsitu')
                for key,value in {'dataset':SimpleNamespace(run=lambda name:None),
                    'source_products':[SimpleNamespace(path=path,run=str(index),aggregate=False) for index,path in enumerate(paths)],
                    'results_dir':root/name,'experiment':'synthetic'}.items():session.artifacts.put(key,value,'fixture')
                return session
            for selected,error in (((good,other),'DOSE_BASIS_MISMATCH'),((good,root/'old.tiff'),'DOSE_AGGREGATION_MISMATCH')):
                if selected[1].name=='old.tiff':
                    tifffile.imwrite(selected[1],np.ones((6,6),np.float32),description=f'AcquisitionTime:{BASE.isoformat()}')
                session=selected_session(selected,error);before=inventory(root)
                outcome=session.run('images')
                self.assertEqual(outcome.state,SectionState.FAILED)
                self.assertIn(error,outcome.message);self.assertEqual(before,inventory(root))
            for method in ('mean','median'):
                # The physically present unequal-D0 image is unselected and must
                # not participate in this compatibility decision.
                session=selected_session((good,same),'compatible-'+method,method)
                outcome=ImageLoadSection().run(session,session.config['images'])
                values=outcome.outputs
                self.assertEqual(values['image_stack'][0].shape,(4,4))
                np.testing.assert_allclose(values['image_stack'][0],120,rtol=1e-6,atol=1e-6)
                self.assertEqual(values['normalization_basis'][contract.FIELD]['target_dose'],120)
                self.assertEqual(values['image_quantity'],{'kind':'normalized_counts','unit':contract.UNIT})
                for path in (root/('compatible-'+method)/'images/white_spot_filtered_frames').glob('*.tiff'):
                    self.assertEqual(contract.image_basis(path)[contract.FIELD]['target_dose'],120)
                for name,value in values.items():session.artifacts.put(name,value,'images')
                averaged=AveragingSection().run(session,{'method':method,'filename':'average.tiff'})
                self.assertEqual(contract.image_basis(averaged.outputs['average_image_path'])['unit'],contract.UNIT)
            corrupt=root/'corrupt.tiff';corrupt.write_bytes(b'bad selected legacy payload')
            session=selected_session((good,corrupt),'partial-legacy')
            output=ImageLoadSection().run(session,session.config['images']).outputs
            self.assertEqual(output['source_inventory']['status'],'incomplete')
            self.assertEqual(output['source_inventory']['failed_sources'][0]['source'],str(corrupt))
            self.assertEqual(output['source_inventory']['selected_sources'],list(map(str,(good,corrupt))))

    def test_exact_120_second_reference_has_factor_two(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);_,layout,sample,reference,config=fixture(root,refs=(480.,),ref_durations=(120.,))
            actual=direct(layout,sample,reference,config,root/'actual')
            self.assertEqual(actual[contract.FIELD]['reference_frames'][0]['factor'],2.)
            self.assertEqual(actual[contract.FIELD]['target_dose'],120.)
            np.testing.assert_allclose(tifffile.imread(actual['successful_outputs'][0]),.5,rtol=1e-6,atol=1e-6)

    def test_partial_reference_uses_all_selected_scale_and_successful_mean(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);proposal,layout,sample,reference,config=fixture(root,refs=(8.,24.),ref_durations=(2.,2.))
            second=sorted((layout/'metadata'/reference).glob('*/acquisition.json'))[1]
            second.write_text(json.dumps({'started_at':(BASE+pd.Timedelta(seconds=2)).isoformat(),
                'ended_at':(BASE+pd.Timedelta(seconds=4)).isoformat()}))
            Path(config['corrections']['beamhistory_path']).write_text('2026-01-01T00:00:00Z,2\n2026-01-01T00:00:02Z,6\n2026-01-01T00:03:00Z,6\n')
            failed=sorted((layout/'final'/reference/'3to1000').glob('*0000*_sumImage_3to1000.tiff'))[1]
            failed.write_bytes(b'synthetic unreadable reference payload')
            config['corrections']['allow_partial']=True
            actual=direct(layout,sample,reference,config,root/'direct_partial',allow_partial=True)
            self.assertEqual(actual[contract.FIELD]['target_dose'],240.)
            self.assertEqual([row['weight'] for row in actual[contract.FIELD]['reference_weights']],[1.,0.])
            self.assertEqual(actual['status'],'incomplete')
            np.testing.assert_allclose(tifffile.imread(actual['successful_outputs'][0]),.5,rtol=1e-6,atol=1e-6)
            prepared=prepare_shared_ob_background(proposal,reference,config=config,prepare_background=False)
            metadata=prepared_normalization(prepared.prepared_reference_path,role='reference')
            self.assertEqual(metadata['completeness'],'incomplete')
            self.assertEqual(metadata[contract.FIELD]['target_dose'],240.)
            self.assertEqual([row['weight'] for row in metadata['reference_weights']],[1.,0.])
            np.testing.assert_allclose(tifffile.imread(prepared.prepared_reference_path),480.,rtol=1e-6,atol=1e-6)
            session=create_session('exsitu',config);session.run('project')
            outcome=session.run('corrections');self.assertEqual(outcome.state,SectionState.COMPLETED,outcome.message)
            self.assertEqual(session.artifacts.require('source_inventory')['status'],'incomplete')
            np.testing.assert_allclose(tifffile.imread(session.artifacts.require('corrected_image_paths')[0]),.5,rtol=1e-6,atol=1e-6)
            # Partial payload permission cannot waive selected window/binding evidence.
            Path(str(failed)+'.count_windows.json').write_text(json.dumps({'schema':'lumacam-count-window-binding',
                'schema_version':1,'source_sha256':'f'*64,'included_records':[],'included_windows':[]}))
            before=inventory(root)
            with self.assertRaisesRegex(ContractError,'COUNT_WINDOW_IDENTITY_MISMATCH'):
                direct(layout,sample,reference,config,root/'bad_binding',allow_partial=True)
            self.assertEqual(before,inventory(root))

    def test_independent_calibration_and_clipping_mismatches_ignore_text(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);proposal,layout,sample,reference,config=fixture(root)
            _,_,background,runs=make_markerless_proposal(root,experiment='exp003_BG',values=(2.,))
            (layout/'metadata'/background/runs[0]/'acquisition.json').write_text(json.dumps({'started_at':BASE.isoformat(),
                'ended_at':(BASE+pd.Timedelta(seconds=2)).isoformat()}))
            config['corrections'].update(quantity_kind='calibrated_thickness',reference_thickness_um=2.)
            config['background']={'enabled':True,'source_mode':'shared','n_images':1,'clip_negatives':False}
            prepared=prepare_shared_ob_background(proposal,reference,background,config=config)
            sidecar=Path(str(prepared.prepared_background_path)+'.normalization.json');original=json.loads(sidecar.read_text())
            for kind in ('calibration','clipping'):
                changed=deepcopy(original)
                if kind=='calibration':changed['reference_thickness_um']=4.
                else:changed['reference_clipping']={'operator':'full_image_floor_to_circular_roi_percentile','enabled':True,
                    'roi':{'x0':1.,'y0':1.,'r0':1.},'percentile':5.}
                sidecar.write_text(json.dumps(changed))
                selected=deepcopy(config);selected['project']['analysis_name']=kind
                selected['corrections']['normalization_compatibility']='cannot waive a known mismatch'
                session=create_session('exsitu',selected);session.run('project');before=inventory(root)
                outcome=session.run('corrections');self.assertEqual(outcome.state,SectionState.FAILED)
                self.assertIn('REFERENCE_CALIBRATION_MISMATCH' if kind=='calibration' else 'clipping',outcome.message)
                self.assertEqual(before,inventory(root))

    def test_policy_cache_and_completion_reuse_matrix(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            for label,policy,beam_enabled in (('legacy','legacy',False),('disabled','v3',False),('active','v3',True)):
                with self.subTest(policy=label):
                    selected_root=root/label
                    proposal,layout,sample,reference,config=fixture(selected_root,refs=(8.,8.),ref_durations=(2.,2.))
                    _,_,background,runs=make_markerless_proposal(selected_root,experiment='exp003_BG',values=(2.,))
                    (layout/'metadata'/background/runs[0]/'acquisition.json').write_text(json.dumps({'started_at':BASE.isoformat(),
                        'ended_at':(BASE+pd.Timedelta(seconds=2)).isoformat()}))
                    config['workflow']['scientific_policy']=policy;config['corrections']['beam_enabled']=beam_enabled
                    if not beam_enabled:
                        config['corrections'].pop('beamhistory_path');config['corrections'].pop('reference_beamhistory_path')
                    config['background']={'enabled':True,'source_mode':'shared','n_images':1}
                    prepared=prepare_shared_ob_background(proposal,reference,background,config=config)
                    before={key:value for key,value in inventory(Path(prepared.prepared_reference_path).parent).items() if not key.endswith('.log')}
                    again=prepare_shared_ob_background(proposal,reference,background,config=config)
                    self.assertTrue(again.reused_background_cache)
                    self.assertEqual(before,{key:value for key,value in inventory(Path(prepared.prepared_reference_path).parent).items() if not key.endswith('.log')})
                    for filename in ('ob_preparation.json','preparation.json'):
                        cache=json.loads((Path(prepared.prepared_reference_path).parent/filename).read_text())
                        self.assertEqual('dose_execution_contract' in cache,beam_enabled)
                    path=selected_root/'old_completion.json';config_path=selected_root/'old_config.ini'
                    save_config(config_path,'exsitu',config)
                    payload={'status':'completed','job_hash':'job','input_signature':'input','sections':['project','corrections'],
                        'relocated_config_snapshot':str(config_path)};path.write_text(json.dumps(payload))
                    self.assertEqual(_sentinel_matches(path,'job',contract.DOSE_CONTRACT if beam_enabled else None),not beam_enabled)
                    self.assertEqual(_relocated_sentinel_matches(path,config_path,'input',payload['sections'],'exsitu',config),not beam_enabled)

    def test_active_background_cache_binds_ob_bytes_clipping_calibration_and_binding(self):
        from lumacam_pipeline.beam_contract import canonical_windows
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            for changed_kind in ('ob_bytes','clipping','calibration','bg_count_binding'):
                with self.subTest(change=changed_kind):
                    selected_root=root/changed_kind
                    proposal,layout,sample,reference,config=fixture(selected_root,refs=(8.,8.),ref_durations=(2.,2.))
                    _,_,background,runs=make_markerless_proposal(selected_root,experiment='exp003_BG',values=(2.,))
                    (layout/'metadata'/background/runs[0]/'acquisition.json').write_text(json.dumps({'started_at':BASE.isoformat(),
                        'ended_at':(BASE+pd.Timedelta(seconds=2)).isoformat()}))
                    config['background']={'enabled':True,'source_mode':'shared','n_images':1}
                    prepared=prepare_shared_ob_background(proposal,reference,background,config=config)
                    if changed_kind=='ob_bytes':
                        image=Path(prepared.prepared_reference_path);sidecar=Path(str(image)+'.normalization.json')
                        recorded=json.loads(sidecar.read_text());tifffile.imwrite(image,tifffile.imread(image)*2)
                        recorded['image_sha256']=contract.sha256(image);sidecar.write_text(json.dumps(recorded))
                    elif changed_kind=='clipping':
                        config['corrections'].update(clip_reference=True,reference_clip_roi={'x0':1,'y0':1,'r0':1},reference_clip_percentile=10)
                    elif changed_kind=='calibration':
                        config['corrections'].update(quantity_kind='calibrated_thickness',reference_thickness_um=2.)
                    else:
                        records=_source_records(layout/'final'/background,config,beam_path=config['corrections']['beamhistory_path'],file_filter='3to1000')
                        source=Path(records[0]['source_path']);windows=canonical_windows(records[0]['windows'])
                        binding={'schema':'lumacam-count-window-binding','schema_version':1,'source_sha256':contract.sha256(source),
                            'included_records':[str(row.get('file_name')) for row in windows],
                            'excluded_records':[],'included_windows':[{key:row.get(key) for key in ('file_name','start_unix_ns','end_unix_ns')} for row in windows]}
                        Path(str(source)+'.count_windows.json').write_text(json.dumps(binding))
                    before={key:value for key,value in inventory(proposal).items() if not key.endswith('.log')}
                    with self.assertRaisesRegex(ContractError,'DOSE_CACHE_CONFLICT'):
                        prepare_shared_ob_background(proposal,reference,background,config=config)
                    self.assertEqual(before,{key:value for key,value in inventory(proposal).items() if not key.endswith('.log')})


if __name__=='__main__':unittest.main()
