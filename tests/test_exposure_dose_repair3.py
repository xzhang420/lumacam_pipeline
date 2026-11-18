"""Third bounded repair: synthetic provenance, resume and effective-row controls."""
from copy import deepcopy
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import tifffile

from lumacam_pipeline import dose_normalization as dose
from lumacam_pipeline import batch
from lumacam_pipeline.batch import run_batch, prepare_shared_ob_background
from lumacam_pipeline.handover import MANIFEST
from lumacam_pipeline.legacy_backend import operando_data as data
from lumacam_pipeline.prepared_inputs import prepared_normalization
from lumacam_pipeline.presets import create_session
from lumacam_pipeline.reports import create_report
from lumacam_pipeline.section import SectionState
from lumacam_pipeline.time_contract import ContractError
from test_exposure_dose_normalization import fixture, direct, inventory, BASE
from test_exposure_dose_repair1 import beam_only
from test_lumacam_pipeline import make_markerless_proposal


def add_experiment(root, layout, name, values):
    _, _, experiment, runs = make_markerless_proposal(root, experiment=name, values=values)
    for run in runs:
        (layout/'metadata'/experiment/run/'acquisition.json').write_text(json.dumps({
            'started_at': BASE.isoformat(), 'ended_at': (BASE+pd.Timedelta(seconds=2)).isoformat()}))
    return experiment, runs


def partial_background(root):
    proposal, layout, sample, reference, config = fixture(root, refs=(8.,8.), ref_durations=(2.,2.))
    background, runs = add_experiment(root, layout, 'exp003_BG', (2.,4.))
    other, _ = add_experiment(root, layout, 'exp004_other', (4.,))
    config['corrections']['allow_partial'] = True
    config['background'] = {'enabled':True, 'source_mode':'shared', 'n_images':2, 'allow_partial':True}
    failed = Path(data.resolve_nci_experiment(layout/'final'/background)['runs'][1]['image_files'][0])
    failed.write_bytes(b'corrupt selected background payload')
    preparation = prepare_shared_ob_background(proposal, reference, background, config=config)
    return proposal, layout, sample, other, config, preparation


class ExposureRepair3Tests(unittest.TestCase):
    def test_inherited_partial_bg_both_rows_incomplete_reports_refresh_resume(self):
        with tempfile.TemporaryDirectory() as temporary:
            proposal, _, sample, other, config, preparation = partial_background(Path(temporary))
            config['reports']['enabled'] = True
            args = dict(preset='exsitu', config=config,
                sections=['project','corrections','background','images','average'], batch_name='inherited')
            calls = []
            def stop():
                calls.append(1)
                return len(calls)>1
            first = run_batch(proposal, [sample,other], stop_requested=stop, **args)
            self.assertEqual([row.status for row in first.results], ['incomplete','pending'])
            root = first.results[0].results_dir
            self.assertTrue((root/'overview.pdf').is_file())
            self.assertTrue((first.batch_dir/'overview.pdf').is_file())
            bg_metadata = prepared_normalization(preparation.prepared_background_path, role='background')
            bg_inventory = {**bg_metadata['source_inventory'],'upstream_inventory':bg_metadata['upstream_inventory']}
            record = json.loads((root/'processing/batch_inherited.json').read_text())
            self.assertEqual(record['source_inventory']['upstream_background_inventory'], bg_inventory)
            self.assertEqual(len(bg_inventory['failed_sources']), 1)
            self.assertEqual(len(bg_inventory['upstream_inventory']['failed_sources']), 1)
            self.assertIn('exp003_BG',bg_inventory['upstream_inventory']['failed_sources'][0]['source'])
            receipt_path = root/'dose_execution.json'
            receipt = json.loads(receipt_path.read_text())
            bound = receipt['partial_publication']['artifact_sha256']
            self.assertIn('processing/config_used.ini', bound)
            self.assertIn(MANIFEST, bound)
            self.assertTrue(any(name.endswith('.validity.npz') for name in bound))
            self.assertNotIn('overview.pdf', bound)
            # Previously saved maps can include generated report bytes. Refresh
            # may change those bytes, but must not weaken the scientific map.
            for name in ('overview.md','overview.pdf','report_evidence.json','report_delivery.json'):
                bound[name] = dose.sha256(root/name)
            receipt_path.write_text(json.dumps(receipt))
            before_science = {name:dose.sha256(root/name) for name in bound if not batch._regenerable_report_artifact(name)}
            old_report = (root/'overview.md').read_bytes()
            create_report(root, title='Standalone refreshed incomplete publication')
            self.assertNotEqual(old_report, (root/'overview.md').read_bytes())
            self.assertEqual(before_science, {name:dose.sha256(root/name) for name in before_science})
            before = inventory(root)
            events = []
            second = run_batch(proposal, [sample,other], progress=lambda event,payload:events.append(event), **args)
            self.assertEqual([row.status for row in second.results], ['incomplete','incomplete'])
            self.assertIn('experiment_incomplete_retained', events)
            self.assertEqual(before, inventory(root))
            for row in second.results:
                sentinel = json.loads((row.results_dir/'processing/batch_inherited.json').read_text())
                self.assertEqual(sentinel['source_inventory']['upstream_background_inventory'], bg_inventory)
                self.assertTrue((row.results_dir/MANIFEST).is_file())
                for output in sentinel['source_inventory']['successful_outputs']:
                    np.testing.assert_allclose(tifffile.imread(output), .25, rtol=1e-6, atol=1e-6)

    def test_current_and_older_partial_publications_reject_scientific_corruption(self):
        for older in (False,True):
            with self.subTest(older=older), tempfile.TemporaryDirectory() as temporary:
                proposal, layout, sample, _, config = fixture(Path(temporary), (2.,2.), (4.,4.))
                beam_only(config)
                config['corrections']['allow_partial'] = True
                Path(data.resolve_nci_experiment(layout/'final'/sample)['runs'][1]['image_files'][0]).write_bytes(b'corrupt selected sample')
                args = dict(preset='exsitu', config=config, sections=['project','corrections','images','average'], batch_name='binding')
                first = run_batch(proposal, [sample], **args)
                self.assertEqual(first.results[0].status, 'incomplete', first.results[0].message)
                root = first.results[0].results_dir
                sentinel = root/'processing/batch_binding.json'
                payload = json.loads(sentinel.read_text())
                receipt_path = root/'dose_execution.json'
                receipt = json.loads(receipt_path.read_text())
                if older:
                    receipt.pop('partial_publication')
                    receipt_path.write_text(json.dumps(receipt))
                self.assertTrue(batch._verified_incomplete_sentinel(sentinel,payload['job_hash']))
                before = inventory(root)
                self.assertEqual(run_batch(proposal,[sample],**args).results[0].status,'incomplete')
                self.assertEqual(before,inventory(root))
                frame = root/json.loads((root/MANIFEST).read_text())['frames'][0]['path']
                protected = [frame, Path(str(frame)+'.validity.npz'), root/'processing/config_used.ini', root/MANIFEST]
                for target in protected:
                    with self.subTest(target=target.name):
                        previous = target.read_bytes()
                        target.write_bytes(previous+b'\ncorrupted scientific bytes')
                        self.assertFalse(batch._verified_incomplete_sentinel(sentinel,payload['job_hash']))
                        before = inventory(root)
                        with self.assertRaisesRegex(ContractError,'DOSE_OUTPUT_CONFLICT'):
                            run_batch(proposal,[sample],**args)
                        self.assertEqual(before,inventory(root))
                        target.write_bytes(previous)
                for field,value in (('contract','unknown'),('execution_id','0'*64)):
                    altered = deepcopy(receipt)
                    altered[field] = value
                    receipt_path.write_text(json.dumps(altered))
                    self.assertFalse(batch._verified_incomplete_sentinel(sentinel,payload['job_hash']))
                receipt_path.write_text(json.dumps(receipt))
                altered = deepcopy(payload)
                altered['source_inventory']['status'] = 'complete'
                sentinel.write_text(json.dumps(altered))
                self.assertFalse(batch._verified_incomplete_sentinel(sentinel,payload['job_hash']))

    def test_beam_disabled_row_override_reuses_prior_no_beam_sentinel(self):
        with tempfile.TemporaryDirectory() as temporary:
            proposal, _, sample, _, config = fixture(Path(temporary))
            beam_only(config)
            config['corrections']['quantity_kind'] = 'reconstructed_counts'
            args = dict(preset='exsitu', config=config, sections=['project','corrections'], batch_name='no_beam',
                experiment_overrides={sample:{'corrections':{'beam_enabled':False}}})
            first = run_batch(proposal,[sample],**args)
            self.assertEqual(first.results[0].status,'completed')
            root = first.results[0].results_dir
            self.assertFalse((root/'dose_execution.json').exists())
            before = inventory(root)
            original=data.get_run_exposure_windows
            def require_v3(*args,**kwargs):
                self.assertEqual(kwargs.get('scientific_policy'),'v3')
                return original(*args,**kwargs)
            with patch.object(data,'get_run_exposure_windows',side_effect=require_v3):
                second = run_batch(proposal,[sample],**args)
            self.assertEqual(second.results[0].status,'skipped')
            self.assertEqual(before,inventory(root))

    def test_beam_enabled_override_preflights_changed_sample_and_beam_before_metadata(self):
        for changed in ('sample','beam'):
            with self.subTest(changed=changed), tempfile.TemporaryDirectory() as temporary:
                proposal, layout, sample, _, config = fixture(Path(temporary))
                beam_only(config)
                session = create_session('exsitu',config)
                session.run('project')
                self.assertEqual(session.run('corrections').state, SectionState.COMPLETED)
                root = Path(session.artifacts.require('results_dir'))
                config['corrections']['beam_enabled'] = False
                if changed=='sample':
                    source = next((layout/'final'/sample/'3to1000').glob('*00000_sumImage*'))
                    tifffile.imwrite(source,np.full((6,6),8,np.float32))
                else:
                    beam = Path(config['corrections']['beamhistory_path'])
                    beam.write_text(beam.read_text().replace(',2',',3'))
                before = inventory(root)
                with self.assertRaisesRegex(ContractError,'DOSE_OUTPUT_CONFLICT') as error:
                    run_batch(proposal,[sample],preset='exsitu',config=config,sections=['project','corrections'],batch_name='row_active',
                        experiment_overrides={sample:{'corrections':{'beam_enabled':True}}})
                self.assertEqual(str(error.exception).count('DOSE_OUTPUT_CONFLICT'),1)
                self.assertIn(sample,str(error.exception))
                self.assertIn(str(root),str(error.exception))
                self.assertEqual(before,inventory(root))
                batch_root = proposal/'analysis/batches/row_active'
                self.assertIn('execution preflight blocked',(batch_root/'batch.log').read_text())
                self.assertFalse(any((batch_root/name).exists() for name in ('experiment_list.txt','batch_recipe.ini','batch_status.csv')))

    def test_enabled_override_completes_and_reuses_with_contract(self):
        with tempfile.TemporaryDirectory() as temporary:
            proposal, _, sample, _, config = fixture(Path(temporary))
            beam_only(config)
            config['corrections']['beam_enabled'] = False
            args = dict(preset='exsitu',config=config,sections=['project','corrections'],batch_name='enabled',
                experiment_overrides={sample:{'corrections':{'beam_enabled':True}}})
            first = run_batch(proposal,[sample],**args)
            self.assertEqual(first.results[0].status,'completed')
            root = first.results[0].results_dir
            record = json.loads((root/'processing/batch_enabled.json').read_text())
            self.assertEqual(record['dose_execution_contract'],dose.DOSE_CONTRACT)
            self.assertEqual(record['dose_execution_id'],json.loads((root/'dose_execution.json').read_text())['execution_id'])
            before = inventory(root)
            self.assertEqual(run_batch(proposal,[sample],**args).results[0].status,'skipped')
            self.assertEqual(before,inventory(root))

    def test_mixed_prepared_reference_beam_mode_override_fails_without_conversion(self):
        for prepared in (False,True):
            for base_beam in (False,True):
                with self.subTest(prepared=prepared,base_beam=base_beam), tempfile.TemporaryDirectory() as temporary:
                    root=Path(temporary)
                    proposal, _, sample, reference, config=fixture(root,refs=(8.,8.),ref_durations=(2.,2.))
                    config['corrections']['beam_enabled']=base_beam
                    if prepared:
                        prepare_shared_ob_background(proposal,reference,config=config,prepare_background=False)
                    before=inventory(proposal)
                    with self.assertRaisesRegex(ValueError,'DOSE_CONSUMER_INCOMPATIBLE|DOSE_CONTRACT'):
                        run_batch(proposal,[sample],preset='exsitu',config=config,sections=['project','corrections'],
                            experiment_overrides={sample:{'corrections':{'beam_enabled':not base_beam}}})
                    self.assertEqual(before,inventory(proposal))
                    self.assertFalse((proposal/'analysis/batches').exists())

    def test_processing_images_without_enabled_corrections_rejects_before_writes(self):
        with tempfile.TemporaryDirectory() as temporary:
            proposal, _, sample, _, config=fixture(Path(temporary))
            beam_only(config)
            config['images']={'quantity_kind':'reconstructed_counts','unit':'counts'}
            before=inventory(proposal)
            with self.assertRaisesRegex(ContractError,'CORRECTIONS_REQUIRED'):
                run_batch(proposal,[sample],preset='exsitu',config=config,sections=['project','images','average'])
            self.assertEqual(before,inventory(proposal))
            config['corrections']['enabled']=False
            result=run_batch(proposal,[sample],preset='exsitu',config=config,sections=['project','images','average'])
            self.assertEqual(result.results[0].status,'completed',result.results[0].message)

    def test_explicit_independent_row_reference_is_not_inherited_shared_preparation(self):
        for mode in ('experiment','prepared'):
            for base_beam in (False,True):
                with self.subTest(mode=mode,base_beam=base_beam), tempfile.TemporaryDirectory() as temporary:
                    root=Path(temporary)
                    proposal,_,sample,reference,config=fixture(root,refs=(8.,8.),ref_durations=(2.,2.))
                    override={'beam_enabled':not base_beam,'reference_input_mode':mode}
                    if mode=='prepared':
                        independent=deepcopy(config)
                        independent['corrections']['beam_enabled']=not base_beam
                        independent['shared_setup']={'reference_set':'independent'}
                        preparation=prepare_shared_ob_background(proposal,reference,config=independent,prepare_background=False)
                        override['prepared_reference_path']=str(preparation.prepared_reference_path)
                        independent_before=inventory(preparation.prepared_reference_path.parent)
                    config['corrections']['beam_enabled']=base_beam
                    actual=run_batch(proposal,[sample],preset='exsitu',config=config,sections=['project','corrections'],
                        experiment_overrides={sample:{'corrections':override}})
                    self.assertEqual(actual.results[0].status,'completed',actual.results[0].message)
                    output=next((actual.results[0].results_dir/'images/corrected_frames').glob('*.tiff'))
                    np.testing.assert_allclose(tifffile.imread(output),.5,rtol=1e-6,atol=1e-6)
                    if mode=='prepared':
                        self.assertEqual(independent_before,inventory(preparation.prepared_reference_path.parent))

    def test_missing_selected_bg_strict_before_writes_and_partial_keeps_slot_and_count(self):
        for correction_partial,background_partial in ((False,False),(True,False),(False,True),(True,True)):
            with self.subTest(correction_partial=correction_partial,background_partial=background_partial), tempfile.TemporaryDirectory() as temporary:
                root=Path(temporary)
                proposal,layout,_,reference,config=fixture(root,refs=(8.,8.),ref_durations=(2.,2.))
                bg,_=add_experiment(root,layout,'exp003_BG',(2.,4.,100.))
                config['corrections']['allow_partial']=correction_partial
                config['background']={'enabled':True,'source_mode':'shared','n_images':2,'allow_partial':background_partial}
                original=batch._source_records
                removed=[]
                def lose_selected(source,*args,**kwargs):
                    records=original(source,*args,**kwargs)
                    if records and bg in records[0]['source_path'] and not removed:
                        missing=Path(records[1]['source_path'])
                        missing.unlink()
                        removed.append(missing)
                    return records
                with patch.object(batch,'_source_records',side_effect=lose_selected):
                    if not (correction_partial and background_partial):
                        with self.assertRaisesRegex(ContractError,'DOSE_BACKGROUND_SOURCE_MISSING'):
                            prepare_shared_ob_background(proposal,reference,bg,config=config)
                        self.assertFalse((proposal/'analysis/shared_corrections').exists())
                        continue
                    preparation=prepare_shared_ob_background(proposal,reference,bg,config=config)
                metadata=prepared_normalization(preparation.prepared_background_path,role='background')
                selected=metadata['source_inventory']['selected_sources']
                self.assertEqual(len(selected),2)
                self.assertTrue(any('00001' in row['source'] for row in metadata['source_inventory']['failed_sources']))
                self.assertFalse(any('00002' in name for name in selected))
                self.assertEqual(preparation.background_source_tiff_count,2)
                self.assertEqual(preparation.background_tiff_count,1)
                setup=json.loads(preparation.metadata_path.read_text())
                self.assertEqual(setup['background_tiff_count'],1)
                self.assertEqual(config['shared_setup']['background_tiff_count'],1)
                self.assertIn('from 1 TIFF(s)',(preparation.metadata_path.parent/'preparation.log').read_text())
                np.testing.assert_allclose(tifffile.imread(preparation.prepared_background_path),.25,rtol=1e-6,atol=1e-6)

    def test_cached_partial_bg_contributor_count_uses_verified_successful_subset(self):
        with tempfile.TemporaryDirectory() as temporary:
            proposal,_,_,_,config,preparation=partial_background(Path(temporary))
            setup=json.loads(preparation.metadata_path.read_text())
            # Preserve an older setup whose summary included failed slots;
            # current consumers derive the contributor count from provenance.
            setup['background_tiff_count']=2
            preparation.metadata_path.write_text(json.dumps(setup))
            before=inventory(preparation.prepared_background_path.parent)
            reused=prepare_shared_ob_background(proposal,preparation.ob_experiment,preparation.background_experiment,config=config)
            self.assertTrue(reused.reused_background_cache)
            self.assertEqual(reused.background_tiff_count,1)
            self.assertEqual(config['shared_setup']['background_tiff_count'],1)
            self.assertEqual({k:v for k,v in before.items() if not k.endswith('.log')},
                {k:v for k,v in inventory(preparation.prepared_background_path.parent).items() if not k.endswith('.log')})

    def test_unreceipted_shared_work_conflict_names_actual_preparation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            proposal,layout,_,reference,config=fixture(root,refs=(8.,8.),ref_durations=(2.,2.))
            bg,_=add_experiment(root,layout,'exp003_BG',(2.,4.))
            config['background']={'enabled':True,'source_mode':'shared','n_images':2,'allow_partial':False}
            Path(data.resolve_nci_experiment(layout/'final'/bg)['runs'][1]['image_files'][0]).write_bytes(b'corrupt BG')
            with self.assertRaisesRegex(ValueError,'Background correction failed'):
                prepare_shared_ob_background(proposal,reference,bg,config=config)
            shared=proposal/'analysis/shared_corrections/3to1000'
            before=inventory(shared)
            with self.assertRaisesRegex(ValueError,'new Preparation name') as error:
                prepare_shared_ob_background(proposal,reference,bg,config=config)
            self.assertIn(str(shared),str(error.exception))
            self.assertNotIn('new Analysis name',str(error.exception))
            self.assertEqual({k:v for k,v in before.items() if not k.endswith('.log')},
                {k:v for k,v in inventory(shared).items() if not k.endswith('.log')})

    def test_metadata_backed_direct_and_batch_need_no_raw_directory(self):
        for timing_source in ('acquisition','manifest'):
            with self.subTest(timing_source=timing_source), tempfile.TemporaryDirectory() as temporary:
                root=Path(temporary)
                proposal,layout,sample,reference,config=fixture(root)
                shutil.rmtree(layout/'tpx3Files')
                self.assertFalse((layout/'tpx3Files').exists())
                self.assertFalse(list(proposal.rglob('*.tpx3')))
                if timing_source=='manifest':
                    for acquisition in (layout/'metadata').glob('*/*/acquisition.json'):
                        acquisition_data=json.loads(acquisition.read_text())
                        frame={'frame_index':0,'file_name':'absent_raw.tpx3',
                            'start_unix_ns':pd.Timestamp(acquisition_data['started_at']).value,
                            'end_unix_ns':pd.Timestamp(acquisition_data['ended_at']).value,
                            'timing_source':'synthetic_recorded_manifest','timing_quality':'measured'}
                        (acquisition.parent/'tpx3_exposure_manifest.json').write_text(json.dumps({
                            'schema':'lumacam-tpx3-exposure-manifest','schema_version':1,'frames':[frame]}))
                        acquisition.unlink()
                result=direct(layout,sample,reference,config,root/'direct')
                np.testing.assert_allclose(tifffile.imread(result['successful_outputs'][0]),.5,rtol=1e-6,atol=1e-6)
                actual=run_batch(proposal,[sample],preset='exsitu',config=config,sections=['project','corrections'],batch_name='metadata')
                self.assertEqual(actual.results[0].status,'completed',actual.results[0].message)
                for output in (actual.results[0].results_dir/'images/corrected_frames').glob('*.tiff'):
                    np.testing.assert_allclose(tifffile.imread(output),.5,rtol=1e-6,atol=1e-6)
                self.assertFalse((layout/'tpx3Files').exists())
                for path in (layout/'metadata').glob('*/*/*.json'):
                    path.unlink()
                before=inventory(proposal)
                config['project']['analysis_name']='missing_metadata'
                with self.assertRaisesRegex(ValueError,'TIMING|EXPOSURE|timing|window'):
                    run_batch(proposal,[sample],preset='exsitu',config=config,sections=['project','corrections'],batch_name='blocked')
                self.assertEqual(before,inventory(proposal))


if __name__=='__main__':
    unittest.main()
