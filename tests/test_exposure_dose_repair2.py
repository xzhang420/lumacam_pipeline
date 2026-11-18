"""Final bounded persistence/diagnostic controls; synthetic files only."""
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
from lumacam_pipeline.batch import run_batch,prepare_shared_ob_background
from lumacam_pipeline.config import load_config,save_config
from lumacam_pipeline.legacy_backend import operando_data as data
from lumacam_pipeline.prepared_inputs import prepared_normalization,_source_records
from lumacam_pipeline.presets import create_session
from lumacam_pipeline.result_layout import snapshot_path
from lumacam_pipeline.section import SectionState
from lumacam_pipeline.time_contract import ContractError
from test_exposure_dose_normalization import fixture,direct,inventory,BASE
from test_exposure_dose_repair1 import beam_only
from test_lumacam_pipeline import make_markerless_proposal


class ExposureRepair2Tests(unittest.TestCase):
    def test_identical_incomplete_batch_retained_and_next_row_runs(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);proposal,layout,sample,_,config=fixture(root,(2.,2.),(4.,4.));beam_only(config)
            config['corrections']['allow_partial']=True
            _,_,other,runs=make_markerless_proposal(root,experiment='exp003_other',values=(4.,))
            (layout/'metadata'/other/runs[0]/'acquisition.json').write_text(json.dumps({'started_at':BASE.isoformat(),'ended_at':(BASE+pd.Timedelta(seconds=2)).isoformat()}))
            Path(data.resolve_nci_experiment(layout/'final'/sample)['runs'][1]['image_files'][0]).write_bytes(b'corrupt selected source')
            args=dict(preset='exsitu',config=config,sections=['project','corrections'],batch_name='partial')
            calls=[]
            def stop():calls.append(1);return len(calls)>1
            first=run_batch(proposal,[sample,other],stop_requested=stop,**args)
            self.assertEqual([r.status for r in first.results],['incomplete','pending'])
            result_dir=first.results[0].results_dir;before=inventory(result_dir)
            resumed=run_batch(proposal,[sample,other],**args)
            self.assertEqual([r.status for r in resumed.results],['incomplete','completed'])
            self.assertIn('retained',resumed.results[0].message)
            self.assertEqual(before,inventory(result_dir))
            sentinel=result_dir/'processing/batch_partial.json';saved=json.loads(sentinel.read_text())
            self.assertEqual(saved['status'],'incomplete');self.assertEqual(saved['source_inventory']['status'],'incomplete')
            self.assertEqual(len(saved['source_inventory']['failed_sources']),1)
            self.assertTrue(list((resumed.results[1].results_dir/'images/corrected_frames').glob('*.tiff')))
            output=Path(saved['source_inventory']['successful_outputs'][0]);original=output.read_bytes()
            tifffile.imwrite(output,tifffile.imread(output)*2)
            before=inventory(result_dir)
            with self.assertRaisesRegex(ContractError,'DOSE_OUTPUT_CONFLICT'):
                run_batch(proposal,[sample,other],**args)
            self.assertEqual(before,inventory(result_dir));output.write_bytes(original)
            # A status string and contract alone cannot manufacture a publication.
            saved['source_inventory']['status']='complete';sentinel.write_text(json.dumps(saved))
            before=inventory(result_dir)
            with self.assertRaisesRegex(ContractError,'DOSE_OUTPUT_CONFLICT'):
                run_batch(proposal,[sample,other],**args)
            self.assertEqual(before,inventory(result_dir))

    def test_relocated_average_uses_actual_row_experiment_and_preserves_files(self):
        for base_experiment in (None,'different_base_experiment'):
            with self.subTest(base=base_experiment),tempfile.TemporaryDirectory() as temp:
                root=Path(temp);proposal,_,sample,_,config=fixture(root/'original');beam_only(config)
                config['project'].pop('experiment')
                if base_experiment:config['project']['experiment']=base_experiment
                args=dict(preset='exsitu',config=config,sections=['project','corrections','images','average'],batch_name='average')
                first=run_batch(proposal,[sample],**args);self.assertEqual(first.results[0].status,'completed')
                moved=root/'moved';shutil.copytree(proposal,moved)
                result_dir=moved/first.results[0].results_dir.relative_to(proposal)
                snapshot=snapshot_path(result_dir);preset,saved=load_config(snapshot)
                saved['project']['data_path']=str(moved);save_config(snapshot,preset,saved)
                sentinel=result_dir/'processing/batch_average.json';record=json.loads(sentinel.read_text())
                record['relocated_config_snapshot']=str(snapshot);sentinel.write_text(json.dumps(record))
                self.assertTrue((result_dir/'images'/f'average_{sample}_3to1000.tiff').is_file())
                before=inventory(result_dir);second=run_batch(moved,[sample],**args)
                self.assertEqual(second.results[0].status,'skipped',second.results[0].message)
                self.assertEqual(before,inventory(result_dir))

    def test_sentinel_free_current_receipt_exact_gate_blocks_sample_and_beam_changes(self):
        for changed in ('sample','beam'):
            with self.subTest(changed=changed),tempfile.TemporaryDirectory() as temp:
                root=Path(temp);proposal,layout,sample,_,config=fixture(root);beam_only(config)
                session=create_session('exsitu',config);session.run('project')
                self.assertEqual(session.run('corrections').state,SectionState.COMPLETED)
                result_dir=Path(session.artifacts.require('results_dir'))
                self.assertTrue((result_dir/'dose_execution.json').is_file())
                self.assertFalse(list((result_dir/'processing').glob('batch_*.json')))
                if changed=='sample':
                    source=next((layout/'final'/sample/'3to1000').glob('*00000_sumImage*'))
                    tifffile.imwrite(source,np.full((6,6),8,np.float32))
                else:
                    beam=Path(config['corrections']['beamhistory_path']);beam.write_text(beam.read_text().replace(',2',',3'))
                before=inventory(result_dir)
                with self.assertRaisesRegex(ContractError,'DOSE_OUTPUT_CONFLICT') as error:
                    run_batch(proposal,[sample],preset='exsitu',config=config,sections=['project','corrections'],batch_name='isolated')
                self.assertIn(sample,str(error.exception));self.assertIn(str(result_dir),str(error.exception))
                self.assertEqual(before,inventory(result_dir))
                batch=proposal/'analysis/batches/isolated'
                self.assertFalse(any((batch/name).exists() for name in ('experiment_list.txt','batch_recipe.ini','batch_status.csv')))
                self.assertIn('execution preflight blocked',(batch/'batch.log').read_text())

    def test_sentinel_free_recipe_valueerror_is_logged_before_scientific_metadata(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);proposal,_,sample,_,config=fixture(root);beam_only(config)
            session=create_session('exsitu',config);session.run('project');session.run('corrections')
            result_dir=Path(session.artifacts.require('results_dir'));before=inventory(result_dir)
            config['corrections']['tpx_time']=3
            with self.assertRaisesRegex(ValueError,'Existing corrections results use different settings') as error:
                run_batch(proposal,[sample],preset='exsitu',config=config,sections=['project','corrections'],batch_name='recipe')
            self.assertIn(sample,str(error.exception));self.assertIn(str(result_dir),str(error.exception))
            self.assertEqual(before,inventory(result_dir))
            batch=proposal/'analysis/batches/recipe'
            self.assertIn('execution preflight blocked',(batch/'batch.log').read_text())
            self.assertFalse(any((batch/name).exists() for name in ('experiment_list.txt','batch_recipe.ini','batch_status.csv')))

    def test_active_integer_dtype_fails_job_before_outputs_even_partial(self):
        for partial in (False,True):
            with self.subTest(partial=partial),tempfile.TemporaryDirectory() as temp:
                root=Path(temp);_,layout,sample,_,config=fixture(root)
                output=root/'invalid'
                with self.assertRaisesRegex(ContractError,'CORRECTION_DTYPE_INVALID'):
                    direct(layout,sample,None,config,output,reference_beam_integral_per_minute=120,
                        corrected_output_dtype=np.int16,allow_partial=partial)
                self.assertFalse(output.exists())
                prior=direct(layout,sample,None,config,root/'prior',reference_beam_integral_per_minute=120)
                before=inventory(root/'prior')
                with self.assertRaisesRegex(ContractError,'DOSE_OUTPUT_CONFLICT'):
                    direct(layout,sample,None,config,root/'prior',reference_beam_integral_per_minute=120,
                        corrected_output_dtype=np.int16,allow_partial=partial)
                self.assertEqual(before,inventory(root/'prior'))
                self.assertTrue(prior['publication_allowed'])

    def test_shared_selected_missing_bg_obeys_existing_partial_flags(self):
        import lumacam_pipeline.batch as batch
        for correction_partial,background_partial in ((False,False),(True,False),(False,True),(True,True)):
            with self.subTest(correction_partial=correction_partial,background_partial=background_partial),tempfile.TemporaryDirectory() as temp:
                root=Path(temp);proposal,layout,_,reference,config=fixture(root,refs=(8.,8.),ref_durations=(2.,2.))
                _,_,background,runs=make_markerless_proposal(root,experiment='exp003_BG',values=(2.,4.))
                for run in runs:
                    (layout/'metadata'/background/run/'acquisition.json').write_text(json.dumps({'started_at':BASE.isoformat(),'ended_at':(BASE+pd.Timedelta(seconds=2)).isoformat()}))
                config['corrections']['allow_partial']=correction_partial
                config['background']={'enabled':True,'source_mode':'shared','n_images':2,'allow_partial':background_partial}
                original=batch._source_records;deleted=[]
                def lose_selected(source,*args,**kwargs):
                    records=original(source,*args,**kwargs)
                    if not deleted and records and background in records[0]['source_path']:
                        missing=Path(records[1]['source_path']);missing.unlink();deleted.append(str(missing))
                    return records
                with patch.object(batch,'_source_records',side_effect=lose_selected):
                    if not (correction_partial and background_partial):
                        with self.assertRaises((ValueError,ContractError)) as error:
                            prepare_shared_ob_background(proposal,reference,background,config=config)
                        self.assertNotIn('DOSE_REFERENCE_SOURCE_MISSING',str(error.exception))
                        self.assertFalse((proposal/'analysis/shared_corrections/3to1000/background.tiff').exists())
                        continue
                    result=prepare_shared_ob_background(proposal,reference,background,config=config)
                meta=prepared_normalization(result.prepared_background_path,role='background')
                self.assertEqual(meta['role'],'background');self.assertEqual(meta['completeness'],'incomplete')
                self.assertEqual(meta['dose_input_frame_count'],2)
                self.assertEqual(meta['dose_input_records'][1]['payload_status'],'missing')
                self.assertIsNone(meta['dose_input_records'][1]['source_sha256'])
                self.assertEqual(meta['dose_input_records'][1]['factor_semantics'],'planned_own_dose')
                self.assertEqual(len(meta['source_inventory']['selected_sources']),2)
                self.assertEqual(len(meta['source_inventory']['failed_sources']),1)
                np.testing.assert_allclose(tifffile.imread(result.prepared_background_path),.25,rtol=1e-6,atol=1e-6)

    def test_incomplete_bg_identity_is_portable_but_binds_failure_and_bytes(self):
        from lumacam_pipeline.prepared_inputs import input_content_records
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);_,layout,sample,_,config=fixture(root,(2.,2.),(4.,4.));beam_only(config)
            config['corrections']['allow_partial']=True
            config['background']={'enabled':True,'source_mode':'first_frames','n_images':2,'allow_partial':True}
            Path(data.resolve_nci_experiment(layout/'final'/sample)['runs'][1]['image_files'][0]).write_bytes(b'corrupt selected')
            session=create_session('exsitu',config)
            for action in ('project','corrections','background'):
                out=session.run(action);self.assertEqual(out.state,SectionState.COMPLETED,out.message)
            metadata=prepared_normalization(session.artifacts.require('background_path'),role='background')
            self.assertEqual(metadata['completeness'],'incomplete')
            payload={'basis':metadata,'inputs':input_content_records([('corrected_sample',p) for p in session.artifacts.require('corrected_image_paths')]),
                'array':dose.array_identity(tifffile.imread(session.artifacts.require('background_path'))),'clip_negatives':False}
            moved=json.loads(json.dumps(payload).replace(str(root),'/relocated/dataset'))
            failure=moved['basis']['source_inventory']['failed_sources'][0]
            failure['reason']='Different human-readable filesystem exception at /relocated/dataset'
            expected=dose.scientific_execution_id(payload)
            self.assertEqual(expected,dose.scientific_execution_id(moved))
            for change in ('failed_slot','code','bytes','mask','settings'):
                altered=deepcopy(moved)
                if change=='failed_slot':altered['basis']['source_inventory']['failed_sources'][0]['source']='other_slot.tiff'
                elif change=='code':altered['basis']['source_inventory']['failed_sources'][0]['code']='OTHER_FAILURE'
                elif change=='bytes':altered['inputs'][0]['sha256']='0'*64
                elif change=='mask':altered['basis']['validity_sha256']='0'*64
                else:altered['clip_negatives']=True
                self.assertNotEqual(expected,dose.scientific_execution_id(altered),change)


if __name__=='__main__':unittest.main()
