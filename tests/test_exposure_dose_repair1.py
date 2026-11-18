"""Bounded controls for the first independent exposure-contract review.

Synthetic inputs only. Float32 image tolerances: rtol=atol=1e-6.
"""
from copy import deepcopy
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import tifffile

from lumacam_pipeline import dose_normalization as dose
from lumacam_pipeline.batch import _prepare_reference_integral, _prepare_shared_reference, run_batch
from lumacam_pipeline.legacy_backend import operando_data as data
from lumacam_pipeline.prepared_inputs import prepared_normalization
from lumacam_pipeline.presets import create_session
from lumacam_pipeline.section import SectionState
from lumacam_pipeline.time_contract import ContractError
from test_exposure_dose_normalization import fixture, direct, inventory


def beam_only(config):
    config['corrections'].update(reference_enabled=False,reference_beam_integral_per_minute=120)
    config['corrections'].pop('reference_dir',None)
    config['corrections'].pop('reference_beamhistory_path',None)
    return config


def options(config):
    return dict(beamhistory_path=config['corrections']['beamhistory_path'],scientific_policy='v3',
        reference_beam_integral_per_minute=120.,beam_max_interval_seconds=180,
        count_window_attestation='Synthetic exact counts and windows',file_filter='3to1000')


class ExposureRepair1Tests(unittest.TestCase):
    def test_direct_default_reference_history_is_real_and_array_needs_basis(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);_,layout,sample,reference,config=fixture(root)
            result=data.run_operando_pipeline(layout/'final'/sample,reference_dir=layout/'final'/reference,
                results_dir=root/'actual',reference_bin_x=1,reference_bin_y=1,**options(config))
            np.testing.assert_allclose(tifffile.imread(result['successful_outputs'][0]),.5,rtol=1e-6,atol=1e-6)
            self.assertEqual(result[dose.FIELD]['reference_scale_source'],'selected_reference_images')
            np.testing.assert_allclose([row['factor'] for row in result[dose.FIELD]['reference_frames']],[4/60,8/60])
            dest=root/'prior';dest.mkdir();(dest/'prior.tiff').write_bytes(b'preserve scientific bytes')
            before=inventory(root)
            with self.assertRaisesRegex(ContractError,'DOSE_REFERENCE_BASIS_REQUIRED'):
                data.intensity_correct_experiment(layout/'final'/sample,dest,reference_image=np.ones((6,6)),**options(config))
            self.assertEqual(before,inventory(root))
            conflict=options(config);conflict['reference_beam_integral_per_minute']=240
            with self.assertRaisesRegex(ContractError,'REFERENCE_BEAM_BASIS_CONFLICT'):
                data.run_operando_pipeline(layout/'final'/sample,reference_dir=layout/'final'/reference,
                    results_dir=dest,reference_bin_x=1,reference_bin_y=1,**conflict)
            self.assertEqual(before,inventory(root))

    def test_inactive_v3_reference_only_history_helpers_and_real_batch(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            for text in ('','legacy assertion'):
                for disabled in ('unset','false'):
                    proposal,_,sample,_,config=fixture(root/(disabled+str(bool(text))),refs=(8.,8.),ref_durations=(2.,2.))
                    config['corrections']['beamhistory_path']=''
                    config['corrections'].pop('beam_enabled',None)
                    if disabled=='false':config['corrections']['beam_enabled']=False
                    config['corrections']['normalization_compatibility']=text
                    log=root/'helper.log'
                    self.assertIsNone(_prepare_reference_integral(config,log))
                    reference=_prepare_shared_reference(proposal,config,log)
                    np.testing.assert_allclose(tifffile.imread(reference),8,rtol=1e-6,atol=1e-6)
                    meta=prepared_normalization(reference,role='reference')
                    self.assertFalse(meta['beam_correction_applied']);self.assertNotIn(dose.FIELD,meta)
                    result=run_batch(proposal,[sample],preset='exsitu',config=config,
                        sections=['project','corrections'],batch_name='inactive')
                    self.assertEqual(result.results[0].status,'completed',result.results[0].message)
                    session=create_session('exsitu',config);session.run('project')
                    out=Path(session.artifacts.require('results_dir'))/'images/corrected_frames'
                    np.testing.assert_allclose(tifffile.imread(next(out.glob('*.tiff'))),.5,rtol=1e-6,atol=1e-6)
                    self.assertNotIn(dose.FIELD,dose.image_basis(next(out.glob('*.tiff'))))

    def test_legacy_reference_beam_arithmetic_is_unchanged(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);proposal,_,_,_,config=fixture(root,refs=(8.,8.),ref_durations=(2.,2.))
            config['workflow']['scientific_policy']='legacy'
            # Legacy normalization still uses its historical nominal duration.
            _prepare_reference_integral(config,root/'legacy.log')
            path=_prepare_shared_reference(proposal,config,root/'legacy.log')
            np.testing.assert_allclose(tifffile.imread(path),8,rtol=1e-6,atol=1e-6)
            settings=json.loads((Path(path).parent/'ob_preparation.json').read_text())
            self.assertEqual(settings['reference_beamhistory_path'],config['corrections']['reference_beamhistory_path'])
            self.assertEqual(settings['reference_beam_integral_per_minute'],120)

    def test_inactive_reference_integral_preserves_declared_recipe(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);_,_,_,_,original=fixture(root)
            for declared in ('absent',None,120.):
                with self.subTest(declared=declared):
                    config=deepcopy(original)
                    config['corrections']['beamhistory_path']=''
                    config['corrections'].pop('beam_enabled',None)
                    if declared!='absent':config['corrections']['reference_beam_integral_per_minute']=declared
                    before=deepcopy(config)
                    with patch.object(data,'compute_reference_beam_integral_per_minute',side_effect=AssertionError('inactive correction must not integrate a beam')):
                        self.assertIsNone(_prepare_reference_integral(config,root/'inactive.log'))
                    self.assertEqual(config,before)

    def test_missing_selected_sample_strict_partial_bound_and_unbound(self):
        from lumacam_pipeline.beam_contract import canonical_windows
        for bound in (False,True):
            for partial in (False,True):
                with self.subTest(bound=bound,partial=partial),tempfile.TemporaryDirectory() as temporary:
                    root=Path(temporary);_,layout,sample,_,config=fixture(root,(2.,2.),(4.,4.))
                    selected=data.resolve_nci_experiment(layout/'final'/sample)
                    missing=Path(selected['runs'][1]['image_files'][0]);expected=dose.sha256(missing)
                    if bound:
                        windows=data.get_run_exposure_windows(selected['runs'][1],scientific_policy='v3')
                        rows=canonical_windows(windows)
                        Path(str(missing)+'.count_windows.json').write_text(json.dumps({
                            'schema':'lumacam-count-window-binding','schema_version':1,'source_sha256':expected,
                            'included_records':[str(row.get('file_name')) for row in windows],'excluded_records':[],
                            'included_windows':[{key:row.get(key) for key in ('file_name','start_unix_ns','end_unix_ns')} for row in rows]}))
                    missing.unlink()
                    result=data.run_operando_pipeline(selected,results_dir=root/'out',allow_partial=partial,**options(config))
                    self.assertEqual(result['status'],'incomplete');self.assertEqual(result['publication_allowed'],partial)
                    self.assertEqual(len(result['source_inventory']['selected_sources']),2)
                    self.assertEqual(len(result['source_inventory']['failed_sources']),1)
                    self.assertEqual(len(result['successful_outputs']),1)
                    row=result['dose_input_records'][1]
                    self.assertIsNone(row['source_sha256']);self.assertEqual(row['payload_status'],'missing')
                    self.assertEqual(row['factor_semantics'],'planned_own_dose')
                    self.assertFalse(row['count_window_identity']['independently_verified'])
                    self.assertEqual(row['expected_source_sha256'],expected if bound else None)
                    np.testing.assert_allclose(tifffile.imread(result['successful_outputs'][0]),120,rtol=1e-6,atol=1e-6)
                    self.assertEqual(dose.image_basis(result['successful_outputs'][0])[dose.FIELD]['target_dose'],120)
                    # Missing source identity remains explicitly incomplete on portable validation.
                    metadata={**result,'role':'background','quantity_kind':'normalized_counts','unit':dose.UNIT,
                        'beam_correction_applied':True,'completeness':'incomplete'}
                    dose.validate_metadata(metadata,verified=True)

    def test_missing_selected_reference_is_actionable_and_preserves_prior(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);_,layout,_,reference,config=fixture(root)
            selected=data.resolve_nci_experiment(layout/'final'/reference)
            Path(selected['runs'][1]['image_files'][0]).unlink();before=inventory(root)
            with self.assertRaisesRegex(ContractError,'DOSE_REFERENCE_SOURCE_MISSING'):
                data.load_reference_image_series(selected,allow_partial=True,**options(config))
            self.assertEqual(before,inventory(root))

    def test_missing_selected_sample_partial_publication_reopens_incomplete(self):
        from lumacam_pipeline.handover import load_processed_images
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);_,layout,sample,_,config=fixture(root,(2.,2.),(4.,4.));beam_only(config)
            config['corrections']['allow_partial']=True;config['images']={'allow_partial':True}
            session=create_session('exsitu',config);session.run('project')
            selected=data.resolve_nci_experiment(layout/'final'/sample)
            Path(selected['runs'][1]['image_files'][0]).unlink()
            with patch('lumacam_pipeline.inspection.processing_layout',return_value=selected):
                outcome=session.run('corrections');self.assertEqual(outcome.state,SectionState.COMPLETED,outcome.message)
                outcome=session.run('images');self.assertEqual(outcome.state,SectionState.COMPLETED,outcome.message)
            loaded=load_processed_images(session.artifacts.require('results_dir'),scientific_policy='v3')
            self.assertEqual(loaded['status'],'incomplete')
            missing=loaded['normalization_basis']['dose_input_records'][1]
            self.assertEqual(missing['payload_status'],'missing');self.assertIsNone(missing['source_sha256'])
            np.testing.assert_allclose(loaded['images'][0],120,rtol=1e-6,atol=1e-6)

    def test_root_and_nested_reference_symlinks_keep_successful_weights(self):
        from lumacam_pipeline.batch import prepare_shared_ob_background
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);proposal,layout,sample,reference,config=fixture(root)
            alias=root/'alias';alias.symlink_to(layout/'final'/reference,target_is_directory=True)
            backing=root/'backing';backing.mkdir()
            for path in (layout/'final'/reference/'3to1000').glob('*.tiff'):
                target=backing/path.name;path.rename(target);path.symlink_to(target)
            config['corrections']['reference_dir']=str(alias)
            result=data.run_operando_pipeline(layout/'final'/sample,reference_dir=alias,results_dir=root/'direct',
                reference_bin_x=1,reference_bin_y=1,**options(config))
            np.testing.assert_allclose(tifffile.imread(result['successful_outputs'][0]),.5,rtol=1e-6,atol=1e-6)
            self.assertEqual([row['weight'] for row in result[dose.FIELD]['reference_weights']],[.5,.5])
            self.assertTrue(all(Path(row['source_path']).parent==backing for row in result[dose.FIELD]['reference_frames']))
            shared=prepare_shared_ob_background(proposal,reference,config=config,prepare_background=False)
            meta=prepared_normalization(shared.prepared_reference_path,role='reference')
            self.assertEqual([row['weight'] for row in meta['reference_weights']],[.5,.5])
            np.testing.assert_allclose(tifffile.imread(shared.prepared_reference_path),240,rtol=1e-6,atol=1e-6)

    def test_missing_active_reference_factor_never_defaults_to_one(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);_,layout,_,reference,config=fixture(root)
            mapped,rows,_=data._correction_plan(layout/'final'/reference,**options(config))
            before=inventory(root)
            with patch.object(data,'_correction_plan',return_value=(mapped,rows[:1],True)):
                with self.assertRaisesRegex(ContractError,'DOSE_REFERENCE_FACTOR_MISSING'):
                    data.load_reference_image_series(layout/'final'/reference,**options(config))
            self.assertEqual(before,inventory(root))

    def test_overflow_is_job_failure_even_partial_and_prior_artifacts_survive(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);_,layout,sample,_,config=fixture(root,(2.,2.),(4.,1e38))
            for partial in (False,True):
                output=root/str(partial)
                with self.assertRaisesRegex(ContractError,'CORRECTION_DTYPE_RANGE'):
                    direct(layout,sample,None,config,output,reference_beam_integral_per_minute=120,
                        allow_partial=partial,compute_dtype=np.float64)
                self.assertFalse((output/'dose_execution.json').exists())
                self.assertFalse((output/'processing/processed_dataset.json').exists())
            dst=root/'prior.tiff';tifffile.imwrite(dst,np.full((6,6),123,np.float32))
            Path(str(dst)+'.validity.npz').write_bytes(b'prior support')
            before=inventory(root)
            source=Path(data.resolve_nci_experiment(layout/'final'/sample)['runs'][1]['image_files'][0])
            with self.assertRaisesRegex(ContractError,'CORRECTION_DTYPE_RANGE'):
                data.correct_and_save_tiff(source,dst,correction_factor=2/60,acquisition_time=None,scientific_policy='v3',compute_dtype=np.float64,
                    normalization_basis={dose.FIELD:dose.basis(120),'quantity_kind':'normalized_counts','unit':dose.UNIT})
            self.assertEqual(before,inventory(root))

    def test_background_same_recipe_and_absent_recipe_preserve_all_prior_bytes(self):
        from lumacam_pipeline.sections.corrections import _v3_background
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);_,_,_,_,config=fixture(root,(2.,2.),(4.,8.));beam_only(config)
            config['background']={'enabled':True,'source_mode':'first_frames','n_images':1,'clip_negatives':False}
            session=create_session('exsitu',config)
            for action in ('project','corrections','background'):
                self.assertEqual(session.run(action).state,SectionState.COMPLETED)
            result=Path(session.artifacts.require('results_dir'))
            before=inventory(result);session.configure('background',n_images=2)
            outcome=session.run('background');self.assertEqual(outcome.state,SectionState.FAILED)
            self.assertEqual(before,inventory(result))
            # New session retains the exact recipe; changed input bypasses a settings-only gate.
            session=create_session('exsitu',config);session.run('project')
            # Reuse original executed artifacts without changing the saved recipe.
            original=create_session('exsitu',config);original.run('project')
            # Read existing correction result through a fresh unchanged execution.
            self.assertEqual(original.run('corrections').state,SectionState.COMPLETED)
            source=Path(original.artifacts.require('corrected_image_paths')[0]);basis=dose.image_basis(source)
            tifffile.imwrite(source,tifffile.imread(source)*2,description=json.dumps({'normalization_basis':basis}))
            before=inventory(result)
            outcome=original.run('background');self.assertEqual(outcome.state,SectionState.FAILED)
            self.assertIn('DOSE_OUTPUT_CONFLICT',outcome.message);self.assertEqual(before,inventory(result))
            # Direct helper has no check_recipe wrapper; the same protection is required.
            with self.assertRaisesRegex(ContractError,'DOSE_OUTPUT_CONFLICT'):
                _v3_background(original,original.section_config('background'))
            self.assertEqual(before,inventory(result))

    def test_average_collection_conflict_preserves_preexisting_average(self):
        from lumacam_pipeline.sections.images import AveragingSection
        from lumacam_pipeline.average_collection import collection_path
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);_,_,_,_,config=fixture(root);beam_only(config)
            session=create_session('exsitu',config)
            for action in ('project','corrections','images','average'):
                self.assertEqual(session.run(action).state,SectionState.COMPLETED)
            avg=Path(session.artifacts.require('average_image_path'));saved=avg.read_bytes()
            dataset=session.artifacts.require('dataset')
            from lumacam_pipeline.proposal_paths import analysis_root_for_proposal
            collection=collection_path(analysis_root_for_proposal(dataset.proposal_root),'other','3to1000','').parent
            collection.mkdir(parents=True,exist_ok=True)
            tifffile.imwrite(collection/'old-unidentified.tiff',np.ones((6,6),np.float32))
            before=inventory(root)
            settings=dict(session.section_config('average'),collect_in_proposal=True)
            with self.assertRaisesRegex(ContractError,'DOSE_AGGREGATION_MISMATCH'):
                AveragingSection().run(session,settings)
            self.assertEqual(saved,avg.read_bytes());self.assertEqual(before,inventory(root))

    def test_batch_exact_execution_gate_before_new_recipe_status_and_same_resume(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);proposal,layout,sample,_,config=fixture(root);beam_only(config)
            args=dict(preset='exsitu',config=config,sections=['project','corrections'])
            first=run_batch(proposal,[sample],batch_name='first',**args)
            self.assertEqual(first.results[0].status,'completed',first.results[0].message)
            self.assertEqual(run_batch(proposal,[sample],batch_name='first',**args).results[0].status,'skipped')
            source=next((layout/'final'/sample/'3to1000').glob('*00000_sumImage*'))
            tifffile.imwrite(source,np.full((6,6),8,np.float32))
            before={k:v for k,v in inventory(proposal).items() if not k.endswith('.log')}
            with self.assertRaisesRegex(ContractError,'DOSE_OUTPUT_CONFLICT'):
                run_batch(proposal,[sample],batch_name='different_batch',**args)
            self.assertEqual(before,{k:v for k,v in inventory(proposal).items() if not k.endswith('.log')})

    def test_strict_failed_directory_is_not_completed_or_reused(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);proposal,layout,sample,_,config=fixture(root,(2.,2.),(4.,4.));beam_only(config)
            source=Path(data.resolve_nci_experiment(layout/'final'/sample)['runs'][1]['image_files'][0])
            config['corrections']['allow_partial']=False
            original=source.read_bytes()
            source.write_bytes(b'corrupt but selected')
            session=create_session('exsitu',config);session.run('project')
            result=direct(layout,sample,None,config,Path(session.artifacts.require('results_dir')),
                reference_beam_integral_per_minute=120,allow_partial=False)
            self.assertFalse(result['publication_allowed']);self.assertEqual(result['status'],'incomplete')
            self.assertFalse((Path(result['results_dir'])/'dose_execution.json').exists())
            source.write_bytes(original)
            before={k:v for k,v in inventory(proposal).items() if not k.endswith('.log')}
            with self.assertRaisesRegex(ContractError,'DOSE_OUTPUT_CONFLICT'):
                run_batch(proposal,[sample],preset='exsitu',config=config,sections=['project','corrections'],batch_name='retry')
            self.assertEqual(before,{k:v for k,v in inventory(proposal).items() if not k.endswith('.log')})

    def test_new_batch_name_cannot_bypass_later_background_recipe_identity(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);proposal,_,sample,_,config=fixture(root,(2.,2.),(4.,8.));beam_only(config)
            config['background']={'enabled':True,'source_mode':'first_frames','n_images':1,'clip_negatives':False}
            args=dict(preset='exsitu',sections=['project','corrections','background'])
            first=run_batch(proposal,[sample],config=config,batch_name='original',**args)
            self.assertEqual(first.results[0].status,'completed',first.results[0].message)
            # Correction bytes/settings are identical; only the later BG selection changes.
            config['background']['n_images']=2
            before={k:v for k,v in inventory(proposal).items() if not k.endswith('.log')}
            with self.assertRaisesRegex(ContractError,'DOSE_OUTPUT_CONFLICT'):
                run_batch(proposal,[sample],config=config,batch_name='new_name',**args)
            self.assertEqual(before,{k:v for k,v in inventory(proposal).items() if not k.endswith('.log')})

    def test_completed_execution_identity_survives_storage_move(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);proposal,layout,sample,_,config=fixture(root/'source');beam_only(config)
            result=direct(layout,sample,None,config,proposal/'finished',reference_beam_integral_per_minute=120)
            moved=root/'moved';shutil.copytree(proposal,moved)
            moved_layout=moved/layout.relative_to(proposal)
            # Beam file stays the same; source storage root changes, bytes/windows do not.
            plan=data.run_operando_pipeline(moved_layout/'final'/sample,results_dir=moved/'finished',plan_only=True,
                reference_bin_x=1,reference_bin_y=1,**options(config))
            receipt=json.loads((moved/'finished/dose_execution.json').read_text())
            self.assertEqual(plan['execution_id'],receipt['execution_id'])
            before=inventory(moved)
            self.assertTrue(plan['read_only']);self.assertEqual(before,inventory(moved))

    def test_verified_relocated_batch_completion_still_skips(self):
        from lumacam_pipeline.config import load_config,save_config
        from lumacam_pipeline.result_layout import snapshot_path
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);proposal,_,sample,_,config=fixture(root/'original');beam_only(config)
            first=run_batch(proposal,[sample],preset='exsitu',config=config,sections=['project','corrections'],batch_name='same')
            self.assertEqual(first.results[0].status,'completed')
            moved=root/'relocated';shutil.copytree(proposal,moved)
            result_dir=moved/first.results[0].results_dir.relative_to(proposal)
            snapshot=snapshot_path(result_dir);preset,saved=load_config(snapshot)
            saved['project']['data_path']=str(moved);save_config(snapshot,preset,saved)
            sentinel=result_dir/'processing/batch_same.json';record=json.loads(sentinel.read_text())
            record['relocated_config_snapshot']=str(snapshot)
            sentinel.write_text(json.dumps(record))
            result=run_batch(moved,[sample],preset='exsitu',config=config,
                sections=['project','corrections'],batch_name='same')
            self.assertEqual(result.results[0].status,'skipped',result.results[0].message)

    def test_timing_summary_exposes_envelope_estimated_and_mixed_without_rejection(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);_,_,_,_,config=fixture(root)
            session=create_session('exsitu',config);session.run('project')
            result=session.run('corrections');self.assertEqual(result.state,SectionState.COMPLETED)
            summary=session.artifacts.require('normalization_basis')['timing_summary']
            self.assertTrue(summary['has_run_envelope']);self.assertIn('run_envelope',result.message)
            classes=dose.timing_summary([{'timing_classes':['measured']},{'timing_classes':['estimated']}],scope='test')
            self.assertTrue(classes['mixed_classes']);self.assertTrue(classes['has_estimated'])
            self.assertFalse(dose.timing_summary([{'timing_classes':['measured']}],scope='test')['has_estimated'])


if __name__=='__main__':unittest.main()
