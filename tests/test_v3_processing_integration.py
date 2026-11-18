"""Read-only correction inputs and exact source publication contracts."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import tifffile

from lumacam_pipeline.presets import create_session
from lumacam_pipeline.prepared_inputs import (prepared_normalization, write_prepared_normalization,
    validate_processing_correction_inputs)
from lumacam_pipeline.section import SectionState
from lumacam_pipeline.inspection import discover_for_config
from lumacam_pipeline.time_contract import ContractError
from lumacam_pipeline.batch import prepare_shared_ob_background, run_batch
from test_lumacam_pipeline import make_markerless_proposal


def make_session(root, values=(0,10,100), extra=None):
    source=root/'source';source.mkdir()
    for index,value in enumerate(values):
        tifffile.imwrite(source/f'{index}.tiff',np.full((2,2),value,np.float32))
    config={'workflow':{'role':'processing','scientific_policy':'v3'},
            'project':{'data_path':str(source),'variant':'default','result_root':str(root/'results')},
            'corrections':{'file_filter':'','quantity_kind':'reconstructed_counts'},
            'background':{'enabled':False},'reports':{'enabled':False}}
    for section,settings in (extra or {}).items():config.setdefault(section,{}).update(settings)
    session=create_session('exsitu',config)
    outcome=session.run('project')
    if outcome.state!=SectionState.COMPLETED:raise AssertionError(outcome.message)
    return session,source

class V3ProcessingIntegrationTests(unittest.TestCase):
    def test_prepared_bg_binds_effective_reference_clipping_and_accepts_unchanged_operation(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);reference=root/'reference.tiff'
            tifffile.imwrite(reference,np.array([[1,10],[1,10]],np.float32))
            write_prepared_normalization(reference,{'role':'reference','quantity_kind':'reconstructed_counts','nominal_effective_exposure_s':4})
            settings={'beam_enabled':False,'nominal_exposure_seconds':4,'reference_input_mode':'prepared',
                'prepared_reference_path':str(reference),'clip_reference':True,
                'reference_clip_roi':{'x0':1,'y0':0,'r0':1},'reference_clip_percentile':100}
            bgroot=root/'bg';bgroot.mkdir()
            bg,_=make_session(bgroot,values=(2,),extra={'corrections':settings})
            result=bg.run('corrections');self.assertEqual(result.state,SectionState.COMPLETED,result.message)
            background=bg.artifacts.require('corrected_image_paths')[0]
            np.testing.assert_allclose(tifffile.imread(background),.2,rtol=0,atol=1e-7)
            self.assertTrue(bg.artifacts.require('normalization_basis')['reference_clipping']['enabled'])
            self.assertEqual(bg.artifacts.require('normalization_basis')['reference_clipping']['percentile'],100)
            write_prepared_normalization(background,{**bg.artifacts.require('normalization_basis'),
                'role':'background','quantity_kind':'reference_ratio','source_inventory':bg.artifacts.require('source_inventory')})
            aroot=root/'same';aroot.mkdir()
            same,_=make_session(aroot,values=(10,),extra={'corrections':settings,
                'background':{'enabled':True,'source_mode':'shared','background_path':str(background)}})
            self.assertEqual(same.run('corrections').state,SectionState.COMPLETED)
            result=same.run('background');self.assertEqual(result.state,SectionState.COMPLETED,result.message)
            np.testing.assert_allclose(tifffile.imread(same.artifacts.require('analysis_image_paths')[0]),.8,rtol=0,atol=1e-7)
            broot=root/'different';broot.mkdir()
            changed,_=make_session(broot,values=(10,),extra={'corrections':{**settings,'reference_clip_percentile':0},
                'background':{'enabled':True,'source_mode':'shared','background_path':str(background)}})
            with self.assertRaisesRegex(ContractError,'NORMALIZATION_IDENTITY_MISMATCH'):
                validate_processing_correction_inputs(changed.config,changed.artifacts.require('dataset'),changed.artifacts.require('source_products'))
            # An attestation for unknown legacy provenance cannot override a known different operation.
            changed.configure('corrections',normalization_compatibility='Legacy inputs share a basis')
            result=changed.run('corrections')
            self.assertEqual(result.state,SectionState.FAILED)
            self.assertIn('NORMALIZATION_IDENTITY_MISMATCH',result.message)
            self.assertFalse(changed.artifacts.has('corrected_image_paths'))

    def test_inactive_reference_clipping_settings_do_not_change_effective_basis(self):
        from lumacam_pipeline.prepared_inputs import reference_clipping_contract,effective_prepared_reference_identity
        a=reference_clipping_contract({'clip_reference':False,'reference_clip_roi':{'x0':1,'y0':2,'r0':3},'reference_clip_percentile':100})
        b=reference_clipping_contract({'clip_reference':False,'reference_clip_roi':{'x0':7,'y0':8,'r0':9},'reference_clip_percentile':0})
        self.assertEqual(a,b)
        reference={'reference_identity':'unchanged-base','image_sha256':'image','validity_sha256':'mask'}
        self.assertEqual(effective_prepared_reference_identity(reference,a),effective_prepared_reference_identity(reference,b))

    def test_shared_bg_cache_reuses_same_clipping_and_blocks_changed_operation(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);proposal,_,ob,_=make_markerless_proposal(root,experiment='exp001_OB',values=(20,20))
            _,_,bg,_=make_markerless_proposal(root,experiment='exp002_BG',values=(2,))
            config={'workflow':{'role':'processing','scientific_policy':'v3'},'project':{'variant':'3to1000'},
                'corrections':{'beam_enabled':False,'reference_bin_x':1,'reference_bin_y':1,'clip_reference':True,
                    'reference_clip_roi':{'x0':3,'y0':3,'r0':1},'reference_clip_percentile':100},
                'background':{'enabled':True,'source_mode':'shared','n_images':1},'reports':{'enabled':False}}
            prepared=prepare_shared_ob_background(proposal,ob,bg,config=config)
            np.testing.assert_allclose(tifffile.imread(prepared.prepared_background_path),.1,rtol=0,atol=1e-7)
            repeated=prepare_shared_ob_background(proposal,ob,bg,config=config)
            self.assertTrue(repeated.reused_background_cache)
            config['corrections']['reference_clip_percentile']=0
            with self.assertRaisesRegex(ValueError,'new Preparation name'):
                prepare_shared_ob_background(proposal,ob,bg,config=config)

    def test_migrated_python_shared_preparation_preserves_invalid_zero_denominator(self):
        from lumacam_pipeline.config import migrate_config,load_config
        from lumacam_pipeline.prepared_inputs import is_v3
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);proposal,layout,ob,runs=make_markerless_proposal(root,experiment='exp001_OB',values=(8,8))
            for run in runs:
                path=layout/'final'/ob/'3to1000'/f'{run}_sumImage_3to1000.tiff'
                image=tifffile.imread(path);image[0,0]=0;tifffile.imwrite(path,image)
            ini=root/'legacy.ini';ini.write_text('[pipeline]\npreset=exsitu\n[synchronization]\ntolerance_seconds=30\n')
            migrate_config(ini)
            config=load_config(ini)[1]
            self.assertTrue(is_v3(config))
            config.setdefault('project',{}).update(data_path=str(proposal),variant='3to1000')
            config.setdefault('corrections',{}).update(beam_enabled=False,reference_bin_x=1,reference_bin_y=1)
            result=prepare_shared_ob_background(proposal,ob,config=config,prepare_background=False)
            image=tifffile.imread(result.prepared_reference_path)
            self.assertTrue(np.isnan(image[0,0]));self.assertTrue(np.isfinite(image[1:,1:]).all())
            with np.load(str(result.prepared_reference_path)+'.validity.npz',allow_pickle=False) as masks:
                self.assertFalse(masks['valid'][0,0]);self.assertFalse(masks['imputed'][0,0])

    def test_shared_disabled_beam_ignores_histories_and_persists_reference_support(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);proposal,layout,ob,runs=make_markerless_proposal(root,experiment='exp001_OB',values=(8,8))
            for index,run in enumerate(runs):
                path=layout/'final'/ob/'3to1000'/f'{run}_sumImage_3to1000.tiff'
                image=tifffile.imread(path);image[0,0]=4*index;image[0,1]=0;tifffile.imwrite(path,image)
                states={'valid':np.ones((6,6),bool),'imputed':np.zeros((6,6),bool),'masked_out':np.zeros((6,6),bool)}
                if index==0:states['valid'][1,1]=False
                np.savez_compressed(str(path)+'.validity.npz',**states)
            config={'workflow':{'role':'processing','scientific_policy':'v3'},'project':{'variant':'3to1000'},
                'corrections':{'beam_enabled':False,'beamhistory_path':str(root/'absent.csv'),
                    'reference_beamhistory_path':str(root/'also-absent.csv'),'reference_bin_x':2,'reference_bin_y':2},
                'reports':{'enabled':False}}
            result=prepare_shared_ob_background(proposal,ob,config=config,prepare_background=False)
            metadata=prepared_normalization(result.prepared_reference_path,role='reference')
            self.assertEqual(metadata['quantity_kind'],'reconstructed_counts')
            self.assertFalse(metadata['beam_correction_applied']);self.assertIsNone(metadata['reference_beam_integral_per_minute'])
            self.assertEqual(metadata['preparation']['temporal_contributor_counts'][0][:2],[2,2])
            self.assertEqual(metadata['preparation']['temporal_contributor_counts'][1][1],1)
            image=tifffile.imread(result.prepared_reference_path)
            self.assertTrue(np.isfinite(image[0,0]));self.assertTrue(np.isnan(image[0,1]));self.assertTrue(np.isnan(image[1,1]))
            # Changed raw validity cannot silently reuse an already prepared cache.
            first=layout/'final'/ob/'3to1000'/f'{runs[0]}_sumImage_3to1000.tiff'
            states['valid'][:]=True;np.savez_compressed(str(first)+'.validity.npz',**states)
            config['corrections'].update(reference_input_mode='source',reference_dir=str(layout/'final'/ob),prepared_reference_path='')
            with self.assertRaisesRegex(ValueError,'new Preparation name'):
                prepare_shared_ob_background(proposal,ob,config=config,prepare_background=False)

    def test_direct_backend_disabled_beam_does_not_read_reference_history(self):
        from lumacam_pipeline.legacy_backend import operando_data
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);proposal,layout,ob,_=make_markerless_proposal(root,experiment='exp001_OB',values=(20,20))
            _,_,sample,_=make_markerless_proposal(root,experiment='exp002_sample',values=(10,))
            result=operando_data.run_operando_pipeline(layout/'final'/sample,reference_dir=layout/'final'/ob,
                reference_beamhistory_path=root/'absent.csv',reference_beam_integral_per_minute=90,
                reference_bin_x=1,reference_bin_y=1,file_filter='3to1000',scientific_policy='v3',
                results_dir=root/'direct_results')
            np.testing.assert_equal(tifffile.imread(result['successful_outputs'][0]),.5)
            self.assertIsNone(result['reference_beam_integral_per_minute'])

    def test_disabled_beam_uses_identity_for_raw_reference_and_sample(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            proposal,layout,ob,_=make_markerless_proposal(root,experiment='exp001_OB',values=(20,20))
            _,_,sample,_=make_markerless_proposal(root,experiment='exp002_sample',values=(10,))
            beam=root/'beam.csv';beam.write_text('2026-08-20T12:00:00Z,1\n2026-08-20T12:01:00Z,2\n2026-08-20T12:01:30Z,99\n')
            config={'workflow':{'role':'processing','scientific_policy':'v3'},
                'project':{'data_path':str(proposal),'experiment':sample,'variant':'3to1000'},
                'corrections':{'beam_enabled':False,'beamhistory_path':str(beam),'reference_beamhistory_path':str(beam),
                    'reference_dir':str(layout/'final'/ob),'reference_bin_x':1,'reference_bin_y':1},
                'timing':{'beam_max_interval_seconds':60,'count_window_attestation':'Synthetic exact counts/windows declaration'},
                'reports':{'enabled':False}}
            session=create_session('exsitu',config);self.assertEqual(session.run('project').state,SectionState.COMPLETED)
            result=session.run('corrections');self.assertEqual(result.state,SectionState.COMPLETED,result.message)
            np.testing.assert_equal(tifffile.imread(session.artifacts.require('corrected_image_paths')[0]),.5)
            self.assertIsNone(session.artifacts.require('normalization_basis')['reference_beam_integral_per_minute'])
            self.assertFalse(session.artifacts.require('normalization_basis')['beam_correction_applied'])
            # Disabled means stale paths need neither readable bytes nor beam declarations.
            session.config['corrections']['reference_beamhistory_path']=str(root/'missing-beam.csv')
            session.config['timing']={}
            dataset=session.artifacts.require('dataset')
            evidence=validate_processing_correction_inputs(session.config,dataset,session.artifacts.require('source_products'))
            self.assertNotIn('beam_metrics',evidence['reference_records'][0])

    def test_disabled_beam_rejects_normalized_prepared_reference_without_basis_declaration(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);session,_=make_session(root,values=(10,),extra={'corrections':{'beam_enabled':False,'nominal_exposure_seconds':4}})
            reference=root/'reference.tiff';tifffile.imwrite(reference,np.full((2,2),20,np.float32))
            write_prepared_normalization(reference,{'role':'reference','quantity_kind':'normalized_counts',
                'nominal_effective_exposure_s':4,'reference_beam_integral_per_minute':90})
            session.configure('corrections',reference_input_mode='prepared',prepared_reference_path=str(reference))
            dataset=session.artifacts.require('dataset')
            with self.assertRaisesRegex(ContractError,'REFERENCE_BEAM_BASIS_CONFLICT'):
                validate_processing_correction_inputs(session.config,dataset,session.artifacts.require('source_products'))
            from lumacam_pipeline.legacy_backend import operando_data
            with self.assertRaisesRegex(ContractError,'REFERENCE_BEAM_BASIS_CONFLICT'):
                operando_data.run_operando_pipeline(session.artifacts.require('dataset').input_path,
                    processed_reference_path=reference,scientific_policy='v3',nominal_exposure_seconds=4,
                    results_dir=root/'direct_blocked')
            self.assertFalse((root/'direct_blocked').exists())
            session.configure('corrections',normalization_compatibility='Synthetic sample counts and prepared reference already share the declared normalized basis')
            result=session.run('corrections');self.assertEqual(result.state,SectionState.COMPLETED,result.message)
            np.testing.assert_equal(tifffile.imread(session.artifacts.require('corrected_image_paths')[0]),.5)

    def test_disabled_beam_rejects_shared_background_from_a_beam_normalized_basis(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);session,_=make_session(root,values=(10,),extra={'corrections':{'beam_enabled':False,'nominal_exposure_seconds':4}})
            background=root/'background.tiff';tifffile.imwrite(background,np.ones((2,2),np.float32))
            write_prepared_normalization(background,{'role':'background','quantity_kind':'reconstructed_counts',
                'nominal_effective_exposure_s':4,'reference_beam_integral_per_minute':90})
            session.configure('background',enabled=True,source_mode='shared',background_path=str(background))
            with self.assertRaisesRegex(ContractError,'REFERENCE_BEAM_BASIS_CONFLICT'):
                validate_processing_correction_inputs(session.config,session.artifacts.require('dataset'),session.artifacts.require('source_products'))

    def test_clip_reference_marks_changed_valid_pixels_imputed_only(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);session,_=make_session(root,values=(10,),extra={'corrections':{'beam_enabled':False,'nominal_exposure_seconds':4}})
            reference=root/'reference.tiff';tifffile.imwrite(reference,np.array([[0,10],[1,10]],np.float32))
            write_prepared_normalization(reference,{'role':'reference','quantity_kind':'reconstructed_counts','nominal_effective_exposure_s':4})
            session.configure('corrections',reference_input_mode='prepared',prepared_reference_path=str(reference),
                clip_reference=True,reference_clip_roi={'x0':1,'y0':0,'r0':1},reference_clip_percentile=100)
            result=session.run('corrections');self.assertEqual(result.state,SectionState.COMPLETED,result.message)
            states=session.artifacts.require('image_pixel_states')[0]
            np.testing.assert_equal(states['invalid'],[[True,False],[False,False]])
            np.testing.assert_equal(states['imputed'],[[False,False],[True,False]])
            metadata=json.loads((session.artifacts.require('results_dir')/'processing/processing_metadata.json').read_text())
            self.assertEqual(metadata['sections']['obint_correction']['extra']['reference_preparation']['clip_reference_changed_pixels'],1)

    def test_prepared_validity_bytes_are_part_of_normalization_identity(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'reference.tiff';tifffile.imwrite(path,np.ones((2,2),np.float32))
            masks={'valid':np.ones((2,2),bool),'imputed':np.zeros((2,2),bool),'masked_out':np.zeros((2,2),bool)}
            np.savez_compressed(str(path)+'.validity.npz',**masks)
            write_prepared_normalization(path,{'role':'reference','quantity_kind':'reconstructed_counts','nominal_effective_exposure_s':4})
            self.assertEqual(prepared_normalization(path,role='reference')['status'],'verified')
            masks['imputed'][0,0]=True
            np.savez_compressed(str(path)+'.validity.npz',**masks)
            with self.assertRaisesRegex(ContractError,'PREPARED_NORMALIZATION_INVALID'):
                prepared_normalization(path,role='reference')

    def test_legacy_prepared_bg_is_rejected_with_raw_ob_beam_basis(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            proposal,layout,ob,_=make_markerless_proposal(root,experiment='exp001_OB',values=(2,2))
            _,_,sample,_=make_markerless_proposal(root,experiment='exp002_sample',values=(4,4))
            beam=root/'beam.csv';beam.write_text('2026-08-20T12:00:00Z,1\n2026-08-20T12:03:00Z,1\n')
            bg=root/'bg.tiff';tifffile.imwrite(bg,np.ones((6,6),np.float32))
            write_prepared_normalization(bg,{'role':'background','quantity_kind':'reference_ratio',
                'nominal_effective_exposure_s':30,'reference_beam_integral_per_minute':120,'reference_identity':'different'})
            config={'workflow':{'role':'processing','scientific_policy':'v3'},
                'project':{'data_path':str(proposal),'experiment':sample,'variant':'3to1000'},
                'corrections':{'reference_dir':str(layout/'final'/ob),'reference_bin_x':1,'reference_bin_y':1,
                    'beamhistory_path':str(beam),'reference_beamhistory_path':str(beam)},
                'background':{'enabled':True,'source_mode':'shared','background_path':str(bg)},
                'timing':{'beam_max_interval_seconds':180,'count_window_attestation':'Synthetic exact counts/windows declaration'}}
            dataset=discover_for_config(config)
            with self.assertRaisesRegex(ContractError,'DOSE_CONTRACT_REQUIRED'):
                validate_processing_correction_inputs(config,dataset,dataset.image_products(include_aggregates=False))

    def test_failed_first_baseline_is_not_replaced_by_later_or_stale_output(self):
        with tempfile.TemporaryDirectory() as temp:
            session,source=make_session(Path(temp),extra={'corrections':{'allow_partial':True},
                'background':{'enabled':True,'allow_partial':True,'n_images':2,'clip_negatives':False}})
            (source/'0.tiff').write_bytes(b'unreadable')
            output=session.artifacts.require('results_dir')/'processing/intermediate/beam_ob_corrected'
            output.mkdir(parents=True)
            tifffile.imwrite(output/'0_obint_corrected.tiff',np.full((2,2),1000,np.float32))
            self.assertEqual(session.run('corrections').state,SectionState.COMPLETED)
            outcome=session.run('background')
            self.assertEqual(outcome.state,SectionState.COMPLETED,outcome.message)
            np.testing.assert_equal(tifffile.imread(session.artifacts.require('background_path')),10)
            self.assertEqual([float(tifffile.imread(path)[0,0]) for path in session.artifacts.require('analysis_image_paths')],[0,90])
            self.assertEqual(session.artifacts.require('source_inventory')['status'],'incomplete')

    def test_shared_preparation_preserves_zero_and_reference_identity(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            proposal,_,ob,_=make_markerless_proposal(root,experiment='exp001_OB',values=(2,2))
            _,_,bg,_=make_markerless_proposal(root,experiment='exp002_BG',values=(0,2,20))
            config={'workflow':{'role':'processing','scientific_policy':'v3'},
                'project':{'data_path':str(proposal),'variant':'3to1000'},
                'corrections':{'reference_bin_x':1,'reference_bin_y':1,'nominal_exposure_seconds':4},
                'background':{'enabled':True,'source_mode':'shared','n_images':2},'reports':{'enabled':False}}
            result=prepare_shared_ob_background(proposal,ob,bg,config=config)
            reference=prepared_normalization(result.prepared_reference_path,role='reference')
            background=prepared_normalization(result.prepared_background_path,role='background')
            self.assertEqual(background['reference_identity'],reference['reference_identity'])
            np.testing.assert_equal(tifffile.imread(result.prepared_background_path),.5)
            self.assertEqual(len(background['source_inventory']['selected_sources']),2)

    def test_batch_partial_status_does_not_resume_as_completed(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            proposal,layout,experiment,runs=make_markerless_proposal(root,values=(1,2,3))
            chosen=layout/'final'/experiment/'3to1000'/f'{runs[1]}_sumImage_3to1000.tiff'
            chosen.write_bytes(b'unreadable')
            reference=root/'reference.tiff';tifffile.imwrite(reference,np.ones((6,6),np.float32))
            write_prepared_normalization(reference,{'role':'reference','quantity_kind':'reconstructed_counts','nominal_effective_exposure_s':30})
            config={'workflow':{'role':'processing','scientific_policy':'v3'},
                'project':{'data_path':str(proposal),'variant':'3to1000'},
                'corrections':{'allow_partial':True,'reference_input_mode':'prepared','prepared_reference_path':str(reference)},
                'reports':{'enabled':False}}
            result=run_batch(proposal,[experiment],preset='exsitu',config=config,sections=('corrections',),batch_name='partial')
            self.assertEqual(result.results[0].status,'incomplete',result.results[0].message)
            repeated=run_batch(proposal,[experiment],preset='exsitu',config=config,sections=('corrections',),batch_name='partial')
            self.assertEqual(repeated.results[0].status,'incomplete',repeated.results[0].message)

    def test_reference_ratio_does_not_gain_physical_calibration(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);session,_=make_session(root,values=(10,),extra={'corrections':{'nominal_exposure_seconds':4}})
            reference=root/'reference.tiff';tifffile.imwrite(reference,np.array([[2,0],[2,2]],np.float32))
            write_prepared_normalization(reference,{'role':'reference','quantity_kind':'reconstructed_counts','nominal_effective_exposure_s':4})
            session.configure('corrections',reference_input_mode='prepared',prepared_reference_path=str(reference),
                reference_thickness_um=5,quantity_kind='unknown')
            result=session.run('corrections')
            self.assertEqual(result.state,SectionState.COMPLETED,result.message)
            self.assertEqual(session.artifacts.require('image_quantity')['kind'],'reference_ratio')
            self.assertFalse(session.artifacts.require('nci_calibrated'))
            np.testing.assert_equal(tifffile.imread(session.artifacts.require('corrected_image_paths')[0]),[[5,np.nan],[5,5]])

    def test_strict_nine_of_ten_and_stale_output_never_fills_inventory(self):
        with tempfile.TemporaryDirectory() as temp:
            session,source=make_session(Path(temp),values=range(10))
            (source/'3.tiff').write_bytes(b'unreadable')
            outcome=session.run('corrections')
            self.assertEqual(outcome.state,SectionState.FAILED,outcome.message)
            self.assertFalse(session.artifacts.has('processed_image_dir'))
            inventory=session.artifacts.require('source_failure_inventory')
            self.assertEqual(len(inventory['selected_sources']),10)
            self.assertEqual(len(inventory['successful_outputs']),9)
            self.assertFalse(inventory['publication_allowed'])
            self.assertFalse((session.artifacts.require('results_dir')/'processing/processed_dataset.json').exists())

    def test_explicit_partial_inventory_and_quantity_are_retained(self):
        with tempfile.TemporaryDirectory() as temp:
            session,source=make_session(Path(temp),values=range(10),extra={'corrections':{'allow_partial':True}})
            (source/'3.tiff').write_bytes(b'unreadable')
            outcome=session.run('corrections')
            self.assertEqual(outcome.state,SectionState.COMPLETED,outcome.message)
            self.assertIn('INCOMPLETE',outcome.message)
            self.assertEqual(len(session.artifacts.require('corrected_image_paths')),9)
            self.assertEqual(session.artifacts.require('source_inventory')['status'],'incomplete')
            self.assertEqual(session.artifacts.require('image_quantity')['kind'],'reconstructed_counts')

    def test_first_n_zero_is_included_and_negative_values_survive(self):
        with tempfile.TemporaryDirectory() as temp:
            session,_=make_session(Path(temp),extra={'background':{'enabled':True,'n_images':2,'clip_negatives':False}})
            self.assertEqual(session.run('corrections').state,SectionState.COMPLETED)
            outcome=session.run('background')
            self.assertEqual(outcome.state,SectionState.COMPLETED,outcome.message)
            values=[float(tifffile.imread(path)[0,0]) for path in session.artifacts.require('analysis_image_paths')]
            self.assertEqual(values,[-5,5,95])

    def test_prepared_contract_rejects_mismatched_exposure_before_writes(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);session,_=make_session(root,extra={'corrections':{'nominal_exposure_seconds':4}})
            reference=root/'reference.tiff';tifffile.imwrite(reference,np.full((2,2),2,np.float32))
            write_prepared_normalization(reference,{'role':'reference','quantity_kind':'reconstructed_counts',
                'unit':'counts','nominal_effective_exposure_s':8})
            session.configure('corrections',prepared_reference_path=str(reference),reference_input_mode='prepared')
            outcome=session.run('corrections')
            self.assertEqual(outcome.state,SectionState.FAILED)
            self.assertIn('EXPOSURE_TARGET_MISMATCH',outcome.message)
            self.assertFalse((root/'results/images').exists())

    def test_prepared_image_hash_and_legacy_declaration(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'reference.tiff';tifffile.imwrite(path,np.ones((2,2),np.float32))
            with self.assertRaisesRegex(ContractError,'PREPARED_NORMALIZATION_REQUIRED'):
                prepared_normalization(path,role='reference')
            declaration={'role':'reference','quantity_kind':'reconstructed_counts','nominal_effective_exposure_s':4}
            self.assertEqual(prepared_normalization(path,role='reference',declaration=declaration)['status'],'legacy_declared')
            write_prepared_normalization(path,declaration)
            tifffile.imwrite(path,np.full((2,2),2,np.float32))
            with self.assertRaisesRegex(ContractError,'PREPARED_NORMALIZATION_INVALID'):
                prepared_normalization(path,role='reference')

if __name__=='__main__':unittest.main()
