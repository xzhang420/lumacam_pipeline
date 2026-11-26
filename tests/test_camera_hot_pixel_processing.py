"""Synthetic camera-mask admission, support-aware publication and resume oracles."""
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np
import tifffile

from lumacam_pipeline.camera_hot_pixels import inspect_camera_counts, preview_camera_mask, approve_camera_mask
from lumacam_pipeline.handover import MANIFEST, file_digest, load_processed_images
from lumacam_pipeline.processing import create_processing_session
from lumacam_pipeline.preflight import preflight_processing
from lumacam_pipeline.section import SectionState
from lumacam_pipeline.white_spots import effective_image_settings
from test_lumacam_pipeline import make_markerless_proposal


def fixture(root, *, active=False):
    proposal, layout, experiment, runs = make_markerless_proposal(root, values=(2., 4.))
    paths = [layout/'final'/experiment/'3to1000'/f'{run}_sumImage_3to1000.tiff' for run in runs]
    for index, path in enumerate(paths):
        image = np.full((6, 6), 2.+2*index, np.float32)
        image[2, 2] = 100
        if index: image[3, 3] = 20
        tifffile.imwrite(path, image)
    inspection = inspect_camera_counts(paths, experiment=experiment, variant='3to1000', alignment_confirmed=True)
    preview = preview_camera_mask(inspection, population='positive_only', percentile=90,
        multiplier=5, recurrence_percent=100, regions=[1])
    approved = approve_camera_mask(preview, root/'approved.json')
    config = {'workflow':{'role':'processing', 'scientific_policy':'v3'},
        'project':{'data_path':str(proposal),'experiment':experiment,'variant':'3to1000','analysis_name':'camera_reviewed'},
        'corrections':{'enabled':False}, 'background':{'enabled':False}, 'reports':{'enabled':False},
        'images':{'quantity_kind':'reconstructed_counts','unit':'counts', **approved}}
    if active:
        beam = root/'beam.csv'
        beam.write_text('2026-08-20T11:00:00Z,2\n2026-08-20T13:00:00Z,2\n')
        config['corrections'] = {'enabled':True,'reference_enabled':False,'beam_enabled':True,
            'beamhistory_path':str(beam),'reference_beam_integral_per_minute':120}
        config['timing'] = {'beam_max_interval_seconds':10000,'count_window_attestation':'Synthetic test identity'}
    return proposal, paths, config


class CameraMaskProcessingTests(unittest.TestCase):
    def test_fixed_and_single_frame_exclusions_follow_original_slots(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _, paths, config = fixture(root)
            image = tifffile.imread(paths[1])
            image[3, 3] = 500
            tifffile.imwrite(paths[1], image)
            project = config['project']
            inspection = inspect_camera_counts(paths, experiment=project['experiment'],
                variant=project['variant'], alignment_confirmed=True)
            preview = preview_camera_mask(inspection, population='positive_only', percentile=90,
                multiplier=10, recurrence_percent=50, strict_recurrence=True,
                single_frame_multiplier=100)
            config['images'].update(approve_camera_mask(preview, root/'hybrid.json'))
            session = create_processing_session('exsitu', config)
            for action in ('project', 'images'):
                outcome = session.run(action)
                self.assertEqual(outcome.state, SectionState.COMPLETED, outcome.message)
            loaded = load_processed_images(session.artifacts.require('results_dir'))
            for index, state in enumerate(loaded['pixel_states']):
                expected = np.zeros((6, 6), dtype=bool)
                expected[2, 2] = True
                expected[3, 3] = index == 1
                np.testing.assert_array_equal(state['reason_CAMERA_HOT_PIXEL'], expected)
                np.testing.assert_array_equal(np.isnan(loaded['images'][index]), expected)

    def corrected_session(self, root):
        _, paths, config=fixture(root)
        config['corrections']={'enabled':True,'beam_enabled':False,'reference_enabled':False,'file_filter':'3to1000'}
        session=create_processing_session('exsitu',config)
        for action in ('project','corrections'):
            result=session.run(action)
            self.assertEqual(result.state,SectionState.COMPLETED,result.message)
        return session,paths,config

    def test_corrected_lineage_rejects_changed_original_order_subset_duplicate_and_alias(self):
        from lumacam_pipeline.sections.images import validate_image_declarations
        from copy import deepcopy
        for change in ('order','subset','duplicate','alias','silent_omission'):
            with self.subTest(change=change),tempfile.TemporaryDirectory() as temporary:
                root=Path(temporary);session,paths,_=self.corrected_session(root)
                correction=deepcopy(session.artifacts.require('correction_result'))
                inventory=correction['source_inventory']
                outputs=list(session.artifacts.require('corrected_image_paths'))
                if change=='order':inventory['selected_sources'].reverse()
                elif change=='subset':
                    inventory['selected_sources']=inventory['selected_sources'][:1]
                    inventory['successful_sources']=inventory['successful_sources'][:1]
                    inventory['successful_outputs']=inventory['successful_outputs'][:1]
                    outputs=outputs[:1]
                    correction['image_pixel_states']=correction['image_pixel_states'][:1]
                    correction['image_exposure_windows']=session.artifacts.require('image_exposure_windows')[:1]
                elif change=='duplicate':outputs=[outputs[0],outputs[0]]
                elif change=='alias':
                    alias=root/'unrelated'/outputs[0].name;alias.parent.mkdir();shutil.copyfile(outputs[0],alias)
                    outputs[0]=alias
                else:
                    outputs=outputs[:1]
                    correction['image_pixel_states']=correction['image_pixel_states'][:1]
                    correction['image_exposure_windows']=session.artifacts.require('image_exposure_windows')[:1]
                session.artifacts.put('correction_result',correction,'corrections')
                session.artifacts.put('corrected_image_paths',outputs,'corrections')
                before={str(path):path.read_bytes() for path in session.artifacts.require('results_dir').rglob('*') if path.is_file()}
                with self.assertRaisesRegex(ValueError,'CAMERA_MASK_LINEAGE_INVALID'):
                    validate_image_declarations(session)
                result=session.run('images')
                self.assertEqual(result.state,SectionState.FAILED);self.assertIn('CAMERA_MASK_LINEAGE_INVALID',result.message)
                after={str(path):path.read_bytes() for path in session.artifacts.require('results_dir').rglob('*') if path.is_file()}
                self.assertEqual(before,after)
                self.assertEqual([file_digest(path) for path in paths],
                    [row['sha256'] for row in json.loads((root/'approved.json').read_text())['sources']])

    def test_audited_partial_correction_retains_original_slots_and_rejects_ambiguous_failure(self):
        from copy import deepcopy
        from lumacam_pipeline.sections.images import validate_image_declarations
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);session,paths,_=self.corrected_session(root)
            session.config['images']['allow_partial']=True
            correction=deepcopy(session.artifacts.require('correction_result'))
            inventory=correction['source_inventory'];outputs=list(session.artifacts.require('corrected_image_paths'))
            omitted_output=outputs[0]
            inventory['successful_sources']=inventory['successful_sources'][1:]
            inventory['successful_outputs']=inventory['successful_outputs'][1:]
            inventory['failed_sources']=[{'source':str(paths[0]),'expected_output':str(omitted_output),
                'reason':'Synthetic correction failure','code':'SYNTHETIC_FAILURE'}]
            inventory.update(status='incomplete',publication_allowed=True)
            correction['image_pixel_states']=correction['image_pixel_states'][1:]
            correction['image_exposure_windows']=session.artifacts.require('image_exposure_windows')[1:]
            session.artifacts.put('correction_result',correction,'corrections')
            session.artifacts.put('source_inventory',deepcopy(inventory),'corrections')
            session.artifacts.put('corrected_image_paths',outputs[1:],'corrections')
            result=session.run('images')
            self.assertEqual(result.state,SectionState.COMPLETED,result.message)
            applied=session.artifacts.require('camera_hot_pixel_mask')['application']['frames'][0]
            self.assertEqual(applied['selected_source_index'],1)
            self.assertEqual(applied['original_source'],str(paths[1].resolve()))
            self.assertEqual(applied['original_source_sha256'],file_digest(paths[1]))
            ambiguous=deepcopy(correction);ambiguous['source_inventory']['failed_sources']=[]
            session.artifacts.put('correction_result',ambiguous,'corrections')
            with self.assertRaisesRegex(ValueError,'CAMERA_MASK_LINEAGE_INVALID'):
                validate_image_declarations(session)

    def test_shared_selector_respects_declared_product_kinds_and_order(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from lumacam_pipeline.preflight import selected_processing_products
        products=[SimpleNamespace(path=Path('/synthetic/b.tiff'),aggregate=False),
                  SimpleNamespace(path=Path('/synthetic/a.tiff'),aggregate=False)]
        dataset=SimpleNamespace(image_products=Mock(return_value=products))
        selected_dataset,selected=selected_processing_products({'project':{'variant':'chosen','product_kinds':'event; final'}},dataset=dataset)
        self.assertIs(selected_dataset,dataset);self.assertEqual(selected,products)
        dataset.image_products.assert_called_once_with(variant='chosen',kinds=['event','final'],include_aggregates=False)

    def test_shared_background_preparation_ignores_sample_mask_and_application_retains_lineage(self):
        from copy import deepcopy
        from lumacam_pipeline.batch import prepare_shared_ob_background
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);proposal,paths,config=fixture(root)
            _,layout,ob,_=make_markerless_proposal(root,experiment='exp002_OB',values=(20.,))
            _,_,bg,_=make_markerless_proposal(root,experiment='exp003_BG',values=(1.,))
            config['corrections']={'enabled':True,'reference_enabled':True,'beam_enabled':False,
                'reference_bin_x':1,'reference_bin_y':1,'reference_dir':str(layout/'final'/ob)}
            config['background']={'enabled':True,'source_mode':'shared','n_images':1}
            original=deepcopy(config)
            prepared=prepare_shared_ob_background(proposal,ob,bg,config=config)
            self.assertEqual(config['images'],original['images'])
            self.assertEqual(config['project']['experiment'],original['project']['experiment'])
            self.assertEqual(config['project']['analysis_name'],original['project']['analysis_name'])
            np.testing.assert_allclose(tifffile.imread(prepared.prepared_background_path),.05)
            with np.load(str(prepared.prepared_background_path)+'.validity.npz',allow_pickle=False) as support:
                self.assertFalse(support['masked_out'].any())
                self.assertNotIn('reason_CAMERA_HOT_PIXEL',support.files)
            config['corrections'].update(reference_input_mode='prepared',prepared_reference_path=str(prepared.prepared_reference_path))
            config['background']['background_path']=str(prepared.prepared_background_path)
            session=create_processing_session('exsitu',config)
            for action in ('project','corrections','background','images'):
                result=session.run(action)
                self.assertEqual(result.state,SectionState.COMPLETED,result.message)
            frames=session.artifacts.require('camera_hot_pixel_mask')['application']['frames']
            self.assertEqual([row['original_source'] for row in frames],[str(path.resolve()) for path in paths])
            self.assertEqual([row['selected_source_index'] for row in frames],[0,1])

    def test_public_crop_gamma_temporal_spatial_publication_and_portability(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary); _, paths, config=fixture(root)
            before=[file_digest(path) for path in paths]
            config['images'].update(white_spot_enabled=True,white_spot_method='abs',white_spot_threshold=5,
                frames_per_merge=2,spatial_pixel_merge=2,crop_roi={'x0':3,'y0':3,'r0':2})
            session=create_processing_session('exsitu',config)
            for action in ('project','images','average'):
                outcome=session.run(action)
                self.assertEqual(outcome.state,SectionState.COMPLETED,outcome.message)
            result=session.artifacts.require('results_dir')
            loaded=load_processed_images(result)
            np.testing.assert_allclose(loaded['images'][0],3.)
            state=loaded['pixel_states'][0]
            np.testing.assert_allclose(state['spatial_area_fraction'],[[.75,1],[1,1]])
            self.assertTrue(state['reason_CAMERA_HOT_PIXEL'][0,0])
            np.testing.assert_allclose(session.artifacts.require('average_image'),3.)
            from lumacam_pipeline.measurements import measure_stack
            measured,_,columns,_=measure_stack(loaded['images'],loaded['times'],{'methods':['mean']},pixel_states=loaded['pixel_states'])
            self.assertAlmostEqual(measured[columns['mean']][0],3.)
            payload=json.loads((result/MANIFEST).read_text())
            approval=payload['camera_hot_pixel_mask']['published_approval']
            self.assertEqual(file_digest(result/approval['path']),config['images']['camera_hot_pixel_mask_sha256'])
            self.assertEqual(before,[file_digest(path) for path in paths])
            copied=root/'portable';shutil.copytree(result,copied)
            shutil.rmtree(root/'proposal');(root/'approved.json').unlink()
            np.testing.assert_allclose(load_processed_images(copied)['images'][0],3.)
            (copied/approval['path']).write_text('{}')
            with self.assertRaisesRegex(ValueError,'provenance|changed|missing'):
                load_processed_images(copied)

    def test_crop_that_removes_all_remaining_support_is_read_only_failure(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);_,_,config=fixture(root)
            # A 2x2 crop is supported before masking; make its other positions
            # explicitly invalid before approving the exact support identity.
            from lumacam_pipeline.inspection import discover_for_config
            dataset=discover_for_config(config)
            paths=[product.path for product in dataset.image_products(variant='3to1000',include_aggregates=False)]
            for path in paths:
                invalid=np.zeros((6,6),bool);invalid[1:3,1:3]=True;invalid[2,2]=False
                np.savez_compressed(str(path)+'.validity.npz',invalid=invalid)
            inspection=inspect_camera_counts(paths,experiment=dataset.experiment,variant='3to1000',alignment_confirmed=True)
            preview=preview_camera_mask(inspection,population='positive_only',percentile=90,multiplier=5,recurrence_percent=100)
            config['images'].update(approve_camera_mask(preview,root/'crop_approved.json'))
            config['images']['crop_roi']={'x0':2,'y0':2,'r0':1}
            report=preflight_processing('exsitu',config,['project','images'])
            self.assertFalse(report['valid'])
            self.assertTrue(any(row['code']=='CAMERA_MASK_EMPTY_SUPPORT' for row in report['issues']),report['issues'])
            session=create_processing_session('exsitu',config)
            self.assertEqual(session.run('project').state,SectionState.COMPLETED)
            outcome=session.run('images')
            self.assertEqual(outcome.state,SectionState.FAILED);self.assertIn('CAMERA_MASK_EMPTY_SUPPORT',outcome.message)
            self.assertFalse(session.artifacts.require('results_dir').exists())

    def test_stale_source_support_approval_and_appended_selection_block_before_writes(self):
        for change in ('source','support','approval','append'):
            with self.subTest(change=change),tempfile.TemporaryDirectory() as temporary:
                root=Path(temporary);_,paths,config=fixture(root)
                session=create_processing_session('exsitu',config)
                self.assertEqual(session.run('project').state,SectionState.COMPLETED)
                if change=='source':tifffile.imwrite(paths[0],np.ones((6,6),np.float32))
                elif change=='support':np.savez_compressed(str(paths[0])+'.validity.npz',invalid=np.zeros((6,6),bool))
                elif change=='approval':
                    approval=Path(config['images']['camera_hot_pixel_mask_path']);approval.chmod(0o600);approval.write_text('{}')
                else:tifffile.imwrite(paths[0].parent/'exp001_99999_sumImage_3to1000.tiff',np.ones((6,6),np.float32))
                outcome=session.run('images')
                self.assertEqual(outcome.state,SectionState.FAILED);self.assertIn('CAMERA_MASK_APPROVAL_INVALID',outcome.message)
                self.assertFalse(session.artifacts.require('results_dir').exists())

    def test_opt_in_pair_stage_alternative_and_disabled_signatures(self):
        from lumacam_pipeline.catalog import validate_config
        old={'frames_per_merge':1,'white_spot_enabled':False}
        self.assertEqual(effective_image_settings(old),effective_image_settings({**old,
            'camera_hot_pixel_mask_path':'','camera_hot_pixel_mask_sha256':''}))
        for values,code in [({'images':{'camera_hot_pixel_mask_path':'mask.json'}},'CAMERA_MASK_APPROVAL_REQUIRED'),
            ({'images':{'camera_hot_pixel_mask_path':'mask.json','camera_hot_pixel_mask_sha256':'a'*64},
              'workflow':{'role':'visualization','scientific_policy':'v3'}},'CAMERA_MASK_STAGE_INVALID'),
            ({'images':{'camera_hot_pixel_mask_path':'mask.json','camera_hot_pixel_mask_sha256':'a'*64},
              'project':{}},'CAMERA_MASK_ALTERNATIVE_REQUIRED')]:
            self.assertIn(code,[row['code'] for row in validate_config(values)])
        report=preflight_processing('exsitu',{'workflow':{'role':'processing','scientific_policy':'legacy'},
            'images':{'camera_hot_pixel_mask_path':'mask.json','camera_hot_pixel_mask_sha256':'a'*64},
            'project':{'analysis_name':'named'}},['project','images'])
        self.assertFalse(report['valid'])
        self.assertIn('CAMERA_MASK_STAGE_INVALID',[row['code'] for row in report['issues']])

    def test_common_geometry_includes_beam_rejected_placeholder(self):
        from datetime import timedelta
        from test_exposure_dose_normalization import fixture as dose_fixture, BASE
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            _,layout,sample,_,config=dose_fixture(root,durations=(2.,2.),values=(4.,8.))
            from lumacam_pipeline.products import is_all_runs_sum
            paths=sorted(path for path in (layout/'final'/sample/'3to1000').glob('*.tiff') if not is_all_runs_sum(path))
            for path in paths:
                image=tifffile.imread(path);image[2,2]=1000;tifffile.imwrite(path,image)
            inspection=inspect_camera_counts(paths,experiment=sample,variant='3to1000',alignment_confirmed=True)
            preview=preview_camera_mask(inspection,population='positive_only',percentile=90,multiplier=5,recurrence_percent=100)
            config['images']={**approve_camera_mask(preview,root/'beam_approved.json'),'frames_per_merge':2}
            config['project']['analysis_name']='masked_beam'
            second=sorted((layout/'metadata'/sample).glob('*/acquisition.json'))[1]
            second.write_text(json.dumps({'started_at':(BASE+timedelta(seconds=14)).isoformat(),
                'ended_at':(BASE+timedelta(seconds=16)).isoformat()}))
            Path(config['corrections']['beamhistory_path']).write_text(''.join(
                f'{(BASE+timedelta(seconds=t)).isoformat()},2\n' for t in (0,12,14,16,180)))
            config['corrections'].update(reference_enabled=False,reference_beam_integral_per_minute=120.)
            config['timing'].update(beam_gap_policy='bounded_hold',beam_max_interval_seconds=2.,beam_gap_hold_seconds=11.)
            session=create_processing_session('operando_nci',config)
            for action in ('project','corrections','images','average'):
                outcome=session.run(action)
                self.assertEqual(outcome.state,SectionState.COMPLETED,outcome.message)
            loaded=load_processed_images(session.artifacts.require('results_dir'))
            self.assertTrue(np.isnan(loaded['images'][0][2,2]))
            np.testing.assert_allclose(loaded['images'][0][~loaded['pixel_states'][0]['masked_out']],240.)
            self.assertEqual(len(loaded['beam_events']),1)
            self.assertTrue(loaded['pixel_states'][0]['reason_BEAM_DISRUPTION'].all())
            audit=loaded['camera_hot_pixel_mask']['application']['frames']
            self.assertEqual([row['newly_excluded_measured_pixels'] for row in audit],[0,1])

    def test_batch_admission_rechecks_content_for_inactive_and_active_recipes(self):
        from lumacam_pipeline.batch import validate_batch
        for active in (False,True):
            with self.subTest(active=active),tempfile.TemporaryDirectory() as temporary:
                root=Path(temporary);proposal,paths,config=fixture(root,active=active)
                sections=('project','corrections','images') if active else ('project','images')
                valid=validate_batch(proposal,['exp001'],preset='exsitu',config=config,sections=sections)
                self.assertTrue(valid.rows[0].valid,valid.rows[0].message)
                # Keep stat size/mtime irrelevant: approval checks actual bytes.
                source_stat=paths[0].stat();payload=bytearray(paths[0].read_bytes());payload[-1]^=1;paths[0].write_bytes(payload)
                import os
                os.utime(paths[0],ns=(source_stat.st_atime_ns,source_stat.st_mtime_ns))
                invalid=validate_batch(proposal,['exp001'],preset='exsitu',config=config,sections=sections)
                self.assertFalse(invalid.rows[0].valid);self.assertIn('CAMERA_MASK_APPROVAL_INVALID',invalid.rows[0].message)

    def test_batch_publication_resumes_and_rejects_changed_approval(self):
        from lumacam_pipeline.batch import run_batch
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);proposal,_,config=fixture(root)
            options={'preset':'exsitu','config':config,'sections':('project','images','average'),'batch_name':'camera_test'}
            completed=run_batch(proposal,['exp001'],**options)
            self.assertEqual([row.status for row in completed.results],['completed'])
            resumed=run_batch(proposal,['exp001'],**options)
            self.assertEqual([row.status for row in resumed.results],['skipped'])
            manifest=completed.results[0].results_dir/MANIFEST
            before=manifest.read_bytes()
            approval=Path(config['images']['camera_hot_pixel_mask_path'])
            approval.chmod(0o600);approval.write_text('{}')
            with self.assertRaisesRegex(ValueError,'CAMERA_MASK_APPROVAL_INVALID'):
                run_batch(proposal,['exp001'],**options)
            self.assertEqual(before,manifest.read_bytes())


if __name__=='__main__':unittest.main()
