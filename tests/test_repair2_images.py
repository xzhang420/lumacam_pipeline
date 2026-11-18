"""Second repair: fixed selected groups and source scientific support."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import json
import tempfile
import unittest

import numpy as np
import tifffile

from lumacam_pipeline.section import PipelineSession, SectionState
from lumacam_pipeline.sections.images import ImageLoadSection, AveragingSection, _load_v3_images, validate_image_declarations
from lumacam_pipeline.legacy_backend import operando_data as data
from lumacam_pipeline.handover import read_pixel_states, load_processed_images, MANIFEST, file_digest, dependency_path
from lumacam_pipeline.evidence_graph import collect_result_evidence
from lumacam_pipeline.measurements import measure_stack
from lumacam_pipeline.batch import prepare_shared_ob_background
from test_lumacam_pipeline import make_markerless_proposal
from test_v3_processing_integration import make_session


class Repair2ImagesTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.origin = datetime(2026, 1, 1, tzinfo=timezone.utc)

    def write(self, index, values, folder=None):
        folder = folder or self.root
        path = folder / f'{index:03d}.tiff'
        tifffile.imwrite(path, np.asarray(values, np.float32), metadata=None,
            description=f'AcquisitionTime:{(self.origin+timedelta(seconds=index*20)).isoformat()}')
        return path

    def session(self, paths, **options):
        config={'workflow':{'role':'processing','scientific_policy':'v3'},'project':{'variant':'synthetic'},
            'corrections':{'enabled':False},'background':{'enabled':False},'reports':{'enabled':False},
            'images':{'quantity_kind':'reconstructed_counts','unit':'counts','frames_per_merge':1,
                'merge_timestamp_policy':'index', **options}}
        session=PipelineSession([ImageLoadSection()],config,preset='exsitu')
        for key,value in {'dataset':SimpleNamespace(run=lambda name:None),
            'source_products':[SimpleNamespace(path=p,run=str(i),aggregate=False) for i,p in enumerate(paths)],
            'experiment':'synthetic','results_dir':self.root/'result'}.items():
            session.artifacts.put(key,value,'fixture')
        return session

    def test_partial_groups_keep_selected_slots_and_counts(self):
        paths=[self.write(i,[[i]]) for i in range(10)]
        paths[3].write_bytes(b'unreadable')
        for method,expected in [('mean',[.5,2,4.5,6.5,8.5]),('sum',[1,np.nan,9,13,17])]:
            session=self.session(paths,frames_per_merge=2,merge_method=method,allow_partial=True)
            result=_load_v3_images(session,session.config['images']).outputs
            np.testing.assert_allclose([float(x[0,0]) for x in result['image_stack']],expected,equal_nan=True)
            self.assertEqual([x['nominal_count'] for x in result['image_contributor_counts']],[2]*5)
            self.assertEqual([int(x['valid_count'][0,0]) for x in result['image_contributor_counts']],[2,1,2,2,2])
            self.assertEqual([[x['selected_source_index'] for x in group] for group in result['image_source_groups']],
                [[0,1],[2,3],[4,5],[6,7],[8,9]])

    def source_state(self,path):
        valid=np.ones((2,2),bool); valid[0,0]=False
        imputed=np.zeros((2,2),bool); imputed[0,1]=True
        masked=np.zeros((2,2),bool); masked[1,0]=True
        np.savez_compressed(str(path)+'.validity.npz',valid=valid,imputed=imputed,masked_out=masked,
            reason_DETECTOR_INVALID=~valid,imputed_manual=imputed)

    def test_wholly_failed_group_is_explicit_and_later_slots_remain_fixed(self):
        paths=[self.write(i,[[i]]) for i in range(8)]
        for index in (2,3): paths[index].write_bytes(b'unreadable')
        session=self.session(paths,frames_per_merge=2,allow_partial=True)
        result=_load_v3_images(session,session.config['images']).outputs
        np.testing.assert_equal([float(image[0,0]) for image in result['image_stack']],[.5,4.5,6.5])
        groups=result['source_inventory']['temporal_groups']
        self.assertEqual(groups[1],{'selected_group_index':1,'selected_source_indices':[2,3],
            'successful_source_indices':[],'status':'failed','output_index':None})
        self.assertEqual(groups[2]['selected_source_indices'],[4,5]);self.assertEqual(groups[2]['output_index'],1)

    def test_correction_preserves_source_zero_invalid_and_details(self):
        source=self.write(0,[[0,2],[8,6]]); self.source_state(source)
        output=self.root/'corrected.tiff'
        detail=data.correct_and_save_tiff(source,output,1,self.origin,reference_image=np.full((2,2),2),
            scientific_policy='v3',return_details=True)
        np.testing.assert_equal(detail['image'],[[np.nan,1],[np.nan,3]])
        state=read_pixel_states(output,detail['image'])
        self.assertTrue(state['invalid'][0,0]); self.assertTrue(state['masked_out'][1,0])
        self.assertTrue(state['imputed'][0,1]); self.assertTrue(state['reason_DETECTOR_INVALID'][0,0])
        self.assertTrue(state['imputed_manual'][0,1])

    def test_background_preparation_and_subtraction_preserve_source_details(self):
        source=self.write(0,[[0,2],[8,6]]); self.source_state(source)
        corrected=self.root/'corrected.tiff'
        data.correct_and_save_tiff(source,corrected,1,self.origin,reference_image=np.full((2,2),2),scientific_policy='v3')
        bg=data.compute_background_image(self.root,n_images=1,selected_sources=[corrected],scientific_policy='v3',return_details=True)
        self.assertEqual(int(bg['contributors'][0,0]),0)
        self.assertTrue(bg['masked_out_mask'][1,0]); self.assertTrue(bg['imputed_mask'][0,1])
        self.assertTrue(bg['invalid_reasons']['DETECTOR_INVALID'][0,0])
        background=self.root/'background.tiff';tifffile.imwrite(background,bg['image']);data._save_pixel_validity(background,bg)
        sample=self.write(1,np.full((2,2),10)); output=self.root/'bgsub';output.mkdir()
        result=data.background_subtract_directory(self.root,output,background,scientific_policy='v3',selected_sources=[sample])
        arr=tifffile.imread(result['successful_outputs'][0]);state=read_pixel_states(result['successful_outputs'][0],arr)
        np.testing.assert_equal(arr,[[np.nan,9],[np.nan,7]])
        self.assertTrue(state['reason_DETECTOR_INVALID'][0,0]);self.assertTrue(state['imputed_manual'][0,1])

    def test_explicit_zero_policy_excludes_only_wholly_zero_source(self):
        paths=[self.write(0,[[0,0]]),self.write(1,[[0,4]])]
        valid=self.session(paths,zero_policy='valid')
        self.assertEqual(len(_load_v3_images(valid,valid.config['images']).outputs['image_stack']),2)
        legacy=self.session(paths,zero_policy='legacy_zero_invalid',allow_partial=True)
        result=_load_v3_images(legacy,legacy.config['images']).outputs
        self.assertEqual(len(result['image_stack']),1)
        np.testing.assert_equal(result['image_stack'][0],[[0,4]])
        self.assertEqual(result['source_inventory']['failed_sources'][0]['code'],'LEGACY_ZERO_EXCLUDED')

    def test_corrected_partial_sum_publication_keeps_original_slots(self):
        for method, expected in [('mean',[.5,2,4.5,6.5,8.5]),('sum',[1,np.nan,9,13,17])]:
            root=self.root/method;root.mkdir()
            session,source=make_session(root,values=range(10),extra={'corrections':{'allow_partial':True},
                'images':{'frames_per_merge':2,'merge_method':method,'allow_partial':True}})
            (source/'3.tiff').write_bytes(b'unreadable')
            self.assertEqual(session.run('corrections').state,SectionState.COMPLETED)
            outcome=session.run('images');self.assertEqual(outcome.state,SectionState.COMPLETED,outcome.message)
            loaded=load_processed_images(session.artifacts.require('results_dir'))
            np.testing.assert_allclose([float(x[0,0]) for x in loaded['images']],expected,equal_nan=True)
            counts=loaded['contributor_counts']
            self.assertEqual([x['nominal_count'] for x in counts],[2]*5)
            self.assertEqual([int(x['valid_count'][0,0]) for x in counts],[2,1,2,2,2])
            manifest=json.loads((session.artifacts.require('results_dir')/MANIFEST).read_text())
            self.assertEqual([[c['selected_source_index'] for c in frame['contributors']] for frame in manifest['frames']],
                [[0,1],[2,3],[4,5],[6,7],[8,9]])

    def test_source_states_survive_publication_average_and_roi_measurements(self):
        root=self.root/'sample';root.mkdir()
        session,source=make_session(root,values=(10,10))
        for index in range(2):
            path=source/f'{index}.tiff';tifffile.imwrite(path,np.array([[0,2],[8,6]],np.float32));self.source_state(path)
        self.assertEqual(session.run('corrections').state,SectionState.COMPLETED)
        outcome=session.run('images');self.assertEqual(outcome.state,SectionState.COMPLETED,outcome.message)
        loaded=load_processed_images(session.artifacts.require('results_dir'))
        table,_,_,_=measure_stack(loaded['images'],loaded['times'],{'methods':['mean'],'region':'whole'},pixel_states=loaded['pixel_states'])
        np.testing.assert_equal(table['value'].to_numpy(),[4,4])
        for state in loaded['pixel_states']:
            self.assertTrue(state['invalid'][0,0]);self.assertTrue(state['masked_out'][1,0])
            self.assertTrue(state['imputed'][0,1]);self.assertTrue(state['reason_DETECTOR_INVALID'][0,0])
        result=AveragingSection().run(session,{'method':'mean'}).outputs
        np.testing.assert_equal(result['average_image'],[[np.nan,2],[np.nan,6]])
        state=read_pixel_states(result['average_image_path'],result['average_image'])
        self.assertTrue(state['reason_DETECTOR_INVALID'][0,0]);self.assertTrue(state['imputed_manual'][0,1])
        counts=result['average_contributor_counts']
        np.testing.assert_equal(counts.valid_count,[[0,2],[0,2]])

    def test_shared_background_preserves_states_and_changed_state_invalidates_cache(self):
        proposal,layout,ob,_=make_markerless_proposal(self.root,experiment='exp001_OB',values=(20,20))
        _,_,bg,runs=make_markerless_proposal(self.root,experiment='exp002_BG',values=(0,2))
        paths=[layout/'final'/bg/'3to1000'/f'{run}_sumImage_3to1000.tiff' for run in runs]
        for path in paths:
            shape=tifffile.imread(path).shape
            valid=np.ones(shape,bool);valid[0,0]=False
            masked=np.zeros(shape,bool);masked[1,0]=True
            imputed=np.zeros(shape,bool);imputed[0,1]=True
            np.savez_compressed(str(path)+'.validity.npz',valid=valid,masked_out=masked,imputed=imputed,
                reason_DETECTOR_INVALID=~valid,imputed_manual=imputed)
        config={'workflow':{'role':'processing','scientific_policy':'v3'},
            'project':{'data_path':str(proposal),'variant':'3to1000'},
            'corrections':{'reference_bin_x':1,'reference_bin_y':1,'nominal_exposure_seconds':4},
            'background':{'enabled':True,'source_mode':'shared','n_images':2},'reports':{'enabled':False}}
        result=prepare_shared_ob_background(proposal,ob,bg,config=config)
        image=tifffile.imread(result.prepared_background_path);state=read_pixel_states(result.prepared_background_path,image)
        self.assertTrue(np.isnan(image[0,0]));self.assertTrue(state['masked_out'][1,0])
        self.assertTrue(state['imputed'][0,1]);self.assertTrue(state['reason_DETECTOR_INVALID'][0,0])
        self.assertTrue(state['imputed_manual'][0,1]);self.assertAlmostEqual(float(image[1,1]),.05,places=7)
        # Identical TIFF bytes with changed source-state bytes must not reuse a BG cache.
        valid[0,0]=True
        np.savez_compressed(str(paths[0])+'.validity.npz',valid=valid,masked_out=masked,imputed=imputed,
            reason_DETECTOR_INVALID=~valid,imputed_manual=imputed)
        config['corrections'].update(reference_input_mode='source',reference_dir=str(layout/'final'/ob),prepared_reference_path='')
        with self.assertRaisesRegex(ValueError,'new Preparation name'):
            prepare_shared_ob_background(proposal,ob,bg,config=config)

    def test_trusted_windows_override_naive_tiff_timestamp(self):
        path=self.root/'naive.tiff';tifffile.imwrite(path,np.ones((2,2),np.float32),datetime='2026:01:01 01:00:00')
        session=self.session([path])
        session.artifacts.put('source_image_exposure_windows',[[{'start':self.origin,'end':self.origin+timedelta(seconds=4),'duration_s':4}]],'fixture')
        result=validate_image_declarations(session)
        self.assertEqual(result['representative_times'],[self.origin+timedelta(seconds=2)])

    def test_uncorrected_merge_binds_exact_selected_sources_and_sidecars(self):
        paths=[self.write(index,np.full((2,2),value)) for index,value in enumerate((2,6))]
        for path in paths:self.source_state(path)
        session=self.session(paths,frames_per_merge=2)
        outcome=session.run('images');self.assertEqual(outcome.state,SectionState.COMPLETED,outcome.message)
        root=session.artifacts.require('results_dir')
        payload=json.loads((root/MANIFEST).read_text())
        dependencies=payload['source_dependencies']
        for path in paths:
            for wanted in (path,Path(str(path)+'.validity.npz')):
                found=[record for record in dependencies if dependency_path(root,record)==wanted.resolve()]
                self.assertEqual(len(found),1);self.assertEqual(found[0]['sha256'],file_digest(wanted))
        self.assertTrue(all(row['status']=='current' for row in collect_result_evidence(root)['artifacts'].values()))
        tifffile.imwrite(paths[0],np.full((2,2),100,np.float32))
        after=collect_result_evidence(root)
        self.assertTrue(all(row['status']=='stale' for row in after['artifacts'].values()))
        self.assertTrue(any('Changed bound raw_sample' in reason for row in after['artifacts'].values() for reason in row['reasons']))

    def test_source_changed_during_read_blocks_even_permissive_inventory(self):
        from lumacam_pipeline.image_io import read_image
        path=self.write(0,[[2]])
        session=self.session([path],allow_partial=True)
        def changed(*args,**kwargs):
            result=read_image(*args,**kwargs)
            path.write_bytes(b'changed after image decoding')
            return result
        with patch('lumacam_pipeline.image_io.read_image',side_effect=changed):
            with self.assertRaisesRegex(ValueError,'SOURCE_CONTENT_CHANGED'):
                validate_image_declarations(session)
        self.assertFalse(session.artifacts.require('results_dir').exists())

    def test_invalid_reference_pixels_survive_percentile_clipping(self):
        image=np.array([[np.nan,2],[1,4]],np.float32)
        output,threshold=data.clip_image_to_circular_roi_percentile(image,{'x0':0,'y0':0,'r0':2},percentile=100)
        self.assertEqual(threshold,4);self.assertTrue(np.isnan(output[0,0]))
        np.testing.assert_equal(output[~np.isnan(output)],4)
        with self.assertRaisesRegex(ValueError,'no finite pixels'):
            data.clip_image_to_circular_roi_percentile(np.full((2,2),np.nan),{'x0':0,'y0':0,'r0':2})


if __name__=='__main__': unittest.main()
