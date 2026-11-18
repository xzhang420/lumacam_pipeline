"""Portable publication and exact-inventory tests, using synthetic images only."""
from datetime import datetime,timedelta,timezone
import json
from pathlib import Path
import shutil
from types import SimpleNamespace
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import tifffile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from lumacam_pipeline.section import PipelineSession,SectionState
from lumacam_pipeline.sections.images import ImageLoadSection,validate_image_declarations
from lumacam_pipeline.handover import MANIFEST,file_digest,load_processed_images,publish_processed_dataset
from lumacam_pipeline.measurements import measure_stack
from lumacam_pipeline.quality import ImageQualitySection


class DerivedIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);self.source=self.root/'input';self.source.mkdir()
        self.origin=datetime(2026,1,1,tzinfo=timezone.utc)

    def write(self,index,array):
        path=self.source/f'{index:03d}.tiff'
        tifffile.imwrite(path,np.asarray(array,np.float32),metadata=None,
            description=f'AcquisitionTime:{(self.origin+timedelta(seconds=index*20)).isoformat()}')
        return path

    def session(self,paths,*,images=None,states=None,windows=None,output='result'):
        config={'workflow':{'role':'processing','scientific_policy':'v3'},'project':{'variant':'synthetic'},
            'corrections':{'enabled':False},'background':{'enabled':False},'reports':{'enabled':False},
            'images':{'frames_per_merge':1,'spatial_pixel_merge':1,'pixel_size_um':1000,'quantity_kind':'reconstructed_counts','unit':'counts',**(images or {})}}
        session=PipelineSession([ImageLoadSection()],config,preset='exsitu')
        values={'dataset':SimpleNamespace(run=lambda name:None),'source_products':[SimpleNamespace(path=p,run=str(i),aggregate=False) for i,p in enumerate(paths)],
            'experiment':'synthetic','results_dir':self.root/output}
        if states is not None:values['image_pixel_states']=states
        if windows is not None:values['image_exposure_windows']=windows
        for key,value in values.items():session.artifacts.put(key,value,'fixture')
        return session

    def test_missing_one_of_ten_is_strict_failure_or_exact_nine_partial(self):
        paths=[self.write(i,np.ones((2,2))*i) for i in range(9)]+[self.source/'009.tiff']
        strict=self.session(paths)
        result=strict.run('images')
        self.assertEqual(result.state,SectionState.FAILED);self.assertIn('SOURCE_INVENTORY_INCOMPLETE',result.message)
        self.assertFalse((self.root/'result'/MANIFEST).exists())
        self.assertIn('009.tiff',result.message)
        partial=self.session(paths,images={'allow_partial':True},output='partial')
        outcome=partial.run('images');self.assertEqual(outcome.state,SectionState.COMPLETED,outcome.message)
        payload=json.loads((self.root/'partial'/MANIFEST).read_text())
        self.assertEqual(payload['status'],'incomplete');self.assertEqual(payload['frame_count'],9)
        self.assertEqual(len(payload['source_inventory']['failed_sources']),1)
        self.assertIn('009.tiff',payload['source_inventory']['failed_sources'][0]['source'])
        np.testing.assert_allclose([image.mean() for image in load_processed_images(self.root/'partial')['images']],np.arange(9))

    def test_runtime_timestamp_and_merge_declarations_fail_without_any_writes(self):
        paths=[self.write(0,[[1]]),self.write(1,[[2]])]
        cases=[({'frames_per_merge':2,'merge_timestamp_policy':'exposure_centroid'},'EXPOSURE_WEIGHTS_REQUIRED'),
            ({'frames_per_merge':2,'exposure_weights':[1]},'EXPOSURE_WEIGHTS_REQUIRED'),
            ({'frames_per_merge':2,'exposure_weights':[1,-1]},'EXPOSURE_WEIGHTS_REQUIRED')]
        for index,(options,code) in enumerate(cases):
            with self.subTest(options=options):
                session=self.session(paths,images=options,output=f'blocked{index}')
                original_config=json.dumps(session.config,sort_keys=True)
                original_artifacts=session.artifacts.names()
                with self.assertRaisesRegex(ValueError,code):validate_image_declarations(session)
                self.assertEqual(json.dumps(session.config,sort_keys=True),original_config)
                self.assertEqual(session.artifacts.names(),original_artifacts)
                self.assertFalse(session.artifacts.require('results_dir').exists())
                result=session.run('images')
                self.assertEqual(result.state,SectionState.FAILED);self.assertIn(code,result.message)
                self.assertFalse(session.artifacts.require('results_dir').exists())
        for index,(description,zone,code) in enumerate([
            ('AcquisitionTime:2026-01-01T00:00:00','','TIMEZONE_REQUIRED'),
            ('AcquisitionTime:2026-10-25T02:30:00','Europe/Zurich','DST_AMBIGUOUS'),
            ('AcquisitionTime:2026-03-29T02:30:00','Europe/Zurich','DST_NONEXISTENT')]):
            path=self.source/f'naive{index}.tiff';tifffile.imwrite(path,np.ones((2,2),np.float32),metadata=None,description=description)
            session=self.session([path],images={'timestamp_timezone':zone},output=f'blockedtime{index}')
            result=session.run('images')
            self.assertEqual(result.state,SectionState.FAILED);self.assertIn(code,result.message)
            self.assertFalse(session.artifacts.require('results_dir').exists())
        allowed=self.session(paths,images={'frames_per_merge':2,'exposure_weights':[10,20],'merge_timestamp_policy':'exposure_centroid'},output='declared')
        result=allowed.run('images');self.assertEqual(result.state,SectionState.COMPLETED,result.message)
        self.assertAlmostEqual((allowed.artifacts.require('image_times')[0]-self.origin).total_seconds(),40/3,places=6)

    def test_exact_corrected_paths_do_not_rescan_stale_directory(self):
        paths=[self.write(i,np.ones((2,2))*i) for i in range(2)]
        stale=self.write(99,np.ones((2,2))*99)
        session=self.session(paths)
        session.artifacts.put('corrected_image_paths',paths,'fixture')
        session.artifacts.put('processed_image_dir',self.source,'fixture')
        outcome=session.run('images');self.assertEqual(outcome.state,SectionState.COMPLETED,outcome.message)
        self.assertEqual(session.artifacts.require('source_tiff_count'),2)
        self.assertNotIn(stale.name,(self.root/'result'/MANIFEST).read_text())

    def test_white_spot_never_repairs_invalid_reference_and_state_survives_crop(self):
        image=np.ones((8,8));image[4,4]=100;image[1,1]=100
        path=self.write(0,image);invalid=np.zeros((8,8),bool);invalid[1,1]=True
        state={'invalid':invalid,'imputed':np.zeros((8,8),bool),'masked_out':np.zeros((8,8),bool),'reason_REFERENCE_INVALID':invalid}
        session=self.session([path],images={'white_spot_enabled':True,'white_spot_method':'abs','white_spot_threshold':20,
            'crop_roi':{'x0':4,'y0':4,'r0':4}},states=[state])
        outcome=session.run('images');self.assertEqual(outcome.state,SectionState.COMPLETED,outcome.message)
        data=load_processed_images(self.root/'result');stored=data['pixel_states'][0]
        self.assertTrue(np.isnan(data['images'][0][1,1]));self.assertTrue(stored['invalid'][1,1])
        self.assertFalse(stored['imputed'][1,1]);self.assertTrue(stored['imputed'][4,4])
        self.assertTrue(stored['reason_REFERENCE_INVALID'][1,1]);self.assertTrue(stored['imputed_white_spot'][4,4])
        self.assertEqual(data['images'][0][4,4],1)

    def test_partial_temporal_mean_and_strict_sum_counts_roundtrip(self):
        paths=[self.write(0,[[1,np.nan]]),self.write(1,[[1,1]])]
        for method,expected in [('mean',[[1,1]]),('sum',[[2,np.nan]])]:
            session=self.session(paths,images={'frames_per_merge':2,'merge_method':method},output=method)
            outcome=session.run('images');self.assertEqual(outcome.state,SectionState.COMPLETED,outcome.message)
            data=load_processed_images(self.root/method)
            np.testing.assert_allclose(data['images'][0],expected)
            np.testing.assert_array_equal(data['contributor_counts'][0]['valid_count'],[[2,1]])
            self.assertEqual(data['contributor_counts'][0]['nominal_count'],2)
            self.assertEqual(len(data['source_groups'][0]),2)
            self.assertTrue(all(source.get('sha256') for source in data['source_groups'][0]))
            self.assertEqual(data['times'],[None])

    def test_thickness_temporal_sum_blocks_before_derived_writes(self):
        paths=[self.write(0,[[10]]),self.write(1,[[20]])]
        session=self.session(paths,images={'frames_per_merge':2,'merge_method':'sum','quantity_kind':'calibrated_thickness','unit':'um'})
        outcome=ImageLoadSection().run
        with self.assertRaisesRegex(ValueError,'QUANTITY_REDUCER_INCOMPATIBLE'):
            outcome(session,session.section_config('images'))
        self.assertFalse((self.root/'result').exists())

    def test_actual_windows_merge_to_centroid_and_portable_unicode_copy(self):
        paths=[self.write(0,np.ones((2,2))*2),self.write(1,np.ones((2,2))*4)]
        windows=[[{'start':self.origin,'end':self.origin+timedelta(seconds=10)}],
            [{'start':self.origin+timedelta(seconds=20),'end':self.origin+timedelta(seconds=40)}]]
        state={'invalid':np.array([[True,False],[False,False]]),'imputed':np.array([[False,True],[False,False]]),'masked_out':np.zeros((2,2),bool)}
        session=self.session(paths,images={'frames_per_merge':2},states=[state,state],windows=windows)
        outcome=session.run('images');self.assertEqual(outcome.state,SectionState.COMPLETED,outcome.message)
        copied=self.root/'spaces and ünicode'/'portable';shutil.copytree(self.root/'result',copied)
        shutil.rmtree(self.source)
        data=load_processed_images(copied)
        self.assertAlmostEqual((data['times'][0]-self.origin).total_seconds(),21.666667,places=6)
        self.assertEqual(len(data['exposure_windows'][0]),2);self.assertEqual(data['quantity']['kind'],'reconstructed_counts')
        self.assertTrue(data['pixel_states'][0]['invalid'][0,0]);self.assertTrue(data['pixel_states'][0]['imputed'][0,1])
        payload=json.loads((copied/MANIFEST).read_text());self.assertEqual(payload['schema_version'],2)
        self.assertFalse(Path(payload['frames'][0]['support']['path']).is_absolute())
        self.assertEqual(payload['frames'][0]['count_window_binding']['derived_tiff_sha256'],payload['frames'][0]['sha256'])

    def test_support_corruption_is_detected_independently_of_tiff(self):
        session=self.session([self.write(0,[[1]])]);outcome=session.run('images')
        self.assertEqual(outcome.state,SectionState.COMPLETED,outcome.message)
        root=self.root/'result';payload=json.loads((root/MANIFEST).read_text())
        support=root/payload['frames'][0]['support']['path'];support.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'support changed'):
            load_processed_images(root)

    def test_required_snapshot_or_recipe_failure_leaves_no_final_manifest(self):
        paths=[self.write(0,[[1]])]
        for target in ('lumacam_pipeline.provenance.save_config','lumacam_pipeline.provenance.atomic_json'):
            # atomic_json is imported locally by record_success; patch module owner instead.
            actual='lumacam_pipeline.handover.atomic_json' if target.endswith('atomic_json') else target
            with self.subTest(target=target):
                session=self.session(paths,output=target.rsplit('.',1)[-1])
                with patch(actual,side_effect=OSError('synthetic required provenance failure')):
                    result=session.run('images')
                self.assertEqual(result.state,SectionState.FAILED)
                self.assertFalse((session.artifacts.require('results_dir')/MANIFEST).exists())

    def test_spatial_averaging_retains_missing_area_support_and_mask_area(self):
        image=np.full((10,10),2.);invalid=np.zeros((10,10),bool);invalid[0,0]=True
        path=self.write(0,image)
        for label,state in [('invalid',{'invalid':invalid}),('masked',{'masked_out':invalid})]:
            session=self.session([path],images={'spatial_pixel_merge':2,'quantity_kind':'calibrated_thickness','unit':'um'},states=[state],output=label)
            result=session.run('images');self.assertEqual(result.state,SectionState.COMPLETED,result.message)
            data=load_processed_images(self.root/label)
            table,_,columns,_=measure_stack(data['images'],data['times'],{'methods':['mean','area_normalized'],'electrode_area_mm2':100},
                pixel_size_um=data['pixel_size_um'],unit='um',pixel_states=data['pixel_states'])
            self.assertEqual(table['value'][0],2)
            if label=='invalid':
                self.assertTrue(np.isnan(table.iloc[0][columns['area_normalized']]))
                self.assertEqual(table.area_normalized_status[0],'INCOMPLETE_ROI_SUPPORT')
            else:
                self.assertAlmostEqual(table.iloc[0][columns['area_normalized']],1.98)
                self.assertEqual(table.geometric_masked_area_mm2[0],1)

    def test_repeat_publication_is_identical_and_failed_update_preserves_evidence(self):
        paths=[self.write(0,[[1,2]]),self.write(1,[[3,4]])]
        session=self.session(paths,images={'frames_per_merge':2})
        first=session.run('images');self.assertEqual(first.state,SectionState.COMPLETED,first.message)
        root=self.root/'result'
        before={path.relative_to(root):file_digest(path) for path in root.rglob('*') if path.is_file() and not path.name.endswith('.bak')}
        second=session.run('images');self.assertEqual(second.state,SectionState.COMPLETED,second.message)
        after={path.relative_to(root):file_digest(path) for path in root.rglob('*') if path.is_file() and not path.name.endswith('.bak')}
        self.assertEqual(before,after)
        # Required recipe save fails after the snapshot save; rollback restores both.
        session.config['images']['unit']='new display label'
        from lumacam_pipeline.provenance import record_success
        with patch('lumacam_pipeline.handover.atomic_json',side_effect=OSError('synthetic recipe save failure')):
            with self.assertRaisesRegex(OSError,'synthetic recipe'):
                record_success(session,'images')
        self.assertEqual(file_digest(root/'processing/config_used.ini'),before[Path('processing/config_used.ini')])
        self.assertEqual(file_digest(root/'processing/recipes.json'),before[Path('processing/recipes.json')])
        self.assertEqual(file_digest(root/MANIFEST),before[Path(MANIFEST)])
        self.assertEqual(len(load_processed_images(root)['images']),1)

    def test_required_provenance_hash_is_checked_on_portable_read(self):
        session=self.session([self.write(0,[[1]])]);result=session.run('images')
        self.assertEqual(result.state,SectionState.COMPLETED,result.message)
        (self.root/'result/processing/config_used.ini').write_text('changed')
        with self.assertRaisesRegex(ValueError,'Required processing provenance changed'):
            load_processed_images(self.root/'result')

    def test_quality_uses_the_same_imputed_and_invalid_eligibility(self):
        path=self.write(0,[[2,100,1000]])
        session=self.session([path],states=[{'invalid':np.array([[False,False,True]]),'imputed':np.array([[False,True,False]])}])
        result=session.run('images');self.assertEqual(result.state,SectionState.COMPLETED,result.message)
        session.config['image_measurements']={'include_imputed':False}
        quality=ImageQualitySection().run(session,{})
        row=quality.outputs['frame_quality_table'].iloc[0]
        self.assertEqual(row.roi_mean,2);self.assertEqual(row.eligible_pixels,1)
        self.assertAlmostEqual(row.nominal_support_fraction,1/3)


if __name__=='__main__':unittest.main()
