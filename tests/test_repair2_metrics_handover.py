"""Reviewed parameter parity and portable source-content provenance counterexamples."""
from datetime import datetime,timedelta,timezone
import json
import io
from contextlib import redirect_stdout
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import tifffile

from lumacam_pipeline.catalog import require_valid_config,pattern_options,setting_catalog
from lumacam_pipeline.config import load_config,migration_preview,save_config
from lumacam_pipeline.evidence_graph import collect_result_evidence,collect_profile_evidence,relevant_settings
from lumacam_pipeline.handover import (MANIFEST,atomic_json,file_digest,load_processed_images,
    publish_processed_dataset,read_pixel_states)
from lumacam_pipeline.inhomogeneity import measure_pattern
from lumacam_pipeline.measurements import measure_stack,region_mask
from lumacam_pipeline.quality import ImageQualitySection
from lumacam_pipeline.reports import create_report
from lumacam_pipeline.section import PipelineSession,SectionState
from lumacam_pipeline.visualization import open_visualization


class MetricsHandoverRepairTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);self.start=datetime(2026,1,1,tzinfo=timezone.utc)

    def test_geometry_canonical_alias_catalog_and_actual_metrics(self):
        yy,xx=np.indices((21,21));radius=np.hypot(xx-10,yy-10);image=radius**2
        measurement={'region':'circle','roi':{'x0':10,'y0':10,'r0':9}}
        values=[]
        for inner,outer in ((.3,.8),(.6,.9)):
            canonical={'centre_radius_fraction':inner,'edge_start_fraction':outer}
            aliases={'inner_fraction':inner,'outer_fraction':outer}
            require_valid_config({'inhomogeneity':canonical});require_valid_config({'inhomogeneity':aliases})
            actual=measure_pattern([image],[None],measurement,canonical).iloc[0]
            equivalent=measure_pattern([image],[None],measurement,aliases).iloc[0]
            expected=image[(radius<=9)&(radius>=outer*9)].mean()-image[radius<=inner*9].mean()
            self.assertAlmostEqual(actual.edge_minus_centre,expected)
            self.assertEqual(actual.edge_minus_centre,equivalent.edge_minus_centre)
            self.assertEqual(actual.centre_radius_fraction,inner);values.append(actual.edge_minus_centre)
            self.assertEqual(relevant_settings({'inhomogeneity':canonical},'inhomogeneity'),
                relevant_settings({'inhomogeneity':aliases},'inhomogeneity'))
        self.assertNotEqual(values[0],values[1])
        legacy=self.root/'legacy.ini';legacy.write_text('[pipeline]\npreset=exsitu\n[inhomogeneity]\ncentre_radius_fraction=0.3\nedge_start_fraction=0.8\n')
        self.assertEqual(load_config(legacy)[1]['inhomogeneity']['centre_radius_fraction'],.3)
        self.assertTrue(migration_preview(legacy)['migration_required'])
        with self.assertRaisesRegex(ValueError,'PARAMETER_ALIAS_CONFLICT'):
            require_valid_config({'inhomogeneity':{'centre_radius_fraction':.3,'inner_fraction':.4}})

    def test_noise_floor_is_explicit_signal_floor_alias_not_a_new_estimator(self):
        image=np.array([[.1,.2]])
        baseline=measure_pattern([image],[None],{}).iloc[0]
        self.assertTrue(np.isfinite(baseline.cv))
        for options in ({'noise_floor':.2},{'min_mean_signal':.2}):
            require_valid_config({'inhomogeneity':options})
            actual=measure_pattern([image],[None],{},options).iloc[0]
            self.assertTrue(np.isnan(actual.cv));self.assertEqual(actual['mean'],baseline['mean'])
            self.assertEqual(actual.p90_minus_p10,baseline.p90_minus_p10)
            self.assertEqual(actual.min_mean_signal,.2)
        with self.assertRaisesRegex(ValueError,'PARAMETER_ALIAS_CONFLICT'):
            pattern_options({'noise_floor':.1,'min_mean_signal':.2})
        with self.assertRaisesRegex(ValueError,'PATTERN_FLOOR_INVALID'):
            require_valid_config({'inhomogeneity':{'noise_floor':-1}})

    def test_entrypoint_alias_is_not_shadowed_by_canonical_defaults(self):
        yy,xx=np.indices((21,21));image=np.hypot(xx-10,yy-10)**2
        source=self.root/'images';source.mkdir();tifffile.imwrite(source/'one.tiff',image,metadata=None)
        view=open_visualization(source,config={'reports':{'enabled':False},'input':{'quantity_kind':'generic_signal'},
            'image_measurements':{'region':'circle','roi':{'x0':10,'y0':10,'r0':9}},
            'inhomogeneity':{'inner_fraction':.3,'outer_fraction':.8,'dpi':40}})
        first=view.run('inhomogeneity');self.assertEqual(first.state,SectionState.COMPLETED,first.message)
        a=view.artifacts.require('inhomogeneity_table').iloc[0]
        self.assertEqual(a.centre_radius_fraction,.3)
        view.configure('inhomogeneity',inner_fraction=.6,outer_fraction=.9)
        second=view.run('inhomogeneity');self.assertEqual(second.state,SectionState.COMPLETED,second.message)
        b=view.artifacts.require('inhomogeneity_table').iloc[0]
        self.assertEqual(b.centre_radius_fraction,.6);self.assertNotEqual(a.edge_minus_centre,b.edge_minus_centre)

    def test_explicit_boolean_mask_changes_support_and_area_without_renormalizing(self):
        image=np.full((10,10),2.);image[0,0]=1000.
        mask=np.ones((10,10),bool);mask[0,0]=False
        config={'mask':mask.tolist(),'methods':['mean','area_normalized'],'electrode_area_mm2':100}
        require_valid_config({'image_measurements':config})
        table,used_mask,columns,_=measure_stack([image],[None],config,pixel_size_um=1000,unit='um')
        self.assertEqual(used_mask.sum(),99)
        self.assertEqual(table['value'][0],2);self.assertEqual(table.nominal_roi_pixels[0],100)
        self.assertEqual(table.masked_pixels[0],1);self.assertEqual(table.eligible_pixels[0],99)
        self.assertAlmostEqual(table[columns['area_normalized']][0],1.98)
        self.assertEqual(measure_pattern([image],[None],config)['mean'][0],2)
        self.assertEqual(region_mask(image.shape,config).sum(),99)
        for malformed in ('mask.npy',[[1,0]],{'include':[True]}):
            with self.subTest(mask=malformed),self.assertRaisesRegex(ValueError,'MEASUREMENT_MASK_INVALID|INVALID_TYPE'):
                require_valid_config({'image_measurements':{'mask':malformed}})
        with self.assertRaisesRegex(ValueError,'MEASUREMENT_MASK_INVALID'):
            region_mask((2,2),{'mask':[[True,False]]})

    def quality(self,image,options,measurement=None,state=None):
        target=self.root/('quality_'+str(len(list(self.root.glob('quality_*')))))
        session=PipelineSession([],{'image_measurements':measurement or {}})
        for key,value in {'image_stack':[np.asarray(image,float)],'image_times':[None],'results_dir':target,
            'image_pixel_states':[state or {}]}.items():session.artifacts.put(key,value,'fixture')
        return ImageQualitySection().run(session,options).outputs['frame_quality_table'].iloc[0]

    def test_quality_overrides_and_zero_policy_have_effect(self):
        require_valid_config({'quality':{'include_imputed':None,'zero_policy':None}})
        state={'imputed':np.array([[False,True]])}
        included=self.quality([[2,100]],{'include_imputed':True},{'include_imputed':False},state)
        excluded=self.quality([[2,100]],{'include_imputed':False},{'include_imputed':True},state)
        inherited=self.quality([[2,100]],{}, {'include_imputed':False},state)
        self.assertEqual(included.roi_mean,51);self.assertEqual(excluded.roi_mean,2);self.assertEqual(inherited.roi_mean,2)
        zero=self.quality([[0,0]],{'zero_policy':'valid'})
        legacy=self.quality([[0,0]],{'zero_policy':'legacy_zero_invalid'})
        self.assertEqual(zero.roi_mean,0);self.assertEqual(zero.eligible_pixels,2)
        self.assertTrue(np.isnan(legacy.roi_mean));self.assertEqual(legacy.eligible_pixels,0)
        self.assertIn('LEGACY_ZERO_INVALID',legacy.quality_flags)
        self.assertEqual(setting_catalog()['image_measurements.mask']['type'],'array')

    def published(self,name='result'):
        proposal=self.root/'proposal';inputs=proposal/'reduced/data';inputs.mkdir(parents=True,exist_ok=True)
        raw=inputs/'sample.tiff';reference=inputs/'reference.tiff'
        for path,value in ((raw,10.),(reference,5.)):
            if not path.exists():tifffile.imwrite(path,np.full((4,4),value,np.float32),metadata=None)
        target=proposal/'reduced/analysis'/name;target.mkdir(parents=True)
        bg=target/'processing/background.tiff';bg.parent.mkdir()
        tifffile.imwrite(bg,np.full((4,4),.5,np.float32),metadata=None)
        image=tifffile.imread(raw)/tifffile.imread(reference)-tifffile.imread(bg)
        config={'workflow':{'scientific_policy':'v3','role':'processing'},'project':{'data_path':str(proposal),'variant':'v'},
            'corrections':{'enabled':True,'reference_dir':str(reference)},'background':{'enabled':True,'source_mode':'first_frames','n_images':1},
            'images':{'unit':'1','quantity_kind':'reference_ratio','frames_per_merge':1}}
        session=PipelineSession([],config,preset='exsitu')
        content=[{'role':role,'path':str(path),'sha256':file_digest(path)} for role,path in
            (('raw_sample',raw),('raw_reference',reference),('prepared_background',bg))]
        basis={'reference_image_sha256':file_digest(reference),'reference_identity':file_digest(reference),'normalization_basis':'declared synthetic ratio'}
        for key,value in {'results_dir':target,'image_stack':[image],'image_times':[self.start],'image_paths':[raw],
            'experiment':'sample','image_quantity':{'kind':'reference_ratio','unit':'1'},'source_content_records':content,
            'background_path':bg,'normalization_basis':basis}.items():session.artifacts.put(key,value,'fixture')
        save_config(target/'processing/config_used.ini','exsitu',config);atomic_json(target/'processing/recipes.json',{'images':{'operation':'synthetic ratio minus fixed BG'}})
        publish_processed_dataset(session)
        return session,target,raw,reference,bg

    def test_manifest_binds_used_inputs_normalization_and_first_frame_background(self):
        session,target,raw,reference,bg=self.published()
        payload=json.loads((target/MANIFEST).read_text())
        self.assertEqual(payload['normalization_basis']['reference_image_sha256'],file_digest(reference))
        roles={row['role']:row for row in payload['source_dependencies']}
        self.assertEqual(roles['raw_sample']['sha256'],file_digest(raw))
        self.assertEqual(roles['raw_reference']['sha256'],file_digest(reference))
        self.assertTrue(roles['prepared_background']['required'])
        self.assertIn('processing/background.tiff',[row['path'] for row in payload['required_provenance'].values()])
        self.assertFalse(Path(roles['raw_reference']['path']).is_absolute())
        view=open_visualization(target,config={'reports':{'enabled':False}})
        self.assertEqual(view.run('image_measurements').state,SectionState.COMPLETED)
        profile=view.artifacts.require('results_dir')
        for path in (raw,reference,bg):
            old=path.read_bytes();path.write_bytes(old+b'changed')
            graph=collect_result_evidence(target)
            self.assertTrue(any(row['status']=='stale' for row in graph['artifacts'].values()))
            self.assertTrue(any(row['status']=='stale' for row in collect_profile_evidence(profile)['artifacts'].values()))
            path.write_bytes(old)
        self.assertTrue(all(row['status']=='current' for row in collect_result_evidence(target)['artifacts'].values()))

    def test_same_path_different_reference_content_has_distinct_recorded_identity(self):
        _,first,_,reference,_=self.published('first')
        first_payload=json.loads((first/MANIFEST).read_text())
        tifffile.imwrite(reference,np.full((4,4),10,np.float32),metadata=None)
        _,second,_,_,_=self.published('second')
        second_payload=json.loads((second/MANIFEST).read_text())
        self.assertNotEqual(first_payload['normalization_basis']['reference_image_sha256'],second_payload['normalization_basis']['reference_image_sha256'])
        self.assertNotEqual(first_payload['dataset_id'],second_payload['dataset_id'])
        self.assertTrue(any(row['status']=='stale' for row in collect_result_evidence(first)['artifacts'].values()))

    def test_whole_proposal_and_standalone_result_remain_portable(self):
        _,target,_,_,_=self.published()
        proposal=self.root/'proposal';moved=self.root/'moved';shutil.copytree(proposal,moved)
        relocated=moved/target.relative_to(proposal);shutil.rmtree(proposal)
        data=load_processed_images(relocated,scientific_policy='v3')
        self.assertTrue(all(row['status']=='current' for row in data['source_dependency_status']))
        standalone=self.root/'standalone';shutil.copytree(relocated,standalone);shutil.rmtree(moved)
        copied=load_processed_images(standalone,scientific_policy='v3')
        self.assertTrue(any(row['status']=='unavailable' and not row['required'] for row in copied['source_dependency_status']))
        view=open_visualization(standalone,config={'reports':{'enabled':False}})
        outcome=view.run('image_measurements');self.assertEqual(outcome.state,SectionState.COMPLETED,outcome.message)
        graph=collect_profile_evidence(view.artifacts.require('results_dir'))
        self.assertTrue(all(row['status']=='current' for row in graph['artifacts'].values()))
        self.assertTrue(any(row.get('unavailable_inputs') for row in graph['artifacts'].values()))
        self.assertIn('ARCHIVED_UPSTREAM_INPUT_UNAVAILABLE',create_report(standalone)['markdown'].read_text())

    def test_changed_after_read_blocks_publication_and_required_bg_tamper_blocks_load(self):
        session,target,raw,_,bg=self.published()
        old_manifest=(target/MANIFEST).read_bytes();raw.write_bytes(raw.read_bytes()+b'changed')
        with self.assertRaisesRegex(ValueError,'SOURCE_CONTENT_CHANGED'):publish_processed_dataset(session)
        self.assertEqual((target/MANIFEST).read_bytes(),old_manifest)
        bg.write_bytes(bg.read_bytes()+b'changed')
        with self.assertRaisesRegex(ValueError,'Required processing provenance'):load_processed_images(target)

    def test_shared_sidecar_reader_and_counts_remain_separate(self):
        path=self.root/'input.tiff';image=np.array([[0.,2.]])
        tifffile.imwrite(path,image)
        np.savez_compressed(str(path)+'.validity.npz',invalid=np.array([[True,False]]),imputed=np.array([[False,True]]),
            masked_out=np.zeros((1,2),bool),reason_missing=np.array([[True,False]]),imputed_count=np.array([[0,1]]))
        state=read_pixel_states(path,image)
        self.assertTrue(state['invalid'][0,0]);self.assertTrue(state['imputed'][0,1]);self.assertIn('reason_missing',state)
        self.assertNotIn('imputed_count',state)
        np.savez_compressed(str(path)+'.validity.npz',invalid=np.array([[1,0]]))
        with self.assertRaisesRegex(ValueError,'SOURCE_STATE_INVALID'):read_pixel_states(path,image)

    def test_legacy_manifest_naive_times_require_timezone_and_fold(self):
        root=self.root/'legacy_result';root.mkdir();image=root/'frame.tiff';tifffile.imwrite(image,np.ones((2,2)))
        payload={'schema_version':1,'frame_count':1,'frames':[{'path':'frame.tiff','timestamp':'2026-10-25T02:30:00',
            'exposure_start_utc':'2026-10-25T02:29:00','exposure_end_utc':'2026-10-25T02:31:00'}]}
        atomic_json(root/MANIFEST,payload)
        with self.assertRaisesRegex(ValueError,'TIMEZONE_REQUIRED'):load_processed_images(root)
        with self.assertRaisesRegex(ValueError,'DST_AMBIGUOUS'):load_processed_images(root,timestamp_timezone='Europe/Zurich')
        loaded=load_processed_images(root,timestamp_timezone='Europe/Zurich',timestamp_folds={0:1})
        self.assertEqual(loaded['times'][0],datetime(2026,10,25,1,30,tzinfo=timezone.utc))
        self.assertIsNotNone(loaded['timestamp_provenance'][0])
        payload['frames'][0].update(timestamp='2026-01-01T00:00:00+00:00',exposure_start_utc=None,exposure_end_utc=None)
        atomic_json(root/MANIFEST,payload)
        self.assertEqual(load_processed_images(root)['times'][0],self.start)
        payload['frames'][0]['timestamp']=None;atomic_json(root/MANIFEST,payload)
        self.assertEqual(load_processed_images(root)['times'],[None])

    def test_requested_unavailable_recipe_movie_is_nonzero_and_preserves_products(self):
        from lumacam_pipeline.synthetic_recipes import create_recipes,main
        fixture=create_recipes(self.root/'recipes');captured=io.StringIO()
        with patch('shutil.which',return_value=None),redirect_stdout(captured):
            status=main(['run','--root',str(fixture),'--family','portable','--variant','tiff','--video'])
        self.assertEqual(status,1,captured.getvalue());record=json.loads(captured.getvalue())
        self.assertFalse(record['valid']);self.assertEqual(record['delivery_status'],'incomplete')
        self.assertEqual(record['video']['status'],'unavailable')
        self.assertTrue(Path(record['record_path']).is_file())
        self.assertTrue(Path(record['outputs'][0]['overview_pdf']).is_file())
        self.assertIn('unavailable',Path(record['outputs'][0]['overview_md']).read_text())

    def test_exsitu_video_request_is_explicitly_inapplicable(self):
        from lumacam_pipeline.synthetic_recipes import create_recipes,run_recipe
        fixture=create_recipes(self.root/'recipes')
        with redirect_stdout(io.StringIO()):record=run_recipe(fixture,'exsitu','shared',video=True)
        self.assertTrue(record['video']['requested'])
        self.assertEqual(record['video']['status'],'not_applicable_processing_recipe')
        self.assertIn('separate analysis profile',record['video']['reason'])
        self.assertTrue(record['outputs']);self.assertTrue(record['valid'])


if __name__=='__main__':unittest.main()
