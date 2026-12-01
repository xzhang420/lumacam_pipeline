"""Falsifying repairs for derived inventories, report facts and optional media."""
from datetime import datetime,timedelta,timezone
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import tifffile

from lumacam_pipeline.config import load_config,save_config
from lumacam_pipeline.evidence_graph import collect_profile_evidence
from lumacam_pipeline.handover import MANIFEST,atomic_json,file_digest,load_processed_images,publish_processed_dataset
from lumacam_pipeline.processed_variant import derive_background_variant
from lumacam_pipeline.reports import create_report
from lumacam_pipeline.section import PipelineSession,SectionState
from lumacam_pipeline.sections.images import AveragingSection
from lumacam_pipeline.visualization import open_visualization


class RepairReportsHandoverTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);self.origin=datetime(2026,1,1,tzinfo=timezone.utc)

    def processed(self,name='source',*,kind='reference_ratio',unit='1',partial=False,settings=None):
        root=self.root/name;root.mkdir()
        paths=[];images=[]
        for index in range(2):
            path=root/f'original{index}.tiff';image=np.full((8,8),index+1,np.float32)
            tifffile.imwrite(path,image,metadata=None);paths.append(path);images.append(image)
        config={'workflow':{'role':'processing','scientific_policy':'v3'},
            'project':{'variant':'synthetic'},'reports':{'enabled':False},
            'corrections':{'enabled':False},'background':{'enabled':False},
            'images':{'unit':unit,'quantity_kind':kind,'pixel_size_um':1000,'spatial_pixel_merge':1},
            'average':{'method':'mean','collect_in_proposal':False}}
        for section,values in (settings or {}).items():config.setdefault(section,{}).update(values)
        session=PipelineSession([AveragingSection()],config,preset='exsitu')
        state={'invalid':np.zeros((8,8),bool),'imputed':np.zeros((8,8),bool),'masked_out':np.zeros((8,8),bool),
            'reason_source_missing':np.zeros((8,8),bool),'incomplete_area_support':np.zeros((8,8),bool)}
        state['invalid'][0,0]=True;state['reason_source_missing'][0,0]=True
        state['imputed'][0,1]=True
        if config['images'].get('white_spot_enabled'):
            state['imputed_white_spot']=state['imputed'].copy()
        count={'nominal_count':2,'valid_count':np.where(state['invalid'],0,2),'imputed_count':state['imputed'].astype(int)}
        selected=[str(path) for path in paths]+([str(root/'missing.tiff')] if partial else [])
        inventory={'selected_sources':selected,'successful_sources':[str(path) for path in paths],
            'failed_sources':[{'source':str(root/'missing.tiff'),'reason':'synthetic unreadable source','code':'IMAGE_READ_FAILED'}] if partial else [],
            'status':'incomplete' if partial else 'complete','allow_partial':partial,'publication_allowed':True}
        values={'results_dir':root,'image_stack':images,'image_times':[self.origin+timedelta(seconds=i*60) for i in range(2)],
            'image_paths':paths,'experiment':'sample','image_quantity':{'kind':kind,'unit':unit},
            'source_inventory':inventory,'image_pixel_states':[state,state],
            'image_contributor_counts':[count,count],'nci_calibrated':kind=='calibrated_thickness',
            'source_tiff_count':len(selected),
            'image_exposure_windows':[[{'start':self.origin+timedelta(seconds=i*60),'end':self.origin+timedelta(seconds=i*60+10)}] for i in range(2)]}
        for key,value in values.items():session.artifacts.put(key,value,'fixture')
        save_config(root/'processing/config_used.ini','exsitu',config)
        atomic_json(root/'processing/recipes.json',{'images':{'settings':config['images']}})
        publish_processed_dataset(session)
        return session,root

    def background(self):
        path=self.root/'background.tiff';tifffile.imwrite(path,np.full((8,8),.5,np.float32));return path

    def derive(self,source,background,name='derived',**options):
        return derive_background_variant(source,background,self.root/name,experiment='sample',variant='bg_subtracted',
            strict_contract=True,background_basis={'compatible':True,'quantity_kind':'reference_ratio','unit':'1',
                'basis':'Synthetic author confirms the identical reference and exposure normalization'},**options)

    def test_partial_derivation_preserves_exact_quantity_inventory_support_windows(self):
        _,source=self.processed(partial=True);background=self.background()
        before={path:file_digest(path) for path in [background,*source.rglob('*')] if path.is_file()}
        derived=self.derive(source,background);data=load_processed_images(derived,scientific_policy='v3')
        original=load_processed_images(source,scientific_policy='v3')
        self.assertNotIn('imputed_count',original['pixel_states'][0])
        self.assertEqual(data['status'],'incomplete');self.assertEqual(data['quantity'],{'kind':'reference_ratio','unit':'1'})
        self.assertFalse(data['nci_calibrated']);self.assertEqual(data['unit'],'1')
        self.assertEqual(data['source_inventory']['selected_sources'],original['source_inventory']['selected_sources'])
        self.assertEqual(data['source_inventory']['failed_sources'],original['source_inventory']['failed_sources'])
        self.assertEqual(data['source_inventory']['upstream_dataset_id'],original['dataset_id'])
        self.assertEqual(data['source_inventory']['derived_frame_sources'],original['records'])
        self.assertEqual(data['exposure_windows'],original['exposure_windows'])
        for index in range(2):
            np.testing.assert_allclose(data['images'][index],original['images'][index]-.5,equal_nan=True)
            np.testing.assert_array_equal(data['pixel_states'][index]['reason_source_missing'],original['pixel_states'][index]['reason_source_missing'])
            np.testing.assert_array_equal(data['contributor_counts'][index]['valid_count'],original['contributor_counts'][index]['valid_count'])
            np.testing.assert_array_equal(data['contributor_counts'][index]['imputed_count'],original['contributor_counts'][index]['imputed_count'])
            self.assertEqual(data['contributor_counts'][index]['nominal_count'],2)
        self.assertEqual(before,{path:file_digest(path) for path in before})
        text=create_report(derived)['markdown'].read_text()
        self.assertIn('INCOMPLETE_DATASET',text)
        self.assertIn('Prepared background normalization basis',text)
        manifest=json.loads((derived/MANIFEST).read_text())
        self.assertIn('derivation',manifest['required_provenance']);self.assertIn('prepared_background',manifest['required_provenance'])
        self.assertIn('processed_variant.py',manifest['producing_code']['sha256'])
        (derived/'processing/background.tiff').write_bytes(b'changed background')
        with self.assertRaisesRegex(ValueError,'Required processing provenance'):
            load_processed_images(derived)

    def test_calibrated_unit_is_inherited_and_ratio_is_never_promoted_by_unit(self):
        _,calibrated=self.processed('calibrated',kind='calibrated_thickness',unit='um')
        result=derive_background_variant(calibrated,self.background(),self.root/'calibrated_derived',experiment='s',variant='bg',
            strict_contract=True,background_basis='Synthetic author confirms the same calibrated micrometre normalization basis.')
        data=load_processed_images(result,scientific_policy='v3')
        self.assertEqual(data['unit'],'um');self.assertTrue(data['nci_calibrated']);self.assertEqual(data['quantity']['kind'],'calibrated_thickness')
        _,ratio=self.processed('ratio')
        with self.assertRaisesRegex(ValueError,'QUANTITY_UNIT_CONFLICT'):
            self.derive(ratio,self.background(),'conflicting',unit='um')
        self.assertFalse((self.root/'conflicting').exists())
        _,ratio_um=self.processed('ratio_um',unit='um')
        result=derive_background_variant(ratio_um,self.background(),self.root/'ratio_um_derived',experiment='s',variant='bg',
            unit='um',strict_contract=True,background_basis='Declared compatible ratio basis; unit label retained from source metadata.')
        self.assertEqual(load_processed_images(result)['quantity']['kind'],'reference_ratio')

    def test_derivation_preserves_historical_white_spot_states(self):
        _, source = self.processed(settings={'images': {'white_spot_enabled': True}})
        before = load_processed_images(source, scientific_policy='v3')
        derived = self.derive(source, self.background())
        after = load_processed_images(derived, scientific_policy='v3')
        for original, current in zip(before['pixel_states'], after['pixel_states']):
            self.assertTrue(original['imputed_white_spot'][0, 1])
            np.testing.assert_array_equal(current['imputed_white_spot'], original['imputed_white_spot'])
        _, saved = load_config(derived/'processing/config_used.ini')
        self.assertFalse(saved['images']['camera_hot_pixel_enabled'])
        self.assertNotIn('white_spot_enabled', saved['images'])

    def test_absent_or_incompatible_background_basis_fails_before_writes(self):
        _,source=self.processed();background=self.background()
        for index,basis in enumerate((None,'',{}, {'compatible':True,'quantity_kind':'calibrated_thickness','unit':'um','basis':'wrong quantity'})):
            target=self.root/f'blocked_{index}'
            with self.subTest(basis=basis),self.assertRaisesRegex(ValueError,'PREPARED_BACKGROUND_BASIS_REQUIRED'):
                derive_background_variant(source,background,target,experiment='s',variant='bg',strict_contract=True,background_basis=basis)
            self.assertFalse(target.exists())

    def test_background_support_is_preserved_as_missing_or_imputed(self):
        _,source=self.processed();background=self.background()
        invalid=np.zeros((8,8),bool);invalid[1,1]=True
        imputed=np.zeros((8,8),bool);imputed[2,2]=True
        incomplete=np.zeros((8,8),bool);incomplete[3,3]=True
        np.savez_compressed(str(background)+'.validity.npz',invalid=invalid,imputed=imputed,
            masked_out=np.zeros((8,8),bool),incomplete_area_support=incomplete)
        target=self.derive(source,background);data=load_processed_images(target)
        self.assertTrue(np.isnan(data['images'][0][1,1]))
        self.assertTrue(data['pixel_states'][0]['reason_PREPARED_BACKGROUND_INVALID'][1,1])
        self.assertTrue(data['pixel_states'][0]['imputed'][2,2])
        self.assertTrue(data['pixel_states'][0]['incomplete_area_support'][3,3])
        self.assertEqual(data['contributor_counts'][0]['imputed_count'][2,2],2)

    def test_processing_report_names_actual_background_crop_and_clipping(self):
        _,source=self.processed(settings={'background':{'enabled':True,'source_mode':'first_frames','n_images':2,'clip_negatives':True},
            'images':{'crop_roi':{'x0':4,'y0':4,'r0':3}}})
        text=create_report(source)['markdown'].read_text()
        for phrase in ('source_mode=first_frames','n_images=2','clip_negatives=True','crop_roi=','NEGATIVE_VALUES_CLIPPED'):
            self.assertIn(phrase,text)

    def test_later_unrelated_average_keeps_frame_claim_current_but_recipe_changes_do_not(self):
        processing,source=self.processed()
        view=open_visualization(source,config={'reports':{'enabled':False}})
        outcome=view.run('image_measurements');self.assertEqual(outcome.state,SectionState.COMPLETED,outcome.message)
        root=view.artifacts.require('results_dir')
        graph=collect_profile_evidence(root);before_ids=set(graph['artifacts'])
        self.assertTrue(all(item['status']=='current' for item in graph['artifacts'].values()))
        before_manifest=file_digest(source/MANIFEST)
        outcome=processing.run('average');self.assertEqual(outcome.state,SectionState.COMPLETED,outcome.message)
        self.assertNotEqual(before_manifest,file_digest(source/MANIFEST))
        graph=collect_profile_evidence(root)
        self.assertEqual(set(graph['artifacts']),before_ids)
        self.assertTrue(all(item['status']=='current' for item in graph['artifacts'].values()),graph)
        # Numerical processing configuration remains relevant even if a TIFF is
        # unchanged; suppressing unrelated average changes cannot hide this.
        snapshot=source/'processing/config_used.ini'
        preset,config=load_config(snapshot)
        config['images']['crop_roi']={'x0':4,'y0':4,'r0':2};save_config(snapshot,preset,config)
        self.assertTrue(any(item['status']=='stale' for item in collect_profile_evidence(root)['artifacts'].values()))

    def test_combined_movie_with_no_path_ffmpeg_persists_unavailable_and_keeps_measurements(self):
        _,source=self.processed()
        view=open_visualization(source,config={'reports':{'enabled':False}})
        self.assertEqual(view.run('image_measurements').state,SectionState.COMPLETED)
        times=view.artifacts.require('image_times')
        view.artifacts.put('echem_times',times,'fixture');view.artifacts.put('echem_potential',np.array([0.,1.]),'fixture')
        view.configure('combined_video',enabled=True,thickness_traces='nci')
        with patch('shutil.which',return_value=None),patch('lumacam_pipeline.sections.outputs.backends.nci_plots') as backend:
            outcome=view.run('combined_video')
        self.assertEqual(outcome.state,SectionState.FAILED);self.assertEqual(outcome.metadata['movie_status'],'unavailable')
        self.assertEqual(outcome.metadata['deliverable_status'],'incomplete');backend.assert_not_called()
        row=json.loads(outcome.outputs['combined_video_status_path'].read_text())
        self.assertTrue(row['requested']);self.assertEqual(row['status'],'unavailable')
        self.assertTrue(view.artifacts.has('image_metric_values'))
        text=create_report(view.artifacts.require('results_dir'))['markdown'].read_text()
        self.assertIn('unavailable',text);self.assertIn('FFmpeg',text)

    def test_generic_report_uses_signal_and_measurement_region_labels(self):
        _,source=self.processed(kind='generic_signal',unit='counts')
        view=open_visualization(source,config={'reports':{'enabled':False}})
        view.configure('image_measurements',region='circle',roi={'x0':4,'y0':4,'r0':3})
        for action in ('image_measurements','quality','inhomogeneity'):
            outcome=view.run(action);self.assertEqual(outcome.state,SectionState.COMPLETED,outcome.message)
        text=create_report(view.artifacts.require('results_dir'))['markdown'].read_text()
        self.assertIn('Spatial signal variation',text)
        self.assertIn('Measurement-region boundary',text)
        self.assertNotIn('Plating pattern variation',text)
        self.assertNotIn('Radial deposition profiles',text)
        self.assertNotIn('Electrode boundary',text)
        self.assertNotIn('electrode_area_mm2=',text)


if __name__=='__main__':unittest.main()
