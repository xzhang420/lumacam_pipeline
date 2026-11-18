"""Analytical reducer, support and signed-metric checks for specification v3."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import tifffile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from lumacam_pipeline.reducers import reduce_stack
from lumacam_pipeline.measurements import measure_stack
from lumacam_pipeline.inhomogeneity import measure_pattern, spatial_diagnostics
from lumacam_pipeline.legacy_backend.operando_plots import (merge_images_by_frame_count,
    merge_images_by_time,calculate_plating_metrics)
from lumacam_pipeline.processed_variant import derive_background_variant
from lumacam_pipeline.handover import load_processed_images, file_digest


class ReducerTests(unittest.TestCase):
    def test_median_is_not_mean_for_timed_or_untimed_groups(self):
        t=datetime(2026,1,1,tzinfo=timezone.utc)
        times=[t+timedelta(seconds=30*i) for i in range(3)]
        arrays=[np.full((2,2),v) for v in [0,0,9]]
        for method,expected in [('median',0),('mean',3),('sum',9)]:
            _,untimed=merge_images_by_frame_count(times,arrays,3,method)
            _,timed=merge_images_by_time(times,arrays,2,method)
            np.testing.assert_allclose(untimed[0],expected);np.testing.assert_allclose(timed[0],expected)
            np.testing.assert_array_equal(timed[0].valid_contributor_count,np.full((2,2),3))
            self.assertEqual(untimed[0].nominal_contributor_count,3)

    def test_strict_partial_sum_and_all_missing_are_missing_with_counts(self):
        stack=np.array([[[1,np.nan,np.nan]],[[1,1,np.nan]]])
        summed=reduce_stack(stack,'sum');mean=reduce_stack(stack,'mean')
        np.testing.assert_allclose(summed.values,[[2,np.nan,np.nan]])
        np.testing.assert_allclose(mean.values,[[1,1,np.nan]])
        np.testing.assert_array_equal(summed.valid_count,[[2,1,0]])
        np.testing.assert_array_equal(mean.valid_count,[[2,1,0]])
        self.assertEqual(summed.nominal_count,2)

    def test_explicit_eligibility_imputation_and_quantity_restrictions(self):
        result=reduce_stack([[[1,2]],[[3,4]]],eligible=[[[True,False]],[[True,True]]],
            imputed=[[[False,False]],[[True,True]]])
        np.testing.assert_allclose(result.values,[[2,4]])
        np.testing.assert_array_equal(result.imputed_count,[[1,1]])
        for kind in ('calibrated_thickness','reference_ratio','generic_signal','unknown',None):
            with self.subTest(kind=kind),self.assertRaisesRegex(ValueError,'QUANTITY_REDUCER_INCOMPATIBLE'):
                reduce_stack([[[1]],[[2]]],'sum',quantity_kind=kind,strict_quantity=True)
        self.assertEqual(reduce_stack([[[1]],[[2]]],'sum',quantity_kind='normalized_counts',strict_quantity=True).values[0,0],3)

    def test_exposure_centroid_uses_contributing_duration_not_span(self):
        t=datetime(2026,1,1,tzinfo=timezone.utc)
        windows=[[{'start':t,'end':t+timedelta(seconds=10)}],
                 [{'start':t+timedelta(seconds=20),'end':t+timedelta(seconds=40)}]]
        times,images=merge_images_by_frame_count([t,t+timedelta(seconds=30)],[np.ones((1,1))]*2,2,
            exposure_windows=windows,timestamp_policy='exposure_centroid')
        self.assertAlmostEqual((times[0]-t).total_seconds(),21.666667,places=6)
        with self.assertRaisesRegex(ValueError,'EXPOSURE_WEIGHTS_REQUIRED'):
            merge_images_by_frame_count([t,t],[np.ones((1,1))]*2,2,timestamp_policy='exposure_centroid')
        times,_=merge_images_by_frame_count([t,t+timedelta(seconds=30)],[np.ones((1,1))]*2,2,
            exposure_weights=[1,2],timestamp_policy='exposure_centroid')
        self.assertEqual((times[0]-t).total_seconds(),20)
        times,_=merge_images_by_frame_count([None,None],[np.ones((1,1))]*2,2,timestamp_policy='index')
        self.assertEqual(times,[None])


class MetricsTests(unittest.TestCase):
    def test_signed_linear_percentiles_and_explicit_coverage_denominator(self):
        table=measure_pattern([np.array([[-1,0,1,np.nan]])],[None],{}, {'active_threshold':.5})
        row=table.iloc[0]
        self.assertEqual(row['mean'],0);self.assertAlmostEqual(row.p90_minus_p10,1.6)
        self.assertEqual(row.percentile_method,'linear');self.assertEqual(row.metric_family,'signed_primary')
        self.assertTrue(np.isnan(row.cv));self.assertAlmostEqual(row.coverage_fraction,1/3)
        self.assertEqual(row.cv_active,0);self.assertEqual(row.nominal_support_fraction,.75)
        self.assertIn('nonfinite_pixels',row.quality_flags)

    def test_zero_missing_and_tiny_positive_mean_are_distinct(self):
        result=measure_pattern([np.zeros((1,2)),np.full((1,2),np.nan),np.array([[-1,1+1e-12]])],[None]*3,{})
        self.assertEqual(result['mean'][0],0);self.assertEqual(result['std'][0],0);self.assertEqual(result.p90_minus_p10[0],0)
        self.assertTrue(np.isnan(result['mean'][1]));self.assertTrue(np.isnan(result['std'][1]));self.assertTrue(np.isnan(result.p90_minus_p10[1]))
        self.assertGreater(result.cv[2],1e10);self.assertIn('near_zero_positive_mean',result.quality_flags[2])
        self.assertTrue(np.isfinite(result.cv[2]))
        legacy=measure_pattern([np.zeros((1,2))],[None],{}, {'zero_policy':'legacy_zero_invalid'})
        self.assertTrue(np.isnan(legacy['mean'][0]));self.assertIn('LEGACY_ZERO_INVALID',legacy.quality_flags[0])

    def test_positive_scaling_and_offset_checks(self):
        image=np.array([[1.,2.],[3.,4.]])
        table=measure_pattern([image,3*image,image+10],[None]*3,{})
        self.assertAlmostEqual(table.cv[0],table.cv[1]);self.assertAlmostEqual(table['std'][1],3*table['std'][0])
        self.assertAlmostEqual(table.p90_minus_p10[1],3*table.p90_minus_p10[0])
        self.assertAlmostEqual(table['std'][0],table['std'][2]);self.assertAlmostEqual(table.p90_minus_p10[0],table.p90_minus_p10[2])
        self.assertNotEqual(table.cv[0],table.cv[2])

    def test_calibration_units_and_declared_generic_quantity_do_not_conflict_silently(self):
        for unit in ('nm','counts','a.u.'):
            with self.subTest(unit=unit),self.assertRaisesRegex(ValueError,'CALIBRATION_UNIT_CONFLICT'):
                measure_stack([np.ones((2,2))],[None],{},calibrated=True,unit=unit)
        for kind in ('generic_signal','reconstructed_counts','normalized_counts','reference_ratio'):
            table,_,columns,_=measure_stack([np.ones((2,2))],[None],{},unit='um',quantity_kind=kind)
            self.assertEqual(columns['mean'],'image_mean_value')
            self.assertEqual(table.value[0],1)
            with self.assertRaisesRegex(ValueError,'QUANTITY_CALIBRATION_CONFLICT'):
                measure_stack([np.ones((2,2))],[None],{},calibrated=True,unit='um',quantity_kind=kind)
        table,_,columns,_=measure_stack([np.ones((2,2))],[None],{},calibrated=True,unit='')
        self.assertEqual(columns['mean'],'nci_mean_um')  # Explicit documented legacy unknown-unit path.

    def test_revised_generic_input_stays_generic_and_conflicting_units_block_readiness(self):
        from lumacam_pipeline.preflight import preflight_visualization
        from lumacam_pipeline.visualization import open_visualization
        from lumacam_pipeline.measurements import SpatialMeasurementsSection
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);source=root/'input';source.mkdir()
            tifffile.imwrite(source/'one.tif',np.ones((2,2),np.float32),metadata=None)
            view=open_visualization(source,config={'input':{'quantity_kind':'generic_signal','unit':'a.u.'},
                'image_measurements':{'calibrated':True}},output_root=root/'out')
            self.assertFalse(view.artifacts.require('nci_calibrated'))
            measured=SpatialMeasurementsSection().run(view,view.section_config('image_measurements'))
            self.assertEqual(measured.outputs['measurement_columns']['mean'],'image_mean_value')
            report=preflight_visualization(source,config={'input':{'quantity_kind':'calibrated_thickness','unit':'nm'}},
                sections=['image_measurements'],output_root=root/'out')
            self.assertFalse(report['valid']);self.assertIn('CALIBRATION_UNIT_CONFLICT',[item['code'] for item in report['issues']])
            self.assertFalse((root/'out').exists())

    def test_area_integral_requires_complete_remaining_roi_support(self):
        image=np.full((10,10),2.);invalid=np.zeros((10,10),bool);invalid[0,0]=True
        config={'methods':['mean','area_normalized'],'electrode_area_mm2':100}
        table,_,columns,_=measure_stack([image],[None],config,pixel_size_um=1000,unit='um',pixel_states=[{'invalid':invalid}])
        row=table.iloc[0];self.assertTrue(np.isnan(row[columns['area_normalized']]))
        self.assertIn('INCOMPLETE_ROI_SUPPORT',row.quality_flags);self.assertEqual(row['value'],2)
        table,_,columns,_=measure_stack([image],[None],config,pixel_size_um=1000,unit='um',pixel_states=[{'masked_out':invalid}])
        row=table.iloc[0];self.assertAlmostEqual(row[columns['area_normalized']],1.98)
        self.assertEqual(row.nominal_roi_pixels,100);self.assertEqual(row.masked_pixels,1)
        self.assertEqual(row.eligible_pixels,99);self.assertEqual(row.remaining_roi_support_fraction,1)
        self.assertEqual(row.nominal_support_fraction,.99)

    def test_imputed_inclusion_is_recorded_and_exclusion_is_not_zero(self):
        image=np.array([[2.,4.]])
        state=[np.array([['valid','imputed(white_spot)']])]
        config={'methods':['mean','area_normalized'],'electrode_area_mm2':2}
        included,_,cols,_=measure_stack([image],[None],config,pixel_size_um=1000,unit='um',pixel_states=state)
        excluded,_,_,_=measure_stack([image],[None],{**config,'include_imputed':False},pixel_size_um=1000,unit='um',pixel_states=state)
        self.assertEqual(included.iloc[0][cols['area_normalized']],3)
        self.assertEqual(included.imputed_fraction_of_eligible[0],.5)
        self.assertTrue(np.isnan(excluded.iloc[0][cols['area_normalized']]))
        self.assertEqual(excluded['value'][0],2)
        pattern=measure_pattern([image],[None],{},pixel_states=state,options={'include_imputed':False})
        self.assertEqual(pattern['mean'][0],2);self.assertEqual(pattern.eligible_pixels[0],1)

    def test_circle_rings_translation_truncation_and_centroid_positive_weights(self):
        yy,xx=np.indices((21,21));circle={'region':'circle','roi':{'x0':10,'y0':10,'r0':9}}
        ring=np.where(np.hypot(xx-10,yy-10)>=7.2,3.,1.)
        one_side=np.where(xx>=10,2.,0.)
        table=measure_pattern([np.ones((21,21)),ring,one_side],[None]*3,circle)
        self.assertAlmostEqual(table.edge_minus_centre[0],0);self.assertAlmostEqual(table.edge_minus_centre[1],2)
        self.assertGreater(table.centroid_offset_radius[2],.1)
        truncated=measure_pattern([np.ones((21,21))],[None],{'roi':{'x0':0,'y0':0,'r0':3}})
        self.assertIn('circle_truncated_by_image',truncated.quality_flags[0])
        moved={'region':'circle','roi':{'x0':11,'y0':10,'r0':9}}
        translated=measure_pattern([np.roll(one_side,1,axis=1)],[None],moved)
        self.assertAlmostEqual(translated.centroid_offset_radius[0],table.centroid_offset_radius[2])
        signed=np.full((21,21),-10.);signed[10,12]=1
        row=measure_pattern([signed],[None],circle).iloc[0]
        self.assertLess(row['mean'],0);self.assertAlmostEqual(row.centroid_offset_radius,2/9)
        self.assertTrue(np.isnan(row.cv))
        radial,sensitivity=spatial_diagnostics([ring],circle,[0],5)
        self.assertEqual(len(radial),5);self.assertEqual(len(sensitivity),3)

    def test_legacy_rectification_is_separately_labelled(self):
        legacy=calculate_plating_metrics(np.array([[-1.,0,1]]),np.ones((1,3),bool))
        self.assertEqual(legacy['metric_family'],'legacy_positive_rectified')
        self.assertEqual(legacy['threshold_policy'],'relative_to_finite_positive_maximum')
        self.assertAlmostEqual(legacy['mean_nominal'],1/3)
        primary=measure_pattern([np.array([[-1.,0,1]])],[None],{})
        self.assertEqual(primary['mean'][0],0)

    def test_zero_background_derivation_is_valid_signed_data_and_preserves_sources(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);source=root/'images';source.mkdir()
            image=source/'0.tif';tifffile.imwrite(image,np.zeros((2,2),np.float32),metadata=None,
                description='AcquisitionTime:2026-01-01T00:00:00Z')
            bg=root/'bg.tif';tifffile.imwrite(bg,np.full((2,2),2,np.float32))
            before={p:file_digest(p) for p in (image,bg)}
            output=derive_background_variant(source,bg,root/'out',experiment='synthetic',variant='signed',unit='um',pixel_size_um=55)
            dataset=load_processed_images(output)
            np.testing.assert_allclose(dataset['images'][0],-2)
            self.assertEqual(before,{p:file_digest(p) for p in before})


if __name__=='__main__':unittest.main()
