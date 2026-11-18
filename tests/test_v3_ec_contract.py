"""Falsifying analytical checks for the approved v3 EC contract (synthetic only)."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from lumacam_pipeline.ec_contracts import (ECContractError, convert_capacity,
    nearest_time_table, numeric_unit_conversion, validate_capacity_policy)
from lumacam_pipeline.legacy_backend.operando_plots import load_echem_data, plot_potential_and_thickness
from lumacam_pipeline.section import PipelineSession
from lumacam_pipeline.sections.electrochemistry import ElectrochemistrySection


def policy(**changes):
    return {'capacity_semantics':'resetting_counter', 'file_boundary_policy':'continuation',
        'file_boundary_overrides':{}, 'reset_policy':'declared_segments', 'reset_tolerance_mah':1e-10,
        'segments':[{'index':0, 'event':'anchor', 'polarity':'adding'}],
        'capacity_anchor':'zero_at_first', 'adding_current_sign':'negative', 'zero_current_ma':1.,
        'capacity_to_thickness':2., 'conversion_basis':'synthetic 2 um/mAh', **changes}


class CapacityContractTests(unittest.TestCase):
    def test_numeric_units_and_unknown_unit_mapping(self):
        for role, header, raw, expected in [('current','<I>/A',[-.005],[-5]),
            ('capacity','Capacity/A.h',[.001],[1]), ('potential','Ewe/mV',[100],[.1])]:
            values, provenance = numeric_unit_conversion(np.asarray(raw), role, header)
            np.testing.assert_allclose(values, expected)
            self.assertNotEqual(provenance['factor'], 1)
        with self.assertRaisesRegex(ECContractError, 'EC_UNIT_MAPPING_REQUIRED'):
            numeric_unit_conversion(np.array([1]), 'current', 'current')
        values, provenance = numeric_unit_conversion(np.array([.005]), 'current', 'current', mapping={'current':'A'})
        np.testing.assert_allclose(values, [5]); self.assertEqual(provenance['source'], 'user_mapping')

    def test_each_required_declaration_can_falsify_validation(self):
        cases = [('capacity_semantics','CAPACITY_SEMANTICS_REQUIRED'),
            ('file_boundary_policy','FILE_BOUNDARY_REQUIRED'), ('capacity_anchor','CAPACITY_ANCHOR_REQUIRED'),
            ('reset_policy','COUNTER_RESET_POLICY_REQUIRED'), ('reset_tolerance_mah','COUNTER_RESET_TOLERANCE_REQUIRED'),
            ('adding_current_sign','COUNTER_POLARITY_REQUIRED'), ('zero_current_ma','CURRENT_DEADBAND_REQUIRED'),
            ('capacity_to_thickness','CAPACITY_CONVERSION_REQUIRED'), ('conversion_basis','CAPACITY_CONVERSION_REQUIRED'),
            ('segments','COUNTER_SEGMENT_REQUIRED')]
        for key, code in cases:
            with self.subTest(key=key):
                values=policy(); values.pop(key)
                with self.assertRaisesRegex(ECContractError, code): validate_capacity_policy(values)
        self.assertEqual(validate_capacity_policy({},requested=False)['capacity_semantics'], 'disabled')
        with self.assertRaisesRegex(ECContractError, 'CAPACITY_SEMANTICS_REQUIRED'):
            validate_capacity_policy({'capacity_semantics':'disabled'},requested=True)

    def test_basis_and_earlier_origin_require_actual_nonblank_strings(self):
        for value in (None,'','   ',123,{}):
            with self.subTest(value=value),self.assertRaisesRegex(ECContractError,'CAPACITY_CONVERSION_REQUIRED'):
                validate_capacity_policy(policy(conversion_basis=value))
            with self.subTest(origin=value),self.assertRaisesRegex(ECContractError,'CAPACITY_ORIGIN_REQUIRED'):
                validate_capacity_policy(policy(capacity_anchor='include_initial',earlier_origin=value))

    def test_continuation_is_invariant_to_file_partitions(self):
        expected=[0,1,1.1,1.2]
        for sources in [['a']*4, ['a','a','b','b'], ['a','b','c','d']]:
            actual,_=convert_capacity(expected,[-5]*4,source_ids=sources,policy=policy())
            np.testing.assert_allclose(actual, expected)

    def test_explicit_file_restart_and_mixed_overrides(self):
        actual,_=convert_capacity([0,1,.1,.2],[-5]*4,source_ids=['a','a','b','b'],
            policy=policy(file_boundary_policy='restart'))
        np.testing.assert_allclose(actual,[0,1,1.1,1.2])
        actual,_=convert_capacity([0,1,1.1,.2],[-5]*4,source_ids=['a','a','b','c'],
            policy=policy(file_boundary_overrides={'c':'restart'}))
        np.testing.assert_allclose(actual,[0,1,1.1,1.3])

    def test_both_anchors_and_signed_cumulative_do_not_reapply_current(self):
        actual,_=convert_capacity([5,5.2],[-5,-5],policy=policy())
        np.testing.assert_allclose(actual,[0,.2])
        actual,provenance=convert_capacity([5,5.2],[-5,-5],policy=policy(capacity_anchor='include_initial',earlier_origin='synthetic earlier origin'))
        np.testing.assert_allclose(actual,[5,5.2]); self.assertEqual(provenance['anchor_label'],'includes_declared_earlier_origin')
        actual,_=convert_capacity([5,5.2,4.9],[5,-5,5],policy=policy(capacity_semantics='signed_cumulative'))
        np.testing.assert_allclose(actual,[0,.2,-.1],atol=1e-12)

    def test_rest_reversed_declared_polarity_and_exact_balance(self):
        actual,_=convert_capacity([0,.5,.5,.5,.8],[-5,-5,0,.5,-5],policy=policy())
        np.testing.assert_allclose(actual,[0,.5,.5,.5,.8])
        actual,_=convert_capacity([0,1,0,1],[5,5,-5,-5],policy=policy(adding_current_sign='positive',
            segments=[{'index':0,'event':'anchor','polarity':'adding'}, {'index':2,'event':'restart','polarity':'removing'}]))
        np.testing.assert_allclose(actual,[0,1,1,0])

    def test_initial_missing_samples_anchor_first_valid_and_rest_restart_is_deferred(self):
        actual,_=convert_capacity([np.nan,5,5.2],[-5]*3,policy=policy())
        np.testing.assert_allclose(actual,[np.nan,0,.2])
        actual,_=convert_capacity([np.nan,5,5.2],[0,0,-5],policy=policy(capacity_anchor='include_initial',earlier_origin='known earlier origin'))
        np.testing.assert_allclose(actual,[np.nan,5,5.2])
        actual,_=convert_capacity([0,1,0,.1,.2],[-5,-5,0,-5,-5],policy=policy(segments=policy()['segments']+[
            {'index':2,'event':'restart','polarity':'adding'}]))
        np.testing.assert_allclose(actual,[0,1,1,1.1,1.2])

    def test_polarity_conflict_and_unexpected_decrease_are_not_hidden(self):
        with self.assertRaisesRegex(ECContractError,'COUNTER_POLARITY_CONFLICT'):
            convert_capacity([0,1,0,1],[-5,-5,5,5],policy=policy())
        with self.assertRaisesRegex(ECContractError,'COUNTER_UNEXPECTED_DECREASE'):
            convert_capacity([0,1,.1,.2],[-5]*4,policy=policy())
        actual,provenance=convert_capacity([0,1,.1,.2],[-5]*4,policy=policy(reset_policy='legacy_restart_on_decrease'))
        np.testing.assert_allclose(actual,[0,1,1.1,1.2]); self.assertTrue(provenance['events'])
        with self.assertRaisesRegex(ECContractError,'EC_CURRENT_REQUIRED'):
            convert_capacity([0,1],None,policy=policy())

    def test_missing_segment_requires_assumption_or_new_anchor(self):
        raw=[0,1,np.nan,1.2]
        with self.assertRaisesRegex(ECContractError,'MISSING_CAPACITY_SEGMENT'):
            convert_capacity(raw,[-5]*4,policy=policy())
        initial=policy()['segments']
        actual,provenance=convert_capacity(raw,[-5]*4,policy=policy(segments=initial+[
            {'index':3,'event':'continuation','assume_missing_continuation':True}]))
        np.testing.assert_allclose(actual,[0,1,np.nan,1.2]); self.assertEqual(provenance['missing_samples'],1)
        actual,_=convert_capacity(raw,[-5]*4,policy=policy(segments=initial+[
            {'index':3,'event':'anchor','polarity':'adding'}]))
        np.testing.assert_allclose(actual,[0,1,np.nan,0])


class LoadingAndMatchingTests(unittest.TestCase):
    def write_ec(self, path, units='mA', capacity='mA.h', scale=1):
        path.write_text(f'time/s\tEwe/V\t<I>/{units}\tCapacity/{capacity}\n'+
            '\n'.join(f'2026-01-01T00:00:0{i}Z\t0.1\t{-5/scale}\t{q/scale}' for i,q in enumerate([0,1,1.1,1.2]))+'\n')

    def test_equivalent_units_full_record_anchor_and_provenance(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);a=root/'a.txt';b=root/'b.txt'
            self.write_ec(a);self.write_ec(b,'A','A.h',1000)
            before={p:p.read_bytes() for p in root.iterdir()}
            kwargs=dict(report_summary=False,include_current=True,include_capacity=True,include_provenance=True,
                capacity_policy=policy(),strict_contract=True)
            first=load_echem_data(a,**kwargs); second=load_echem_data(b,**kwargs,
                window_start=datetime(2030,1,1,tzinfo=timezone.utc))
            for x,y in zip(first[1:5],second[1:5]): np.testing.assert_allclose(x,y)
            np.testing.assert_allclose(second[2],[0,2,2.2,2.4])
            self.assertEqual(second[-1]['contract'],'v3_declared')
            self.assertTrue(second[-1]['presentation_window_did_not_change_anchor'])
            self.assertEqual(before,{p:p.read_bytes() for p in root.iterdir()})

    def test_potential_current_plot_without_capacity_and_no_sign_fallback(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'ec.txt';path.write_text('time/s\tEwe/V\t<I>/A\n2026-01-01T00:00:00Z\t.2\t-.005\n')
            values=load_echem_data(path,report_summary=False,include_current=True,
                capacity_policy={'capacity_semantics':'disabled'},strict_contract=True)
            self.assertTrue(np.isnan(values[2]).all()); np.testing.assert_allclose(values[3],[-5])
            path.write_text('time/s\tEwe/V\tCapacity/mA.h\n2026-01-01T00:00:00Z\t-.2\t1\n')
            with self.assertRaisesRegex(ECContractError,'EC_CURRENT_REQUIRED'):
                load_echem_data(path,report_summary=False,capacity_policy=policy(),strict_contract=True)

    def test_naive_time_requires_timezone_and_numeric_time_requires_origin(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'ec.txt';path.write_text('time/s\tEwe/V\n01/01/2026 00:00:00\t.2\n')
            kwargs=dict(report_summary=False,capacity_policy={'capacity_semantics':'disabled'},strict_contract=True)
            with self.assertRaisesRegex(ValueError,'TIMEZONE_REQUIRED'): load_echem_data(path,**kwargs)
            values=load_echem_data(path,source_timezone='Europe/Zurich',**kwargs)
            self.assertEqual(values[0][0].hour,23)
            path.write_text('time/s\tEwe/V\n0\t.2\n1\t.3\n')
            with self.assertRaisesRegex(ECContractError,'EC_TIME_ORIGIN_REQUIRED'):load_echem_data(path,**kwargs)
            values=load_echem_data(path,time_origin='2026-01-01T00:00:00Z',**kwargs)
            self.assertEqual(values[0][1].second,1)

    def test_v3_section_blocks_missing_quantitative_declarations(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'ec.txt';self.write_ec(path)
            session=PipelineSession([],{ 'workflow':{'scientific_policy':'v3'}})
            with self.assertRaisesRegex(ECContractError,'CAPACITY_SEMANTICS_REQUIRED'):
                ElectrochemistrySection().run(session,{'path':str(path),'thickness_requested':True})
            outcome=ElectrochemistrySection().run(session,{'path':str(path),'capacity_semantics':'disabled','report_summary':False})
            self.assertTrue(np.isnan(outcome.outputs['echem_thickness']).all())

    def test_none_basis_and_origin_block_actual_preflight_without_writes(self):
        import tifffile
        from lumacam_pipeline.preflight import preflight_visualization
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);source=root/'images';source.mkdir()
            tifffile.imwrite(source/'one.tif',np.ones((2,2),np.float32),metadata=None,
                description='AcquisitionTime:2026-01-01T00:00:00Z')
            path=root/'ec.txt';self.write_ec(path)
            before={item.relative_to(root):item.read_bytes() for item in root.rglob('*') if item.is_file()}
            for changes,code in [({'conversion_basis':None},'CAPACITY_CONVERSION_REQUIRED'),
                ({'capacity_anchor':'include_initial','earlier_origin':None},'CAPACITY_ORIGIN_REQUIRED')]:
                report=preflight_visualization(source,config={'electrochemistry':{'path':str(path),'thickness_requested':True,**policy(**changes)}},
                    sections=['electrochemistry'],output_root=root/'out')
                self.assertFalse(report['valid']);self.assertIn(code,[issue['code'] for issue in report['issues']])
            self.assertEqual(before,{item.relative_to(root):item.read_bytes() for item in root.rglob('*') if item.is_file()})

    def test_finite_nearest_matching_retains_all_images_and_offsets(self):
        origin=datetime(2026,1,1,tzinfo=timezone.utc)
        times=lambda values:[None if v is None else origin+timedelta(seconds=v) for v in values]
        image_times=times([50,-1,10,100,101,None])
        table=nearest_time_table(image_times,[5,0,1,10,11,12],times([100,0]),{'potential':[2,1]})
        self.assertEqual(len(table),6);np.testing.assert_allclose(table.image_metric,[5,0,1,10,11,12])
        self.assertEqual(table.match_status.tolist(),['outside_tolerance','outside_ec_support','matched','matched','outside_ec_support','missing_image_time'])
        np.testing.assert_allclose(table.time_offset_s,[np.nan,np.nan,10,0,np.nan,np.nan])
        for tolerance in (None,'',np.inf,-1,0):
            with self.subTest(tolerance=tolerance),self.assertRaisesRegex(ECContractError,'EC_MATCH_TOLERANCE_REQUIRED'):
                nearest_time_table(times([1]),[1],times([0,2]),{'potential':[1,2]},tolerance_seconds=tolerance)
        empty=nearest_time_table(times([1]),[1],[],{'potential':[]})
        self.assertEqual(empty.match_status.iloc[0],'no_echem_support')

    def test_shared_time_match_requires_declared_timezone_for_naive_sources(self):
        t=datetime(2026,1,1)
        with self.assertRaisesRegex(ValueError,'TIMEZONE_REQUIRED'):
            nearest_time_table([t],[1],[t],{'potential':[1]})
        explicit=nearest_time_table([t],[1],[t],{'potential':[1]},source_timezone='UTC')
        self.assertEqual(explicit.match_status.iloc[0],'matched')
        legacy=nearest_time_table([t],[1],[t],{'potential':[1]},strict_time=False)
        self.assertEqual(legacy.match_status.iloc[0],'matched')

    def test_declared_short_gap_breaks_potential_current_and_thickness_plot(self):
        import matplotlib.pyplot as plt
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'ec.txt';self.write_ec(path)
            values=load_echem_data(path,report_summary=False,include_current=True,include_provenance=True,
                capacity_policy=policy(gap_before_indices=[2]),strict_contract=True)
            self.assertEqual(values[-1]['declared_gap_intervals'],[(values[0][1],values[0][2])])
            fig=plot_potential_and_thickness(values[0],values[1],echem_thickness_series=values[2],
                img_datetime_series=values[0],avg_thickness_series=np.arange(4),plot_thickness=True,
                current_series=values[3],pause_gap_minutes=100,show=False)
            try:
                # Axes are potential, thickness, current; every EC trace breaks.
                self.assertTrue(np.isnan(fig.axes[0].lines[0].get_ydata()).any())
                self.assertTrue(np.isnan(fig.axes[1].lines[0].get_ydata()).any())
                self.assertTrue(np.isnan(fig.axes[2].lines[0].get_ydata()).any())
            finally: plt.close(fig)

    def test_conflicting_duplicate_observations_block(self):
        t=datetime(2026,1,1,tzinfo=timezone.utc)
        with self.assertRaisesRegex(ECContractError,'EC_DUPLICATE_CONFLICT'):
            nearest_time_table([t],[1],[t,t],{'potential':[1,2]})


if __name__=='__main__':unittest.main()
