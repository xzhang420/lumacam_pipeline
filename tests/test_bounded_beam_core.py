"""Bounded contract oracle tests; no proposal files are read or changed."""
import copy
import ast
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from datetime import datetime, timezone, timedelta

import numpy as np
import pandas as pd
import tifffile

from lumacam_pipeline.beam_contract import integrate_windows, validate_bounded_audit, canonical_beam
from lumacam_pipeline import beam_contract
from lumacam_pipeline.time_contract import ContractError
from lumacam_pipeline.prepared_inputs import correction_contract_options
from lumacam_pipeline.legacy_backend import operando_data as data
from lumacam_pipeline.pixel_states import read_pixel_states
from lumacam_pipeline import dose_normalization as dose
from test_exposure_dose_normalization import fixture

BASE = datetime(2026,1,1,tzinfo=timezone.utc)
def windows(*pairs):
    return [{'start':BASE+timedelta(seconds=a),'end':BASE+timedelta(seconds=b),'duration_s':b-a,
             'file_name':str(i),'timing_quality':'estimated'} for i,(a,b) in enumerate(pairs)]
def beam(times, values=None):
    return pd.DataFrame({'timestamp':[BASE+timedelta(seconds=t) for t in times],
                         'beam_count':values if values is not None else [10]*len(times)})
def bounded(times, pairs, budget=11, maximum=2, values=None):
    return integrate_windows(beam(times,values),windows(*pairs),max_interval_seconds=maximum,
                             gap_policy='bounded_hold',gap_hold_seconds=budget)

class BoundedCoreTests(unittest.TestCase):
    def test_inactive_policies_never_create_gap_audits(self):
        # R1's conditional cannot occur in these supported integration paths:
        # strict and explicit legacy hold emit no audit for handover to publish.
        for policy in ('strict','legacy_hold'):
            with self.subTest(policy=policy):
                result=integrate_windows(beam([0,2,4]),windows((0,4)),
                    max_interval_seconds=2,gap_policy=policy,gap_hold_seconds=11)
                self.assertNotIn('beam_gap_audit',result)
                self.assertNotIn('gap_audit',result['beam_provenance'])
                adapter=data.beam_metrics_for_windows(beam([0,2,4]),windows((0,4)),
                    scientific_policy='v3',beam_max_interval_seconds=2,
                    beam_gap_policy=policy,beam_gap_hold_seconds=11)
                self.assertNotIn('beam_gap_audit',adapter)
                self.assertNotIn('gap_audit',adapter['beam_provenance'])

    def _run_failure_publication(self, root, *, reference_failure=False):
        from lumacam_pipeline.presets import create_session
        from lumacam_pipeline.handover import load_processed_images, MANIFEST
        _,layout,sample,reference,config=fixture(root,refs=(16.,24.),ref_durations=(2.,2.))
        config['timing'].update(beam_gap_policy='bounded_hold',beam_gap_hold_seconds=11.)
        config['corrections'].update(allow_partial=True)
        config['images']={'white_spot_enabled':False,'allow_partial':True}
        if reference_failure:
            failed=sorted((layout/'final'/reference).rglob('*.tiff'))[1]
            failed.write_bytes(b'synthetic unreadable selected reference')
        session=create_session('operando_nci',config)
        self.assertEqual(session.run('project').state.value,'completed')
        if reference_failure:
            outcome=session.run('corrections')
        else:
            # Only the ancillary uncorrected copy fails; correction of the
            # same readable selected source must still succeed.
            with patch.object(data,'copy_tiff_with_metadata',side_effect=OSError('synthetic copy-only failure')):
                outcome=session.run('corrections')
        self.assertEqual(outcome.state.value,'completed',outcome.message)
        actual=session.artifacts.require('correction_result')
        self.assertEqual(actual['status'],'incomplete')
        self.assertEqual(actual['quantitative_support_status'],'partial')
        self.assertEqual(actual['valid_frame_count'],1)
        self.assertEqual(actual['failed_source_count'],0 if reference_failure else 1)
        self.assertEqual(actual['upstream_reference_failed_source_count'],1 if reference_failure else 0)
        inventory=session.artifacts.require('source_inventory')
        self.assertEqual(inventory['quantitative_support_status'],'partial')
        self.assertIn('Quantitative support: partial',outcome.message)
        self.assertIn('1 upstream reference omissions' if reference_failure else '1 failed sample sources',outcome.message)
        outcome=session.run('images')
        self.assertEqual(outcome.state.value,'completed',outcome.message)
        result=Path(session.artifacts.require('results_dir'))
        payload=json.loads((result/MANIFEST).read_text())
        self.assertEqual(payload['status'],'incomplete')
        self.assertEqual(payload['quantitative_support_status'],'partial')
        self.assertEqual(payload['source_inventory']['quantitative_support_status'],'partial')
        self.assertEqual(payload['upstream_reference_failed_source_count'],1 if reference_failure else 0)
        self.assertEqual(payload['failed_source_count'],0 if reference_failure else 1)
        self.assertEqual(payload['incomplete_pixel_support_frame_count'],0)
        self.assertTrue(np.isfinite(load_processed_images(result)['images'][0]).all())
        if reference_failure:
            # The same omission inherited through a prepared reference is
            # merged later by the correction section, after backend execution.
            from lumacam_pipeline.batch import prepare_shared_ob_background
            prepared=prepare_shared_ob_background(root/'proposal',reference,config=config,prepare_background=False)
            config['project']['analysis_name']='prepared_reference_omission'
            config['corrections'].update(reference_input_mode='prepared',prepared_reference_path=str(prepared.prepared_reference_path))
            resumed=create_session('operando_nci',config)
            self.assertEqual(resumed.run('project').state.value,'completed')
            outcome=resumed.run('corrections')
            self.assertEqual(outcome.state.value,'completed',outcome.message)
            correction=resumed.artifacts.require('correction_result')
            self.assertEqual(correction['quantitative_support_status'],'partial')
            self.assertEqual(correction['upstream_reference_failed_source_count'],1)
            self.assertIn('1 upstream reference omissions',outcome.message)
            outcome=resumed.run('images')
            self.assertEqual(outcome.state.value,'completed',outcome.message)
            inherited=json.loads((Path(resumed.artifacts.require('results_dir'))/MANIFEST).read_text())
            self.assertEqual(inherited['quantitative_support_status'],'partial')
            self.assertEqual(inherited['upstream_reference_failed_source_count'],1)

    def test_copy_only_failure_refreshes_backend_and_published_support(self):
        with tempfile.TemporaryDirectory() as directory:
            self._run_failure_publication(Path(directory))

    def test_upstream_reference_failure_refreshes_backend_and_published_support(self):
        with tempfile.TemporaryDirectory() as directory:
            self._run_failure_publication(Path(directory),reference_failure=True)

    def test_held_reference_raw_prepared_equivalence_and_audit_tamper(self):
        from lumacam_pipeline.presets import create_session
        from lumacam_pipeline.batch import prepare_shared_ob_background
        from lumacam_pipeline.prepared_inputs import prepared_normalization
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            proposal,layout,sample,reference,config=fixture(root,refs=(16.,),ref_durations=(4.,))
            source_time=next((layout/'metadata'/sample).rglob('acquisition.json'))
            source_time.write_text(json.dumps({'started_at':(BASE+timedelta(seconds=4)).isoformat(),
                'ended_at':(BASE+timedelta(seconds=6)).isoformat()}))
            Path(config['corrections']['beamhistory_path']).write_text(''.join(
                f'{(BASE+timedelta(seconds=t)).isoformat()},2\n' for t in (0,4,6)))
            config['timing'].update(beam_gap_policy='bounded_hold',beam_max_interval_seconds=2.,beam_gap_hold_seconds=11.)
            config['images']={'white_spot_enabled':False}
            config['project']['analysis_name']='raw_held_reference'
            raw=create_session('operando_nci',config);raw.run('project')
            outcome=raw.run('corrections');self.assertEqual(outcome.state.value,'completed',outcome.message)
            original=raw.artifacts.require('correction_result')
            prepared=prepare_shared_ob_background(proposal,reference,config=config,prepare_background=False)
            metadata=prepared_normalization(prepared.prepared_reference_path,role='reference',beam_enabled=True)
            self.assertEqual(metadata['dose_normalization']['reference_frames'],metadata['dose_input_records'])
            self.assertTrue(metadata['reference_dose_estimated'])
            config['project']['analysis_name']='prepared_held_reference'
            config['corrections'].update(reference_input_mode='prepared',prepared_reference_path=str(prepared.prepared_reference_path))
            resumed=create_session('operando_nci',config);resumed.run('project')
            outcome=resumed.run('corrections');self.assertEqual(outcome.state.value,'completed',outcome.message)
            actual=resumed.artifacts.require('correction_result')
            np.testing.assert_allclose(tifffile.imread(actual['successful_outputs'][0]),tifffile.imread(original['successful_outputs'][0]))
            np.testing.assert_allclose(tifffile.imread(actual['successful_outputs'][0]),.5,rtol=1e-6,atol=1e-6)
            self.assertEqual(actual['dose_normalization'],original['dose_normalization'])
            self.assertTrue(actual['reference_dose_estimated'])
            self.assertFalse(actual['dose_input_records'][0]['beam_gap_audit']['estimated_dose'])
            sidecar=Path(str(prepared.prepared_reference_path)+'.normalization.json')
            changed=json.loads(sidecar.read_text())
            for frames in (changed['dose_input_records'],changed['dose_normalization']['reference_frames']):
                frames[0]['beam_gap_audit']['intervals'][0]['following_value']=999.
            sidecar.write_text(json.dumps(changed))
            with self.assertRaisesRegex(ContractError,'DOSE_CONTRACT_INVALID'):
                prepared_normalization(prepared.prepared_reference_path,role='reference',beam_enabled=True)

    def test_strict_inventory_identity_matches_pre_task_implementation(self):
        before=Path(__file__).resolve().parents[1]/'.workflow1/runs/20261113-rahul-pipeline-repair/before/src/lumacam_pipeline/legacy_backend/operando_data.py'
        if not before.is_file():self.skipTest('Pre-task audit snapshot exists only in repair checkout')
        tree=ast.parse(before.read_text());node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='intensity_correct_experiment')
        namespace=dict(vars(data));exec(compile(ast.Module(body=[node],type_ignores=[]),str(before),'exec'),namespace)
        original=namespace['intensity_correct_experiment']
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);_,layout,sample,_,config=fixture(root,refs=(16.,),ref_durations=(2.,))
            options={'beamhistory_path':config['corrections']['beamhistory_path'],'reference_beam_integral_per_minute':120,
                'scientific_policy':'v3','return_details':True,'verbose':False,'beam_max_interval_seconds':180,
                'beam_gap_policy':'strict','count_window_attestation':'Synthetic exact counts and windows'}
            baseline=original(layout/'final'/sample,root/'result',**options)
            current=data.intensity_correct_experiment(layout/'final'/sample,root/'result',**options)
            # This exact inventory flows through _v3_corrections into the
            # published dataset identity; compare its content and identity hash.
            clean=lambda value:{k:v for k,v in value.items() if k not in {'beam_log','image_pixel_states'}}
            self.assertEqual(clean(current),clean(baseline))
            self.assertEqual(dose.execution_id(clean(current)),dose.execution_id(clean(baseline)))
            self.assertNotIn('quantitative_support_status',current)
            self.assertNotIn('valid_frame_count',current)

    def test_bounded_summary_counts_actual_nonbeam_pixel_support(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);_,layout,sample,_,config=fixture(root,refs=(16.,),ref_durations=(2.,))
            source=next((layout/'final'/sample).rglob('*.tiff'))
            image=tifffile.imread(source).astype(float);image.flat[0]=np.nan;tifffile.imwrite(source,image)
            options={'beamhistory_path':config['corrections']['beamhistory_path'],'reference_beam_integral_per_minute':120,
                'scientific_policy':'v3','return_details':True,'verbose':False,'beam_max_interval_seconds':180,
                'beam_gap_policy':'bounded_hold','beam_gap_hold_seconds':11,'allow_partial':True,
                'count_window_attestation':'Synthetic exact counts and windows'}
            result=data.intensity_correct_experiment(layout/'final'/sample,root/'partial',**options)
            self.assertEqual(result['valid_frame_count'],1)
            self.assertEqual(result['incomplete_pixel_support_frame_count'],1)
            self.assertEqual(result['partial_support_frame_count'],0)
            self.assertEqual(result['beam_disruption_placeholder_count'],0)
            self.assertEqual(result['quantitative_support_status'],'partial')
            tifffile.imwrite(source,np.full(image.shape,np.nan))
            result=data.intensity_correct_experiment(layout/'final'/sample,root/'none',**options)
            self.assertEqual(result['valid_frame_count'],0)
            self.assertEqual(result['failed_source_count'],1)
            self.assertEqual(result['quantitative_support_status'],'none')

    def test_canonical_aware_fast_path_matches_parser_across_dst_and_ns(self):
        stamps=pd.to_datetime(['2026-10-25T01:30:00.000000007Z',
                               '2026-10-25T00:30:00.000000003Z',
                               '2026-10-25T01:30:00.000000002Z'],utc=True).tz_convert('Europe/Zurich')
        source=pd.DataFrame({'timestamp':stamps,'beam_count':[3.,2.,7.]},index=[9,1,8])
        source.attrs={'beam_provenance':{'duplicate_policy':'arithmetic_mean_v1',
            'data_identity':'synthetic','timestamp_parsing':[{'preserved':True}]},'custom':'preserved'}
        expected=canonical_beam(source,folds={})  # Explicit folds retain parser path.
        with patch.object(beam_contract,'normalize_beam_timestamp',wraps=beam_contract.normalize_beam_timestamp) as parser:
            actual=canonical_beam(source)
            parser.assert_not_called()
        pd.testing.assert_frame_equal(actual,expected)
        self.assertEqual(actual.attrs,source.attrs)
        self.assertEqual(actual.timestamp.astype('int64').tolist(),sorted(stamps.asi8.tolist()))
        changed=source.copy(deep=True);changed['beam_count']=[8.,5.,1.]
        self.assertEqual(canonical_beam(changed).beam_count.tolist(),[5.,1.,8.])
        # Aware columns with microsecond storage are promoted to canonical ns.
        micro=source.iloc[:2].copy(deep=True);micro['timestamp']=micro.timestamp.astype('datetime64[us, Europe/Zurich]')
        self.assertEqual(str(canonical_beam(micro).timestamp.dtype),'datetime64[ns, UTC]')

    def test_canonical_fast_path_rechecks_values_and_duplicate_timestamps(self):
        source=beam([0,1],[3.,4.]);source.attrs['beam_provenance']={'duplicate_policy':'arithmetic_mean_v1'}
        for value in [-1,float('nan'),float('inf'),float('-inf'),'unparseable']:
            changed=source.copy(deep=True);changed['beam_count']=[3,value]
            with self.subTest(value=value),self.assertRaisesRegex(ContractError,'BEAM_VALUE_INVALID'):
                canonical_beam(changed)
        changed=source.copy(deep=True);changed['timestamp']=[BASE,BASE]
        with self.assertRaisesRegex(ContractError,'BEAM_ALREADY_AVERAGED_DUPLICATES'):
            canonical_beam(changed)
        with self.assertRaisesRegex(ContractError,'DST_FOLD_INVALID'):
            canonical_beam(source,folds={0:2})

    def test_canonical_fallback_cases_keep_timestamp_parser(self):
        marked=beam([0,1]);marked.attrs['beam_provenance']={'duplicate_policy':'arithmetic_mean_v1'}
        naive=marked.copy(deep=True);naive['timestamp']=naive.timestamp.dt.tz_localize(None)
        obj=marked.copy(deep=True);obj['timestamp']=obj.timestamp.astype(object)
        unmarked=marked.copy(deep=True);unmarked.attrs={}
        missing=marked.copy(deep=True);missing.loc[0,'timestamp']=pd.NaT
        for source,extra in [(naive,{'source_timezone':'UTC'}),(obj,{}),(unmarked,{}),
                             (marked,{'folds':{}}),(missing,{'source_timezone':'UTC'})]:
            with self.subTest(dtype=str(source.timestamp.dtype),extra=extra):
                with patch.object(beam_contract,'normalize_beam_timestamp',wraps=beam_contract.normalize_beam_timestamp) as parser:
                    if source.timestamp.isna().any():
                        with self.assertRaises((ContractError,ValueError)): canonical_beam(source,**extra)
                    else:
                        canonical_beam(source,**extra)
                    self.assertGreater(parser.call_count,0)

    def test_localized_scan_equals_full_scan_on_padded_nonuniform_log(self):
        times=list(range(0,10000))+[10010,10012,10024]+list(range(10025,20000))
        source=beam(times,[float(i%7) for i in range(len(times))])
        rows=windows((9998,9999),(10000,10002),(10008,10010),(10011,10012),(10023,10024),(10025,10027))
        for budget in (7,11,12):
            localized=integrate_windows(source,rows,max_interval_seconds=2,gap_policy='bounded_hold',gap_hold_seconds=budget)
            # Force the previous complete scan while leaving all arithmetic and
            # audit construction intact, then compare the complete result.
            with patch.object(beam_contract.np,'searchsorted',side_effect=lambda ts,value,side: 1 if side=='right' else len(ts)-1):
                complete=integrate_windows(source,rows,max_interval_seconds=2,gap_policy='bounded_hold',gap_hold_seconds=budget)
            self.assertEqual(localized,complete)

    def test_two_limits_equality_and_disjoint_windows(self):
        self.assertEqual(bounded([0,12,14],[(11,12)])['beam_gap_audit']['action'],'beam_disruption')
        self.assertEqual(bounded([0,6,12],[(0,12)])['beam_gap_audit']['action'],'beam_disruption')
        self.assertEqual(bounded([0,11],[(0,11)])['total_beam_integral'],110)
        self.assertEqual(bounded([0,2,22,24],[(0,2),(22,24)])['total_beam_integral'],40)
        # One full interval intersects disjoint count windows: dead time excluded.
        result=bounded([0,10],[(0,2),(8,10)])
        self.assertEqual(result['total_beam_integral'],40)
        self.assertEqual(result['beam_gap_audit']['total_gap_seconds'],4)
        validate_bounded_audit(result['beam_gap_audit'],windows((0,2),(8,10)),dose=40)

    def test_hold_oracle_and_endpoint_diagnostic(self):
        times=[0,2,6,8,12,13]
        r=bounded(times,[(0,13)])
        self.assertEqual(r['total_beam_integral'],130)
        self.assertEqual(r['beam_gap_audit']['total_gap_seconds'],8)
        self.assertIsNone(bounded(times,[(0,13)],budget=7)['total_beam_integral'])
        r=bounded([0,4,5],[(0,5)],values=[2,7,99])
        self.assertEqual(r['total_beam_integral'],15)
        self.assertEqual(r['beam_gap_audit']['held_dose_span'],20)

    def test_boundary_coverage_no_extrapolation(self):
        for times,pairs in [([0],[(0,1)]),([0,2],[(1,3)]),([0,2],[(-1,1)]),([0,2],[(3,4)])]:
            with self.subTest(times=times,pairs=pairs), self.assertRaisesRegex(ContractError,'BEAM_COVERAGE_INCOMPLETE'):
                bounded(times,pairs)
        self.assertEqual(bounded([0,2],[(0,2)])['total_beam_integral'],20)

    def test_explicit_budget_and_per_image_independence(self):
        for value in [None,0,-1,float('nan'),float('inf')]:
            with self.subTest(value=value),self.assertRaisesRegex(ContractError,'BEAM_GAP_LIMIT_REQUIRED'):
                bounded([0,6],[(0,6)],budget=value)
        self.assertIsNone(correction_contract_options({'timing':{'beam_gap_policy':'bounded_hold'}})['beam_gap_hold_seconds'])
        self.assertNotIn('beam_gap_hold_seconds',correction_contract_options({'timing':{'beam_gap_hold_seconds':5}}))
        for pairs in [[(0,6)],[(6,12)]]:
            self.assertEqual(bounded([0,6,12],pairs)['beam_gap_audit']['action'],'held')

    def test_audit_tampering_accepted_rejected_observed(self):
        for times,pairs in [([0,4],[(0,4)]),([0,12],[(0,1)]),([0,2],[(0,2)])]:
            r=bounded(times,pairs)
            validate_bounded_audit(r['beam_gap_audit'],windows(*pairs),dose=r['total_beam_integral'])
            for key,value in [('action','observed'),('total_gap_seconds',-1),('held_dose_span',999)]:
                bad=copy.deepcopy(r['beam_gap_audit']);bad[key]=value
                if bad==r['beam_gap_audit']: continue
                with self.assertRaisesRegex(ContractError,'DOSE_CONTRACT_INVALID'):
                    validate_bounded_audit(bad,windows(*pairs),dose=r['total_beam_integral'])
            bad=copy.deepcopy(r['beam_gap_audit']);bad['supporting_intervals'][0]['following_reading_utc']=None
            with self.assertRaisesRegex(ContractError,'DOSE_CONTRACT_INVALID'):
                validate_bounded_audit(bad,windows(*pairs),dose=r['total_beam_integral'])
            with self.assertRaisesRegex(ContractError,'DOSE_CONTRACT_INVALID'):
                validate_bounded_audit(r['beam_gap_audit'],windows(*pairs),dose=r['total_beam_integral'],
                    expected={'policy':'bounded_hold','normal_max_interval_seconds':2,'hold_limit_seconds':7})

    def test_black_placeholder_bg_passthrough_and_fail_closed_bg(self):
        with tempfile.TemporaryDirectory() as temp:
            src=Path(temp)/'source.tiff';dst=Path(temp)/'out.tiff';bg=Path(temp)/'bg.tiff'
            tifffile.imwrite(src,np.full((2,3),8.,dtype='float32'))
            r=bounded([0,12],[(0,2)])
            row={'beam_gap_audit':r['beam_gap_audit'],'exposure_windows':windows((0,2)),'time':BASE}
            # Portable JSON windows use the same serialized endpoint convention.
            row['exposure_windows']=[{**w,'start':w['start'].isoformat(),'end':w['end'].isoformat()} for w in row['exposure_windows']]
            detail=data._save_beam_disruption(src,dst,row,np.float32,{dose.FIELD:dose.basis(60)})
            self.assertTrue(np.all(tifffile.imread(dst)==0));self.assertFalse(detail['valid_mask'].any())
            states=read_pixel_states(dst,tifffile.imread(dst))
            self.assertTrue(states['reason_BEAM_DISRUPTION'].all());self.assertFalse(states['imputed'].any())
            data.background_subtract_and_save(dst,bg,np.ones((2,3)),scientific_policy='v3')
            self.assertTrue(np.all(tifffile.imread(bg)==0))
            self.assertTrue(read_pixel_states(bg,tifffile.imread(bg))['reason_BEAM_DISRUPTION'].all())
            with self.assertRaisesRegex(ContractError,'BEAM_REFERENCE_DISRUPTION'):
                data.compute_background_image(temp,1,selected_sources=[dst],scientific_policy='v3',allow_partial=True)
            Path(str(dst)+'.validity.npz').unlink()
            with self.assertRaises(ContractError): read_pixel_states(dst,tifffile.imread(dst))

    def test_reference_estimation_and_zero_tiny_positive(self):
        with tempfile.TemporaryDirectory() as temp:
            src=Path(temp)/'ref.tiff';tifffile.imwrite(src,np.ones((2,2),dtype='float32'))
            r=bounded([0,4],[(0,4)])
            rows=[{'source_path':str(src),'beam_metrics':r,'windows':windows((0,4))}]
            b=dose.basis(600,rows)
            self.assertTrue(b['reference_dose_estimated']);dose.validate_basis(b)
            evidence=dose.evidence(rows,b)
            self.assertTrue(evidence['reference_dose_estimated'])
        self.assertEqual(bounded([0,2],[(0,2)],values=[0,0])['total_beam_integral'],0)
        tiny=bounded([0,2],[(0,2)],values=[1e-12,1e-12])['total_beam_integral']
        self.assertEqual(dose.factor(tiny,1),2e-12)

    def test_backend_adapter_and_outer_failure_before_output(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            _,layout,sample,reference,config=fixture(root,refs=(16.,),ref_durations=(2.,))
            log=Path(config['corrections']['beamhistory_path'])
            log.write_text('2026-01-01T00:00:00Z,2\n2026-01-01T00:00:12Z,9\n')
            options={'beam_max_interval_seconds':2,'beam_gap_policy':'bounded_hold',
                     'beam_gap_hold_seconds':11,'count_window_attestation':'Synthetic exact counts and windows'}
            output=root/'corrected'
            result=data.intensity_correct_experiment(layout/'final'/sample,output,beamhistory_path=log,
                reference_beam_integral_per_minute=120,scientific_policy='v3',return_details=True,verbose=False,**options)
            self.assertEqual(result['beam_disruption_placeholder_count'],1)
            self.assertEqual(result['status'],'complete')  # Inventory was produced.
            self.assertEqual(result['quantitative_support_status'],'none')
            self.assertEqual(result['valid_frame_count'],0)
            self.assertEqual(result['failed_source_count'],0)
            self.assertEqual(result['failed_sources'],[])
            self.assertTrue(np.all(tifffile.imread(result['successful_outputs'][0])==0))
            with self.assertRaisesRegex(ContractError,'BEAM_REFERENCE_DISRUPTION'):
                data.compute_reference_beam_integral_per_minute(layout/'final'/reference,log,scientific_policy='v3',**options)
            log.write_text('2026-01-02T00:00:00Z,2\n2026-01-02T00:00:12Z,9\n')
            outside=root/'outside'
            with self.assertRaisesRegex(ContractError,'BEAM_COVERAGE_INCOMPLETE'):
                data.intensity_correct_experiment(layout/'final'/sample,outside,beamhistory_path=log,
                    reference_beam_integral_per_minute=120,scientific_policy='v3',return_details=True,verbose=False,**options)
            self.assertFalse(outside.exists())

if __name__=='__main__': unittest.main()
