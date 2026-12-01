"""Portable invalid placeholders and full-span annotation oracles; synthetic only."""
from copy import deepcopy
from datetime import timedelta
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np
import tifffile

from lumacam_pipeline.handover import publish_processed_dataset, load_processed_images, file_digest, MANIFEST
from lumacam_pipeline.pixel_states import read_pixel_states, beam_events_from_audits
from lumacam_pipeline.provenance import recipe_for
from lumacam_pipeline.reducers import aggregate_frames, spatial_average
from lumacam_pipeline.section import PipelineSession
from lumacam_pipeline.visualization import annotate_disruptions, _draw_frame, _measurement_event_columns
from test_bounded_beam_core import bounded, BASE


def states(disrupted=False):
    return {'invalid':np.full((4,4),disrupted,bool),'imputed':np.zeros((4,4),bool),
        'masked_out':np.zeros((4,4),bool),**({'reason_BEAM_DISRUPTION':np.ones((4,4),bool)} if disrupted else {})}


def fixture(root):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    output=root/'published';(output/'processing').mkdir(parents=True)
    (output/'processing/config_used.ini').write_text('[workflow]\nscientific_policy=v3\n')
    (output/'processing/recipes.json').write_text('{}')
    audits=[bounded([-4,-2,0],[(-4,0)])['beam_gap_audit'],bounded([0,12],[(2,6)])['beam_gap_audit'],
        bounded([12,14,16],[(12,16)])['beam_gap_audit']]
    config={'workflow':{'role':'processing','scientific_policy':'v3'},'project':{'variant':'synthetic'},
        'images':{'quantity_kind':'generic_signal','unit':'a.u.'},'visualization':{'beam_disruption_annotation_seconds':0}}
    session=PipelineSession([],config)
    paths=[]
    for i in range(3):
        path=root/f'source_{i}.tiff';tifffile.imwrite(path,np.full((4,4),8,dtype=np.float32));paths.append(path)
    arrays=[np.full((4,4),8.),np.full((4,4),np.nan),np.full((4,4),10.)]
    values={'results_dir':output,'experiment':'SYNTHETIC bounded beam',
        'image_stack':arrays,'image_times':[BASE+timedelta(seconds=t) for t in (-2,4,14)],
        'image_exposure_windows':[audit['exposure_windows'] for audit in audits],
        'image_paths':paths,'image_pixel_states':[states(),states(True),states()],
        'image_source_groups':[[{'source_name':path.name,'beam_gap_audits':[audit]}] for path,audit in zip(paths,audits)],
        'source_content_records':[{'role':'raw_sample','path':str(path),'sha256':file_digest(path)} for path in paths],
        'normalization_basis':{'beam_gap_contract':{'policy':'bounded_hold','normal_max_interval_seconds':2.,'hold_limit_seconds':11.}},
        'image_quantity':{'kind':'generic_signal','unit':'a.u.'}}
    for key,value in values.items():session.artifacts.put(key,value,'synthetic')
    publish_processed_dataset(session)
    return session,output,audits


class ConsumerTests(unittest.TestCase):
    def test_portable_zero_storage_missing_metrics_and_required_sidecar(self):
        with tempfile.TemporaryDirectory() as directory:
            session,root,_=fixture(directory)
            manifest=json.loads((root/MANIFEST).read_text())
            placeholder=root/manifest['frames'][1]['path']
            self.assertTrue(np.all(tifffile.imread(placeholder)==0))
            loaded=load_processed_images(root)
            self.assertTrue(np.isnan(loaded['images'][1]).all())
            self.assertTrue(loaded['pixel_states'][1]['reason_BEAM_DISRUPTION'].all())
            self.assertEqual(manifest['beam_placeholder_count'],1)
            # Raw sources disappear on relocation; processed images remain sufficient.
            moved=Path(directory)/'relocated';shutil.copytree(root,moved)
            for path in session.artifacts.require('image_paths'):path.unlink()
            self.assertEqual(len(load_processed_images(moved)['beam_events']),1)
            sidecar=Path(str(placeholder)+'.validity.npz');sidecar.unlink()
            with self.assertRaisesRegex(ValueError,'support changed or missing'):load_processed_images(root)
            with self.assertRaisesRegex(Exception,'SOURCE_STATE_REQUIRED'):read_pixel_states(placeholder,tifffile.imread(placeholder))

    def test_public_processing_publishes_placeholder_and_supported_mean(self):
        from test_exposure_dose_normalization import fixture as proposal_fixture
        from lumacam_pipeline.presets import create_session
        with tempfile.TemporaryDirectory() as directory:
            proposal,layout,sample,_,config=proposal_fixture(Path(directory),durations=(2.,2.),values=(4.,8.))
            second=sorted((layout/'metadata'/sample).glob('*/acquisition.json'))[1]
            second.write_text(json.dumps({'started_at':(BASE+timedelta(seconds=14)).isoformat(),
                'ended_at':(BASE+timedelta(seconds=16)).isoformat()}))
            Path(config['corrections']['beamhistory_path']).write_text(''.join(
                f'{(BASE+timedelta(seconds=t)).isoformat()},2\n' for t in [0,12,14,16,180]))
            config['corrections'].update(reference_enabled=False,reference_beam_integral_per_minute=120.)
            config['timing'].update(beam_gap_policy='bounded_hold',beam_max_interval_seconds=2.,beam_gap_hold_seconds=11.)
            session=create_session('operando_nci',config)
            for section in ('project','corrections','images','average'):
                result=session.run(section)
                self.assertEqual(result.state.value,'completed',f'{section}: {result.message}')
            loaded=load_processed_images(session.artifacts.require('results_dir'))
            self.assertTrue(np.isnan(loaded['images'][0]).all())
            np.testing.assert_allclose(loaded['images'][1],240.)
            np.testing.assert_allclose(session.artifacts.require('average_image'),240.)
            self.assertEqual(len(loaded['beam_events']),1)

    def test_portable_event_tamper_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            _,root,_=fixture(directory)
            target=root/MANIFEST;payload=json.loads(target.read_text())
            payload['beam_events'][0]['end']=(BASE+timedelta(seconds=1)).isoformat();target.write_text(json.dumps(payload))
            with self.assertRaisesRegex(ValueError,'events disagree'):load_processed_images(root)

    def test_reducers_exclude_disruption_and_retain_ancestry(self):
        valid=np.full((4,4),8.);black=np.zeros((4,4))
        result,state=aggregate_frames([valid,black],[states(),states(True)])
        np.testing.assert_equal(result.values,8);np.testing.assert_equal(result.valid_count,1)
        self.assertEqual(result.nominal_count,2);self.assertTrue(state['reason_BEAM_DISRUPTION'].all())
        result,state=aggregate_frames([black,black],[states(True),states(True)])
        self.assertTrue(np.isnan(result.values).all());self.assertFalse(result.valid_count.any())
        values,state,count=spatial_average(black,states(True),2)
        self.assertTrue(np.isnan(values).all());self.assertFalse(count['valid_count'].any())
        self.assertTrue(state['reason_BEAM_DISRUPTION'].all())

    def test_deduplicate_full_interval_merge_then_threshold(self):
        # One 12 s full interval crosses two disjoint exposure windows.
        audit=bounded([0,12],[(0,1),(10,11)])['beam_gap_audit']
        events=beam_events_from_audits([[audit],[audit]])
        self.assertEqual(len(events),1);self.assertEqual(events[0]['duration_seconds'],12)
        self.assertEqual(len(events[0]['constituents']),4)
        from matplotlib.figure import Figure
        fig=Figure();axis=fig.subplots();axis.plot([0,1,2],[8,np.nan,10])
        self.assertEqual(len(annotate_disruptions([axis],events,BASE,12)),1)
        self.assertEqual(annotate_disruptions([axis],events,BASE,13),[])
        self.assertTrue(np.isnan(axis.lines[0].get_ydata()[1]))
        second=deepcopy(events[0]);second['start']=(BASE+timedelta(seconds=12)).isoformat();second['end']=(BASE+timedelta(seconds=15)).isoformat()
        self.assertEqual(len(annotate_disruptions([axis],events+[second],BASE,15)),1)

    def test_crop_and_merge_preserve_invalid_support(self):
        from test_v3_handover_integration import DerivedIntegrationTests
        fixture_case=DerivedIntegrationTests();fixture_case.setUp()
        self.addCleanup(fixture_case.doCleanups)
        valid=fixture_case.write(0,np.full((4,4),8.))
        disrupted=fixture_case.write(1,np.zeros((4,4)))
        audit=bounded([0,12],[(0,2)])['beam_gap_audit']
        tifffile.imwrite(disrupted,np.zeros((4,4),np.float32),metadata=None,description=json.dumps({
            'beam_disruption':True,'validity_required':True,'beam_gap_audit':audit,
            'AcquisitionTime':BASE.isoformat()}))
        np.savez_compressed(str(disrupted)+'.validity.npz',**states(True))
        session=fixture_case.session([valid,disrupted],images={'frames_per_merge':2,'merge_method':'mean',
            'crop_roi':{'x0':2,'y0':2,'r0':1}})
        session.config['corrections']['input_already_beam_ob_corrected']=True
        result=session.run('images')
        self.assertEqual(result.state.value,'completed',result.message)
        np.testing.assert_equal(session.artifacts.require('image_stack')[0],8.)
        np.testing.assert_equal(session.artifacts.require('image_contributor_counts')[0]['valid_count'],1)
        self.assertTrue(session.artifacts.require('image_pixel_states')[0]['reason_BEAM_DISRUPTION'].all())
        portable=load_processed_images(session.artifacts.require('results_dir'))
        self.assertEqual(len(portable['beam_events']),1)
        manifest=json.loads((Path(session.artifacts.require('results_dir'))/MANIFEST).read_text())
        self.assertEqual(manifest['quantitative_support_status'],'partial')
        self.assertEqual(manifest['partial_support_frame_count'],1)
        self.assertEqual(manifest['beam_placeholder_count'],0)

    def test_permissive_inventory_cannot_omit_required_mask_or_audit_failures(self):
        from test_v3_handover_integration import DerivedIntegrationTests
        from lumacam_pipeline.sections.images import validate_image_declarations
        fixture_case=DerivedIntegrationTests();fixture_case.setUp()
        self.addCleanup(fixture_case.doCleanups)
        valid=fixture_case.write(0,np.full((4,4),8.))
        disrupted=fixture_case.write(1,np.zeros((4,4)))
        audit=bounded([0,12],[(0,2)])['beam_gap_audit']
        inline={'beam_disruption':True,'validity_required':True,'beam_gap_audit':audit,
            'AcquisitionTime':BASE.isoformat()}
        session=fixture_case.session([valid,disrupted],images={'allow_partial':True})
        session.config['corrections']['input_already_beam_ob_corrected']=True
        tifffile.imwrite(disrupted,np.zeros((4,4),np.float32),metadata=None,description=json.dumps(inline))
        with self.assertRaisesRegex(Exception,'SOURCE_STATE_REQUIRED'):validate_image_declarations(session)
        np.savez_compressed(str(disrupted)+'.validity.npz',**states(True))
        inline['validity_sha256']='0'*64
        tifffile.imwrite(disrupted,np.zeros((4,4),np.float32),metadata=None,description=json.dumps(inline))
        with self.assertRaisesRegex(Exception,'SOURCE_STATE_CHANGED'):validate_image_declarations(session)
        import hashlib
        corrupt=b'invalid validity archive'
        Path(str(disrupted)+'.validity.npz').write_bytes(corrupt)
        inline['validity_sha256']=hashlib.sha256(corrupt).hexdigest()
        tifffile.imwrite(disrupted,np.zeros((4,4),np.float32),metadata=None,description=json.dumps(inline))
        with self.assertRaisesRegex(Exception,'SOURCE_STATE_INVALID'):validate_image_declarations(session)
        np.savez_compressed(str(disrupted)+'.validity.npz',**states(True))
        inline.pop('validity_sha256');inline['beam_gap_audit']['action']='observed'
        tifffile.imwrite(disrupted,np.zeros((4,4),np.float32),metadata=None,description=json.dumps(inline))
        with self.assertRaisesRegex(Exception,'DOSE_CONTRACT_INVALID'):validate_image_declarations(session)
        self.assertFalse(session.artifacts.require('results_dir').exists())

    def test_unmarked_optional_bad_mask_can_be_omitted_but_marked_mask_blocks(self):
        from test_v3_handover_integration import DerivedIntegrationTests
        from lumacam_pipeline.sections.images import validate_image_declarations
        fixture_case=DerivedIntegrationTests();fixture_case.setUp()
        self.addCleanup(fixture_case.doCleanups)
        paths=[fixture_case.write(i,np.full((4,4),8.)) for i in (0,1)]
        np.savez_compressed(str(paths[1])+'.validity.npz',invalid=np.zeros((2,2),bool))
        session=fixture_case.session(paths,images={'allow_partial':True})
        inventory=validate_image_declarations(session)
        self.assertEqual(inventory['successful_sources'],[str(paths[0])])
        self.assertEqual(inventory['failed_sources'][0]['code'],'SOURCE_STATE_INVALID')
        tifffile.imwrite(paths[1],np.full((4,4),8.,np.float32),metadata=None,
            description=json.dumps({'AcquisitionTime':BASE.isoformat(),'validity_required':True}))
        with self.assertRaisesRegex(Exception,'SOURCE_STATE_INVALID'):validate_image_declarations(session)
        self.assertFalse(session.artifacts.require('results_dir').exists())

    def test_held_partial_flags_and_nanosecond_event_instants(self):
        from lumacam_pipeline.pixel_states import merge_history_events
        from lumacam_pipeline.visualization import _measurement_event_columns
        import pandas as pd
        held=bounded([0,6],[(0,6)])['beam_gap_audit']
        event=beam_events_from_audits([[held]])[0]
        self.assertEqual(event['reason'],'BEAM_HISTORY_HELD')
        self.assertEqual(event['action'],'held')
        tiny={'event_type':'beam_history_missing','start':'2026-01-01T00:00:00.000000007+00:00',
            'end':'2026-01-01T00:00:00.000000019+00:00','constituents':[]}
        merged=merge_history_events([tiny])[0]
        self.assertEqual(pd.Timestamp(merged['start']).value%1000,7)
        self.assertEqual(merged['duration_seconds'],12e-9)
        a={**tiny,'start':'2026-01-01T02:30:00+02:00','end':'2026-01-01T03:30:00+02:00'}
        b={**tiny,'start':'2026-01-01T02:10:00+01:00','end':'2026-01-01T02:40:00+01:00'}
        self.assertEqual(merge_history_events([a,b])[0]['start'],'2026-01-01T00:30:00+00:00')
        _,partial=aggregate_frames([np.full((4,4),8.),np.zeros((4,4))],[states(),states(True)])
        session=PipelineSession([],{});session.artifacts.put('beam_events',[event],'fixture')
        session.artifacts.put('image_pixel_states',[partial],'fixture')
        table=_measurement_event_columns(session,pd.DataFrame({'frame':[0]}))
        self.assertFalse(table.beam_disruption.iloc[0]);self.assertTrue(table.beam_disruption_partial_support.iloc[0])

    def test_synchronized_signed_video_black_overlay_and_valid_restoration(self):
        from contextlib import contextmanager
        from unittest.mock import patch
        from lumacam_pipeline.legacy_backend import operando_plots as plots
        for surface in (False,True):
            captured=[]
            class Writer:
                def __init__(self,**kwargs):pass
                @contextmanager
                def saving(self,figure,*args,**kwargs):
                    self.figure=figure
                    yield
                def grab_frame(self):
                    overlay=next(a for a in self.figure.artists if hasattr(a,'get_facecolor'))
                    self.figure.canvas.draw()
                    image=np.asarray(self.figure.canvas.buffer_rgba())
                    x,y=overlay.get_transform().transform((.15,.15))
                    vertices=sum(getattr(collection,'_vec',np.empty((4,0))).shape[1] for axis in self.figure.axes if getattr(axis,'name','')=='3d' for collection in axis.collections)
                    captured.append((overlay.get_visible(),image[image.shape[0]-int(y),int(x),:3].copy(),vertices))
            with tempfile.TemporaryDirectory() as directory,patch.object(plots,'FFMpegWriter',Writer):
                times=[BASE+timedelta(seconds=t) for t in (0,100,400)]
                result=plots.make_potential_image_video_uniform_time(times,[0.,1.,2.],times,
                    [np.full((4,4),3.),np.full((4,4),np.nan),np.full((4,4),3.)],str(Path(directory)/'video.mp4'),
                    render_3d=surface,beam_disrupted_frames=[False,True,False],vmin=-5,vmax=5,image_tolerance_seconds=90,
                    pixel_size=None,scalebar_length=0,dt_seconds=60,include_terminal_frame=True,dpi=60)
                import pandas as pd
                audit=pd.read_csv(result['timing_csv']);summary=json.loads(result['timing_json'].read_text())
                row=audit.loc[audit.elapsed_seconds==240].iloc[0]
                self.assertEqual(row.image_status,'no_acquisition_data');self.assertFalse(row.beam_disruption)
                self.assertEqual(summary['beam_disruption_placeholder_frame_count'],int((audit.image_status=='beam_disruption_placeholder').sum()))
            self.assertTrue(captured[1][0]);np.testing.assert_equal(captured[1][1],0)
            self.assertFalse(captured[4][0])
            if surface:self.assertEqual(captured[4][2],0)
            self.assertFalse(captured[-1][0])

    def test_mixed_held_rejected_interval_deduplicates_before_classification(self):
        held=bounded([0,8,16,18],[(0,1)])['beam_gap_audit']
        rejected=bounded([0,8,16,18],[(2,16)])['beam_gap_audit']
        events=beam_events_from_audits([[held],[rejected]])
        self.assertEqual(len(events),1)
        self.assertEqual(events[0]['event_type'],'beam_history_missing')
        self.assertEqual(events[0]['duration_seconds'],16.)
        self.assertEqual({row['action'] for row in events[0]['constituents']},{'held','beam_disruption'})

    def test_production_combined_plot_origin_axes_and_unset(self):
        from unittest.mock import patch
        from lumacam_pipeline.sections.outputs import CombinedPlotSection
        from lumacam_pipeline import backends
        with tempfile.TemporaryDirectory() as directory:
            session,_,_=fixture(directory)
            times=session.artifacts.require('image_times')
            event=beam_events_from_audits([[bounded([0,12],[(2,6)])['beam_gap_audit']]])
            for key,value in {'echem_times':times,'echem_potential':[0.,1.,2.],
                    'image_metric_values':[8,np.nan,10],'beam_events':event}.items():session.artifacts.put(key,value,'fixture')
            original=backends.nci_plots().plot_potential_and_thickness
            captured=[]
            def track(*args,**kwargs):
                figure=original(*args,**kwargs);figure.add_axes([.95,.1,.01,.2]);captured.append(figure)
                return figure
            for threshold in (0,None):
                session.config['visualization']['beam_disruption_annotation_seconds']=threshold
                with patch.object(backends.nci_plots(),'plot_potential_and_thickness',side_effect=track):
                    CombinedPlotSection().run(session,{'thickness_traces':'nci','dpi':60})
                figure=captured[-1]
                self.assertEqual(len(figure.axes[-1].patches),0)
                for axis in figure._lumacam_time_axes:
                    self.assertEqual(len(axis.patches),0 if threshold is None else 1)
                    if threshold is not None:
                        x=axis.patches[0].get_xy()[:,0]
                        self.assertAlmostEqual(x.min(),2/3600);self.assertAlmostEqual(x.max(),14/3600)
            # Legacy naive cadence remains usable; its gap cannot establish UTC.
            import pandas as pd
            from lumacam_pipeline.visualization import disruption_events,_measurement_event_columns
            session.artifacts.put('beam_events',[],'fixture')
            session.artifacts.put('image_times',[BASE.replace(tzinfo=None),BASE.replace(tzinfo=None)+timedelta(seconds=900)],'fixture')
            self.assertEqual(disruption_events(session),[])
            table=_measurement_event_columns(session,pd.DataFrame({'frame':[0,1]}))
            self.assertIn('no declared timezone',table.disruption_event_timing_warning.iloc[0])

    def test_inactive_recipe_identity_and_unset_annotation(self):
        session=PipelineSession([],{'timing':{'beam_gap_policy':'strict','beam_gap_hold_seconds':3}})
        before=recipe_for(session,'images');session.config['timing']['beam_gap_hold_seconds']=19
        self.assertEqual(before,recipe_for(session,'images'))
        from matplotlib.figure import Figure
        axis=Figure().subplots()
        self.assertEqual(annotate_disruptions([axis],[],BASE,None),[])
        self.assertEqual(len(axis.patches),0)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'legacy.tiff';tifffile.imwrite(path,np.zeros((2,2),np.float32))
            loaded=load_processed_images(path)
            self.assertTrue(np.all(loaded['images'][0]==0));self.assertEqual(loaded['beam_events'],[])


def render_synthetic(root):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    import pandas as pd
    root=Path(root);session,published,audits=fixture(root)
    loaded=load_processed_images(published)
    session.artifacts.put('beam_events',loaded['beam_events'],'synthetic')
    fig=Figure(figsize=(10,4),constrained_layout=True);FigureCanvasAgg(fig)
    axis,display=fig.subplots(1,2,gridspec_kw={'width_ratios':[2.3,1]})
    origin=loaded['times'][0]
    elapsed=[(stamp-origin).total_seconds()/3600 for stamp in loaded['times']]
    axis.plot(elapsed,[8,np.nan,10],marker='o',color='#274e75')
    annotate_disruptions([axis],loaded['beam_events'],origin,0)
    axis.set(xlabel='Hours since first synthetic frame',ylabel='Synthetic signal (a.u.)',xlim=(-.0003,.005),ylim=(0,12))
    _draw_frame(display,loaded['images'][1],session,{},1,(0,10))
    fig.suptitle('SYNTHETIC: invalid frames break quantitative support')
    fig.savefig(root/'bounded_beam_consumers.png',dpi=150)
    fig.savefig(root/'overview.pdf')
    table=pd.DataFrame({'frame':[0,1,2],'time':loaded['times'],'value':[8,np.nan,10],
        'label':['Synthetic signal (a.u.)']*3})
    _measurement_event_columns(session,table).to_csv(root/'image_measurements.csv',index=False)
    (root/'README.txt').write_text('SYNTHETIC ONLY. Stored placeholder is zero; quantitative value is missing. Beam span uses full log endpoints. No physical calibration or proposal data used.\\n')
    return root
