"""D09 report evidence: exact dependencies, portable scopes and visible limits."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import os
import shutil

import numpy as np
import tifffile

from lumacam_pipeline.visualization import open_visualization, save_visualization_settings
from lumacam_pipeline.reports import create_report
from lumacam_pipeline.evidence_graph import collect_profile_evidence
from lumacam_pipeline.section import SectionState

class ReportEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)

    def profile(self,name='source',*,figures=True):
        inputs=self.root/name;inputs.mkdir()
        for index,value in enumerate((0.,2.,4.)):
            tifffile.imwrite(inputs/f'{index}.tiff',np.full((8,8),value,np.float32),metadata=None,
                description=f'AcquisitionTime:2026-08-20T12:0{index}:00+00:00')
        view=open_visualization(inputs,config={'reports':{'enabled':False}})
        for action in (['image_measurements','selection','image_plot'] if figures else ['image_measurements']):
            outcome=view.run(action);self.assertEqual(outcome.state,SectionState.COMPLETED,outcome.message)
        return view

    def author_claim(self,view):
        root=view.artifacts.require('results_dir');graph=collect_profile_evidence(root)
        csv=next(node for node in graph['artifacts'].values() if node['path'].endswith('image_measurements.csv'))
        (root/'interpretation.json').write_text(json.dumps({'schema_version':2,
            'summary':[{'heading':'Observed rise','observation':'Mean rises from 0 to 4.',
                'conclusion':'Recorded signal increased.','evidence_ids':[csv['evidence_id']]}]}))
        return root,csv['evidence_id']

    def test_flat_native_ec_csv_does_not_overwrite_loaded_input_evidence(self):
        view=self.profile(figures=False)
        view.config['visualization']['export_layout']='flat'
        source=self.root/'echem.txt'
        source.write_text('time/s\tEwe/V\t<I>/mA\tCapacity/mA.h\n'+
            '\n'.join(f'2026-08-20T12:0{i}:00Z\t.2\t-1\t{i/10}' for i in range(3)))
        view.configure('electrochemistry',enabled=True,path=str(source),capacity_semantics='disabled',thickness_requested=False,report_summary=False)
        outcome=view.run('electrochemistry');self.assertEqual(outcome.state,SectionState.COMPLETED,outcome.message)
        root=view.artifacts.require('results_dir');loaded=root/'tables/electrochemistry_loaded.csv'
        before=loaded.read_bytes()
        view.configure('csv_export',include_comparison=False)
        outcome=view.run('csv_export');self.assertEqual(outcome.state,SectionState.COMPLETED,outcome.message)
        self.assertTrue((root/'tables/electrochemistry.csv').is_file())
        self.assertEqual(loaded.read_bytes(),before)
        ec=[row for row in collect_profile_evidence(root)['artifacts'].values() if row['section']=='electrochemistry']
        self.assertTrue(ec);self.assertTrue(all(row['status']=='current' for row in ec))

    def test_numeric_fits_hdu_string_and_integer_keep_same_evidence(self):
        from astropy.io import fits
        source=self.root/'image.fits';hdu=fits.PrimaryHDU(np.ones((8,8),np.float32));hdu.header['BUNIT']='counts';hdu.writeto(source)
        view=open_visualization(source,config={'reports':{'enabled':False},'input':{'fits_hdu':'0'}})
        outcome=view.run('image_measurements');self.assertEqual(outcome.state,SectionState.COMPLETED,outcome.message)
        root=view.artifacts.require('results_dir')
        self.assertTrue(all(row['status']=='current' for row in collect_profile_evidence(root)['artifacts'].values()))
        view.config['input']['fits_hdu']=0;save_visualization_settings(view)
        self.assertTrue(all(row['status']=='current' for row in collect_profile_evidence(root)['artifacts'].values()))

    def test_roi_change_withholds_old_plot_csv_and_claim(self):
        view=self.profile();root,_=self.author_claim(view)
        self.assertIn('Recorded signal increased.',create_report(root)['markdown'].read_text())
        view.configure('image_measurements',region='circle',roi={'x0':4,'y0':4,'r0':2})
        save_visualization_settings(view)
        text=create_report(root)['markdown'].read_text()
        self.assertIn('STALE_EVIDENCE',text)
        self.assertNotIn('Recorded signal increased.',text)
        self.assertNotIn('Minimum / maximum',text)
        self.assertNotIn('Existing numerical and figure results are usable.',text)
        self.assertIn('Stale or unverified results remain withheld',text)

    def test_singleton_samples_remain_visible_without_connecting_gaps(self):
        from datetime import datetime,timedelta,timezone
        import matplotlib.pyplot as plt
        from lumacam_pipeline.legacy_backend.operando_plots import plot_potential_and_thickness
        from lumacam_pipeline.reports import ResultReport,_measurements
        from lumacam_pipeline import reports
        start=datetime(2026,1,1,tzinfo=timezone.utc)
        times=[start+timedelta(seconds=s) for s in (0,60,600)]
        figure=plot_potential_and_thickness([times[0],times[-1]],np.array([0.,.2]),
            img_datetime_series=times,avg_thickness_series=np.array([0.,2.,4.]),plot_thickness=True,
            thickness_traces='nci',pause_gap_minutes=2,image_gap_minutes=2,show=False)
        try:
            for axis,expected in zip(figure.axes[:2],([0.,.2],[0.,2.,4.])):
                line=next(line for line in axis.lines if len(line.get_ydata())>=len(expected))
                self.assertNotIn(line.get_marker(),(None,'None','',' '))
                values=np.asarray(line.get_ydata(),dtype=float)
                np.testing.assert_array_equal(values[np.isfinite(values)],expected)
                self.assertTrue(np.isnan(values).any(),'Long gaps must still break the line.')
        finally:plt.close(figure)
        table=self.root/'measurements.csv'
        table.write_text('frame,value,label,time\n'+''.join(
            f'{i},{value},Signal (a.u.),{stamp.isoformat()}\n' for i,(value,stamp) in enumerate(zip((0,2,4),times))))
        figures=[];original=reports._new_figure
        def capture(size):
            figure=original(size);figures.append(figure);return figure
        with patch.object(reports,'_new_figure',side_effect=capture):
            _measurements(ResultReport(self.root,'Synthetic'),table,self.root)
        line=figures[0].axes[0].lines[0]
        self.assertNotIn(line.get_marker(),(None,'None','',' '))
        self.assertTrue(np.isnan(np.asarray(line.get_ydata())).any())
        self.assertEqual(line.get_ydata()[-1],4)

    @unittest.skipUnless(shutil.which('ffmpeg'),'FFmpeg required')
    def test_combined_gap_frames_label_playback_and_keep_trace_markers(self):
        from datetime import timedelta
        from matplotlib.animation import FFMpegWriter
        import pandas as pd
        view=self.profile(figures=False);start=view.artifacts.require('image_times')[0]
        times=[start+timedelta(seconds=s) for s in (0,60,600)]
        view.artifacts.put('image_times',times,'synthetic_times')
        view.artifacts.put('echem_times',[times[0],times[-1]],'synthetic_ec')
        view.artifacts.put('echem_potential',np.array([0.,.2]),'synthetic_ec')
        view.configure('combined_video',enabled=True,fps=2,dt_seconds=60,dpi=40,
            image_tolerance_seconds=45,pause_gap_minutes=2,image_gap_minutes=2,
            thickness_traces='nci',scalebar_label='')
        frames=[];original=FFMpegWriter.grab_frame
        def capture(writer,**kwargs):
            figure=writer.fig;axis=figure.axes[1]
            frames.append({'title':axis.get_title(),
                'texts':[text.get_text() for text in axis.texts if text.get_visible()],
                'image':np.asarray(axis.images[0].get_array()).copy(),
                'markers':[line.get_marker() for ax in figure.axes if ax is not axis for line in ax.lines
                    if len(line.get_ydata())>2]})
            return original(writer,**kwargs)
        with patch.object(FFMpegWriter,'grab_frame',capture):outcome=view.run('combined_video')
        self.assertEqual(outcome.state,SectionState.COMPLETED,outcome.message)
        table=pd.read_csv(outcome.outputs['combined_video_timing_path'])
        self.assertEqual(len(frames),11)
        self.assertEqual(table.elapsed_seconds.iloc[-1],600)
        self.assertEqual(table.image_index.iloc[-1],2)
        self.assertFalse(table.image_gap.iloc[-1])
        np.testing.assert_array_equal(frames[-1]['image'],np.full((8,8),4.))
        for index in (2,6,9):self.assertFalse(np.isfinite(frames[index]['image']).any())
        for index in (2,6,9):
            self.assertTrue(table.image_gap.iloc[index])
            self.assertIn('Playback @',frames[index]['title'])
            self.assertNotIn('Image @',frames[index]['title'])
            self.assertNotIn('Acquired',frames[index]['title'])
            self.assertTrue(any('No acquisition data' in text for text in frames[index]['texts']))
            self.assertTrue(any('offset' in text for text in frames[index]['texts']))
        self.assertTrue(all(marker not in (None,'None','',' ') for marker in frames[-1]['markers']))

    @unittest.skipUnless(shutil.which('ffmpeg'),'FFmpeg required')
    def test_surface_movie_colour_scale_clears_z_axis_label(self):
        from matplotlib.animation import FFMpegWriter
        view=self.profile(figures=False)
        view.configure('image_video',render_3d=True,timing_mode='elapsed_time',dt_seconds=30,
            dpi=60,figsize=[4,4],surface_zlabel='Signal (a.u.)',colorbar_label='Signal (a.u.)')
        frames=[];original=FFMpegWriter.grab_frame
        def capture(writer,**kwargs):
            figure=writer.fig;figure.canvas.draw();renderer=figure.canvas.get_renderer()
            axis,cbar=figure.axes[:2]
            frames.append((axis.zaxis.label.get_window_extent(renderer),cbar.get_tightbbox(renderer),figure.bbox))
            return original(writer,**kwargs)
        with patch.object(FFMpegWriter,'grab_frame',capture):outcome=view.run('image_video')
        self.assertEqual(outcome.state,SectionState.COMPLETED,outcome.message)
        self.assertGreater(len(frames),2)
        for label,colourbar,canvas in frames:
            self.assertFalse(label.overlaps(colourbar),'Surface unit must not overlap colour scale.')
            self.assertTrue(canvas.contains(label.x0,label.y0) and canvas.contains(label.x1,label.y1),
                'Surface unit must remain inside the rendered movie frame.')
            self.assertTrue(canvas.contains(colourbar.x0,colourbar.y0) and canvas.contains(colourbar.x1,colourbar.y1),
                'Colour scale label and ticks must remain inside the rendered movie frame.')

    @unittest.skipUnless(shutil.which('ffmpeg'),'FFmpeg required')
    def test_heterogeneous_combined_pixels_have_local_quantity_labels_and_spatial_axes(self):
        from matplotlib.animation import FFMpegWriter
        for calibrated in (False,True):
            source=self.root/('thickness' if calibrated else 'generic');source.mkdir()
            for index in range(3):
                tifffile.imwrite(source/f'{index}.tiff',np.arange(64,dtype=np.float32).reshape(8,8)+2*index,
                    metadata=None,description=f'AcquisitionTime:2026-08-20T12:0{index}:00+00:00')
            unit='um' if calibrated else 'a.u.'
            mean_label='Mean thickness (µm)' if calibrated else 'ROI mean signal (a.u.)'
            local_label='Thickness (µm)' if calibrated else 'Image value (a.u.)'
            view=open_visualization(source,config={'reports':{'enabled':False},
                'input':{'unit':unit,'quantity_kind':'calibrated_thickness' if calibrated else 'generic_signal',
                    'pixel_size_um':20 if calibrated else None},
                'image_measurements':{'label':mean_label}})
            self.assertEqual(view.run('image_measurements').state,SectionState.COMPLETED)
            times=view.artifacts.require('image_times')
            view.artifacts.put('echem_times',[times[0],times[-1]],'synthetic_ec')
            view.artifacts.put('echem_potential',np.array([0.,.2]),'synthetic_ec')
            for surface in (False,True):
                with self.subTest(calibrated=calibrated,surface=surface):
                    view.configure('combined_video',enabled=True,render_3d=surface,fps=2,dt_seconds=120,dpi=60,
                        image_tolerance_seconds=10,thickness_traces='nci',surface_stride=1)
                    frames=[];original=FFMpegWriter.grab_frame
                    def capture(writer,**kwargs):
                        figure=writer.fig;figure.canvas.draw();renderer=figure.canvas.get_renderer()
                        axis=figure.axes[1];bar=figure.axes[-1]
                        # The twinned aggregate axis is inserted before the colourbar.
                        aggregate=next(line for ax in figure.axes for line in ax.lines if line.get_label()==mean_label)
                        frames.append({'local_label':bar.get_xlabel() if surface else bar.get_ylabel(),
                            'zlabel':axis.get_zlabel() if surface else '',
                            'xlabel':axis.get_xlabel(),'ylabel':axis.get_ylabel(),'xlim':axis.get_xlim(),
                            'xticks':axis.get_xticks(),'yticks':axis.get_yticks(),
                            'aggregate':np.asarray(aggregate.get_ydata()),
                            'pixel_range':axis.collections[0].get_clim() if surface else
                                (np.min(axis.images[0].get_array()),np.max(axis.images[0].get_array())),
                            'bounds':[(text.get_window_extent(renderer),figure.bbox) for text in
                                (axis.xaxis.label,axis.yaxis.label,axis.zaxis.label)] if surface else []})
                        return original(writer,**kwargs)
                    with patch.object(FFMpegWriter,'grab_frame',capture):outcome=view.run('combined_video')
                    self.assertEqual(outcome.state,SectionState.COMPLETED,outcome.message)
                    self.assertTrue(frames)
                    for frame in frames:
                        self.assertEqual(frame['local_label'],local_label)
                        np.testing.assert_array_equal(frame['aggregate'][np.isfinite(frame['aggregate'])],[31.5,33.5,35.5])
                        self.assertGreater(frame['pixel_range'][1]-frame['pixel_range'][0],60)
                        if surface:
                            self.assertEqual(frame['zlabel'],local_label)
                            spatial_unit='µm' if calibrated else 'pixel'
                            self.assertEqual(frame['xlabel'],f'x ({spatial_unit})')
                            self.assertEqual(frame['ylabel'],f'y ({spatial_unit})')
                            self.assertGreater(len(frame['xticks']),1);self.assertGreater(len(frame['yticks']),1)
                            self.assertEqual(frame['xlim'],(0,140) if calibrated else (0,7))
                            for label,canvas in frame['bounds']:
                                self.assertTrue(canvas.contains(label.x0,label.y0) and canvas.contains(label.x1,label.y1))

    def test_combined_backend_explicit_spatial_axis_hide_is_honoured(self):
        from contextlib import contextmanager
        from datetime import datetime,timedelta,timezone
        from lumacam_pipeline.legacy_backend import operando_plots as plots
        captured=[]
        class Writer:
            def __init__(self,**kwargs):pass
            @contextmanager
            def saving(writer,figure,*args,**kwargs):writer.figure=figure;yield writer
            def grab_frame(writer):
                axis=writer.figure.axes[1]
                captured.append((axis.get_xlabel(),axis.get_ylabel(),len(axis.get_xticks()),len(axis.get_yticks())))
        start=datetime(2026,1,1,tzinfo=timezone.utc);times=[start,start+timedelta(seconds=60)]
        with patch.object(plots,'FFMpegWriter',Writer):
            plots.make_potential_image_video_uniform_time(times,[0,.2],times,[np.zeros((8,8)),np.ones((8,8))],
                str(self.root/'hidden_axes.mp4'),render_3d=True,dt_seconds=60,pixel_size=None,
                scalebar_length=0,scale_label='',show_spatial_axes=False,cbar_label='Image value (a.u.)')
        self.assertTrue(captured);self.assertTrue(all(row==('','',0,0) for row in captured))

    def test_combined_terminal_frame_requires_explicit_opt_in_and_never_extrapolates(self):
        from contextlib import contextmanager
        from datetime import datetime,timedelta,timezone
        import pandas as pd
        from lumacam_pipeline.legacy_backend import operando_plots as plots
        captured=[]
        class Writer:
            def __init__(self,**kwargs):pass
            @contextmanager
            def saving(writer,figure,*args,**kwargs):writer.figure=figure;yield writer
            def grab_frame(writer):captured.append(float(writer.figure.axes[0].lines[1].get_xdata()[0])*3600)
        start=datetime(2026,1,1,tzinfo=timezone.utc)
        for number,(options,step,expected) in enumerate((({},5,[10.,15.]),
            ({'include_terminal_frame':True},5,[10.,15.,20.]),
            ({'include_terminal_frame':True},6,[10.,16.]))):
            with self.subTest(options=options,step=step):
                captured.clear();path=self.root/f'terminal_{number}.mp4'
                with patch.object(plots,'FFMpegWriter',Writer):
                    plots.make_potential_image_video_uniform_time(
                        [start+timedelta(seconds=s) for s in (10,20)],[1,2],
                        [start,start+timedelta(seconds=30)],[np.ones((4,4)),np.ones((4,4))*2],
                        str(path),dt_seconds=step,scalebar_length=0,scale_label='',limit_to_overlap=True,**options)
                self.assertEqual(captured,expected)
                table=pd.read_csv(path.with_name(path.stem+'_timing.csv'))
                self.assertEqual(table.elapsed_seconds.tolist(),expected)

    def test_local_pixel_quantity_labels_preserve_kind_and_units_without_material_guess(self):
        from lumacam_pipeline.sections.outputs import _local_image_label
        view=self.profile(figures=False)
        for kind,unit,expected in (
            ('generic_signal','um','Image value (µm)'),
            ('generic_signal','nm','Image value (nm)'),
            ('reconstructed_counts','counts','Reconstructed counts (counts)'),
            ('normalized_counts','counts','Normalized counts (counts)'),
            ('reference_ratio','1','Reference ratio (1)'),
            ('calibrated_thickness','um','Thickness (µm)')):
            view.artifacts.put('image_quantity',{'kind':kind,'unit':unit},'synthetic_quantity')
            self.assertEqual(_local_image_label(view),expected)

    def test_cited_csv_bytes_change_invalidates_claim(self):
        view=self.profile();root,_=self.author_claim(view)
        csv=next((root/'tables').glob('*/image_measurements.csv'));csv.write_text(csv.read_text()+'\n')
        text=create_report(root)['markdown'].read_text()
        self.assertNotIn('Recorded signal increased.',text)
        self.assertIn('Scientific interpretation needs review',text)

    def test_unrelated_movie_setting_does_not_invalidate_measurement_claim(self):
        view=self.profile();root,evidence_id=self.author_claim(view)
        view.configure('image_video',fps=12,cmap='viridis');save_visualization_settings(view)
        graph=collect_profile_evidence(root)
        self.assertEqual(graph['artifacts'][evidence_id]['status'],'current')
        self.assertIn('Recorded signal increased.',create_report(root)['markdown'].read_text())

    def test_same_profile_basename_has_distinct_scope(self):
        views=[self.profile(name,figures=False) for name in ('one','two')]
        graphs=[collect_profile_evidence(view.artifacts.require('results_dir')) for view in views]
        self.assertNotEqual(graphs[0]['scope_id'],graphs[1]['scope_id'])
        self.assertTrue(set(graphs[0]['artifacts']).isdisjoint(graphs[1]['artifacts']))

    def test_portable_profile_identity_and_claim_survive_relocation(self):
        view=self.profile();root,evidence_id=self.author_claim(view)
        original_scope=collect_profile_evidence(root)['scope_id']
        moved=self.root/'copied profile ü';shutil.copytree(root,moved)
        graph=collect_profile_evidence(moved)
        self.assertEqual(graph['scope_id'],original_scope)
        self.assertIn(evidence_id,graph['artifacts'])
        self.assertIn('Recorded signal increased.',create_report(moved)['markdown'].read_text())

    def test_plot_appearance_invalidates_only_claim_citing_that_plot(self):
        view=self.profile();root,_=self.author_claim(view)
        graph=collect_profile_evidence(root)
        plot=next(node for node in graph['artifacts'].values() if node['section']=='image_plot' and node['path'].endswith('.png'))
        notes=json.loads((root/'interpretation.json').read_text())
        notes['summary'].append({'heading':'Rendered scale','observation':'The image panel uses a common scale.',
            'conclusion':'This claim cites the rendered panel.','evidence_ids':[plot['evidence_id']]})
        (root/'interpretation.json').write_text(json.dumps(notes))
        view.configure('image_plot',cmap='viridis');save_visualization_settings(view)
        text=create_report(root)['markdown'].read_text()
        self.assertIn('Recorded signal increased.',text)
        self.assertNotIn('This claim cites the rendered panel.',text)

    def test_legacy_export_without_dependencies_is_separated(self):
        view=self.profile();root=view.artifacts.require('results_dir')
        record=next(path for path in (root/'records').glob('*/export.json') if json.loads(path.read_text())['section']=='image_plot')
        row=json.loads(record.read_text());row.pop('schema_version');row.pop('context')
        record.write_text(json.dumps(row))
        text=create_report(root)['markdown'].read_text()
        self.assertIn('LEGACY_UNVERIFIED_EVIDENCE',text)
        self.assertIn('historical export record',text)

    @unittest.skipUnless(shutil.which('ffmpeg'),'FFmpeg required')
    def test_actual_unrelated_movie_export_keeps_measurement_claim_current(self):
        view=self.profile();root,evidence_id=self.author_claim(view)
        view.configure('image_video',fps=2,dpi=40,figsize=[3,3])
        outcome=view.run('image_video')
        self.assertEqual(outcome.state,SectionState.COMPLETED,outcome.message)
        self.assertEqual(collect_profile_evidence(root)['artifacts'][evidence_id]['status'],'current')
        self.assertIn('Recorded signal increased.',create_report(root)['markdown'].read_text())

    def test_authored_claim_never_suppresses_critical_warning_and_first_page_figure(self):
        view=self.profile();root,_=self.author_claim(view)
        from matplotlib.backends.backend_pdf import PdfPages
        original=PdfPages.savefig;pages=[]
        def capture(pdf,fig,**kwargs):
            pages.append(fig);return original(pdf,fig,**kwargs)
        with patch.object(PdfPages,'savefig',capture):create_report(root)
        first=pages[0]
        self.assertTrue(any(axis.images for axis in first.axes))
        text=' '.join(item.get_text() for page in pages for item in page.texts)
        self.assertIn('Zero-mean measurement',text)
        self.assertIn('Recorded signal increased.',text)

    def test_report_failure_preserves_measurements_and_reports_delivery_incomplete(self):
        view=self.profile(figures=False);view.config['reports']['enabled']=True
        with patch('lumacam_pipeline.reports.create_report',side_effect=OSError('synthetic report failure')):
            outcome=view.run('selection')
        self.assertEqual(outcome.state,SectionState.COMPLETED)
        self.assertEqual(outcome.metadata['report_status'],'incomplete')
        self.assertEqual(view.artifacts.require('report_delivery_status')['status'],'incomplete')
        self.assertTrue(view.artifacts.has('image_metric_values'))
        self.assertEqual(json.loads((view.artifacts.require('results_dir')/'report_delivery.json').read_text())['status'],'incomplete')

    def test_final_replace_failure_restores_prior_complete_report_pair(self):
        view=self.profile();root=view.artifacts.require('results_dir');create_report(root)
        names=('overview.md','overview.pdf','report_evidence.json')
        before={name:(root/name).read_bytes() for name in names}
        real_replace=os.replace;failed=False
        def interrupted(source,destination):
            nonlocal failed
            if Path(destination).name=='overview.md' and not failed:
                failed=True;raise OSError('synthetic final replacement failure')
            return real_replace(source,destination)
        with patch('lumacam_pipeline.reports.os.replace',side_effect=interrupted):
            with self.assertRaisesRegex(OSError,'final replacement'):
                create_report(root,title='New generation')
        for name in names:self.assertEqual((root/name).read_bytes(),before[name])
        delivery=json.loads((root/'report_delivery.json').read_text())
        self.assertEqual(delivery['status'],'incomplete')
        self.assertIn('not updated',delivery['reason'])

    def test_missing_ffmpeg_only_blocks_movie_and_is_reported(self):
        view=self.profile()
        with patch('shutil.which',return_value=None),patch('matplotlib.animation.FFMpegWriter.isAvailable',return_value=False):
            outcome=view.run('image_video')
        self.assertEqual(outcome.state,SectionState.FAILED)
        self.assertTrue(view.artifacts.has('image_metric_values'))
        text=create_report(view.artifacts.require('results_dir'))['markdown'].read_text()
        self.assertIn('unavailable',text)
        self.assertIn('FFmpeg',text)
        self.assertIn('Minimum / maximum',text)

    @unittest.skipUnless(shutil.which('ffmpeg'),'FFmpeg required')
    def test_combined_movie_has_actual_frame_offset_gap_sidecars_and_still(self):
        import pandas as pd
        view=self.profile(figures=False)
        times=view.artifacts.require('image_times')
        view.artifacts.put('echem_times',[times[0],times[-1]],'synthetic_echem')
        view.artifacts.put('echem_potential',np.array([0.,1.]),'synthetic_echem')
        view.configure('combined_video',enabled=True,fps=2,dt_seconds=30,dpi=40,
            image_tolerance_seconds=10,pause_gap_minutes=.5,thickness_traces='nci')
        outcome=view.run('combined_video')
        self.assertEqual(outcome.state,SectionState.COMPLETED,outcome.message)
        self.assertTrue(outcome.outputs['combined_video_still_path'].is_file())
        table=pd.read_csv(outcome.outputs['combined_video_timing_path'])
        self.assertEqual(len(table),5)
        self.assertTrue(table.image_gap.any());self.assertTrue(table.echem_gap.any())
        self.assertIn('image_offset_seconds',table)
        self.assertIn('echem_offset_seconds',table)
        self.assertTrue(table.timeline_utc.str.endswith('+00:00').all())
        report=create_report(view.artifacts.require('results_dir'))
        self.assertIn('[Open external movie]',report['markdown'].read_text())
        self.assertIn('not embedded MP4 playback',report['markdown'].read_text())
        self.assertIn(b'/URI',report['pdf'].read_bytes())
        view.configure('combined_video',render_3d=True,surface_stride=2,surface_elev=30,surface_zlim=[0,4])
        from matplotlib.animation import FFMpegWriter
        boxes=[];original=FFMpegWriter.grab_frame
        def capture(writer,**kwargs):
            figure=writer.fig;figure.canvas.draw();renderer=figure.canvas.get_renderer()
            boxes.append((figure.axes[1].zaxis.label.get_window_extent(renderer),figure.bbox))
            return original(writer,**kwargs)
        with patch.object(FFMpegWriter,'grab_frame',capture):surface=view.run('combined_video')
        self.assertEqual(surface.state,SectionState.COMPLETED,surface.message)
        self.assertTrue(surface.outputs['combined_video_still_path'].is_file())
        self.assertEqual(len(pd.read_csv(surface.outputs['combined_video_timing_path'])),5)
        self.assertTrue(boxes)
        for label,canvas in boxes:
            self.assertTrue(canvas.contains(label.x0,label.y0) and canvas.contains(label.x1,label.y1),
                'Combined surface unit must remain inside the rendered movie frame.')

if __name__=='__main__':unittest.main()
