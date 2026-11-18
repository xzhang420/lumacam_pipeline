"""Actual PDF and rendered-frame checks for bounded Terra legibility repairs."""
from datetime import datetime,timedelta,timezone
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile

from lumacam_pipeline.image_plots import plot_images
from lumacam_pipeline.reports import create_report
from lumacam_pipeline.section import SectionState
from lumacam_pipeline.visualization import open_visualization


class VisualTruthTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);self.start=datetime(2026,1,1,tzinfo=timezone.utc)

    def view(self,name,*,heterogeneous=False):
        source=self.root/name;source.mkdir()
        for index,seconds in enumerate((0,60,600)):
            image=np.arange(64,dtype=np.float32).reshape(8,8)+2*index if heterogeneous else np.full((8,8),2*index,np.float32)
            tifffile.imwrite(source/f'{index}.tiff',image,metadata=None,
                description=f'AcquisitionTime:{(self.start+timedelta(seconds=seconds)).isoformat()}')
        view=open_visualization(source,profile=name,output_root=self.root/'profiles',
            config={'reports':{'enabled':False},'input':{'quantity_kind':'generic_signal','unit':'a.u.'}})
        outcome=view.run('image_measurements');self.assertEqual(outcome.state,SectionState.COMPLETED,outcome.message)
        return view

    def pdf_text(self,path):
        executable=shutil.which('pdftotext')
        if executable is None:self.skipTest('pdftotext is required to inspect actual PDF text')
        result=subprocess.run([executable,str(path),'-'],check=True,capture_output=True,text=True)
        return ' '.join(result.stdout.split())

    def test_unavailable_movie_pdf_never_claims_a_delivered_still_or_link(self):
        view=self.view('unavailable');view.configure('image_video',enabled=True)
        with patch('shutil.which',return_value=None):outcome=view.run('image_video')
        self.assertEqual(outcome.state,SectionState.FAILED)
        report=create_report(view.artifacts.require('results_dir'))
        for text in (report['markdown'].read_text(),self.pdf_text(report['pdf'])):
            self.assertIn('unavailable',text)
            self.assertIn('No current movie still or playable movie link is included.',text)
            self.assertNotIn('PDF contains a still and link',text)
        self.assertNotIn('[Open external movie]',report['markdown'].read_text())

    @unittest.skipUnless(shutil.which('ffmpeg'),'FFmpeg required for an actually delivered movie')
    def test_delivered_movie_pdf_retains_true_still_and_link_statement(self):
        view=self.view('delivered')
        view.configure('image_video',enabled=True,fps=2,dpi=45,figsize=[4,4],timing_mode='image_sequence')
        outcome=view.run('image_video');self.assertEqual(outcome.state,SectionState.COMPLETED,outcome.message)
        self.assertTrue(outcome.outputs['image_video_path'].is_file())
        self.assertTrue(outcome.outputs['image_video_still_path'].is_file())
        report=create_report(view.artifacts.require('results_dir'))
        for text in (report['markdown'].read_text(),self.pdf_text(report['pdf'])):
            self.assertIn('PDF contains a still and link, not embedded MP4 playback.',text)
        self.assertIn('[Open external movie]',report['markdown'].read_text())

    def test_bright_panel_key_has_consistent_dark_outline_in_actual_raster(self):
        images=[np.full((12,12),value,float) for value in (0,2,4)]
        figure,axes=plot_images(images,[0,1,2],pixel_size=1,cbar_ranges=[(0,4)]*3,
            cbar_mode='shared right',cbar_fontname='DejaVu Sans',label_fontname='DejaVu Sans',
            scalebar_mode='none',panel_labels=['a','b','c'],label_fontsize=18,
            ncols=3,nrows=1,figsize=(7,3),image_origin='upper')
        try:
            figure.canvas.draw();renderer=figure.canvas.get_renderer()
            labels=[text for axis in figure.axes for text in axis.texts if text.get_text() in {'a','b','c'}]
            self.assertEqual(len(labels),3)
            for text in labels:
                self.assertEqual(len(text.get_path_effects()),1)
                self.assertEqual(text.get_color(),'white')
            key=next(text for text in labels if text.get_text()=='c')
            bbox=key.get_window_extent(renderer).expanded(1.1,1.1)
            pixels=np.asarray(figure.canvas.buffer_rgba());height=pixels.shape[0]
            crop=pixels[max(0,height-int(np.ceil(bbox.y1))):height-int(np.floor(bbox.y0)),
                max(0,int(np.floor(bbox.x0))):int(np.ceil(bbox.x1)),:3]
            self.assertGreater(np.count_nonzero(np.max(crop,axis=2)<60),5,'The pale panel needs visible dark stroke pixels.')
            self.assertGreater(np.count_nonzero(np.min(crop,axis=2)>230),5,'White key pixels must remain visible.')
            for axis,value in zip([axis for axis in figure.axes if axis.images],(0,2,4)):
                np.testing.assert_array_equal(axis.images[0].get_array(),np.full((12,12),value))
        finally:plt.close(figure)

    @unittest.skipUnless(shutil.which('ffmpeg'),'FFmpeg required for actual combined 3D writer frames')
    def test_3d_gap_banner_clears_vertical_ticks_and_preserves_audit_grid(self):
        from matplotlib.animation import FFMpegWriter
        for heterogeneous in (False,True):
            with self.subTest(heterogeneous=heterogeneous):
                view=self.view('surface_'+str(heterogeneous),heterogeneous=heterogeneous)
                times=view.artifacts.require('image_times')
                view.artifacts.put('echem_times',[times[0],times[-1]],'synthetic_ec')
                view.artifacts.put('echem_potential',np.array([0.,.2]),'synthetic_ec')
                view.configure('combined_video',enabled=True,render_3d=True,surface_stride=1,
                    fps=2,dt_seconds=60,dpi=60,image_tolerance_seconds=45,pause_gap_minutes=2,
                    image_gap_minutes=2,thickness_traces='nci',scalebar_length_um=0)
                boxes=[];original=FFMpegWriter.grab_frame
                def capture(writer,**kwargs):
                    figure=writer.fig;figure.canvas.draw();renderer=figure.canvas.get_renderer();axis=figure.axes[1]
                    for text in axis.texts:
                        if text.get_visible() and 'No acquisition data' in text.get_text():
                            banner=text.get_bbox_patch().get_window_extent(renderer)
                            # get_ticklabels() calls _update_ticks() and on
                            # Matplotlib 3.10 resets projected 3D label positions
                            # to raw data coordinates. Inspect the labels that
                            # were actually drawn, without resetting geometry.
                            ticks=[label.get_window_extent(renderer) for tick in axis.zaxis.get_major_ticks()
                                for label in (tick.label1,tick.label2) if label.get_visible() and label.get_text()]
                            boxes.append((banner,ticks,text.get_text()))
                    return original(writer,**kwargs)
                with patch.object(FFMpegWriter,'grab_frame',capture):outcome=view.run('combined_video')
                self.assertEqual(outcome.state,SectionState.COMPLETED,outcome.message)
                self.assertTrue(boxes)
                for banner,ticks,text in boxes:
                    self.assertIn('Nearest-image offset:',text)
                    for tick in ticks:self.assertFalse(banner.overlaps(tick),'Gap banner must leave vertical-axis ticks readable.')
                table=pd.read_csv(outcome.outputs['combined_video_timing_path'])
                self.assertEqual(table.elapsed_seconds.tolist(),list(range(0,601,60)))
                self.assertEqual(table.image_gap.tolist(),[False,False]+[True]*8+[False])
                self.assertEqual(table.image_index.iloc[-1],2)


if __name__=='__main__':unittest.main()
