"""Programmatic notebook-control QA; no browser/cloud/hardware is used."""
from contextlib import redirect_stdout,redirect_stderr
from copy import deepcopy
import io
import json
from pathlib import Path
import tempfile
import unittest

import ipywidgets as w
import numpy as np
import tifffile

from lumacam_pipeline.config import load_config,save_config
from lumacam_pipeline.gui import LumacamPipelineGUI
from lumacam_pipeline.handover import file_digest
from lumacam_pipeline.scientific_controls import ScientificControls
from lumacam_pipeline.section import PipelineSession
from lumacam_pipeline.visualization import open_visualization,save_visualization_settings
from lumacam_pipeline.visualization_gui import VisualizationGUI


def all_widgets(widget):
    yield widget
    for child in getattr(widget,'children',()):yield from all_widgets(child)


class ScientificGuiTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);self.images=self.root/'frames';self.images.mkdir()
        for index in range(3):
            tifffile.imwrite(self.images/f'{index}.tif',np.full((6,6),index,np.float32),metadata=None,
                description=f'AcquisitionTime:2026-01-01T00:00:{index*10:02d}Z')

    def test_processing_decisions_are_typed_in_memory_with_origins(self):
        gui=LumacamPipelineGUI('exsitu',workspace='processing');controls=gui.scientific_controls
        for name,value in {'timing.beam_timezone':'Europe/Zurich','timing.beam_max_interval_seconds':'8',
            'corrections.nominal_exposure_seconds':'4','corrections.quantity_kind':'calibrated_thickness',
            'corrections.reference_thickness_um':'2'}.items():controls.fields[name].value=value
        controls.apply_current()
        self.assertEqual(gui.session.config['timing']['beam_max_interval_seconds'],8)
        self.assertEqual(gui.session.config['corrections']['reference_thickness_um'],2)
        self.assertEqual(gui.session.config.origins['corrections.nominal_exposure_seconds'],'gui_decision')
        self.assertIn('Settings save destination',controls.provenance.value)
        self.assertTrue(any('Load and publish' in str(item) for item in controls.actions.options))
        self.assertFalse(list(self.root.rglob('*.ini')))

    def test_readiness_reports_actual_required_decisions_without_any_file_writes(self):
        from lumacam_pipeline.config import initialize_config
        path=self.root/'editable.ini'
        initialize_config(path,'exsitu',values={'project':{'data_path':str(self.images),'variant':'default'},
            'corrections':{'enabled':False},'images':{'quantity_kind':'reconstructed_counts','unit':'counts'},
            'reports':{'enabled':False}})
        gui=LumacamPipelineGUI('exsitu',workspace='processing');gui.config_path.value=str(path);gui._load_config(None)
        controls=gui.scientific_controls;controls.actions.value=('project','images','average')
        before={file:file_digest(file) for file in self.root.rglob('*') if file.is_file()}
        ready=controls.validate();self.assertTrue(ready['valid'],ready['issues'])
        self.assertIn('Ready',controls.status.value)
        controls.actions.value=('project','corrections')
        controls.fields['corrections.enabled'].value=True
        controls.fields['corrections.beam_enabled'].value=True
        controls.fields['timing.beam_max_interval_seconds'].value=''
        blocked=controls.validate();self.assertFalse(blocked['valid'])
        self.assertIn('BEAM_INPUT_REQUIRED',[item['code'] for item in blocked['issues']])
        self.assertIn('BEAM_INTERVAL_REQUIRED',[item['code'] for item in blocked['issues']])
        self.assertIn('Blocked',controls.status.value)
        self.assertEqual(before,{file:file_digest(file) for file in self.root.rglob('*') if file.is_file()})

    def test_unknown_ec_units_have_plain_controls_and_segment_details_survive(self):
        gui=VisualizationGUI('operando_nci');controls=gui.scientific_controls
        values={'electrochemistry':{'unit_mapping':{'current':'nA','capacity':'mAh'},'segments':[
            {'index':0,'event':'anchor','polarity':'adding'},
            {'index':3,'event':'continuation','assume_missing_continuation':True,'gap_before':True}]}}
        controls.populate(values)
        self.assertEqual(controls.updates(),{})
        self.assertEqual(controls.unit_fields['current'].value,'nA')
        controls.unit_fields['current'].value='A'
        controls.fields['electrochemistry.segments'].value='0,anchor,adding\n3,continuation,\n6,restart,removing'
        changes=controls.updates()['electrochemistry']
        self.assertEqual(changes['unit_mapping'],{'current':'A','capacity':'mAh'})
        self.assertTrue(changes['segments'][1]['assume_missing_continuation'])
        self.assertTrue(changes['segments'][1]['gap_before'])
        self.assertNotIn('polarity',changes['segments'][1])
        self.assertEqual(changes['segments'][2]['polarity'],'removing')

    def test_invalid_controls_show_blocked_without_raw_callback_traceback(self):
        gui=LumacamPipelineGUI('exsitu',workspace='processing');controls=gui.scientific_controls
        original=deepcopy(gui.session.config)
        controls.fields['timing.beam_max_interval_seconds'].value='not a number'
        button=next(widget for widget in all_widgets(controls.widget) if isinstance(widget,w.Button) and widget.description.startswith('Apply decisions'))
        capture=io.StringIO()
        with redirect_stdout(capture),redirect_stderr(capture):button.click()
        self.assertIn('Blocked',controls.status.value);self.assertNotIn('Traceback',capture.getvalue())
        self.assertEqual(gui.session.config,original)

    def test_processing_migrated_copy_stays_active_and_preserves_original_on_next_save(self):
        source=self.root/'lumacam_pipeline.ini'
        source.write_text('[pipeline]\npreset=exsitu\n[workflow]\nrole=processing\n[project]\ndata_path='+str(self.images)+'\nvariant=default\n'
            '[corrections]\nenabled=false\nreference_thickness_um=2.5\n[images]\nquantity_kind=reconstructed_counts\nunit=counts\n'
            '[reports]\nenabled=false\n[synchronization]\ntolerance_seconds=30\n')
        before=source.read_bytes();gui=LumacamPipelineGUI('exsitu',workspace='processing')
        gui.config_path.value=str(source);gui._load_config(None)
        controls=gui.scientific_controls;preview=controls.preview_migration()
        self.assertTrue(preview['migration_required']);self.assertEqual(source.read_bytes(),before)
        self.assertEqual(controls.fields['corrections.reference_thickness_um'].value,'2.5')
        self.assertIn('legacy_config',controls.provenance.value)
        target=Path(controls.copy_path.value);controls.save_migration(copy=True)
        self.assertEqual(Path(gui.config_path.value),target)
        self.assertEqual(gui._automatic_proposal_config_path(),target)
        gui._save_config(None)
        self.assertEqual(source.read_bytes(),before)
        self.assertFalse(load_config(target)[1].migration_required)
        self.assertEqual(load_config(target)[1]['corrections']['reference_thickness_um'],2.5)

    def test_gui_explicit_migration_replacement_retains_verified_original_backup(self):
        source=self.root/'legacy.ini'
        source.write_text('[pipeline]\npreset=exsitu\n[workflow]\nrole=processing\n[project]\ndata_path='+str(self.images)+'\nvariant=default\n'
            '[corrections]\nenabled=false\n[reports]\nenabled=false\n[synchronization]\ntolerance_seconds=30\n')
        original=source.read_bytes();gui=LumacamPipelineGUI('exsitu',workspace='processing')
        gui.config_path.value=str(source);gui._load_config(None)
        gui.scientific_controls.preview_migration();gui.scientific_controls.save_migration(copy=False)
        self.assertFalse(load_config(source)[1].migration_required)
        backups=[path for path in self.root.glob('legacy.ini*') if path!=source]
        self.assertTrue(any(path.read_bytes()==original for path in backups))
        self.assertEqual(Path(gui.config_path.value),source)

    def test_visualization_migrated_copy_uses_a_new_profile_on_next_save_and_action(self):
        session=open_visualization(self.images,profile='legacy',output_root=self.root/'profiles',
            config={'input':{'quantity_kind':'generic_signal'},'reports':{'enabled':False}})
        source=save_visualization_settings(session)
        text=source.read_text();source.write_text('\n'.join(line for line in text.splitlines() if not line.startswith(('schema_version =','policy_version =')))+'\n')
        original=source.read_bytes();gui=VisualizationGUI('exsitu');gui.config_path.value=str(source);gui.load()
        controls=gui.scientific_controls;controls.preview_migration();target=Path(controls.copy_path.value)
        controls.save_migration(copy=True)
        active=Path(gui.config_path.value);self.assertNotEqual(active,source)
        self.assertIn('migrated_profiles',str(active));self.assertTrue(active.is_file())
        gui.save();outcome=gui.session.run('image_measurements')
        self.assertEqual(outcome.state.value,'completed',outcome.message)
        self.assertEqual(source.read_bytes(),original)
        copied=load_config(target)[1]
        self.assertIn('migrated_profiles',copied['visualization']['output_root'])
        reopened=VisualizationGUI('exsitu');reopened.config_path.value=str(target);reopened.load()
        self.assertEqual(Path(reopened.session.artifacts.require('results_dir')),active.parent)

    def test_untouched_distinct_output_styles_and_common_metric_decisions(self):
        config={'input':{'quantity_kind':'generic_signal'},'reports':{'enabled':False},
            'image_plot':{'dpi':70,'cmap':'inferno'},'individual_image_plots':{'dpi':80,'cmap':'magma','color_scale':'individual'},
            'image_video':{'fps':3,'dpi':45,'cmap':'viridis','timing_mode':'elapsed_time','dt_seconds':15,'image_tolerance_seconds':3},
            'combined_video':{'fps':4,'dpi':55,'cmap':'plasma','dt_seconds':10}}
        view=open_visualization(self.images,profile='styles',output_root=self.root/'profiles',config=config)
        saved=save_visualization_settings(view);gui=VisualizationGUI('exsitu');gui.config_path.value=str(saved);gui.load()
        before={key:deepcopy(gui.session.config[key]) for key in ('image_video','combined_video','individual_image_plots')}
        gui.save()
        self.assertEqual(before,{key:gui.session.config[key] for key in before})
        controls=gui.scientific_controls;controls.fields['image_measurements.include_imputed'].value=False
        controls.apply_current()
        self.assertFalse(gui.session.config['image_measurements']['include_imputed'])
        self.assertFalse(gui.session.config['inhomogeneity']['include_imputed'])
        self.assertEqual(before,{key:gui.session.config[key] for key in before})
        controls.fields['input.quantity_kind'].value='unknown'
        with self.assertRaisesRegex(ValueError,'Open images'):gui._sync()

    def test_relocation_requires_unchanged_review_and_never_moves_data(self):
        source=self.root/'foreign.ini'
        source.write_text('[pipeline]\npreset=exsitu\n[workflow]\nrole=processing\n[project]\ndata_path=W:\\campaign\n'
            '[corrections]\nenabled=false\n[synchronization]\ntolerance_seconds=30\n')
        chosen={'path':source};loaded=[]
        controls=ScientificControls(w,role='processing',get_session=lambda:PipelineSession([]),
            get_config_path=lambda:chosen['path'],reload_config=lambda path:loaded.append(Path(path)),preflight=lambda actions:{'valid':True,'issues':[]})
        target=self.root/'relocated.ini';controls.relocation_path.value=str(target)
        controls.relocation_mapping.value=json.dumps({'W:\\campaign':str(self.images)})
        original=source.read_bytes();files={path:file_digest(path) for path in self.images.iterdir()}
        with self.assertRaisesRegex(ValueError,'Preview'):controls.save_relocation()
        report=controls.preview_relocation();self.assertTrue(report['valid'],report['issues'])
        self.assertEqual(source.read_bytes(),original);self.assertFalse(target.exists())
        controls.relocation_mapping.value=json.dumps({'W:\\campaign':str(self.root)})
        with self.assertRaisesRegex(ValueError,'Preview'):controls.save_relocation()
        controls.relocation_mapping.value=json.dumps({'W:\\campaign':str(self.images)})
        controls.preview_relocation();controls.save_relocation()
        self.assertTrue(target.is_file());self.assertEqual(source.read_bytes(),original)
        self.assertEqual(files,{path:file_digest(path) for path in files})
        self.assertEqual(loaded,[target])


if __name__=='__main__':unittest.main()
