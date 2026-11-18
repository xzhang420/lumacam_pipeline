"""Claude round-one regressions exercising real saves and dispatch, using tiny inputs."""
from contextlib import redirect_stdout
from copy import deepcopy
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import tifffile

from lumacam_pipeline.cli import main
from lumacam_pipeline.config import load_config, save_config, migration_preview, migrate_config
from lumacam_pipeline.preflight import preflight_visualization, preflight_processing
from lumacam_pipeline.visualization import open_visualization, save_visualization_settings


class ConfigurationRepairTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.images = self.root / 'frames'
        self.images.mkdir()
        for index in range(2):
            tifffile.imwrite(self.images / f'{index}.tif', np.full((6, 6), index + 1, np.float32),
                metadata=None, description=f'AcquisitionTime:2026-01-01T00:00:{index * 10:02d}Z')

    def profile(self, **extra):
        config = {'reports': {'enabled': False}, 'image_measurements': {'roi': {'x0': 2, 'y0': 2, 'r0': 1}},
                  'image_plot': {'dpi': 71, 'cmap': 'magma'}}
        for section, options in extra.items():
            config.setdefault(section, {}).update(options)
        view = open_visualization(self.images, output_root=self.root / 'profiles', config=config)
        return view, save_visualization_settings(view)

    def test_strings_that_look_typed_roundtrip_exactly(self):
        values = {'visualization': {'profile': '2026'}, 'images': {'unit': '1'},
                  'project': {'analysis_name': 'true'}, 'input': {'unit': 'null', 'path': '  spaced % path  '},
                  'corrections': {'prepared_reference_path': None}}
        path = self.root / 'strings.ini'
        save_config(path, 'exsitu', values)
        self.assertEqual(load_config(path)[1], values)

    def test_legacy_unquoted_string_values_reach_migration_preview(self):
        path = self.root / 'legacy.ini'
        path.write_text('[pipeline]\npreset=exsitu\n[visualization]\nprofile=2026\n'
                        '[images]\nunit=1\n[project]\nanalysis_name=true\n[input]\nunit=null\n')
        before = path.read_bytes()
        preview = migration_preview(path)
        self.assertEqual(preview['effective_settings']['visualization']['profile'], '2026')
        self.assertEqual(preview['effective_settings']['images']['unit'], '1')
        self.assertEqual(preview['effective_settings']['project']['analysis_name'], 'true')
        self.assertEqual(preview['effective_settings']['input']['unit'], 'null')
        self.assertEqual(path.read_bytes(), before)

    def test_numeric_profile_and_ratio_unit_complete_actual_action(self):
        view = open_visualization(self.images, profile='2026', output_root=self.root / 'profiles',
            config={'input': {'unit': '1', 'quantity_kind': 'reference_ratio'}, 'reports': {'enabled': False}})
        outcome = view.run('image_measurements')
        self.assertEqual(outcome.state.value, 'completed', outcome.message)
        settings = view.artifacts.require('results_dir') / 'settings.ini'
        self.assertEqual(load_config(settings)[1]['visualization']['profile'], '2026')
        self.assertEqual(load_config(settings)[1]['input']['unit'], '1')
        reopened = open_visualization(self.images,profile='2026',output_root=self.root/'profiles')
        self.assertEqual(reopened.run('image_measurements').state.value,'completed')
        self.assertEqual(reopened.artifacts.require('image_quantity')['kind'],'reference_ratio')

    def test_resume_keeps_saved_settings_and_accepts_explicit_calibration_overrides(self):
        _, path = self.profile(input={'quantity_kind':'generic_signal','unit':'counts'})
        resumed = open_visualization(self.images, output_root=self.root/'profiles',config={
            'input':{'quantity_kind':'calibrated_thickness','unit':'um','pixel_size_um':20},
            'image_measurements':{'methods':['area_normalized'],'primary_method':'area_normalized','electrode_area_mm2':1}})
        self.assertEqual(resumed.config['image_plot']['dpi'],71)
        self.assertEqual(resumed.artifacts.require('image_quantity')['kind'],'calibrated_thickness')
        self.assertEqual(resumed.artifacts.require('image_quantity')['unit'],'um')
        outcome = resumed.run('image_measurements')
        self.assertEqual(outcome.state.value,'completed',outcome.message)
        reopened = open_visualization(self.images,output_root=self.root/'profiles')
        self.assertEqual(reopened.config['input']['unit'],'um')
        self.assertEqual(reopened.artifacts.require('pixel_size_um'),20)
        self.assertEqual(reopened.config['image_measurements']['methods'],['area_normalized'])
        self.assertEqual(reopened.run('image_measurements').state.value,'completed')
        self.assertEqual(load_config(path)[1]['input']['quantity_kind'],'calibrated_thickness')

    def test_migration_marks_v3_for_direct_python_consumers(self):
        from lumacam_pipeline.prepared_inputs import is_v3
        path = self.root / 'legacy.ini'
        path.write_text('[pipeline]\npreset=exsitu\n[synchronization]\ntolerance_seconds=30\n')
        before = path.read_bytes()
        migrate_config(path)
        config = load_config(path)[1]
        self.assertTrue(is_v3(config))
        self.assertEqual(config.origins['workflow.scientific_policy'], 'migration_policy:portable-v3')
        self.assertEqual(path.with_name(path.name + '.bak').read_bytes(), before)

    def test_legacy_ec_thickness_requires_explicit_migration_choice(self):
        path = self.root / 'legacy.ini'
        path.write_text('[pipeline]\npreset=operando_nci\n[electrochemistry]\npath=ec.txt\n'
                        'capacity_to_thickness=10\n[synchronization]\ntolerance_seconds=30\n')
        before = path.read_bytes()
        row = next(row for row in migration_preview(path)['issues'] if row['code'] == 'CAPACITY_SEMANTICS_REQUIRED')
        self.assertIn('potential/current', row['question'])
        with self.assertRaisesRegex(ValueError, 'CAPACITY_SEMANTICS_REQUIRED'):
            migrate_config(path)
        self.assertEqual(path.read_bytes(), before)
        self.assertFalse(path.with_name(path.name + '.bak').exists())
        migrate_config(path, decisions={'electrochemistry': {'capacity_semantics': 'disabled', 'thickness_requested': False}})
        self.assertEqual(load_config(path)[1]['electrochemistry']['capacity_semantics'], 'disabled')

    def test_gui_can_explicitly_confirm_potential_only_legacy_migration(self):
        from lumacam_pipeline.visualization_gui import VisualizationGUI
        _, path = self.profile(electrochemistry={'enabled':True,'path':str(self.root/'ec.txt'),'capacity_to_thickness':10})
        path.write_text('\n'.join(line for line in path.read_text().splitlines()
            if not line.startswith(('schema_version =','policy_version =','capacity_semantics =','thickness_requested ='))) + '\n')
        before = path.read_bytes()
        gui = VisualizationGUI('exsitu')
        gui.config_path.value = str(path)
        gui.load()
        controls = gui.scientific_controls
        controls.preview_migration()
        self.assertIsNone(controls.migration_capacity_choice.value)
        with self.assertRaisesRegex(ValueError,'CAPACITY_SEMANTICS_REQUIRED'):
            controls.save_migration(copy=True)
        self.assertEqual(path.read_bytes(), before)
        controls.migration_capacity_choice.value = 'disabled'
        copied = Path(controls.save_migration(copy=True))
        self.assertEqual(load_config(copied)[1]['electrochemistry']['capacity_semantics'],'disabled')
        self.assertEqual(gui.session.run('image_measurements').state.value,'completed')
        self.assertEqual(path.read_bytes(), before)

    def test_fresh_processing_gui_save_preserves_existing_main(self):
        from lumacam_pipeline.gui import LumacamPipelineGUI
        gui = LumacamPipelineGUI('exsitu', workspace='processing')
        gui.data_path.value = str(self.images)
        gui.images_pattern.value = '*.tif'
        target = gui._automatic_proposal_config_path()
        save_config(target, 'exsitu', {'project': {'analysis_name': 'preserve'}})
        before = target.read_bytes()
        with redirect_stdout(io.StringIO()) as output:
            gui._save_config(None)
        self.assertIn('CONFIG_EXISTS', output.getvalue())
        self.assertEqual(target.read_bytes(), before)
        self.assertFalse(target.with_name(target.name + '.bak').exists())

    def test_existing_profile_api_resumes_decisions_without_writes(self):
        original, path = self.profile(electrochemistry={'capacity_semantics': 'disabled', 'timestamp_timezone': 'UTC'})
        before = path.read_bytes()
        reopened = open_visualization(self.images, output_root=self.root / 'profiles')
        for section in ('image_measurements', 'image_plot', 'electrochemistry'):
            self.assertEqual(reopened.config[section], original.config[section])
        self.assertTrue(reopened.artifacts.require('profile_resumed'))
        self.assertEqual(path.read_bytes(), before)
        ready = preflight_visualization(self.images, output_root=self.root/'profiles',sections=['image_measurements'])
        self.assertTrue(ready['valid'],ready['issues'])
        self.assertEqual(ready['effective_settings']['image_measurements']['roi'], original.config['image_measurements']['roi'])
        self.assertEqual(path.read_bytes(), before)

    def test_clearing_gui_beam_field_clears_stale_reference_beam_path(self):
        from lumacam_pipeline.gui import LumacamPipelineGUI
        gui = LumacamPipelineGUI('exsitu',workspace='processing')
        gui.session.config['corrections']['reference_beamhistory_path'] = 'stale-reference-history.csv'
        gui.beam_path.value = ''
        gui._sync_config()
        self.assertEqual(gui.session.config['corrections']['reference_beamhistory_path'],'')

    def test_disabled_beam_preflight_ignores_histories_and_checks_prepared_basis(self):
        from lumacam_pipeline.prepared_inputs import write_prepared_normalization
        reference = self.root/'reference.tif'
        tifffile.imwrite(reference,np.full((6,6),20,np.float32),metadata=None)
        config={'project':{'data_path':str(self.images),'variant':''},'corrections':{
            'enabled':True,'beam_enabled':False,'reference_enabled':True,'reference_input_mode':'source',
            'reference_dir':str(reference),'beamhistory_path':str(self.root/'missing.csv'),
            'reference_beamhistory_path':str(self.root/'stale.csv'),'nominal_exposure_seconds':2},
            'reports':{'enabled':False}}
        before={p:p.read_bytes() for p in self.root.rglob('*') if p.is_file()}
        ready=preflight_processing('exsitu',config,['project','corrections'])
        self.assertTrue(ready['valid'],ready['issues'])
        self.assertFalse(any('history' in row['role'] for row in ready['inputs']))
        self.assertEqual(before,{p:p.read_bytes() for p in self.root.rglob('*') if p.is_file()})
        write_prepared_normalization(reference,{'role':'reference','quantity_kind':'normalized_counts',
            'nominal_effective_exposure_s':2,'reference_beam_integral_per_minute':90})
        config['corrections'].update(reference_input_mode='prepared',prepared_reference_path=str(reference))
        before={p:p.read_bytes() for p in self.root.rglob('*') if p.is_file()}
        blocked=preflight_processing('exsitu',config,['project','corrections'])
        self.assertIn('REFERENCE_BEAM_BASIS_CONFLICT',{row['code'] for row in blocked['issues']})
        self.assertEqual(before,{p:p.read_bytes() for p in self.root.rglob('*') if p.is_file()})
        config['corrections']['normalization_compatibility']='Sample and prepared reference already share the documented count basis'
        ready=preflight_processing('exsitu',config,['project','corrections'])
        self.assertTrue(ready['valid'],ready['issues'])

    def test_fresh_visualization_gui_open_resumes_byte_exact_settings(self):
        from lumacam_pipeline.visualization_gui import VisualizationGUI
        view, path = self.profile()
        before = path.read_bytes()
        gui = VisualizationGUI('exsitu')
        gui.source.value = str(self.images)
        gui.output_root.value = str(self.root / 'profiles')
        gui.open()
        self.assertIsNotNone(gui.session)
        self.assertEqual(gui.session.config['image_measurements']['roi'], view.config['image_measurements']['roi'])
        self.assertEqual(Path(gui.config_path.value), path)
        self.assertEqual(path.read_bytes(), before)

    def test_measurement_and_pattern_thresholds_stay_independent(self):
        from lumacam_pipeline.visualization_gui import VisualizationGUI
        _, path = self.profile(image_measurements={'active_threshold': -2}, inhomogeneity={'active_threshold': 3})
        gui = VisualizationGUI('exsitu')
        gui.config_path.value = str(path)
        gui.load()
        gui.dpi.value = '80'
        gui._sync()
        self.assertEqual(gui.session.config['image_measurements']['active_threshold'], -2)
        self.assertEqual(gui.session.config['inhomogeneity']['active_threshold'], 3)

    def test_cli_existing_profile_preserves_roi_during_actual_action(self):
        view, path = self.profile()
        roi = deepcopy(view.config['image_measurements']['roi'])
        with redirect_stdout(io.StringIO()) as output:
            status = main(['visualize', '--input', str(self.images), '--output-root', str(self.root / 'profiles'),
                           '--sections', 'image_measurements'])
        self.assertEqual(status, 0, output.getvalue())
        self.assertEqual(load_config(path)[1]['image_measurements']['roi'], roi)

    def test_missing_ffmpeg_is_nonblocking_readiness_but_incomplete_movie(self):
        before = {p: p.read_bytes() for p in self.root.rglob('*') if p.is_file()}
        with patch('shutil.which', return_value=None):
            ready = preflight_visualization(self.images, sections=['image_measurements', 'selection', 'image_video', 'image_plot'],
                config={'reports': {'enabled': False}, 'image_video': {'enabled': True}})
        self.assertTrue(ready['valid'], ready['issues'])
        self.assertEqual(ready['deliverable_status'], 'incomplete')
        self.assertIn('FFMPEG_UNAVAILABLE', {row['code'] for row in ready['issues']})
        self.assertEqual(before, {p: p.read_bytes() for p in self.root.rglob('*') if p.is_file()})
        with patch('shutil.which',return_value=None),redirect_stdout(io.StringIO()) as output:
            status=main(['visualize','--input',str(self.images),'--validate-only','--sections',
                'image_measurements','selection','image_video','image_plot'])
        self.assertEqual(status,0,output.getvalue())
        self.assertEqual(json.loads(output.getvalue())['deliverable_status'],'incomplete')
        self.assertEqual(before,{p:p.read_bytes() for p in self.root.rglob('*') if p.is_file()})
        with patch('shutil.which', return_value=None), redirect_stdout(io.StringIO()) as output:
            status = main(['visualize', '--input', str(self.images), '--sections', 'image_measurements', 'selection',
                           'image_video', 'image_plot', '--set', 'image_plot.dpi=40', '--set', 'image_plot.format="png"'])
        result = json.loads(output.getvalue())
        self.assertEqual(status, 1)
        self.assertEqual(result['numerical_status'], 'completed')
        self.assertEqual(result['deliverable_status'], 'incomplete')
        self.assertEqual(result['results'][-1]['section'], 'image_plot')
        self.assertEqual(result['results'][-1]['state'], 'completed')
        profile = Path(result['profile'])
        movie = [json.loads(path.read_text()) for path in profile.rglob('movie_status.json')]
        self.assertEqual(movie[0]['status'], 'unavailable')
        self.assertIn('unavailable', (profile / 'overview.md').read_text())

    def test_validate_only_uses_all_registered_profile_path_fields(self):
        path = self.root / 'template.ini'
        save_config(path, 'operando_nci', {'workflow': {'role': 'visualization'},
            'input': {'path': 'frames'}, 'visualization': {'profile': 'other', 'output_root': 'profiles'},
            'electrochemistry': {'path': 'ec/data.txt', 'file_boundary_overrides': {'part/second.txt': 'restart'}},
            'reports': {'enabled': False}})
        with redirect_stdout(io.StringIO()) as output:
            status = main(['--config', str(path), 'visualize', '--validate-only', '--sections', 'image_measurements'])
        self.assertEqual(status, 0, output.getvalue())
        values = json.loads(output.getvalue())['effective_settings']['electrochemistry']
        self.assertEqual(values['path'], str(self.root / 'ec/data.txt'))
        self.assertEqual(set(values['file_boundary_overrides']), {str(self.root / 'ec/part/second.txt')})

    def test_cli_derived_background_requires_basis_and_preserves_partial_ratio(self):
        from lumacam_pipeline.handover import publish_processed_dataset, MANIFEST
        from lumacam_pipeline.section import PipelineSession
        source = self.root/'partial source'
        config = {'workflow':{'role':'processing','scientific_policy':'v3'},
            'project':{'variant':'ratio'},'images':{'quantity_kind':'reference_ratio','unit':'1'}}
        session = PipelineSession([],config,preset='exsitu')
        paths = sorted(self.images.glob('*.tif'))
        inventory = {'selected_sources':list(map(str,paths))+['unreadable.tif'],
            'successful_sources':list(map(str,paths)),'failed_sources':[{'source':'unreadable.tif','error':'synthetic failure'}],
            'status':'incomplete','publication_allowed':True,'allow_partial':True}
        artifacts = {'results_dir':source,'experiment':'ratio','image_stack':[tifffile.imread(path) for path in paths],
            'image_paths':paths,'image_times':[datetime(2026,1,1,tzinfo=timezone.utc)]*len(paths),
            'image_quantity':{'kind':'reference_ratio','unit':'1'},'source_inventory':inventory}
        for key,value in artifacts.items(): session.artifacts.put(key,value,'fixture')
        save_config(source/'processing/config_used.ini','exsitu',config)
        (source/'processing/recipes.json').write_text('{}')
        publish_processed_dataset(session)
        background = self.root/'background.tif'
        tifffile.imwrite(background,np.full((6,6),.25,np.float32),metadata=None)
        base = ['derive-background','--input',str(source),'--background',str(background),
            '--name','ratio','--product-variant','signed']
        for name,extra,reason in [('missing',[],'PREPARED_BACKGROUND_BASIS_REQUIRED'),
            ('conflicting',['--unit','um','--background-basis','same confirmed acquisition correction basis'],'QUANTITY_UNIT_CONFLICT')]:
            target=self.root/name
            before={p:p.read_bytes() for p in self.root.rglob('*') if p.is_file()}
            with redirect_stdout(io.StringIO()) as output:
                status=main(base+['--output',str(target)]+extra)
            self.assertEqual(status,1)
            self.assertIn(reason,output.getvalue())
            self.assertFalse(target.exists())
            self.assertEqual(before,{p:p.read_bytes() for p in self.root.rglob('*') if p.is_file()})
        target=self.root/'derived'
        basis={'compatible':True,'quantity_kind':'reference_ratio','unit':'1','basis':'same confirmed acquisition correction basis'}
        with redirect_stdout(io.StringIO()) as output:
            status=main(base+['--output',str(target),'--background-basis',json.dumps(basis)])
        self.assertEqual(status,0,output.getvalue())
        result=json.loads(output.getvalue())
        self.assertEqual(result['completeness'],'incomplete')
        self.assertEqual(result['quantity'],{'kind':'reference_ratio','unit':'1'})
        manifest=json.loads((target/MANIFEST).read_text())
        self.assertFalse(manifest['nci_calibrated'])
        self.assertEqual(manifest['source_inventory']['failed_sources'],inventory['failed_sources'])
        np.testing.assert_allclose(tifffile.imread(target/manifest['frames'][0]['path']),.75)


if __name__ == '__main__':
    unittest.main()
