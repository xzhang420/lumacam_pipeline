"""Execute the bundled local recipes, including omitted-decision no-write checks."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import tifffile

from lumacam_pipeline.synthetic_recipes import (FAMILIES,create_recipes,requirements,run_recipe,validate_recipe)
from lumacam_pipeline.config import load_config
from lumacam_pipeline.paths import resolve_config_paths
from lumacam_pipeline.handover import file_digest,load_processed_images

PACKAGE=Path(__file__).resolve().parents[1]


def snapshot(root):
    return {path.relative_to(root).as_posix():file_digest(path) for path in Path(root).rglob('*') if path.is_file()}


class DocumentedRecipesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory(prefix='lumacam-doc-recipes-')
        cls.root=create_recipes(Path(cls.temp.name)/'tiny examples ü')
        cls.records={}

    @classmethod
    def tearDownClass(cls):cls.temp.cleanup()

    def execute(self,family,variant):
        key=(family,variant)
        if key not in self.records:
            with redirect_stdout(io.StringIO()):
                self.records[key]=run_recipe(self.root,family,variant,
                    replace_main_with_backup=family=='exsitu' and variant=='first_frames')
        return self.records[key]

    def test_01_readonly_all_positive_and_every_omitted_applicable_decision(self):
        before=snapshot(self.root)
        for family,variants in FAMILIES.items():
            for variant in variants:
                with self.subTest(family=family,variant=variant):
                    report=validate_recipe(self.root,family,variant)
                    self.assertTrue(report['valid'],report['issues'])
                    self.assertTrue(report['read_only'])
                    for key in requirements(family,variant):
                        negative=validate_recipe(self.root,family,variant,omit=key)
                        self.assertFalse(negative['valid'])
                        self.assertIn(key,negative['issues'][0]['missing_decisions'])
                        self.assertIn('core_preflight',negative)
                        self.assertFalse(negative['core_preflight']['valid'])
                        self.assertRegex(negative['issues'][0]['code'],r'^[A-Z_]+$')
                        self.assertTrue(negative['issues'][0]['question'].endswith('?'))
        unknown=validate_recipe(self.root,'portable','generic',omit='portable.generic.quantity_kind')
        self.assertTrue(unknown['valid'],unknown['issues'])
        self.assertEqual(unknown['effective_settings']['input']['quantity_kind'],'unknown')
        self.assertEqual(snapshot(self.root),before)

    def test_02_templates_are_portable_and_main_configs_are_not_precreated(self):
        for path in (self.root/'configs').glob('*.ini'):
            preset,values=load_config(path)
            role='processing' if path.stem.startswith('exsitu') else 'visualization'
            resolved=resolve_config_paths(values,path,role=role)
            if role=='processing':
                self.assertEqual(Path(resolved['project']['data_path']),self.root/'proposal')
                self.assertFalse(Path(values['project']['data_path']).is_absolute())
            else:
                self.assertTrue(Path(resolved['input']['path']).exists())
                self.assertFalse(Path(values['input']['path']).is_absolute())
        self.assertFalse((self.root/'proposal/reduced/analysis/lumacam_pipeline.ini').exists())
        before=snapshot(self.root)
        with self.assertRaises(FileExistsError):create_recipes(self.root)
        self.assertEqual(snapshot(self.root),before)

    def test_03_exsitu_shared_and_first_frames_known_values_and_reports(self):
        expected={'shared':[[.6,1.6],[1.6,2.6]],'first_frames':[[-.5,.5],[-.5,.5]]}
        main_path=self.root/'proposal/reduced/analysis/lumacam_pipeline.ini'
        prior_main=None
        templates={path:path.read_bytes() for path in (self.root/'configs').glob('*.ini')}
        for variant in FAMILIES['exsitu']:
            if main_path.exists():
                prior_main=main_path.read_bytes();before=snapshot(self.root)
                with self.assertRaisesRegex(FileExistsError,'CONFIG_EXISTS'):
                    run_recipe(self.root,'exsitu',variant)
                self.assertEqual(snapshot(self.root),before)
            record=self.execute('exsitu',variant)
            self.assertEqual(record['stage'],'processing');self.assertEqual(record['video']['status'],'not_requested')
            self.assertEqual(Path(record['main_config']),main_path)
            preset,main=load_config(main_path)
            self.assertFalse(Path(main['project']['data_path']).is_absolute())
            resolved=resolve_config_paths(main,main_path,role='processing')
            self.assertEqual(resolved['corrections']['reference_input_mode'],'prepared')
            self.assertTrue(Path(resolved['corrections']['prepared_reference_path']).is_file())
            if variant=='shared':self.assertTrue(Path(resolved['background']['background_path']).is_file())
            self.assertEqual(resolved['background']['source_mode'],'shared' if variant=='shared' else 'first_frames')
            from lumacam_pipeline.preflight import preflight_processing
            native=preflight_processing(preset,resolved,['project']+record['planned_actions'],
                experiments=record['decisions_used']['exsitu.sample_experiments'])
            self.assertTrue(native['valid'],native['issues'])
            from lumacam_pipeline.cli import main as core_main
            before=snapshot(self.root);captured=io.StringIO()
            with redirect_stdout(captured):
                status=core_main(['--config',str(main_path),'process-batch','--validate-only','--experiments',
                    *record['decisions_used']['exsitu.sample_experiments']])
            self.assertEqual(status,0,captured.getvalue());self.assertEqual(snapshot(self.root),before)
            saved_record=json.loads(Path(record['record_path']).read_text())
            self.assertEqual(saved_record['main_config'],str(main_path))
            actions=[action['action'] for action in saved_record['actions']]
            self.assertLess(actions.index('save_main_config'),actions.index('prepare_shared_ob_background'))
            self.assertLess(actions.index('prepare_shared_ob_background'),actions.index('update_main_config'))
            self.assertLess(actions.index('save_main_config'),actions.index('process-batch'))
            if prior_main is not None:
                self.assertEqual(Path(record['main_config_policy']['backup']).read_bytes(),prior_main)
                self.assertEqual(record['main_config_policy']['existing'],'replace_with_backup')
            self.assertEqual(len(record['outputs']),2)
            for result,values in zip(record['outputs'],expected[variant]):
                np.testing.assert_allclose(result['frame_means'],values,rtol=1e-6,atol=1e-6)
                self.assertEqual(result['quantity']['kind'],'calibrated_thickness')
                self.assertEqual(result['status'],'complete');self.check_report(result)
                dataset=load_processed_images(result['result'])
                self.assertTrue(all(frame for frame in dataset['exposure_windows']))
                self.assertTrue(Path(result['result'],'processing/config_used.ini').is_file())
        self.assertEqual(templates,{path:path.read_bytes() for path in templates})

    def test_03b_legacy_main_requires_explicit_backup_and_blocked_run_writes_nothing(self):
        with tempfile.TemporaryDirectory(prefix='lumacam-legacy-recipe-') as temporary:
            root=create_recipes(Path(temporary)/'example')
            main=root/'proposal/reduced/analysis/lumacam_pipeline.ini'
            main.parent.mkdir(parents=True)
            legacy=b'[pipeline]\npreset = exsitu\n[project]\ndata_path = ../..\n'
            main.write_bytes(legacy);before=snapshot(root)
            with self.assertRaisesRegex(FileExistsError,'--replace-main-with-backup'):
                run_recipe(root,'exsitu','shared')
            self.assertEqual(snapshot(root),before)
            # The explicit command is permitted, but a missing scientific choice
            # must still block before preparation, backup or config replacement.
            decision_path=root/'decisions.json';decisions=json.loads(decision_path.read_text())
            decisions['decisions'].pop('exsitu.beam_timezone')
            decision_path.write_text(json.dumps(decisions))
            before=snapshot(root)
            with self.assertRaisesRegex(ValueError,'TIMEZONE_REQUIRED'):
                run_recipe(root,'exsitu','shared',replace_main_with_backup=True)
            self.assertEqual(snapshot(root),before)
            create_values=json.loads((self.root/'decisions.json').read_text())
            decision_path.write_text(json.dumps(create_values))
            from lumacam_pipeline.synthetic_recipes import main as recipe_main
            from lumacam_pipeline.batch import prepare_shared_ob_background
            def prepare_after_saved_plan(*args,**kwargs):
                _,saved=load_config(main)
                resolved=resolve_config_paths(saved,main,role='processing')
                self.assertEqual(resolved['corrections']['reference_input_mode'],'source')
                self.assertEqual(resolved['shared_setup']['ob_experiment'],'exp001_OB')
                self.assertEqual(resolved['shared_setup']['background_experiment'],'exp002_BG')
                self.assertEqual(kwargs['config'],resolved)
                initial=json.loads((root/'recipe_records/exsitu_shared.json').read_text())
                self.assertEqual(initial['actions'][-1]['action'],'save_main_config')
                self.assertEqual(initial['main_config_policy']['backup_sha256'],file_digest(initial['main_config_policy']['backup']))
                return prepare_shared_ob_background(*args,**kwargs)
            captured=io.StringIO()
            with redirect_stdout(captured),patch('lumacam_pipeline.batch.prepare_shared_ob_background',side_effect=prepare_after_saved_plan):
                status=recipe_main(['run','--root',str(root),'--family','exsitu','--variant','shared','--replace-main-with-backup'])
            self.assertEqual(status,0,captured.getvalue())
            record=json.loads(captured.getvalue())
            self.assertEqual(Path(record['main_config_policy']['backup']).read_bytes(),legacy)
            self.assertEqual(record['main_config_policy']['backup_sha256'],file_digest(record['main_config_policy']['backup']))
            self.assertFalse(load_config(main)[1].migration_required)

    def test_03c_main_save_failure_blocks_shared_preparation_before_any_output(self):
        with tempfile.TemporaryDirectory(prefix='lumacam-unsaved-recipe-') as temporary:
            root=create_recipes(Path(temporary)/'example');before=snapshot(root)
            with patch('lumacam_pipeline.config.save_config',side_effect=PermissionError('main INI is read-only')), \
                 patch('lumacam_pipeline.batch.prepare_shared_ob_background') as preparation:
                with self.assertRaisesRegex(PermissionError,'read-only'):
                    run_recipe(root,'exsitu','shared')
            preparation.assert_not_called()
            self.assertEqual(snapshot(root),before)

    def test_04_operando_with_and_without_ec_are_independent_analysis(self):
        before={path:file_digest(path) for path in (self.root/'processed_operando').glob('*.tiff')}
        for variant in FAMILIES['operando']:
            record=self.execute('operando',variant);result=record['outputs'][0]
            self.assertEqual(record['stage'],'analysis/visualization');self.check_report(result)
            np.testing.assert_allclose(result['measured_values'],[.1,.4,.8,.7,.3,.05],rtol=1e-3,atol=1e-3)
            self.assertTrue(any('nonfinite_pixels' in flags for flags in result['quality_flags']))
            if variant=='with_ec':
                np.testing.assert_allclose(result['ec_thickness_um'],[0,.5,1,1,.5,0]);self.assertEqual(result['matched_images'],6)
                evidence=json.loads((Path(result['profile'])/'report_evidence.json').read_text())
                current=[value['section'] for profile in evidence['profiles'] for value in profile['artifacts'].values() if value.get('status')=='current']
                self.assertIn('electrochemistry',current);self.assertIn('synchronization',current);self.assertIn('combined_plot',current)
                ec=pd.read_csv(next(Path(result['profile']).rglob('electrochemistry.csv')))
                self.assertTrue(ec.thickness_basis.str.contains('no material claim',regex=False).all())
                self.assertFalse(ec.thickness_basis.str.contains('initial Li inventory',regex=False).any())
            else:self.assertNotIn('ec_thickness_um',result)
            self.assertFalse(any(action['action'] in {'corrections','background'} for action in record['actions']))
            self.assertTrue(list(Path(result['profile']).rglob('*.csv')))
        self.assertEqual(before,{path:file_digest(path) for path in before})

    def test_05_portable_tiff_fits_generic_and_reconstructed_tof(self):
        for variant in FAMILIES['portable']:
            record=self.execute('portable',variant);result=record['outputs'][0];self.check_report(result)
            if variant!='tof':
                np.testing.assert_allclose(result['measured_values'],[0,2,4])
                self.assertIn('all_zero_region',result['quality_flags'][0])
            else:
                spectrum=pd.read_csv(result['tof_spectrum'])
                np.testing.assert_allclose(spectrum['count'],[144,288,432])
                np.testing.assert_allclose(tifffile.imread(result['tof_features']['tof_integrated_counts.tiff']),6)
                np.testing.assert_allclose(tifffile.imread(result['tof_features']['tof_band_1_to_2.tiff']),3)
            self.assertFalse(any(action['action'] in {'corrections','background'} for action in record['actions']))

    def test_06_optional_video_unavailable_is_explicit_and_keeps_reports(self):
        self.execute('portable','tiff')
        # No FFmpeg invocation or installation: numerical/figure/report work remains useful.
        with patch('lumacam_pipeline.synthetic_recipes.shutil.which',return_value=None):
            record=run_recipe(self.root,'portable','tiff',video=True)
        self.assertEqual(record['video']['status'],'unavailable')
        self.assertIn('FFMPEG_REQUIRED',record['video']['reason']);self.check_report(record['outputs'][0])
        self.assertTrue(Path(record['video']['status_path']).is_file())
        self.assertIn('unavailable',Path(record['outputs'][0]['overview_md']).read_text().lower())

    def test_07_bundled_docs_and_local_links(self):
        documents=[PACKAGE/'README.md',PACKAGE/'AGENTS.md',PACKAGE/'user_manual.md',*sorted((PACKAGE/'docs').glob('*.md'))]
        for path in documents:
            text=path.read_text(encoding='utf-8')
            self.assertNotIn('/home/localadmin',text)
            for target in re.findall(r'\]\(([^)]+)\)',text):
                if '://' in target or target.startswith('#'):continue
                local=target.split('#',1)[0]
                self.assertTrue((path.parent/local).exists(),f'{path}: broken {target}')
        entry=(PACKAGE/'AGENTS.md').read_text()
        self.assertNotIn('Workflow 1',entry);self.assertLess(len(entry.splitlines()),35)
        self.assertTrue((PACKAGE/'examples/tiny/decisions.json').is_file())
        self.assertTrue((PACKAGE/'examples/tiny/fixture_manifest.json').is_file())

    def test_08_documented_core_cli_uses_the_relative_template(self):
        from lumacam_pipeline.cli import main
        template=self.root/'configs/portable_fits.ini'
        arguments=['--config',str(template),'visualize','--profile','cli_recipe','--sections','image_measurements','selection','image_plot','csv_export']
        before=snapshot(self.root)
        captured=io.StringIO()
        with redirect_stdout(captured):status=main(arguments+['--validate-only'])
        self.assertEqual(status,0,captured.getvalue())
        self.assertEqual(snapshot(self.root),before)
        captured=io.StringIO()
        with redirect_stdout(captured):status=main(arguments)
        self.assertEqual(status,0,captured.getvalue())
        target=self.root/'analysis/cli_recipe'
        self.check_report({'overview_md':str(target/'overview.md'),'overview_pdf':str(target/'overview.pdf')})

    def check_report(self,result):
        md=Path(result['overview_md']);pdf=Path(result['overview_pdf'])
        self.assertTrue(md.is_file());self.assertTrue(pdf.is_file())
        self.assertGreater(pdf.stat().st_size,5000)
        text=md.read_text(encoding='utf-8')
        self.assertRegex(text,r'!\[.*?\]\(.+?\)')
        self.assertNotIn('Earlier result withheld:',text,'A fresh documented recipe must retain its intended current evidence.')
        for target in re.findall(r'!\[.*?\]\(([^)]+)\)',text):self.assertTrue((md.parent/target).exists())
        if shutil.which('pdfinfo'):
            checked=subprocess.run(['pdfinfo',str(pdf)],capture_output=True,text=True)
            self.assertEqual(checked.returncode,0,checked.stderr)
        if shutil.which('pdfimages'):
            checked=subprocess.run(['pdfimages','-f','1','-l','1','-list',str(pdf)],capture_output=True,text=True)
            self.assertEqual(checked.returncode,0,checked.stderr)
            self.assertGreater(len(checked.stdout.splitlines()),2,'PDF page 1 must contain an actual figure.')


if __name__=='__main__':unittest.main()
