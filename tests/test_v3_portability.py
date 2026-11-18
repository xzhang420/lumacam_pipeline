"""Local-only source distribution, isolated diagnostics and path contracts."""
from __future__ import annotations
import contextlib
from copy import deepcopy
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import tarfile
import unittest
from unittest.mock import patch
import venv
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from lumacam_pipeline.config import load_config,save_config
from lumacam_pipeline.paths import (resolve_config_paths,relocation_preview,validate_output_name,
    resolve_local_path,path_catalog)
from lumacam_pipeline.portable_bundle import build_bundle,ROOT_FILES
from lumacam_pipeline.launcher import notebook_command


class PortabilityTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix='lumacam-portability-');self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)

    def test_lazy_package_import_has_no_scientific_imports(self):
        code=f"import sys,json;sys.path.insert(0,{str(ROOT/'src')!r});import lumacam_pipeline as p;print(json.dumps({{'numpy_loaded':'numpy' in sys.modules,'version':p.__version__,'public':p.__all__}}))"
        result=subprocess.run([sys.executable,'-I','-S','-c',code],capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr);report=json.loads(result.stdout)
        self.assertFalse(report['numpy_loaded']);self.assertEqual(report['version'],'0.5.0.dev0')
        self.assertIn('create_session',report['public']);self.assertIn('open_visualization',report['public'])

    def test_real_isolated_environment_doctor_and_numerical_guidance(self):
        environment=self.root/'minimal';venv.EnvBuilder(with_pip=False).create(environment)
        python=environment/('Scripts/python.exe' if os.name=='nt' else 'bin/python')
        prefix=f"import sys;sys.path.insert(0,{str(ROOT/'src')!r});from lumacam_pipeline.cli import main;raise SystemExit(main("
        for arguments in (['doctor','--json'],['inspect']):
            result=subprocess.run([str(python),'-I','-c',prefix+repr(arguments)+'))'],capture_output=True,text=True)
            self.assertEqual(result.returncode,1,result.stderr);report=json.loads(result.stdout)
            if arguments[0]=='doctor':
                self.assertFalse(report['core_ready']);self.assertFalse(report['imports']['numpy']['import_ok'])
                self.assertIn('setup_environment.py',str(report['next_actions']))
            else:
                self.assertEqual(report['error'],'DEPENDENCY_REQUIRED');self.assertIn('local environment',report['message'])
            self.assertNotIn('Traceback',result.stderr)

    def test_actual_import_failure_is_reported_even_when_metadata_exists(self):
        from lumacam_pipeline import diagnostics
        diagnostics.doctor()  # isolate fault injection from unrelated first imports
        original=diagnostics.importlib.import_module
        def failed(name):
            if name=='numpy':raise ImportError('injected broken binary')
            return original(name)
        with patch.object(diagnostics.importlib,'import_module',side_effect=failed):
            report=diagnostics.doctor()
        self.assertFalse(report['core_ready']);self.assertIn('broken binary',report['imports']['numpy']['error'])

    def test_missing_ffmpeg_disables_only_video(self):
        from lumacam_pipeline import diagnostics
        with patch.object(diagnostics.shutil,'which',return_value=None):report=diagnostics.doctor()
        self.assertTrue(report['core_ready'],report['imports']);self.assertFalse(report['video_ready'])
        self.assertTrue(report['notebook_ready']);self.assertIsNone(report['ffmpeg'])

    def test_setup_creates_only_local_environment_without_dependency_install(self):
        spec=importlib.util.spec_from_file_location('lumacam_setup',ROOT/'setup_environment.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        software=self.root/'software with ü';software.mkdir()
        result=module.setup(software)
        self.assertTrue(Path(result['python']).is_file());self.assertFalse(result['packages_installed'])
        self.assertFalse(result['downloads_allowed']);self.assertFalse(result['global_kernel_changes'])
        self.assertEqual(set(path.name for path in software.iterdir()),{'.venv'})
        check=subprocess.run([result['python'],'-I','-c','import importlib.util;print(importlib.util.find_spec("numpy"))'],capture_output=True,text=True)
        self.assertEqual(check.stdout.strip(),'None')

    def test_local_source_registration_works_in_isolated_environment(self):
        spec=importlib.util.spec_from_file_location('lumacam_setup_local',ROOT/'setup_environment.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        software=self.root/'软件 with ü';software.mkdir()
        shutil.copytree(ROOT/'src',software/'src',ignore=shutil.ignore_patterns('__pycache__'))
        result=module.setup(software)
        self.assertTrue(result['source_registered'])
        registration=next((software/'.venv').rglob('lumacam_source.pth'))
        self.assertTrue(registration.read_bytes().isascii())
        run=subprocess.run([result['python'],'-I','-m','lumacam_pipeline','doctor','--json'],capture_output=True,text=True)
        self.assertEqual(run.returncode,1,run.stderr);report=json.loads(run.stdout)
        self.assertFalse(report['core_ready']);self.assertEqual(report['pipeline_version'],'0.5.0.dev0')

    def test_explicit_offline_pip_bootstrap_targets_only_local_environment(self):
        spec=importlib.util.spec_from_file_location('lumacam_setup_bootstrap',ROOT/'setup_environment.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        software=self.root/'offline bootstrap';software.mkdir();calls=[]
        original=module.subprocess.run
        def execute(command,**kwargs):
            calls.append(command)
            if '-m' in command and command[command.index('-m')+1] == 'ensurepip':
                return subprocess.CompletedProcess(command,1,'','ensurepip unavailable')
            if 'install' in command:
                if '--target' in command:
                    target=Path(command[command.index('--target')+1]);self.assertTrue(target.is_relative_to(software/'.venv'))
                    self.assertIn('--no-index',command)
                else:
                    self.assertTrue(Path(command[0]).is_relative_to(software/'.venv'));self.assertIn('--no-index',command)
                return subprocess.CompletedProcess(command,0,'','')
            return original(command,**kwargs)
        with patch.object(module.subprocess,'run',side_effect=execute):result=module.setup(software,install=True,offline=True)
        self.assertFalse(result['downloads_allowed']);self.assertTrue(any('--target' in command for command in calls))

    @unittest.skipIf(os.name=='nt','POSIX symlink contract; native Windows evidence remains pending')
    def test_installer_rejects_shared_environment_link_and_wrong_interpreter(self):
        spec=importlib.util.spec_from_file_location('lumacam_setup_guard',ROOT/'setup_environment.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        software=self.root/'software';software.mkdir();shared=self.root/'shared';shared.mkdir()
        sentinel=shared/'unchanged';sentinel.write_bytes(b'preserve shared environment')
        (software/'.venv').symlink_to(shared,target_is_directory=True)
        with self.assertRaisesRegex(RuntimeError,'not a link'):module.setup(software)
        self.assertEqual(sentinel.read_bytes(),b'preserve shared environment')
        (software/'.venv').unlink();binary=software/'.venv/bin/python';binary.parent.mkdir(parents=True);binary.symlink_to(sys.executable)
        with self.assertRaisesRegex(RuntimeError,'does not point inside'):module.setup(software)
        self.assertEqual(sentinel.read_bytes(),b'preserve shared environment')

    def test_launcher_is_local_authenticated_and_uses_exact_local_kernel(self):
        software=self.root/'software with ü';python=software/'.venv'/('Scripts/python.exe' if os.name=='nt' else 'bin/python')
        python.parent.mkdir(parents=True);python.write_bytes(b'placeholder')
        (software/'lumacam_processing.ipynb').write_text('{}')
        kernel=software/'.venv/share/jupyter/kernels/lumacam-pipeline/kernel.json';kernel.parent.mkdir(parents=True);kernel.write_text(json.dumps({'argv':[str(python),'-m','ipykernel_launcher']}))
        plan=notebook_command('processing',root=software)
        self.assertTrue(plan['ready'],plan['issues']);self.assertEqual(plan['command'][0],str(python))
        self.assertIn('--ServerApp.ip=127.0.0.1',plan['command']);self.assertIn('--ServerApp.allow_remote_access=False',plan['command'])
        self.assertFalse(any('token=' in argument or 'password=' in argument for argument in plan['command']))
        self.assertIn('normal Jupyter',plan['authentication'])
        kernel.write_text(json.dumps({'argv':[str(self.root/'other-python')]}))
        self.assertFalse(notebook_command('processing',root=software)['ready'])

    def test_windows_entrypoints_are_nonadministrative_and_smoke_honest(self):
        for name in ('setup_windows.cmd','launch_processing.cmd','launch_visualization.cmd'):
            text=(ROOT/name).read_text().casefold()
            self.assertNotIn('executionpolicy',text);self.assertNotIn('runas',text);self.assertNotIn('powershell',text)
            self.assertNotIn('curl',text);self.assertNotIn('0.0.0.0',text)
        result=subprocess.run([sys.executable,str(ROOT/'windows_smoke.py'),'--contract-only'],capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertEqual(json.loads(result.stdout)['native_windows_execution'],'pending')

    def test_bom_ini_and_spaces_unicode_source_paths(self):
        proposal=self.root/'proposal with ü';folder=proposal/'reduced/analysis';folder.mkdir(parents=True)
        values={'workflow':{'role':'processing'},'project':{'data_path':'../..'},
                'shared_setup':{'prepared_reference_path':'reduced/analysis/shared/ob.tiff'},
                'corrections':{'beamhistory_path':'reduced/data/beam.csv'},'reports':{'combined_output':'summary'}}
        path=folder/'配置.ini';save_config(path,'exsitu',values);path.write_bytes(b'\xef\xbb\xbf'+path.read_bytes())
        _,loaded=load_config(path);resolved=resolve_config_paths(loaded,path)
        self.assertEqual(resolved['project']['data_path'],str(proposal))
        self.assertEqual(resolved['shared_setup']['prepared_reference_path'],str(proposal/'reduced/analysis/shared/ob.tiff'))
        self.assertEqual(resolved['corrections']['beamhistory_path'],str(proposal/'reduced/data/beam.csv'))
        self.assertEqual(resolved['reports']['combined_output'],str(folder/'summary'))

    def test_every_supported_path_family_has_explicit_scope(self):
        catalog=path_catalog()
        for field in ('shared_setup.prepared_reference_path','shared_setup.prepared_background_path',
                      'reports.combined_output','reports.combined_profiles_root','input.path',
                      'electrochemistry.file_boundary_overrides','layout.images_pattern'):
            self.assertIn(field,catalog);self.assertTrue(catalog[field]['processing']);self.assertTrue(catalog[field]['visualization'])
            self.assertIn('external',catalog[field]['absolute_semantics'])

    @unittest.skipIf(os.name=='nt','Foreign Windows rejection is the POSIX contract')
    def test_windows_paths_reject_and_explicit_relocation_previews_without_writes(self):
        values={'project':{'data_path':r'C:\Data\Proposal'},'shared_setup':{'prepared_reference_path':r'C:\Data\Proposal\shared\ob.tiff'},
                'electrochemistry':{'path':r'C:\Data\Proposal\ec','file_boundary_overrides':{r'C:\Data\Proposal\ec\part.txt':'restart'}}}
        before=deepcopy(values)
        with self.assertRaisesRegex(ValueError,'FOREIGN_PATH'):resolve_config_paths(values,self.root/'settings.ini')
        destination=self.root/'new proposal';preview=relocation_preview(values,{r'C:\Data\Proposal':str(destination)},config_path=self.root/'settings.ini')
        self.assertTrue(preview['valid'],preview['issues']);self.assertEqual(len(preview['changes']),4)
        self.assertEqual(preview['config']['shared_setup']['prepared_reference_path'],str(destination/'shared/ob.tiff'))
        self.assertEqual(values,before);self.assertEqual(list(self.root.iterdir()),[])
        unmatched=relocation_preview(values,{r'C:\Data\Other':str(destination)},config_path=self.root/'settings.ini')
        self.assertFalse(unmatched['valid'])
        with self.assertRaisesRegex(ValueError,'FOREIGN_PATH'):resolve_local_path(r'\\server\share\file',self.root)

    def test_profile_relative_inputs_ec_shared_and_report_roots(self):
        profile=self.root/'result/visualization/profile';profile.mkdir(parents=True)
        values={'input':{'path':'../../images'},'electrochemistry':{'path':'../../../ec',
            'file_boundary_overrides':{'part.txt':'restart','folder/part2.txt':'continuation'}},
            'shared_setup':{'prepared_background_path':'../../processing/background.tiff'},
            'reports':{'combined_profiles_root':'..','combined_output':'../../summary','combined_profiles':['profile']},
            'visualization':{'output_root':'..'}}
        result=resolve_config_paths(values,profile/'settings.ini',role='visualization')
        self.assertEqual(result['input']['path'],str(self.root/'result/images'))
        self.assertEqual(result['shared_setup']['prepared_background_path'],str(self.root/'result/processing/background.tiff'))
        self.assertEqual(result['reports']['combined_profiles_root'],str(profile.parent))
        self.assertEqual(result['electrochemistry']['file_boundary_overrides']['part.txt'],'restart')
        self.assertIn(str(self.root/'ec/folder/part2.txt'),result['electrochemistry']['file_boundary_overrides'])

    def test_main_config_copy_relocates_internal_dependencies_and_preserves_external(self):
        proposal=self.root/'proposal';analysis=proposal/'reduced/analysis';analysis.mkdir(parents=True)
        (proposal/'reduced/data/experiment').mkdir(parents=True)
        external=self.root/'external.csv';external.write_text('external')
        values={'workflow':{'role':'processing'},'project':{'data_path':str(proposal)},
                'shared_setup':{'prepared_reference_path':str(analysis/'shared/ob.tiff')},
                'background':{'background_path':str(analysis/'shared/bg.tiff')},'electrochemistry':{'path':str(external)}}
        config=analysis/'lumacam_pipeline.ini';save_config(config,'exsitu',values,portable=True)
        _,saved=load_config(config);self.assertFalse(Path(saved['project']['data_path']).is_absolute())
        copied=self.root/'copied proposal ü';shutil.copytree(proposal,copied);proposal.rename(self.root/'offline')
        _,copied_values=load_config(copied/'reduced/analysis/lumacam_pipeline.ini')
        result=resolve_config_paths(copied_values,copied/'reduced/analysis/lumacam_pipeline.ini')
        self.assertEqual(result['project']['data_path'],str(copied))
        self.assertEqual(result['shared_setup']['prepared_reference_path'],str(copied/'reduced/analysis/shared/ob.tiff'))
        self.assertEqual(result['electrochemistry']['path'],str(external))

    def test_cli_effective_origins_mark_explicit_project_overrides(self):
        import numpy as np
        import tifffile
        from lumacam_pipeline.cli import main
        source=self.root/'selected source';source.mkdir();tifffile.imwrite(source/'frame.tiff',np.ones((4,4),np.float32),metadata=None)
        config=self.root/'main.ini';save_config(config,'exsitu',{'project':{'data_path':str(self.root/'old source'),'variant':''},'corrections':{'enabled':False}})
        before=config.read_bytes()
        with contextlib.redirect_stdout(io.StringIO()) as output:
            status=main(['--config',str(config),'--data',str(source),'--experiment',source.name,'--variant','default','process','--sections','project','--validate-only'])
        self.assertEqual(status,0,output.getvalue());report=json.loads(output.getvalue())
        for key in ('project.data_path','project.experiment','project.variant'):self.assertEqual(report['origins'][key],'cli_override')
        self.assertEqual(config.read_bytes(),before)

    def test_cli_profile_and_setting_override_origins_and_destinations(self):
        import numpy as np
        import tifffile
        from lumacam_pipeline.cli import main
        from lumacam_pipeline.visualization import open_visualization,save_visualization_settings
        source=self.root/'input';source.mkdir();tifffile.imwrite(source/'frame.tiff',np.ones((4,4),np.float32),metadata=None)
        session=open_visualization(source,config={'reports':{'enabled':False}});config=save_visualization_settings(session)
        before=config.read_bytes();destination=self.root/'external output'
        with contextlib.redirect_stdout(io.StringIO()) as output:
            status=main(['--config',str(config),'visualize','--profile','cli_profile','--output-root',str(destination),
                         '--set','image_plot.dpi=111','--sections','selection','image_plot','--validate-only'])
        self.assertEqual(status,0,output.getvalue());report=json.loads(output.getvalue())
        for key in ('visualization.profile','visualization.output_root','image_plot.dpi'):self.assertEqual(report['origins'][key],'cli_override')
        self.assertTrue(all(str(destination/'cli_profile') in row['path'] for row in report['output_targets']))
        self.assertFalse(destination.exists());self.assertEqual(config.read_bytes(),before)

    def test_cli_exposes_report_failure_without_relabeling_computation_failed(self):
        import numpy as np
        import tifffile
        from lumacam_pipeline.cli import main
        from lumacam_pipeline.section import SectionOutcome,SectionState
        source=self.root/'input';source.mkdir();tifffile.imwrite(source/'frame.tiff',np.ones((4,4),np.float32),metadata=None)
        completed=SectionOutcome('selection',SectionState.COMPLETED,'Computation complete; report failed',
            metadata={'report_status':'incomplete','report_error':'injected report delivery failure'})
        with patch('lumacam_pipeline.visualization.VisualizationSession.run',return_value=completed),contextlib.redirect_stdout(io.StringIO()) as output:
            status=main(['--preset','exsitu','visualize','--input',str(source),'--sections','selection'])
        report=json.loads(output.getvalue());self.assertEqual(status,1)
        self.assertEqual(report['numerical_status'],'completed');self.assertEqual(report['deliverable_status'],'incomplete')
        self.assertIn('delivery failure',report['results'][0]['report_error'])

    def test_portable_output_names_reject_reserved_separators_and_trailing_dots(self):
        for name in ('CON','con.txt','LPT1','a.','a ','../x','a/b','a\\b','a:b'):
            with self.subTest(name=name),self.assertRaises(ValueError):validate_output_name(name)
        for name in ('experiment-01','profile_2','温度 data','ob.tiff'):
            self.assertEqual(validate_output_name(name),name)
        from lumacam_pipeline.result_layout import component
        with self.assertRaisesRegex(ValueError,'OUTPUT_NAME_RESERVED'):component('CON')

    def test_source_bundle_sanitizes_copies_excludes_state_and_is_deterministic(self):
        source=self.root/'software';source.mkdir()
        notebook={'nbformat':4,'nbformat_minor':5,'metadata':{'widgets':{'state':'private runtime'}},
            'cells':[{'cell_type':'code','metadata':{'execution':{'iopub.status.busy':'runtime'}},'execution_count':7,
                      'source':['print("user source remains")'],'outputs':[{'output_type':'stream','name':'stdout','text':['private execution output']}]}]}
        for name in ROOT_FILES-{'LICENSE','LICENSE.md'}:
            path=source/name;path.write_text(json.dumps(notebook) if name.endswith('.ipynb') else name)
        (source/'src/lumacam_pipeline').mkdir(parents=True);(source/'src/lumacam_pipeline/__init__.py').write_text('')
        (source/'docs').mkdir();(source/'docs/start.md').write_text('start')
        (source/'examples').mkdir();(source/'examples/decisions.json').write_text('{}')
        for name in ('.workflow1','.venv','results','src/__pycache__'):
            directory=source/name;directory.mkdir(parents=True,exist_ok=True);(directory/'secret.txt').write_text('do not ship')
        original=(source/'lumacam_visualization.ipynb').read_bytes()
        one=build_bundle(self.root/'one.zip',root=source);two=build_bundle(self.root/'two.zip',root=source)
        self.assertEqual(one['sha256'],two['sha256']);self.assertEqual((source/'lumacam_visualization.ipynb').read_bytes(),original)
        with zipfile.ZipFile(one['bundle']) as archive:
            names=archive.namelist();self.assertIn('docs/start.md',names);self.assertIn('examples/decisions.json',names)
            self.assertFalse(any('secret' in name for name in names))
            cleaned=json.loads(archive.read('lumacam_visualization.ipynb'))
            self.assertEqual(cleaned['cells'][0]['outputs'],[]);self.assertIsNone(cleaned['cells'][0]['execution_count'])
            self.assertEqual(cleaned['cells'][0]['source'],notebook['cells'][0]['source'])
            self.assertNotIn('widgets',cleaned['metadata'])
            self.assertEqual(cleaned['metadata']['kernelspec']['name'],'lumacam-pipeline')
            manifest=json.loads(archive.read('bundle_manifest.json'))
            self.assertEqual(manifest['files']['lumacam_visualization.ipynb']['source_sha256'],hashlib.sha256(original).hexdigest())

    def test_fixture_whitelist_excludes_accidental_example_execution_outputs(self):
        from lumacam_pipeline.portable_bundle import collect_source_files
        source=self.root/'source';source.mkdir()
        for name in ROOT_FILES-{'LICENSE','LICENSE.md'}:(source/name).write_text('{}' if name.endswith('.ipynb') else name)
        fixture=source/'examples/tiny';fixture.mkdir(parents=True)
        data=fixture/'source.npy';data.write_bytes(b'tiny declared input')
        (fixture/'fixture_manifest.json').write_text(json.dumps({'synthetic':True,'inputs':{'source.npy':hashlib.sha256(data.read_bytes()).hexdigest()}}))
        for name in ('analysis/result.csv','recipe_records/run.json','unexpected_runtime.txt'):
            output=fixture/name;output.parent.mkdir(parents=True,exist_ok=True);output.write_text('execution output')
        files={path.relative_to(source).as_posix() for path in collect_source_files(source)}
        self.assertIn('examples/tiny/source.npy',files)
        self.assertNotIn('examples/tiny/unexpected_runtime.txt',files)
        self.assertFalse(any('/analysis/' in name or '/recipe_records/' in name for name in files))
        data.write_bytes(b'changed fixture')
        with self.assertRaisesRegex(ValueError,'identity changed'):collect_source_files(source)

    def test_actual_sdist_sanitizes_detached_notebook_copies(self):
        source=self.root/'sdist source';source.mkdir()
        notebook={'nbformat':4,'nbformat_minor':5,'metadata':{},'cells':[{'cell_type':'code','metadata':{},
            'source':['print("source")'],'execution_count':8,'outputs':[{'output_type':'stream','name':'stdout','text':['do not distribute']}]}]}
        for name in ROOT_FILES-{'LICENSE','LICENSE.md','pyproject.toml'}:(source/name).write_text(json.dumps(notebook) if name.endswith('.ipynb') else name)
        # Exercise the real build contract: modern setuptools parses pyproject.toml.
        shutil.copy2(ROOT/'pyproject.toml',source/'pyproject.toml')
        shutil.copy2(ROOT/'setup.py',source/'setup.py');shutil.copy2(ROOT/'MANIFEST.in',source/'MANIFEST.in')
        (source/'setup.cfg').write_text('[metadata]\nname=fixture-source\nversion=0.5.0.dev0\n[options]\npackage_dir=\n =src\npackages=find:\n[options.packages.find]\nwhere=src\n')
        package=source/'src/lumacam_pipeline';package.mkdir(parents=True);(package/'__init__.py').write_text('')
        shutil.copy2(ROOT/'src/lumacam_pipeline/portable_bundle.py',package/'portable_bundle.py')
        before=(source/'lumacam_visualization.ipynb').read_bytes();dist=self.root/'dist'
        environment=os.environ.copy();environment.pop('PYTHONPATH',None)
        run=subprocess.run([sys.executable,'setup.py','sdist','--dist-dir',str(dist)],cwd=source,env=environment,capture_output=True,text=True)
        self.assertEqual(run.returncode,0,run.stdout+run.stderr);self.assertEqual((source/'lumacam_visualization.ipynb').read_bytes(),before)
        with tarfile.open(next(dist.glob('*.tar.gz'))) as archive:
            name=next(name for name in archive.getnames() if name.endswith('/lumacam_visualization.ipynb'))
            cleaned=json.load(archive.extractfile(name));self.assertEqual(cleaned['cells'][0]['outputs'],[])
            self.assertIsNone(cleaned['cells'][0]['execution_count'])

if __name__=='__main__':unittest.main()
