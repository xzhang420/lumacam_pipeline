"""Build a complete source ZIP, sanitizing notebook copies without touching originals."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import zipfile

ROOT_FILES = {'README.md','AGENTS.md','user_manual.md','setup.cfg','setup.py','pyproject.toml','MANIFEST.in',
              'setup_environment.py','setup_ubuntu.sh','setup_windows.cmd','windows_smoke.py',
              'launch_processing.sh','launch_processing.cmd','launch_visualization.sh','launch_visualization.cmd',
              'lumacam_processing.ipynb','lumacam_visualization.ipynb','LICENSE','LICENSE.md'}
ROOT_TREES = {'src','tests','docs','examples'}
EXCLUDED = {'.workflow1','.venv','venv','__pycache__','.pytest_cache','.ipynb_checkpoints','.git',
            'build','dist','results','outputs','node_modules','.mypy_cache','.ruff_cache'}
EXAMPLE_OUTPUTS = {'analysis','recipe_records','validation_results','visualization','report_assets'}


def digest(payload):return hashlib.sha256(payload).hexdigest()


def sanitized_notebook(payload):
    notebook=json.loads(payload.decode('utf-8-sig'))
    notebook.setdefault('metadata',{}).pop('widgets',None)
    notebook['metadata']['kernelspec']={'display_name':'LumaCam (project .venv)',
        'language':'python','name':'lumacam-pipeline'}
    for cell in notebook.get('cells',[]):
        if cell.get('cell_type')=='code':cell['outputs']=[];cell['execution_count']=None
        for key in ('execution','executionInfo','collapsed','scrolled'):
            cell.get('metadata',{}).pop(key,None)
    return (json.dumps(notebook,ensure_ascii=False,indent=1)+'\n').encode('utf-8')


def collect_source_files(root):
    root=Path(root).resolve();files=[];fixtures={}
    for current,directories,names in os.walk(root,topdown=True,followlinks=False):
        folder=Path(current);relative_folder=folder.relative_to(root)
        in_examples=bool(relative_folder.parts and relative_folder.parts[0]=='examples')
        directories[:]=[name for name in directories if name not in EXCLUDED and not name.endswith('.egg-info')
                        and not (in_examples and name in EXAMPLE_OUTPUTS)
                        and (folder != root or name in ROOT_TREES)]
        if in_examples and 'fixture_manifest.json' in names:
            manifest=json.loads((folder/'fixture_manifest.json').read_text(encoding='utf-8-sig'))
            if manifest.get('synthetic') is not True or not isinstance(manifest.get('inputs'),dict):
                raise ValueError(f'Example fixture requires an explicit synthetic input manifest: {folder}')
            fixtures[folder]=set(manifest['inputs'])|{'fixture_manifest.json','README.md'}
            for name,checksum in manifest['inputs'].items():
                source=folder/name
                if not source.resolve().is_relative_to(folder) or not source.is_file() or digest(source.read_bytes()) != checksum:
                    raise ValueError(f'Example fixture input identity changed or missing: {source}')
        for name in names:
            path=folder/name;relative=path.relative_to(root)
            if relative.parts[0] not in ROOT_TREES and str(relative) not in ROOT_FILES:continue
            fixture=next((base for base in fixtures if path.is_relative_to(base)),None)
            if fixture and path.relative_to(fixture).as_posix() not in fixtures[fixture]:continue
            if path.is_symlink() or not path.resolve().is_relative_to(root):
                raise ValueError(f'Source bundle refuses linked/external input: {relative}')
            if path.suffix in {'.pyc','.pyo','.log','.tmp'}:continue
            if relative.parts[0]=='src' and path.suffix not in {'.py','.json','.txt','.csv','.md','.ini'}:continue
            files.append(path)
    required=ROOT_FILES-{'LICENSE','LICENSE.md'}
    missing=sorted(name for name in required if not (root/name).is_file())
    if missing:raise ValueError('Incomplete source distribution; missing: '+', '.join(missing))
    return sorted(files,key=lambda path:path.relative_to(root).as_posix())


def build_bundle(output, *, root=None):
    root=Path(root or Path(__file__).resolve().parents[2]).resolve()
    output=Path(output).expanduser().resolve()
    if output.exists():raise FileExistsError(f'Bundle already exists: {output}; choose a new destination.')
    files=collect_source_files(root)
    original={path:path.read_bytes() for path in files if path.suffix=='.ipynb'}
    records={};payloads={}
    for path in files:
        payload=path.read_bytes();relative=path.relative_to(root).as_posix()
        cleaned=sanitized_notebook(payload) if path.suffix=='.ipynb' else payload
        if len(cleaned)>10*1024*1024:raise ValueError(f'Source bundle input is unexpectedly large: {relative}')
        records[relative]={'source_sha256':digest(payload),'bundle_sha256':digest(cleaned),'bytes':len(cleaned),
                           'notebook_outputs_removed':path.suffix=='.ipynb'}
        payloads[relative]=cleaned
    from . import __version__
    manifest={'schema':'lumacam-source-bundle','schema_version':1,'pipeline_version':__version__,
              'native_windows_execution':'pending','files':records,'excluded_components':sorted(EXCLUDED)}
    output.parent.mkdir(parents=True,exist_ok=True)
    try:
        with zipfile.ZipFile(output,'x',compression=zipfile.ZIP_DEFLATED) as archive:
            for name,payload in {**payloads,'bundle_manifest.json':(json.dumps(manifest,sort_keys=True,indent=2)+'\n').encode()}.items():
                info=zipfile.ZipInfo(name,date_time=(1980,1,1,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED
                info.external_attr=(0o100755 if name.endswith('.sh') else 0o100644)<<16
                archive.writestr(info,payload)
        for path,payload in original.items():
            if path.read_bytes()!=payload:raise RuntimeError(f'Original notebook changed during bundle build: {path}')
        with zipfile.ZipFile(output) as archive:
            if archive.testzip():raise RuntimeError('Bundle integrity check failed')
            for name,row in records.items():
                if digest(archive.read(name))!=row['bundle_sha256']:raise RuntimeError(f'Bundle checksum mismatch: {name}')
    except Exception:
        output.unlink(missing_ok=True);raise
    return {'bundle':str(output),'sha256':digest(output.read_bytes()),'files':len(records),
            'notebook_original_hashes':{path.name:digest(payload) for path,payload in original.items()},
            'native_windows_execution':'pending'}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',required=True);parser.add_argument('--root')
    args=parser.parse_args(argv)
    try:print(json.dumps(build_bundle(args.output,root=args.root),indent=2));return 0
    except (ValueError,OSError,RuntimeError) as exc:print(json.dumps({'error':type(exc).__name__,'message':str(exc)}));return 1

if __name__=='__main__':raise SystemExit(main())
