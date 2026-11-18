"""Launch a notebook from the project .venv on authenticated localhost only."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def project_root(): return Path(__file__).resolve().parents[2]


def notebook_command(mode='processing', *, root=None, port=8888, open_browser=True):
    root=Path(root or project_root()).resolve()
    if mode not in {'processing','visualization'}: raise ValueError('mode must be processing or visualization')
    if isinstance(port,bool) or not 1024 <= int(port) <= 65535: raise ValueError('Use a localhost port between 1024 and 65535.')
    python=root/'.venv'/('Scripts/python.exe' if os.name=='nt' else 'bin/python')
    notebook=root/f'lumacam_{mode}.ipynb'
    command=[str(python),'-m','jupyter','lab',str(notebook),
             '--ServerApp.ip=127.0.0.1','--ServerApp.allow_remote_access=False',
             f'--ServerApp.port={int(port)}',f'--ServerApp.root_dir={root}',
             '--ServerApp.open_browser='+str(bool(open_browser)),
             '--MultiKernelManager.default_kernel_name=lumacam-pipeline']
    issues=[]
    if not python.is_file():issues.append('Create the local environment first: python setup_environment.py --install')
    if not notebook.is_file():issues.append(f'Notebook missing from source distribution: {notebook.name}')
    kernel=root/'.venv/share/jupyter/kernels/lumacam-pipeline/kernel.json'
    if not kernel.is_file():issues.append('Local kernel is not registered; run python setup_environment.py --install')
    else:
        try:
            command_python=json.loads(kernel.read_text(encoding='utf-8-sig'))['argv'][0]
            if os.path.normcase(str(Path(command_python).absolute()))!=os.path.normcase(str(python.absolute())):
                issues.append('Kernel interpreter differs from the local .venv; rerun setup before launching.')
        except (ValueError,KeyError,IndexError,OSError):issues.append('Local kernel metadata is invalid; rerun setup.')
    return {'mode':mode,'ready':not issues,'command':command,'cwd':str(root),
            'kernel_executable':str(python),'kernel_spec':str(kernel),'authentication':'normal Jupyter token/password authentication; no empty-token override',
            'listen_address':'127.0.0.1','issues':issues,'native_windows_tested':False}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['processing','visualization'])
    parser.add_argument('--port',type=int,default=8888)
    parser.add_argument('--no-browser',action='store_true')
    parser.add_argument('--dry-run',action='store_true')
    parser.add_argument('--root',help='Software source directory (defaults to this installation)')
    args=parser.parse_args(argv)
    try:
        plan=notebook_command(args.mode,root=args.root,port=args.port,open_browser=not args.no_browser)
        if args.dry_run or not plan['ready']:
            print(json.dumps(plan,indent=2));return 0 if plan['ready'] else 1
        imported=subprocess.run([plan['kernel_executable'],'-c','import jupyterlab, ipykernel, ipywidgets'],capture_output=True,text=True)
        if imported.returncode:
            print(json.dumps({'error':'NOTEBOOK_DEPENDENCY_REQUIRED','message':'The local notebook packages cannot import. Run python setup_environment.py --install, then doctor.'},indent=2));return 1
        environment=os.environ.copy()
        environment['PATH']=str(Path(plan['kernel_executable']).parent)+os.pathsep+environment.get('PATH','')
        environment['JUPYTER_PATH']=str(Path(plan['cwd'])/'.venv/share/jupyter')+(os.pathsep+environment['JUPYTER_PATH'] if environment.get('JUPYTER_PATH') else '')
        print('Opening '+args.mode+' notebook on authenticated localhost using '+plan['kernel_executable'],flush=True)
        return subprocess.call(plan['command'],cwd=plan['cwd'],env=environment)
    except (ValueError,OSError) as exc:
        print(json.dumps({'error':type(exc).__name__,'message':str(exc)}));return 1

if __name__=='__main__':raise SystemExit(main())
