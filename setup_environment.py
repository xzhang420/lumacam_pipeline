#!/usr/bin/env python3
"""Create a local .venv; install declared packages only with explicit --install."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import venv


def setup(root=None, *, install=False, offline=False, system_site_packages=False):
    root=Path(root or Path(__file__).resolve().parent).resolve()
    if sys.version_info < (3,10):raise RuntimeError('Install Python 3.10 or newer, then rerun this script. No administrator changes are performed.')
    environment=root/'.venv'
    if environment.is_symlink():raise RuntimeError('Use a real project-local .venv directory, not a link to another environment. No global packages were changed.')
    python=environment/('Scripts/python.exe' if os.name=='nt' else 'bin/python')
    if not python.is_file():
        try:venv.EnvBuilder(with_pip=False,system_site_packages=system_site_packages).create(environment)
        except (OSError,subprocess.SubprocessError,SystemExit) as exc:
            raise RuntimeError('Python venv/ensurepip is unavailable. Install your platform Python venv prerequisite, then rerun setup. No global Python was changed.') from exc
    # Register this one software source locally without a network/bootstrap
    # dependency. Dependency installation remains a separate explicit action.
    site=subprocess.run([str(python),'-c','import sysconfig;print(sysconfig.get_path("purelib"))'],capture_output=True,text=True,check=True)
    if not Path(site.stdout.strip()).resolve().is_relative_to(environment.resolve()):
        raise RuntimeError('The selected .venv Python does not point inside this local environment. Repair/recreate .venv; no global packages were changed.')
    process_environment=os.environ.copy()
    process_environment.setdefault('PIP_CACHE_DIR',str(environment/'cache/pip'))
    source_registered=False
    if (root/'src/lumacam_pipeline').is_dir():
        library=Path(site.stdout.strip());library.mkdir(parents=True,exist_ok=True)
        # ASCII Python literal survives Windows/Python 3.10 locale encodings
        # even when the software folder contains Unicode characters.
        (library/'lumacam_source.pth').write_text('import sys; sys.path.insert(0, '+ascii(str(root/'src'))+')\n',encoding='ascii');source_registered=True
    pip=subprocess.run([str(python),'-m','pip','--version'],capture_output=True,text=True)
    if install:
        if pip.returncode:
            seeded=subprocess.run([str(python),'-m','ensurepip','--upgrade'],capture_output=True,text=True)
            if seeded.returncode:
                # --install explicitly authorizes dependency downloads. Bootstrap
                # only pip into this isolated environment, never into host Python.
                host_pip=subprocess.run([sys.executable,'-m','pip','--version'],capture_output=True,text=True)
                if host_pip.returncode:
                    raise RuntimeError('This Python lacks both ensurepip and host pip. Install the matching Python venv/pip prerequisites, then rerun --install. No administrator change was performed.')
                wheels=Path('/usr/share/python-wheels')
                bootstrap=[sys.executable,'-m','pip','install','--target',site.stdout.strip(),'--upgrade']
                if offline:bootstrap+=['--no-index']
                if wheels.is_dir():bootstrap+=['--find-links',str(wheels)]
                bootstrap+=['pip']
                print('Bootstrapping pip into the project .venv only'+(' from local wheels (offline).' if offline else ' using explicitly authorized package installation.'),flush=True)
                subprocess.run(bootstrap,cwd=root,env=process_environment,check=True)
        command=[str(python),'-m','pip','install']
        if offline:command+=['--no-index','--no-build-isolation']
        command+=['-e',str(root)+'[notebook]']
        subprocess.run(command,cwd=root,env=process_environment,check=True)
    check=subprocess.run([str(python),'-c','import ipykernel, jupyterlab, ipywidgets'],capture_output=True,text=True)
    kernels=[]
    if check.returncode == 0:
        for name,display in (('lumacam-pipeline','LumaCam (project .venv)'),('python3','Python 3 (project .venv)')):
            folder=environment/'share/jupyter/kernels'/name;folder.mkdir(parents=True,exist_ok=True)
            (folder/'kernel.json').write_text(json.dumps({'argv':[str(python),'-m','ipykernel_launcher','-f','{connection_file}'],
                'display_name':display,'language':'python','metadata':{'debugger':True}},indent=2),encoding='utf-8')
            kernels.append(str(folder/'kernel.json'))
    return {'environment':str(environment),'python':str(python),'packages_installed':bool(install),
            'downloads_allowed':bool(install and not offline),'pip_available':pip.returncode==0 or bool(install),
            'source_registered':source_registered,'kernel_specs':kernels,'notebook_ready':check.returncode==0,
            'next_action':'Use launch_processing.sh/.cmd or launch_visualization.sh/.cmd.' if check.returncode==0 else 'Environment created. Explicitly install declared dependencies: python setup_environment.py --install',
            'security_changes':False,'global_kernel_changes':False,'native_windows_execution':'pending'}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--install',action='store_true',help='Explicitly allow pip to install declared package dependencies (may download).')
    parser.add_argument('--offline',action='store_true',help='For --install: use only local installed/build packages; no indexes.')
    parser.add_argument('--system-site-packages',action='store_true',help='Explicitly reuse locally installed packages in a new venv (offline validation option).')
    parser.add_argument('--root',help='Software source folder; defaults to this script folder')
    args=parser.parse_args(argv)
    try:
        print(json.dumps(setup(args.root,install=args.install,offline=args.offline,system_site_packages=args.system_site_packages),indent=2));return 0
    except (OSError,RuntimeError,subprocess.SubprocessError) as exc:
        print(json.dumps({'error':'SETUP_REQUIRED','message':str(exc)}));return 1

if __name__=='__main__':raise SystemExit(main())
