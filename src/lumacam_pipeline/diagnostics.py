"""Standard-library diagnostics: actual imports, kernel and optional video."""
from __future__ import annotations

import importlib
import importlib.metadata
import os
import platform
from pathlib import Path
import shutil
import subprocess
import sys

CORE_MODULES = {'numpy':'numpy','scipy':'scipy','pandas':'pandas','tifffile':'tifffile',
                'matplotlib':'matplotlib','astropy':'astropy','Pillow':'PIL','matplotlib-scalebar':'matplotlib_scalebar'}
NOTEBOOK_MODULES = {'ipywidgets':'ipywidgets','jupyterlab':'jupyterlab','ipykernel':'ipykernel'}
if os.name=='nt':CORE_MODULES['tzdata']='tzdata'


def dependency_status(include_notebook=False):
    result = {}
    for package,module in {**CORE_MODULES,**(NOTEBOOK_MODULES if include_notebook else {})}.items():
        try: installed = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError: installed = None
        try:
            imported = importlib.import_module(module)
            result[package] = {'installed_version':installed,'import_ok':True,
                               'actual_version':getattr(imported,'__version__',installed),
                               'module_path':getattr(imported,'__file__',None),'error':None}
        except Exception as exc:
            result[package] = {'installed_version':installed,'import_ok':False,'actual_version':None,
                               'error':f'{type(exc).__name__}: {exc}'}
    return result


def core_issues():
    return [{'package':name,**row} for name,row in dependency_status().items() if not row['import_ok']]


def pipeline_source():
    """Identify the imported source even in a dirty checkout or a standalone install."""
    import hashlib
    package = Path(__file__).resolve().parent
    fingerprint = hashlib.sha256()
    for path in sorted(package.rglob("*.py")):
        fingerprint.update(path.relative_to(package).as_posix().encode() + b"\0")
        fingerprint.update(hashlib.sha256(path.read_bytes()).digest())
    result = {"package_path": str(package), "python_source_sha256": fingerprint.hexdigest(),
              "git_head": None, "git_changes": None}
    if package.parent.name == "src" and (package.parent.parent / "pyproject.toml").is_file():
        root = package.parent.parent
        def git(*args):
            return subprocess.check_output(["git", "--no-optional-locks", "-C", str(root), *args],
                                           stderr=subprocess.DEVNULL, timeout=5, text=True)
        try:
            result["git_head"] = git("rev-parse", "--verify", "HEAD").strip()
            result["git_changes"] = git("status", "--short", "--untracked-files=all", "--", ".").splitlines()
        except (OSError, subprocess.SubprocessError):
            pass
    return result


def doctor():
    from . import __version__
    imports = dependency_status(include_notebook=True)
    ffmpeg = shutil.which('ffmpeg')
    ffmpeg_version = None
    if ffmpeg:
        try:
            completed = subprocess.run([ffmpeg,'-version'],capture_output=True,text=True,timeout=5,check=False)
            if completed.returncode == 0: ffmpeg_version = completed.stdout.splitlines()[0]
            else: ffmpeg = None
        except (OSError,subprocess.SubprocessError): ffmpeg = None
    core = all(imports[name]['import_ok'] for name in CORE_MODULES)
    notebook = all(imports[name]['import_ok'] for name in NOTEBOOK_MODULES)
    missing = [name for name,row in imports.items() if not row['import_ok']]
    actions = []
    if missing: actions.append('Run the project setup with your local Python: python setup_environment.py --install. Missing/import-failed: '+', '.join(missing))
    if not ffmpeg: actions.append('For requested MP4 only, install FFmpeg separately and put it on PATH. Images, numerical analysis and reports do not require it.')
    environment_config=Path(sys.prefix)/'pyvenv.cfg'
    inherited=False
    if environment_config.is_file():
        inherited=any(line.strip().casefold()=='include-system-site-packages = true' for line in environment_config.read_text(encoding='utf-8-sig').splitlines())
    return {'pipeline_version':__version__,'pipeline_source':pipeline_source(),'python':sys.version.split()[0],'executable':sys.executable,
            'platform':platform.platform(),'packages':{name:row['installed_version'] for name,row in imports.items()},
            'imports':imports,'ffmpeg':ffmpeg,'ffmpeg_version':ffmpeg_version,'core_ready':core,
            'notebook_ready':core and notebook,'video_ready':core and bool(ffmpeg),
            'kernel':{'executable':str(Path(sys.executable).absolute()),'binary_target':str(Path(sys.executable).resolve()),'prefix':sys.prefix,
                      'virtual_environment':sys.prefix != sys.base_prefix,'system_site_packages':inherited,
                      'ipykernel_import_ok':imports['ipykernel']['import_ok']},
            'next_actions':actions,'note':'Read-only diagnostics. No software was installed or security settings changed.'}


def readable_doctor(report):
    lines=[f"LumaCam {report['pipeline_version']} — {'READY' if report['core_ready'] else 'DEPENDENCIES REQUIRED'}",
           'Python/kernel: '+report['executable'],
           'Notebook: '+('ready' if report['notebook_ready'] else 'setup required'),
           'MP4: '+('ready' if report['video_ready'] else 'optional FFmpeg unavailable')]
    lines.extend(report['next_actions'])
    return '\n'.join(lines)
