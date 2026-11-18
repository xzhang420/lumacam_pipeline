"""Run on Windows after setup; POSIX invocation reports contract-only evidence."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--contract-only',action='store_true')
    args=parser.parse_args(argv);root=Path(__file__).resolve().parent
    scripts=['setup_windows.cmd','launch_processing.cmd','launch_visualization.cmd']
    checks={name:(root/name).is_file() for name in scripts}
    if args.contract_only or os.name!='nt':
        print(json.dumps({'contract_checks':checks,'native_windows_execution':'pending','interactive_notebook_ui':'pending manual smoke','message':'Run this script natively on Windows after setup to establish installation/kernel/recipe evidence.'},indent=2));return 0 if all(checks.values()) else 1
    python=root/'.venv/Scripts/python.exe'
    if not python.is_file():print('Run py -3 setup_environment.py --install first.');return 1
    commands=[[str(python),'-m','lumacam_pipeline','doctor','--json'],
              [str(python),'-m','lumacam_pipeline.launcher','processing','--dry-run','--root',str(root)],
              [str(python),'-m','lumacam_pipeline.launcher','visualization','--dry-run','--root',str(root)]]
    records=[]
    with tempfile.TemporaryDirectory(prefix='lumacam-windows-smoke-') as folder:
        task=Path(folder)/'synthetic'
        commands += [[str(python),'-m','lumacam_pipeline.synthetic_recipes','create','--output',str(task)],
                     [str(python),'-m','lumacam_pipeline.synthetic_recipes','validate','--root',str(task),'--family','portable','--variant','tiff'],
                     [str(python),'-m','lumacam_pipeline.synthetic_recipes','run','--root',str(task),'--family','portable','--variant','tiff']]
        for command in commands:
            completed=subprocess.run(command,cwd=root,capture_output=True,text=True)
            records.append({'command':command,'exit_code':completed.returncode,'stdout':completed.stdout,'stderr':completed.stderr})
            if completed.returncode:break
    print(json.dumps({'interactive_notebook_ui':'pending manual smoke','native_windows_execution':'pass' if len(records)==len(commands) and all(row['exit_code']==0 for row in records) else 'failed','commands':records},indent=2))
    return 0 if len(records)==len(commands) and all(row['exit_code']==0 for row in records) else 1

if __name__=='__main__':raise SystemExit(main())
