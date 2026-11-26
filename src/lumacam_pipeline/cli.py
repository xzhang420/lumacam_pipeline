"""Command-line entry point for inspecting or running selected sections."""

from __future__ import annotations

from .beam_warnings import beam_operation

import argparse
import configparser
from dataclasses import asdict
import json

from .config import load_config
_PRESET_NAMES = ('operando_nci','nci_images_only','exsitu','image_only','tof')
from pathlib import Path
from contextlib import redirect_stdout
import sys


def _publication(path):
    """Capture the exact manifest for handoff when an action published images."""
    if not path or not Path(path).is_file():
        return None
    from .handover import file_digest
    return {"path": str(path), "sha256": file_digest(path)}


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", help="INI file with one section per heading")
    parser.add_argument("--preset", choices=sorted(_PRESET_NAMES), default="operando_nci")
    parser.add_argument("--data", help="Override project.data_path")
    parser.add_argument("--experiment", help="Override project.experiment")
    parser.add_argument("--variant", help="Override project.variant")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("status", help="Show current section readiness")
    diagnostic = subparsers.add_parser("doctor", help="Read-only import, kernel and optional FFmpeg diagnostics")
    diagnostic.add_argument("--json", action="store_true", help="JSON output (default)")
    diagnostic.add_argument("--text", action="store_true", help="Readable diagnostic summary")
    subparsers.add_parser("inspect", help="Inspect proposal layout and suggest paths; no writes")
    report = subparsers.add_parser("report", help="Write Markdown/PDF with recorded results and embedded plots; no processing")
    report.add_argument("--input", nargs="+", required=True, help="Saved visualization profiles or published processing results")
    report.add_argument("--output", help="Report directory; required for multiple inputs")
    report.add_argument("--title", default="LumaCam results overview")
    report.add_argument("--note", action="append", default=[], help="Explicit contextual note; repeat as needed")
    report.add_argument("--style", choices=['detailed', 'concise'], default='concise')
    derive = subparsers.add_parser('derive-background', help='Create a new signed-background variant from existing beam/OB-corrected images')
    derive.add_argument('--input', required=True)
    derive.add_argument('--background', required=True)
    derive.add_argument('--output', required=True)
    derive.add_argument('--name', required=True, help='Full experiment name')
    derive.add_argument('--product-variant', required=True)
    derive.add_argument('--timezone', default='')
    derive.add_argument('--pixel-size-um', type=float)
    derive.add_argument('--unit', default='')
    derive.add_argument('--background-basis', help='Explicit compatible background basis: informed declaration text or a JSON object with compatible, quantity_kind, unit and basis')
    derive.add_argument('--white-spot-absolute-threshold', type=float)
    catalog = subparsers.add_parser("catalog", help="Machine-readable typed actions and settings")
    catalog.add_argument("--kind", choices=("all", "actions", "settings"), default="all")
    init = subparsers.add_parser("init-config", help="Initialize an explicit v3 INI")
    init.add_argument("--output", required=True)
    init.add_argument("--replace-with-backup", action="store_true")
    relocation = subparsers.add_parser('relocate-config',help='Preview explicit path-prefix mapping; never move data')
    relocation.add_argument('--mapping',required=True,help='JSON object of old prefixes to new prefixes')
    relocation.add_argument('--apply',action='store_true',help='Explicitly save mapped settings')
    relocation.add_argument('--output',help='Save a mapped copy; otherwise replace with backup when --apply')
    migration = subparsers.add_parser("migrate-config", help="Preview legacy migration; save only with --apply")
    migration.add_argument("--apply", action="store_true")
    migration.add_argument("--decisions", help="JSON object of reviewed section settings")
    process = subparsers.add_parser("process", help="Run processing only and publish portable frames")
    process.add_argument("--sections", nargs="+")
    process.add_argument("--replace-config-with-backup", action="store_true")
    process.add_argument("--validate-only", action="store_true", help="Inspect selected inputs without processing")
    render = subparsers.add_parser("visualize", help="Analyze or render processed TIFF/FITS images")
    render.add_argument("--input", help="Experiment result directory, manifest, or TIFF/FITS folder/file")
    render.add_argument("--require-complete-manifest", metavar="SHA256", help="Bind analysis to an exact complete processing publication.")
    render.add_argument("--profile", default=None, help="Named output profile; saved profile is retained when omitted")
    render.add_argument("--output-root")
    render.add_argument("--validate-only", action="store_true", help="Read-only action readiness JSON")
    render.add_argument("--cube", action="store_true", help="Open reconstructed 3-D ToF cube")
    render.add_argument("--sections", nargs="+", default=["selection", "image_plot"])
    render.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE",
                        help="Override a setting; JSON numbers/booleans/lists/objects are accepted")
    exsitu = subparsers.add_parser("exsitu", help="Analyze existing ex situ sample TIFFs from a recipe")
    exsitu.add_argument("--recipe", required=True, help="Ex situ analysis recipe JSON")
    exsitu.add_argument("--output", required=True, help="Analysis output directory")
    exsitu.add_argument("--validate-only", action="store_true", help="Validate the recipe and inputs without writing files")
    process_batch = subparsers.add_parser("process-batch", help="Run a processing-only batch")
    process_batch.add_argument('--ob-recipes', metavar='JSON', help='Experiment to OB coverage recipe map; filenames inside are relative to this JSON.')
    process_batch.add_argument("--experiments", nargs="+", required=True)
    process_batch.add_argument("--sections", nargs="+")
    process_batch.add_argument("--replace-config-with-backup", action="store_true")
    process_batch.add_argument("--name", default="")
    process_batch.add_argument("--validate-only", action="store_true")
    run = subparsers.add_parser("run", help="Run only the named sections")
    run.add_argument("sections", nargs="+", help="Section ids in the desired order")
    batch = subparsers.add_parser("batch", help="Validate or run several experiments")
    batch.add_argument("--experiments", nargs="*", help="Experiment names or short IDs")
    batch.add_argument("--sections", nargs="*", help="Selected batch section IDs")
    batch.add_argument("--name", default="", help="Reusable batch name")
    batch.add_argument("--overwrite", action="store_true", help="Re-run completed jobs")
    batch.add_argument("--validate-only", action="store_true", help="Read-only action readiness; use explicit plan APIs to save a plan")
    return parser


def _main(argv=None):
    args = _parser().parse_args(argv)
    if args.command == "doctor":
        from .diagnostics import doctor, readable_doctor
        report = doctor()
        print(readable_doctor(report) if args.text else json.dumps(report,indent=2))
        return 0 if report['core_ready'] else 1
    from .diagnostics import core_issues
    dependencies = core_issues()
    if dependencies:
        print(json.dumps({'error':'DEPENDENCY_REQUIRED','message':'Numerical actions require the project local environment. Run python setup_environment.py --install, then use its launch scripts.', 'dependencies':dependencies},indent=2))
        return 1
    if args.command == "exsitu":
        from .exsitu_analysis import run_exsitu

        with redirect_stdout(sys.stderr):
            result = run_exsitu(args.recipe, args.output, validate_only=args.validate_only)
        print(json.dumps(result, indent=2))
        return 0 if result["status"] == ("ready" if args.validate_only else "complete") else 1
    from .batch import DEFAULT_BATCH_SECTIONS, run_batch, save_batch_plan, validate_batch
    from .presets import create_session
    if args.command == 'relocate-config':
        if not args.config:raise ValueError('relocate-config requires --config')
        from .paths import relocation_preview
        from .config import save_config
        preset,values=load_config(args.config)
        mappings=json.loads(Path(args.mapping).read_text(encoding='utf-8-sig'))
        report=relocation_preview(values,mappings,config_path=args.config,
            role=values.get('workflow',{}).get('role','processing'))
        if args.apply:
            if not report['valid']:raise ValueError('RELOCATION_BLOCKED: resolve all preview issues before saving')
            target=Path(args.output or args.config).expanduser().resolve()
            if args.output and target.exists():raise FileExistsError(f'CONFIG_EXISTS: {target}')
            mapped=report['resolved_config'] if target.parent != Path(args.config).resolve().parent else report['config']
            if hasattr(mapped,'origins'):
                for change in report['changes']:mapped.origins[change['setting']]='relocation_user_decision'
            save_config(target,preset,mapped,backup=not args.output)
            report['saved_config']=str(target)
        print(json.dumps(report,default=str,indent=2));return 0 if report['valid'] else 1
    if args.command == "catalog":
        from .catalog import setting_catalog, action_catalog
        payload = {}
        if args.kind in {"all", "actions"}: payload["actions"] = action_catalog()
        if args.kind in {"all", "settings"}: payload["settings"] = setting_catalog()
        print(json.dumps(payload, indent=2))
        return 0
    if args.command == "init-config":
        from .config import initialize_config
        values = {"project": {key:value for key,value in (("data_path",args.data),("experiment",args.experiment),("variant",args.variant)) if value is not None}}
        initialize_config(args.output,args.preset,values=values,replace=args.replace_with_backup)
        print(json.dumps({"config":str(Path(args.output).expanduser().resolve()),"schema_version":3}))
        return 0
    if args.command == "migrate-config":
        from .config import migration_preview, migrate_config
        if not args.config: raise ValueError("migrate-config requires --config")
        if args.apply:
            decisions = json.loads(Path(args.decisions).read_text()) if args.decisions else {}
            migrate_config(args.config,decisions=decisions)
        print(json.dumps(migration_preview(args.config),indent=2))
        return 0
    if args.command == "report":
        from .reports import create_report
        from .paths import resolve_local_path
        inputs=[resolve_local_path(value,Path.cwd(),field='report input') for value in args.input]
        output=resolve_local_path(args.output,Path.cwd(),field='report output') if args.output else None
        result = create_report(inputs, output_dir=output, title=args.title,
                               variant=args.variant, notes=args.note, style=args.style)
        print(json.dumps(result, default=str, indent=2))
        return 0
    if args.command == 'derive-background':
        from .processed_variant import derive_background_variant
        from .paths import resolve_local_path
        threshold = args.white_spot_absolute_threshold
        settings = {'white_spot_enabled': threshold is not None, 'white_spot_method': 'abs',
                    'white_spot_threshold': threshold if threshold is not None else 8}
        basis = args.background_basis
        if basis:
            try: basis = json.loads(basis)
            except json.JSONDecodeError: pass
        result = derive_background_variant(resolve_local_path(args.input,Path.cwd(),field='derive-background input'),
            resolve_local_path(args.background,Path.cwd(),field='derive-background background'),
            resolve_local_path(args.output,Path.cwd(),field='derive-background output'), experiment=args.name,
            variant=args.product_variant, timestamp_timezone=args.timezone, pixel_size_um=args.pixel_size_um,
            unit=args.unit, white_spots=settings, strict_contract=True, background_basis=basis)
        manifest = result / 'processing/processed_dataset.json'
        payload = json.loads(manifest.read_text(encoding='utf-8'))
        print(json.dumps({'processed_dataset': str(manifest),'completeness':payload.get('status','unknown'),
            'quantity':payload.get('quantity'),'source_inventory':payload.get('source_inventory')}))
        return 0
    if args.command == "visualize":
        from .visualization import open_visualization, load_visualization_settings, save_visualization_settings
        values = {}
        for expression in args.set:
            key, value = expression.split("=", 1)
            section, name = key.split(".", 1)
            try:
                value = json.loads(value)
            except json.JSONDecodeError:
                pass
            values.setdefault(section, {})[name] = value
        from .config import ConfigValues
        values=ConfigValues(values,origins={section+'.'+key:'cli_override' for section,options in values.items() for key in options})
        if args.profile is not None:
            values.setdefault('visualization',{})['profile']=args.profile;values.origins['visualization.profile']='cli_override'
        if args.output_root is not None:
            from .paths import resolve_local_path
            values.setdefault('visualization',{})['output_root']=resolve_local_path(args.output_root,Path.cwd(),field='visualization.output_root')
            values.origins['visualization.output_root']='cli_override'
        for section in args.sections:
            if section != 'time_window':
                values.setdefault(section,{})['enabled'] = True
                values.origins[section+'.enabled'] = 'cli_requested_action'
        from .catalog import require_valid_config
        require_valid_config(values, actions=args.sections, role="visualization")
        if args.validate_only:
            from .preflight import preflight_visualization
            if args.config:
                if args.input: raise ValueError("Use either --input or a saved visualization config, not both.")
                preset, saved = load_config(args.config)
                config_file = Path(args.config).expanduser().resolve()
                from .paths import resolve_config_paths
                saved = resolve_config_paths(saved,config_file,role='visualization')
                for section,updates in values.items():
                    saved.setdefault(section,{}).update(updates)
                    for key in updates:saved.origins[section+'.'+key]='cli_override'
                profile = args.profile if args.profile is not None else saved.get("visualization",{}).get("profile","overview")
                output = args.output_root if args.output_root is not None else saved.get("visualization",{}).get("output_root")
                if args.output_root is not None:
                    from .paths import resolve_local_path
                    output=resolve_local_path(output,Path.cwd(),field='visualization.output_root')
                if args.profile is not None:
                    saved.setdefault('visualization',{})['profile']=profile;saved.origins['visualization.profile']='cli_override'
                if args.output_root is not None:
                    saved.setdefault('visualization',{})['output_root']=output;saved.origins['visualization.output_root']='cli_override'
                report = preflight_visualization(preset=preset,config=saved,sections=args.sections,profile=profile,output_root=output,cube=saved.get("input",{}).get("cube",args.cube), expected_manifest=args.require_complete_manifest)
            else:
                report = preflight_visualization(args.input,preset=args.preset,config=values,sections=args.sections,profile=args.profile or "overview",output_root=args.output_root,cube=args.cube, expected_manifest=args.require_complete_manifest)
            print(json.dumps(report,default=str,indent=2))
            return 0 if report["valid"] else 1
        if args.config:
            session = load_visualization_settings(args.config)
            if args.input:
                raise ValueError("Use either --input or a saved visualization config, not both.")
            for section, updates in values.items():
                if section == "visualization":
                    continue
                if section == "input":
                    raise ValueError("To change input decoding, edit input settings and reload the visualization config.")
                session.configure(section, **updates)
                if hasattr(session.config,'origins'):
                    for key in updates:session.config.origins[section+'.'+key]='cli_override'
        else:
            if not args.input:
                raise ValueError("Provide visualize --input or --config pointing to visualization settings.ini.")
            session = open_visualization(args.input, profile=args.profile or "overview", output_root=args.output_root,
                                         preset=args.preset, config=values, cube=args.cube)
        if args.config and (args.profile is not None or args.output_root is not None):
            from .paths import resolve_local_path
            target_profile=args.profile if args.profile is not None else session.config['visualization']['profile']
            target_root=resolve_local_path(args.output_root,Path.cwd(),field='visualization.output_root') if args.output_root is not None else session.config['visualization']['output_root']
            session=open_visualization(session.config['input']['path'],profile=target_profile,output_root=target_root,
                preset=session.preset,config=session.config,cube=session.config['input'].get('cube',False))
            if hasattr(session.config,'origins'):
                if args.profile is not None:session.config.origins['visualization.profile']='cli_override'
                if args.output_root is not None:session.config.origins['visualization.output_root']='cli_override'
        if args.require_complete_manifest is not None:
            from .handover import require_complete_manifest
            require_complete_manifest(session.artifacts.require("source_dataset"), args.require_complete_manifest)
        # Validate the complete explicit sequence before its first save/export.
        # Planned producer artifacts are simulated without running producers.
        for section in args.sections:
            if section != 'time_window': session.configure(section,enabled=True)
        from .preflight import validate_visualization_session
        readiness = validate_visualization_session(session,args.sections)
        if readiness:
            print(json.dumps({'valid':False,'stage':'analysis/visualization',
                              'actions':args.sections,'issues':readiness},default=str,indent=2))
            return 1
        reports = []
        for section in args.sections:
            if section not in session.sections:
                raise ValueError(f"Unknown analysis section: {section}")
            if section != "time_window":
                session.configure(section, enabled=True)
            with redirect_stdout(sys.stderr):
                outcome = session.run(section)
            reports.append({"section": section, "state": outcome.state.value, "message": outcome.message, "report_status":outcome.metadata.get("report_status"), "report_error":outcome.metadata.get("report_error"),"movie_status":outcome.metadata.get("movie_status"),"deliverable_status":outcome.metadata.get("deliverable_status")})
            if outcome.state.value != "completed" and outcome.metadata.get('movie_status') != 'unavailable':
                break
        print(json.dumps({"results": reports,"profile":str(session.artifacts.require("results_dir")),
                          "numerical_status":"completed" if reports and all(row['state']=='completed' or row.get('movie_status')=='unavailable' for row in reports) else "failed",
                          "completeness":session.artifacts.require('source_dataset').get('status','unknown'),
                          "deliverable_status":"incomplete" if any(row.get('report_status')=='incomplete' or row.get('deliverable_status')=='incomplete' for row in reports) else "complete" if any(row.get('report_status')=='complete' for row in reports) else "not_requested"},indent=2))
        return 0 if reports and all(row["state"] == "completed" and row.get("report_status") != "incomplete" for row in reports) else 1
    if args.config:
        preset, config = load_config(args.config)
        if args.data is not None:
            from .paths import resolve_local_path
            config.setdefault("project", {})["data_path"] = resolve_local_path(args.data,Path.cwd(),field='project.data_path')
            if hasattr(config,'origins'):config.origins['project.data_path']='cli_override'
        if args.command in {"inspect", "process", "process-batch"}:
            from .processing import resolve_processing_paths
            config = resolve_processing_paths(config, args.config)
    else:
        from .config import ConfigValues
        preset, config = args.preset, ConfigValues()
    project = config.setdefault("project", {})
    for name in ("data", "experiment", "variant"):
        value = getattr(args, name)
        if value is not None:
            key="data_path" if name == "data" else name
            if name=='data':
                from .paths import resolve_local_path
                value=resolve_local_path(value,Path.cwd(),field='project.data_path')
            project[key]=value
            if hasattr(config,'origins'):config.origins['project.'+key]='cli_override'
    if args.command == "inspect":
        from .inspection import inspect_layout
        report = inspect_layout(project.get("data_path", ""), config=config)
        print(json.dumps(report, indent=2))
        return 0 if report["valid"] else 1
    if args.command in {"process", "process-batch"}:
        from .processing import create_processing_session, PROCESSING_SECTIONS
        from .inspection import inspect_layout
        from .config import save_config
        if args.command == 'process-batch' and args.ob_recipes:
            config.setdefault('batch', {})['ob_recipe_map'] = str(Path(args.ob_recipes).expanduser().resolve())
        session = create_processing_session(preset, config)
        if args.sections is None:
            args.sections = ["project"] if args.command == "process" else []
            if session.section_config("corrections").get("enabled", True):
                args.sections.append("corrections")
            if session.section_config("background").get("enabled", False):
                args.sections.append("background")
            args.sections.extend(["images", "average"])
        if set(args.sections) - PROCESSING_SECTIONS:
            raise ValueError("Processing actions cannot include analysis/visualization sections.")
        from .preflight import preflight_processing
        readiness = preflight_processing(preset,config,args.sections,
            experiments=args.experiments if args.command == "process-batch" else None)
        if not readiness["valid"] or (args.validate_only and args.command == "process"):
            print(json.dumps(readiness,default=str,indent=2))
            return 0 if readiness["valid"] else 1
        def save_main_config(target):
            target = Path(target).expanduser().resolve()
            resumed = args.config and Path(args.config).expanduser().resolve() == target
            if target.exists() and not resumed and not args.replace_config_with_backup:
                raise FileExistsError(f"CONFIG_EXISTS: {target}; load/resume it with --config, or use --replace-config-with-backup.")
            return save_config(target,preset,session.config,backup=target.exists() and not resumed,portable=True)
        if args.command == "process-batch":
            try:
                with redirect_stdout(sys.stderr):
                    report = validate_batch(project["data_path"], args.experiments, preset=preset,
                                            config=session.config, sections=args.sections)
            except (ValueError, OSError) as exc:
                readiness["valid"] = False
                readiness["issues"].append({"code": getattr(exc, "code", "BATCH_ADMISSION_FAILED"),
                                            "message": str(exc), "severity": "error"})
                readiness["next_actions"].append(str(exc))
                print(json.dumps(readiness, default=str, indent=2))
                return 1
            if args.validate_only or not report.valid:
                readiness["valid"] = report.valid
                readiness["batch_validation"] = {"common_errors": report.common_errors,
                                                  "rows": [asdict(row) for row in report.rows]}
                readiness["next_actions"].extend(report.common_errors)
                readiness["next_actions"].extend(row.message for row in report.rows if not row.valid)
                print(json.dumps(readiness, default=str, indent=2))
                return 0 if report.valid else 1
            main_config = Path(report.proposal_root)
            from .proposal_paths import analysis_root_for_proposal
            save_main_config(analysis_root_for_proposal(main_config) / "lumacam_pipeline.ini")
            with redirect_stdout(sys.stderr):
                summary = run_batch(project["data_path"], args.experiments, preset=preset,
                                    config=session.config, sections=args.sections, batch_name=args.name)
            from .handover import MANIFEST
            publishes = bool(set(args.sections) & {"images", "average"})
            print(json.dumps({"failed": summary.failed_count,"incomplete_count":summary.incomplete_count,
                              "numerical_status":"failed" if summary.failed_count else "completed",
                              "completeness":"complete" if summary.inventory_complete else "incomplete",
                              "experiments":[{"experiment":row.experiment,"status":row.status,
                                              "result_dir":str(row.results_dir),
                                              "publication":_publication(row.results_dir / MANIFEST)
                                              if publishes and row.status in {"completed","skipped","incomplete"} else None}
                                             for row in summary.results],
                              "deliverable_status":"incomplete" if summary.report_error else "complete" if session.config.get('reports',{}).get('enabled',True) else "not_requested",
                              "status_path": str(summary.status_path),"report_error": summary.report_error}, indent=2))
            return summary.exit_code
        reports = []
        for section in args.sections:
            with redirect_stdout(sys.stderr):
                outcome = session.run(section)
            reports.append({"section": section, "state": outcome.state.value, "message": outcome.message, "report_status":outcome.metadata.get("report_status"), "report_error":outcome.metadata.get("report_error")})
            if outcome.state.value != "completed":
                break
            if section == "project":
                save_main_config(Path(session.artifacts.require("analysis_root")) / "lumacam_pipeline.ini")
        inventory=session.artifacts.get('source_inventory') or {}
        print(json.dumps({"results": reports, "processed_dataset": str(session.artifacts.get("processed_dataset_path", "")),
                          "publication": _publication(session.artifacts.get("processed_dataset_path")),
                          "numerical_status":"completed" if reports and all(row['state']=='completed' for row in reports) else "failed",
                          "completeness":inventory.get('status','unknown'),"source_inventory":inventory,
                          "deliverable_status":"incomplete" if any(row.get('report_status')=='incomplete' for row in reports) else "complete" if any(row.get('report_status')=='complete' for row in reports) else "not_requested"},default=str,indent=2))
        if not reports or any(row["state"] != "completed" or row.get("report_status") == "incomplete" for row in reports):
            return 1
        return 3 if inventory.get("status") == "incomplete" else 0
    session = create_session(preset, config)
    if args.command == "status":
        print(json.dumps(session.summary(), indent=2))
        return 0
    if args.command == "batch":
        batch_values = config.pop("batch", {})
        experiments = args.experiments or batch_values.get("experiments", ())
        sections = args.sections or batch_values.get("sections", DEFAULT_BATCH_SECTIONS)
        report = validate_batch(
            project.get("data_path", ""),
            experiments,
            preset=preset,
            config=config,
            sections=sections,
        )
        print(
            json.dumps(
                {
                    "valid": report.valid,
                    "common_errors": list(report.common_errors),
                    "sections": list(report.sections),
                    "experiments": [
                        {**asdict(row), "result_dir": str(row.result_dir)} for row in report.rows
                    ],
                },
                indent=2,
            )
        )
        if not report.valid:
            return 1
        if args.validate_only:
            return 0
        summary = run_batch(
            project.get("data_path", ""),
            experiments,
            preset=preset,
            config=config,
            sections=sections,
            batch_name=args.name or batch_values.get("name", ""),
            overwrite=args.overwrite,
        )
        print(f"Batch status: {summary.status_path}")
        if summary.report_error:
            print(summary.report_error)
        return summary.exit_code
    exit_code = 0
    for section_id in args.sections:
        outcome = session.run(section_id)
        print(f"{section_id}: {outcome.state.value}: {outcome.message}")
        if outcome.state.value == "failed":
            exit_code = 1
            break
    return exit_code


@beam_operation
def main(argv=None):
    try:
        return _main(argv)
    except (ValueError, OSError, KeyError, RuntimeError, TypeError, configparser.Error) as exc:
        print(json.dumps({"error": type(exc).__name__, "message": str(exc)}))
        return 1
