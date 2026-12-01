"""Validation and resumable sequential execution for LumaCam experiment batches."""

from __future__ import annotations

from .beam_warnings import beam_operation

import configparser
import csv
from copy import deepcopy
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
from .proposal_paths import analysis_root_for_proposal, proposal_root_for_layout

from pathlib import Path
import re
from contextlib import redirect_stderr, redirect_stdout
from typing import Callable, Iterable, Mapping

import numpy as np
import tifffile

from . import backends
from .background import (
    background_frame_count,
    background_source as resolve_background_source,
    effective_background_settings,
    shared_background_path,
)
from .beam_log_reference import (
    PROVENANCE_KEY, authoritative_beam_log_record, session_beam_log_record, verify_beam_log_record,
)
from .config import save_config
from .layout import discover_dataset, find_layout_root, list_experiments, resolve_experiment_name
from .presets import create_session
from . import ob_footprint_io as footprint
from .prepared_inputs import (uses_prepared_ob, validate_prepared_ob, prepared_ob_integral,
    is_v3, correction_contract_options, prepared_normalization, write_prepared_normalization,
    _source_records, validate_processing_correction_inputs, input_content_records)
from .prepared_inputs import reference_preparation_identity,first_background_sources
from . import dose_normalization as dose_contract
from .prepared_inputs import validate_prepared_beam_basis,reference_clipping_contract,effective_prepared_reference_identity
from .time_contract import ContractError
from .result_layout import average_filename, named_directory, result_directory, shared_directory, snapshot_path
from .section import SectionState
from .modes import LEGACY_MODE_ALIASES
from .white_spots import effective_image_settings


BATCH_SECTION_LABELS = {
    "project": "Discover project data",
    "corrections": "Corrections using shared reference/OB",
    "background": "Background correction",
    "images": "Load processed images",
    "average": "Write average TIFF",
    "image_measurements": "Measure image ROI",
    "nci_plating_metrics": "Calculate NCI plating metrics",
    "photon_hyperspectral": "Build photon-count cube",
    "electrochemistry": "Load electrochemistry",
    "synchronization": "Synchronize images and electrochemistry",
    "event_detection": "Detect electrochemistry events",
    "selection": "Select representative images",
    "image_plot": "Save representative image panel",
    "individual_image_plots": "Save every image as an individual figure",
    "combined_plot": "Save combined electrochemistry/image plot",
    "nci_event_outputs": "Save established NCI event outputs",
    "image_video": "Export image video",
    "combined_video": "Export synchronized video",
}

BATCH_SECTION_ORDER = tuple(BATCH_SECTION_LABELS)
DEFAULT_BATCH_SECTIONS = (
    "corrections",
    "images",
    "average",
    "individual_image_plots",
)

_PREREQUISITES = {
    "corrections": ("project",),
    "background": ("corrections",),
    "images": ("project",),
    "average": ("images",),
    "image_measurements": ("images",),
    "nci_plating_metrics": ("images",),
    "photon_hyperspectral": ("project",),
    "electrochemistry": ("project",),
    "synchronization": ("images", "image_measurements", "electrochemistry"),
    "event_detection": ("images", "electrochemistry"),
    "selection": ("images",),
    "image_plot": ("selection",),
    "individual_image_plots": ("images",),
    "combined_plot": ("images", "image_measurements", "electrochemistry"),
    "nci_event_outputs": ("images", "image_measurements", "selection"),
    "image_video": ("images",),
    "combined_video": ("images", "electrochemistry"),
}


@dataclass(frozen=True)
class BatchValidationRow:
    experiment: str
    valid: bool
    message: str
    run_count: int
    image_count: int
    result_dir: Path
    input_signature: str
    setup_like: bool = False


@dataclass(frozen=True)
class BatchValidationReport:
    proposal_root: Path
    layout_root: Path
    sections: tuple[str, ...]
    rows: tuple[BatchValidationRow, ...]
    common_errors: tuple[str, ...] = ()

    @property
    def valid(self):
        return not self.common_errors and bool(self.rows) and all(row.valid for row in self.rows)


@dataclass(frozen=True)
class BatchJobResult:
    experiment: str
    status: str
    message: str
    failed_section: str
    started_at: str
    finished_at: str
    config_path: Path
    results_dir: Path
    recipe_hash: str


@dataclass(frozen=True)
class BatchRunSummary:
    batch_name: str
    batch_dir: Path
    recipe_path: Path
    status_path: Path
    log_path: Path
    results: tuple[BatchJobResult, ...]
    report_error: str = ""

    @property
    def inventory_complete(self):
        return bool(self.results) and all(row.status in {"completed", "skipped"} for row in self.results)

    @property
    def exit_code(self):
        if self.report_error or self.failed_count:
            return 1
        return 0 if self.inventory_complete else 3

    @property
    def failed_count(self):
        return sum(result.status == "failed" for result in self.results)

    @property
    def incomplete_count(self):
        return sum(result.status == "incomplete" for result in self.results)


@dataclass(frozen=True)
class SharedPreparationResult:
    proposal_root: Path
    ob_experiment: str
    background_experiment: str
    reference_source_path: Path
    prepared_reference_path: Path
    reference_tiff_count: int
    reference_beam_integral_per_minute: float | None
    background_source_path: Path | None
    corrected_background_dir: Path | None
    prepared_background_path: Path | None
    background_source_tiff_count: int
    background_tiff_count: int
    metadata_path: Path
    reused_background_cache: bool


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _jsonable(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _digest(payload):
    encoded = json.dumps(_jsonable(payload), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _file_sha256(path):
    digest=hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda:handle.read(1024*1024),b""):
            digest.update(block)
    return digest.hexdigest()


def _dose_execution_basis(config):
    settings = config.get('corrections', {})
    footprint_recipe = settings.get('ob_footprint_recipe')
    if not dose_contract.active(config) and not footprint_recipe:
        return None
    payload={'contract':dose_contract.DOSE_CONTRACT,'target':settings.get('reference_beam_integral_per_minute')}
    if footprint_recipe:
        _, payload['ob_footprint_recipe'] = footprint.recipe_inputs(footprint_recipe)
    for role,value in (('reference',settings.get('prepared_reference_path')),
                       ('background',shared_background_path(config.get('background',{})) if config.get('background',{}).get('enabled') else None)):
        if value:
            path=Path(value)
            payload[role]={suffix:_file_sha256(str(path)+suffix) if Path(str(path)+suffix).is_file() else None
                           for suffix in ('','.validity.npz','.normalization.json',*(footprint.FOOTPRINT_SUFFIXES if footprint_recipe and role=='reference' else ())) }
    return payload


def _consumed_prepared_inputs_match(root, config, inventory, *, sections=None):
    """Corroborate prepared bytes against actual-read/publication evidence.

    Older sentinels could hash a replacement after publication. Their later
    basis alone is therefore insufficient, even when it matches today's input.
    Manifest dependencies resolve against the current result root so a verified
    relocation need not use the old absolute paths retained in the inventory.
    """
    from .handover import MANIFEST, dependency_path
    root=Path(root)
    settings=config.get('corrections',{})
    selected=[]
    if ((sections is None or 'corrections' in sections)
            and settings.get('reference_enabled') is not False and uses_prepared_ob(settings)):
        selected.append(settings.get('prepared_reference_path'))
    if (sections is None or 'background' in sections) and config.get('background',{}).get('enabled'):
        selected.append(shared_background_path(config.get('background',{})))
    expected={}
    if settings.get("ob_footprint_recipe") and (sections is None or 'corrections' in sections):
        try:
            _, records = footprint.recipe_inputs(settings["ob_footprint_recipe"])
            local_reference = root / "processing/effective_reference.tiff"
            footprint.read_artifact(local_reference)
            records.extend(footprint.artifact_records(local_reference))
        except (OSError, ValueError):
            return False
        expected.update({row['path']: row['sha256'] for row in records})
    for value in selected:
        if value:
            for suffix in ('','.validity.npz','.normalization.json',*footprint.FOOTPRINT_SUFFIXES):
                path=Path(str(value)+suffix).expanduser().resolve()
                if path.is_file():expected[str(path)]=_file_sha256(path)
    if not expected:
        return True
    records=[]
    def visit(value):
        if isinstance(value,dict):
            for key,item in value.items():
                if key=='source_content_records' and isinstance(item,list):records.extend(item)
                elif isinstance(item,(dict,list)):visit(item)
        elif isinstance(value,list):
            for item in value:visit(item)
    visit(inventory)
    try:
        manifest=root/MANIFEST
        if manifest.is_file():
            for record in json.loads(manifest.read_text())['source_dependencies']:
                records.append({**record,'path':str(dependency_path(root,record))})
        observed={path:set() for path in expected}
        for record in records:
            path=str(Path(record['path']).expanduser().resolve())
            if path in observed:observed[path].add(record['sha256'])
        return all(observed[path]=={digest} for path,digest in expected.items())
    except (OSError,ValueError,KeyError,TypeError):
        return False


def _verify_admitted_basis(config, admitted):
    if _dose_execution_basis(config)!=admitted:
        raise ContractError('SOURCE_CONTENT_CHANGED',
            'Prepared OB/BG inputs changed after batch admission; completion is blocked. '
            'Preserve this result and choose stable inputs and a new Analysis name.')


def _safe_batch_name(name, variant=""):
    value = str(name or "").strip() or f"batch_{variant or 'images'}"
    value = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._-")
    if not value:
        raise ValueError("Batch name is blank after removing unsafe characters.")
    return value


def is_setup_experiment(name):
    """Flag likely setup data for GUI filtering; explicit selection remains allowed."""

    value = str(name).casefold()
    return (
        value in {"migration", "migrations", "summed"}
        or value.startswith(("test", "text", "focus"))
        or "_ob" in value
        or "_bg" in value
        or "openbeam" in value
        or "open_beam" in value
    )


def normalize_batch_sections(sections: Iterable[str]):
    requested = {str(section).strip() for section in sections if str(section).strip()}
    unknown = requested.difference(BATCH_SECTION_ORDER)
    if unknown:
        raise ValueError(f"Unknown batch section(s): {sorted(unknown)}")
    if not requested:
        raise ValueError("Select at least one batch processing section.")
    requested.add("project")
    pending = list(requested)
    while pending:
        section = pending.pop()
        for prerequisite in _PREREQUISITES.get(section, ()):
            if prerequisite not in requested:
                requested.add(prerequisite)
                pending.append(prerequisite)
    return tuple(section for section in BATCH_SECTION_ORDER if section in requested)


def _proposal_paths(data_path, config=None):
    if (config or {}).get("layout", {}).get("images_pattern"):
        root = Path(data_path).expanduser().resolve()
        return root, root
    layout_root = find_layout_root(data_path)
    if layout_root is None:
        raise ValueError(f"No supported LumaCam proposal layout found around: {data_path}")
    proposal_root = (
        proposal_root_for_layout(layout_root)
    )
    return proposal_root.resolve(), layout_root.resolve()


def discover_batch_experiments(data_path, *, hide_setup=True, filter_text="", config=None):
    """Return experiment names for an explicit GUI selection list."""

    _, layout_root = _proposal_paths(data_path, config)
    query = str(filter_text or "").strip().casefold()
    names = []
    from .inspection import mapped_experiments
    available = mapped_experiments(config) if (config or {}).get("layout", {}).get("images_pattern") else list_experiments(layout_root)
    for name in available:
        if hide_setup and is_setup_experiment(name):
            continue
        if query and query not in name.casefold():
            continue
        names.append(name)
    return names


def _parse_kinds(value):
    if isinstance(value, str):
        return tuple(part.strip() for part in value.replace(";", ",").split(",") if part.strip())
    return tuple(value or ("final",))


def _path_signature(paths):
    records = []
    for path in sorted({Path(path).resolve(strict=False) for path in paths}):
        try:
            stat = path.stat()
            records.append((str(path), stat.st_size, stat.st_mtime_ns))
        except OSError:
            records.append((str(path), None, None))
    return _digest(records)


def _experiment_override(config, experiment, overrides):
    merged = deepcopy(config)
    for section, values in (overrides or {}).get(experiment, {}).items():
        merged.setdefault(section, {}).update(values)
    return merged


def _batch_row_config(config, experiment, overrides, data_path, sections):
    """Construct the identical actual row config for gates, planning and run."""
    values=_experiment_override(config,experiment,overrides)
    base = config.get("corrections", {})
    override = (overrides or {}).get(experiment, {}).get("corrections", {})
    if ("ob_footprint_recipe" in override and override["ob_footprint_recipe"] != base.get("ob_footprint_recipe")
            and base.get("reference_dir") and "prepared_reference_path" not in override):
        values["corrections"]["reference_input_mode"] = "raw"
        values["corrections"].pop("prepared_reference_path", None)
    values.setdefault('project',{}).update(data_path=str(Path(data_path).expanduser()),
        experiment=experiment,result_root='')
    for section in sections:
        if section!='project':values.setdefault(section,{})['enabled']=True
    return values


def _historical_inactive_none_rows(report, config, overrides, data_path, preset, hash_config):
    """Retain only a proved old inactive recipe's inert explicit None.

    The original producer inserted this key while newer producers retain its
    absence. An exact historical whole-recipe/job hash proves this single-key
    equivalence per row; neither the base config nor other rows are changed.
    """
    key='reference_beam_integral_per_minute'
    if not is_v3(config) or dose_contract.active(config) or key in config.get('corrections',{}):
        return {}
    historical={**hash_config,'corrections':{**hash_config.get('corrections',{}),key:None}}
    recipe=_digest({'preset':preset,'config':historical,'sections':report.sections})
    admitted={}
    for row in report.rows:
        candidate=_batch_row_config(config,row.experiment,overrides,data_path,report.sections)
        if dose_contract.active(candidate) or key in candidate.get('corrections',{}):
            continue
        try:
            settings=json.loads((row.result_dir/'processing/recipes.json').read_text())['corrections']['settings']
            if key not in settings or settings[key] is not None:
                continue
            job=_digest({'recipe_hash':recipe,'input_signature':row.input_signature,
                'override_hash':_digest((overrides or {}).get(row.experiment,{}))})
            for path in (row.result_dir/'processing').glob('batch_*.json'):
                saved=json.loads(path.read_text())
                if (saved.get('status') in {'completed','incomplete'}
                        and saved.get('recipe_hash')==recipe and saved.get('job_hash')==job):
                    admitted[row.experiment]=recipe
                    break
        except (OSError,ValueError,KeyError,TypeError):
            continue
    return admitted


def _protect_batch_row(row, identity=None):
    try:
        dose_contract.protect_directory(row.result_dir,identity)
    except ContractError as exc:
        message=str(exc).removeprefix(exc.code+': ')
        raise ContractError(exc.code,f'{row.experiment} ({row.result_dir}): {message}',**exc.details) from exc


def _common_validation_errors(config, sections, variant, *, check_echem=True):
    errors = []
    if "images" in sections and config.get("images", {}).get("white_spot_enabled", False):
        errors.append("WHITE_SPOT_FILTER_RETIRED: Disable retired white-spot replacement for new processing.")
    corrections = config.get("corrections", {})
    if "corrections" in sections:
        prepared_mode = uses_prepared_ob(corrections)
        paths = [("Beam history", "beamhistory_path")]
        if prepared_mode:
            prepared = str(corrections.get("prepared_reference_path", "") or "").strip()
            if prepared:
                try:
                    validate_prepared_ob(prepared, allow_dose_contract=dose_contract.active(config))
                except (OSError, ValueError, tifffile.TiffFileError) as exc:
                    errors.append(str(exc))
        else:
            paths.extend((("Reference/OB", "reference_dir"),
                          ("Reference beam history", "reference_beamhistory_path")))
        for label, key in paths:
            value = str(corrections.get(key, "") or "").strip()
            if value and not Path(value).expanduser().exists():
                errors.append(f"{label} path does not exist: {value}")
        reference = "" if prepared_mode else str(corrections.get("reference_dir", "") or "").strip()
        if reference:
            try:
                candidates = _reference_source_files(reference,
                    str(corrections.get("file_filter") or variant),
                    str(corrections.get("reference_final_subfolder", "final")))
            except (OSError, ValueError) as exc:
                candidates = []
                errors.append(f"Reference/OB selection failed: {exc}")
            if not candidates:
                errors.append(
                    f"Reference/OB contains no individual TIFF products for variant {variant!r}: {reference}"
                )
    if check_echem and "electrochemistry" in sections:
        value = str(config.get("electrochemistry", {}).get("path", "") or "").strip()
        if not value:
            errors.append("Electrochemistry is selected but its path is blank.")
        elif not Path(value).expanduser().exists():
            errors.append(f"Electrochemistry path does not exist: {value}")
    if "background" in sections:
        try:
            background_config = config.get("background", {})
            background = shared_background_path(background_config)
            if background and not Path(background).expanduser().exists():
                errors.append(f"Background path does not exist: {background}")
            if not background or not Path(background).expanduser().is_file():
                background_frame_count(background_config)
        except ValueError as exc:
            errors.append(str(exc))
    return tuple(errors)


@beam_operation
def validate_batch(
    data_path,
    experiments,
    *,
    preset="nci_images_only",
    config=None,
    sections=DEFAULT_BATCH_SECTIONS,
    experiment_overrides=None,
):
    """Validate selected experiments and shared inputs without creating outputs."""

    if getattr(config,'migration_required',False):
        raise ValueError('MIGRATION_REQUIRED: Review migration_preview and explicitly migrate the legacy configuration before revised batch actions.')
    proposal_root, layout_root = _proposal_paths(data_path, config)
    normalized_sections = normalize_batch_sections(sections)
    base_config = deepcopy(config or {})
    if is_v3(base_config):
        from .catalog import require_valid_config
        from .preflight import validate_action_settings
        require_valid_config(base_config,actions=normalized_sections,
            role=base_config.get("workflow",{}).get("role"))
        issues=validate_action_settings(base_config,normalized_sections,base_config.get("workflow",{}).get("role"))
        if issues:
            raise ValueError(" | ".join(f"{row['code']}: {row['message']}" for row in issues))
    project = base_config.setdefault("project", {})
    project["data_path"] = str(data_path)
    variant = str(project.get("variant", "") or "").strip()
    from .inspection import mapped_experiments, discover_for_config
    available = mapped_experiments(base_config) if base_config.get("layout", {}).get("images_pattern") else list_experiments(layout_root)
    requested = []
    for experiment in experiments:
        resolved = resolve_experiment_name(experiment, available)
        if resolved not in requested:
            requested.append(resolved)
    if not requested:
        raise ValueError("Select at least one experiment for batch processing.")
    if experiment_overrides is None:
        from .config import footprint_batch_overrides

        experiment_overrides = footprint_batch_overrides(base_config, requested)

    common_errors = _common_validation_errors(
        base_config,
        normalized_sections,
        variant,
        check_echem=not bool(experiment_overrides),
    )
    reference_shape = None
    reference_settings = base_config.get("corrections", {})
    reference_value = str(reference_settings.get(
        "prepared_reference_path" if uses_prepared_ob(reference_settings) else "reference_dir", ""
    ) or "").strip()
    if "corrections" in normalized_sections and reference_value and not common_errors:
        reference_settings = base_config.get("corrections", {})
        reference_files = _reference_source_files(reference_value,
            str(reference_settings.get("file_filter") or variant),
            str(reference_settings.get("reference_final_subfolder", "final")))
        if reference_files:
            try:
                with tifffile.TiffFile(reference_files[0]) as tif:
                    reference_shape = tuple(tif.pages[0].shape)
                if len(reference_shape) != 2:
                    common_errors = common_errors + (
                        f"Reference/OB TIFF must be 2D; got shape {reference_shape}.",
                    )
            except Exception as exc:
                common_errors = common_errors + (
                    f"Cannot read reference/OB TIFF {reference_files[0]}: {exc}",
                )
    rows = []
    for experiment in requested:
        row_config = _batch_row_config(base_config, experiment, experiment_overrides,data_path,normalized_sections)
        row_project = row_config.get("project", {})
        row_variant = str(row_project.get("variant", variant) or "").strip()
        try:
            if "electrochemistry" in normalized_sections:
                echem_value = str(
                    row_config.get("electrochemistry", {}).get("path", "") or ""
                ).strip()
                if not echem_value:
                    raise ValueError("Electrochemistry is selected but its path is blank.")
                if not Path(echem_value).expanduser().exists():
                    raise ValueError(f"Electrochemistry path does not exist: {echem_value}")
            row_config.setdefault("project", {})["data_path"] = str(data_path)
            row_config["project"]["experiment"] = experiment
            if is_v3(row_config):
                from .preflight import preflight_processing
                readiness=preflight_processing(preset,row_config,normalized_sections)
                if not readiness["valid"]:
                    raise ValueError(" | ".join(f"{row['code']}: {row['message']}" for row in readiness["issues"]
                        if row.get("severity","error")=="error"))
            dataset = discover_for_config(row_config, experiment=experiment, variant=row_variant or None)
            if base_config.get("workflow", {}).get("role") == "processing":
                from .processing import PROCESSING_SECTIONS
                invalid = set(normalized_sections) - PROCESSING_SECTIONS
                if invalid:
                    raise ValueError(f"Analysis/visualization steps do not belong in a processing batch: {sorted(invalid)}")
            products = dataset.image_products(
                variant=row_variant or None,
                kinds=_parse_kinds(row_project.get("product_kinds", "final")),
                include_aggregates=False,
            )
            if not products:
                raise ValueError(f"No matching per-run TIFF products for variant {row_variant!r}.")
            from .preflight import validate_camera_hot_pixel_scope
            camera = validate_camera_hot_pixel_scope(row_config, dataset=dataset, products=products)
            if row_config.get("workflow", {}).get("role") == "processing":
                if len({product.variant for product in products}) > 1:
                    raise ValueError("Select one image variant before processing.")
                from .processing import available_beamhistory
                beam_active=(dose_contract.active(row_config) if is_v3(row_config) else
                    available_beamhistory(row_config.get("corrections", {}).get("beamhistory_path")))
                if "corrections" in normalized_sections and beam_active:
                    from .inspection import processing_layout
                    runs = processing_layout(dataset, products)["runs"]
                    timing=correction_contract_options(row_config)
                    missing = [run["name"] for run in runs
                               if not backends.nci_data().get_run_exposure_windows(run,
                                   **({'scientific_policy':'v3','source_timezone':timing['acquisition_timezone'],
                                       'dst_folds':timing['acquisition_folds']} if is_v3(row_config) else {}))]
                    if missing:
                        raise ValueError(f"Beam correction requires timing metadata; missing: {missing}")
            # V3 preflight decoded the selected inventory and applied its partial
            # policy. An excluded first acquisition cannot establish the shape.
            first = readiness['successful_sources'][0] if is_v3(row_config) else products[0].path
            with tifffile.TiffFile(first) as tif:
                shape = tif.pages[0].shape
            if len(shape) != 2:
                raise ValueError(f"Expected 2D TIFF products; first image has shape {shape}.")
            if reference_shape is not None and tuple(shape) != tuple(reference_shape):
                raise ValueError(
                    f"Image shape {tuple(shape)} does not match shared reference/OB "
                    f"shape {tuple(reference_shape)}."
                )
            metadata_files = []
            for run in dataset.runs:
                if run.metadata_dir and run.metadata_dir.is_dir():
                    metadata_files.extend(run.metadata_dir.glob("*.json"))
            signature = _path_signature([product.path for product in products] + metadata_files)
            if dose_contract.active(row_config):
                selected=[Path(product.path) for product in products]
                support=[Path(str(path)+suffix) for path in selected for suffix in ('.validity.npz','.count_windows.json')]
                beam_inputs=_input_files(row_config.get('corrections',{}).get('beamhistory_path',''))
                paths=selected+[path for path in support if path.is_file()]+metadata_files+beam_inputs
                def relative_input(path):
                    try:return str(Path(path).relative_to(dataset.proposal_root))
                    except (ValueError,TypeError):return Path(path).name
                signature=_digest({'contract':dose_contract.DOSE_CONTRACT,
                    'grouping':row_config.get('corrections',{}).get('n_tpx_per_image',30),
                    'inputs':sorted((relative_input(path),_file_sha256(path)) for path in paths)})
            if row_config.get("corrections", {}).get("ob_footprint_recipe") and "corrections" in normalized_sections:
                correction_inputs = validate_processing_correction_inputs(row_config, dataset, products)
                background_settings = row_config.get("background", {})
                shared_bg = shared_background_path(background_settings) if background_settings.get("enabled") else None
                signature = _digest({"samples": signature, "reference": correction_inputs["reference_identity"],
                    "sample_content": input_content_records([("raw_sample", product.path) for product in products]),
                    "background_content": input_content_records([("prepared_background", shared_bg)])})
            from .preflight import automatic_camera_mask_enabled
            if "images" in normalized_sections and automatic_camera_mask_enabled(row_config):
                from .automatic_camera_mask import ALGORITHM_ID
                from .handover import camera_source_description
                from .camera_hot_pixels import SIDECARS
                source_paths = [Path(product.path) for product in products]
                signature = _digest({'previous': signature, 'automatic_mask_policy': ALGORITHM_ID,
                    'inputs': [(camera_source_description(path, dataset.proposal_root or dataset.input_path),
                                camera_source_description(path.resolve(), dataset.proposal_root or dataset.input_path),
                                _file_sha256(path) if path.is_file() else None)
                               for source in source_paths for path in
                               (source, *(Path(str(source) + suffix) for suffix in SIDECARS))]})
            if camera is not None:
                signature = _digest({'input_signature':signature,
                    'camera_hot_pixel_mask_sha256':row_config['images']['camera_hot_pixel_mask_sha256'],
                    'original_sources':camera[1].get('source_content_records', []),
                    'approved_evidence':camera[1]})
            rows.append(
                BatchValidationRow(
                    experiment=dataset.experiment,
                    valid=True,
                    message=f"{len(dataset.runs)} run record(s), {len(products)} TIFF image(s)",
                    run_count=len(dataset.runs),
                    image_count=len(products),
                    result_dir=result_directory(analysis_root_for_proposal(proposal_root), dataset.experiment,
                                                row_variant, row_project.get("analysis_name", "")),
                    input_signature=signature,
                    setup_like=is_setup_experiment(dataset.experiment),
                )
            )
        except Exception as exc:
            rows.append(
                BatchValidationRow(
                    experiment=experiment,
                    valid=False,
                    message=f"{type(exc).__name__}: {exc}",
                    run_count=0,
                    image_count=0,
                    result_dir=result_directory(analysis_root_for_proposal(proposal_root), experiment,
                                                row_variant, row_project.get("analysis_name", "")),
                    input_signature="",
                    setup_like=is_setup_experiment(experiment),
                )
            )
    return BatchValidationReport(
        proposal_root=proposal_root,
        layout_root=layout_root,
        sections=normalized_sections,
        rows=tuple(rows),
        common_errors=common_errors,
    )


def _batch_dir(proposal_root, batch_name, analysis_name=""):
    return named_directory(analysis_root_for_proposal(proposal_root) / "batches" / batch_name, analysis_name)


def _write_recipe(path, preset, config, report, batch_name, recipe_hash):
    parser = configparser.ConfigParser()
    parser["batch"] = {
        "name": batch_name,
        "experiments": json.dumps([row.experiment for row in report.rows]),
        "sections": json.dumps(list(report.sections)),
        "recipe_hash": recipe_hash,
        "updated_at": _now(),
    }
    parser["pipeline"] = {"preset": preset}
    for section, values in config.items():
        encoded = {}
        for key, value in values.items():
            if isinstance(value, (dict, list, tuple)):
                encoded[key] = json.dumps(_jsonable(value))
            elif value is None:
                encoded[key] = ""
            else:
                encoded[key] = str(value)
        parser[section] = encoded
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        parser.write(handle)


_STATUS_FIELDS = (
    "experiment",
    "status",
    "message",
    "failed_section",
    "started_at",
    "finished_at",
    "config_path",
    "results_dir",
    "recipe_hash",
)


def _write_status(path, results):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=_STATUS_FIELDS)
        writer.writeheader()
        for result in results:
            row = asdict(result)
            row["config_path"] = str(row["config_path"])
            row["results_dir"] = str(row["results_dir"])
            writer.writerow(row)


def save_batch_plan(report, *, preset, config, batch_name=""):
    """Persist a validation-only recipe and initial status table."""

    saved_config = deepcopy(config or {})
    saved_project = saved_config.setdefault("project", {})
    if not str(saved_project.get("data_path", "") or "").strip():
        saved_project["data_path"] = str(report.proposal_root)
    saved_project["result_root"] = ""
    variant = str(saved_project.get("variant", "") or "")
    safe_name = _safe_batch_name(batch_name, variant)
    target = _batch_dir(report.proposal_root, safe_name, saved_project.get("analysis_name", ""))
    # Dashboard visibility is recorded but cannot change scientific results.
    recipe_hash = _digest(
        {"preset": preset,
         "config": {key: value for key, value in saved_config.items() if key != "gui"},
         "sections": report.sections}
    )
    recipe = target / "batch_recipe.ini"
    _write_recipe(recipe, preset, saved_config, report, safe_name, recipe_hash)
    (target / "experiment_list.txt").write_text(
        "\n".join(row.experiment for row in report.rows) + "\n", encoding="utf-8"
    )
    initial = tuple(
        BatchJobResult(
            experiment=row.experiment,
            status="pending" if row.valid and not report.common_errors else "invalid",
            message=row.message if row.valid else row.message,
            failed_section="",
            started_at="",
            finished_at="",
            config_path=snapshot_path(row.result_dir),
            results_dir=row.result_dir,
            recipe_hash=recipe_hash,
        )
        for row in report.rows
    )
    _write_status(target / "batch_status.csv", initial)
    return target


def _reference_source_files(reference_path, variant, final_subfolder="final"):
    """Use the same individual inputs as reference loading, including exclusions."""
    from .products import is_all_runs_sum
    reference = Path(reference_path).expanduser().resolve()
    if reference.is_file():
        if is_all_runs_sum(reference):
            raise ValueError(f"All-runs sum is a preview, not an individual OB input: {reference}")
        return [reference]
    module = backends.nci_data()
    layout = module.resolve_nci_experiment(str(reference), final_subfolder=final_subfolder)
    return sorted({Path(path) for run in layout["runs"]
        for path in module._run_image_paths(run, file_filter=variant or None)})


def _input_files(path_value):
    """Return deterministic non-hidden files represented by one path."""

    if path_value is None or not str(path_value).strip():
        return []
    path = Path(path_value).expanduser()
    if path.is_file():
        return [path]
    if not path.is_dir():
        return []
    return [
        candidate
        for candidate in sorted(path.rglob("*"))
        if candidate.is_file()
        and not any(part.startswith(".") for part in candidate.relative_to(path).parts)
    ]


def _reuse_shared(image_path, metadata_path, settings):
    if not image_path.exists() and not metadata_path.exists():
        return False
    if image_path.is_file() and metadata_path.is_file():
        saved = json.loads(metadata_path.read_text(encoding="utf-8"))
        if all(saved.get(key) == value for key, value in settings.items()):
            return True
    if settings.get("dose_execution_contract"):
        raise ContractError("DOSE_CACHE_CONFLICT", "Normalization contract or evidence changed; choose a new Preparation name. Existing shared correction files are preserved.")
    raise ValueError(
        f"Shared corrections at {image_path.parent} use different inputs/settings or are incomplete. "
        "Choose a new Preparation name (Reference set) in Prepare OB/BG files; existing files are preserved."
    )


def _cached_background_inventory(image_path, config):
    """Validate recognized v3 BG evidence; corruption never licenses rebuilding."""
    try:
        beam_active=dose_contract.active(config)
        metadata=prepared_normalization(image_path,role='background',beam_enabled=beam_active)
        validate_prepared_beam_basis(metadata,beam_enabled=beam_active,role='background',
            normalization_compatibility=config.get('background',{}).get('normalization_compatibility')
                or config.get('corrections',{}).get('normalization_compatibility')
                or config.get('shared_setup',{}).get('normalization_compatibility'))
        inventory=metadata['source_inventory']
        selected=inventory['selected_sources'];successful=inventory['successful_sources']
        failed=inventory['failed_sources']
        if (not isinstance(selected,list) or not selected or not isinstance(successful,list)
                or not successful or not isinstance(failed,list)
                or any(not isinstance(path,str) or not path for path in selected+successful)
                or len(set(selected))!=len(selected) or len(set(successful))!=len(successful)
                or not set(successful).issubset(selected)
                or inventory['status'] not in {'complete','incomplete'}
                or bool(failed)!=(inventory['status']=='incomplete')):
            raise ValueError('Malformed background contributor inventory.')
        failed_paths=[]
        for row in failed:
            if (not isinstance(row,dict) or not isinstance(row.get('source'),str)
                    or not row['source'] or not isinstance(row.get('reason'),str)):
                raise ValueError('Malformed background failure inventory.')
            failed_paths.append(row['source'])
        if (len(set(failed_paths))!=len(failed_paths) or set(failed_paths).intersection(successful)
                or set(successful+failed_paths)!=set(selected)):
            raise ValueError('Background contributor slots are inconsistent.')
        return metadata
    except (OSError,ValueError,KeyError,TypeError,AttributeError) as exc:
        raise ContractError('DOSE_CACHE_CONFLICT' if beam_active else 'PREPARED_NORMALIZATION_INVALID',
            'Cached background evidence is invalid or incomplete; choose a new Preparation name. '
            'Existing shared correction files are preserved.') from exc


def _prepare_shared_reference(proposal_root, config, log_path):
    from .processing import prepare_reference_timing
    if not is_v3(config):
        prepare_reference_timing(config)
    corrections = config.setdefault("corrections", {})
    footprint_recipe = corrections.get("ob_footprint_recipe")
    if footprint_recipe and not is_v3(config):
        raise ContractError("OB_FOOTPRINT_POLICY_REQUIRED", "Footprint correction requires scientific policy v3.")
    if uses_prepared_ob(corrections):
        value = str(corrections.get("prepared_reference_path", "") or "").strip()
        if is_v3(config) and value:
            metadata=prepared_normalization(value,role="reference",declaration=corrections.get("prepared_reference_metadata"),beam_enabled=dose_contract.active(config))
            if bool(footprint_recipe) != bool(metadata.get("ob_footprint")):
                raise ContractError("PREPARED_OB_FOOTPRINT_INVALID", "The prepared reference requires a matching active footprint recipe.")
            if footprint_recipe:
                footprint.validate_binding(value, metadata["ob_footprint"], config)
            validate_prepared_beam_basis(metadata,beam_enabled=corrections.get("beam_enabled") is not False and bool(corrections.get("beamhistory_path")),
                normalization_compatibility=corrections.get("normalization_compatibility") or config.get("shared_setup",{}).get("normalization_compatibility"))
        return validate_prepared_ob(value, allow_dose_contract=dose_contract.active(config)) if value else None
    reference_value = str(corrections.get("reference_dir", "") or "").strip()
    if not reference_value:
        corrections.pop("prepared_reference_path", None)
        return None
    reference = Path(reference_value).expanduser().resolve()
    variant = str(corrections.get("file_filter") or config.get("project", {}).get("variant", ""))
    source_files = _reference_source_files(reference, variant,
        str(corrections.get("reference_final_subfolder", "final")))
    if not source_files:
        raise ValueError(f"No individual reference TIFF inputs for variant {variant!r}: {reference}")
    # Exclusions/timing can change without any TIFF changing. Include the
    # sidecars in the cache key so excluded reference counts cannot be reused.
    reference_metadata = []
    if reference.is_dir():
        layout = backends.nci_data().resolve_nci_experiment(
            str(reference),
            final_subfolder=str(corrections.get("reference_final_subfolder", "final")),
        )
        for run in layout["runs"]:
            if run.get("metadata_dir"):
                reference_metadata.extend(Path(run["metadata_dir"]).glob("*.json"))
        if layout.get("layout_type") == "v2":
            for run_name in layout.get("excluded_runs", []):
                reference_metadata.extend(
                    (Path(layout["layout_root"]) / "metadata" / layout["experiment"] / run_name).glob("*.json")
                )
    signature = _path_signature(source_files)
    settings = {
        "input_policy": "individual-runs-only-v1",
        "reference": str(reference),
        "variant": variant,
        "reference_bin_y": int(corrections.get("reference_bin_y", 2)),
        "reference_bin_x": int(corrections.get("reference_bin_x", 2)),
        "reference_final_subfolder": str(corrections.get("reference_final_subfolder", "final")),
        "reference_beamhistory_path": (str(corrections.get("reference_beamhistory_path") or corrections.get("beamhistory_path") or "")
            if dose_contract.active(config) else
            ("" if is_v3(config) else str(corrections.get("reference_beamhistory_path", "") or ""))),
        "reference_beam_integral_per_minute": corrections.get(
            "reference_beam_integral_per_minute"
        ),
        "tpx_time": float(corrections.get("tpx_time", 2)),
        "source_signature": signature,
        "metadata_signature": _path_signature(reference_metadata),
    }
    settings["reference_beamhistory_signature"] = _path_signature(
        _input_files(settings["reference_beamhistory_path"])
    )
    if is_v3(config):
        if not settings["reference_beamhistory_path"]:settings["reference_beam_integral_per_minute"]=None
        settings["scientific_policy"]="v3"
        settings["contract_options"]=correction_contract_options(config)
        settings["allow_partial"]=bool(corrections.get("allow_partial",False))
        settings["source_sha256"]={str(path):_file_sha256(path) for path in source_files}
        settings["source_validity_sha256"]={str(path):_file_sha256(Path(str(path)+".validity.npz"))
            if Path(str(path)+".validity.npz").is_file() else None for path in source_files}
        settings["reference_preparation_contract"]="v3-reference-support-r1"
    source_records = _source_records(reference,config,beam_path=settings["reference_beamhistory_path"] or None,
        file_filter=variant or None,source_role='reference') if is_v3(config) else []
    if dose_contract.active(config):
        settings["dose_execution_contract"] = dose_contract.DOSE_CONTRACT
        settings["dose_normalization"] = dose_contract.basis(settings["reference_beam_integral_per_minute"], source_records)
        settings["count_window_bindings"] = [r.get("count_window_identity") for r in source_records]
        settings["grouping"] = int(corrections.get("n_tpx_per_image",30))
    footprint_plan = None
    if footprint_recipe:
        footprint_plan = footprint.plan_reference(config, reference, beam_path=settings["reference_beamhistory_path"] or None,
            target_dose=settings["reference_beam_integral_per_minute"], file_filter=variant or None, primary_records=source_records)
        settings["ob_footprint_identity"] = footprint_plan.identity
    cache_dir = shared_directory(proposal_root, config)
    cache_path = cache_dir / "ob.tiff"
    metadata_path = cache_dir / "ob_preparation.json"
    if _reuse_shared(cache_path, metadata_path, settings):
        if is_v3(config):
            cached=prepared_normalization(cache_path,role="reference")
            if (bool(footprint_plan) != bool(cached.get("ob_footprint"))
                    or footprint_plan and cached["ob_footprint"].get("identity") != footprint_plan.identity):
                raise ContractError("PREPARED_OB_FOOTPRINT_INVALID", "Cached OB footprint differs from the selected preparation.")
            validate_prepared_beam_basis(cached,beam_enabled=dose_contract.active(config),
                normalization_compatibility=corrections.get("normalization_compatibility"))
            corrections["reference_input_mode"]="prepared"
        corrections["prepared_reference_path"] = str(cache_path)
        return cache_path

    module = backends.nci_data()
    if is_v3(config):
        from .beam_contract import validate_nominal_exposures
        compatibility=({} if dose_contract.active(config) else validate_nominal_exposures(source_records))
    if footprint_plan:
        prepared, loaded = footprint.prepare_reference(config, reference,
            beam_path=settings["reference_beamhistory_path"] or None,
            target_dose=settings["reference_beam_integral_per_minute"], file_filter=variant or None, plan=footprint_plan)
        series = loaded["successful_sources"]
    elif reference.is_file():
        series = [np.asarray(tifffile.imread(reference), dtype=np.float32)]
    else:
        loaded = module.load_reference_image_series(
            str(reference),
            final_subfolder=settings["reference_final_subfolder"],
            dtype=np.float32,
            file_filter=variant or None,
            beamhistory_path=settings["reference_beamhistory_path"] or None,
            reference_beam_integral_per_minute=settings[
                "reference_beam_integral_per_minute"
            ],
            tpx_time=settings["tpx_time"],
            **({"n_tpx_per_image":int(corrections.get("n_tpx_per_image",30))} if is_v3(config) else {}),
            **({"scientific_policy":"v3","allow_partial":bool(corrections.get("allow_partial",False)),
                "return_details":True,**correction_contract_options(config)} if is_v3(config) else {}),
        )
        series=loaded["images"] if is_v3(config) else loaded
    if not series:
        raise ValueError(f"No reference TIFF images found for variant {variant!r}: {reference}")
    if not footprint_plan:
        prepared = module.process_reference_images(
            series,
            bin_y=settings["reference_bin_y"],
            bin_x=settings["reference_bin_x"],
            compute_dtype=np.float32,
            **({"scientific_policy":"v3","return_details":True} if is_v3(config) else {}),
            **({"pixel_states":loaded.get("pixel_states") if reference.is_dir() else [module._reference_pixel_states(reference,series[0])]}
                if is_v3(config) else {}),
        )
    processed=prepared["image"] if is_v3(config) else prepared
    cache_dir.mkdir(parents=True, exist_ok=True)
    footprint_binding = None
    if footprint_plan:
        footprint_binding = footprint.write_artifact(cache_path, prepared)
    else:
        tifffile.imwrite(cache_path, np.asarray(processed, dtype=np.float32))
    if is_v3(config):
        module._save_pixel_validity(cache_path,prepared)
        prepared_dose_evidence = {}
        if dose_contract.active(config):
            executed_contract = loaded[dose_contract.FIELD]
            prepared_dose_evidence = dose_contract.evidence(source_records, executed_contract,
                successful=loaded["successful_sources"], reference=True)
        write_prepared_normalization(cache_path,{"role":"reference","quantity_kind":"normalized_counts"
            if settings["reference_beamhistory_path"] else "reconstructed_counts","unit":dose_contract.UNIT if dose_contract.active(config) else "counts",
            **compatibility,"reference_beam_integral_per_minute":settings["reference_beam_integral_per_minute"],
            "beam_correction_applied":bool(settings["reference_beamhistory_path"]),
            "source_inventory":{key:loaded[key] for key in ("selected_sources","successful_sources","failed_sources","status")}
                if reference.is_dir() else {"selected_sources":[str(reference)],"successful_sources":[str(reference)],"failed_sources":[],"status":"complete"},
            "preparation":prepared["preparation"],"scientific_policy":"v3",
            "reference_identity":footprint_plan.identity if footprint_plan else reference_preparation_identity(config,source_records),
            **({"ob_footprint": footprint_binding} if footprint_binding else {}),
            **prepared_dose_evidence})
        corrections["reference_input_mode"]="prepared"
    metadata_path.write_text(
        json.dumps(
            {**settings, "source_count": len(series), "created_at": _now()},
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(f"{_now()} prepared shared reference: {cache_path}\n")
    corrections["prepared_reference_path"] = str(cache_path)
    return cache_path


def _prepare_reference_integral(config, log_path):
    from .processing import prepare_reference_timing
    if not is_v3(config):
        prepare_reference_timing(config)
    corrections = config.setdefault("corrections", {})
    if is_v3(config) and not dose_contract.active(config):
        # No effective dose target; retain the declared recipe verbatim. Adding
        # an inert None key would make an unchanged no-beam rerun look changed.
        return None
    explicit = corrections.get("reference_beam_integral_per_minute")
    if not is_v3(config) and explicit not in (None, ""):
        return corrections["reference_beam_integral_per_minute"]
    if uses_prepared_ob(corrections):
        value = str(corrections.get("prepared_reference_path", "") or "").strip()
        integral = prepared_ob_integral(value) if value else None
        if is_v3(config) and value:
            declared=prepared_normalization(value,role="reference",declaration=corrections.get("prepared_reference_metadata"),beam_enabled=dose_contract.active(config))
            integral=declared.get("reference_beam_integral_per_minute")
            if explicit is not None and (integral is None or not dose_contract.close(explicit,integral)):
                raise ContractError("REFERENCE_BEAM_BASIS_CONFLICT","Explicit normalization conflicts with the prepared reference.")
        corrections["reference_beam_integral_per_minute"] = integral
        return integral
    reference = str(corrections.get("reference_dir", "") or "").strip()
    experiment_beam = str(corrections.get("beamhistory_path", "") or "").strip()
    reference_beam = str(corrections.get("reference_beamhistory_path") or (experiment_beam if is_v3(config) else "")).strip()
    if not (reference and reference_beam and (experiment_beam or is_v3(config))):
        return explicit
    value = backends.nci_data().compute_reference_beam_integral_per_minute(
        reference,
        reference_beam,
        float(corrections.get("tpx_time", 2)),
        **({"scientific_policy":"v3","file_filter":corrections.get("file_filter") or None,
            "n_tpx_per_image":int(corrections.get("n_tpx_per_image",30)),
            "final_subfolder":str(corrections.get("reference_final_subfolder","final")),
            **correction_contract_options(config)} if is_v3(config) else {}),
    )
    if is_v3(config) and explicit is not None and not dose_contract.close(explicit,value):
        raise ContractError("REFERENCE_BEAM_BASIS_CONFLICT","Explicit normalization conflicts with computed raw-reference basis.")
    corrections["reference_beam_integral_per_minute"] = float(value)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(f"{_now()} shared reference beam integral per minute: {value}\n")
    return value


@beam_operation
def prepare_shared_ob_background(
    data_path,
    ob_experiment,
    background_experiment="",
    *,
    preset="exsitu",
    config=None,
    prepare_background=None,
):
    """Prepare shared OB, optionally also a separate shared BG.

    Explicit first_frames mode needs only OB. Older callers without a mode
    retain the original OB-and-BG preparation behavior.
    """

    values = config if config is not None else {}
    if prepare_background is None:
        background_config = values.get("background", {})
        raw_mode = str(background_config.get("source_mode", "auto") or "auto").strip().lower()
        prepare_background = raw_mode == "auto" or resolve_background_source(background_config) == "shared"
    background_n_images = background_frame_count(values.get("background", {})) if prepare_background else None
    proposal_root, layout_root = _proposal_paths(data_path)
    available = list_experiments(layout_root)
    ob_name = resolve_experiment_name(str(ob_experiment).strip(), available)
    background_name = (resolve_experiment_name(str(background_experiment).strip(), available)
                       if prepare_background else "")
    if prepare_background and ob_name == background_name:
        raise ValueError("OB and background experiments must be different.")

    project = values.setdefault("project", {})
    variant = str(project.get("variant", "") or "").strip()
    if not variant:
        raise ValueError("Select a TIFF variant before preparing shared OB and background.")
    project["data_path"] = str(Path(data_path).expanduser())

    ob_dataset = discover_dataset(data_path, experiment=ob_name, variant=variant)
    background_dataset = discover_dataset(
        data_path, experiment=background_name, variant=variant
    ) if prepare_background else None
    ob_products = ob_dataset.image_products(
        variant=variant, kinds=("final",), include_aggregates=False
    )
    background_products = background_dataset.image_products(
        variant=variant, kinds=("final",), include_aggregates=False
    ) if prepare_background else []
    if not ob_products:
        raise ValueError(f"No per-run OB TIFFs found for {ob_name!r}, variant {variant!r}.")
    if prepare_background and not background_products:
        raise ValueError(
            f"No per-run background TIFFs found for {background_name!r}, variant {variant!r}."
        )
    if is_v3(values):
        from .inspection import processing_layout
        from .beam_contract import validate_nominal_exposures
        ob_records=_source_records(processing_layout(ob_dataset,ob_products),values,
            beam_path=values.get("corrections",{}).get("beamhistory_path"),source_role='reference')
        background_products=background_products[:background_n_images] if prepare_background else []
        bg_records=_source_records(processing_layout(background_dataset,background_products),values,
            beam_path=values.get("corrections",{}).get("beamhistory_path")) if prepare_background else []
        missing_background=[str(product.path) for product in background_products if not product.path.is_file()]
        if missing_background and not (values.get('corrections',{}).get('allow_partial',False)
                and values.get('background',{}).get('allow_partial',False)):
            raise ContractError('DOSE_BACKGROUND_SOURCE_MISSING',
                'Selected background TIFFs are missing; strict shared preparation is blocked before writes. '
                'Restore the selected inputs or explicitly permit both partial correction and partial background preparation.',
                failed_sources=missing_background)
        if not dose_contract.active(values):
            validate_nominal_exposures(ob_records+bg_records)

    reference_source = layout_root / "final" / ob_name
    background_source = layout_root / "final" / background_name
    if not reference_source.is_dir() or (prepare_background and not background_source.is_dir()):
        raise ValueError(
            "Shared OB/background preparation requires a LumaCam proposal with "
            "final/<experiment> folders."
        )

    shared_root = shared_directory(proposal_root, values)
    prepared_background = shared_root / 'background.tiff'
    metadata_path = shared_root / 'preparation.json'
    cached_background = None
    if prepare_background and is_v3(values) and any(path.exists() for path in (
            prepared_background,metadata_path,Path(str(prepared_background)+'.validity.npz'),
            Path(str(prepared_background)+'.normalization.json'))):
        # Check existing scientific cache bytes before even preparing an OB or
        # opening the work tree. Missing cache and damaged cache are distinct.
        cached_background=_cached_background_inventory(prepared_background,values)
        try:
            cached_setup=json.loads(metadata_path.read_text(encoding='utf-8'))
            if (not isinstance(cached_setup,dict)
                    or not isinstance(cached_setup['corrected_background_dir'],str)
                    or not cached_setup['corrected_background_dir'].strip()):
                raise ValueError('Malformed cached preparation inventory.')
        except (OSError,ValueError,KeyError,TypeError) as exc:
            raise ContractError('PREPARED_NORMALIZATION_INVALID',
                'Cached background preparation metadata is invalid; choose a new Preparation name. '
                'Existing shared correction files are preserved.') from exc
    shared_root.mkdir(parents=True, exist_ok=True)
    log_path = shared_root / "preparation.log"
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(
            f"{_now()} preparing OB={ob_name}, background={background_name}, "
            f"variant={variant}\n"
        )

    corrections = values.setdefault("corrections", {})
    corrections["enabled"] = True
    corrections["reference_input_mode"] = "source"
    corrections["reference_dir"] = str(reference_source)
    corrections["file_filter"] = variant
    # The shared routine always uses the same history for OB, BG, and samples.
    # Keep the backend key for compatibility with older single-experiment configs.
    corrections["reference_beamhistory_path"] = (corrections.get("beamhistory_path", "")
        if not is_v3(values) or corrections.get("beam_enabled") is not False else "")
    corrections.pop("prepared_reference_path", None)
    corrections.pop("reference_beam_integral_per_minute", None)
    reference_integral = _prepare_reference_integral(values, log_path)
    prepared_reference = _prepare_shared_reference(proposal_root, values, log_path)
    if prepared_reference is None:
        raise ValueError("Shared OB preparation did not produce a reference image.")
    reference_metadata_path = prepared_reference.parent / "ob_preparation.json"
    try:
        reference_metadata = json.loads(reference_metadata_path.read_text(encoding="utf-8"))
        reference_count = int(reference_metadata.get("source_count", len(ob_products)))
    except (OSError, ValueError, json.JSONDecodeError):
        reference_count = len(ob_products)

    if not prepare_background:
        values.setdefault("shared_setup", {}).update({
            "ob_experiment": ob_name,
            "reference_source_path": str(reference_source),
            "prepared_reference_path": str(prepared_reference),
            "reference_tiff_count": reference_count,
        })
        return SharedPreparationResult(
            proposal_root=proposal_root, ob_experiment=ob_name, background_experiment="",
            reference_source_path=reference_source, prepared_reference_path=prepared_reference,
            reference_tiff_count=reference_count,
            reference_beam_integral_per_minute=(float(reference_integral) if reference_integral is not None else None),
            background_source_path=None, corrected_background_dir=None, prepared_background_path=None,
            background_source_tiff_count=0, background_tiff_count=0,
            metadata_path=reference_metadata_path, reused_background_cache=False,
        )
    background_metadata_files = []
    for run in background_dataset.runs:
        if run.metadata_dir and run.metadata_dir.is_dir():
            background_metadata_files.extend(run.metadata_dir.glob("*.json"))
    background_settings = {
        "background_experiment": background_name,
        "background_source_signature": _path_signature(
            [product.path for product in background_products]
        ),
        "background_metadata_signature": _path_signature(background_metadata_files),
        "beam_history_signature": _path_signature(
            _input_files(corrections.get("beamhistory_path", ""))
        ),
        "prepared_reference_path": str(prepared_reference),
        "reference_beam_integral_per_minute": reference_integral,
        "background_n_images": background_n_images,
        "variant": variant,
    }
    if is_v3(values):
        background_settings.update({"scientific_policy":"v3","contract_options":correction_contract_options(values),
            "reference_clipping":reference_clipping_contract(corrections),
            **({"effective_reference_identity": prepared_normalization(prepared_reference, role="reference")["reference_identity"],
                "reference_footprint_artifacts": input_content_records([("prepared_reference", prepared_reference)])}
                if corrections.get("ob_footprint_recipe") else {}),
            "zero_policy":values.get("background",{}).get("zero_policy","valid"),
            "source_sha256":{str(p.path):(_file_sha256(p.path) if Path(p.path).is_file() else None)
                if dose_contract.active(values) else _file_sha256(p.path) for p in background_products}})
        background_settings['validity_sha256']={str(p.path)+'.validity.npz':_file_sha256(str(p.path)+'.validity.npz')
            for p in background_products if Path(str(p.path)+'.validity.npz').is_file()}
    cache_dir = shared_root
    prepared_background = cache_dir / "background.tiff"
    metadata_path = cache_dir / "preparation.json"
    if dose_contract.active(values):
        reference_basis = prepared_normalization(prepared_reference, role="reference")
        background_settings.update({"dose_execution_contract": dose_contract.DOSE_CONTRACT,
            "dose_normalization": reference_basis[dose_contract.FIELD],
            "effective_reference_identity": effective_prepared_reference_identity(reference_basis, reference_clipping_contract(corrections)),
            "reference_image_sha256": reference_basis["image_sha256"],
            "reference_validity_sha256": reference_basis["validity_sha256"],
            "reference_normalization_sha256": _file_sha256(str(prepared_reference)+".normalization.json"),
            "reference_thickness_um":corrections.get("reference_thickness_um"),
            "quantity_kind":corrections.get("quantity_kind"),
            "background_dose_evidence":dose_contract.frame_records(bg_records,reference_integral,allow_missing=True)})
    reused_background_cache = _reuse_shared(prepared_background, metadata_path, background_settings)
    if reused_background_cache and dose_contract.active(values):
        validate_prepared_beam_basis(cached_background,beam_enabled=True,role="background")
        dose_contract.compatible(reference_basis[dose_contract.FIELD], cached_background.get(dose_contract.FIELD))

    corrected_background_dir = result_directory(cache_dir / "processing" / "work", background_name, variant) / "processing" / "intermediate" / "beam_ob_corrected"
    background_count = 0
    if reused_background_cache:
        if is_v3(values):
            corrected_background_dir=Path(cached_setup['corrected_background_dir'])
            background_count=len(cached_background['source_inventory']['successful_sources'])
        else:
            try:
                background_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                corrected_background_dir = Path(background_metadata["corrected_background_dir"])
                background_count = int(background_metadata["background_tiff_count"])
            except (KeyError,OSError,TypeError,ValueError):
                reused_background_cache=False

    if not reused_background_cache:
        background_config = deepcopy(values)
        # A sample's reviewed camera scope never authorizes masking/preparing a
        # different shared BG experiment. Keep the sample recipe intact.
        background_config.setdefault('images', {}).pop('camera_hot_pixel_mask_path', None)
        background_config['images'].pop('camera_hot_pixel_mask_sha256', None)
        background_config['images']['camera_hot_pixel_enabled'] = False
        background_config.setdefault("background", {})["enabled"] = True
        background_config.setdefault("project", {}).update(
            {
                "data_path": str(Path(data_path).expanduser()),
                "experiment": background_name,
                "variant": variant,
                "result_root": str(cache_dir / "processing" / "work"),
                "analysis_name": "",
                "include_aggregates": False,
            }
        )
        background_config.setdefault("corrections", {}).update(
            {
                "enabled": True,
                "reference_dir": str(reference_source),
                "prepared_reference_path": str(prepared_reference),
                "reference_beam_integral_per_minute": reference_integral,
                "file_filter": variant,
            }
        )
        if is_v3(values):
            background_config["corrections"]["reference_input_mode"]="prepared"
            background_config["background"]["enabled"]=False
        session = create_session(preset, background_config)
        project_outcome = session.run("project")
        if project_outcome.state != SectionState.COMPLETED:
            raise ValueError(f"Background discovery failed: {project_outcome.message}")
        if is_v3(values):
            session.artifacts.put("source_products",background_products,"project")
        correction_outcome = session.run("corrections")
        if correction_outcome.state != SectionState.COMPLETED:
            message=correction_outcome.message.replace('new Analysis name','new Preparation name')
            raise ValueError(f"Background correction failed in shared Preparation {cache_dir}: {message}")
        corrected_background_dir = Path(
            session.artifacts.require("processed_image_dir")
        )
        cache_dir.mkdir(parents=True, exist_ok=True)
        calculation_metadata_path = cache_dir / "background_calculation.json"
        background_details = backends.nci_data().compute_background_image(
            str(corrected_background_dir),
            n_images=background_n_images,
            compute_dtype=np.float32,
            metadata_path=str(calculation_metadata_path),
            **({"scientific_policy":"v3","return_details":True,
                "selected_sources":first_background_sources(session.artifacts.require("correction_result"),background_n_images)[0],
                "unavailable_sources":[row["expected_output"] for row in session.artifacts.require("source_inventory").get("failed_sources",[]) if row.get("expected_output")],
                "allow_partial":bool(values.get("background",{}).get("allow_partial",False)),
                "zero_policy":values.get("background",{}).get("zero_policy","valid")} if is_v3(values) else {}),
        )
        background_image=background_details["image"] if is_v3(values) else background_details
        if is_v3(values):
            basis=session.artifacts.require("normalization_basis")
            backends.nci_data().write_background_image(prepared_background, background_details,
                                                       footprint_binding=basis.get("ob_footprint"))
            write_prepared_normalization(prepared_background,{**basis,"role":"background",
                "quantity_kind":session.artifacts.require("image_quantity")["kind"],
                "source_inventory":{key:background_details[key] for key in ("selected_sources","successful_sources","failed_sources","status")},
                "upstream_inventory":session.artifacts.get("source_inventory",{})})
        if is_v3(values):
            background_count=len(background_details['successful_sources'])
        else:
            tifffile.imwrite(prepared_background, np.asarray(background_image, dtype=np.float32))
            try:
                calculation_metadata = json.loads(
                    calculation_metadata_path.read_text(encoding="utf-8")
                )
                background_count = int(
                    calculation_metadata["sections"]["background_processing"]
                    ["background_image"]["extra"]["valid_images_used"]
                )
            except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError):
                background_count = min(background_n_images, len(background_products))
        metadata_path.write_text(
            json.dumps(
                {
                    **background_settings,
                    "ob_experiment": ob_name,
                    "reference_source_path": str(reference_source),
                    "reference_tiff_count": reference_count,
                    "background_source_path": str(background_source),
                    "background_source_tiff_count": len(background_products),
                    "background_tiff_count": background_count,
                    "corrected_background_dir": str(corrected_background_dir),
                    "prepared_background_path": str(prepared_background),
                    "created_at": _now(),
                },
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(
                f"{_now()} prepared shared background from {background_count} TIFF(s): "
                f"{prepared_background}\n"
            )

    background = values.setdefault("background", {})
    background.update(
        {
            "enabled": True,
            "source_mode": "shared",
            "background_path": str(prepared_background),
            "n_images": background_n_images,
        }
    )
    shared_setup = values.setdefault("shared_setup", {})
    shared_setup.update(
        {
            "ob_experiment": ob_name,
            "background_experiment": background_name,
            "reference_source_path": str(reference_source),
            "prepared_reference_path": str(prepared_reference),
            "reference_tiff_count": reference_count,
            "prepared_background_path": str(prepared_background),
            "background_source_tiff_count": len(background_products),
            "background_tiff_count": background_count,
            "metadata_path": str(metadata_path),
        }
    )
    return SharedPreparationResult(
        proposal_root=proposal_root,
        ob_experiment=ob_name,
        background_experiment=background_name,
        reference_source_path=reference_source,
        prepared_reference_path=prepared_reference,
        reference_tiff_count=reference_count,
        reference_beam_integral_per_minute=(
            float(reference_integral) if reference_integral is not None else None
        ),
        background_source_path=background_source,
        corrected_background_dir=corrected_background_dir,
        prepared_background_path=prepared_background,
        background_source_tiff_count=len(background_products),
        background_tiff_count=background_count,
        metadata_path=metadata_path,
        reused_background_cache=reused_background_cache,
    )


def _sentinel_matches(path, job_hash, dose_execution_contract=None, *, statuses=('completed',), config=None,
                      require_current_beam_log=True):
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return (payload.get("job_hash") == job_hash and payload.get("status") in statuses
            and (config is None or not (dose_contract.active(config) or config.get('corrections', {}).get('ob_footprint_recipe'))
                or (payload.get('dose_execution_basis') == _dose_execution_basis(config)
                    and _consumed_prepared_inputs_match(path.parent.parent,config,payload.get('source_inventory',{}),
                        sections=payload.get('sections'))))
            and (dose_execution_contract is None or payload.get("dose_execution_contract") == dose_execution_contract)
            and (not require_current_beam_log or _batch_beam_log_current(path.parent.parent, payload)))


def _batch_beam_log_current(root, payload):
    try:
        record = authoritative_beam_log_record(root)
        if record is None:
            return PROVENANCE_KEY not in payload
        if payload.get(PROVENANCE_KEY) != record:
            return False
        verify_beam_log_record(root, record)
        return True
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _protect_batch_beam_log(root):
    """Block automatic processing when the authoritative compact log is unavailable."""
    try:
        record = authoritative_beam_log_record(root)
    except json.JSONDecodeError as exc:
        raise ContractError(
            'DOSE_OUTPUT_CONFLICT',
            f'Cannot verify existing beam-log provenance in {root}. Choose a new Analysis name.',
        ) from exc
    if record is not None:
        verify_beam_log_record(root, record)


def _published_automatic_mask(root, *, expected=None):
    """Verify portable detector-mask evidence before reusing a completed job."""
    from .handover import MANIFEST, verify_published_automatic_mask
    manifest = root / MANIFEST
    if manifest.is_file():
        try:
            published = json.loads(manifest.read_bytes())
            record = verify_published_automatic_mask(root, published)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise ContractError('CAMERA_MASK_OUTPUT_CONFLICT',
                                'Published automatic camera-mask evidence changed or is missing.') from exc
        if record is not None and (expected is None or expected == record):
            return record
    if expected is not None:
        raise ContractError('CAMERA_MASK_OUTPUT_CONFLICT',
                            'The completed batch requires its original automatic camera-mask publication.')
    return None


def _regenerable_report_artifact(relative):
    """Report refresh replaces only these generated presentation products."""
    relative=Path(relative)
    return (relative.as_posix() in {'overview.md','overview.pdf','report_evidence.json','report_delivery.json'}
        or len(relative.parts)>1 and relative.parts[0]=='report_assets')


def _verified_incomplete_sentinel(path, job_hash, config=None):
    """Recognize a published partial inventory, never an empty/strict failure."""
    if not _sentinel_matches(path,job_hash,dose_contract.DOSE_CONTRACT,statuses=('incomplete',),config=config):
        return False
    try:
        payload=json.loads(Path(path).read_text());inventory=payload['source_inventory']
        def has_failure(value):
            return isinstance(value,dict) and (bool(value.get('failed_sources'))
                or any(has_failure(child) for child in value.values() if isinstance(child,dict)))
        if (inventory.get('status')!='incomplete' or not inventory.get('selected_sources')
                or not (inventory.get('successful_sources') or inventory.get('loaded_sources'))
                or inventory.get('publication_allowed') is False or not has_failure(inventory)):
            return False
        if any(not Path(value).is_file() for value in inventory.get('successful_outputs',[])):
            return False
        digest=dose_contract.execution_id(inventory)
        if payload.get('source_inventory_sha256',digest)!=digest:
            return False
        root=Path(path).parent.parent
        receipt=json.loads((root/'dose_execution.json').read_text())
        if (receipt.get('contract')!=dose_contract.DOSE_CONTRACT
                or not payload.get('dose_execution_id')
                or receipt.get('execution_id')!=payload['dose_execution_id']):
            return False
        saved=receipt.get('partial_publication')
        if saved is not None:
            if not isinstance(saved,dict):return False
            artifacts=saved.get('artifact_sha256',{})
            if not isinstance(artifacts,dict):return False
            artifacts={rel:expected for rel,expected in artifacts.items() if not _regenerable_report_artifact(rel)}
            return (receipt.get('contract')==dose_contract.DOSE_CONTRACT
                and receipt.get('execution_id')==payload.get('dose_execution_id')
                and saved.get('status')=='incomplete' and saved.get('source_inventory_sha256')==digest
                and bool(artifacts) and all(not Path(rel).is_absolute() and '..' not in Path(rel).parts
                    and (root/rel).is_file() and _file_sha256(root/rel)==expected
                    for rel,expected in artifacts.items()))
        # Older partial results may have a fully verified processed publication.
        # A status/contract string alone cannot corroborate corrections-only bytes.
        from .handover import MANIFEST,load_processed_images,_stable_source_inventory
        if not (root/MANIFEST).is_file():return False
        published=load_processed_images(root,scientific_policy='v3')
        return (published.get('status')=='incomplete'
            and dose_contract.execution_id(_stable_source_inventory(published.get('source_inventory',{})))
                ==dose_contract.execution_id(_stable_source_inventory(inventory)))
    except (OSError,ValueError,KeyError,TypeError,ImportError):
        return False


def _record_partial_publication(root, inventory):
    """Bind a successfully published partial result in its existing receipt."""
    root=Path(root);path=root/'dose_execution.json'
    receipt=json.loads(path.read_text())
    artifacts={}
    for item in sorted(root.rglob('*')):
        if (not item.is_file() or item==path or item.suffix.lower() in {'.log','.txt'}
                or _regenerable_report_artifact(item.relative_to(root))
                or item.parent==root/'processing' and item.name.startswith('batch_') and item.suffix=='.json'):
            continue
        artifacts[str(item.relative_to(root))]=_file_sha256(item)
    receipt['partial_publication']={'status':'incomplete',
        'source_inventory_sha256':dose_contract.execution_id(inventory),'artifact_sha256':artifacts}
    path.write_text(json.dumps(receipt,sort_keys=True)+'\n')


def _relocated_sentinel_matches(path, config_path, input_signature, sections, preset, config, *,
                                require_current_beam_log=True):
    """A verified move or retired GUI mode can change hashes without changing science."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if (dose_contract.active(config) or config.get("corrections", {}).get("ob_footprint_recipe")) and (
                (dose_contract.active(config) and payload.get("dose_execution_contract") != dose_contract.DOSE_CONTRACT)
                or payload.get('dose_execution_basis') != _dose_execution_basis(config)
                or not _consumed_prepared_inputs_match(path.parent.parent,config,payload.get('source_inventory',{}),sections=sections)):
            return False
        if (payload.get("status") != "completed"
                or payload.get("input_signature") != input_signature
                or tuple(payload.get("sections", ())) != tuple(sections)
                or (require_current_beam_log and not _batch_beam_log_current(path.parent.parent, payload))):
            return False
        from .config import load_config
        old_preset, saved = load_config(config_path)
        renamed_mode = LEGACY_MODE_ALIASES.get(old_preset) == preset
        if (payload.get("relocated_config_snapshot") != str(config_path) and not renamed_mode):
            return False
        if old_preset != preset and not renamed_mode:
            return False
        previous = create_session(old_preset, saved).config
        current = create_session(preset, config).config
        if renamed_mode:
            previous["average"].setdefault("collect_in_proposal", False)
            current["average"].setdefault("collect_in_proposal", False)
        previous["background"] = effective_background_settings(previous["background"])
        current["background"] = effective_background_settings(current["background"])
        previous["images"] = effective_image_settings(previous["images"])
        current["images"] = effective_image_settings(current["images"])
        for key in ("variant", "product_kinds", "include_aggregates"):
            if previous["project"].get(key) != current["project"].get(key):
                return False
        for section in sections:
            if section == "project":
                continue
            ignored = {"enabled", "verbose", "recompute"}
            old = {key: value for key, value in previous.get(section, {}).items() if key not in ignored}
            new = {key: value for key, value in current.get(section, {}).items() if key not in ignored}
            if old != new:
                return False
        if "average" in sections:
            project = current["project"]
            filename = current["average"].get("filename") or average_filename(
                project["experiment"], project.get("variant", ""), project.get("analysis_name", ""))
            if not (config_path.parent.parent / "images" / filename).is_file():
                return False
        return True
    except (OSError, ValueError, KeyError, TypeError):
        return False


@beam_operation
def run_batch(
    data_path,
    experiments,
    *,
    preset="nci_images_only",
    config=None,
    sections=DEFAULT_BATCH_SECTIONS,
    batch_name="",
    overwrite=False,
    experiment_overrides=None,
    progress: Callable[[str, Mapping], None] | None = None,
    stop_requested: Callable[[], bool] | None = None,
):
    """Run validated experiment jobs sequentially and continue after failures."""

    if getattr(config,'migration_required',False):
        raise ValueError('MIGRATION_REQUIRED: Review migration_preview and explicitly migrate the legacy configuration before revised batch actions.')
    base_config = deepcopy(config or {})
    base_config.setdefault("project", {})["data_path"] = str(Path(data_path).expanduser())
    base_config["project"]["result_root"] = ""
    if not uses_prepared_ob(base_config.setdefault("corrections", {})):
        base_config["corrections"].pop("prepared_reference_path", None)
    report = validate_batch(
        data_path,
        experiments,
        preset=preset,
        config=base_config,
        sections=sections,
        experiment_overrides=experiment_overrides,
    )
    if not report.valid:
        details = list(report.common_errors) + [
            f"{row.experiment}: {row.message}" for row in report.rows if not row.valid
        ]
        raise ValueError("Batch validation failed: " + " | ".join(details))

    if experiment_overrides is None:
        from .config import footprint_batch_overrides

        experiment_overrides = footprint_batch_overrides(base_config, [row.experiment for row in report.rows])
    variant = str(base_config["project"].get("variant", "") or "")
    prospective_shared=None
    base_corrections=base_config.get('corrections',{})
    if (is_v3(base_config) and not uses_prepared_ob(base_corrections)
            and base_corrections.get('reference_dir')):
        # Model only the mode/path mutation performed by shared preparation.
        # Per-row explicit prepared or source selections still take precedence.
        prospective_shared=deepcopy(base_config)
        prospective_shared['corrections'].update(reference_input_mode='prepared',
            prepared_reference_path='<pending shared reference>')
    safe_name = _safe_batch_name(batch_name, variant)
    any_shared_consumer = (prospective_shared is None or not any(
        "ob_footprint_recipe" in row.get("corrections", {}) for row in (experiment_overrides or {}).values()))
    for row in report.rows:
        _protect_batch_beam_log(row.result_dir)
        saved_completion = row.result_dir / 'processing' / f'batch_{safe_name}.json'
        if saved_completion.is_file():
            try:
                expected_mask = json.loads(saved_completion.read_text()).get('automatic_camera_mask')
            except (ValueError, OSError):
                expected_mask = None
            _published_automatic_mask(row.result_dir, expected=expected_mask)
        candidate=_batch_row_config(base_config,row.experiment,experiment_overrides,data_path,report.sections)
        if prospective_shared is not None and 'corrections' in report.sections:
            prospective=_batch_row_config(prospective_shared,row.experiment,experiment_overrides,data_path,report.sections)
            corrections=prospective['corrections']
            consumes_shared_reference=(corrections.get('reference_enabled') is not False
                and uses_prepared_ob(corrections)
                and corrections.get('prepared_reference_path')=='<pending shared reference>')
            any_shared_consumer |= consumes_shared_reference
            if consumes_shared_reference and dose_contract.active(candidate)!=dose_contract.active(base_config):
                raise ContractError('DOSE_CONSUMER_INCOMPATIBLE',
                    f'{row.experiment}: the shared reference Preparation and this row use incompatible beam modes. '
                    'Select a compatible Preparation/configuration; automatic conversion between modes is not supported.')
        if (dose_contract.active(candidate) and 'corrections' not in report.sections
                and {'images','background'}.intersection(report.sections)
                and create_session(preset,candidate).config.get('workflow',{}).get('role')=='processing'):
            raise ContractError('CORRECTIONS_REQUIRED',
                f'{row.experiment}: include enabled corrections before consuming corrected images in this processing batch.')
        if dose_contract.active(candidate) and not dose_contract.has_current_receipt(row.result_dir):
            _protect_batch_row(row)
    batch_dir = _batch_dir(report.proposal_root, safe_name, base_config["project"].get("analysis_name", ""))
    batch_dir.mkdir(parents=True, exist_ok=True)
    recipe_path = batch_dir / "batch_recipe.ini"
    status_path = batch_dir / "batch_status.csv"
    log_path = batch_dir / "batch.log"
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(f"{_now()} starting/resuming batch {safe_name}\n")

    if "corrections" in report.sections and any_shared_consumer:
        _prepare_reference_integral(base_config, log_path)
        _prepare_shared_reference(report.proposal_root, base_config, log_path)
    # Toggling the advanced view must not invalidate completed batch jobs.
    hash_config = {key: value for key, value in base_config.items() if key != "gui"}
    if "corrections" in hash_config and not hash_config["corrections"].get("ob_footprint_recipe"):
        hash_config["corrections"] = {key: value for key, value in hash_config["corrections"].items()
                                      if key != "ob_footprint_recipe"}
    if ("image_measurements" in hash_config
            and hash_config["image_measurements"].get("ob_support_policy") == "measured"):
        hash_config["image_measurements"] = {key: value for key, value in hash_config["image_measurements"].items()
                                             if key != "ob_support_policy"}
    if "batch" in hash_config and not hash_config["batch"].get("ob_recipe_map"):
        hash_config["batch"] = {key: value for key, value in hash_config["batch"].items() if key != "ob_recipe_map"}
        if not hash_config["batch"]:
            hash_config.pop("batch")
    if "background" in hash_config:
        hash_config["background"] = effective_background_settings(hash_config["background"])
    if "images" in hash_config:
        hash_config["images"] = effective_image_settings(hash_config["images"])
    recipe_hash = _digest(
        {"preset": preset,
         "config": hash_config,
         "sections": report.sections,
         **({"dose_execution_contract":dose_contract.DOSE_CONTRACT,
             "dose_execution_basis":_dose_execution_basis(base_config)} if dose_contract.active(base_config) else {})}
    )
    historical_none_rows=_historical_inactive_none_rows(report,base_config,experiment_overrides,
        data_path,preset,hash_config)
    def row_config(experiment):
        values=_batch_row_config(base_config,experiment,experiment_overrides,data_path,report.sections)
        if experiment in historical_none_rows:
            values['corrections']['reference_beam_integral_per_minute']=None
        return values
    if historical_none_rows:
        with log_path.open('a',encoding='utf-8') as handle:
            handle.write(f'{_now()} retained proved historical inactive None recipe per row: '
                +', '.join(sorted(historical_none_rows))+'\n')
    # An invalidated completion must not replace even its existing recipe/status
    # snapshot before the per-job runner notices the scientific output conflict.
    admitted_bases={}
    for row in report.rows:
        candidate_config=row_config(row.experiment)
        if dose_contract.active(candidate_config) or candidate_config.get("corrections", {}).get("ob_footprint_recipe"):
            admitted_bases[row.experiment] = _dose_execution_basis(candidate_config)
        if dose_contract.active(candidate_config):
            from .handover import MANIFEST
            if ((row.result_dir/MANIFEST).is_file()
                    and not _consumed_prepared_inputs_match(row.result_dir,candidate_config,{},sections=report.sections)):
                # A late-change failed run may have published before it could
                # write a sentinel. Its consumed dependencies still bind reuse.
                _protect_batch_row(row)
            candidate_hash=_digest({'recipe_hash':recipe_hash,'input_signature':row.input_signature,
                'override_hash':_digest((experiment_overrides or {}).get(row.experiment,{}))})
            saved_jobs=list((row.result_dir/'processing').glob('batch_*.json'))
            if saved_jobs and not any(_sentinel_matches(saved,candidate_hash,dose_contract.DOSE_CONTRACT,
                        config=candidate_config,require_current_beam_log=False)
                    or _verified_incomplete_sentinel(saved,candidate_hash,candidate_config)
                    or _relocated_sentinel_matches(saved,snapshot_path(row.result_dir),row.input_signature,
                        report.sections,preset,candidate_config,require_current_beam_log=False) for saved in saved_jobs):
                # A different batch name cannot bypass the completed job's
                # settings/input identity, even when the contract version agrees.
                _protect_batch_row(row)
    planned_sessions={}
    if 'corrections' in report.sections:
        # A version receipt alone is not evidence for this execution. Run the
        # same in-memory backend plan (including reference pixels/settings)
        # before replacing any batch recipe/status or experiment snapshots.
        from .sections.corrections import _v3_corrections, _protect_inactive_publication
        for row in report.rows:
            candidate=row_config(row.experiment)
            if not is_v3(candidate):
                continue
            session=create_session(preset,candidate)
            outcome=session.run('project')
            if outcome.state!=SectionState.COMPLETED:
                raise ContractError('DOSE_EXECUTION_PREFLIGHT',f'{row.experiment}: {outcome.message}')
            try:
                _protect_inactive_publication(session)
                if not dose_contract.active(candidate) and not candidate.get('corrections', {}).get('ob_footprint_recipe'):
                    continue
                from .provenance import check_recipe
                check_recipe(session,'corrections')
                if 'background' in report.sections:check_recipe(session,'background')
                plan=_v3_corrections(session,session.section_config('corrections'),
                    session.artifacts.require('dataset'),Path(session.artifacts.require('results_dir')),plan_only=True)
                _verify_admitted_basis(candidate,admitted_bases[row.experiment])
            except (ContractError,ValueError) as exc:
                with log_path.open('a',encoding='utf-8') as handle:
                    handle.write(f'{_now()} [{row.experiment}] execution preflight blocked: {exc}\n')
                if isinstance(exc,ContractError):
                    message=str(exc).removeprefix(exc.code+': ')
                    raise ContractError(exc.code,f'{row.experiment} ({row.result_dir}): {message}',**exc.details) from exc
                raise ValueError(f'{row.experiment} ({row.result_dir}): {exc}') from exc
            session.artifacts.put('expected_dose_execution_id',plan['execution_id'],'execution_preflight')
            if plan.get("ob_footprint"):
                session.artifacts.put("expected_footprint_identity", plan["ob_footprint"]["identity"], "execution_preflight")
            planned_sessions[row.experiment]=session
    (batch_dir/'experiment_list.txt').write_text(
        '\n'.join(row.experiment for row in report.rows)+'\n',encoding='utf-8')
    _write_recipe(recipe_path, preset, base_config, report, safe_name, recipe_hash)

    result_map = {
        row.experiment: BatchJobResult(
            row.experiment,
            "pending",
            "Waiting to run.",
            "",
            "",
            "",
            snapshot_path(row.result_dir),
            row.result_dir,
            historical_none_rows.get(row.experiment,recipe_hash),
        )
        for row in report.rows
    }

    def ordered_results():
        return tuple(result_map[row.experiment] for row in report.rows)

    _write_status(status_path, ordered_results())
    for row in report.rows:
        if stop_requested is not None and stop_requested():
            break
        experiment_config = row_config(row.experiment)
        row_recipe_hash=historical_none_rows.get(row.experiment,recipe_hash)
        override_hash = _digest((experiment_overrides or {}).get(row.experiment, {}))
        job_hash = _digest(
            {
                "recipe_hash": row_recipe_hash,
                "input_signature": row.input_signature,
                "override_hash": override_hash,
            }
        )
        config_path = snapshot_path(row.result_dir)
        sentinel = row.result_dir / "processing" / f"batch_{safe_name}.json"
        if dose_contract.active(experiment_config) or experiment_config.get("corrections", {}).get("ob_footprint_recipe"):
            _verify_admitted_basis(experiment_config, admitted_bases[row.experiment])
        if (dose_contract.active(experiment_config) and sentinel.is_file()
                and not (_sentinel_matches(sentinel,job_hash,dose_contract.DOSE_CONTRACT,
                        config=experiment_config,require_current_beam_log=False)
                    or _verified_incomplete_sentinel(sentinel,job_hash,experiment_config)
                    or _relocated_sentinel_matches(sentinel,config_path,row.input_signature,
                        report.sections,preset,experiment_config,require_current_beam_log=False))):
            _protect_batch_row(row)
        if (not overwrite and dose_contract.active(experiment_config)
                and _verified_incomplete_sentinel(sentinel,job_hash,experiment_config)):
            # Exact planning above has revalidated inputs/receipt. Retain the
            # original incomplete publication verbatim and continue later rows.
            result=BatchJobResult(row.experiment,'incomplete',
                'Verified unchanged incomplete publication retained; exclusions remain incomplete.',
                '','','',config_path,row.result_dir,row_recipe_hash)
            result_map[row.experiment]=result
            _write_status(status_path,ordered_results())
            if progress:progress('experiment_incomplete_retained',asdict(result))
            continue
        if not overwrite and (
            _sentinel_matches(sentinel, job_hash, dose_contract.DOSE_CONTRACT if dose_contract.active(experiment_config) else None,config=experiment_config)
            or _relocated_sentinel_matches(sentinel, config_path, row.input_signature,
                                           report.sections, preset, experiment_config)
        ):
            result = BatchJobResult(
                row.experiment,
                "skipped",
                "Already completed with the same recipe and inputs.",
                "",
                "",
                _now(),
                config_path,
                row.result_dir,
                row_recipe_hash,
            )
            result_map[row.experiment] = result
            _write_status(status_path, ordered_results())
            if progress:
                progress("experiment_skipped", asdict(result))
            continue

        started = _now()
        result_map[row.experiment] = BatchJobResult(
            row.experiment,
            "running",
            "Processing selected sections.",
            "",
            started,
            "",
            config_path,
            row.result_dir,
            row_recipe_hash,
        )
        _write_status(status_path, ordered_results())
        if progress:
            progress("experiment_started", {"experiment": row.experiment})
        failed_section = ""
        message = "Completed selected sections."
        status = "failed"
        try:
            if dose_contract.active(experiment_config) and not dose_contract.has_current_receipt(row.result_dir):
                _protect_batch_row(row)
            session = planned_sessions.get(row.experiment) or create_session(preset, experiment_config)
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write(f"{started} [{row.experiment}] started\n")
                with redirect_stdout(handle), redirect_stderr(handle):
                    for section in report.sections:
                        outcome = session.run(section)
                        print(
                            f"[{row.experiment}] {section}: "
                            f"{outcome.state.value}: {outcome.message}"
                        )
                        if outcome.state != SectionState.COMPLETED:
                            failed_section = section
                            message = outcome.message
                            break
            finished = _now()
            if not failed_section:
                if dose_contract.active(experiment_config):
                    _verify_admitted_basis(experiment_config,admitted_bases[row.experiment])
                beam_log = session_beam_log_record(row.result_dir, session.artifacts.get('correction_result'))
                if beam_log is None:
                    beam_log = authoritative_beam_log_record(row.result_dir)
                    if beam_log is not None:
                        verify_beam_log_record(row.result_dir, beam_log)
                from .handover import MANIFEST
                if not (is_v3(experiment_config) and (row.result_dir/MANIFEST).is_file()):
                    # The published manifest owns its snapshot even on upstream-only reruns.
                    save_config(config_path, preset, session.config)
                inventory=session.artifacts.get("source_inventory",{})
                if dose_contract.active(experiment_config) or experiment_config.get("corrections", {}).get("ob_footprint_recipe"):
                    # Recheck after snapshot publication too. Persist the admitted
                    # basis, never a freshly relabelled post-computation hash.
                    _verify_admitted_basis(experiment_config,admitted_bases[row.experiment])
                    if not _consumed_prepared_inputs_match(row.result_dir,experiment_config,inventory,sections=report.sections):
                        raise ContractError('SOURCE_CONTENT_CHANGED',
                            'Consumed prepared OB/BG evidence disagrees with the admitted inputs; completion is blocked.')
                status = "incomplete" if is_v3(experiment_config) and inventory.get("status")=="incomplete" else "completed"
                if status=="incomplete":
                    message="INCOMPLETE: explicit successful-source subset; exclusions remain in provenance."
                    if dose_contract.active(experiment_config):
                        _record_partial_publication(row.result_dir,inventory)
                mask_proof = (_published_automatic_mask(row.result_dir)
                              if {'images', 'average'}.intersection(report.sections) else None)
                sentinel.parent.mkdir(parents=True, exist_ok=True)
                sentinel.write_text(
                    json.dumps(
                        {
                            "batch_name": safe_name,
                            "experiment": row.experiment,
                            "status": status,
                            "job_hash": job_hash,
                            "recipe_hash": row_recipe_hash,
                            "input_signature": row.input_signature,
                            "sections": list(report.sections),
                            **({"automatic_camera_mask":mask_proof} if mask_proof else {}),
                            "completed_at": finished,
                            **({"dose_execution_contract":dose_contract.DOSE_CONTRACT} if dose_contract.active(experiment_config) else {}),
                            **({"dose_execution_basis": admitted_bases[row.experiment]} if row.experiment in admitted_bases else {}),
                            **({'dose_execution_id':session.artifacts.get('expected_dose_execution_id')} if dose_contract.active(experiment_config) else {}),
                            **({"source_inventory":inventory} if is_v3(experiment_config) else {}),
                            **({'source_inventory_sha256':dose_contract.execution_id(inventory)} if dose_contract.active(experiment_config) else {}),
                            **({PROVENANCE_KEY: beam_log} if beam_log is not None else {}),
                        },
                        indent=2,
                        sort_keys=True,
                    ),
                    encoding="utf-8",
                )
        except Exception as exc:
            finished = _now()
            status = "failed"
            failed_section = failed_section or "batch_runner"
            message = f"{type(exc).__name__}: {exc}"
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write(f"{finished} [{row.experiment}] failed: {message}\n")
        result = BatchJobResult(
            row.experiment,
            status,
            message,
            failed_section,
            started,
            finished,
            config_path,
            row.result_dir,
            row_recipe_hash,
        )
        result_map[row.experiment] = result
        _write_status(status_path, ordered_results())
        if progress:
            progress("experiment_finished", asdict(result))

    with log_path.open("a", encoding="utf-8") as handle:
        completed_count = sum(
            result.status in {"completed", "incomplete", "failed", "skipped"}
            for result in ordered_results()
        )
        handle.write(
            f"{_now()} batch {safe_name} stopped with {completed_count} finished result(s)\n"
        )
    report_error = ""
    if (base_config.get("workflow", {}).get("role") == "processing"
            and base_config.get("reports", {}).get("enabled", True)):
        from .handover import MANIFEST
        from .reports import create_report
        published = [result.results_dir for result in ordered_results()
                     if result.status in {"completed", "skipped", "incomplete"} and (result.results_dir / MANIFEST).is_file()]
        if published:
            try:
                create_report(published, output_dir=batch_dir, title=f"LumaCam batch: {safe_name}",
                    notes=["Batch job status (a report is not evidence that every requested section completed):"] +
                          [f"{result.experiment}: {result.status}; {result.message}" for result in ordered_results()])
            except Exception as exc:
                report_error = f"Batch overview failed; processing results retained: {type(exc).__name__}: {exc}"
                with log_path.open("a", encoding="utf-8") as handle:
                    handle.write(report_error + "\n")
                if progress:
                    progress("report_failed", {"message": report_error})
    return BatchRunSummary(
        batch_name=safe_name,
        batch_dir=batch_dir,
        recipe_path=recipe_path,
        status_path=status_path,
        log_path=log_path,
        results=ordered_results(),
        report_error=report_error,
    )


__all__ = [
    "BATCH_SECTION_LABELS",
    "BATCH_SECTION_ORDER",
    "DEFAULT_BATCH_SECTIONS",
    "BatchJobResult",
    "BatchRunSummary",
    "BatchValidationReport",
    "BatchValidationRow",
    "SharedPreparationResult",
    "discover_batch_experiments",
    "is_setup_experiment",
    "normalize_batch_sections",
    "prepare_shared_ob_background",
    "run_batch",
    "save_batch_plan",
    "validate_batch",
]
