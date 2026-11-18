"""Processing-only public entry points; visualization is a separate session."""

from copy import deepcopy
from pathlib import Path

from .presets import create_session

PROCESSING_SECTIONS = frozenset({"project", "corrections", "background", "images", "average",
                                "photon_hyperspectral", "tof_cube"})


def create_processing_session(preset="operando_nci", config=None):
    from .catalog import v3_defaults, require_valid_config
    from .config import ConfigValues
    require_valid_config(config or {})
    merged, origins = v3_defaults(preset, config)
    values = ConfigValues(merged, origins=origins,
        migration_required=getattr(config, "migration_required", False),
        schema_version=getattr(config, "schema_version", 3),
        policy_version=getattr(config, "policy_version", "portable-v3"))
    values.setdefault("workflow", {})["role"] = "processing"
    if values.migration_required:
        values['workflow'].pop('scientific_policy',None)
    return create_session(preset, values)


def resolve_processing_paths(config, config_path):
    """Resolve every registered path with explicit source/proposal scopes."""
    from .paths import resolve_config_paths
    return resolve_config_paths(config,config_path,role='processing')


def available_beamhistory(value):
    """An empty default folder is optional; a bad non-empty input remains an error."""
    if not str(value or "").strip():
        return None
    path = Path(value).expanduser()
    if path.is_dir() and not any(p.is_file() and not any(part.startswith(".") for part in p.relative_to(path).parts)
                                 for p in path.rglob("*")):
        return None
    return str(path.resolve())


def prepare_reference_timing(config):
    """Normalize optional histories and reject raw timing in shared preparation."""
    if config.get("workflow", {}).get("role") != "processing":
        return
    from . import backends
    from .prepared_inputs import uses_prepared_ob
    corrections = config.setdefault("corrections", {})
    if corrections.get("beam_enabled") is False or not corrections.get("enabled",True):
        corrections["beamhistory_path"]=""
        corrections["reference_beamhistory_path"]=""
        return
    beam = available_beamhistory(corrections.get("beamhistory_path"))
    reference_beam = available_beamhistory(corrections.get("reference_beamhistory_path"))
    corrections["beamhistory_path"] = beam or ""
    if uses_prepared_ob(corrections):
        return
    reference = corrections.get("reference_dir")
    corrections["reference_beamhistory_path"] = reference_beam or beam or ""
    if reference and corrections["reference_beamhistory_path"]:
        module = backends.nci_data()
        layout = module.resolve_nci_experiment(str(reference),
            final_subfolder=str(corrections.get("reference_final_subfolder", "final")))
        missing = [run["name"] for run in layout["runs"]
                   if not module.get_exposure_windows(metadata_dir=run.get("metadata_dir"), tpx_folder=None,
                       tpx_time=float(corrections.get("tpx_time", 2)))]
        if missing:
            raise ValueError(f"Shared reference beam correction requires JSON timing metadata; missing: {missing}")
