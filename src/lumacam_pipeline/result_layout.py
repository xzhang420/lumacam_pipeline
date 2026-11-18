"""Canonical analysis paths, shared by individual runs, batches and migration."""

from .proposal_paths import analysis_root_for_proposal

from pathlib import Path


def component(value, default="default"):
    from .paths import validate_output_name
    name = str(value or "") or default
    validate_output_name(name,field="result folder")
    return name


def named_directory(base, name=""):
    return Path(base) / "alternatives" / component(name) if str(name or "").strip() else Path(base)


def result_directory(root, experiment, variant="", analysis_name=""):
    root = Path(root)
    experiment_root = root if root.name == experiment else root / component(experiment)
    return named_directory(experiment_root / component(variant), analysis_name)


def shared_directory(proposal, config):
    variant = config.get("project", {}).get("variant") or config.get("corrections", {}).get("file_filter", "")
    name = config.get("shared_setup", {}).get("reference_set", "")
    return named_directory(analysis_root_for_proposal(proposal) / "shared_corrections" / component(variant), name)


def snapshot_path(results_dir):
    return Path(results_dir) / "processing" / "config_used.ini"


def average_filename(experiment, variant="", analysis_name=""):
    suffix = f"_{component(analysis_name)}" if str(analysis_name or "").strip() else ""
    return f"average_{component(experiment)}_{component(variant)}{suffix}.tiff"
