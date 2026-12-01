"""Processing records and protection against overwriting a different recipe."""

from pathlib import Path
import json

from .config import save_config
from .prepared_inputs import uses_prepared_ob
from .background import effective_background_settings
from .result_layout import snapshot_path
from .white_spots import effective_image_settings

GUARDED_SECTIONS = {"corrections", "background", "images", "average"}
READ_ONLY_SECTIONS = {"project", "selection", "electrochemistry", "synchronization", "event_detection"}


def _settings(config):
    ignored = {"enabled", "verbose", "recompute", "prepared_reference_path", "collect_in_proposal", "filename"}
    if not config.get('ob_footprint_recipe'):
        ignored.add('ob_footprint_recipe')
    if uses_prepared_ob(config):
        ignored.discard("prepared_reference_path")
    return {key: value for key, value in config.items() if key not in ignored}


def recipe_for(session, section, *, source_stage=None):
    project = session.section_config("project")
    settings = session.section_config(section)
    if section == "background":
        settings = effective_background_settings(settings)
    elif section == "images":
        settings = effective_image_settings(settings)
    recipe = {"variant": project.get("variant", ""), "section": section,
              "settings": _settings(settings)}
    if section == "background":
        recipe["corrections"] = _settings(session.section_config("corrections"))
    if section in {"images", "average"}:
        from .preflight import automatic_camera_mask_enabled
        if automatic_camera_mask_enabled(session.config):
            from .automatic_camera_mask import ALGORITHM_ID
            recipe['automatic_camera_mask'] = ALGORITHM_ID
        if section == "average":
            recipe["images"] = _settings(effective_image_settings(session.section_config("images")))
        stage = source_stage or ("background" if session.artifacts.has("analysis_image_dir") else
                 "corrections" if session.artifacts.has("processed_image_dir") else "source")
        recipe["source_stage"] = stage
        if stage != "source":
            recipe["corrections"] = _settings(session.section_config("corrections"))
        if stage == "background":
            recipe["background"] = _settings(effective_background_settings(session.section_config("background")))
    corrections = session.section_config('corrections')
    if corrections.get('ob_footprint_recipe') and (section == 'corrections' or 'corrections' in recipe):
        from .ob_footprint_io import recipe_inputs
        _, inputs = recipe_inputs(corrections['ob_footprint_recipe'])
        recipe['ob_footprint_inputs'] = inputs
    timing=session.config.get('timing',{})
    if (section in GUARDED_SECTIONS and timing.get('beam_gap_policy')=='bounded_hold'
            and session.config.get('corrections',{}).get('beam_enabled') is not False
            and session.config.get('corrections',{}).get('beamhistory_path')):
        recipe['bounded_beam']={key:timing.get(key) for key in ('beam_gap_policy','beam_max_interval_seconds','beam_gap_hold_seconds')}
    return json.loads(json.dumps(recipe, default=str))


def record_path(session):
    root = session.artifacts.get("results_dir")
    return Path(root) / "processing" / "recipes.json" if root is not None else None


def check_recipe(session, section):
    # This hook precedes project/config saves for all public action sequences,
    # including callers using the historical session API or policy.
    from .preflight import validate_camera_hot_pixel_scope
    validate_camera_hot_pixel_scope(session.config, dataset=session.artifacts.get('dataset'),
        products=session.artifacts.get('source_products'), experiment=session.artifacts.get('experiment'))
    if session.config.get("workflow", {}).get("role") == "visualization":
        return
    if section in GUARDED_SECTIONS:
        from .white_spots import reject_legacy_white_spots
        reject_legacy_white_spots(session.section_config('images'))
    if (section == "images" and session.config.get("workflow", {}).get("role") != "processing"
            and not session.section_config("images").get("white_spot_enabled", False)):
        return
    path = record_path(session)
    if section not in GUARDED_SECTIONS or path is None or not path.exists():
        return
    records = json.loads(path.read_text(encoding="utf-8"))
    if section in {"corrections", "background"}:
        from .dose_normalization import active
        from .handover import MANIFEST
        from .time_contract import ContractError
        if active(session.config) and (path.parent.parent / MANIFEST).is_file():
            stage = "background" if session.section_config("background").get("enabled", False) else "corrections"
            for downstream in ("images", "average"):
                if downstream in records and records[downstream] != recipe_for(session, downstream, source_stage=stage):
                    raise ContractError("DOSE_OUTPUT_CONFLICT",
                        f"Published {downstream} settings or source stage changed. Choose a new Analysis name.")
    saved = records.get(section)
    average_stage = records.get("average", {}).get("source_stage")
    filtered_chain_changed = False
    if section == "images" and "average" in records:
        current = recipe_for(session, "images")
        average = records["average"]
        filtered_chain_changed = (
            average.get("images") != current["settings"]
            or any(average.get(key) != current.get(key) for key in ("source_stage", "corrections", "background"))
        )
    changes_finished_chain = (
        section == "corrections" and (
            average_stage == "source"
            or ("background" in records and not session.section_config("background").get("enabled", False))
        )
        or section == "background" and average_stage in {"source", "corrections"}
    )
    if filtered_chain_changed or changes_finished_chain or (saved is not None and saved != recipe_for(session, section)):
        raise ValueError(
            f"Existing {section} results use different settings. Set a new Analysis name "
            "in Project and data, then Discover data and process there. Existing results were not overwritten."
        )


def record_success(session, section):
    role=session.config.get('workflow',{}).get('role')
    if role=='visualization':
        from .visualization import record_visualization
        record_visualization(session,section)
        return
    if section=='images' and role!='processing' and not session.section_config('images').get('white_spot_enabled',False):
        return
    path=record_path(session)
    if path is None or section in READ_ONLY_SECTIONS:
        return
    from .handover import atomic_json, publish_processed_dataset
    from .prepared_inputs import is_v3
    from .handover import MANIFEST
    if (section in {'corrections','background'} and is_v3(session.config)
            and (path.parent.parent/MANIFEST).is_file()):
        # Only a successful downstream publication may replace its bound
        # snapshot and recipes, including when beam correction is active.
        return
    # Capture previous immutable evidence so a later failure cannot corrupt an
    # already published dataset's snapshot/recipe dependencies.
    snapshot=snapshot_path(session.artifacts.require('results_dir'))
    snapshot=Path(snapshot)
    before={target:target.read_bytes() if target.is_file() else None for target in (snapshot,path)}
    try:
        save_config(snapshot,session.preset,session.config)
        if section in GUARDED_SECTIONS:
            saved=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
            saved[section]=recipe_for(session,section)
            atomic_json(path,saved)
        if role=='processing' and section in {'images','average'}:
            publish_processed_dataset(session)
    except Exception:
        import os
        import tempfile
        for target,payload in before.items():
            if payload is None:
                if target.exists():
                    target.unlink()
            else:
                fd,name=tempfile.mkstemp(dir=target.parent,prefix=f'.{target.name}.restore-')
                try:
                    with os.fdopen(fd,'wb') as handle:
                        handle.write(payload)
                    os.replace(name,target)
                finally:
                    if os.path.exists(name):os.unlink(name)
        raise
