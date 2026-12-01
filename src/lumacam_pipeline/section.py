"""Dependency-aware execution primitives for selectable pipeline sections."""

from __future__ import annotations

from dataclasses import dataclass, field
from copy import deepcopy
from enum import Enum
from typing import Any, Iterable, Mapping

from .models import Artifact
from .provenance import check_recipe, record_success
from .beam_warnings import session_beam_operation


class SectionState(str, Enum):
    READY = "ready"
    NOT_CONFIGURED = "not configured"
    WAITING = "waiting for input"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class SectionOutcome:
    section_id: str
    state: SectionState
    message: str = ""
    outputs: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


class ArtifactStore:
    def __init__(self) -> None:
        self._artifacts: dict[str, Artifact] = {}

    def put(self, name: str, value: Any, producer: str, **metadata: Any) -> None:
        self._artifacts[name] = Artifact(name, value, producer, metadata)

    def get(self, name: str, default: Any = None) -> Any:
        artifact = self._artifacts.get(name)
        return default if artifact is None else artifact.value

    def require(self, name: str) -> Any:
        if name not in self._artifacts:
            raise KeyError(f"Required artifact is unavailable: {name}")
        return self._artifacts[name].value

    def has(self, name: str) -> bool:
        return name in self._artifacts

    def discard_by_producer(self, producer: str) -> None:
        for name in [name for name, artifact in self._artifacts.items() if artifact.producer == producer]:
            del self._artifacts[name]

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._artifacts))


class PipelineSection:
    id = "section"
    title = "Section"
    requires: tuple[str, ...] = ()
    optional_inputs: tuple[str, ...] = ()
    produces: tuple[str, ...] = ()

    def is_configured(self, config: Mapping[str, Any]) -> bool:
        return bool(config.get("enabled", True))

    def run(self, session: "PipelineSession", config: Mapping[str, Any]) -> SectionOutcome:
        raise NotImplementedError


class PipelineSession:
    """Run individual sections without imposing one global linear workflow."""

    def __init__(
        self,
        sections: Iterable[PipelineSection],
        config: Mapping[str, Mapping[str, Any]] | None = None,
        *, preset="operando_nci",
    ) -> None:
        section_list = list(sections)
        self.sections = {section.id: section for section in section_list}
        if len(self.sections) != len(section_list):
            raise ValueError("Section ids must be unique")
        self.config = deepcopy(config) if config is not None else {}
        self.preset = preset
        self.artifacts = ArtifactStore()
        self.outcomes: dict[str, SectionOutcome] = {}

    def section_config(self, section_id: str) -> dict[str, Any]:
        return self.config.setdefault(section_id, {})

    def configure(self, section_id: str, **values: Any) -> None:
        if section_id not in self.sections:
            raise KeyError(f"Unknown section: {section_id}")
        from .catalog import SETTINGS, require_valid_config
        if any(key.startswith(section_id + '.') for key in SETTINGS):
            require_valid_config({section_id: values})
        current = self.section_config(section_id)
        changed = any(current.get(name) != value for name, value in values.items())
        if not changed:
            return
        current.update(values)
        if section_id in {"project", "corrections", "background"}:
            self._beam_warning_settings = None
        if hasattr(self.config, 'origins'):
            for name in values:
                self.config.origins[f'{section_id}.{name}'] = 'user_config'
        self.outcomes.pop(section_id, None)
        self.artifacts.discard_by_producer(section_id)
        self._invalidate_consumers(self.sections[section_id].produces)

    def _invalidate_consumers(self, artifact_names, excluded=()):
        pending = set(artifact_names)
        excluded_ids = set(excluded)
        while pending:
            produced_name = pending.pop()
            for consumer_id, consumer in self.sections.items():
                if consumer_id in excluded_ids:
                    continue
                inputs = set(consumer.requires).union(consumer.optional_inputs)
                if produced_name not in inputs:
                    continue
                excluded_ids.add(consumer_id)
                self.outcomes.pop(consumer_id, None)
                self.artifacts.discard_by_producer(consumer_id)
                pending.update(consumer.produces)

    def missing_requirements(self, section_id: str) -> tuple[str, ...]:
        return tuple(name for name in self.sections[section_id].requires if not self.artifacts.has(name))

    def status(self, section_id: str) -> SectionState:
        if section_id in self.outcomes:
            return self.outcomes[section_id].state
        section = self.sections[section_id]
        if not section.is_configured(self.section_config(section_id)):
            return SectionState.NOT_CONFIGURED
        if self.missing_requirements(section_id):
            return SectionState.WAITING
        return SectionState.READY

    @session_beam_operation
    def run(self, section_id: str) -> SectionOutcome:
        if section_id not in self.sections:
            raise KeyError(f"Unknown section: {section_id}")
        if getattr(self.config,'migration_required',False):
            from .catalog import issue
            issues = [issue('MIGRATION_REQUIRED','Review migration_preview and explicitly migrate the legacy configuration before revised actions.')]
            outcome = SectionOutcome(section_id,SectionState.FAILED,issues[0]['code']+': '+issues[0]['message'],
                                     metadata={'validation_issues':issues})
            self.outcomes[section_id] = outcome
            return outcome
        if self.config.get("workflow", {}).get("role") == "processing":
            from .processing import PROCESSING_SECTIONS
            if section_id not in PROCESSING_SECTIONS:
                return SectionOutcome(section_id, SectionState.FAILED,
                                      "Use the analysis/visualization notebook for this section.")
        section = self.sections[section_id]
        config = self.section_config(section_id)
        from .catalog import SETTINGS, validate_config
        if any(key.startswith(section_id + '.') for key in SETTINGS):
            issues = validate_config({section_id: config})
            if issues:
                outcome = SectionOutcome(section_id, SectionState.FAILED,
                    '; '.join(f"{row['code']}: {row['message']}" for row in issues),
                    metadata={'validation_issues': issues})
                self.outcomes[section_id] = outcome
                return outcome
        if not section.is_configured(config):
            outcome = SectionOutcome(section_id, SectionState.NOT_CONFIGURED, "Section is disabled or has no input.")
            self.outcomes[section_id] = outcome
            return outcome
        missing = self.missing_requirements(section_id)
        if missing:
            outcome = SectionOutcome(
                section_id,
                SectionState.WAITING,
                "Missing artifacts: " + ", ".join(missing),
            )
            self.outcomes[section_id] = outcome
            return outcome
        try:
            check_recipe(self, section_id)
            if section_id in {'corrections','background'}:
                from .dose_normalization import active as own_dose_active,reject_new_input
                if not own_dose_active(self.config):
                    if section_id=='corrections':
                        from .prepared_inputs import uses_prepared_ob
                        selected=self.config.get('corrections',{})
                        prepared=selected.get('prepared_reference_path') if uses_prepared_ob(selected) and selected.get('reference_enabled') is not False else None
                        declaration=selected.get('prepared_reference_metadata')
                    else:
                        from .background import shared_background_path
                        selected=self.config.get('background',{})
                        prepared=shared_background_path(selected)
                        declaration=selected.get('prepared_metadata')
                    if prepared:
                        reject_new_input(prepared,declaration)
            # Check actual recorded lineage before any config snapshot, including
            # callers that relabel a new array with an older policy/quantity.
            if section_id in {'images','average'}:
                from .dose_normalization import guard_temporal_sum
                selected_method=config.get('method','mean') if section_id=='average' else config.get('merge_method','mean')
                if section_id=='average' or int(config.get('frames_per_merge',1))>1:
                    guard_temporal_sum(selected_method,normalization_basis=self.artifacts.get('normalization_basis'),
                        paths=self.artifacts.get('image_paths') or self.artifacts.get('corrected_image_paths') or [],
                        result_directory=self.artifacts.get('results_dir'))
            if (self.config.get('workflow', {}).get('role') == 'processing'
                    and self.config.get('workflow', {}).get('scientific_policy') == 'v3'):
                from .preflight import automatic_camera_mask_enabled, validate_processing_session
                defer_camera_scan = (section_id == 'images' and automatic_camera_mask_enabled(self.config)
                                     and bool(self.artifacts.get('source_products')))
                issues = validate_processing_session(self, section_id, image_stage_will_validate=defer_camera_scan)
                if issues:
                    outcome = SectionOutcome(section_id,SectionState.FAILED,
                        '; '.join(f"{row['code']}: {row['message']}" for row in issues),
                        metadata={'validation_issues':issues})
                    self.outcomes[section_id] = outcome
                    return outcome
            if (self.config.get('workflow', {}).get('scientific_policy') == 'v3'
                    and section_id in {'corrections','background'}
                    and self.artifacts.has('dataset') and self.artifacts.has('source_products')):
                from .prepared_inputs import validate_processing_correction_inputs
                validate_processing_correction_inputs(self.config,
                    self.artifacts.require('dataset'),self.artifacts.require('source_products'))
            from .dose_normalization import active as own_dose_active
            defer_new_image_snapshot=False
            if section_id=='images':
                from .preflight import automatic_camera_mask_enabled
                from .dose_normalization import FIELD,advertises_new_input
                selected_paths=self.artifacts.get('analysis_image_paths') or self.artifacts.get('corrected_image_paths')
                if selected_paths is None:
                    selected_paths=[p.path for p in self.artifacts.get('source_products',[]) if not getattr(p,'aggregate',False)]
                defer_new_image_snapshot=(FIELD in (self.artifacts.get('normalization_basis') or {})
                    or (automatic_camera_mask_enabled(self.config) and bool(self.artifacts.get('source_products')))
                    or bool(config.get('camera_hot_pixel_enabled', True) and config.get('camera_hot_pixel_mask_path'))
                    or any(advertises_new_input(path) for path in selected_paths))
            if (self.config.get('workflow', {}).get('role') == 'processing' and section_id != 'project'
                    and not own_dose_active(self.config) and not defer_new_image_snapshot):
                from .config import save_config
                from .result_layout import snapshot_path
                from .handover import MANIFEST
                from pathlib import Path
                root = self.artifacts.get('results_dir')
                # An existing manifest binds its original required snapshot.
                # record_success owns transactional replacement after success.
                if root is not None and not (Path(root) / MANIFEST).is_file():
                    save_config(snapshot_path(root), self.preset, self.config)
            outcome = section.run(self, config)
            if outcome.state == SectionState.COMPLETED:
                self._invalidate_consumers(section.produces, excluded=(section_id,))
                for name, value in outcome.outputs.items():
                    self.artifacts.put(name, value, section_id, **outcome.metadata)
                record_success(self, section_id)
        except Exception as exc:
            outcome = SectionOutcome(section_id, SectionState.FAILED, f"{type(exc).__name__}: {exc}")
            code = str(getattr(exc, 'code', ''))
            if code.startswith(('DOSE_', 'CAMERA_MASK_')) or code == 'CORRECTION_DTYPE_RANGE':
                self.outcomes[section_id]=outcome
                return outcome  # A blocked basis must preserve existing reports too.
        self.outcomes[section_id] = outcome
        if self.config.get("workflow", {}).get("role") in {"processing", "visualization"}:
            from .reports import refresh_session_report
            refresh_session_report(self, section_id, outcome)
        return outcome

    def summary(self) -> list[dict[str, Any]]:
        rows = []
        for section_id, section in self.sections.items():
            outcome = self.outcomes.get(section_id)
            rows.append(
                {
                    "section": section_id,
                    "title": section.title,
                    "state": self.status(section_id).value,
                    "requires": list(section.requires),
                    "produces": list(section.produces),
                    "missing": list(self.missing_requirements(section_id)),
                    "message": outcome.message if outcome is not None else "",
                }
            )
        return rows
