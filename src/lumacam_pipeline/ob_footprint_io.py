"""Acquire, bind and persist footprint-aware reference denominators."""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from io import BytesIO
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import tifffile

from . import dose_normalization as dose
from .beam_contract import canonical_windows, validate_nominal_exposures
from .handover import atomic_json, file_digest
from .time_contract import ContractError

FOOTPRINT_SUFFIXES = (".footprint.json", ".footprint.npz", ".footprint.png")
FOOTPRINT_MASKS = ("ob_target", "ob_first_measured", "ob_measured", "ob_extrapolated", "ob_externally_checked")
_BINDING = "lumacam-effective-ob-footprint-v1"
_INDEPENDENCE_CONTRACT = "ob-reference-independence-v5"
_TRANSFORM_TAGS = (
    "normalization_basis", "ob_footprint", "ob_footprint_identity",
    "ReferenceThicknessUm", "BeamCorrectionFactor",
)


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                      default=str, allow_nan=False).encode()).hexdigest()


def _record(path, role):
    path = Path(path).resolve()
    return {"role": role, "path": str(path), "sha256": file_digest(path)}


def recipe_inputs(recipe_path):
    """Parse declarations and capture the exact JSON and geometry-mask bytes."""
    from .ob_footprint import load_recipe
    try:
        recipe_path = Path(recipe_path).expanduser().resolve()
        recipe_record = _record(recipe_path, "ob_footprint_recipe")
        recipe = load_recipe(recipe_path)
        inputs = [recipe_record]
        inputs.extend(_record(path, "ob_footprint_geometry") for path in recipe.input_paths
                      if Path(path).resolve() != recipe_path)
        if any(recipe.sha256.get(row["path"]) != row["sha256"] for row in inputs):
            raise ContractError("SOURCE_CONTENT_CHANGED", "The OB footprint recipe changed during validation.")
        return recipe, inputs
    except (OSError, ValueError, TypeError) as exc:
        if isinstance(exc, ContractError):
            raise
        raise ContractError("OB_FOOTPRINT_RECIPE_INVALID", str(exc)) from exc


def preparation_settings(config):
    from .prepared_inputs import reference_clipping_contract

    corrections = config.get("corrections", {})
    bins = (corrections.get("reference_bin_y", 2), corrections.get("reference_bin_x", 2))
    if any(isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1 for value in bins):
        raise ContractError("REFERENCE_BLOCK_INVALID", "Footprint reference block sizes must be positive integers.")
    return {"bin_y": int(bins[0]), "bin_x": int(bins[1]), "clipping": reference_clipping_contract(corrections)}


def _reference_dependencies(source, rows, config, file_filter):
    from . import backends
    module = backends.nci_data()
    files = {}
    missing = []
    def capture(path, role):
        path = Path(path).resolve()
        if path.is_file():
            files[path] = _record(path, role)
    if Path(source).is_dir():
        layout = module.resolve_nci_experiment(
            source, final_subfolder=config.get("corrections", {}).get("reference_final_subfolder", "final"))
        for run in layout["runs"]:
            for path in module._run_image_paths(run, file_filter=file_filter, include_missing=True):
                if Path(path).is_file():
                    capture(path, "raw_reference")
                else:
                    missing.append(str(Path(path).resolve()))
                capture(str(path) + ".validity.npz", "mask")
                capture(str(path) + ".count_windows.json", "count_window_binding")
            if run.get("metadata_dir"):
                for path in Path(run["metadata_dir"]).glob("*.json"):
                    capture(path, "ob_acquisition_metadata")
        if layout.get("layout_type") == "v2":
            for run_name in layout.get("excluded_runs", []):
                for path in (Path(layout["layout_root"]) / "metadata" / layout["experiment"] / run_name).glob("*.json"):
                    capture(path, "ob_acquisition_metadata")
    elif not Path(source).is_file():
        missing.append(str(Path(source).resolve()))
    for row in rows:
        source_path = row.get("source_read_path", row["source_path"])
        capture(source_path, "raw_reference")
        capture(str(source_path) + ".validity.npz", "mask")
        capture(str(source_path) + ".count_windows.json", "count_window_binding")
    return [files[path] for path in sorted(files)], sorted(set(missing))


@dataclass
class ReferencePlan:
    recipe: object
    identity: str
    recipe_identity: str
    settings: dict
    positions: list
    records: list
    missing: list
    beam_target: float | None


def _verified_windows(row):
    """Return the absolute dose windows only if the TIFF binding matches exactly."""
    binding = row.get("count_window_identity") or {}
    if binding.get("status") != "verified":
        return ()
    windows = canonical_windows(row.get("windows", []))
    keys = ("file_name", "start_unix_ns", "end_unix_ns")
    expected = [{key: item.get(key) for key in keys} for item in windows]
    if not expected or binding.get("included_windows") != expected:
        raise ContractError("OB_FOOTPRINT_COUNT_WINDOWS_MISMATCH",
                            "The verified TIFF count windows differ from the windows used to integrate dose.",
                            source=row["source_path"])
    return tuple(sorted((item["start_unix_ns"], item["end_unix_ns"]) for item in windows))


def _monitor_identity(row):
    return row.get("beam_metrics", {}).get("beam_provenance", {}).get("data_identity")


@dataclass(frozen=True, order=True)
class _Window:
    start: int
    end: int
    placement: str
    source: str

    def conflict(self, other):
        return ContractError(
            "OB_FOOTPRINT_EXPOSURE_OVERLAP",
            f"Placement {self.placement!r} shares count-contributing time with {other.placement!r}.",
            source=self.source, matching_source=other.source, identity_kind="overlapping verified exposure windows",
            overlap_window_ns=[max(self.start, other.start), min(self.end, other.end)],
        )


def _placement_windows(position, *, unique_sources=False):
    grouped = {}
    seen = set()
    placement = position["acquisition_id"]
    for row in position["rows"]:
        basis, windows = _monitor_identity(row), row["verified_windows"]
        if unique_sources and (basis, windows) in seen:
            # Identical complete timing is permitted only if the decoded
            # payload and validity agree. Loading verifies them explicitly.
            continue
        seen.add((basis, windows))
        if windows:
            grouped.setdefault(basis, []).extend(
                _Window(start, end, placement, row["source_path"]) for start, end in windows)
    return grouped


def _check_intra_placement(position):
    for windows in _placement_windows(position, unique_sources=True).values():
        previous = None
        for item in sorted(windows):
            if previous is not None and item.start < previous.end:
                raise item.conflict(previous)
            previous = item


class _WindowIndex:
    """Prefix maxima for two different placements support logarithmic overlap queries."""

    def __init__(self, windows):
        self.starts = []
        self.prefix = []
        best = []
        for window in sorted(windows):
            options = [window, *(item for item in best if item.placement != window.placement)]
            same = next((item for item in best if item.placement == window.placement), None)
            if same is not None and same.end >= window.end:
                options[0] = same
            best = sorted(options, key=lambda item: (-item.end, item.placement, item.source))[:2]
            self.starts.append(window.start)
            self.prefix.append(best)

    def overlap(self, window):
        index = bisect_left(self.starts, window.end) - 1
        if index < 0:
            return None
        return next((item for item in self.prefix[index]
                     if item.placement != window.placement and item.end > window.start), None)


def _independence_conflicts(positions, witness):
    # Construction is decided without the witness. Any overlap with a
    # construction placement, including an omitted placement, withholds a witness.
    construction = {}
    for position in positions:
        if position["acquisition_id"] != witness:
            for basis, windows in _placement_windows(position).items():
                construction.setdefault(basis, []).extend(windows)
    indices = {basis: _WindowIndex(windows) for basis, windows in construction.items()}
    conflicts = {}
    for position in positions[1:]:
        name = position["acquisition_id"]
        for basis, windows in _placement_windows(position).items():
            if basis not in indices:
                continue
            for window in sorted(windows):
                other = indices[basis].overlap(window)
                if other is not None:
                    conflicts[name] = window.conflict(other)
                    break
            if name in conflicts:
                break
    return conflicts


def plan_reference(config, source, *, beam_path, target_dose, file_filter, primary_records=None):
    """Freeze selected inputs, weights and geometry without decoding counts."""
    from .ob_footprint import ALGORITHM_VERSION
    from .prepared_inputs import _source_records

    corrections = config.get("corrections", {})
    recipe, recipe_records = recipe_inputs(corrections["ob_footprint_recipe"])
    recipe_identity = _digest([row["sha256"] for row in recipe_records])
    settings = preparation_settings(config)
    positions = []
    records = list(recipe_records)
    missing = []
    primary_source = Path(source).expanduser().resolve()
    if recipe.primary.source_dir and Path(recipe.primary.source_dir).resolve() != primary_source:
        raise ContractError("OB_FOOTPRINT_SOURCE_MISMATCH", "The chosen reference differs from the declared primary placement.")
    declarations = [(recipe.primary, primary_source)]
    declarations.extend((item, Path(item.source_dir)) for item in recipe.additional)
    if recipe.validation:
        declarations.append((recipe.validation, Path(recipe.validation.source_dir)))
    for index, (position, path) in enumerate(declarations):
        error = None
        try:
            rows = primary_records if index == 0 and primary_records is not None else _source_records(
                path, config, beam_path=beam_path, file_filter=file_filter, source_role="reference")
            if not rows or not all(Path(row["source_path"]).is_file() for row in rows):
                raise ContractError("OB_FOOTPRINT_SOURCE_MISSING", f"Selected placement has missing reference TIFFs: {path}.")
            rows = [{**row, "verified_windows": _verified_windows(row)} for row in rows]
            if index and not beam_path:
                validate_nominal_exposures([*positions[0]["rows"], *rows])
        except (OSError, ValueError) as exc:
            if index == 0:
                raise
            rows, error = [], str(exc)
        try:
            source_records, unavailable = _reference_dependencies(path, rows, config, file_filter)
        except (OSError, ValueError):
            if index == 0:
                raise
            source_records, unavailable = [], [str(path)]
        if unavailable:
            if index == 0:
                raise ContractError("OB_FOOTPRINT_SOURCE_MISSING", f"Selected primary TIFFs are missing: {unavailable}.")
            error = error or f"Missing reference TIFFs: {unavailable}."
        records.extend(source_records)
        missing.extend(unavailable)
        positions.append({"acquisition_id": position.acquisition_id, "source": str(path), "rows": rows,
                          "content": source_records, "error": error})
    if beam_path:
        from .prepared_inputs import input_content_records
        records.extend(input_content_records([("beam_history", beam_path)]))
    identity = _digest({
        "algorithm": ALGORITHM_VERSION, "independence_contract": _INDEPENDENCE_CONTRACT,
        "recipe": recipe_identity, "settings": settings,
        "content": records, "missing": missing, "target_dose": target_dose,
        "positions": positions, "variant": file_filter,
    })
    return ReferencePlan(recipe, identity, recipe_identity, settings, positions, records, missing, target_dose)


def _source_tokens(row, payload_sha):
    """Identifiers that survive path changes or TIFF re-encoding."""
    tokens = {("TIFF bytes", payload_sha)}
    binding = row.get("count_window_identity") or {}
    if binding.get("status") == "verified":
        tokens.update(("verified exposure window", item["start_unix_ns"], item["end_unix_ns"])
                      for item in binding["included_windows"])
        if row.get("verified_manifest_run"):
            tokens.add(("verified acquisition run", *row["verified_manifest_run"]))
    return tokens


def _dose_verification(row, target):
    """Check actual, fully observed monitor coverage and count-bound timing."""
    from .beam_contract import validate_bounded_audit

    metrics = row.get("beam_metrics", {})
    provenance = metrics.get("beam_provenance", {})
    audit = metrics.get("beam_gap_audit")
    level = metrics.get("total_beam_integral")
    identity = provenance.get("data_identity")
    if audit and audit.get("estimated_dose") is True:
        return "estimated_dose"
    if not all(isinstance(value, (int, float)) and not isinstance(value, bool)
               and np.isfinite(value) and value > 0 for value in (target, level)):
        return "missing_or_nonpositive_dose"
    if (not isinstance(identity, str) or not identity or not _verified_windows(row)
            or any(window.get("timing_quality") != "measured" for window in row["windows"])):
        return "count_windows_not_verified_measured"
    if provenance.get("gap_policy") == "bounded_hold":
        if (not audit or audit.get("estimated_dose") is not False or audit.get("action") != "observed"
                or audit.get("beam_source_identity") != identity):
            return "beam_monitor_coverage_unverified"
        validate_bounded_audit(audit, row["windows"], dose=level)
    elif (provenance.get("gap_policy") != "strict" or not provenance.get("supporting_intervals")
          or not provenance.get("max_interval_seconds")):
        return "beam_monitor_coverage_unverified"
    return "verified_measured"


def _load_position(position, expected_shape, beam_target, known_sources, *, off_mode_inputs=None):
    from .ob_footprint import ReferencePosition
    from .pixel_states import read_pixel_states

    _check_intra_placement(position)
    frames, masks, frame_ids, factors, groups = [], [], [], [], []
    position_sources, duplicates, reconstructions = {}, [], {}
    expected_hashes = {row["path"]: row["sha256"] for row in position["content"]}
    for row in position["rows"]:
        frame = Path(row.get("source_read_path", row["source_path"]))
        path = str(frame.resolve())
        if path in frame_ids and beam_target is not None:
            raise ContractError("OB_FOOTPRINT_NOT_INDEPENDENT",
                                f"Repeated resolved reference path has ambiguous dose selection: {frame}.")
        if Path(str(frame) + ".normalization.json").exists() or has_footprint(frame):
            raise ContractError("OB_FOOTPRINT_TRANSFORMED_INPUT", f"Use native reconstructed reference counts: {frame}.")
        payload = frame.read_bytes()
        payload_sha = hashlib.sha256(payload).hexdigest()
        if payload_sha != expected_hashes.get(path):
            raise ContractError("SOURCE_CONTENT_CHANGED", f"The reference TIFF changed after planning: {frame}.")
        binding = row.get("count_window_identity") or {}
        if binding.get("status") == "verified" and binding.get("source_sha256") != payload_sha:
            raise ContractError("SOURCE_CONTENT_CHANGED", f"The reference TIFF differs from its verified count windows: {frame}.")
        with tifffile.TiffFile(BytesIO(payload)) as handle:
            page = handle.pages[0]
            orientation = page.tags.get("Orientation")
            if orientation is not None and int(orientation.value) != 1:
                raise ContractError("OB_FOOTPRINT_GRID_MISMATCH", f"Non-native TIFF orientation: {frame}.")
            description = page.description or ""
            try:
                metadata = json.loads(description)
            except ValueError:
                metadata = {}
            if isinstance(metadata, dict) and any(key in metadata for key in _TRANSFORM_TAGS):
                raise ContractError("OB_FOOTPRINT_TRANSFORMED_INPUT", f"Use native reconstructed reference counts: {frame}.")
            native_image = np.asarray(handle.asarray())
        image = np.asarray(native_image, dtype=np.float32)
        if image.shape != tuple(expected_shape):
            raise ContractError("OB_FOOTPRINT_GRID_MISMATCH", f"Reference shape {image.shape} differs from the declared native grid: {frame}.")
        native_sha = hashlib.sha256(np.ascontiguousarray(image, dtype="<f4").tobytes()).hexdigest()
        validity_path = str(Path(str(frame) + ".validity.npz").resolve())
        validity_sha = expected_hashes.get(validity_path)
        if row["verified_windows"]:
            window_id = (_monitor_identity(row), row["verified_windows"])
            native_dtype = native_image.dtype.newbyteorder("<")
            reconstruction_sha = hashlib.sha256(np.ascontiguousarray(native_image, dtype=native_dtype).tobytes()).hexdigest()
            identity = (native_dtype.str, reconstruction_sha, validity_sha)
            previous = reconstructions.setdefault(window_id, (path, identity))
            if previous[1] != identity:
                raise ContractError(
                    "OB_FOOTPRINT_CONFLICTING_RECONSTRUCTIONS",
                    "The same verified count windows produced conflicting detector counts or validity masks.",
                    source=path, matching_source=previous[0], identity_kind="conflicting verified reconstructions",
                    count_windows_ns=row["verified_windows"],
                )
        tokens = _source_tokens(row, payload_sha) | {("detector pixels", native_sha), ("resolved source path", path)}
        group = row.get("acquisition_group", position["acquisition_id"])
        for token in sorted(tokens):
            previous = known_sources.get(token)
            if previous is not None:
                raise ContractError(
                    "OB_FOOTPRINT_NOT_INDEPENDENT",
                    f"Placement {position['acquisition_id']!r} shares {token[0]} with {previous['placement']!r}. "
                    "An independent placement or witness could not be established; the original measured support remains available.",
                    source=path, matching_source=previous["source"], identity_kind=token[0],
                )
        duplicate = next(((token, position_sources[token]) for token in sorted(tokens)
                          if token[0] != "verified acquisition run" and token in position_sources), None)
        exposure = ([(window.get("start_unix_ns"), window.get("end_unix_ns")) for window in row.get("windows", [])],
                    row.get("beam_metrics", {}).get("total_beam_integral"))
        for token in tokens:
            position_sources.setdefault(token, {"source": path, "placement": position["acquisition_id"],
                                                "exposure": exposure, "validity_sha": validity_sha})
        if duplicate:
            token, previous = duplicate
            if (exposure[1] != previous["exposure"][1] or validity_sha != previous["validity_sha"]):
                raise ContractError(
                    "OB_FOOTPRINT_CONFLICTING_RECONSTRUCTIONS",
                    "Matching detector counts have conflicting dose or validity evidence.",
                    source=path, matching_source=previous["source"], identity_kind="conflicting verified reconstructions",
                )
            duplicates.append({"source": path, "matching_source": previous["source"], "identity_kind": token[0],
                               "exposure_conflict": exposure != previous["exposure"],
                               "count_windows_ns": exposure[0], "beam_integral": exposure[1],
                               "tiff_sha256": payload_sha, "detector_pixel_sha256": native_sha})
            if off_mode_inputs is None:
                continue
        try:
            states, consumed = read_pixel_states(frame, image, return_content_records=True)
        except (OSError, ValueError):
            if duplicate and off_mode_inputs is not None:
                off_mode_inputs.append(None)
                continue
            raise
        if {item["sha256"] for item in consumed if item["path"] == validity_path} != (
                {expected_hashes[validity_path]} if validity_path in expected_hashes else set()):
            raise ContractError("SOURCE_CONTENT_CHANGED", f"Reference validity changed after planning: {frame}.")
        factor = dose.factor(row["beam_metrics"]["total_beam_integral"], beam_target) if beam_target is not None else 1.
        normalized = image / factor
        if off_mode_inputs is not None:
            off_mode_inputs.append((normalized, {name: states[name] for name in ("invalid", "imputed", "masked_out")}))
        if duplicate:
            continue
        pixels = ~states["invalid"] & ~states["imputed"] & ~states["masked_out"]
        frames.append(normalized)
        masks.append(pixels)
        frame_ids.append(path)
        groups.append(group)
        metrics = row.get("beam_metrics", {})
        audit = metrics.get("beam_gap_audit")
        compact_audit = ({key: audit.get(key) for key in (
            "policy", "action", "estimated_dose", "hold_limit_seconds", "normal_max_interval_seconds",
            "total_gap_seconds", "longest_gap_seconds", "held_dose_span", "total_beam_integral",
            "intervals", "exposure_windows", "beam_source_identity",
        )} if audit else None)
        factors.append({"source": path, "factor": factor if np.isfinite(factor) else None,
                        "nominal_exposure_s": row.get("nominal_effective_exposure_s"),
                        "dose": metrics.get("total_beam_integral"), "beam_gap_audit": compact_audit,
                        "verification": _dose_verification(row, beam_target),
                        "beam_source_identity": metrics.get("beam_provenance", {}).get("data_identity"),
                        "beam_gap_policy": metrics.get("beam_provenance", {}).get("gap_policy"),
                        "tiff_sha256": payload_sha, "detector_pixel_sha256": native_sha,
                        "verified_acquisition_run": row.get("verified_manifest_run"),
                        "verified_count_windows": binding.get("included_windows") if binding.get("status") == "verified" else None})
    known_sources.update(position_sources)
    monitor_ids = {row["beam_source_identity"] for row in factors}
    common_basis = next(iter(monitor_ids)) if len(monitor_ids) == 1 else None
    estimated = any(item["verification"] == "estimated_dose" for item in factors)
    measured = bool(factors and common_basis and all(item["verification"] == "verified_measured" for item in factors))
    return ReferencePosition(position["acquisition_id"], tuple(frames), tuple(frame_ids),
                             valid_masks=tuple(masks), acquisition_groups=tuple(groups),
                             dose_evidence={"frames": factors, "target": beam_target, "common_basis_id": common_basis,
                                            "estimated_dose": True if estimated else False if measured else None,
                                            "duplicate_exposure_conflict": any(item["exposure_conflict"] for item in duplicates),
                                            "excluded_duplicate_frames": duplicates})


def prepare_reference(config, source, *, beam_path, target_dose, file_filter, primary_records=None, plan=None):
    """Construct the denominator from verified native, pre-floor reference counts."""
    from .ob_footprint import build_footprint
    from .prepared_inputs import verify_input_content_records

    plan = plan or plan_reference(config, source, beam_path=beam_path, target_dose=target_dose,
                                  file_filter=file_filter, primary_records=primary_records)
    known_sources = {}
    witness = plan.recipe.validation.acquisition_id if plan.recipe.validation else None
    conflicts = _independence_conflicts(plan.positions, witness)
    off_mode_inputs = []
    primary = _load_position(plan.positions[0], plan.recipe.grid_shape, plan.beam_target, known_sources,
                             off_mode_inputs=off_mode_inputs)
    loaded, failures = {}, []
    for position in plan.positions[1:]:
        try:
            if position["acquisition_id"] in conflicts:
                raise conflicts[position["acquisition_id"]]
            if position["error"]:
                raise ValueError(position["error"])
            loaded[position["acquisition_id"]] = _load_position(
                position, plan.recipe.grid_shape, plan.beam_target, known_sources)
        except (OSError, ValueError) as exc:
            if getattr(exc, "code", None) == "SOURCE_CONTENT_CHANGED":
                raise
            failures.append({"acquisition_id": position["acquisition_id"], "source": position["source"],
                             "reason": str(exc), "code": getattr(exc, "code", "SOURCE_UNAVAILABLE"),
                             **getattr(exc, "details", {})})
        # Even a withheld construction input cannot supply an independent witness.
        if not plan.recipe.validation or position["acquisition_id"] != plan.recipe.validation.acquisition_id:
            raw_hashes = {row["path"]: row["sha256"] for row in position["content"] if row["role"] == "raw_reference"}
            position_rows = {row["source_path"]: row for row in position["rows"]}
            for path, digest in raw_hashes.items():
                for token in _source_tokens(position_rows.get(path, {}), digest):
                    known_sources.setdefault(token, {"source": path, "placement": position["acquisition_id"]})
    clipping = plan.settings["clipping"]
    from . import backends

    module = backends.nci_data()
    legacy_control = None
    legacy_comparison_failure = None
    try:
        if any(item is None for item in off_mode_inputs):
            raise ValueError("The unguarded comparison requires readable validity for every originally selected frame.")
        off_mode_frames, off_mode_states = zip(*off_mode_inputs)
        legacy_control = module.process_reference_images(
            off_mode_frames, bin_y=plan.settings["bin_y"], bin_x=plan.settings["bin_x"],
            scientific_policy="v3", pixel_states=off_mode_states)
        if clipping["enabled"]:
            legacy_control, _ = module.clip_image_to_circular_roi_percentile(
                legacy_control, clipping["roi"], percentile=clipping["percentile"])
    except ValueError as exc:
        legacy_comparison_failure = str(exc)
    result = build_footprint(
        plan.recipe, primary,
        additional=tuple(loaded[item.acquisition_id] for item in plan.recipe.additional if item.acquisition_id in loaded),
        validation=loaded.get(plan.recipe.validation.acquisition_id) if plan.recipe.validation else None,
        bin_y=plan.settings["bin_y"], bin_x=plan.settings["bin_x"],
        clip_roi=clipping.get("roi"), clip_percentile=clipping.get("percentile") if clipping["enabled"] else None,
        legacy_control=legacy_control,
    )
    verify_input_content_records(plan.records)
    masks = dict(zip(FOOTPRINT_MASKS, (result.target, result.first_measured, result.measured, result.estimated,
                                      result.externally_checked)))
    maps = {**masks, "ob_unsupported": result.unsupported,
            "measured_control": np.asarray(result.measured_control, dtype=np.float32),
            "first_measured_control": np.asarray(result.first_measured_control, dtype=np.float32),
            "ob_reference_imputed": result.imputed,
            **{f"cause_{name}": data for name, data in result.causes.items()}, **result.maps}
    observed_positions = [primary, *loaded.values()]
    warnings = list(result.diagnostics["warnings"])
    warnings.extend(item["reason"] for item in failures if "identity_kind" in item)
    rejected = result.diagnostics["overlap"].get("rejected_sources", [])
    if (any(item["reason"] == "estimated_dose" for item in rejected)
            or (result.diagnostics.get("rim") or {}).get("independent_reference_status") == "estimated_dose"):
        warnings.append("A placement or independent witness was withheld because its comparison uses an estimated beam dose.")
    rim = result.diagnostics.get("rim")
    witness_failure = next((item for item in failures if item["acquisition_id"] == witness), None)
    if rim and witness_failure:
        status = {
            "OB_FOOTPRINT_EXPOSURE_OVERLAP": "overlapping_verified_exposure_windows",
            "OB_FOOTPRINT_NOT_INDEPENDENT": "source_or_acquisition_group_not_independent",
            "OB_FOOTPRINT_CONFLICTING_RECONSTRUCTIONS": "conflicting_verified_reconstructions",
        }.get(witness_failure["code"])
        if status:
            rim["independent_reference_status"] = status
    rim_status = (rim or {}).get("independent_reference_status")
    if (any(item["reason"] == "unverified_common_reference_or_dose_basis" for item in rejected)
            or rim_status == "unverified_common_reference_or_dose_basis"):
        warnings.append("A placement or independent witness was withheld because its common measured dose or count-window evidence could not be verified.")
    if (any(item["reason"] == "conflicting_duplicate_exposure_evidence" for item in rejected)
            or rim_status == "conflicting_duplicate_exposure_evidence"):
        warnings.append("A placement or independent witness was withheld because duplicate frames carry conflicting count windows or doses.")
    warnings.extend(f"Placement {item.acquisition_id!r} has duplicate frames. Each matching payload contributes once."
                    for item in observed_positions if item.dose_evidence["excluded_duplicate_frames"])
    diagnostics = {**result.diagnostics, "failed_optional_positions": failures, "warnings": warnings,
                   "off_mode_comparison_failure": legacy_comparison_failure,
                   "position_dose": {item.acquisition_id: item.dose_evidence for item in observed_positions}}
    binding = {"contract": _BINDING, "independence_contract": _INDEPENDENCE_CONTRACT,
               "identity": plan.identity, "recipe_identity": plan.recipe_identity,
               "mode": plan.recipe.mode, "settings": plan.settings, "diagnostics": diagnostics,
               "source_content_records": plan.records, "missing_paths": plan.missing,
               "artifact": "effective_reference.tiff"}
    valid = result.measured | result.estimated
    if not valid.any():
        raise ContractError("REFERENCE_ALL_INVALID", "No positive eligible footprint denominator remains.")
    details = {"image": np.asarray(result.denominator, dtype=np.float32), "valid_mask": valid,
               "imputed_mask": result.imputed, "masked_out_mask": ~result.target,
               "invalid_reasons": {"OB_UNSUPPORTED": result.unsupported, "OB_EXTRAPOLATED": result.estimated},
               "pixel_state_details": masks, "maps": maps, "ob_footprint": binding,
               "preparation": {"operator": "ob_footprint", "bin_y": plan.settings["bin_y"], "bin_x": plan.settings["bin_x"]}}
    primary_rows = plan.positions[0]["rows"]
    inventory = {"selected_sources": list(dict.fromkeys(row["source_path"] for row in primary_rows)),
                 "successful_sources": list(primary.frame_ids), "failed_sources": [], "status": "complete",
                 "source_content_records": plan.records}
    if beam_path:
        basis = dose.basis(plan.beam_target, primary_rows)
        evidence = dose.evidence(primary_rows, basis, successful=primary.frame_ids, reference=True)
        basis["reference_weights"] = evidence["reference_weights"]
        inventory.update(evidence)
    return details, inventory


def artifact_records(path, *, required=False):
    return [{**_record(str(path) + suffix, role), **({"required": True} if required else {})}
            for suffix, role in zip(("", *FOOTPRINT_SUFFIXES),
                ("effective_ob_reference", "ob_footprint_metadata", "ob_footprint_maps", "ob_footprint_qc"))]


def has_footprint(path):
    return any(Path(str(path) + suffix).exists() for suffix in FOOTPRINT_SUFFIXES)


def read_artifact(path, *, expected=None):
    """Verify the complete reference artifact and cross-check the pixel support."""
    try:
        path = Path(path)
        binding = json.loads(Path(str(path) + ".footprint.json").read_text(encoding="utf-8"))
        if not isinstance(binding, dict) or binding.get("contract") != _BINDING:
            raise ValueError("Missing or invalid footprint artifact contract.")
        if binding.get("independence_contract") != _INDEPENDENCE_CONTRACT:
            raise ValueError("Rebuild the reference under a new Preparation name to apply current independence and dose checks.")
        if (binding.get("artifact") != "effective_reference.tiff"
                or binding.get("mode") not in ("measured", "union", "rim")
                or not isinstance(binding.get("identity"), str) or len(binding["identity"]) != 64):
            raise ValueError("Missing or invalid footprint artifact contract.")
        if expected and binding != expected:
            raise ValueError("The footprint binding differs from the normalization evidence.")
        image_bytes = path.read_bytes()
        maps_bytes = Path(str(path) + ".footprint.npz").read_bytes()
        if binding["image_sha256"] != hashlib.sha256(image_bytes).hexdigest() or binding["maps_sha256"] != hashlib.sha256(maps_bytes).hexdigest():
            raise ValueError("The footprint image or maps changed.")
        plot_path = Path(str(path) + ".footprint.png")
        if binding.get("qc_figure") != plot_path.name or binding.get("qc_figure_sha256") != file_digest(plot_path):
            raise ValueError("The footprint QC figure is missing or changed.")
        image = tifffile.imread(BytesIO(image_bytes))
        with np.load(BytesIO(maps_bytes), allow_pickle=False) as saved:
            maps = {key: saved[key] for key in saved.files}
        target, first, measured, estimated, externally_checked, unsupported = (
            maps[key] for key in (*FOOTPRINT_MASKS, "ob_unsupported"))
        if any(mask.shape != image.shape or mask.dtype != np.dtype(bool) for mask in
               (target, first, measured, estimated, unsupported, externally_checked)):
            raise ValueError("Footprint masks must match the native grid and be boolean.")
        valid = measured | estimated
        first_control = maps["first_measured_control"]
        first_imputed = maps["first_measured_imputed"]
        imputed = maps["ob_reference_imputed"]
        if (np.any(first & ~target) or np.any(measured & estimated) or np.any(valid & ~target)
                or any(mask.shape != image.shape or mask.dtype != np.dtype(bool) for mask in (first_imputed, imputed))
                or np.any(first_imputed & ~first) or np.any(imputed & ~valid)
                or first_control.shape != image.shape or np.any(~np.isfinite(first_control[first]) | (first_control[first] <= 0))
                or np.any(externally_checked & ~estimated) or not np.array_equal(unsupported, target & ~valid)
                or not np.array_equal(valid, np.isfinite(image) & (image > 0))
                or maps["measured_control"].shape != image.shape
                or not np.array_equal(image[measured], maps["measured_control"][measured])):
            raise ValueError("The saved denominator and footprint masks are inconsistent.")
        return binding, maps
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ContractError("PREPARED_OB_FOOTPRINT_INVALID",
                            f"Incomplete or incompatible OB footprint artifact {path}: {exc}") from exc


def validate_binding(path, binding, config):
    """A verified preparation must match the active footprint declaration."""
    _, records = recipe_inputs(config["corrections"]["ob_footprint_recipe"])
    if (binding.get("recipe_identity") != _digest([item["sha256"] for item in records])
            or binding.get("settings") != preparation_settings(config)):
        raise ContractError("PREPARED_OB_FOOTPRINT_INVALID", f"OB declaration or preparation differs from the saved artifact: {path}.")
    for record in binding.get("source_content_records", []):
        source = Path(record["path"])
        if source.is_file() and file_digest(source) != record["sha256"]:
            raise ContractError("PREPARED_OB_FOOTPRINT_INVALID", f"Reachable OB preparation input changed: {source}.")
    if any(Path(path).exists() for path in binding.get("missing_paths", [])):
        raise ContractError("PREPARED_OB_FOOTPRINT_INVALID", "An omitted OB placement is now present. Prepare a new reference.")
    return records


def write_artifact(path, details):
    """Write the artifact with the JSON binding as the final atomic record."""
    path = Path(path)
    binding = details["ob_footprint"]
    if path.exists() or has_footprint(path):
        saved_binding, saved_maps = read_artifact(path)
        if (saved_binding["identity"] != binding["identity"]
                or not np.array_equal(tifffile.imread(path), details["image"], equal_nan=True)
                or saved_maps.keys() != details["maps"].keys()
                or any(not np.array_equal(value, saved_maps[key], equal_nan=True)
                       for key, value in details["maps"].items())):
            raise ContractError("OB_FOOTPRINT_OUTPUT_CONFLICT", "Existing footprint preparation differs. Select a new output name.")
        return saved_binding
    from .ob_footprint_plot import write_reference_qc

    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".footprint-") as temporary:
        temporary_path = Path(temporary) / path.name
        tifffile.imwrite(temporary_path, details["image"], metadata={"ob_footprint_identity": binding["identity"]})
        np.savez_compressed(str(temporary_path) + ".footprint.npz", **details["maps"])
        preview = Path(str(temporary_path) + ".footprint.png")
        write_reference_qc(preview, binding, details["maps"])
        saved = {**binding, "image_sha256": file_digest(temporary_path),
                 "maps_sha256": file_digest(str(temporary_path) + ".footprint.npz"),
                 "qc_figure": preview.name, "qc_figure_sha256": file_digest(preview)}
        receipt = str(temporary_path) + ".footprint.json"
        atomic_json(receipt, saved)
        os.replace(temporary_path, path)
        os.replace(str(temporary_path) + ".footprint.npz", str(path) + ".footprint.npz")
        os.replace(preview, str(path) + ".footprint.png")
        os.replace(receipt, str(path) + ".footprint.json")
    return saved


def validate_sample_grid(layout, shape, file_filter):
    """Check native shape and orientation before any footprint results are written."""
    from . import backends

    module = backends.nci_data()
    for run in layout["runs"]:
        for path in module._run_image_paths(run, file_filter=file_filter, include_missing=True):
            if Path(str(path) + ".normalization.json").exists() or has_footprint(path):
                raise ContractError("OB_FOOTPRINT_TRANSFORMED_INPUT", f"Use native reconstructed sample counts: {path}.")
            try:
                with tifffile.TiffFile(path) as handle:
                    page = handle.pages[0]
                    orientation = page.tags.get("Orientation")
                    actual_shape = handle.series[0].shape
                    if actual_shape != shape or orientation is not None and int(orientation.value) != 1:
                        raise ContractError("OB_FOOTPRINT_GRID_MISMATCH",
                                            f"Sample must match the declared detector grid {shape}: {path}.")
                    try:
                        metadata = json.loads(page.description or "")
                    except ValueError:
                        continue
                    if isinstance(metadata, dict) and any(key in metadata for key in _TRANSFORM_TAGS):
                        raise ContractError("OB_FOOTPRINT_TRANSFORMED_INPUT",
                                            f"Use native reconstructed sample counts: {path}.")
            except (OSError, tifffile.TiffFileError):
                # Preserve the existing selected-acquisition failure policy.
                continue
