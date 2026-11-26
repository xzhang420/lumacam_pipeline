"""Portable ex situ comparison of explicitly selected image products."""
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from . import dose_normalization
from .exsitu_sources import frames as source_frames, resolve_input
from .reducers import area_support, pixel_support
from .measurements import ob_roi_support, region_mask


def _text(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Declare {label} as nonempty text.")
    return value.strip()


def _positive(value, label):
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{label} must be a positive finite number.")
    return float(value)


def _identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _only_keys(record, allowed, label):
    extra = set(record) - set(allowed.split())
    if extra:
        raise ValueError(f"Unknown {label} setting(s): {', '.join(sorted(extra))}")


def _unit(value):
    return {"um": "µm", "μm": "µm", "count": "counts"}.get(value, value)


def _quantities(sample):
    _only_keys(sample, "sample variant cohort_id quantity_kind unit normalization_basis calibration pixel_size_um scale_basis images manifest rois targets count_statistic ob_comparison_grid", "sample")
    kind = sample.get("quantity_kind")
    unit = _unit(_text(sample.get("unit"), "image unit"))
    if kind == "reconstructed_counts":
        if unit != "counts":
            raise ValueError("Reconstructed count images require unit counts.")
        basis = "reconstructed_counts"
    elif kind == "normalized_counts":
        basis = _text(sample.get("normalization_basis"), "normalization basis for corrected counts")
        if unit in {"µm", "1"}:
            raise ValueError("Normalized count images require a compatible count unit.")
    elif kind == "calibrated_thickness":
        calibration = sample.get("calibration") or {}
        _positive(calibration.get("reference_thickness_um"), "Known reference thickness in µm")
        _text(calibration.get("basis"), "calibration basis for an existing equivalent 6Li thickness image")
        if unit != "µm":
            raise ValueError("Calibrated thickness images require micrometres.")
        basis = json.dumps(calibration, sort_keys=True, ensure_ascii=False)
    else:
        raise ValueError("Choose reconstructed_counts, normalized_counts, or calibrated_thickness.")
    scale = sample.get("pixel_size_um")
    if scale is not None:
        _positive(scale, "Object-plane pixel size in µm")
        _text(sample.get("scale_basis"), "pixel scale basis")
    return kind, unit, basis, scale


def _as_list(value, label, *, empty=False):
    if not isinstance(value, list) or (not empty and not value) or any(not isinstance(v, dict) for v in value):
        raise ValueError(f"{label} must be a list of records" + ("." if empty else " with at least one entry."))
    return value


def _named(items, label):
    rows = _as_list(items, label, empty=True)
    names = [_text(row.get("name"), label + " name") for row in rows]
    if len(set(names)) != len(names):
        raise ValueError(f"Duplicate {label} names.")
    return rows


def _check_metadata(sample, kind, unit, basis, info):
    found = info.get("quantity_kind")
    if found not in (None, "", "unknown", kind):
        raise ValueError(f"Image metadata declares {found}, recipe declares {kind}.")
    if info.get("unit") and _unit(str(info["unit"]).strip()) != unit:
        raise ValueError(f"Image metadata unit disagrees with the recipe ({info['unit']}, {unit}).")
    if kind == "calibrated_thickness" and info.get("reference_thickness_um") is not None:
        if not math.isclose(float(info["reference_thickness_um"]), sample["calibration"]["reference_thickness_um"]):
            raise ValueError("Recorded reference thickness disagrees with the recipe.")
    contract = info.get(dose_normalization.FIELD)
    if contract:
        dose_normalization.validate_basis(contract)
        if kind == "reconstructed_counts":
            raise ValueError("Dose-normalized counts cannot be declared native reconstructed counts.")
        if kind == "normalized_counts":
            return f"{basis} | target dose {contract['target_dose']} {contract['dose_unit']}"
    if kind == "calibrated_thickness" and info.get("reference_identity"):
        return f"{basis} | reference {info['reference_identity']}"
    return basis


def _match_signal(rows):
    """Retain per-frame evidence; only enable cross-variant plots for the same acquisitions and pixels."""
    if not rows:
        return pd.DataFrame()
    table = pd.DataFrame(rows)
    table["comparison_status"] = "matched"
    for _, group in table.groupby(["cohort_id", "target"], sort=False):
        conditions = []
        support_sets = []
        if group.exposure_s.isna().any():
            conditions.append("unverified_exposure")
        for _, v in group.groupby(["sample", "variant"], sort=False):
            keys = list(zip(v.run_id, v.frame_id))
            if not v.independent_run.all() or any(not r for r, _ in keys) or len(keys) != len(set(keys)):
                conditions.append("missing_or_ambiguous_run_identity")
            support_sets.append(set(zip(keys, v.support_id, v.target_definition, v.scale_key, v.exposure_s.fillna(-1))))
        for field in ("count_statistic","normalization_basis","scale_basis","method"):
            if field in group and group[field].nunique(dropna=False) != 1:
                conditions.append("incompatible_" + field)
        if len(support_sets) < 2:
            conditions.append("single_series")
        elif any(s != support_sets[0] for s in support_sets[1:]):
            conditions.append("unmatched_frames_geometry_or_exposure")
        if (group.status != "ok").any():
            conditions.append("fit_requires_review")
        if conditions:
            table.loc[group.index, "comparison_status"] = ";".join(conditions)
    return table


def _publish_new_directory(stage, destination):
    # On POSIX a directory rename may replace an empty destination. Reserve it
    # exclusively first; on Windows a directory rename already refuses replacement.
    if os.name == "nt":
        os.rename(stage, destination)
        return
    destination.mkdir(exist_ok=False)
    try:
        os.rename(stage, destination)
    except OSError:
        if not any(destination.iterdir()):
            destination.rmdir()
        raise


def _assign_common_measured(rows, candidates):
    """Record complete intersections on an explicitly shared comparison grid."""
    for key, members in candidates.items():
        if len(members) < 2:
            continue
        common = np.logical_and.reduce([mask for _, _, mask in members])
        count = int(common.sum())
        if not count:
            continue
        identity = _identity([key, hashlib.sha256(common.tobytes()).hexdigest()])
        for index, image, _ in members:
            row = rows[index]
            row.update(ob_common_support_id=identity, ob_common_measured_pixels=count,
                       ob_common_measured_area_mm2=count * (row['pixel_size_um']/1000)**2,
                       ob_common_measured_mean=float(image[common].mean()))


def _summarize_roi_rows(frames, summarize_repeats):
    comparisons = frames.copy()
    keys = ["acquisition_basis", "roi_definition"]
    if "ob_support_policy" in comparisons:
        footprint = comparisons["ob_support_policy"].notna()
        common = footprint & comparisons["ob_common_support_id"].fillna("").ne("")
        comparisons["ob_summary_basis"] = ""
        comparisons.loc[footprint, "ob_summary_basis"] = (
            comparisons.loc[footprint, "ob_support_policy"] + ":"
            + comparisons.loc[footprint, "ob_primary_support_sha256"])
        comparisons.loc[common, "ob_summary_basis"] = "common:" + comparisons.loc[common, "ob_common_support_id"]
        comparisons.loc[common, "mean"] = comparisons.loc[common, "ob_common_measured_mean"]
        comparisons.loc[common, "status"] = "ok"
        keys.append("ob_summary_basis")
    summaries = []
    for key, group in comparisons.groupby(keys, sort=False):
        summary = summarize_repeats(group).assign(**dict(zip(keys, key)))
        if "ob_summary_basis" in summary and key[-1].startswith("common:"):
            summary["ob_common_measured_pixels"] = int(group["ob_common_measured_pixels"].iloc[0])
        summaries.append(summary)
    return pd.concat(summaries, ignore_index=True)


def run_exsitu(recipe, output, *, validate_only=False):
    """Measure a version-1 JSON recipe. Validation reads inputs but publishes nothing."""
    from .exsitu_roi import measure_rois, summarize_repeats
    from .exsitu_resolution import fit_target
    from .exsitu_report import draw_overlay, draw_fit, publish_report
    recipe_path = Path(recipe).expanduser().resolve()
    raw = recipe_path.read_bytes()
    config = json.loads(raw)
    if not isinstance(config, dict) or type(config.get("schema_version")) is not int or config["schema_version"] != 1:
        raise ValueError("Expected ex situ recipe schema_version 1.")
    _only_keys(config, "schema_version samples rois targets input_fingerprints", "recipe")
    pinned = config.get("input_fingerprints")
    if pinned is not None and not isinstance(pinned, list):
        raise ValueError("Invalid replay input fingerprints.")
    target_dir = Path(output).expanduser().resolve()
    if target_dir.exists():
        raise FileExistsError(f"Choose a new result folder: {target_dir}")
    samples = _as_list(config.get("samples"), "samples")
    if not validate_only:
        target_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".exsitu-", dir=None if validate_only else target_dir.parent) as temporary:
        stage = Path(temporary) / "results"
        if not validate_only:
            stage.mkdir()
        images_used, fingerprints, rows, fits, illustrations = [], [], [], [], []
        seen_samples, seen_paths = set(), set()
        common_candidates = {}
        for idx, sample in enumerate(samples):
            name = _text(sample.get("sample"), "sample name")
            variant = _text(sample.get("variant"), "image variant")
            if (name, variant) in seen_samples:
                raise ValueError(f"Duplicate sample and variant: {name}, {variant}")
            seen_samples.add((name, variant))
            cohort = _text(sample.get("cohort_id", name), "comparison cohort")
            kind, unit, basis, declared_scale = _quantities(sample)
            comparison_grid = _text(sample["ob_comparison_grid"], "shared OB comparison grid") if "ob_comparison_grid" in sample else None
            rois = _named(sample.get("rois", config.get("rois", [])), "ROI")
            targets = _named(sample.get("targets", config.get("targets", [])), "target")
            for roi in rois:
                _only_keys(roi, "name region roi mask methods primary_method active_threshold electrode_area_mm2 include_imputed trim_fraction ob_support_policy", "ROI")
                if roi.get("region") not in {"whole","rectangle","circle","polygon"}:
                    raise ValueError("Declare each ROI region as whole, rectangle, circle or polygon.")
            for target in targets:
                _only_keys(target, "name type bounds geometry exclude_bounds saturation_counts", "resolution target")
                if target.get("type") not in {"edge", "circle"} or "bounds" not in target:
                    raise ValueError("A target requires a circle or edge type and explicit crop bounds.")
            if not (rois or targets):
                raise ValueError("Select at least one ROI or target.")
            statistic = sample.get("count_statistic", "unspecified")
            if statistic not in {"unspecified", "native", "sum", "mean"}:
                raise ValueError("Unknown count_statistic. Choose native, sum, mean or unspecified.")
            if targets and (kind != "reconstructed_counts" or statistic not in {"native", "sum"}):
                raise ValueError("Target-resolution fits require reconstructed_counts and an explicit native or disjoint-sum count_statistic.")
            for i, (path, frame, image, states, meta, provenance) in enumerate(source_frames(sample, recipe_path.parent)):
                identity = path.stat()
                key = (identity.st_dev, identity.st_ino or path, provenance.get("resolved_hdu", frame.get("fits_hdu")))
                if key in seen_paths:
                    raise ValueError(f"Image selected twice: {path}")
                seen_paths.add(key)
                scale = declared_scale or meta.get("pixel_size_um")
                scale_basis = sample.get("scale_basis") if declared_scale else ("recorded image scale" if scale else None)
                if scale is not None:
                    _positive(scale, "image pixel size")
                recorded_statistic = meta.get("recorded_count_statistic")
                effective_statistic = recorded_statistic if statistic == "unspecified" and recorded_statistic else statistic
                actual_basis = _check_metadata(sample, kind, unit, basis, meta)
                if declared_scale and meta.get("pixel_size_um") and not math.isclose(declared_scale, float(meta["pixel_size_um"])):
                    raise ValueError("Image pixel scale disagrees with recipe.")
                run = _text(frame["run_id"], "run identity") if frame.get("run_id") is not None else ""
                frame_id = _text(frame["frame_id"], "frame identity") if frame.get("frame_id") is not None else ""
                exposure = frame.get("exposure_s")
                if exposure is not None:
                    _positive(exposure, "represented exposure seconds")
                independent = frame.get("independent_run", True)
                if not isinstance(independent, bool):
                    raise ValueError("independent_run must be true or false.")
                acquisition_basis = (f"{effective_statistic}, {exposure:g} s" if exposure else f"{effective_statistic}, exposure unspecified") if kind == "reconstructed_counts" else actual_basis
                rec = dict(acquisition_basis=acquisition_basis, count_statistic=effective_statistic, independent_run=independent, sample=name, variant=variant, cohort_id=cohort, image=path.name, run_id=run,
                           frame_id=frame_id, exposure_s=exposure, quantity_kind=kind, unit=unit,
                           normalization_basis=actual_basis, pixel_size_um=scale, scale_basis=scale_basis)
                rec["basis_source"] = "recorded_and_declared" if meta.get("quantity_kind") else "recipe_only"
                record = dict(**rec, path=str(path), **provenance)
                images_used.append(record)
                fingerprint = {"image_sha256":provenance["sha256"], "manifest_sha256":provenance.get("manifest_sha256"),
                               "hdu":provenance.get("resolved_hdu"), "companions":sorted(
                                   (c["role"], c["sha256"]) for c in provenance.get("companions", []))}
                fingerprints.append(_identity(fingerprint))
                if pinned is not None and (len(fingerprints) > len(pinned) or fingerprints[-1] != pinned[len(fingerprints)-1]):
                    raise ValueError(f"Replay input changed: {path.name}")
                identity_label = f"{path.name} • run {run}" if run else path.name
                if rois:
                    measurements = measure_rois(image, rois, quantity_kind=kind, unit=unit, pixel_size_um=scale, pixel_states=states)
                    for roi, row in zip(rois, measurements):
                        row["roi_definition"] = _identity([roi, image.shape, scale, scale_basis])
                        if "ob_support_policy" in row:
                            row.update(ob_common_support_id="", ob_comparison_grid=comparison_grid or "",
                                       ob_common_measured_mean=np.nan, ob_common_measured_pixels=0, ob_common_measured_area_mm2=np.nan)
                            if comparison_grid and scale is None:
                                raise ValueError("A shared OB comparison grid requires a verified object-plane scale.")
                            if comparison_grid and row['ob_measured_union_pixels'] and not validate_only:
                                selected = region_mask(image.shape, roi, allow_empty=True)
                                _, support, _, _, _ = ob_roi_support(
                                    np.asarray(image, dtype=float), states, selected,
                                    include_imputed=roi.get("include_imputed", False), zero_policy="valid")
                                key = (comparison_grid, cohort, kind, unit, acquisition_basis, row["roi_definition"])
                                common_candidates.setdefault(key, []).append((len(rows), image, support["measured_union"][1]))
                        if kind == "reconstructed_counts":
                            if meta.get("count_transforms"):
                                row.update(total_counts=None, total_counts_status="transformed_product")
                            elif effective_statistic not in {"native", "sum"}:
                                row.update(total_counts=None, total_counts_status="unspecified_statistic" if effective_statistic == "unspecified" else "averaged_product")
                        rows.append({**rec, **row})
                    if i == 0 and not validate_only:
                        illustrations.append(draw_overlay(stage, idx, name, variant, image, rois, states, unit=unit, source_label=identity_label))
                for j, target in enumerate(targets):
                    eligible, _, _, _ = pixel_support(image, states, include_imputed=False, include_ob_extrapolated=False)
                    fraction, partial = area_support(image, states)
                    eligible &= ~partial & (fraction == 1)
                    fit_image = np.where(eligible, image, np.nan)
                    result, diagnostic = fit_target(fit_image, target, pixel_size_um=scale)
                    signal, support_id = None, ""
                    if "mask" in diagnostic:
                        mask = np.asarray(diagnostic["mask"], bool)
                        x0, y0, x1, y1 = diagnostic["bounds"]
                        pixels = fit_image[y0:y1, x0:x1][mask]
                        if pixels.size and np.all(pixels >= 0) and np.all(pixels == np.rint(pixels)):
                            signal = float(pixels.sum(dtype=np.float64))
                        support_id = _identity([image.shape, diagnostic["bounds"], hashlib.sha256(mask.tobytes()).hexdigest()])
                    fits.append({**rec, **result, "target":target["name"], "target_definition":_identity(target),
                                 "scale_key":scale or 0, "support_id":support_id, "retained_counts":signal,
                                 "counts_per_second":signal/exposure if signal is not None and exposure else None})
                    if i == 0 and not validate_only:
                        illustrations.append(draw_fit(stage, idx, j, name, variant, result, diagnostic, source_label=identity_label))
        if pinned is not None and len(pinned) != len(fingerprints):
            raise ValueError("Replay input inventory length changed.")
        if validate_only:
            return {"status":"ready", "samples":len(samples), "images":len(images_used),
                    "fit_statuses":[{key:r.get(key) for key in ("sample","variant","image","target","status","reason")} for r in fits]}
        _assign_common_measured(rows, common_candidates)
        frames = pd.DataFrame(rows)
        summary = _summarize_roi_rows(frames, summarize_repeats) if rows else pd.DataFrame()
        signals = _match_signal(fits)
        artifacts = publish_report(stage, frames, summary, signals, illustrations)
        (stage / "recipe_used.json").write_bytes(raw)
        config["input_fingerprints"] = fingerprints
        for sample in config["samples"]:
            entries = [(sample, "manifest")] if "manifest" in sample else [(frame, "path") for frame in sample["images"]]
            for entry, field in entries:
                path = resolve_input(recipe_path.parent, entry[field])
                try:
                    entry[field] = Path(os.path.relpath(path, target_dir)).as_posix()
                except ValueError:  # Windows paths on different drives.
                    entry[field] = str(path)
        (stage / "recipe.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
        (stage / "sources.json").write_text(json.dumps({"schema_version":1, "recipe_sha256":hashlib.sha256(raw).hexdigest(),
                                                         "images":images_used}, indent=2, allow_nan=False), encoding="utf-8")
        artifacts.update(recipe="recipe.json", original_recipe="recipe_used.json", sources="sources.json")
        if target_dir.exists():
            raise FileExistsError(f"Result folder already exists: {target_dir}")
        _publish_new_directory(stage, target_dir)
    return {"status":"complete", "images":len(images_used), "samples":len(samples),
            "artifacts":{key:str(target_dir / path) for key, path in artifacts.items()}}
