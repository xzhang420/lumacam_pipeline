"""Read explicitly selected ex situ images and preserve their source evidence."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from . import dose_normalization
from .beam_contract import (
    canonical_windows, load_count_window_binding, normalize_beam_timestamp, validate_count_window_identity,
)
from .handover import MANIFEST, SCHEMA_VERSION, contained_path, file_digest, load_processed_images
from .image_io import read_image
from .pixel_states import image_beam_evidence, read_pixel_states
from .products import is_all_runs_sum


def resolve_input(root, value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Declare a nonempty input path.")
    return (Path(root) / Path(value.strip()).expanduser()).resolve()


def _positive(value, name):
    try:
        number = float(value)
    except (ValueError, TypeError):
        number = math.nan
    if isinstance(value, bool) or not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be positive and finite.")
    return number


def _unit(value):
    return {"um": "µm", "μm": "µm", "count": "counts"}.get(value, value)


def _merge_metadata(destination, origin, source):
    """Populate explicit scientific fields and reject disagreements before merging."""
    if "BeamCorrectionFactor" in source:
        factor = source["BeamCorrectionFactor"]
        if isinstance(factor, bool):
            raise ValueError("Invalid recorded beam correction factor.")
        try:
            if float(factor) != 1.0:
                destination["beam_factor_applied"] = True
        except (ValueError, TypeError) as exc:
            raise ValueError("Invalid recorded beam correction factor.") from exc
    for key in ("quantity_kind", "unit", "pixel_size_um", "reference_thickness_um",
                "reference_identity", "count_statistic", "run_id", "frame_id", "validity_sha256",
                dose_normalization.FIELD):
        value = source.get(key)
        if value in (None, "", "unknown") or (key == "count_statistic" and value == "unspecified"):
            continue
        if key in ("pixel_size_um", "reference_thickness_um"):
            value = _positive(value, key)
            agrees = key not in destination or math.isclose(value, destination[key])
        elif key == dose_normalization.FIELD:
            if key not in destination:
                dose_normalization.validate_basis(value)
            agrees = key not in destination or value == destination[key]
        else:
            if key != "reference_identity" and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"Expected nonempty text for {key} in {origin}.")
            if isinstance(value, str):
                value = value.strip()
            if key == "unit":
                value = _unit(value)
            if key == "count_statistic" and value not in {"native", "sum", "mean", "median"}:
                raise ValueError(f"Unknown count statistic in {origin}.")
            agrees = key not in destination or destination[key] == value
        if not agrees:
            raise ValueError(f"Conflicting {key} in {origin}.")
        destination[key] = value


def _tiff_calibration(path, inline, metadata):
    if path.suffix.lower() not in {".tif", ".tiff"}:
        return []
    import tifffile

    values = [inline["ReferenceThicknessUm"]] if inline.get("ReferenceThicknessUm") is not None else []
    with tifffile.TiffFile(path) as handle:
        page = handle.pages[0]
        if 65004 in page.tags:
            values.append(page.tags[65004].value)
        if 65001 in page.tags:
            _merge_metadata(metadata, "TIFF tag 65001", {"BeamCorrectionFactor": page.tags[65001].value})
        for line in (page.description or "").splitlines():
            label, _, value = line.partition(":")
            if label.strip() == "ReferenceThicknessUm":
                values.append(value.strip())
    return values


def _inline_metadata(path, digest, metadata):
    inline = image_beam_evidence(path)
    _merge_metadata(metadata, f"inline metadata for {path.name}", inline)
    footprint = inline.get("ob_footprint")
    if isinstance(footprint, dict) and footprint.get("identity"):
        _merge_metadata(metadata, f"footprint reference for {path.name}",
                        {"reference_identity":footprint["identity"]})
    basis = inline.get("normalization_basis")
    if isinstance(basis, dict):
        _merge_metadata(metadata, f"inline normalization for {path.name}", basis)
    for value in _tiff_calibration(path, inline, metadata):
        _merge_metadata(metadata, f"reference thickness recorded in {path.name}", {"reference_thickness_um": value})
    sidecar = Path(str(path) + ".normalization.json")
    companions = []
    if sidecar.is_file():
        content = sidecar.read_bytes()
        evidence = json.loads(content)
        if not isinstance(evidence, dict):
            raise ValueError(f"Expected a normalization metadata object in {sidecar}.")
        if ("image_sha256" in evidence or dose_normalization.FIELD in evidence) and evidence.get("image_sha256") != digest:
            raise ValueError(f"Normalization sidecar does not match image bytes: {path}")
        _merge_metadata(metadata, f"normalization sidecar for {path.name}", evidence)
        companions.append(dict(role="normalization", path=str(sidecar), sha256=hashlib.sha256(content).hexdigest()))
    return companions


def _published(path):
    raw = path.read_bytes()
    payload = json.loads(raw)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a processed dataset object: {path}")
    data = load_processed_images(path, scientific_policy="v3")
    if hashlib.sha256(raw).hexdigest() != data["manifest_sha256"] or file_digest(path) != data["manifest_sha256"]:
        raise ValueError(f"Processed manifest changed during reading: {path}")
    indices = {frame_path: index for index, frame_path in enumerate(data["paths"])}
    return payload, data, indices


def _published_windows(record, digest, modern):
    windows = record.get("exposure_windows")
    binding = record.get("count_window_binding")
    total = record.get("total_effective_exposure_s")
    if not windows:
        if binding is not None or (modern and total is not None):
            raise ValueError("Published count-window binding requires actual contributing exposure windows.")
        return None, {}
    rows = canonical_windows(windows)
    duration = math.fsum(row["duration_s"] for row in rows)
    if total is not None and not math.isclose(duration, _positive(total, "Recorded effective exposure"), rel_tol=1e-10, abs_tol=1e-9):
        raise ValueError("Published total_effective_exposure_s disagrees with count-contributing windows.")
    if binding is None and not modern:
        return None, {"unbound_recorded_exposure_s": duration, "exposure_windows": windows}
    if not isinstance(binding, dict) or binding.get("derived_tiff_sha256") != digest:
        raise ValueError("Published count_window_binding does not match the verified TIFF bytes.")
    if modern and total is None:
        raise ValueError("Published count windows require total_effective_exposure_s.")
    for name, expected in (("exposure_start_utc", min(row["start_unix_ns"] for row in rows)),
                           ("exposure_end_utc", max(row["end_unix_ns"] for row in rows))):
        if record.get(name) is not None:
            stamp, _ = normalize_beam_timestamp(record[name])
            if abs(stamp.value - expected) > 1000:
                raise ValueError(f"Published {name} disagrees with count-contributing windows.")
    return duration, {
        "recorded_effective_exposure_s": duration, "count_window_binding": binding,
        "exposure_windows": windows,
    }


def _loose_windows(path):
    sidecar = Path(str(path) + ".count_windows.json")
    if not sidecar.is_file():
        return None, {}, []
    digest = file_digest(sidecar)
    binding = load_count_window_binding(path)
    if not isinstance(binding, dict) or not binding.get("included_windows"):
        raise ValueError(f"No count-contributing windows recorded in {sidecar}.")
    windows = [dict(row, excluded_tpx_files=binding.get("excluded_records", [])) for row in binding["included_windows"]]
    identity = validate_count_window_identity(path, windows, binding=binding)
    if file_digest(sidecar) != digest:
        raise ValueError(f"Count-window sidecar changed during reading: {sidecar}")
    duration = math.fsum(row["duration_s"] for row in canonical_windows(windows))
    return duration, {"recorded_effective_exposure_s": duration, "count_window_binding": identity}, [
        dict(role="count_window_binding", path=str(sidecar), sha256=digest)
    ]


def _published_aggregation(payload, record, state):
    processing = payload.get("processing_settings", {})
    settings = processing.get("images", {})
    quantity = payload.get("quantity") or {}
    nominal = record.get("support", {}).get("nominal_count", 1)
    frames_per_merge = settings.get("frames_per_merge", 1)
    spatial_factor = settings.get("spatial_pixel_merge", 1)
    mode = settings.get("merge_method", "mean")
    aggregate = quantity.get("aggregation")
    statistic = {"temporal_sum": "sum", "temporal_mean": "mean", "temporal_median": "median"}.get(aggregate)
    if frames_per_merge > 1:
        if mode not in {"mean", "median", "sum"}:
            raise ValueError("Unknown published temporal reducer.")
        if statistic and statistic != mode:
            raise ValueError("Published quantity aggregation disagrees with the recorded temporal reducer.")
        statistic = mode
    transforms = []
    if spatial_factor > 1:
        transforms.append("spatial_average")
    if settings.get("white_spot_enabled") or np.any(state.get("imputed_white_spot", False)):
        transforms.append("white_spot_filter")
    if (processing.get("background", {}).get("enabled")
            and ("derivation" in payload.get("required_provenance", {})
                 or "prepared_background_basis" in payload.get("normalization_basis", {}))):
        transforms.append("background_subtraction")
    if (nominal > 1 or aggregate) and statistic is None:
        transforms.append("unidentified_aggregation")
    return statistic, tuple(transforms)


def _identity_and_duration(frame, metadata, contributors, duration, statistic, transforms, provenance):
    details = dict(frame)
    for key in ("run_id", "frame_id"):
        declared = details.get(key)
        recorded = metadata.get(key)
        all_ids = {row[key] for row in contributors if row.get(key) is not None}
        if any(candidate is not None and all_ids - {candidate} for candidate in (declared, recorded)):
            if key == "run_id" and len(all_ids) > 1:
                raise ValueError("A publication spanning multiple recorded runs cannot declare one run ID.")
            raise ValueError(f"Declared or recorded {key} conflicts with a published contributor.")
        ids = {row.get(key) for row in contributors if row.get("status") != "failed"}
        if len(ids) == 1 and None not in ids and all(row.get("status") != "failed" for row in contributors):
            member = ids.pop()
            _merge_metadata(metadata, "published contributor identity", {key: member})
            recorded = metadata.get(key)
        elif key == "run_id" and len(ids - {None}) > 1:
            if declared is not None or recorded is not None:
                raise ValueError("A publication spanning multiple recorded runs cannot declare one run ID.")
            details["independent_run"] = False
        if recorded is not None:
            if declared is not None and (not isinstance(declared, str) or declared.strip() != recorded):
                raise ValueError(f"Declared {key} disagrees with recorded input identity.")
            details[key] = recorded
    declared_duration = details.get("exposure_s")
    if declared_duration is not None:
        if not isinstance(declared_duration, (float, int)):
            raise ValueError("Declared exposure_s must be a positive finite number.")
        _positive(declared_duration, "Declared exposure_s")
    if duration is not None:
        if declared_duration is not None and not math.isclose(
                duration, declared_duration, rel_tol=1e-10, abs_tol=1e-9):
            raise ValueError("Declared exposure_s disagrees with bound count-contributing windows.")
        details["exposure_s"] = duration
        provenance["exposure_evidence"] = "count_window_binding"
    elif declared_duration is not None:
        provenance["exposure_evidence"] = "recipe_only"
    if statistic in {"mean", "median"} or transforms:
        if declared_duration is not None:
            provenance["declared_exposure_s"] = declared_duration
        details.pop("exposure_s", None)
        if "exposure_evidence" in provenance:
            provenance["exposure_evidence"] = "withheld_for_transformed_product"
    return details


def _publication_frame(path, manifest, publication):
    payload, data, indices = publication
    if path not in indices:
        raise ValueError(f"Image is not in its processed publication: {path}")
    index = indices[path]
    record = payload["frames"][index]
    digest = data["records"][index]["sha256"]
    modern = payload["schema_version"] == SCHEMA_VERSION
    support = record.get("support")
    if modern and (record.get("sha256") != digest or not support):
        raise ValueError(f"Published frame requires TIFF and support digests: {path}")
    quantity = data["quantity"]
    meta = {}
    _merge_metadata(meta, "manifest normalization", data["normalization_basis"])
    _merge_metadata(meta, "manifest quantity", {**quantity, "quantity_kind": quantity.get("kind")})
    _merge_metadata(meta, "manifest units and scale", {
        "unit": data["unit"], "pixel_size_um": data["pixel_size_um"],
        "run_id": record.get("run_id"), "frame_id": record.get("frame_id"),
    })
    settings = payload.get("processing_settings", {}).get("images", {})
    if settings.get("pixel_size_um") not in (None, ""):
        size = _positive(settings["pixel_size_um"], "Processing input pixel size")
        factor = _positive(settings.get("spatial_pixel_merge", 1), "Spatial pixel merge")
        _merge_metadata(meta, "processing pixel scale", {"pixel_size_um": size * factor})
    published_quantity = bool(meta.get("quantity_kind"))
    companions = _inline_metadata(path, digest, meta)
    if support:
        relative = support["path"]
        support_path = contained_path(data["root"], relative)
        if file_digest(support_path) != support.get("sha256"):
            raise ValueError(f"Published support changed since verification: {support_path}")
        if meta.get("validity_sha256", support["sha256"]) != support["sha256"]:
            raise ValueError(f"Published and inline support digests disagree: {support_path}")
        companions.append(dict(role="mask", path=str(support_path), sha256=support["sha256"]))
    else:
        _, state_records = read_pixel_states(path, data["images"][index], return_content_records=True)
        companions.extend(state_records)
    state = data["pixel_states"][index]
    if support and "nominal_count" in support and support["nominal_count"] != data["contributor_counts"][index]["nominal_count"]:
        raise ValueError("Published nominal contributor count disagrees with the verified support file.")
    statistic, transforms = _published_aggregation(payload, record, state)
    _merge_metadata(meta, "published aggregation", {"count_statistic": statistic})
    duration, window_provenance = _published_windows(record, digest, modern)
    provenance = {
        "sha256": digest, "manifest_sha256": data["manifest_sha256"], "manifest": str(manifest),
        "manifest_status": data["status"], "companions": companions, "resolved_hdu": None,
        "contributors": record.get("contributors", []), "published_aggregation": quantity.get("aggregation"),
        "published_image_processing": {key: settings[key] for key in (
            "frames_per_merge", "merge_method", "spatial_pixel_merge", "white_spot_enabled",
        ) if key in settings},
        **window_provenance,
    }
    if published_quantity:
        provenance["quantity_evidence"] = "published_manifest"
    return data["images"][index], state, meta, provenance, duration, transforms


def _loose_frame(path, frame):
    digest = file_digest(path)
    image, info = read_image(path, fits_hdu=frame.get("fits_hdu"))
    meta = {}
    _merge_metadata(meta, f"image header for {path.name}", info)
    companions = _inline_metadata(path, digest, meta)
    state, state_records = read_pixel_states(path, image, return_content_records=True)
    duration, window_provenance, window_records = _loose_windows(path)
    hdu = info.get("fits_hdu")
    if hdu is not None:
        from astropy.io import fits

        with fits.open(path, memmap=False) as hdus:
            hdu = hdus.index_of(hdu) % len(hdus)
            header = hdus[hdu].header
            if "BeamCorrectionFactor" in header:
                _merge_metadata(meta, "FITS header", {"BeamCorrectionFactor": header["BeamCorrectionFactor"]})
    transforms = ("white_spot_filter",) if np.any(state.get("imputed_white_spot", False)) else ()
    return image, state, meta, {
        "sha256": digest, "companions": companions + state_records + window_records,
        "resolved_hdu": hdu, **window_provenance,
    }, duration, transforms


def frames(sample, root):
    """Yield source path, input declarations, image, masks, scientific metadata and provenance."""
    if ("images" in sample) == ("manifest" in sample):
        raise ValueError("Select either explicit images or a processed_dataset.json manifest for each sample.")
    publications = {}
    if "manifest" in sample:
        manifest = resolve_input(root, sample["manifest"])
        if manifest.name != "processed_dataset.json" or not manifest.is_file():
            raise ValueError(f"Expected an existing processed_dataset.json: {manifest}")
        publications[manifest] = _published(manifest)
        selected = [(path, {}, manifest, False) for path in publications[manifest][1]["paths"]]
    else:
        if not isinstance(sample["images"], list) or not sample["images"]:
            raise ValueError("Select at least one image record.")
        selected = []
        for frame in sample["images"]:
            if not isinstance(frame, dict) or set(frame) - {"path", "run_id", "frame_id", "exposure_s", "fits_hdu", "independent_run"}:
                raise ValueError("Image contains unsupported fields.")
            path = resolve_input(root, frame.get("path"))
            selected_path = Path(root) / Path(frame["path"].strip()).expanduser()
            manifest = None
            unpublished_layout = False
            for candidate in (selected_path, path):
                if candidate.parent.name == "processed_frames" and candidate.parent.parent.name == "images":
                    publication = candidate.parents[2] / MANIFEST
                    if publication.is_file():
                        manifest = publication.resolve()
                        break
                    unpublished_layout = True
            selected.append((path, frame, manifest, unpublished_layout))

    for path, frame, manifest, unpublished_layout in selected:
        if is_all_runs_sum(path):
            raise ValueError(f"Acquisition preview sum excluded: {path.name}")
        if frame.get("fits_hdu") is not None and path.suffix.lower() in {".tif", ".tiff"}:
            raise ValueError(f"A TIFF does not accept a FITS HDU selector: {path}")
        if manifest is not None:
            if manifest not in publications:
                publications[manifest] = _published(manifest)
            loaded = _publication_frame(path, manifest, publications[manifest])
        else:
            loaded = _loose_frame(path, frame)
        image, states, meta, provenance, duration, transforms = loaded
        if unpublished_layout and manifest is None:
            provenance["publication_evidence"] = "manifest_unavailable"
        if file_digest(path) != provenance["sha256"]:
            raise ValueError(f"Image changed during reading: {path}")
        for companion in provenance["companions"]:
            if file_digest(companion["path"]) != companion["sha256"]:
                raise ValueError(f"Image companion changed during reading: {companion['path']}")
        if (dose_normalization.FIELD in meta or meta.get("beam_factor_applied")) and sample.get("quantity_kind") == "reconstructed_counts":
            raise ValueError(f"Normalized dose evidence is incompatible with reconstructed counts: {path}")
        provenance.setdefault("quantity_evidence", "image_metadata" if meta.get("quantity_kind") else "recipe_only")
        statistic = meta.pop("count_statistic", None)
        meta["recorded_count_statistic"] = statistic
        meta["count_transforms"] = list(transforms)
        provenance["recorded_count_statistic"] = statistic
        provenance["count_transforms"] = list(transforms)
        claim = sample.get("count_statistic", "unspecified")
        if sample.get("quantity_kind") == "reconstructed_counts" and claim != "unspecified":
            if statistic is not None and claim != statistic:
                raise ValueError(f"Declared count_statistic {claim} disagrees with recorded {statistic}: {path}")
            if transforms and claim in {"native", "sum"}:
                raise ValueError(f"Recorded count transforms are incompatible with native or summed counts: {', '.join(transforms)}.")
        details = _identity_and_duration(frame, meta, provenance.get("contributors", []), duration,
                                         statistic or claim, transforms, provenance)
        yield path, details, image, states, meta, provenance
