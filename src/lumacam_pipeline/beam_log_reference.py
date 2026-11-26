"""Resolve and verify the detailed beam evidence declared by processing."""

import json
from pathlib import Path
import zlib

from .beam_log import BEAM_LOG_FILENAME, read_compact_beam_log


PROVENANCE_KEY = "beam_correction_log"


def read_beam_log_reference(metadata_path):
    """Read only metadata, accepting historical absolute references to CSV or gzip."""
    metadata_path = Path(metadata_path)
    payload = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid processing metadata: {metadata_path}")
    sections = payload.get("sections", {})
    if not isinstance(sections, dict):
        return None  # Historical metadata without an addressable correction section.
    correction = sections.get("obint_correction", {})
    extra = correction.get("extra", {}) if isinstance(correction, dict) else None
    if not isinstance(extra, dict):
        raise ValueError(f"Invalid beam correction metadata: {metadata_path}")
    value = extra.get("beam_log_path")
    digest = extra.get("beam_log_sha256")
    count = extra.get("beam_log_count")
    if value is None:
        if digest is not None or count not in (None, 0):
            raise ValueError("Processing metadata declares beam evidence without a path.")
        return None
    if not isinstance(value, str) or not value:
        raise ValueError("Invalid beam-log path in processing metadata.")
    path = Path(value)
    if path.name.endswith("_scalars.csv"):
        raise ValueError("The scalar beam table cannot serve as the detailed correction log.")
    if digest is not None and path.is_absolute():
        raise ValueError("New beam-log references must be relative to their metadata.")
    if not path.is_absolute():
        from .handover import contained_path
        path = contained_path(metadata_path.parent, value)
    return {"path": path, "sha256": digest, "frame_count": count}


def verify_beam_log_record(root, record, *, verify_frames=False):
    """Check a new compact log's identity, optionally validating its packed rows."""
    from .handover import contained_path, file_digest

    if not isinstance(record, dict) or not isinstance(record.get("path"), str):
        raise ValueError("Invalid recorded beam-log path.")
    path = contained_path(root, record["path"])
    digest = record.get("sha256")
    count = record.get("frame_count")
    if (not path.name.endswith(".json.gz")
            or not isinstance(digest, str) or len(digest) != 64
            or any(char not in "0123456789abcdef" for char in digest)
            or type(count) is not int or count < 0):
        raise ValueError(f"Invalid beam-log reference: {path}")
    if not path.is_file() or file_digest(path) != digest:
        raise ValueError(f"Recorded beam correction log missing or changed: {path}")
    if verify_frames:
        try:
            frame_count = len(read_compact_beam_log(path)["frames"])
        except (OSError, EOFError, KeyError, TypeError, ValueError, zlib.error) as exc:
            raise ValueError(f"Invalid compact beam correction log: {path}") from exc
        if frame_count != count:
            raise ValueError(f"Compact beam correction log row count differs from its record: {path}")
    return path


def _processing_metadata_path(root):
    organized = root / "processing/processing_metadata.json"
    flat = root / "processing_metadata.json"
    return flat if not organized.is_file() and flat.is_file() else organized


def authoritative_beam_log_record(root):
    """Resolve the published record or the current checksummed processing metadata."""
    from .handover import MANIFEST

    root = Path(root).resolve()
    manifest = root / MANIFEST
    if manifest.is_file():
        provenance = json.loads(manifest.read_text(encoding="utf-8")).get("required_provenance", {})
        if PROVENANCE_KEY in provenance:
            record = provenance[PROVENANCE_KEY]
            if not isinstance(record, dict):
                raise ValueError(f"Invalid published beam-log record: {manifest}")
            return record
    metadata = _processing_metadata_path(root)
    reference = read_beam_log_reference(metadata) if metadata.is_file() else None
    if reference is not None and reference["sha256"] is not None:
        return {**reference, "path": reference["path"].relative_to(root).as_posix()}
    return None


def published_beam_log_digest(root, candidate_path, *, metadata_path=None):
    """Return the existing published digest that a compatible write must retain."""
    from .handover import MANIFEST

    root = Path(root)
    manifest = root / MANIFEST
    published = manifest.is_file()
    provenance = json.loads(manifest.read_text(encoding="utf-8")).get("required_provenance", {}) if published else {}
    if PROVENANCE_KEY not in provenance:
        # Historical compact logs used exclusive creation. Preserve logs with
        # old metadata and unbound candidates in an already published result.
        metadata = Path(metadata_path) if metadata_path is not None else _processing_metadata_path(root)
        reference = read_beam_log_reference(metadata) if metadata.is_file() else None
        target = Path(candidate_path) if candidate_path is not None else metadata.with_name(BEAM_LOG_FILENAME)
        recorded = reference["path"] if reference is not None else None
        compact = recorded is not None and recorded.name.endswith(".json.gz")
        historical = compact and reference["sha256"] is None
        if historical or (published and (compact or target.exists() or target.is_symlink())):
            scope = "published" if published else "historical"
            raise ValueError(f"Existing {scope} compact beam log has no bound checksum: "
                             f"{recorded if compact else target}. "
                             "Choose a new Analysis name.")
        return None
    record = provenance[PROVENANCE_KEY]
    path = verify_beam_log_record(root, record)
    if candidate_path is None or Path(candidate_path).resolve() != path:
        raise ValueError(f"Published beam correction log has a different recorded path: {path}. "
                         "Choose a new Analysis name.")
    return record["sha256"]


def session_beam_log_record(root, correction_result):
    """Bind the actual compact log written by this correction run, if present."""
    if not correction_result or not correction_result.get("metadata_path"):
        return None
    root = Path(root).resolve()
    metadata = Path(correction_result["metadata_path"]).resolve()
    if not metadata.is_relative_to(root):
        raise ValueError(f"Correction metadata lies outside the result: {metadata}")
    reference = read_beam_log_reference(metadata)
    expected_digest = correction_result.get("beam_log_sha256")
    if reference is None:
        if expected_digest is not None:
            raise ValueError(f"Correction metadata lost the written beam log's reference: {metadata}")
        return None
    if expected_digest is not None and (reference["sha256"] != expected_digest
            or reference["frame_count"] != correction_result.get("beam_log_count")):
        raise ValueError(f"Processing metadata disagrees with the written beam log's SHA-256 or row count: {metadata}")
    if reference["sha256"] is None:
        return None
    target = correction_result.get("beam_log_path")
    if not target or Path(target).resolve() != reference["path"]:
        raise ValueError(f"Correction result and processing metadata declare different beam logs: {metadata}")
    relative = reference["path"].relative_to(root).as_posix()
    record = {**reference, "path": relative}
    verify_beam_log_record(root, record, verify_frames=True)
    return record
