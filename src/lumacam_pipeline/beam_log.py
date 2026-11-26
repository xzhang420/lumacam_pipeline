"""Detailed v1 beam-correction logs and scalar inspection exports."""

from collections import OrderedDict
from contextlib import contextmanager
import csv
from datetime import datetime, tzinfo
import gzip
import io
import json
import os
from pathlib import Path
from uuid import uuid4
import zlib

import numpy as np
import pandas as pd

from .time_contract import ContractError


BEAM_LOG_FILENAME = "obint_beam_log.json.gz"
SCALAR_BEAM_LOG_FILENAME = "obint_beam_log_scalars.csv"
BEAM_LOG_SCHEMA = "lumacam.obint_beam_log.v1"
_FRAME_PROVENANCE = {"supporting_intervals", "gap_audit"}
_SHARED_VALUE_CACHE_SIZE = 128
_STRUCTURED_COLUMNS = {
    "beam_provenance", "beam_gap_audit", "exposure_windows", "timing_metadata_paths",
    "tpx3_beam_integrals_json",
}


def _json_type(value):
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, tzinfo):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot serialize beam-log value of type {type(value).__name__}")


def _canonical_json(value):
    # Apply the original encoder's time, NumPy and object-key conversions
    # before sorting keys. JSON tokens preserve the types of scalar values.
    encoded = json.dumps(value, default=_json_type, separators=(",", ":"))
    if encoded.startswith(("{", "[")):
        return json.dumps(json.loads(encoded), sort_keys=True, separators=(",", ":"))
    return encoded


def _shared_content(provenance, encoded_objects, encoded_values):
    content = {}
    for key, value in provenance.items():
        if key in _FRAME_PROVENANCE:
            continue
        if not isinstance(key, str):
            key = next(iter(json.loads(json.dumps({key: None}))))
        if isinstance(value, (dict, list, tuple)):
            # Native frames reuse large nested source records but may recreate
            # the outer dict and small fields such as the list of source files.
            # Retaining the object prevents its ID from being reused mid-write.
            object_id = id(value)
            if object_id not in encoded_objects:
                encoded = _canonical_json(value)
                encoded_objects[object_id] = (value, encoded_values.setdefault(encoded, encoded))
                if len(encoded_objects) > _SHARED_VALUE_CACHE_SIZE:
                    encoded_objects.popitem(last=False)
            else:
                encoded_objects.move_to_end(object_id)
            content[key] = encoded_objects[object_id][1]
        else:
            content[key] = _canonical_json(value)
    return tuple(sorted(content.items()))


def _check_published_beam_log(target, staged, expected_sha256):
    try:
        if beam_log_sha256(target) != expected_sha256:
            raise ContractError("DOSE_OUTPUT_CONFLICT", "The published beam log has changed.")
        # The writer emits canonical JSON independently of gzip settings. Keep
        # the published bytes when its decompressed content matches the retry.
        block_size = 1024 * 1024
        with gzip.open(target, "rb") as existing, gzip.open(staged, "rb") as candidate:
            for block in iter(lambda: existing.read(block_size), b""):
                if block != candidate.read(block_size):
                    break
            else:
                if not candidate.read(1):
                    return
    except (OSError, EOFError, zlib.error) as exc:
        raise ContractError("DOSE_OUTPUT_CONFLICT", "Cannot verify the published beam log.") from exc
    raise ContractError("DOSE_OUTPUT_CONFLICT", "The new detailed beam log differs from the published beam evidence.")


@contextmanager
def _atomic_output(target, mode, *, expected_sha256=None, **open_options):
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{uuid4().hex}.tmp")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    fd = os.open(temporary, flags, 0o666)
    try:
        with os.fdopen(fd, mode, **open_options) as handle:
            yield handle
            handle.flush()
            os.fsync(handle.fileno())
        if expected_sha256 is not None:
            _check_published_beam_log(target, temporary, expected_sha256)
            return
        if target.exists():
            os.chmod(temporary, target.stat().st_mode & 0o777)
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def save_obint_beam_log(rows, path, *, expected_sha256=None):
    """Atomically write the detailed v1 gzip JSON, returning the requested path."""
    target = Path(path)
    if not target.name.endswith(".json.gz"):
        raise ValueError("Detailed beam logs require a .json.gz path. Use export_beam_log_scalars for inspection CSV.")
    shared_indices = {}
    encoded_objects = OrderedDict()
    encoded_values = {}
    with _atomic_output(target, "wb", expected_sha256=expected_sha256) as raw:
        with gzip.GzipFile(filename="", fileobj=raw, mode="wb", compresslevel=3, mtime=0) as zipped:
            with io.TextIOWrapper(zipped, encoding="utf-8") as handle:
                handle.write(f'{{"schema":{json.dumps(BEAM_LOG_SCHEMA)},"frames":[')
                for index, row in enumerate(rows):
                    item = dict(row)
                    provenance = item.get("beam_provenance")
                    if isinstance(provenance, dict):
                        content = _shared_content(provenance, encoded_objects, encoded_values)
                        common_index = shared_indices.setdefault(content, len(shared_indices))
                        item["beam_provenance"] = {
                            "common_index": common_index,
                            "frame": {key: value for key, value in provenance.items() if key in _FRAME_PROVENANCE},
                        }
                    if index:
                        handle.write(",")
                    handle.write(_canonical_json(item))
                handle.write('],"shared_beam_provenance":[')
                for index, content in enumerate(shared_indices):
                    if index:
                        handle.write(",")
                    fields = ",".join(f"{json.dumps(key)}:{value}" for key, value in content)
                    handle.write("{" + fields + "}")
                handle.write("]}")
    return path


def write_processing_beam_log(rows, metadata_path, *, expected_sha256=None):
    """Write beside processing metadata and return its portable artifact record."""
    path = Path(metadata_path).parent / BEAM_LOG_FILENAME
    save_obint_beam_log(rows, path, expected_sha256=expected_sha256)
    return {
        "beam_log_path": path.name,
        "beam_log_sha256": expected_sha256 if expected_sha256 is not None else beam_log_sha256(path),
        "beam_log_count": len(rows),
    }


def beam_log_sha256(path):
    """Return the SHA-256 of the compressed artifact's bytes."""
    from .handover import file_digest

    return file_digest(path)


def read_compact_beam_log(path):
    """Read validated v1 tables without expanding the per-frame provenance."""
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict) or payload.get("schema") != BEAM_LOG_SCHEMA:
        raise ValueError("Unrecognized compressed beam-log schema.")
    shared = payload.get("shared_beam_provenance")
    frames = payload.get("frames")
    if not isinstance(shared, list) or any(not isinstance(item, dict) for item in shared):
        raise ValueError("Invalid compressed beam-log shared provenance table.")
    if not isinstance(frames, list) or any(not isinstance(item, dict) for item in frames):
        raise ValueError("Invalid compressed beam-log frame table.")
    for item in frames:
        reference = item.get("beam_provenance")
        if isinstance(reference, dict):
            index = reference.get("common_index")
            if type(index) is not int or not 0 <= index < len(shared) or not isinstance(reference.get("frame"), dict):
                raise ValueError("Invalid compressed beam-log provenance reference.")
    return payload


def load_obint_beam_log(path):
    """Load detailed v1 or historical CSV rows. Treat nested v1 evidence as read-only."""
    path = Path(path)
    if not path.is_file():
        return []
    if path.name.endswith(".json.gz"):
        payload = read_compact_beam_log(path)
        shared = payload["shared_beam_provenance"]
        for item in payload["frames"]:
            reference = item.get("beam_provenance")
            if isinstance(reference, dict):
                item["beam_provenance"] = {**shared[reference["common_index"]], **reference["frame"]}
            if item.get("time") is not None:
                item["time"] = pd.Timestamp(item["time"])
        return payload["frames"]
    if path.name.endswith("_scalars.csv"):
        raise ValueError("Scalar inspection CSVs omit evidence required by the detailed beam-log reader.")
    frame_table = pd.read_csv(path)
    if frame_table.empty:
        return []
    if "time" in frame_table.columns:
        frame_table["time"] = pd.to_datetime(frame_table["time"], errors="coerce")
    return frame_table.to_dict("records")


def _is_inspection_scalar(value):
    if isinstance(value, str):
        stripped = value.strip()
        return not (stripped.startswith(("[", "{", "(")) and stripped.endswith(("]", "}", ")")))
    return value is None or value is pd.NA or isinstance(
        value, (bool, int, float, datetime, np.bool_, np.integer, np.floating, np.datetime64)
    )


def _inspection_value(value):
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, np.datetime64):
        return pd.Timestamp(value).isoformat()
    return "" if value is pd.NA else value


def export_beam_log_scalars(rows, path):
    """Write only per-frame scalar columns to an explicitly requested inspection CSV."""
    target = Path(path)
    if not target.name.endswith("_scalars.csv"):
        raise ValueError("Use an _scalars.csv filename for a beam-log inspection export.")
    rows = list(rows)
    scalar_columns = {}
    for row in rows:
        for key, value in row.items():
            if key not in _STRUCTURED_COLUMNS:
                scalar_columns[key] = scalar_columns.get(key, True) and _is_inspection_scalar(value)
    columns = [key for key, is_scalar in scalar_columns.items() if is_scalar]
    with _atomic_output(target, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _inspection_value(row.get(key)) for key in columns})
    return path
