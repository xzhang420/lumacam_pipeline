"""Explicit source-time interpretation shared by scientific processing paths.

This module uses only the standard library so read-only preflight can use it
before numerical dependencies are available. No system-local timezone is read.
"""
from datetime import datetime, timedelta, timezone
import re
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


class ContractError(ValueError):
    """A scientific declaration or evidence requirement that is not satisfied."""

    def __init__(self, code, message, **details):
        self.code = str(code)
        self.details = details
        super().__init__(f"{self.code}: {message}")


def _timezone(value):
    if hasattr(value, "utcoffset"):
        return value
    name = str(value).strip()
    if name.upper() in {"UTC", "Z", "GMT"}:
        return timezone.utc
    offset = re.fullmatch(r"([+-])(\d{2}):?(\d{2})", name)
    if offset:
        hours, minutes = int(offset[2]), int(offset[3])
        if hours > 23 or minutes > 59:
            raise ContractError("TIMEZONE_INVALID", f"Invalid UTC offset {name!r}.")
        seconds = (hours * 60 + minutes) * 60 * (-1 if offset[1] == "-" else 1)
        return timezone(timedelta(seconds=seconds))
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise ContractError("TIMEZONE_INVALID", f"Unknown source timezone {name!r}.") from exc


_FORMATS = (
    "%Y:%m:%d %H:%M:%S", "%m/%d/%Y %I:%M:%S.%f %p", "%m/%d/%Y %I:%M:%S %p",
    "%m/%d/%Y %H:%M:%S.%f", "%m/%d/%Y %H:%M:%S", "%Y-%m-%d.%H:%M:%S.%f",
    "%Y-%m-%d.%H:%M:%S", "%Y/%m/%d %H:%M:%S.%f", "%Y/%m/%d %H:%M:%S",
    "%d.%m.%Y %H:%M:%S.%f", "%d.%m.%Y %H:%M:%S", "%Y%m%d%H%M%S",
)


def normalize_timestamp(value, *, source_timezone=None, fold=None, source=None):
    """Return ``(aware_UTC_datetime, parsing_provenance)``.

    Ambiguous naive civil times require an explicit fold (0 or 1); sequence
    order is deliberately not used to infer it. Nonexistent civil times fail.
    An explicit offset in the value already identifies the instant.
    """
    original = value.isoformat() if isinstance(value, datetime) else str(value)
    if isinstance(value, datetime):
        parsed = value
    else:
        text = str(value).strip().strip('"').strip("'")
        try:
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            parsed = None
            for fmt in _FORMATS:
                try:
                    parsed = datetime.strptime(text, fmt)
                    break
                except ValueError:
                    pass
            if parsed is None:
                raise ContractError("TIMESTAMP_INVALID", f"Cannot parse timestamp {original!r}.", source=source)
    if fold is not None and (isinstance(fold, bool) or fold not in (0, 1)):
        raise ContractError("DST_FOLD_INVALID", "DST fold must be 0 or 1.", source=source)
    decision = "explicit_offset"
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        if source_timezone is None or str(source_timezone).strip() == "":
            raise ContractError("TIMEZONE_REQUIRED", "Declare the timezone of this naive source timestamp.", source=source, original=original)
        zone = _timezone(source_timezone)
        candidates = []
        for candidate_fold in (0, 1):
            candidate = parsed.replace(tzinfo=zone, fold=candidate_fold)
            back = candidate.astimezone(timezone.utc).astimezone(zone).replace(tzinfo=None)
            if back == parsed:
                candidates.append(candidate)
        if not candidates:
            raise ContractError("DST_NONEXISTENT", f"The local time {original!r} does not exist in {source_timezone}.", source=source)
        ambiguous = len({c.utcoffset() for c in candidates}) > 1
        if ambiguous and fold is None:
            raise ContractError("DST_AMBIGUOUS", "Supply an explicit UTC offset or DST fold for this repeated local time.", source=source, original=original)
        parsed = parsed.replace(tzinfo=zone, fold=fold or 0)
        decision = "declared_timezone_fold" if ambiguous else "declared_timezone"
    result = parsed.astimezone(timezone.utc)
    return result, {"original": original, "source_timezone": str(source_timezone) if source_timezone is not None else None,
                    "fold": fold, "decision": decision, "utc": result.isoformat(), "source": source}


def normalize_timestamps(values, *, source_timezone=None, folds=None, source=None):
    """Normalize a sequence; folds may be a per-index mapping or sequence."""
    values = list(values)
    if folds is not None and not isinstance(folds, dict) and len(folds) != len(values):
        raise ContractError("DST_FOLD_INVALID", "The fold sequence must match the timestamp sequence length.")
    parsed, provenance = [], []
    for index, value in enumerate(values):
        fold = folds.get(index, folds.get(str(index))) if isinstance(folds, dict) else folds[index] if folds is not None else None
        timestamp, detail = normalize_timestamp(value, source_timezone=source_timezone, fold=fold, source=source)
        parsed.append(timestamp)
        provenance.append(detail)
    return parsed, provenance
