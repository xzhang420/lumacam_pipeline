"""Operation-scoped beam averaging notices; standard-library imports only."""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
import hashlib
import json
import warnings


class BeamDuplicateAveragingWarning(UserWarning):
    """Different beam values at the same instant were averaged."""


class _WarningState:
    def __init__(self):
        self.seen = set()
        self.pending = {}


_active = ContextVar("lumacam_beam_warning_operation", default=None)


def normalized_beam_folds(folds):
    """Record int/string fold mappings with the parser's integer precedence."""
    if not isinstance(folds, dict):
        return folds
    result = {str(key): value for key, value in folds.items() if not isinstance(key, int)}
    result.update({str(int(key)): value for key, value in folds.items() if isinstance(key, int)})
    return result


def _identity_json(value):
    # Settings may contain accepted mixed integer/string fold-map keys.
    def normalized(item):
        if isinstance(item, dict):
            return {type(key).__name__ + ":" + str(key): normalized(value) for key, value in item.items()}
        if isinstance(item, (list, tuple)):
            return [normalized(value) for value in item]
        return item
    return json.dumps(normalized(value), sort_keys=True, default=str)


@contextmanager
def beam_warning_operation(*, _state=None):
    """Group nested API calls into one averaging notice at operation exit.

    Independent operations use a fresh warning registry, honouring explicit
    ignore/error filters without permanently silencing later notebook runs.
    """
    if _active.get() is not None:
        yield
        return
    state = _state if _state is not None else _WarningState()
    token = _active.set(state)
    failed = False
    try:
        yield
    except BaseException:
        failed = True
        raise
    finally:
        _active.reset(token)
        pending, state.pending = state.pending, {}
        if pending:
            groups = sum(row["averaged_timestamp_count"] for row in pending.values())
            rows = sum(row["averaged_source_row_count"] for row in pending.values())
            message = (f"Beam history: averaged {rows} original rows at {groups} timestamp(s) "
                       f"with different values across {len(pending)} distinct source selection(s), "
                       "using the arithmetic mean. See beam_provenance for multiplicities and source hashes.")
            try:
                warnings.warn_explicit(message, BeamDuplicateAveragingWarning,
                                       filename=__file__, lineno=1, registry={})
            except BeamDuplicateAveragingWarning:
                if not failed:
                    raise


def beam_operation(function):
    """Establish an implicit scope unless the caller already owns one."""
    @wraps(function)
    def wrapped(*args, **kwargs):
        with beam_warning_operation():
            return function(*args, **kwargs)
    return wrapped


def record_beam_averaging(provenance, *, data_identity=None):
    """Collect each content/time-interpretation identity once in this scope."""
    if not provenance.get("averaged_timestamp_count", 0):
        return
    identity = {"sources": provenance.get("source_sha256") or data_identity,
                "timezone": provenance.get("source_timezone") or None,
                "folds": normalized_beam_folds(provenance.get("source_folds")) or None}
    key = hashlib.sha256(_identity_json(identity).encode()).hexdigest()
    state = _active.get()
    if state is None:
        raise RuntimeError("Beam averaging notices require an operation scope.")
    if key not in state.seen:
        state.seen.add(key)
        state.pending[key] = {name: provenance[name] for name in
                             ("averaged_timestamp_count", "averaged_source_row_count")}


def _session_settings(session):
    return _identity_json({name: session.config.get(name, {}) for name in
                           ("workflow", "project", "corrections", "background", "timing")})


def session_beam_operation(function):
    """Keep one notice across a notebook processing cycle's sections."""
    @wraps(function)
    def wrapped(session, section_id, *args, **kwargs):
        settings = _session_settings(session)
        if (section_id in {"project", "corrections"}
                or settings != getattr(session, "_beam_warning_settings", None)):
            session._beam_warning_state = _WarningState()
        state = getattr(session, "_beam_warning_state", None)
        if state is None:
            state = session._beam_warning_state = _WarningState()
        try:
            with beam_warning_operation(_state=state):
                return function(session, section_id, *args, **kwargs)
        finally:
            session._beam_warning_settings = _session_settings(session)
    return wrapped
