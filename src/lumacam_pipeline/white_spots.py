"""Compatibility for historical per-frame white-spot configuration."""

from __future__ import annotations

from math import isfinite

import numpy as np


DEFAULTS = {
    "white_spot_enabled": False,
    "white_spot_size": 3,
    "white_spot_method": "mad",
    "white_spot_threshold": 8.0,
}


def filter_settings(config):
    """Normalize historical settings used to identify already-saved results."""
    values = {key: config.get(key, default) for key, default in DEFAULTS.items()}
    if not isinstance(values["white_spot_enabled"], (bool, np.bool_)):
        raise ValueError("White-spot enabled must be True or False.")
    try:
        size = int(str(values["white_spot_size"]))
        threshold = float(values["white_spot_threshold"])
    except (TypeError, ValueError):
        raise ValueError("White-spot window must be an odd integer and threshold a positive number.") from None
    if size < 3 or size > 31 or size % 2 != 1:
        raise ValueError("White-spot window must be odd, from 3 to 31 pixels (start with 3).")
    method = str(values["white_spot_method"]).strip().lower()
    if method not in {"mad", "abs", "prop"}:
        raise ValueError("White-spot threshold method must be mad, abs, or prop.")
    if not isfinite(threshold) or threshold <= 0:
        raise ValueError("White-spot threshold must be finite and greater than zero.")
    return {"enabled": bool(values["white_spot_enabled"]), "filter_size": size,
            "method": method, "threshold": threshold}


def effective_image_settings(config):
    """Keep inactive options out of historical result and resume identities."""
    values = {key: value for key, value in config.items() if key not in DEFAULTS}
    if not config.get('camera_hot_pixel_enabled', True):
        values.pop('camera_hot_pixel_enabled', None)
        values.pop('camera_hot_pixel_mask_path', None)
        values.pop('camera_hot_pixel_mask_sha256', None)
    elif not config.get('camera_hot_pixel_mask_path'):
        values.pop('camera_hot_pixel_mask_path', None)
        values.pop('camera_hot_pixel_mask_sha256', None)
    if config.get("white_spot_enabled", False):
        settings = filter_settings(config)
        values.update(white_spot_enabled=True, white_spot_size=settings["filter_size"],
                      white_spot_method=settings["method"], white_spot_threshold=settings["threshold"])
    return values


def reject_legacy_white_spots(config):
    """Reject an explicit request to run the retired replacement filter."""
    enabled = config.get("white_spot_enabled", False)
    if not isinstance(enabled, (bool, np.bool_)):
        raise ValueError("White-spot enabled must be True or False.")
    if enabled:
        raise ValueError(
            "WHITE_SPOT_FILTER_RETIRED: Per-frame white-spot replacement is retired. "
            "Remove images.white_spot_enabled or set it to False before running new processing."
        )
