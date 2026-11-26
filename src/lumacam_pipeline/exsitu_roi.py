"""Named ROI measurements and summaries for explicitly identified ex situ runs."""

import numpy as np
import pandas as pd

from .measurements import measure_stack, method_names
from .reducers import area_support, pixel_support


def measure_rois(image, rois, *, quantity_kind, unit, pixel_size_um=None, pixel_states=None):
    """Measure one image per named ROI, preserving the shared support diagnostics.

    `valid_fraction` uses the remaining, deliberately unmasked ROI as its
    denominator. The shared row also reports nominal support. `total_counts`
    requires complete support for the remaining ROI and applies only to
    reconstructed counts. Totals require observed values even if a ROI opts
    into imputed values for its other statistics. Area-normalized thickness
    uses the declared total electrode area.
    """
    array = np.asarray(image, dtype=float)
    if array.ndim != 2:
        raise ValueError("Named ROI measurements require one 2D image.")

    rows = []
    seen = set()
    for roi in rois:
        name = roi.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Every ROI needs a nonempty name.")
        name = name.strip()
        if name in seen:
            raise ValueError(f"Duplicate ROI name: {name}.")
        seen.add(name)
        methods = method_names(roi.get("methods"))
        if "mean" not in methods:
            methods.append("mean")
        if roi.get("active_threshold") not in (None, "") and "active_mean" not in methods:
            methods.append("active_mean")
        if roi.get("electrode_area_mm2") not in (None, "") and "area_normalized" not in methods:
            methods.append("area_normalized")
        if "area_normalized" in methods and quantity_kind != "calibrated_thickness":
            raise ValueError("Electrode-area contribution requires declared calibrated thickness.")
        config = {"include_imputed": False, **roi, "methods": methods, "zero_policy": "valid"}
        table, selected, columns, _ = measure_stack(
            [array], [], config, pixel_size_um=pixel_size_um, unit=unit,
            pixel_states=[pixel_states], quantity_kind=quantity_kind, allow_empty=True,
        )
        row = table.iloc[0].to_dict()
        if row["remaining_roi_pixels"] == 0:
            status = "empty_roi"
        elif row["eligible_pixels"] == 0:
            status = "no_valid_pixels"
        else:
            status = "ok"
        total_counts = np.nan
        if quantity_kind != "reconstructed_counts":
            total_status = "non_count_quantity"
        elif status != "ok":
            total_status = status
        else:
            eligible, _, _, _ = pixel_support(
                array, pixel_states, include_imputed=False, include_ob_extrapolated=False,
            )
            supported = selected & eligible
            incomplete = (
                row["incomplete_area_support_pixels"]
                and (supported & area_support(array, pixel_states)[1]).any()
            )
            if supported.sum() != row["remaining_roi_pixels"] or incomplete:
                total_status = "incomplete_roi_support"
            else:
                total_counts = float(array[supported].sum())
                total_status = "ok"
        row.update(
            roi_name=name, status=status, quantity_kind=quantity_kind,
            unit="µm" if quantity_kind == "calibrated_thickness" else unit,
            mean=row[columns["mean"]], total_counts=total_counts,
            total_counts_status=total_status, valid_fraction=row["remaining_roi_support_fraction"],
            active_mean=row.get(columns.get("active_mean"), np.nan),
            coverage_fraction=row["active_fraction_of_valid"],
            area_normalized=row.get(columns.get("area_normalized"), np.nan),
        )
        rows.append(row)
    return rows


_IDENTITY_KEYS = ["sample", "variant", "roi_name", "quantity_kind", "unit"]
_SUMMARY_KEYS = _IDENTITY_KEYS + ["normalization_basis", "count_statistic", "exposure_s"]
_SUMMARY_COLUMNS = _SUMMARY_KEYS + [
    "status", "mean", "run_to_run_sd", "frame_mean", "n_runs", "n_named_runs",
    "n_frames", "n_valid_frames", "n_anonymous_frames", "n_nonindependent_frames",
]
_NORMALIZED_KINDS = {"normalized_counts", "reference_ratio", "calibrated_thickness"}
_COUNT_STATISTICS = {"native", "sum", "mean"}


def summarize_repeats(frame_table):
    """Return descriptive frame means and equally weighted named-run summaries.

    A `run_id` identifies an independent run across all its repeated frames.
    Rows with no run ID, or with `independent_run=False`, do not contribute to
    run means or run-to-run sample SD. The optional `normalization_basis` is a
    caller-declared text identifier for a common comparison basis, including the
    normalization scale where relevant. Counts with normalization, reference
    ratios and calibrated thickness require this declaration to pool results.
    Groups of reconstructed counts also require the same positive `exposure_s`
    and declared `count_statistic` (native, sum or mean). A descriptive
    `frame_mean` includes all usable frames in each verified group. A single
    usable frame can also be described without a verified basis.
    """
    required = set(_IDENTITY_KEYS) | {"run_id", "status", "mean"}
    if missing := required.difference(frame_table.columns):
        raise ValueError(f"Frame table is missing columns: {', '.join(sorted(missing))}.")
    frames = frame_table.copy()
    basis = frames.get("normalization_basis", pd.Series("", index=frames.index))
    if not basis.dropna().map(lambda value: isinstance(value, str)).all():
        raise ValueError("normalization_basis must be a text identifier for the comparison basis.")
    frames["normalization_basis"] = basis.fillna("").astype(str).str.strip()
    frames["unit"] = frames["unit"].fillna("").astype(str).str.strip()
    frames["run_id"] = frames["run_id"].astype("string").fillna("").str.strip()
    independent = frames.get("independent_run", pd.Series(True, index=frames.index))
    if not independent.dropna().map(lambda value: isinstance(value, (bool, np.bool_))).all():
        raise ValueError("independent_run must be a boolean when declared.")
    frames["independent_run"] = independent.astype("boolean").fillna(True)
    frames["mean"] = pd.to_numeric(frames["mean"], errors="coerce").astype(float)
    count_quantity = frames["quantity_kind"].eq("reconstructed_counts")
    exposure = frames.get("exposure_s", pd.Series(np.nan, index=frames.index))
    exposure = pd.to_numeric(exposure, errors="coerce").astype(float)
    frames["exposure_s"] = exposure.where(count_quantity & np.isfinite(exposure) & exposure.gt(0))
    statistic = frames.get("count_statistic", pd.Series("", index=frames.index))
    frames["count_statistic"] = statistic.fillna("").astype(str).str.strip().where(count_quantity, "")

    results = []
    for values, group in frames.groupby(_SUMMARY_KEYS, sort=False, dropna=False, observed=True):
        summary = dict(zip(_SUMMARY_KEYS, values))
        valid = group.loc[group["status"].eq("ok") & np.isfinite(group["mean"])]
        identified = group["run_id"].ne("")
        named = group.loc[identified & group["independent_run"]]
        named_valid = valid.loc[valid["run_id"].ne("") & valid["independent_run"]]
        kind = summary["quantity_kind"]
        basis_known = (
            kind in {"reconstructed_counts", "generic_signal", *_NORMALIZED_KINDS}
            and bool(summary["unit"])
            and (kind not in _NORMALIZED_KINDS or bool(summary["normalization_basis"]))
        )
        count_basis_known = (
            kind != "reconstructed_counts"
            or (summary["count_statistic"] in _COUNT_STATISTICS and pd.notna(summary["exposure_s"]))
        )
        comparable = basis_known and count_basis_known
        run_means = named_valid.groupby("run_id", sort=False)["mean"].mean() if comparable else []
        n_runs = len(run_means)
        if valid.empty:
            status = "no_valid_frames"
        elif not count_basis_known:
            status = "unverified_exposure"
        elif not basis_known and len(valid) > 1:
            status = "unverified_basis"
        elif n_runs >= 2:
            status = "ok"
        elif n_runs == 1:
            status = "single_named_run"
        elif not named_valid.empty:
            status = "unverified_basis"
        elif len(valid) == 1:
            status = "single_anonymous_image"
        else:
            status = "anonymous_frames_only"
        summary.update(
            status=status, mean=float(run_means.mean()) if n_runs else np.nan,
            run_to_run_sd=float(run_means.std(ddof=1)) if n_runs > 1 else np.nan,
            frame_mean=float(valid["mean"].mean()) if comparable or len(valid) == 1 else np.nan,
            n_runs=n_runs, n_named_runs=named["run_id"].nunique(),
            n_frames=len(group), n_valid_frames=len(valid),
            n_anonymous_frames=int((~identified).sum()),
            n_nonindependent_frames=int((identified & ~group["independent_run"]).sum()),
        )
        results.append(summary)
    return pd.DataFrame(results, columns=_SUMMARY_COLUMNS)
