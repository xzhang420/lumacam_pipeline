"""Figures and evidence reports for the portable ex situ comparison."""

from pathlib import Path
from textwrap import wrap

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.image import imread
from matplotlib.lines import Line2D

from .measurements import ob_measurement_policy, region_mask
from .ob_support import ob_masks
from .reducers import pixel_support


_WIDTH_BASIS = [
    "cohort_id", "target", "target_definition", "type", "method", "quantity_kind",
    "unit", "normalization_basis", "count_statistic", "pixel_size_um", "scale_basis",
]
_SERIES = ["sample", "variant"]
_COLORS = ("#e69f00", "#56b4e9", "#009e73", "#f0e442", "#0072b2", "#d55e00", "#cc79a7")
_POINT_COLORS = ("#ad6500", "#0072b2", "#00865e", "#6742a3", "#b12329", "#313742", "#c35f9a")
_MARKERS = ("o", "s", "D", "^", "v", "P", "X")


def _write_figure(figure, stage, filename):
    path = Path("figures") / filename
    (stage / path.parent).mkdir(exist_ok=True)
    FigureCanvasAgg(figure)
    figure.savefig(stage / path, dpi=150, facecolor="white")
    figure.clear()
    return path.as_posix()


def _limits(values):
    finite = np.asarray(values)[np.isfinite(values)]
    if not len(finite):
        return 0, 1
    low, high = np.percentile(finite, [1, 99])
    return low, high if high > low else low + 1


def _label_source(figure, title, name, variant, source_label):
    titles = wrap(title, 87, max_lines=2, placeholder="…")
    lines = wrap(f"{name} • {variant}", 87, max_lines=2, placeholder="…")
    if source_label:
        lines.extend(wrap(source_label, 87, max_lines=2, placeholder="…"))
    figure.suptitle("\n".join([*titles, *lines]), fontsize=11)


def draw_overlay(stage, idx, name, variant, image, rois, states, *, unit=None, source_label=None):
    """Draw declared ROI boundaries and eligible support of a representative image."""
    array = np.asarray(image, dtype=float)
    eligible, imputed, _, _ = pixel_support(array, states)
    display = np.where(eligible, array, np.nan)
    figure = Figure(figsize=(8.8, 5.1), layout="constrained")
    axis, key = figure.subplots(1, 2, gridspec_kw={"width_ratios": [1.4, 1]})
    key.axis("off")
    low, high = _limits(display)
    axis.set_facecolor("#dddddd")
    plot = axis.imshow(display, cmap="gray", vmin=low, vmax=high, interpolation="nearest")
    color_label = f"Recorded image value ({unit})" if unit else "Recorded image value"
    figure.colorbar(plot, ax=axis, label=color_label, shrink=.78)
    axis.set(xlabel="Image x (px)", ylabel="Image y (px)")
    footprint = ob_masks(states, array.shape)
    title = "Representative ROI overlay · contrast scaled per image" if footprint is not None else "Representative ROI overlay"
    _label_source(figure, title, name, variant, source_label)
    entries = []
    if footprint is not None:
        for support, color, style, label in ((footprint['ob_target'], "#009e73", ":", "OB target"),
                                             (eligible & footprint['ob_extrapolated'], "#cc79a7", "--", "Inferred OB response")):
            if support.any():
                axis.contour(np.arange(-1, array.shape[1] + 1), np.arange(-1, array.shape[0] + 1),
                             np.pad(support, 1), levels=[.5], colors=[color], linestyles=style, linewidths=1.4)
                entries.append(Line2D([], [], color=color, linestyle=style, label=label))
    for index, roi in enumerate(rois):
        selected = region_mask(array.shape, roi, allow_empty=True)
        color = _COLORS[index % len(_COLORS)]
        style = ("-", "--", ":")[index // len(_COLORS) % 3]
        if selected.any():
            # Padding makes the boundary visible for a whole-image ROI.
            contour = np.pad(selected, 1)
            axis.contour(
                np.arange(-1, array.shape[1] + 1), np.arange(-1, array.shape[0] + 1),
                contour, levels=[.5], colors=[color], linestyles=style, linewidths=1.3,
            )
        ob_policy = ob_measurement_policy(roi)
        included, _, _, _ = pixel_support(array, states, include_imputed=roi.get("include_imputed", False),
                                          include_ob_extrapolated=ob_policy == 'include_exploratory')
        values = array[selected & included]
        if values.size:
            if footprint is not None:
                coverage = "Exploratory mean" if ob_policy == 'include_exploratory' else "Measured-union mean"
                nominal = (selected & footprint["ob_target"]).sum()
                counts = f"{coverage} {_value(values.mean())}\n{values.size:,}/{nominal:,} target px"
            else:
                counts = f"Mean {_value(values.mean())} • {values.size:,} eligible px"
        else:
            counts = "No eligible pixels"
        label = "\n".join(wrap(str(roi["name"]), 33, max_lines=2, placeholder="…"))
        entries.append(Line2D([], [], color=color, linestyle=style, label=f"{label}\n{counts}"))
    axis.set(xlim=(-.6, array.shape[1] - .4), ylim=(array.shape[0] - .4, -.6))
    # The full ROI inventory remains in the table when a dense legend would overlap.
    shown = 8
    key.legend(handles=entries[:shown], loc="center left", fontsize=8, frameon=False)
    if len(entries) > shown:
        key.text(.04, .035, f"{len(entries) - shown} more entries in roi_frames.csv", fontsize=8)
    path = _write_figure(figure, stage, f"roi_{idx + 1:03d}.png")
    source = f" Source {source_label}." if source_label else ""
    if unit:
        source += f" Image values are in {unit}."
    caption = (
        f"ROI overlay for {name} • {variant}.{source} Gray gaps indicate unsupported or masked image pixels. "
        f"The frame contains {int((eligible & imputed).sum()):,} eligible imputed pixels before applying ROI-specific policies."
    )
    if footprint is not None:
        caption += " Each overlay uses its own grayscale limits. ROI means use the pixel coverage named in the legend."
    return caption, path


def _profile(axis, distance, observed, expected):
    # Average observed and expected values over the same signed-distance bins.
    bins = min(80, max(10, int(np.ptp(distance) * 4)))
    inner = np.linspace(distance.min(), distance.max(), bins + 1)[1:-1]
    ids = np.searchsorted(inner, distance)
    count = np.bincount(ids, minlength=bins)
    supported = count > 0
    x, obs, fit = (
        np.bincount(ids, weights=values, minlength=bins)[supported] / count[supported]
        for values in (distance, observed, expected)
    )
    axis.scatter(x, obs, color="#222e38", s=13, label="Observed bin mean")
    axis.plot(x, fit, linewidth=1.4, color="#0072b2", label="Fitted bin mean")
    axis.axvline(0, color="0.55", linestyle=":", linewidth=1)
    axis.set(xlabel="Signed boundary distance (px)", ylabel="Mean counts per pixel", title="Target profile")
    axis.legend(loc="best", fontsize=8, frameon=False)


def draw_fit(stage, idx, j, name, variant, result, diagnostic, *, source_label=None):
    """Show measured and modeled count pixels plus the fit residual and profile."""
    figure = Figure(figsize=(9.2, 6.3), layout="constrained")
    axes = figure.subplots(2, 2)
    observed = diagnostic.get("observed")
    expected = diagnostic.get("expected")
    if observed is not None:
        observed = np.where(diagnostic["mask"], observed, np.nan)
        low, high = _limits(observed)
        plot = axes[0, 0].imshow(observed, cmap="viridis", vmin=low, vmax=high, interpolation="nearest")
        figure.colorbar(plot, ax=axes[0, 0], shrink=.75, label="Counts per pixel")
        axes[0, 0].set(title="Retained target pixels", xlabel="Window x (px)", ylabel="Window y (px)")
    if expected is not None:
        plot = axes[0, 1].imshow(expected, cmap="viridis", vmin=low, vmax=high, interpolation="nearest")
        figure.colorbar(plot, ax=axes[0, 1], shrink=.75, label="Counts per pixel")
        axes[0, 1].set(title="Fitted counts", xlabel="Window x (px)", ylabel="Window y (px)")
        residual = diagnostic["residual"]
        finite = np.abs(residual[np.isfinite(residual)])
        span = max(1.0, np.percentile(finite, 99)) if finite.size else 1.0
        plot = axes[1, 0].imshow(residual, cmap="coolwarm", vmin=-span, vmax=span, interpolation="nearest")
        figure.colorbar(plot, ax=axes[1, 0], shrink=.75)
        axes[1, 0].set(title="Signed Poisson deviance residual", xlabel="Window x (px)", ylabel="Window y (px)")
        _profile(axes[1, 1], diagnostic["distance_px"], diagnostic["counts"], diagnostic["predicted"])
    else:
        if observed is None:
            axes[0, 0].axis("off")
        axes[0, 1].axis("off")
        axes[1, 0].axis("off")
        axes[1, 1].axis("off")
        axes[1, 1].text(.5, .5, "Model profile unavailable", ha="center", va="center", fontsize=11)
    status = str(result["status"]).replace("_", " ")
    _label_source(figure, f"Target {result.get('name')} • {status}", name, variant, source_label)
    path = _write_figure(figure, stage, f"target_{idx + 1:03d}_{j + 1:03d}.png")
    caption = f"Target {result.get('name')} for {name} • {variant}. Fit status {status}."
    if source_label:
        caption += f" Source {source_label}."
    if result.get("reason"):
        caption += f" {result['reason']}"
    return caption, path


def _widths(table):
    rows = table.copy()
    rows["count_statistic"] = rows.get("count_statistic", "unspecified")
    scaled = rows["pixel_size_um"].notna() & rows["pixel_size_um"].gt(0)
    physical = pd.to_numeric(rows["fwhm_um"], errors="coerce")
    pixels = pd.to_numeric(rows["fwhm_px"], errors="coerce")
    rows["fwhm"] = np.where(scaled, physical, pixels)
    rows["width_unit"] = np.where(scaled, "µm", "px")
    return rows


def _independent(rows):
    declared = rows.get("independent_run", pd.Series(True, index=rows.index))
    return declared.astype("boolean").fillna(True) & rows["run_id"].fillna("").ne("")


def _run_summary(signals):
    columns = [*_SERIES, *_WIDTH_BASIS, "width_unit", "status", "width_mean", "width_run_sd",
               "width_frame_mean", "n_runs", "n_fit_rows", "n_ok", "n_review", "n_failed",
               "n_partial_support", "n_retained_supports", "qc_reasons"]
    rows = []
    keys = [*_SERIES, *_WIDTH_BASIS, "width_unit"]
    for values, group in _widths(signals).groupby(keys, sort=False, dropna=False, observed=True):
        status = group["status"]
        accepted = group.loc[status.eq("ok") & np.isfinite(group["fwhm"])]
        named = accepted.loc[_independent(accepted)]
        run_means = named.groupby("run_id", sort=False)["fwhm"].mean()
        reasons = group["reason"].fillna("")
        partial = group.get("nonfinite_pixels", pd.Series(0, index=group.index)).fillna(0).gt(0)
        n_runs = len(run_means)
        if accepted.empty:
            group_status = "no_accepted_widths"
        elif n_runs >= 2:
            group_status = "ok"
        elif n_runs == 1:
            group_status = "single_named_run"
        else:
            group_status = "anonymous_images"
        rows.append({
            **dict(zip(keys, values)), "status": group_status,
            "width_mean": run_means.mean(), "width_run_sd": run_means.std(ddof=1),
            "width_frame_mean": accepted["fwhm"].mean(), "n_runs": n_runs,
            "n_fit_rows": len(group), "n_ok": len(accepted),
            "n_review": int(status.eq("review").sum()), "n_failed": int(status.eq("failed").sum()),
            "n_partial_support": int(partial.sum()),
            "n_retained_supports": group.loc[group["support_id"].ne(""), "support_id"].nunique(),
            "qc_reasons": " | ".join(dict.fromkeys(reasons[reasons.ne("")])),
        })
    return pd.DataFrame(rows, columns=columns)


def _matched_runs(signals):
    """Compare independent runs on a common target, scale and retained pixel support."""
    if signals.empty:
        return pd.DataFrame()
    results = []
    keys = [*_WIDTH_BASIS, "width_unit"]
    widths = _widths(signals)
    for column in ("exposure_s", "counts_per_second", "retained_counts"):
        widths[column] = pd.to_numeric(widths[column], errors="coerce").astype(float)
    for values, group in widths.groupby(keys, sort=False, dropna=False, observed=True):
        if not group["comparison_status"].eq("matched").all() or not group["status"].eq("ok").all():
            continue
        exposures, rates = group["exposure_s"], group["counts_per_second"]
        if not (np.isfinite(exposures) & exposures.gt(0) & np.isfinite(rates)).all():
            continue
        if (not _independent(group).all() or group["support_id"].fillna("").eq("").any()
                or not np.isfinite(group["fwhm"]).all() or not np.isfinite(group["retained_counts"]).all()):
            continue
        # Match actual frame IDs together with the finite target pixels and represented exposure.
        signatures = []
        for _, series in group.groupby(_SERIES, sort=False):
            identity = list(zip(series["run_id"], series["frame_id"].fillna("")))
            if len(identity) != len(set(identity)):
                break
            signatures.append(set(zip(identity, series["support_id"], series["exposure_s"].fillna(-1))))
        else:
            if len(signatures) >= 2 and all(signature == signatures[0] for signature in signatures):
                for ids, run in group.groupby([*_SERIES, "run_id"], sort=False):
                    results.append({
                        **dict(zip(keys, values)), **dict(zip([*_SERIES, "run_id"], ids)),
                        "n_frames": len(run), "fwhm": run["fwhm"].mean(),
                        "signal": run["counts_per_second"].mean(),
                        "signal_metric": "counts_per_second", "signal_unit": "counts/s",
                    })
    return pd.DataFrame(results)


def _roi_figures(stage, summary):
    """Plot comparable ROI means across series without combining their values."""
    keys = ["roi_name", "roi_definition", "quantity_kind", "unit", "normalization_basis", "acquisition_basis"]
    if summary.empty or not set(keys).issubset(summary.columns):
        return []
    defined = summary[keys].fillna("").ne("").all(axis=1)
    numeric_basis = ("count_statistic", "exposure_s", "pixel_size_um", "scale_basis", "nominal_roi_pixels")
    keys += [key for key in numeric_basis if key in summary]
    raw_count = summary["quantity_kind"].eq("reconstructed_counts")
    exposure = summary.get("exposure_s", pd.Series(np.nan, index=summary.index))
    statistic = summary.get("count_statistic", pd.Series("", index=summary.index))
    exposure = pd.to_numeric(exposure, errors="coerce").astype(float)
    defined &= ~raw_count | (np.isfinite(exposure) & exposure.gt(0) & statistic.isin({"native", "sum", "mean"}))
    if "ob_summary_basis" in summary:
        support = summary["ob_summary_basis"]
        defined &= support.eq("") | support.str.startswith("common:")
        keys.append("ob_summary_basis")
    figures = []
    for _, group in summary.loc[defined].groupby(keys, sort=False, dropna=False, observed=True):
        values = group["mean"].where(group["n_runs"].gt(0), group["frame_mean"])
        visible = group.assign(plotted_mean=values).loc[np.isfinite(values)]
        if len(visible[_SERIES].drop_duplicates()) < 2:
            continue
        first = visible.iloc[0]
        intervals = visible["run_to_run_sd"].where(visible["n_runs"].ge(2)).fillna(0)
        left = (visible["plotted_mean"] - intervals).min()
        right = (visible["plotted_mean"] + intervals).max()
        margin = .07 * max(right - left, abs(left) / 10, .01)
        for offset in range(0, len(visible), 8):
            rows = visible.iloc[offset:offset + 8]
            figure = Figure(figsize=(9.2, max(3.4, 1.5 + .48 * len(rows))), layout="constrained")
            axis = figure.add_subplot(111)
            labels = []
            for index, row in enumerate(rows.itertuples(index=False)):
                name = "\n".join(wrap(f"{row.sample} • {row.variant}", 33, max_lines=2, placeholder="…"))
                sd = row.run_to_run_sd if row.n_runs >= 2 and np.isfinite(row.run_to_run_sd) else None
                label = f"{name}\n{_value(row.plotted_mean)}"
                if sd is not None:
                    label += f" ± {_value(sd)}"
                labels.append(label)
                axis.errorbar(row.plotted_mean, index, xerr=sd, fmt="o", markersize=6,
                              markerfacecolor="#0072b2" if row.n_runs else "white",
                              markeredgecolor="#0072b2", ecolor="#0072b2", elinewidth=1.2, capsize=3)
            axis.set_yticks(range(len(labels)), labels)
            axis.set_ylim(len(labels) - .45, -.55)
            axis.set_xlim(left - margin, right + margin)
            if axis.get_xlim()[0] < 0 < axis.get_xlim()[1]:
                axis.axvline(0, linewidth=.8, color="0.55")
            axis.tick_params(axis="y", length=0, labelsize=8)
            axis.grid(axis="x", alpha=.2)
            common = str(first.get("ob_summary_basis", "")).startswith("common:")
            count = int(first["ob_common_measured_pixels"]) if common else 0
            if common:
                axis.set_xlabel(f"Common measured ROI mean ({first['unit']}) · {count:,} shared pixels")
            else:
                axis.set_xlabel(f"ROI mean ({first['unit']})")
            title = wrap(f"ROI mean comparison • {first['roi_name']}", 70, max_lines=2, placeholder="…")
            label = wrap(first["acquisition_basis"], 81, max_lines=1, placeholder="…")
            axis.set_title("\n".join([*title, *label]), fontsize=12)
            caption = (
                f"ROI {first['roi_name']}. The series share the ROI definition and {first['unit']} units. "
                f"Acquisition basis {first['acquisition_basis']}. Filled points show equally weighted run means. "
                f"Open points summarize eligible images. Error bars show sample SD across at least two named runs."
            )
            if common:
                caption += f" Values use the same {count:,} directly measured pixels on the declared registered grid."
            if len(visible) > 8:
                caption += f" Series {offset + 1}–{min(offset + 8, len(visible))} of {len(visible)} share the same axes."
            filename = f"roi_mean_comparison_{len(figures) + 1:03d}.png"
            figures.append((caption, _write_figure(figure, stage, filename)))
    return figures


def _matched_figures(stage, matched):
    if matched.empty:
        return []
    illustrations = []
    keys = [*_WIDTH_BASIS, "width_unit", "signal_metric", "signal_unit"]
    for _, group in matched.groupby(keys, sort=False, dropna=False, observed=True):
        first = group.iloc[0]
        series = list(group.groupby(_SERIES, sort=False))
        xpad = .06 * max(np.ptp(group["signal"]), abs(first["signal"]) / 10, .1)
        ypad = .09 * max(np.ptp(group["fwhm"]), abs(first["fwhm"]) / 10, .01)
        for offset in range(0, len(series), 7):
            figure = Figure(figsize=(9.4, 4.8), layout="constrained")
            axis, key = figure.subplots(1, 2, gridspec_kw={"width_ratios": [2.5, 1]})
            key.axis("off")
            handles = []
            for index, ((sample, variant), rows) in enumerate(series[offset:offset + 7]):
                name = "\n".join(wrap(f"{sample} • {variant}", 27, max_lines=3, placeholder="…"))
                label = f"{name}\n{_count(len(rows), 'run')}"
                handles.append(axis.scatter(rows["signal"], rows["fwhm"], s=45, facecolors="none",
                                            edgecolors=_POINT_COLORS[index], marker=_MARKERS[index],
                                            linewidth=1.1, label=label))
            key.legend(handles=handles, loc="center left", frameon=False, fontsize=9)
            axis.set(xlabel=f"Mean retained count rate ({first['signal_unit']})",
                     ylabel=f"Mean fitted FWHM ({first['width_unit']})",
                     xlim=(group["signal"].min() - xpad, group["signal"].max() + xpad),
                     ylim=(group["fwhm"].min() - ypad, group["fwhm"].max() + ypad))
            axis.grid(axis="both", alpha=.2)
            figure.suptitle("Matched target width and retained signal")
            scale = first["pixel_size_um"]
            scale_text = f"{scale:g} µm/px ({first['scale_basis']})" if pd.notna(scale) else "pixel units"
            caption = (
                f"Cohort {first['cohort_id']} • target {first['target']}. "
                f"{_count(group['run_id'].nunique(), 'matched run')}. "
                f"One point per named run and series. Points average matched frame widths and signals within each run. "
                f"Reported scale {scale_text}. Signal basis {first['normalization_basis']} ({first['count_statistic']}). "
                f"Each frame’s retained counts are divided by its represented exposure."
            )
            if group.duplicated(["signal", "fwhm"], keep=False).any():
                caption += " Some points coincide. The matched run table lists each point."
            if len(series) > 7:
                caption += f" Series {offset + 1}–{min(offset + 7, len(series))} of {len(series)} share the same axes."
            path = _write_figure(figure, stage, f"matched_width_signal_{len(illustrations) + 1:03d}.png")
            illustrations.append((caption, path))
    return illustrations


def _value(value):
    return f"{value:.5g}" if pd.notna(value) and np.isfinite(value) else "unavailable"


def _count(n, item, plural=None):
    return f"{n} {item if n == 1 else (plural or item + 's')}"


def _roi_lines(summary):
    lines = []
    for row in summary.to_dict(orient="records"):
        name = f"{row['sample']} • {row['variant']} • {row['roi_name']}"
        if row["n_runs"]:
            value = f"Mean of run means {_value(row['mean'])} {row['unit']} across {row['n_runs']} named runs"
            if row["n_runs"] >= 2:
                value += f" (sample SD {_value(row['run_to_run_sd'])} {row['unit']})"
        elif pd.notna(row["frame_mean"]):
            value = f"Descriptive frame mean {_value(row['frame_mean'])} {row['unit']}"
            if row["status"] == "unverified_exposure":
                value += " (unverified acquisition basis)"
        else:
            value = row["status"].replace("_", " ").capitalize()
        basis = row["normalization_basis"]
        basis_text = f" Basis {basis}." if basis else ""
        acquisition_basis = row.get("acquisition_basis")
        if pd.notna(acquisition_basis) and acquisition_basis != basis:
            basis_text += f" Acquisition basis {acquisition_basis}."
        coverage = str(row.get("ob_summary_basis", ""))
        if coverage:
            if coverage.startswith("common:"):
                basis_text += " Common measured OB footprint."
            elif coverage.startswith("include_exploratory:"):
                basis_text += " Exploratory OB coverage."
            else:
                basis_text += " Directly measured OB union."
        lines.append(f"{name} | {value}. {row['n_valid_frames']}/{row['n_frames']} usable ROI rows.{basis_text}")
    return lines


def _footprint_lines(frames):
    if "ob_support_policy" not in frames:
        return []
    details = frames.loc[frames["ob_support_policy"].notna()]
    lines = []
    for (sample, variant, roi_name), group in details.groupby(["sample", "variant", "roi_name"], sort=False):
        row = group.iloc[-1]
        area = int(row["ob_target_pixels"])
        unit = row["ob_mean_unit"]
        estimates = [
            f"{label} {_value(row[f'ob_{key}_mean'])} {unit} ({int(row[f'ob_{key}_pixels'])}/{area} px)"
            for key, label in (("first_measured", "Initial measured"), ("measured_union", "Measured union"),
                               ("extension_inclusive", "Exploratory extension inclusive"))
        ]
        rim = int(row["ob_extrapolated_pixels"])
        checked = int(row["ob_externally_checked_pixels"])
        missing = row["ob_remaining_fraction"]
        suffix = f" Uncovered area {missing:.1%}." if np.isfinite(missing) else ""
        lines.append(f"{sample} • {variant} • {roi_name} ({row['image']}). " + ". ".join(estimates)
                     + f". Inferred OB response in {rim} px, with independent checks in {checked} px." + suffix)
    return lines


def _target_lines(summary):
    lines = []
    for row in summary.to_dict(orient="records"):
        name = f"{row['sample']} • {row['variant']} • {row['target']}"
        n_runs, unit = row["n_runs"], row["width_unit"]
        if n_runs:
            value = f"Mean FWHM {_value(row['width_mean'])} {unit} across {n_runs} named runs"
            if n_runs >= 2:
                value += f" (sample SD {_value(row['width_run_sd'])} {unit})"
        elif pd.notna(row["width_frame_mean"]):
            value = f"Descriptive frame mean FWHM {_value(row['width_frame_mean'])} {unit}"
        else:
            value = "Accepted FWHM unavailable"
        quality = f"{row['n_ok']} accepted, {row['n_review']} for review, {row['n_failed']} failed"
        if row["n_partial_support"]:
            quality += f", {row['n_partial_support']} with incomplete pixel support"
        scale = f" Scale {row['pixel_size_um']:g} µm/px ({row['scale_basis']})." if pd.notna(row["pixel_size_um"]) else ""
        lines.append(f"{name} | {value}. {quality}.{scale}")
    return lines


def _findings(frames, signals, matched, roi_figures):
    lines = []
    if not frames.empty:
        valid = int(frames["status"].eq("ok").sum())
        partial = int((frames["status"].eq("ok") & frames["valid_fraction"].lt(1)).sum())
        lines.append(f"ROI measurements have eligible values in {valid}/{len(frames)} image–ROI rows. "
                     f"{partial} usable rows have incomplete support after deliberate masking.")
        if valid and not roi_figures:
            lines.append("An across-series ROI plot requires a shared ROI definition, unit and comparison basis.")
    if not signals.empty:
        statuses = signals["status"].value_counts()
        lines.append(f"Target fitting yielded {_count(statuses.get('ok', 0), 'accepted estimate')}, "
                     f"{_count(statuses.get('review', 0), 'estimate for review', 'estimates for review')} "
                     f"and {_count(statuses.get('failed', 0), 'failed fit')}.")
        if matched.empty:
            lines.append("A width–signal plot requires at least two compatible series with identical named runs, "
                         "frame identities and retained target pixels, plus a known matching exposure per frame.")
        else:
            groups = matched.groupby(_WIDTH_BASIS, dropna=False, sort=False)
            lines.append(f"Matched width–signal comparisons cover {_count(groups.ngroups, 'compatible group')}.")
            for _, compatible in groups:
                means = compatible.groupby(_SERIES, sort=False)[["fwhm", "signal"]].mean()
                if len(means) < 2:
                    continue
                ends = means.sort_values("fwhm", kind="stable").iloc[[0, -1]]
                first = compatible.iloc[0]
                comparisons = [f"{sample} / {variant}: {row.fwhm:.3g} {first.width_unit} at "
                               f"{row.signal:.3g} {first.signal_unit}"
                               for (sample, variant), row in ends.iterrows()]
                lines.append(f"{first.target}, {compatible.run_id.nunique()} matched run(s). "
                             + " versus ".join(comparisons) + " (mean width and retained signal).")
                break  # The first page shows one comparison; all compatible groups have figures.
    return lines


def _pdf(stage, findings, sections, illustrations, files):
    path = stage / "overview.pdf"
    with PdfPages(path, metadata={"Title": "Ex situ image comparison", "Author": "LumaCam pipeline"}) as pdf:
        page = 0

        def new(title):
            figure = Figure(figsize=(8.27, 11.69))
            figure.text(.08, .95, title, fontsize=18, weight="bold", va="top")
            return figure

        def save(figure):
            nonlocal page
            page += 1
            figure.text(.08, .035, f"LumaCam  •  Ex situ image comparison  •  {page}", fontsize=8, color="0.4")
            pdf.savefig(figure)

        def text(figure, lines, top, width=84, size=10, max_lines=None):
            for line in lines:
                wrapped = wrap(str(line), width, max_lines=max_lines, placeholder="…") or [""]
                figure.text(.08, top, "\n".join(wrapped), fontsize=size, va="top", linespacing=1.25)
                top -= .016 * len(wrapped) + .009
            return top

        def picture(figure, item, top):
            caption, filename = item
            data = imread(stage / filename)
            height = min(.48, .86 * 8.27 / 11.69 * data.shape[0] / data.shape[1])
            axis = figure.add_axes([.07, top - height, .86, height])
            axis.imshow(data)
            axis.axis("off")
            caption_top = top - height - .012
            caption_lines = max(1, min(8, int((caption_top - .12) / .016)))
            return text(figure, [caption], caption_top, width=88, size=9, max_lines=caption_lines)

        figure = new("Ex situ image comparison")
        top = text(figure, findings, .895)
        if illustrations:
            top = picture(figure, illustrations[0], top - .018)
        figure.text(.08, max(.08, top - .02), "Open the Markdown report and linked evidence tables for full details.",
                    fontsize=9, color="#00668c", url="overview.md")
        save(figure)

        figure = None
        top = 0.0
        for heading, lines in sections:
            if not lines:
                continue
            expanded = [part for line in lines for part in [*(wrap(line, 88) or [""]), ""]]
            start = 0
            while start < len(expanded):
                if top < .20:
                    if figure is not None:
                        save(figure)
                    figure = new("Measurement summaries")
                    top = .895
                label = heading if start == 0 else f"{heading} (continued)"
                figure.text(.08, top, label, fontsize=12, weight="bold", va="top")
                top -= .032
                end = min(len(expanded), start + int((top - .085) / .0145))
                figure.text(.08, top, "\n".join(expanded[start:end]), fontsize=9, va="top",
                            linespacing=1.25, fontfamily="DejaVu Sans Mono")
                top -= .0145 * (end - start) + .02
                start = end
        if figure is not None:
            save(figure)

        for item in illustrations[1:]:
            figure = new("Figures")
            picture(figure, item, .89)
            save(figure)

        figure = new("Evidence files")
        for index, (label, filename) in enumerate(files.items()):
            figure.text(.08, .895 - .033 * index, f"{label}  •  {filename}", fontsize=10,
                        color="#00668c", url=filename)
        save(figure)


def publish_report(stage, frames, summary, signals, illustrations):
    """Write downloadable evidence and readable Markdown/PDF from completed measurements."""
    stage = Path(stage)
    targets = _run_summary(signals) if not signals.empty else pd.DataFrame()
    matched = _matched_runs(signals)
    roi_figures = _roi_figures(stage, summary)
    figures = _matched_figures(stage, matched) + roi_figures + list(illustrations)
    tables = {
        "roi_frames": ("Per-image ROI measurements", frames),
        "roi_summary": ("ROI and repeat summary", summary),
        "target_fits": ("Per-image target fits and quality checks", signals),
        "target_summary": ("Target fit and repeat summary", targets),
        "matched_signal_runs": ("Matched width and signal by run", matched),
    }
    artifacts = {"overview_md": "overview.md", "overview_pdf": "overview.pdf"}
    files = {"Recipe": "recipe.json", "Sources and image hashes": "sources.json"}
    for key, (label, table) in tables.items():
        if not table.empty:
            filename = f"{key}.csv"
            table.to_csv(stage / filename, index=False)
            artifacts[key] = filename
            files[label] = filename

    findings = _findings(frames, signals, matched, roi_figures)
    scope = ["Results describe the selected processed or reconstructed images and declared targets."]
    if not frames.empty:
        scope.extend([
            "ROI means use eligible signed values, including valid zeros. Valid fraction uses the remaining unmasked ROI.",
            "Imputed pixels contribute to ROI means only when explicitly included. Reconstructed count totals require observed pixels.",
            "Reconstructed count summaries across named runs require a declared count statistic and matching positive exposure.",
            "Reported area contributions retain the declared electrode denominator. Incomplete ROI support leaves the contribution unavailable.",
        ])
        if "ob_support_policy" in frames:
            findings.append("The ROI table gives initial-reference, measured-union and exploratory means with coverage on the same target.")
            scope.extend([
                "Means on different areas can differ because the sample is spatially heterogeneous.",
                "Common-area comparisons require a declared shared detector grid and use the intersection of directly measured pixels.",
                "Errors from a shared reference model are correlated across frames. Internal boundary holdouts characterize the model on measured strips. The uncovered contribution remains unknown.",
            ])
    scope.append(
        "Named-run means weight independent runs equally. Run SD is the sample standard deviation across at least two run means. "
        "It describes run variation within the named sample and compatible basis."
    )
    if not signals.empty:
        scope.append(
            "Target widths describe the fitted response for the chosen target and imaging geometry. Review and failed fits stay in the "
            "per-image table. Only accepted fits contribute to width summaries."
        )
    sections = [("ROI measurements", _roi_lines(summary)), ("Target fit summaries", _target_lines(targets)),
                ("Measurement scope", scope)]
    footprint_lines = _footprint_lines(frames)
    if footprint_lines:
        sections.insert(1, ("OB footprint on the last listed image per series", footprint_lines))
    match_status = signals.get("comparison_status", pd.Series(dtype=str)).fillna("")
    qc = [f"{status.replace('_', ' ').replace(';', ' / ')} ({n} fit rows)"
          for status, n in match_status.value_counts().items() if status and status != "matched"]
    if qc:
        sections.insert(2, ("Comparison availability", qc))

    lines = ["# Ex situ image comparison", "", *(f"- {line}" for line in findings), "",
             "[PDF overview](overview.pdf)", ""]
    if figures:
        first_caption, first_path = figures[0]
        lines += [f"![Result figure]({first_path})", "", first_caption, ""]
        for index, (_, path) in enumerate(figures):
            artifacts[f"figure_{index + 1:03d}"] = path
    lines += ["## Evidence files", "", *(f"- [{label}]({path})" for label, path in files.items()), ""]
    for title, body in sections:
        if body:
            lines += [f"## {title}", "", *(f"- {line}" for line in body), ""]
    if len(figures) > 1:
        lines += ["## Additional figures", ""]
        for caption, path in figures[1:]:
            lines += [f"![Result figure]({path})", "", caption, ""]
    (stage / "overview.md").write_text("\n".join(lines), encoding="utf-8")
    _pdf(stage, findings, sections, figures, files)
    return artifacts
