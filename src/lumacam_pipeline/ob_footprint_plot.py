"""Render the admitted detector support and reference residual diagnostics."""

import numpy as np


def write_reference_qc(path, binding, maps):
    """Write a portable QC figure once for the saved effective denominator."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.patches import Circle, Patch

    diagnostics = binding["diagnostics"]
    spans = diagnostics["counts"]
    fig = Figure(figsize=(11, 5.5), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.add_gridspec(2, 2, width_ratios=(1.15, 1))
    coverage = fig.add_subplot(axes[:, 0])
    witness_disagrees = maps.get("cause_rim_witness_contradicted_block", np.zeros_like(maps["ob_target"]))
    witness_unconfirmed = maps.get("cause_rim_witness_unconfirmed_block", np.zeros_like(maps["ob_target"]))
    classes = (
        ("Outside target", "#ffffff", ~maps["ob_target"]),
        ("Unsupported", "#d4d7dc", maps["ob_unsupported"]),
        ("Measured on first placement", "#329377", maps["ob_first_measured"] & maps["ob_measured"]),
        ("Additional measured support", "#477ac0", maps["ob_measured"] & ~maps["ob_first_measured"]),
        ("Exploratory estimate", "#e99d35", maps["ob_extrapolated"] & ~(maps["ob_externally_checked"] | witness_disagrees | witness_unconfirmed)),
        ("Independent check passed", "#a8538f", maps["ob_externally_checked"]),
        ("Compared, unconfirmed", "#8a6b44", witness_unconfirmed),
        ("Disagreement supported for stratum", "#a34145", witness_disagrees),
    )
    palette = [color for _, color, _ in classes]
    labels = np.zeros(maps["ob_target"].shape, np.uint8)
    for index, (_, _, mask) in enumerate(classes):
        labels[mask] = index
    coverage.imshow(labels, origin="upper", interpolation="nearest", cmap=ListedColormap(palette),
                    norm=BoundaryNorm(np.arange(-.5, len(palette)), len(palette)))
    position = diagnostics["recipe"]["primary"]
    edge = position["circle"]
    for radius, linestyle in ((edge["radius"], "--"),
                              (edge["radius"] - position["guard_px"] - position["filter_radius_px"], ":")):
        coverage.add_patch(Circle((edge["x"], edge["y"]), radius, fill=False, color="#202733",
                                  linewidth=1, linestyle=linestyle, clip_on=True))
    coverage.set(xlabel="Detector column (pixel)", ylabel="Detector row (pixel)", title="Effective OB support")
    handles = [Patch(color=color, label=label) for label, color, mask in classes[1:] if mask.any()]
    handles.extend((
        Line2D([], [], color="#202733", linestyle="--", label="First foil edge"),
        Line2D([], [], color="#202733", linestyle=":", label="First guard boundary"),
    ))
    coverage.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, -.14), frameon=False,
                    fontsize=8, ncol=2)

    pairs = diagnostics["overlap"].get("pairs", [])
    strata = (diagnostics.get("rim") or {}).get("strata", [])
    rim_rows = [(row, row.get("holdout", {})) for row in strata]
    rim_rows = [(row, metric) for row, metric in rim_rows if "signed_inverse_denominator_bias" in metric]
    pair_rows = [(pair, pair["tests"][0]) for pair in pairs if pair.get("tests")
                 and "mean_symmetric_relative_residual" in pair["tests"][0]]
    if pair_rows:
        overlap = fig.add_subplot(axes[0, 1] if strata else axes[:, 1])
        _overlap_plot(overlap, pair_rows, diagnostics["recipe"]["overlap"]["equivalence_margin"])
    if strata:
        rim = fig.add_subplot(axes[1, 1] if pair_rows else axes[:, 1])
        _rim_plot(rim, rim_rows)
    if not pair_rows and not strata:
        details = fig.add_subplot(axes[:, 1])
        details.axis("off")
        comparison = diagnostics.get("off_mode_overlap_comparison") or {}
        total = spans["target"]
        measurements = [
            f"Target  {total:,} pixels",
            f"Measured  {spans['measured']:,} pixels",
            f"Unsupported  {spans['unsupported']:,} pixels",
        ]
        if comparison:
            measurements.extend(("", "Compared with unguarded preparation",
                                 f"{comparison['changed_pixels']:,} of {comparison['overlap_pixels']:,} common pixels changed"))
        if diagnostics["overlap"].get("rejected_sources"):
            measurements.extend(("", "Supplemental placement withheld.",
                                 "See the QC record for the comparison outcome."))
        elif pairs:
            measurements.extend(("", "Overlap evidence was insufficient for a residual estimate."))
        details.text(.02, .62, "\n".join(measurements), va="center", fontsize=11, transform=details.transAxes)
    fig.savefig(path, dpi=150)


def _overlap_plot(axis, rows, margin):
    axis.axhspan(-100 * margin, 100 * margin, alpha=.12, color="#329377", label="Equivalence margin")
    for index, (pair, metrics) in enumerate(rows, 1):
        value = 100 * metrics["mean_symmetric_relative_residual"]
        passed = pair["status"] == "passed"
        color = "#329377" if passed else "#a34145"
        low, high = metrics["interval_including_relative_dose_uncertainty"]
        axis.vlines(index, 100 * low, 100 * high, color=color, linewidth=1.2)
        axis.scatter(index, value, color=color, zorder=3)
    tick_labels = [" / ".join(pair["positions"]) for pair, _ in rows]
    if len(rows) <= 5:
        axis.set_xticks(np.arange(1, len(rows) + 1), tick_labels, rotation=20, ha="right")
    axis.axhline(0, linewidth=.8, color="#56606b")
    axis.set(title="Measured overlap by placement pair", ylabel="Mean symmetric residual (%)")
    axis.legend(loc="best", fontsize=8, frameon=False)


def _rim_plot(axis, rows):
    axis.set(title="Internal spatial holdout", xlabel="Outer reach of stratum (pixels)",
             ylabel="Signed inverse-denominator bias (%)")
    axis.axhline(0, linewidth=.8, color="#56606b")
    if not rows:
        axis.text(.5, .63, "Insufficient evidence for a residual estimate", va="center", ha="center",
                  fontsize=9, transform=axis.transAxes)
        return
    for accepted, label, color in ((True, "Accepted target pixels", "#329377"), (False, "Withheld", "#a34145")):
        selected = [(row, metric) for row, metric in rows if bool(row["accepted_pixels"]) == accepted]
        if selected:
            axis.scatter([row["outer_reach_px_inclusive"] for row, _ in selected],
                         [100 * metric["signed_inverse_denominator_bias"] for _, metric in selected],
                         color=color, label=label, alpha=.75)
    axis.legend(loc="best", fontsize=8, frameon=False)
