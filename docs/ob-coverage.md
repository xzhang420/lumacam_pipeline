# A reference foil that covers part of a cell

Use **Use prepared OB/BG and correct samples → Partial OB coverage** in the processing notebook for either NCI mode. Choose this option when a cell protrudes beyond the usable ⁶Li reference foil. The default with a blank recipe path keeps the existing reference preparation. A percentile floor stabilizes small positive denominators and does not measure reference response outside the foil.

| Available data | Choose | How to interpret the result |
| --- | --- | --- |
| One partial reference | Measured footprint | Report the mean foil-equivalent thickness over the indicated measured area, with its fraction of the sample region. |
| Several compatible, physically shifted reference acquisitions | Shifted reference positions | Use observations at their original detector locations. Compare overlap at fixed dose scale before including newly measured pixels. |
| One partial reference and an estimate is useful | Exploratory rim | The local OB response can extend into a narrow band after the withheld-edge checks pass. The extension-inclusive mean is a sensitivity check. Unqualified pixels remain unavailable. |

## Set up a reference

1. Select your **original OB** stack in the correction settings or prepare it with this same coverage recipe. For a prepared OB, keep its normalization, validity and footprint sidecars together. A historical prepared TIFF alone has lost the donor information needed for a new footprint calculation.
2. Enter a new JSON filename under the proposal analysis folder, or browse to an existing recipe and click **Load recipe into editor**. Enter detector rows and columns from the native TIFF. Set foil and sample circles separately. **x** is a column, **y** a row, pixel centres start at zero in the top left, and radius is in native pixels. An optional binary target mask replaces the sample circle. A same-grid exclusion mask can remove holes, seams and persistent detector defects. Supply a reference-specific mask for donor pixels known to be defective. Camera masks reviewed for particular sample frames are specific to those frames.
3. Specify the inward guard that excludes the foil transition and the footprint of upstream filtering. Record what establishes registration and those distances. Choose an original reference TIFF for the optional overlay, then click **Preview geometry**. The preview counts geometric overlap. Signal, dose and agreement checks can reduce the accepted area.
4. Click **Save recipe**, then run corrections as usual. The proposal INI points to that JSON. Use a new analysis name when changing an existing processing result. For comparison across cells in a batch, verify the target for each experiment. The batch section accepts an optional JSON map with one entry per selected experiment, such as `{"exp101": "ob-recipes/exp101.json", "exp102": "ob-recipes/exp102.json"}`. Recipe paths in the map are relative to the map file. On the CLI the same map can be passed with `process-batch --ob-recipes MAP.json`.

After processing, open the PNG ending in **.footprint.png** beside the effective reference TIFF. It shows the area admitted by the checks. The matching JSON records decisions and residuals. The NPZ holds native-grid masks and denominator controls. Keep these files together for reproducible reuse.

## Shifted positions and the exploratory rim

Use **Additional settings** in the editor for source placements, detector segments and scientific limits. A recipe is plain JSON suitable for editing with an AI agent. Paths to masks and additional OB sources are relative to its directory. The primary source comes from the processing config. Keep the native grid, source placement ID and response basis documented. See the [shifted-position example](../examples/ob-coverage/union.json) and [exploratory-rim example](../examples/ob-coverage/rim.json) for the complete fields. Their numerical limits and evidence statements describe synthetic fixtures. Set your experiment’s limits and record the evidence for them before looking at holdout results.

For shifted references record what moved, whether the cell was reclamped, foil uniformity, reconstruction variant, contact, gain, optics, spectrum and dose equivalence. Define minimum usable overlap and uncertainty limits before examining agreement. An unqualified position cannot extend the primary measured region. Each placement or independent validation reference needs its own acquisition. A matching copy in one stack contributes once. Verified count windows that touch at a boundary are compatible with separate frames. Frames or placements that share any positive duration are withheld from an independence comparison. Conflicting counts or validity on the same verified windows, or overlapping re-cuts within the primary stack, block preparation until the operator selects one reconstruction. Comparisons involving a gap-filled beam-dose estimate are withheld. The primary footprint retains its configured exposure-normalization policy. References used together need a verified common dose. With beam normalization disabled, the primary footprint is available on its original count basis. The overlap test requires positive response on the declared minimum usable area in both positions. Agreement must also hold across a chain of placements.

For rim mode specify the maximum distance, angular sectors, buffered block sizes, donor and validation support, minimum common-dose donor signal, and relative bias/tail limits. Relative errors are fractions (0.05 means 5%). The last distance edge gives the maximum reach from eligible support. Donors come from the adjacent measured interior. The estimator tests its prediction against withheld native OB strips. Insufficient evidence or a failing sector limits coverage, including when the image looks visually smooth. The empirical error describes the reference model. A shared reference error carries across all frames.

A matching independent shifted or full-coverage exposure can test an estimate on its actual detector footprint. Supply it as a validation position, separate from every calibration or tuning exposure. For comparisons between acquisitions, declare the relative dose-scale uncertainty as a fractional bound in `rim.dose_relative_uncertainty`. A block is externally checked only when its sector and distance interval pass and its observed block error is within the tail tolerance at every admissible dose scale. Isolated exceedances within a passing stratum are marked unconfirmed and excluded from externally checked coverage, even if a block exceeds the tolerance at all admissible scales.

A stratum is contradicted when the family-adjusted confidence interval for the signed mean inverse error lies entirely above the positive bias limit or entirely below the negative limit after allowing for dose uncertainty. The inverse error is the observed response divided by the predicted response, minus one. It is linear in the observed response, so opposing errors can cancel in the mean. Excess tail scatter, reciprocal bias or directional variation can leave a stratum unconfirmed. The disagreement overlay marks the pixels compared in a contradicted stratum. The signed confidence interval uses a block bootstrap and spends half of the stratum's error allowance on each tail. Its resolution requires `(resamples + 1) × (1 − confidence) / (2 × number of strata) ≥ 1`. The declared spatial buffer supports the assumed independence of the blocks.

If a stack contains several independently acquired runs, the held-out-run check needs a verified common dose and the uncertainty bound. If that evidence is unavailable, you can use measured coverage or select a single physical run for the spatial holdout. A scalar beam monitor, an optical flat, and agreement with total cell charge each measure something different from the local capture response.

In the visualization notebook choose **OB reference coverage for mean thickness**. The primary estimate uses measured coverage. Explicit exploratory inclusion also reports the relevant area, pixel counts and paired means. Check where real signal might vary in an uncovered cell edge before interpreting differences between means. Missing area has unknown thickness.

Notebook previews and image exports follow the same coverage selection. The legacy NCI plating metrics use their existing positive-rectified mean and threshold on eligible pixels. Their CSV names the coverage and gives the eligible pixel count, area and fraction. It also distinguishes inferred pixels included in the metric from otherwise eligible inferred pixels excluded by the measured policy. Whole-anode totals, plated fractions and spatial summaries are withheld when the anode ROI lacks full support. The automatic centre estimate uses fully measured, non-imputed images because a footprint edge can resemble the electrode boundary. Enter the centre manually when the measured images do not support that estimate.

## Run a measured-only synthetic example

From the pipeline checkout in its Python environment:

```bash
python -m lumacam_pipeline.synthetic_recipes create --output ob-demo
cp examples/ob-coverage/processing.ini ob-demo/processing.ini
cp examples/ob-coverage/measured.json ob-demo/proposal/measured.json
python -m lumacam_pipeline --config ob-demo/processing.ini process --validate-only
python -m lumacam_pipeline --config ob-demo/processing.ini process
```

On Windows, copy the two files to the same destinations with File Explorer. The generated two sample frames contain 10 and 20 counts against a 20-count reference representing 2 µm, at equal dose. Eligible measured pixels should read 1 and 2 µm. Uncovered sample pixels are invalid. The numerical settings in the examples apply only to these fixtures.
