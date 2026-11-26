# Analyze existing ex situ images

Use this analysis to compare named regions of interest (ROIs) or measure spatial resolution from circle and straight-edge targets. Start with the reconstructed or processed images appropriate to the measurement. Keep the recipe and each new result under the proposal’s analysis folder. Existing results from earlier workflows can stay beside the new analysis.

## Choose and identify the images

1. Select the exact images and give each sample and reconstruction or processing variant a name. Include only the exposures you intend to analyze. Acquisition preview sums such as `sumAllRuns` are excluded.
2. Declare the image quantity, unit and count statistic. Use `reconstructed_counts` with unit `counts` for native reconstructed event images. Choose `native` for one exposure, `sum` for a sum of disjoint exposures, or `mean` for an averaged count product. For a target fit, verify `native` or `sum` and an unchanged native pixel grid. Count values alone cannot establish that provenance.
3. For normalized counts, give the actual unit and `normalization_basis`. For calibrated equivalent ⁶Li thickness, use `calibrated_thickness`, unit `µm`, and a `calibration` object with `reference_thickness_um` and `basis`. Compare or summarize repeats only on a common quantity, unit and calibration or normalization basis.
4. Give images from the same acquisition a common `run_id` and distinct `frame_id` values as needed. Use the same run and frame identities across variants derived from those acquisitions. Set `independent_run` to `false` for derived products that should be described per image only. Set a common `cohort_id` for the variants of one planned comparison. Matched width–signal comparisons require `exposure_s` for every image. For a disjoint sum, use the exposure represented by the entire sum.
5. If needed, declare `pixel_size_um` and `scale_basis` using a verified object-plane calibration for that image grid. For target fits without a verified scale, report widths in pixels.

Explicit TIFF paths work in both entry points. JSON recipes also accept FITS paths with `fits_hdu` where needed, or a `manifest` pointing to a published `processed_dataset.json` in place of `images`. An explicit `images` list is the route for declaring per-image run, frame and exposure identities. Relative input paths are resolved from the recipe location.

## Choose an ROI or target window

**ROI measurements.** Use `region: "whole"`, a circle with `roi` fields `x0`, `y0`, `r0`, or a rectangle with `x_min`, `y_min`, `x_max`, `y_max`. In a JSON recipe you can also use `region: "polygon"` with `roi.vertices` and a Boolean `mask` of the same shape as the image, where `true` includes a pixel. Coordinates use original image pixel centers, with x increasing right and y increasing down. Rectangle upper bounds are exclusive. Use distinct names for distinct ROIs.

- The mean uses eligible pixels, including genuine zeros. The default excludes imputed pixels. Set `include_imputed` to `true` to include them in eligible ROI statistics. The table reports nominal and remaining ROI size, valid support and counts of missing, excluded and imputed pixels.
- A spatial count total requires native or disjoint-sum reconstructed counts and complete observed support on the unmasked ROI, even when the ROI mean includes imputed values. A fully supported ROI can have a genuine zero total.
- Set `active_threshold` in the declared image unit to include the active mean and fraction of eligible pixels strictly above that threshold. An electrode-area contribution requires calibrated thickness, verified pixel scale, `electrode_area_mm2` and complete support. It integrates thickness over the represented ROI and divides by the declared electrode area. Incomplete support leaves this contribution blank.
- The repeat summary averages valid frames within each independent named run and gives those runs equal weight. Its sample standard deviation describes variation between runs and requires at least two usable named runs. Anonymous images remain available for per-image and descriptive frame summaries.

For datasets processed with partial open-beam (OB) coverage, each ROI reports the
mean calibrated with the initial reference alone, the mean on the directly
measured union, and the exploratory mean including accepted inferred response.
The columns beginning with `ob_` in `roi_frames.csv` give each eligible pixel
count, area fraction and area in mm² when the image has a known scale. The
initial-reference mean uses the separately preserved initial denominator even
where pooling the reference positions changes the denominator. A remaining
area fraction indicates how much of the target is still uncovered. The
default primary ROI statistics use the directly measured union. Set
`"ob_support_policy": "include_exploratory"` on a named ROI to include the
inferred region in its primary statistics. Generic `include_imputed` applies
to reference floors and filters within each support class.

For a comparison on common measured pixels, give the samples the same
`cohort_id` and `ob_comparison_grid` (for example
`"ob_comparison_grid": "registered-detector-grid-1"`). Use this declaration
only where the samples share the detector coordinates, crop, orientation and
pixel scale. The recipe also requires matching ROI definitions and acquisition
basis. Common-area summaries use the intersection of measured support across
eligible images in the comparison. Where an intersection or the registration
declaration is absent, the report gives individual coverage and keeps summaries
on their recorded support. Different supports can give different means on a
heterogeneous sample. A shared reference model contributes correlated error
across its frames.

**Resolution targets.** Give each `circle` or `edge` a name and a half-open `bounds` window `[x0, y0, x1, y1]`. Choose one target with room on both sides of the transition. A circle should have clear interior and exterior plateaus and coverage around most of its boundary. A straight edge should have enough clean length and a slant that samples different subpixel positions across scan lines. Mask known seams or neighboring objects with `exclude_bounds`, a list of boxes in the same coordinate order. A declared `saturation_counts` limit blocks a fit if any retained pixel reaches it.

Geometry is initialized from the selected window. In JSON, you can pass a circle seed such as `"geometry": {"center_x": 27.4, "center_y": 23.8, "radius_px": 12.2}` or an edge seed such as `"geometry": {"point": [81.4, 23.8], "angle_deg": 9}`. Edge angle is the tangent angle from +x toward +y. Both fits refine their seeds using retained pixels. Imputed, nonfinite and partially supported pixels are excluded from target fits.

## Validate, run and inspect

In [the visualization notebook](../lumacam_visualization.ipynb), select **Ex situ NCI** and open **Ex situ sample analysis**. Load a saved recipe or use **Create a recipe from TIFFs**. Enter the path to a new recipe before saving, then enter a new output folder. Use **Validate recipe** before **Run analysis**. The JSON recipe supports additional geometry, masks and frame declarations.

For the command line, copy the [complete JSON example](../examples/exsitu-comparison.json) to a file named `comparison.json` inside your analysis area. Replace every `REPLACE_WITH_IMAGE_FOLDER` path and verify the example names, coordinates and exposures against your images. This template represents two variants of the same two acquisitions and requests both ROI and target measurements. Remove any unneeded ROI or target. Declare common `rois` or `targets` at the top level, or use sample-level lists when their definitions differ. Each sample must have at least one action.

```sh
python -m lumacam_pipeline exsitu --recipe comparison.json --output comparison-results --validate-only
python -m lumacam_pipeline exsitu --recipe comparison.json --output comparison-results
```

Validation reads the inputs and returns target statuses without publishing a result. Check the fit reasons even when recipe validation reports `ready`. A successful run publishes to a new output folder and returns its artifact paths. Use a new folder for each deliberate rerun.

Open `overview.md` or `overview.pdf`, then inspect the applicable evidence.

| File | Contents |
| --- | --- |
| `roi_frames.csv` and `roi_summary.csv` | ROI statistics and support by image, with repeat summaries by sample, variant and basis |
| `target_fits.csv` and `target_summary.csv` | Widths, status, support, retained counts and fit diagnostics, with repeat summaries of accepted widths |
| `matched_signal_runs.csv` | Width and signal per matched run and variant, averaging matched frames within each run |
| `figures/` | ROI overlays and fit diagnostics from the first image of each sample and variant, with matched width–signal plots where supported |
| `recipe.json`, `recipe_used.json`, `sources.json` | Replay recipe with pinned inputs, exact submitted recipe, and source identities and hashes |

Use `comparison-results/recipe.json` as `--recipe` with a new `--output` to replay the recorded analysis. The replay recipe resolves source paths from its new location and pins the recorded image, manifest, FITS HDU and companion identities where applicable. Changed input content or inventory blocks a replay.

Matched width–signal comparisons require common acquisitions, target definitions, image grids, pixel support, represented exposure and calibration. Each signal is retained counts per second computed with the exposure declared for that image. Inspect the retained counts, fit status and diagnostics for each image before interpreting the signal–resolution trade-off. A count total is specific to the counted image product and selected support.

## What the resolution widths measure

Both estimators fit a Gaussian blur before integration over square native pixels using Poisson deviance. The circle model convolves a finite disk with an isotropic Gaussian. The straight-edge model measures the Gaussian width perpendicular to the edge. Both assume constant count plateaus on either side of the target. Illumination gradients, target irregularity and non-Gaussian blur can affect the estimates. Both models report Gaussian full width at half maximum (FWHM), `2.35482 × σ`. FWHM in micrometres also requires the declared object-plane pixel size.

A fit with inadequate plateaus, too little contrast, insufficient geometric support, a constrained width, or poor width precision reports `failed` and withholds FWHM and fitted geometry from the measurement table. An estimate with high deviance or structured transition residuals reports `review`. Inspect residuals and target geometry before using it. Each published width includes an approximate local standard error conditional on the model and retained pixels in `fwhm_local_error_px`, with `fwhm_local_error_um` when scale is available. The independent run summary reports run-to-run variation separately.

The solver’s width floor is σ = 0.15 px. A reportable estimate must exceed it by more than 0.005 px and its local σ error. Against a 24-point-per-axis reference integration, fitted disk widths were within 0.3% of known inputs at σ = 0.16, 0.18 and 0.20 px across four subpixel positions. The σ = 0.15 px cases reached the floor and returned no width.

In seven deterministic synthetic comparisons, the portable circle estimates were within 1% of the input Gaussian widths over FWHM 0.57–3.77 px. The earlier finite-disk fit reached its 0.35 px sigma lower bound on the narrowest case and agreed within 0.2% of the portable estimates for the two broader cases. The portable edge estimates were within 2.3% of the input Gaussian widths over 0.75–7.54 px. The historical Pyerre workflow fits a Voigt profile to the derivative of a binned edge profile. It yielded profile widths of 1.43–7.68 px for the same cases. Its displayed resolution uses the 10% MTF half-period, a separate metric. Equivalence on experimental images remains untested. MTF reporting is deferred.
