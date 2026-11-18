# Glossary and scientific limits

| Term | Meaning here |
| --- | --- |
| **Reduction** | Reconstruct raw detector events into images, in measurement-control/reconstruction software outside this package. |
| **Processing** | Correct reconstructed images: reference/OB, beam or BG correction, white spots, merging and averaging. |
| **Analysis / visualization** | Measure existing processed products, correlate EC, and create tables, figures or movies. It authorizes no upstream rerun. |
| **NCI** | Neutron capture imaging. The supplied direct-intensity calibration relates image signal to a declared reference thickness. It is not a transmission or Beer–Lambert inversion. |
| **OB / reference** | Explicit reference image(s) and their preparation, count/exposure identity, calibration and beam normalization. A filename does not establish suitability. |
| **ROI-percentile reference floor** | Optional extra lower bound on valid reference values; **off by default** (`corrections.clip_reference=False`). Recommended when the reference sample does not cover the whole experiment-sample ROI, using a threshold ROI within the trusted reference-covered area. It stabilizes division without establishing calibration outside that coverage. |
| **BG / background** | Shared corrected background, or the corrected median of the selected first N acquisition records. First-frame BG measures change from that baseline. |
| **Beam correction** | Divide each image by its declared beam/exposure factor, using supported forward-held beam intervals and exact included acquisition windows. |
| **Variant** | One selected reconstruction/product family, such as a photon-range variant. Do not mix it with another merely because shapes match. |
| **Processing alternative** | Named destination for a different correction, crop, merge or filtering recipe; preserves previous results. |
| **Analysis profile** | Named independent analysis settings and exports for one dataset. |
| **Source template INI** | Starting settings copied/generated for a task. It is not another live main config. |
| **Main config** | The proposal's editable processing `lumacam_pipeline.ini`. |
| **Snapshot** | Generated `processing/config_used.ini` recording a successful recipe; not the file to edit to resume processing. |
| **Quantity kind** | `reconstructed_counts`, `normalized_counts`, `reference_ratio`, `calibrated_thickness`, `generic_signal` or `unknown`, established by trusted metadata or an explicit declaration. |
| **Calibration** | An explicit relationship with known basis and units. A mode name, filename or suggestive contrast cannot create one. |
| **ROI** | Selected region of image pixel centers: whole image, circle, rectangle or polygon. It need not represent the entire physical electrode. |
| **Electrode area** | Explicit physical denominator for an area-normalized thickness measurement. Cropping/masking does not change this declaration. |
| **Valid zero** | A measured value of zero with supported provenance. It remains a zero even when a quality warning is present. |
| **Missing / invalid** | Unsupported data, represented as missing with reason/state. Never a fabricated zero or an automatic white-spot replacement. |
| **Imputed** | A finite value affected by a recorded reference floor, preparation or replacement method. It can describe propagated reference support without replacing the sample pixel itself. Its inclusion policy and reason masks are retained. |
| **Masked out** | Intentionally excluded geometry. It changes represented area; it is not proof that the physical electrode is smaller. |
| **Source content identity** | SHA-256 of an input used at this stage, including reconstructed TIFF/FITS and needed reference/BG/state metadata. The internal role `raw_sample` means an uncorrected reconstructed image; it does not mean detector TPX3 payloads or authorize reduction. |
| **Contributor count** | Observed eligible sources at each aggregate pixel, alongside the nominal selected count. Partial temporal sums stay missing. |
| **UTC / source timezone** | UTC identifies instants. A timezone interprets naive source clocks; it does not mean the operating system's local zone. Repeated DST times require an explicit fold/offset. |
| **Exposure centroid** | Duration-weighted center of actual contributing windows; it can lie in an acquisition gap. It is not an exposure-averaged EC measurement. |
| **EC nearest match** | Point-time association within a finite tolerance, with actual offset and unmatched status, without extrapolation. |
| **Capacity anchor** | Zero at the first observed valid counter sample, or an explicitly declared earlier origin. Presentation cropping does not move it. |
| **Primary signed metrics** | Metrics calculated from the signed finite eligible ROI values. Legacy positive-rectified metrics are separately labelled. |
| **CV** | Population SD divided by a positive ROI mean, subject only to a declared signal floor. Undefined for a nonpositive mean; unstable large values near zero are flagged, not capped. |
| **P90−P10** | Descriptive spread using linear percentiles. For `[-1,0,1]`, the value is 1.6. |
| **Coverage** | Fraction of finite eligible ROI values strictly above an explicit threshold; not automatically whole-electrode coverage. |
| **Area support** | Every nonmasked ROI pixel must be eligible for the area integral. One unsupported native pixel makes it missing, including after binning. Deliberate masks retain their known fractional area. |
| **Observation / conclusion** | A descriptive observation must cite actual evidence and limits. An authored scientific conclusion remains a human judgment, not automatic acceptance by a passing test. |

## Formulas and boundaries

With v3 beam correction enabled, each image uses its own exact included windows and forward-held beam values. Let `b(t)` have the declared compatible monitor unit U, `D_i` be its integrated dose proxy [U s] and `T_i` the included duration [s]:

```text
D_i = sum over included windows of integral b(t) dt
D0 = 60 s * sum(selected reference-image doses) / sum(their durations)
f_i = D_i / D0
X_corrected,i = X_i / f_i
prepared_reference = existing_preparation(mean_j(X_ref,j / f_ref,j))
h_i = h_ref * X_corrected,i / prepared_reference
```

A calibrated-thickness flag with explicitly contradictory units such as nm or counts is rejected; this revision adds no automatic image-unit conversion. Explicit generic or ToF quantities do not become NCI thickness through a mode/default flag. A trusted legacy calibration with blank/unknown units can retain its declared legacy interpretation, which must remain visible.

The last relation applies only to a declared direct-intensity calibration. Reference-ratio output omits `h_ref`. Beam-only counts use the unit label **counts per reference-minute dose**. The numerical `reference_beam_integral_per_minute` is `D0`; do not multiply it by another 60. A prepared reference supplies its recorded `D0`; beam-only correction needs an explicitly declared positive value. The 60 s scale is a software convention, not a planned exposure or calibrated physical fluence. Acquisition nominal/planned/inferred durations remain separate provenance and may differ or exceed 60 s.

Normalize each reference before the equal-weight arithmetic mean, then retain the existing floor, block/upsample and optional percentile floor. Selected-reference dose evidence defines `D0`; explicitly allowed partial payload loading uses only the successful inventoried payloads in the mean, with recorded weights and incomplete status. Equal frame weights can give a short/noisy frame the same influence as a long one; they do not establish equal precision or independent replicates. Prepared backgrounds already inhabit the corrected sample basis and are subtracted once.

The optional ROI-percentile floor is separate from the existing global-mean
floor. Its threshold is calculated inside a declared circular ROI that is covered
by the reference sample, then applied as a lower bound to valid reference pixels
throughout the image. It is off by default and recommended as a stabilization
option when experimental samples occupy a larger ROI than the reference sample.
The floor does not reconstruct the unmeasured reference response or fill invalid
pixels, so quantitative results outside the reference coverage retain an explicit
calibration limitation.

These relations assume extensive counts and a dose-proportional response. Dark/time-proportional components, detector nonlinearity or inaccurate windows can bias results. Estimated windows stay estimated: a true 57 s exposure represented by a 60 s window can produce `0.5 * 57/60 = 0.475`, without an arithmetic error. The pipeline does not alter the recorded duration to recover an expected physical ratio.

Legacy correction retains `f = (B/B_ref)*(T/T_nominal)`; beam-disabled correction retains `f=1` and its existing nominal compatibility rules. Neither path may consume newly reference-minute-normalized prepared arrays.

New-contract temporal merging/averaging supports mean and median. Temporal sum is
blocked because it changes represented exposure without an implemented derived
summed-exposure contract. Existing pre-contract count sums retain their rules.

Beam-history values for reference, background and sample must represent compatible intensity units. Sampling cadence is a different property: a faster log does not establish whether a value is a rate or a count per bin. Do not rescale values from cadence or infer a new physical model. The approved calculation retains the declared forward-hold convention.

```text
area-normalized thickness = sum(eligible ROI thickness * represented pixel area)
                            / declared physical electrode area
```

This integral requires complete support for the remaining unmasked ROI. A smaller ROI returns its represented contribution divided by the declared electrode area; it does not automatically estimate the missing electrode.

`image_measurements.mask` is a 2D boolean inclusion array in image row/column coordinates: true includes a pixel and false geometrically excludes it. It must match the image shape and combines with the declared ROI. Nominal, excluded and remaining support are recorded; the physical electrode denominator stays unchanged.

Centre/edge descriptors use `inhomogeneity.centre_radius_fraction` and `edge_start_fraction` within a declared circular ROI. The compatibility spellings `inner_fraction` and `outer_fraction` select those same fractions. `noise_floor` is a compatibility spelling of `min_mean_signal`, the declared signal floor for CV eligibility. Conflicting spellings block. Quality settings may explicitly override imputed/zero inclusion; unset quality settings inherit the measurement policy.

Acquisition gaps contribute no acquisition duration or dose. Beam gaps are unsupported intervals unless a declared policy explicitly supports them. Missing EC does not remove valid images. Quality flags do not change numbers. Frames within a series are repeated observations of one specimen/cell, not independent-cell replicates. Noise, ROI choice and background can change apparent spatial variation; contrast alone identifies neither material nor cause.

## Timing and group-binding limits

V3 reads exposure windows from durable JSON metadata independently of raw TPX3
payloads. A supported exposure manifest or acquisition/experiment run envelope
can supply timing while the raw files are archived elsewhere. Missing or invalid
timing blocks intensity correction; v3 does not reconstruct windows from file
modification times. This does not waive count/window binding, timezone, beam
coverage or the accepted limits of estimated and run-envelope timing.

Executed normalization retains per-frame timing classes and an aggregate
`timing_summary` in the basis/manifest. It identifies measured, estimated,
`run_envelope`, unknown and mixed timing; the correction message flags the latter
four conditions. This describes the recorded evidence without adding a rejection
policy or making estimated windows measured.

A run envelope spans recorded run endpoints and may include non-counting
overhead. At constant beam, overhead `tau` within recorded duration `T` makes the
normalized response proportional to `(T-tau)/T`. A **hypothetical** common overhead
of 0.2 s in sample/reference envelopes of 2 s/60 s gives
`(1-0.2/2)/(1-0.2/60) = 0.903`, about 9.7% low. This is a sensitivity example,
not a measurement of acquisition overhead for this dataset. No guessed overhead
is subtracted.

Equal reference weights also give short-frame timing errors more influence. For
two equal-response references at constant beam, a common small duration error of
0.1 s at 2 s and 60 s gives an illustrative first-order sensitivity magnitude of
`0.1*(1/2+1/60)/2 = 2.6%`; pooled-dose weighting would give
`2*0.1/(2+60) = 0.32%`. Sign and exact magnitude depend on the error definition.
The approved equal-weight estimator remains unchanged; this comparison does not
validate a pooled estimator or estimate an uncertainty for a real result.

Legacy multi-TIFF runs assign successive window groups to selected TIFFs by
position using `n_tpx_per_image`; the final group may be shorter. Count/window
attestation is an informed provenance decision requiring reduction-history
evidence for that exact association. It is not independent verification and can
miss a misassigned final group. A verified TIFF-generation binding checks the
TIFF bytes and exact included/excluded records and window endpoints. These are
recorded-consistency checks, not proof that an algorithm was executed. Keep
missing association evidence unresolved and choose actions that do not require
that correction; do not infer the association from a desired ratio.
