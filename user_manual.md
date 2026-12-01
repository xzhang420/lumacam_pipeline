# User manual

In the visualization notebook, **Ex situ NCI → Ex situ sample analysis** compares multiple samples or variants and measures target resolution. [Instructions and recipe](docs/exsitu-analysis.md)

Use [README.md](README.md) for setup and the three common tasks. This manual explains the controls and saved files. The [glossary](docs/glossary.md) defines the scientific quantities; the [runbook](docs/runbook.md) gives executable examples.

## Select the right workspace

**Processing notebook:** reconstructed image inputs → reference/beam/background corrections → camera hot-pixel exclusion, crop and merging → publication and averaging. Raw detector reconstruction is a separate workflow.

**Visualization notebook:** published processing result, portable TIFF/FITS collection or reconstructed ToF cube → measurements and exports. It does not apply processing corrections to those images. Operando NCI and Ex situ NCI can use image-only work; EC is optional. Time of flight does not imply an NCI thickness calibration.

Load the saved main processing config before discovering an existing project. In visualization, open the published result or the profile's `settings.ini`. Select the intended image variant explicitly when several are present. Folder names do not establish whether images were corrected.

## Select, validate, run

Start with the project/input, experiment, variant and output name. Keep advanced options unchanged unless the task needs them. Validation reports ready, blocked or unavailable actions with concrete next steps. It lists planned reads/writes and effective settings; it does not save an INI, prepare references, run corrections or create a profile.

Run only the selected ready actions. Independent sections do not require one compulsory global chain. An action that needs a measurement or reference tells you which input is missing; explicitly choose that operation if it belongs to your task.

For scripts, use `catalog`, `inspect` and `process/visualize --validate-only`. Unknown actions/settings, malformed booleans and enabled missing inputs fail validation. `inspect` discovers layout; it is not a substitute for action readiness. [Commands](docs/runbook.md#public-cli-and-python-operations).

## Processing controls

| Control | Meaning |
| --- | --- |
| Reference / OB | Explicit shared source reference or an existing prepared reference, with its quantity/exposure/normalization metadata |
| ROI-percentile reference floor | **Off by default.** Recommended when the reference sample does not cover the full ROI occupied by the experiment samples; choose the threshold ROI inside the trusted reference-covered area. See the coverage limits below. |
| Beam correction | Uses each image's included acquisition windows, declared maximum supported beam interval and the reference normalization basis |
| Background | Separate shared BG, or median of the explicitly selected first N acquisition records after their individual corrections |
| Negative clipping | Off for new signed quantitative BG work; an explicit legacy choice remains reproducible |
| Camera hot pixels | Automatic exclusion of persistent detector coordinates in native v3 count processing. Choose a reviewed mask or turn exclusion off. |
| Crop | Changes represented image area; does not change the physical electrode-area declaration |
| Temporal merge | Mean/median retain units; pre-contract sums require a declared count-like quantity and complete per-pixel contributors; new own-dose products require mean/median |
| Spatial merge | Averages neighboring pixels and records their remaining geometric/valid support |
| Average | A separate summary of the loaded corrected stack |
| Partial publication | Off by default; an explicit choice publishes only the exact successful subset with incomplete status and exclusions |

### Review a camera hot-pixel mask

Automatic masking is enabled by default for native v3 count processing. For
each experiment and variant, each usable original frame supplies its own P95
from eligible positive counts. The automatic mask excludes a detector coordinate
when its count is strictly greater than 10 times that frame's P95 in more than
10% of the coordinate's eligible frames, with at least two hits. All usable
sample frames then share the same exclusion. A single hit cannot trigger an
automatic exclusion. The pipeline preserves the original count images.

Clear **Exclude persistent camera hot pixels** to turn masking off and retain
any saved review selection. **Use automatic mask** switches from a saved review
to automatic detection and leaves the approval file available for later use.

Select one experiment and reconstructed count-image variant in the processing
notebook. Confirm that the selected frames share the same camera coordinate grid.
The percentile table shows P90, P95 and P99 for all eligible pixels and for
positive eligible pixels. It also reports valid support and the zero fraction.

Choose the percentile population, percentile, brightness multiplier and
recurrence percentage. For example, a coordinate is a candidate if its count
exceeds five times that frame's positive-pixel P95 in at least 20% of frames
where the coordinate and threshold are both usable. That would require at least
two hits in 10 eligible frames or 100 hits in 500. The example values do not
set a pipeline default.

Review the proposed regions and the effect of the selected mask. The same
frames are shown before and after on matched color scales, including high
original mean-count frames and nearby frames. The shared-bin histogram compares
the original eligible, retained and excluded pixels using their recorded
counts. Check both the excluded area and the removed share of counts. A
stationary sample feature can also recur, so choose the regions based on the
preview and any independent detector evidence available.

Approve the reviewed regions and choose a named processing alternative. The
approved mask overrides the automatic mask and is bound to the source images
and selected settings. A changed selection needs a new review. The pipeline
applies the exclusion to corrected images before cropping or merging and carries
it into publication and subsequent measurements. Means use the remaining eligible
support. The exclusion covers the selected coordinates.
Any signal already spread beyond them during reconstruction or reference
preparation remains in the data.

Reference preparation retains the selectable positive-value floor/block/upsample operator and its invalid mask. With v3 beam correction enabled, sample and reference images are each divided by their own integrated-dose factor `D_i/D0`, where the common `D0` is the selected reference-minute dose. Reference images are normalized individually before their equal-weight mean. Different durations, tiny timing differences and exposures above 60 s are allowed when their count/window and beam evidence is valid. Planned, inferred and included durations remain acquisition provenance. Beam-only output is labeled **counts per reference-minute dose**; [equations and limits](docs/glossary.md#formulas-and-boundaries).

The extra ROI-percentile floor (`corrections.clip_reference=False` by default)
raises valid low reference values across the image to a percentile measured in
the selected reference ROI. It is recommended as a stabilization option when
reference-sample coverage is smaller than the experiment-sample ROI. It limits
artificial amplification in weak-reference regions, but does not establish the
reference response outside its measured coverage; thickness there retains that
calibration limitation. Invalid reference pixels remain invalid. Turning this
option off does not disable the earlier global-mean floor in reference preparation.

Read the correction timing notice and saved summary: estimated, run-envelope,
unknown or mixed timing remains conditional on the recorded windows. Equal
reference weights and positional legacy attestation have additional
[timing and binding limits](docs/glossary.md#timing-and-group-binding-limits).

Valid JSON exposure metadata supplies v3 acquisition windows without the raw
TPX3 files. V3 has no filesystem-mtime fallback: missing or invalid timing blocks
intensity correction. Accepted estimated and run-envelope windows keep their
recorded limitations; they do not become measured timing.

Beam gaps use `timing.beam_gap_policy=strict` by default. Each reading is held
forward to the next timestamp; an interval longer than the explicitly declared
`timing.beam_max_interval_seconds` blocks correction if it overlaps an exposure.
There is no automatic interpolation, zero filling or extrapolation beyond the
log endpoints. Gaps wholly outside the included exposure windows do not contribute.
Use a limit justified by the normal sampling cadence and timestamp jitter; recover
missing logs or explicitly exclude affected acquisitions rather than silently
bridging long gaps. The optional `legacy_hold` policy holds across long intervals
between recorded timestamps and requires an explicit compatibility decision.

A prepared BG already has the sample's normalization basis and is not corrected again. Beam-active prepared OB/BG reuse requires the recognized structured dose contract in an image/validity-bound sidecar; config declarations and free-text compatibility cannot establish it. Old prepared files must be rebuilt explicitly under a new **Preparation name**. Old/conflicting result destinations require a new **Analysis name**; previous files are preserved. Beam-disabled/legacy arithmetic and applicable nominal compatibility remain unchanged, and cannot consume the new normalized arrays. No exposure-only scaling is inferred when beam correction is disabled.

The new count scale changes beam-only counts and prepared OB pixels by `60/N` relative to an old common nominal target `N` seconds (30-fold at 2 s; unchanged at 60 s). Reference ratios and declared thickness remain unchanged up to rounding when old inputs shared that target. Existing absolute thresholds and display limits remain exactly as declared; review them for the count scale. Mixed old/unidentified or different-dose count bases cannot be aggregated as one count-like collection.

Temporal sums of new own-dose products are blocked in merging and averaging: summing two reference-minute arrays would change their represented exposure while retaining the old scale label. Choose mean or median. A distinct summed-exposure contract is not implemented. Pre-contract legacy/beam-disabled sum behavior remains unchanged; changing a policy or quantity label cannot make a new-contract sum compatible.

Partial publication can retain successful samples when a selected sample is
missing; a missing selected reference or floating output overflow still blocks.
Every row using an incomplete shared BG retains that BG's failed inventory and
stays incomplete, even if its own sample correction and subtraction succeed.
Selected BG sources and successful contributors are reported separately. An
unreadable first source can still block batch shape validation with partial
permission. Invalid correction dtype during batch preflight aborts the batch.
Failed/conflicting results stay preserved: result conflicts require a new
**Analysis name**; shared preparation work conflicts require a new **Preparation
name** at the reported path. See the
[API and failure rules](docs/runbook.md#public-cli-and-python-operations).

For active-v3 processing batches, changing the effective whole recipe or section
list requires a new **Analysis name**. An unchanged verified partial row can be
reused as incomplete while other rows continue; each row using an incomplete BG
also stays incomplete. This reuse requires the unchanged ordinary resume
identity; relocated incomplete batch reuse is not established. Dose gates use
each row's effective correction settings, and incompatible prepared bases still
block. Separate visualization and report refresh follow their own workflows
using saved products. A standalone report refresh permits unchanged partial-row
reuse: regenerable report outputs are excluded from its receipt, while scientific
frames, support files, manifests and config snapshots remain bound.

Keep prepared OB/BG files unchanged during a run. Beam-active batch completion
records bind the admitted inputs to the consumed reference/background evidence;
a later replacement cannot become the recorded input for earlier results. Resume
checks this evidence as well as current bytes and sidecars. Replacing a background,
even at the same path, requires a new **Analysis name**. For existing published v3
results with beam correction disabled, correction/background reruns check the
published processing chain and available dependency contents before rewriting
intermediate images. Enabling BG or changing published image-processing settings
requires a new **Analysis name**; upstream reruns preserve the configuration and
recipe records needed to reopen the existing publication. Older partial results
with unrecorded failed-source hashes require a reproducible source failure;
unproved cases stop and request a new **Analysis name**.
Some older incomplete results also need a new **Analysis name** because their
publication metadata cannot be reproduced by the current version. A failed
attempt can update processing logs/metadata while preserving the published images.

Use a new **Analysis name** when changing acquisition timezone/DST interpretation
or image settings for upstream reruns. The protection above is not comprehensive:
beam-active corrections-only reruns with changed image settings can still replace
a published config snapshot and prevent reopening the old result. See the
[compatibility limits](docs/compatibility.md).

Invalid or missing evidence in a saved v3 shared background stops preparation;
choose a new **Preparation name** to rebuild. An empty failure-message string in
an otherwise valid partial inventory is accepted; missing or non-text messages
and inconsistent contributor records remain errors.

With the v3 policy, different finite nonnegative beam values at the same UTC nanosecond are replaced by their arithmetic mean over all original rows, including identical repeats within a mixed group. Folder files contribute their original rows equally. Identical-only duplicates are quiet. One summary warning covers each CLI/API operation, including its nested validation, OB/BG work and all batch experiments. Separate GUI validation, shared-preparation and batch buttons are separate operations and may each show a notice. In a notebook session, corrections followed by background shares one notice; rerunning corrections/project, changing relevant settings or opening a new session starts a new cycle. The beam log records the policy, original row counts, duplicate groups/multiplicities and source hashes. Unsupported sub-nanosecond beam timestamps fail explicitly.

New correction runs write the detailed audit to `obint_beam_log.json.gz`. It stores each distinct shared beam-history record once and links each image to its exposure and correction evidence. Follow the log path recorded in the processing metadata. Older results can still use their original CSV logs. For a spreadsheet of per-image values, see [Inspect a beam-correction log](docs/runbook.md#inspect-a-beam-correction-log).


Scripts can group several calls with `from lumacam_pipeline.beam_warnings import beam_warning_operation` and `with beam_warning_operation():`. Separate operations receive separate notices; unrelated warnings retain their existing behavior. The legacy-policy loader keeps its historical duplicate handling; see [compatibility](docs/compatibility.md).

First N means the discovered selection of original acquisition records, including genuine zeros. In the verified loss-after-selection case, a missing selected baseline stays a failed slot rather than being replaced by N+1. This does not establish the selection when a file was already absent at discovery. First-frame subtraction measures change from that selected baseline; it is not automatically absolute thickness.

New merged timestamps use the exposure centroid of actual contributing windows. Existing point timestamps may be retained with declared semantics. Without windows/weights, a new merge can explicitly stay index-only or use a declared legacy timestamp policy. No timing is inferred from filesystem modification times.

## Measurement and quality controls

Select whole image, circle, rectangle or polygon. Region coordinates use image pixel centers. Pick the calculated methods and one primary method; the primary determines the main curve, while other methods remain in CSVs.

- **Mean, median and trimmed mean** describe eligible finite ROI values, including signed values. Trim fraction is per tail.
- **Active mean** uses values strictly above an explicit finite threshold in image units. Its denominator is the active subset.
- **Area-normalized thickness** is the supported ROI thickness integral divided by the declared physical electrode area. It needs calibrated micrometre values, pixel size and complete support for every nonmasked ROI pixel. It is not automatically a whole-electrode thickness.
- **Include imputed** is explicit and recorded. Exclusion makes those values unsupported for that metric, not zero. Invalid values remain unsupported; intentional geometric masks change represented area.
- **Quality** flags zeros, missing support and influential bright pixels without changing the values. A zero image is a warning, not automatic evidence of failure.

Inhomogeneity reports population SD, linear P90−P10, signed-ROI CV, edge–centre contrast and positive-signal centroid offset. Coverage/active CV need an explicit nonnegative threshold; circle-specific metrics need a circle. Nonpositive mean makes CV undefined. Tiny positive means may produce a large flagged CV; a declared signal floor can suppress it. Legacy positive-rectified plating metrics are a separately labelled family.

## Electrochemistry and timing

Potential/current plots work without quantitative EC thickness. Units such as A and Ah are converted numerically to mA and mAh; unknown headers need explicit mappings.

EC thickness requires declared capacity meaning, continuation/restart file boundaries, segment/reset policy, anchor, current polarity/deadband and a positive conversion with calibration basis. Missing segments require an explicit resumption assumption or new anchor. Current sign conflicts do not create hidden resets. A display zoom never changes the full-record integration anchor.

Naive timestamps need the applicable source timezone. Ambiguous DST times need an explicit offset/fold; nonexistent local times fail. UTC is stored internally. EC/image nearest matching has a finite 30 s software default, which is not an experimental validity guarantee. Review actual offsets, unmatched status and declared gaps. Point matching is not exposure-averaged EC.

## Figures, tables and movies

Choose the image panel, individual images, combined EC/image curves, inhomogeneity or ToF products needed for the question. Two-dimensional figures and optional 3D value surfaces use the same stored data; surface height is image value, not inferred morphology. Display stride changes rendering only.

A presentation time window affects selected plots/exports, not full calculations, capacity anchors or event numbering. CSV export distinguishes native tables from bounded nearest-matched comparison tables; missing entries stay missing.

Image movies offer image-sequence or elapsed-time playback. `dt_seconds` means experimental seconds per output sample, while FPS is playback speed. Elapsed playback uses actual strictly increasing timestamps and labels unobserved gaps. Requested combined movies save frame/time/offset/gap audits. FFmpeg absence disables video only. A PDF contains a still and an external movie link, not embedded MP4 playback.

Without FFmpeg, measurements and figures can complete while the requested movie is recorded as unavailable. The CLI returns a nonzero exit for that incomplete deliverable. Measurement active thresholds and nonnegative pattern thresholds have separate controls; changing appearance does not copy one into the other.

## Save, find and reopen

```text
proposal/
  raw/                              acquisition sources; not modified here
  reduced/data/experiment/          reconstructed images and acquisition metadata
  reduced/analysis/
    lumacam_pipeline.ini            main editable processing config
    shared_corrections/<variant>/   prepared shared inputs and their provenance
    <experiment>/<variant>/
      images/processed_frames/      exact published stack + validity/count sidecars
      processing/
        processed_dataset.json      portable identities, units, masks, UTC/windows
        config_used.ini             generated snapshot; do not edit as the main config
        recipes.json                generated processing evidence
      overview.md / overview.pdf
      visualization/<profile>/
        settings.ini                editable analysis profile
        dataset.json                input identity
        figures/ tables/ records/   exports and per-action evidence
        overview.md / overview.pdf
```

The folded **Scientific decisions and readiness** controls show applicable declarations, help, origins and the settings save destination. EC unit dropdowns are available for ambiguous headers; advanced JSON remains available for uncommon units, source overrides and DST folds. Validation uses full action names and gives a precise blocked requirement.

For an old INI, choose **Preview legacy migration** first. It writes nothing. Saving a migrated processing copy keeps that selected INI active; **Use selected INI as editable configuration** makes the destination explicit when reopening a copy. Saving a migrated visualization copy opens an isolated profile under `migrated_profiles/`, so its next Save/action cannot overwrite the old profile's `settings.ini`. Replacement is an explicit separate choice with a retained backup. Generated `config_used.ini` snapshots cannot be selected as the editable main config.

If the legacy profile used EC thickness, the preview requires an explicit **Legacy EC thickness decision**: potential/current only, or quantitative counter semantics with all applicable declarations. Opening an existing visualization profile resumes its saved settings without rewriting them. A fresh processing session cannot Save over an existing main INI until that INI is explicitly loaded.

For foreign paths, use **Move or copy a configuration between computers**. Enter a reviewed prefix mapping, save mode and destination; preview the resolved paths, then save. Changing the source, mapping or destination requires a new preview. This moves no images or metadata.

Existing historical layouts are supported. A named processing alternative keeps different correction/merge settings separate. A named analysis profile keeps analysis choices separate. Flat export layout is available; full audit records remain alongside exports.

`configs/` in a generated synthetic example contains **source templates**, not competing main configs. The ex-situ recipe saves the main editable INI in the proposal's analysis area before shared preparation, updates it with prepared OB/BG paths before the batch and records `main_config` for reopening. Existing mains are preserved unless `--replace-main-with-backup` is supplied; the old bytes remain beside the main. Processing snapshots are evidence. A copied result is reopened from its manifest, and copied analysis work from its profile settings. [Recipe and resume commands](docs/runbook.md#tiny-synthetic-recipes), [path and relocation rules](docs/runbook.md#paths-and-relocation).

Share the published result folder with its manifest and sidecars. Include EC inputs if the profile still needs them, `report_assets/` with Markdown, and any linked videos. Hash checks detect changed/missing evidence. Reopening a profile must not silently rerun processing.

## Read the delivery

Open `overview.pdf` and inspect its actual figures and page 1. Read `overview.md` for tables, identities and detailed warnings. Verify units, signs, ROI/masks, missing/imputed fractions and EC offsets before interpretation. A refreshed report may withhold stale exports or interpretations when relevant dependencies changed.

Report errors are separate from processing/measurement success; missing MD/PDF is an incomplete delivery. Author observations and limitations based on evidence. Do not infer material, causal mechanisms or independent-cell statistics from repeated frames. Technical checks do not replace scientific acceptance.


## Bounded beam-history disruptions in processed results

`timing.beam_gap_policy = bounded_hold` is opt-in and requires explicitly selected
`beam_max_interval_seconds` and `beam_gap_hold_seconds`. Each full abnormal beam-log
interval and the total overlap with an image's count-contributing windows must
satisfy the declared hold budget. Exposure outside the recorded log is an error.
Missing history does not establish physical beam stoppage or camera failure.

A readable sample rejected only by that rule retains its acquisition slot as a
black TIFF with no quantitative support. Keep its `.validity.npz`, normalization
metadata and published manifest together. Missing or changed required masks and
audits fail reopening. ROI values are missing; temporal means count only eligible
contributors and retain the reason and source membership. A black placeholder
contributes neither a zero value nor an extra denominator. Disrupted selected
reference or background sources block preparation.

In an analysis profile, `visualization.beam_disruption_annotation_seconds` is an
independent optional display setting. Leave it blank/unset for existing profiles;
set an explicit finite nonnegative duration in seconds to enable annotations
(zero displays all positive-duration events). It changes no doses, pixel masks or
measurements. Full beam-history intervals are deduplicated and touching intervals
of the same class are merged before the duration comparison. Their clipped
exposure overlaps and frame membership remain in the saved evidence. Invalid
measurements always break curves, including when their annotations are hidden.

Saved profiles recover beam events from portable processed products without the
original beam log. Measurement/event CSVs expose interval types, timing confidence,
reasons and the selected display threshold. Missing-image cadence gaps remain
separate inferred acquisition gaps; point timestamps do not establish exact
outage boundaries. Review both supported-frame counts and placeholder counts.

For a reference foil that covers part of the sample, use the [Partial OB foil coverage guide](docs/ob-coverage.md). Report the area supported by measured reference pixels and identify any exploratory extension.
