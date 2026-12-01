# Local runbook

For named ROI comparisons and circle/edge resolution, use `python -m lumacam_pipeline exsitu --recipe RECIPE.json --output NEW_FOLDER --validate-only`, then repeat without `--validate-only` to publish. [Quantities, examples and output contract](exsitu-analysis.md)

Use this bundle and its explicit task decisions. No private skill, previous conversation or remote service is needed. Preserve inputs and notebook files. Start by identifying **processing** or **analysis/visualization**; raw reduction is outside this package.

For natural-language data-run requests, follow the
[flexible data-run workflow](data-run-workflow.md), which routes processing only,
analysis/visualization only, or both to the commands below and defines pilot,
resume, reporting and optional agent roles.

## Setup and diagnostics

From the software folder:

```sh
python setup_environment.py
python setup_environment.py --install
```

The second command is the explicit dependency-install/download step. Later use `./launch_processing.sh` or `./launch_visualization.sh` on Ubuntu; use the matching `.cmd` on Windows. They launch authenticated localhost Jupyter with the project-local kernel. Never disable authentication or expose the server to the network to solve a launch problem.

On Windows, `setup_windows.cmd` performs setup checks; `setup_windows.cmd --install` explicitly authorizes installing dependencies. Then double-click the matching notebook launcher.

For the commands below, activate `.venv` on Ubuntu (`. .venv/bin/activate`). On Windows, replace `python` with `.venv\Scripts\python.exe`; no PowerShell policy change is required.

```sh
python -m lumacam_pipeline doctor --json
python -m lumacam_pipeline catalog --kind actions
python -m lumacam_pipeline catalog --kind settings
```

Doctor works even without scientific imports and explains missing dependencies. FFmpeg is optional for movies only. Native Windows installation/GUI execution needs its own smoke check; Linux contract tests do not establish that result.

When FFmpeg is missing, requested numerical and figure actions still run. The movie receives an explicit unavailable record, and CLI delivery remains incomplete with a nonzero exit. Install FFmpeg and request the movie again to complete that deliverable.

Windows smoke check: unpack to a path containing a space, run setup, run doctor, launch each notebook, confirm the kernel path is inside this folder's `.venv`, then execute one synthetic recipe and open its PDF and figure. Record the commands, package versions, kernel, exits and product paths. Leave native Windows status pending until actually tested.

## Tiny synthetic recipes

Create a **new** directory. The generator refuses existing directories and creates no raw detector files.

```sh
python -m lumacam_pipeline.synthetic_recipes create --output demo
```

`demo/decisions.json` contains the synthetic author's choices and their provenance. Naive TIFF/beam clocks need their declared zones; the FITS files contain two image HDUs; the ToF axis is declared in an adjacent metadata JSON. `demo/fixture_manifest.json` contains source hashes and known numerical answers for checking; it is not a model of a real experiment. `demo/configs/` contains source templates. Validate before running:

```sh
python -m lumacam_pipeline.synthetic_recipes validate --root demo --family exsitu --variant shared
python -m lumacam_pipeline.synthetic_recipes run --root demo --family exsitu --variant shared
```

Run the variants applicable to each task family:

| Family | Variants | Explicit plan |
| --- | --- | --- |
| `exsitu` | `shared`, `first_frames` | Prepare declared shared OB and optional shared BG; validate prepared inputs; process the two selected sample experiments; deliver processing reports |
| `operando` | `with_ec`, `without_ec` | Analyze already-processed images; quality/ROI/inhomogeneity, selected images and CSV; optional declared EC, finite matching and combined curve |
| `portable` | `tiff`, `fits`, `generic`, `tof` | Analyze existing TIFF/FITS or generic images, or a reconstructed ToF cube; no correction or raw reduction |

Use the same `validate` then `run` commands with the table's family/variant. `validate --full` includes complete typed readiness, effective settings/origins, exact reads and planned targets. Ex-situ validation first checks the source preparation plan. After readiness, `run` atomically saves the declared source plan to `demo/proposal/reduced/analysis/lumacam_pipeline.ini` **before** shared OB/BG preparation. A failed main-config save blocks preparation. It then validates the prepared-input batch, updates that same main INI with the exact prepared OB/BG paths, reloads it and processes the samples. Validation never saves or prepares anything, and source templates remain unchanged.

An existing main INI is preserved by default: `run` exits with `CONFIG_EXISTS` before writing anything. Reopen that main to resume its settings. To run the other authorized synthetic variant, or deliberately replace the main with the recipe's declared settings, use the explicit backup choice:

```sh
python -m lumacam_pipeline.synthetic_recipes validate --root demo --family exsitu --variant first_frames
python -m lumacam_pipeline.synthetic_recipes run --root demo --family exsitu --variant first_frames --replace-main-with-backup
```

This retains the previous INI bytes in a sibling `.bak` (or numbered backup), including when the old main is unversioned. It does not silently migrate or reuse the old scientific choices. Existing result snapshots remain evidence of their own runs.

Each run writes `demo/recipe_records/<family>_<variant>.json` with actual decisions, actions, statuses and output paths. Ex-situ records include `main_config`, the replacement policy and any backup path/hash; the initial save is recorded before preparation. Processing lives inside the synthetic proposal's `reduced/analysis/`; analysis profiles live in `demo/analysis/`. Read the record's `overview_md` and `overview_pdf` paths. Reopen `main_config` or the profile settings named there, rather than creating a competing config. For example, check the saved ex-situ main without writing anything:

```sh
python -m lumacam_pipeline --config demo/proposal/reduced/analysis/lumacam_pipeline.ini process-batch --experiments exp003_sample_A exp004_sample_B --validate-only
```

Check a missing-decision negative without editing any file:

```sh
python -m lumacam_pipeline.synthetic_recipes validate --root demo --family exsitu --variant shared --omit exsitu.beam_timezone
python -m lumacam_pipeline.synthetic_recipes validate --root demo --family operando --variant with_ec --omit ec.capacity_semantics
python -m lumacam_pipeline.synthetic_recipes validate --root demo --family portable --variant fits --omit portable.fits.fits_hdu
```

Each exits 1 with its exact reason code and a precise question, and writes no config/result. The first asks which timezone interprets the naive synthetic beam log; the second asks the capacity meaning; the third asks which image HDU is intended in the ambiguous FITS input. Each required omission clears the corresponding actual core setting and executes native read-only readiness. Optional choices or declarations already established by trusted metadata may remain valid when omitted; unknown quantity/calibration is allowed for basic image-only work. Do not fill a missing scientific choice from filenames, numerical trends or the known-answer file.

Movies are off unless requested. For a time series, append `--video` to `run`. Its record reports not requested, generated, unavailable because FFmpeg is missing, or explicitly inapplicable to a single cube or processing-only ex-situ recipe. A requested unavailable movie makes delivery incomplete and the command exits 1; numerical/figure/report products and the record are retained. Keep any generated movie and its timing audit with the report; PDF links open an external file.

Finish by opening the actual representative figure and rendering PDF page 1. Check units, support warnings and readable axes/labels. Deliver supported observations, limitations and links. Do not make material/causal claims or count image frames as independent cells.

## Public CLI and Python operations

### Inspect a beam-correction log

Use the recorded `beam_log_path` in `sections.obint_correction.extra` of the run's processing metadata. A relative path starts in the folder containing that metadata. New logs store detailed per-image evidence and a table of shared provenance in gzip JSON. The same loader also reads recorded historical CSVs.

For example, after a direct processing call, use the returned path to export a spreadsheet of scalar fields on demand:

```python
from pathlib import Path
from lumacam_pipeline.beam_log import export_beam_log_scalars, load_obint_beam_log

log = Path(result["beam_log_path"])
rows = load_obint_beam_log(log)
export_beam_log_scalars(rows, log.with_name("obint_beam_log_scalars.csv"))
```

Use the detailed log for exposure windows, integrals for individual acquisition intervals, gap decisions and complete provenance. Specifying `compact_beam_log=False` on a supported direct processing call requests the additional scalar CSV alongside the detailed log. A spreadsheet alone cannot reconstruct that evidence. The detailed writer expects a `.json.gz` path. For a historical published compact log without a recorded checksum, use a new analysis name when rerunning corrections so the original log stays available.

### Review persistent camera hot pixels

Native v3 count processing automatically estimates a fixed camera mask for each
experiment and variant. A coordinate must exceed 10 × that frame's eligible
positive-pixel P95 in more than 10% of its eligible frames, with at least two
hits. A reviewed mask takes precedence when one is specified. Set
`images.camera_hot_pixel_enabled = False` to turn off both modes and retain the
saved review path and SHA-256 for future use. Automatic masking excludes fixed
coordinates before crop or merge and preserves transient bright counts.

Use the processing notebook's camera hot-pixel controls to inspect percentiles,
choose the recurrence rule, preview candidate regions, and approve the regions
to exclude. The Python API lives in `lumacam_pipeline.camera_hot_pixels`.
Supply the exact ordered per-run count images for one experiment and variant.
Confirm camera-grid alignment using the acquisition and reconstruction settings.

```python
from lumacam_pipeline.camera_hot_pixels import (
    approve_camera_mask, inspect_camera_counts, preview_camera_mask,
    render_camera_mask,
)

inspection = inspect_camera_counts(
    count_paths, experiment=experiment, variant=variant,
    alignment_confirmed=True,
)
print(inspection.rows)  # Per-frame P90/P95/P99 and coverage.

# Example settings. Choose them for the selected data.
options = dict(population="positive_only", percentile=95, multiplier=5,
               recurrence_percent=20)
candidates = preview_camera_mask(inspection, **options)
print(candidates.regions)

# Set approved_region_ids from your review of the regions.
selected = preview_camera_mask(inspection, **options, regions=approved_region_ids)
for figure in render_camera_mask(selected):
    display(figure)  # In a notebook. Inspect these exact regions before approving.

settings = approve_camera_mask(selected, approval_path)
# Discover the same experiment and variant with a new Project > Analysis name.
session.configure("images", camera_hot_pixel_enabled=True, **settings)
```

The approval file path and its SHA-256 are the processing image settings.
Validate the normal processing actions before running them. Publication keeps
the mask reason in frame support. Visualization uses those published states.
Reuse the same source selection and approval file when resuming. A different
stack or changed approval requires a new preview and a distinct result.

For a custom reviewed recurrence rule, pass `strict_recurrence=True` to require
votes strictly above the declared percentage. A 10% rule then needs 28 votes
with 270 eligible frames. Historical approvals that explicitly bind additional
per-frame coordinates retain those exclusions in their original acquisition slots.

### Correction and analysis contracts

For v3 beam-active correction, raw sample and reference paths share own-dose
normalization `f_i=D_i/D0`, with D0 the dose in a reference minute computed from the
same selected reference-image windows. Pass the same variant, reference subfolder
and `n_tpx_per_image` grouping to direct Python reference planning/loading and
sample execution. Shared preparation uses the same contract. The fixed 60 s scale
is separate from acquisition nominal/planned/inferred metadata; do not invent a
new planned duration or use free-text compatibility to bypass a dose failure.

Here, raw sample/reference inputs are uncorrected reconstructed images. V3 reads
their windows from durable JSON metadata independently of raw TPX3 payloads:
`tpx3_exposure_manifest.json` is preferred; supported `acquisition.json` or
`experiment.json` run envelopes retain their declared timing class. Raw TPX3 files
are not required for metadata-backed v3 processing. V3 has no filesystem-mtime
fallback; missing or invalid timing blocks intensity correction. Accepted
estimated windows remain estimated and the correction remains conditional on
them; see the [timing limits](glossary.md#timing-and-group-binding-limits).

For active v3 `run_operando_pipeline`, omitting `reference_beamhistory_path` with
a raw `reference_dir` uses the selected sample beam history. An explicit reference
history is retained; an explicit target must agree with that reference inventory.
The lower-level `intensity_correct_experiment` requires a validated
selected-reference/prepared `dose_normalization` basis when given a reference
array; an arbitrary ndarray cannot establish its own normalization provenance.
In v3, disabled corrections, `beam_enabled=False`, or no sample history with the
flag unset leave reference counts unnormalized even if a reference-only history
is configured. `beam_enabled=True` without a sample history blocks explicitly.

Prepared reuse requires its verified image/validity-bound structured sidecar and
recorded source/window/factor/reference evidence. Original sources may be archived;
their identities and availability limitation remain recorded. Rebuild an old or
incompatible OB/BG explicitly under a new Preparation name, and select a new
Analysis name when a previous result destination conflicts. Do not delete old
files, silently convert a prepared array, or rerun into an invalidated completion.

For v3 shared preparation, an existing recognized background cache with invalid
normalization/validity metadata or contributor inventory is an error, not an
absent cache. Stop before rebuilding into that destination; use a new Preparation
name. Cached contributor counts come from the validated successful-source list.
For beam-active batches, ordinary completed and incomplete resume checks bind
each row's effective prepared reference/BG bytes and sidecars, including row
overrides. A changed BG at the same path invalidates reuse and preserves prior
results; use a new Analysis name. Unchanged valid inputs still resume. Earlier
beam-disabled incomplete publications retain their historical inventory shape;
active consumers continue to retain inherited failed-background evidence.

Completion uses the admitted prepared OB/BG basis, corroborated against consumed
source records and published dependency hashes; it must not re-label completed
work using replacement bytes observed later. A late dependency conflict fails
completion/reuse. Keep prepared files stable for the entire operation. These
checks are not a general filesystem lock against other writers. A new Analysis
name is required for changed inputs, including beam-disabled v3 reruns: existing
publication recipes, the prospective BG/image-processing chain and available
dependency hashes are checked before correction or subtraction writes. For a
present bound sample, its `.validity.npz` companion path must agree with published
dependency records in presence and content. Enabling BG on a published no-BG
result or changing its image-processing settings requires a new Analysis name.
Upstream reruns preserve manifest-bound config/recipe files until successful
republication.

Historical partial publications without hashes
for failed sources can resume only when a read-only source check reproduces the
recorded failure code and message. This check only reads the TIFF and pixel states
and tests source-pixel validity; it does not repeat reference correction.
Unproved failures, including reference-dependent conditions, stop with
`DOSE_OUTPUT_CONFLICT`; use a new Analysis name. This does
not establish byte identity for an unrecorded failed payload. Conflicts detected
at preflight or before a row starts can abort the batch; inspect its status before
resuming with a new Analysis name.

Completed results written by the pre-exposure-normalization producer retain
unchanged batch reuse, including its unused `None` reference-beam setting. This
compatibility is matched per row against the saved recipe and completion hashes;
it does not relax declared settings or change neighboring rows. An older partial
publication can pass the guard but still fail republication because its dataset
metadata identity differs. In the verified corrupt-source case its published
images, config, recipes and manifest stay readable and unchanged, while processing
metadata/logs refresh. Use a new Analysis name for that downstream compatibility
limit; do not treat it as a successful resume.

An empty string failure reason is valid in an otherwise consistent partial BG
inventory; absent/non-string reasons remain malformed evidence.

The guards do not cover every non-recipe input: changing naive acquisition
timezone/DST interpretation can change corrected-image time tags. Use a new
Analysis name for those changes; an unchanged recipe is not proof of safety.

A v3 corrections/background rerun preserves the config snapshot and recipes
bound by an existing published manifest, including for beam-active data. Use a
new Analysis name for a changed downstream scientific recipe. Successful image
or average publication owns the updated snapshot.

Beam-disabled/legacy processing retains its previous arithmetic and pre-contract
compatibility rules. Beam-only outputs use **counts per reference-minute dose**;
explicit image thresholds/ranges are preserved and need review for that scale.

A source template is a starting point. The main processing INI remains in the proposal's analysis area; `processing/config_used.ini` is generated evidence. A visualization profile's `settings.ini` is independently editable. Do not edit all three to resume one task.

```sh
python -m lumacam_pipeline --config MAIN.ini inspect
python -m lumacam_pipeline --config MAIN.ini process --validate-only --sections project corrections background images average
python -m lumacam_pipeline --config MAIN.ini process --sections project corrections background images average
python -m lumacam_pipeline --config MAIN.ini process-batch --experiments exp003_sample_A exp004_sample_B --validate-only
```

The batch command expects the main config's declared reference/BG preparation. For shared preparation, use the tested public Python API explicitly (the synthetic `run` command uses this same API):

```python
from lumacam_pipeline.batch import prepare_shared_ob_background, run_batch
from lumacam_pipeline.config import load_config
from lumacam_pipeline.paths import resolve_config_paths

preset, values = load_config("MAIN.ini")
values = resolve_config_paths(values, "MAIN.ini", role="processing")
prepared = prepare_shared_ob_background(
    values["project"]["data_path"], "DECLARED_OB", "DECLARED_BG",
    preset=preset, config=values, prepare_background=True,
)
values["corrections"].update(reference_input_mode="prepared",
    prepared_reference_path=str(prepared.prepared_reference_path))
values["background"]["background_path"] = str(prepared.prepared_background_path)
summary = run_batch(values["project"]["data_path"], ["DECLARED_SAMPLE"],
    preset=preset, config=values, sections=("corrections", "background", "images", "average"))
```

For first-frame BG, explicitly choose `background.source_mode="first_frames"`, declare `background.n_images`, and call shared preparation with `prepare_background=False`. First N refers to the discovered selection, including genuine zeros. The verified loss-after-selection case retains the failed slot without substituting a later acquisition; it does not establish the selection when a file was already absent at discovery. Review all ready/failed/incomplete statuses and reports.

For active v3, a missing selected sample stays a failed, noncontributing slot
with a null observed payload SHA. Supported timing/dose and any planned factor
remain distinct from an applied correction. Strict publication fails; explicit
`allow_partial` can publish only the successful subset with incomplete status,
without waiving missing window evidence. A missing selected reference instead
blocks with `DOSE_REFERENCE_SOURCE_MISSING`: restore its source or explicitly
select a new reference/preparation. This differs from a present but undecodable
reference with valid byte/window evidence, and from portable reuse of an already
verified prepared artifact whose originals were subsequently archived.

An explicitly selected shared-BG slot that becomes unavailable is a sample-like
failed contributor, not a missing reference. A supported subset can form an
incomplete BG only with both `corrections.allow_partial` and
`background.allow_partial` explicitly enabled. Otherwise, a selected BG payload
lost after discovery blocks before shared preparation writes. A selected slot
lost after selection remains failed; no successful sources still blocks
preparation. Saved BG counts distinguish successful contributors from the full
selected source inventory. Every sample row using an incomplete shared BG stays
incomplete, even when all its own payloads and subtraction steps succeed; the
inherited BG failure inventory is retained.

When partial processing is explicitly enabled, v3 batch validation checks sample
shape using the first readable admitted contributor. Dry-run performs the batch
checks before reporting readiness. Partial outputs retain their exclusions.
Processing CLI exit codes are 0 for success, 1 for failure, and 3 for incomplete
processing. Inspect the batch rows and manifests before handing data to analysis.

On the active own-dose path, `CORRECTION_DTYPE_RANGE` and integer-output
`CORRECTION_DTYPE_INVALID` are whole-job failures, including with partial
permission. They cannot discard bright frames or create an empty successful
publication. In a batch, `CORRECTION_DTYPE_INVALID` during preflight aborts the
whole batch before row execution. Choose a supported floating dtype with
sufficient range in a new named result. Review the failed inventory and existing
files before another attempt. Successful publication can be reused only
with an unchanged verified execution identity; partial results retain their
incomplete status. Ordinary resume of the same unchanged batch retains a verified
partial row with its local and inherited failed-slot inventory and incomplete
status while the remaining rows continue. Each row consuming an incomplete BG
also remains incomplete. Retained rows are not retried or relabelled completed.
Restoring a failed payload to different bytes changes the execution. Unknown,
changed or strict-failed destinations remain preserved. Result directory
conflicts require a new **Analysis name**; shared preparation/work directory
conflicts require a new **Preparation name** at the
reported path. Changing only the Analysis name does not change that shared
destination. There is no automatic retry subsystem. A receipt alone does not
authorize replacing existing artifacts.

Active-v3 processing batches use a conservative **whole-batch-recipe** rule. A
config or section change that alters that effective recipe identity needs a new
**Analysis name**, even if the correction execution alone is unchanged. This
includes adding sections, changing collection/report/plot settings submitted in
the batch recipe, and changing first-N BG selection. A new batch name does not
bypass an existing Analysis identity. Existing GUI/effective-setting equivalences
and verified completed-row relocation remain supported. Conflict diagnostics
identify the experiment and result directory; execution preflight also logs
recipe errors.
Dose gates use each row's effective correction settings, including overrides.
An override does not convert or prepare shared inputs for another correction
mode; an incompatible prepared basis still blocks.

Standalone visualization/profile actions and `report` refresh use existing
processed products through their own workflows. Changing figures or refreshing a
report through those actions does not resubmit a changed processing batch or
authorize upstream processing.

A standalone report refresh preserves unchanged partial-row resume. Its receipt
excludes regenerable result-root `overview.md`, `overview.pdf`,
`report_evidence.json`, `report_delivery.json` and `report_assets/` copies.
Scientific frames, support files, manifests and config snapshots remain bound;
changing those artifacts still blocks reuse.

Analysis commands use already-processed inputs. The selected visualization INI declares `input.path`. Use either that INI or an explicit `visualize --input` command, not both:

```sh
python -m lumacam_pipeline --config PROFILE_OR_TEMPLATE.ini visualize --profile review --validate-only --sections image_measurements selection image_plot csv_export
python -m lumacam_pipeline --config PROFILE_OR_TEMPLATE.ini visualize --profile review --sections image_measurements selection image_plot csv_export
python -m lumacam_pipeline report --input RESULT_OR_PROFILE
```

`report` reads saved products; it does not rerun corrections or measurements. A processing-only report does not authorize a new analysis. If an action fails or the report is missing, retain successful numerical evidence and report the separate incomplete delivery.

To subtract an already-prepared background into a new named result, use `derive-background` only after verifying that sample and background share the quantity, units and normalization basis:

```sh
python -m lumacam_pipeline derive-background --input RESULT --background BG.tiff --output NEW_RESULT --name EXPERIMENT --product-variant signed --background-basis "DESCRIPTION_OF_VERIFIED_COMPATIBLE_BASIS"
```

Replace the basis placeholder with the actual supported declaration; do not use it to bypass missing evidence. A JSON object with `compatible=true`, matching `quantity_kind`/`unit`, and nonblank `basis` is also accepted. The CLI preserves the published source quantity and incomplete inventory. `--unit` checks compatibility; it cannot turn a ratio into thickness. Missing basis or contradictory units block before output writes.

The derived result carries forward the source pixel states, including previous camera exclusions and historical white-spot imputation. The operation performs background subtraction with masking off for this already-corrected input.

## Paths and relocation

- Processing `project.data_path` is relative to its INI. Correction/reference/BG/beam paths are relative to the resolved proposal root, unless explicitly absolute.
- Visualization input, EC, reconstructed ToF and external output paths are relative to the saved INI/profile directory, unless explicitly absolute.
- Published manifest paths and support sidecars are relative to the published result root. Copy them together.
- A foreign Windows drive or POSIX absolute root requires an explicit previewed relocation mapping. Do not reinterpret it, rename data, or substitute another reference silently. Use the package's relocation preview/apply interface; keep the backup and review resolved paths before running.

For example, a reviewed JSON mapping can be previewed and then applied explicitly:

```sh
python -m lumacam_pipeline --config COPIED.ini relocate-config --mapping reviewed_paths.json
python -m lumacam_pipeline --config COPIED.ini relocate-config --mapping reviewed_paths.json --apply
```

The public `lumacam_pipeline.paths.path_catalog()` API lists machine-readable path scopes. Keep the automatically retained config backup.

Verified relocation of completed batch rows uses each row's experiment-specific
products, including its average when selected. Incomplete batch rows are admitted
only by the unchanged ordinary resume checks, including the paths in their job
identity; relocated incomplete batch reuse is not supported by this evidence.

An incomplete BG artifact's execution identity can remain portable when its
ordered success/failure slots, available bytes, windows/doses, settings and
image/support content still match. Full paths and failure messages remain
provenance; a new storage root or diagnostic wording alone does not change that
content identity. This does not establish relocated incomplete batch resume.
Changed payloads or failed-slot membership remain conflicts, not permission to
retry a different execution.

A relative path is a storage rule, not a scientific declaration. It cannot establish calibration, source timezone, count/window identity, capacity semantics or electrode geometry.

Published source/reference/BG content identities travel with the result. A copied standalone result can be analysed while original upstream files are archived elsewhere; the report identifies unavailable originals and retains their hashes. Changed reachable bytes make the corresponding evidence stale. Keep required in-result provenance, especially generated BG and validity files, beside the published frames.

## Decision rules for agents

Metadata-derived: verify explicit offsets, exact inventory, bound exposure windows and trusted calibration/quantity metadata. Suggest-only: possible references, geometry, cadence and capacity behavior. User-required when not established: applicable timezones/DST, supported beam interval and compatible intensity-unit basis, OB/BG assignment, informed legacy count/window attestation, calibration, capacity rules, area/threshold and permission for partial publication. Approved versioned defaults remain visible settings, not an agent invention.

A legacy attestation requires actual reduction-history evidence that the selected TIFF contains the stated included/excluded records. If unavailable, ask for that evidence and offer actions not requiring the correction. Beam sampling cadence alone does not establish compatible intensity units or authorize a rescaling.

Inspect the correction message and saved `timing_summary` alongside per-frame
windows. Estimated, run-envelope, unknown or mixed timing makes the result
conditional on those recorded windows. For legacy multi-TIFF inputs, confirm the
configured grouping and short final group against reduction history; attestation
does not independently verify their positional assignment. See the
[timing and group-binding limits](glossary.md#timing-and-group-binding-limits) for
the hypothetical overhead and reference-weight sensitivity examples.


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

For a reference foil that covers part of the sample, use the [Partial reference coverage guide](ob-coverage.md). Report the area supported by measured reference pixels and identify any exploratory extension.
