# Compatibility with 0.4.0

Native v3 count processing defaults to a persistent detector-coordinate mask.
Historical white-spot settings and pixel-state provenance remain readable. The
per-frame white-spot replacement filter is retired. For new processing with an
older configuration, remove `images.white_spot_enabled` or set it to `False`.
Set `images.camera_hot_pixel_enabled = False` to explicitly turn off both
automatic and reviewed camera hot-pixel masking. Use a new analysis name for
the changed processing recipe and keep prior publications and their snapshots.

Background-cache/resume repairs preserve unchanged valid reuse. Beam-active
completion checks also compare each experiment's effective prepared-input bytes
and sidecars, so replacing a per-experiment BG at an unchanged path cannot retain
an obsolete completion. Invalid evidence in a recognized v3 shared BG cache
blocks preparation instead of triggering an in-place rebuild. Earlier incomplete
beam-disabled publications retain their historical inventory shape when reuse
can be proved; active inherited-background failures retain their detailed provenance.

Active completion records keep the admitted prepared-input basis and check consumed
dependencies before completion and reuse, including older potentially misbound
sentinels. For published beam-disabled v3 results, checks of the prospective
processing chain and available dependencies precede correction/background writes.
This includes enabling BG on a previously published no-BG chain and changing
published image-processing settings. The guard also compares source `.validity.npz`
presence/content with published dependencies for present bound samples. Upstream
reruns preserve manifest-bound config/recipe evidence until successful republication.
This adds write protection without changing historical dataset identities,
incomplete status or numerical arithmetic.
Absent archived upstream inputs remain distinct from present inputs with changed
bytes. Valid partial-cache failure reasons may be empty strings; a missing or
non-string reason and inconsistent contributor inventory still block. Keep inputs
stable while processing; these checks do not lock files against external writers.

Historical partial results may lack hashes for failed sources. A read-only source
check must then reproduce the recorded failure code and message. It checks TIFF
decoding, pixel-state reading and source-pixel validity, not reference correction;
reference-dependent or otherwise unproved failures stop with `DOSE_OUTPUT_CONFLICT`
and require a new
Analysis name. This does not prove an unrecorded failed payload is byte-identical.

Completed pre-exposure-normalization results have a narrow per-row compatibility
path for their unused `None` reference-beam setting, requiring matching historical
recipe/completion hashes. Other settings, current-format rows and active rows
keep their normal identity checks. A tested older corrupt-source partial result
passes the guard but fails current republication on dataset metadata identity:
published images/config/recipes/manifest remain readable and unchanged, but
processing metadata/logs can refresh. This is an observed downstream cross-version
limit; use a new Analysis name. It is not established as unchanged partial reuse.

Changing non-recipe settings such as naive acquisition timezone/DST interpretation
can still change corrected-image time tags before a later conflict. Use a new
Analysis name; the guards are not a complete transaction over all input settings.

The snapshot-preservation repair applies to beam-disabled v3 publications.
Beam-active corrections-only reruns with changed image settings can still replace
a manifest-bound config snapshot and make an existing result unreadable. A batch
over a standalone publication without a matching completion record is also exposed.
Use a new Analysis name for such changes; this pre-existing active-path limitation
is outside the background/inactive-rerun repair scope.

V3 beam-active normalization now uses the versioned `own-dose-reference-minute-v1`
contract: each sample/reference uses its own integrated beam dose on one selected
reference-minute scale. Old prepared OB/BG files require explicit rebuilding under
a new Preparation name; neither a config dictionary nor compatibility text can
establish the new numerical transform. New-contract prepared inputs cannot be used
by legacy or beam-disabled correction. Existing standalone historical outputs stay
readable. Only beam-active v3 cache/completion identities change; old/conflicting
scientific result destinations require a new Analysis name and are preserved.
An unchanged verified completed job can resume. An unchanged verified partial
batch publication can be reused with its incomplete status and local/inherited
failed slots preserved while the remaining rows continue. Every row consuming an
incomplete shared BG stays incomplete, including after successful continuation.
Strict-failed or unknown destinations are not adopted by stamping a new receipt;
result conflicts require a new Analysis name and shared preparation work conflicts
require a new Preparation name at the reported path.

Active-v3 processing batches retain the whole-recipe rule: any config or section
change that alters the effective batch recipe identity requires a **new Analysis
name**, even if correction arithmetic alone is unchanged. This includes adding
sections, changing batch collection/report/plot settings or first-N BG selection.
A different batch name cannot bypass the existing Analysis identity. Existing
GUI/effective-setting equivalences and verified completed-row relocation remain
supported. Incomplete rows require the unchanged ordinary resume identity;
portable incomplete-BG content identity does not establish relocated incomplete
batch reuse. Dose gates use each row's effective correction settings, including
overrides, while incompatible prepared bases still block.
Separate visualization/profile and report-refresh operations use saved products
through their own workflows; they do not submit a changed processing batch.
Standalone report refresh preserves unchanged partial-row reuse. Its receipt
excludes only regenerable root `overview.md`, `overview.pdf`,
`report_evidence.json`, `report_delivery.json` and `report_assets/` copies;
scientific frames, support, manifests and config snapshots remain bound.

For an old common nominal target N seconds, prepared OB and beam-only values change
by 60/N; reference ratios and compatible corrected-background results retain their
values up to rounding. Review absolute thresholds without silently rescaling them.
Legacy arithmetic intentionally remains reproducible. Candidates for a separate
read-only historical audit include legacy runs with different sample/reference
nominals and v3 beam-active outputs that used compatibility text. These conditions
identify candidates, not proof that every historical output is wrong. This repair
does not audit or rerun proposals.

For active v3 direct correction, an omitted raw-reference beam history defaults
to the selected sample history; an explicit reference history is retained. In
v3, a reference-only history does not activate beam correction: without active
sample beam correction the reference remains unnormalized. Legacy reference-beam
arithmetic retains its established behavior.

New entry points use explicit versioned policies. An unversioned INI enters a read-only migration preview; absent fields do not silently become new scientific choices. Preserve the original config and prior outputs. Review required decisions, then apply migration explicitly with backup. A changed processing recipe needs a named alternative; a changed analysis recipe needs an appropriate profile.

```sh
python -m lumacam_pipeline --config OLD.ini migrate-config
python -m lumacam_pipeline --config OLD.ini migrate-config --decisions reviewed_decisions.json --apply
```

The first command writes nothing. Review its effective values/origins and unresolved declarations. The decisions file contains reviewed section settings, not guesses. Explicit old values remain reproducible unless they invoke a corrected defect or lack a required declaration.

Migration writes the v3 scientific-policy marker for every entry point, including direct Python shared preparation. For a legacy profile that used electrochemical thickness, explicitly choose potential/current only (`capacity_semantics=disabled`) or supply quantitative capacity declarations. The notebook's migration preview includes that choice. String settings such as profile `2026` and ratio unit `1` retain their types when saved and reopened.

| Case | Revised behavior |
| --- | --- |
| Timed median `[0,0,9]` | 0, using the same reducer as untimed images; mean remains 3 |
| All-missing/partial temporal sum | Missing, with observed contributor counts; no exposure renormalization |
| A / Ah EC columns | Numeric conversion to mA / mAh before thresholds or capacity calculations |
| Conflicting calibration metadata | Explicit calibrated-thickness flags with non-micrometre units or explicit non-thickness quantity are rejected; no automatic unit conversion or generic/ToF promotion |
| Invalid beam/reference | Missing with reason/state, never a fabricated zero |
| Stale TIFFs or unreadable selected sources | Exact run inventory; strict publication fails; explicitly allowed partial output stays incomplete |
| Missing sample payload (active v3) | Failed noncontributing slot with null observed SHA and any supported planned factor; explicit partial permission can publish the successful subset |
| Missing selected reference payload (active v3) | Explicit block before scientific writes; partial permission cannot establish its observed identity or silently change the selected scale |
| Selected shared-BG payload lost after discovery | Blocks before shared-preparation writes unless both correction and BG partial permissions are enabled; successful and selected counts remain distinct |
| Incomplete shared BG | Its failed inventory propagates; each consuming row remains incomplete, including on unchanged ordinary resume |
| Unreadable first batch source | Shape validation can still block with partial permission; this limitation is unchanged |
| Floating output dtype (active own-dose) | `CORRECTION_DTYPE_RANGE` and integer-output `CORRECTION_DTYPE_INVALID` fail the job even with partial permission; no selective or empty successful publication |
| Invalid correction dtype in batch preflight | `CORRECTION_DTYPE_INVALID` aborts the whole batch before row execution |
| Naive timestamps / DST | Applicable source timezone and explicit ambiguous offset/fold required; host clock zone is not used |
| Beam gaps | Declared maximum supported interval required; legacy hold must be explicitly selected |
| Equal beam timestamps (v3) | Arithmetic mean of all original finite nonnegative rows, including repeated identical rows within mixed groups; one operation-level summary, with policy/counts/multiplicities and source hashes in beam provenance |
| Capacity heuristics | Quantitative EC thickness requires declared semantics, boundaries, resets, anchor, polarity/deadband and conversion basis; potential/current can remain available |
| New quantitative BG | Signed values retained; explicit historical clipping remains recorded |
| Zero image | Warning with valid zero statistics; explicit `legacy_zero_invalid` remains available |
| EC match tolerance | Finite 30 s new default; old unlimited/blank matching needs an explicit finite choice |
| Temporal thickness/ratio/generic sum | Rejected; temporal sum is defined only for declared count-like quantities |
| Merged timestamp | Exposure centroid when real windows exist; trusted point times retain their semantics; unsupported new timing stays explicitly index-only or declared legacy |
| Count-window identity | Exact TIFF-generation binding or informed legacy attestation; no dose-only exclusion of counts still present in the image |
| Exposure/dose basis | V3 beam-active uses each image's own integrated dose on one reference-minute scale; nominal equality remains applicable to legacy/beam-disabled correction |
| Timing evidence (active v3) | Per-frame provenance plus aggregate timing summary and visible estimated/envelope/unknown/mixed notice; no new timing rejection policy |
| Metadata-backed v3 timing | Valid durable JSON windows need no raw TPX3 payloads; no filesystem-mtime fallback; missing/invalid timing blocks intensity correction |
| Config discovery/save | Read-only checks, protected existing settings, atomic authorized replacement with backup |
| GUI roundtrip | Existing profiles resume saved ROI, EC and output decisions; untouched per-output settings and independent measurement/pattern thresholds retain their distinct values |
| Missing NumPy / FFmpeg | Standard-library doctor still explains dependencies; unavailable movies are recorded, other ready actions run, and requested delivery remains incomplete |
| Reports and interpretations | Relevant changed evidence is flagged or withheld; critical warnings remain visible |
| Derived background variants | CLI requires an explicit compatible background basis; source quantity, units, failed-source inventory and incomplete status are retained |
| Pattern geometry spellings | Canonical `centre_radius_fraction` / `edge_start_fraction` and compatibility `inner_fraction` / `outer_fraction` select the same existing metric; conflicts block |
| Signal-floor spelling | `noise_floor` aliases `min_mean_signal`; both control the declared CV eligibility floor |
| Measurement mask | Explicit 2D boolean inclusion array, shape checked; ambiguous path/string/numeric formats fail with a precise requirement |
| Quality inclusion policies | Explicit quality values override measurement imputed/zero policy; unset values inherit it |

Legacy direct Python APIs retain explicitly labelled compatibility paths where intentional. That does not waive new entry-point declarations or make historical ambiguous provenance independently verified. Legacy positive-rectified plating metrics keep separate names/family labels from signed primary metrics.

The legacy-policy beam loader is unchanged: overlapping folder timestamps keep the value from the later filename and issue its existing overlap warning; single-file duplicate rows retain historical behavior. V3 instead combines original rows before averaging, so uneven file lengths never become means of file means. Beam timestamps preserve supported nanoseconds, including fractional Unix and ISO input; nonzero sub-nanosecond precision is rejected rather than truncated. Equal values alone do not trigger the averaging notice. A new processing operation warns again, including under Python's default warning filter.

Portable handover schema 2 adds relative validity/count sidecars, quantity, full windows, source groups and dependency hashes. Schema 1 is readable, but missing metadata remains unknown. Do not edit hashes, fill NaNs with zeros, relabel old files or change expected answers to make a prior result appear valid.

New handovers retain normalization identity and used reconstructed source/reference/BG hashes. Inputs inside the proposal use result-relative paths; external inputs remain explicit. Copying the whole proposal preserves those relationships. A standalone copied result remains readable when original upstream inputs are unavailable, retaining their hashes with an archive notice. Available inputs with changed bytes make bound evidence stale. Required in-result provenance, including a generated first-frame `processing/background.tiff`, must remain intact. A naive string in a legacy manifest requires an explicit timezone/fold; aware UTC and missing timestamps retain their established meanings.

Validation evidence distinguishes deterministic computation, rendered delivery, native platform execution, independent review and human scientific acceptance. Linux script/path tests do not establish native Windows installation or GUI success. No real proposal is rerun by the bundled synthetic tests.
