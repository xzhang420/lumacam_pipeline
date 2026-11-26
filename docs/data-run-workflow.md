# Run processing, analysis/visualization, or both

This is the portable operating workflow for humans and AI agents using the
existing pipeline. It works without a private skill, previous chat or particular
AI provider. The optional `lumacam-data-run` skill selects this workflow from
ordinary NCI/LumaCam requests and can assign different models to different tasks.
It is an agent procedure, not an installed background watcher.

## Choose the requested scope

| Mode | Start from | Deliver |
| --- | --- | --- |
| Processing only | Reconstructed TIFF/FITS images and applicable references/metadata | Selected corrections, merge/average products and a processing/QC report |
| Analysis & visualization only | Existing processed images or a published result | Requested measurements, figures, CSVs, optional videos and an interpretive report |
| Both | Reconstructed images | Verified processing products, followed by analysis of those exact products |

Examples: “Process exp002 only”; “Plot the existing processed exp002 images and
export thickness CSVs”; “Process and analyse these five experiments”. State the
inferred mode and selected actions. Ask only if the request or intended inputs are
genuinely ambiguous. A question about usage does not authorize running data.

Select sections within each mode. Image figures/videos need not include thickness
or EC. Ex-situ data need not include electrochemistry. Missing optional sources
do not block unrelated ready actions, but an enabled beam/EC-dependent action
cannot silently drop its dependency. Analysis-only requests do not authorize
corrections or reduction. Raw TPX3 reduction belongs to measurement-control tools.

## Inspect, establish a recipe, execute

1. **Locate and inspect.** Read the local `AGENTS.md`, main INI and relevant
   analysis profile before changing settings. Verify mounted paths, experiment
   selection, variant and actual input inventory. Exclude acquisition preview
   sums such as `sumAllRuns`. Confirm reduction completion for quantitative
   processing; do not treat files still being acquired/reduced as a closed dataset.
   Support historical layouts through discovery/configuration rather than moving
   data. Do not create `layout.json`.
2. **Resolve applicable decisions.** Reuse documented choices and trusted
   metadata. Bundle missing choices into a concise question with their effect.
   OB/BG assignments, naive timestamp timezones, supported beam intervals,
   calibration, geometry, EC polarity/capacity meaning and analysis thresholds
   must have an established basis. Do not infer them from a plausible plot.
   Unknown physical calibration is acceptable for appropriately labelled basic
   image work, not for a quantitative thickness claim.
3. **Validate selected actions.** Follow the [runbook](runbook.md), starting with
   doctor, the action/settings catalog, inspection and action-specific
   `--validate-only`. Inspection alone is not readiness. Validation must be
   read-only. Review planned reads/writes and saved settings before execution.
   Record global doctor findings; only findings applicable to selected actions
   block execution.
4. **Pilot when needed.** For a new correction recipe, process one representative
   experiment and inspect actual corrected images, reference/BG compatibility,
   beam coverage, pixel support and warnings before scaling up. Existing valid
   pilot evidence can be reused. Different exposure/reference/variant groups need
   their own checks. Routine single actions do not need a separate pilot ritual.
5. **Execute and verify.** Run the requested sections through public APIs/CLI or
   notebooks. Keep one writer per config/profile/result. A shared config must not
   be mutated concurrently by workers. Check the requested-versus-produced
   inventory, actual exits, numerical support and excluded/failed records.
   A partial output is not complete success. In both mode, pass the exact verified
   processing result to analysis, retaining its manifest identity.
6. **Interpret and deliver.** For scientific interpretation, follow the
   [Gemini literature research step](#gemini-literature-research-for-scientific-interpretation)
   before writing conclusions. Use the applicable report rules below. Routine
   execution continues through validation and reporting within the approved
   scope; no extra approval is required for each experiment. Ask for genuinely
   missing scientific choices or a material change of method. Verification does
   not establish a physical mechanism or human scientific acceptance.

Running existing recipes is distinct from developing new algorithms. If a
substantial pipeline repair or new scientific method is necessary, report the
bounded issue and arrange a development task. The optional
`workflow-multi-agent` skill (formerly Workflow 1) provides that more formal
planning/implementation/independent-review process when requested.

## Reuse and record

Use the established proposal layout; no new `experiments/` layer is needed:

- Main editable processing settings: `analysis/lumacam_pipeline.ini`.
- Experiment/variant result: `analysis/<experiment>/<variant>/`; generated
  `processing/config_used.ini` remains a reproducibility snapshot.
- Analysis settings/results: the result's `visualization/<profile>/`.
- Cross-experiment run records: `analysis/jobs/<run-id>/`.
- Shared scientific notes: `analysis/notes/`.

Here `analysis/` means the proposal's existing analysis area, usually
`reduced/analysis/`. Proposal-specific scripts, logs and notes belong there, not
in the software checkout or proposal `documentation/`.

Keep a concise run record with mode, requested experiments/actions, input and
settings identities, software version and relevant local modifications, decisions
and their source, actual commands/exits, output paths, warnings, failed/excluded
items, verified model participants and the next action. Existing pipeline records
should be linked rather than copied into another competing settings file.
Use paths relative to the proposal where practical and explicit relocation
mappings on another device; never silently substitute a reference or drive.

On resume, compare inputs, settings and software before reusing outputs. A file
existing is not proof it belongs to this recipe. Preserve historical results;
use a named processing alternative or analysis profile for deliberate changes
unless replacement is explicitly authorized. Keep inventories, masks and
provenance alongside published images when sharing them with collaborators.

### Verify the processing-to-analysis handoff

Save the `doctor --json` field `pipeline_source` in the job record. It identifies
the imported package path, Python source fingerprint, and Git revision and local
changes when available. For older packages record the equivalent information and
use the same interpreter and source checkout for validation and execution.

For a combined run, match each requested experiment and variant to its batch row
and exact published manifest, and reopen it through the manifest loader to check
its bound files. Check the manifest status and selected, successful and failed
source inventories, including inherited reference and background omissions. Record
the dataset ID, exclusions and output path. Advance only the results whose verified
scope is authorized. For a complete handoff, pass the processing receipt's path
and SHA-256 to `visualize --input PATH --require-complete-manifest SHA256` in
both validation and execution. Earlier packages require a manual identity check.
A partial-publication setting permits writing a subset;
analysis of that subset needs authorization covering the omitted inputs. Carry
the omissions and their scientific effect into the analysis report. Pending rows,
missing manifests or changed identities leave the affected result unverified.
Current processing commands return exit 3 for partial output; older versions may
return 0. Always inspect the inventories in either case.

## Gemini literature research for scientific interpretation

After checking the measurements, support masks and figures, use **Gemini Deep
Research by default** when the user asks what a result means, how cells differ
scientifically, or how a finding compares with published work. Perform the search
before drafting conclusions. Processing/QC, numerical exports, plots and videos
alone skip this step. Respect an explicit opt-out. Astra may also skip a new
search if a verified comparison already answers the question or if literature
cannot resolve it. Record the reason. An explicit request for a literature
comparison still needs an answer or a documented access or evidence gap.

1. Use the signed-in Gemini subscription app, select **Deep Research**, submit a
   public question about the method and phenomenon, and retrieve the finished
   report and primary-source links. Ask for contrary findings and alternative
   explanations as well as comparable results. Keep proposal identifiers, images,
   unpublished values and distinctive private details local. Reuse authorization
   for the public question and included quota. If answering would require sharing
   private material or spending extra credits, obtain scope for that first.
   The billed API requires separate authorization. If Deep Research is unavailable,
   record the gap and finish the supported local interpretation.
2. Astra opens the original papers and checks the cited figure, table or methods
   section. For each comparison, match the observable, units, calibration and
   uncertainty. Check sample chemistry, imaging geometry and resolution, and
   cycling state or exposure where relevant. Compare magnitudes only when their
   scales and conditions are compatible. Otherwise explain whether a qualitative
   comparison is justified. Keep contrary results and evidence gaps visible.
3. In the proposal's `analysis/jobs/<run-id>/`, record the question, route,
   outcome, report reference and verified DOI or publisher URL with the exact
   figure, table or section. Reuse the research on resume when it still addresses
   the question. Recheck the comparison against the current local evidence.
4. In the report's `interpretation.json` (schema version 2), preserve existing
   authored entries. For a supported comparison, use a `summary` entry with a
   `heading`, the measured `observation`, the bounded `conclusion` with a short
   paper citation and DOI or stable URL, and `evidence_ids` for the current local
   table or figure. Distinguish the observed result, the published finding and
   what the comparison supports. Label a proposed mechanism as a hypothesis.
   Refresh with `python -m lumacam_pipeline report --input RESULT_OR_PROFILE`
   (use `--output` for a combined report). Check the comparison and citation in
   both `overview.md` and `overview.pdf`. If no comparable paper was verified,
   state that limit and base conclusions on the measured evidence.

## Reports people can read and agents can resume

Create the pipeline's actual `overview.md` and `overview.pdf` beside the relevant
results; link them from the cross-experiment run record. For a proposal comparison,
keep the combined report in its established analysis reporting location and
reference individual results. Extend an existing proposal-wide report when asked.
For a narrow export-only request, updating an existing report or linking the
requested exports from the run record is sufficient unless new reports were asked for.

- **Processing:** show corrections used, representative corrected frames/average,
  input/output counts, useful QC, beam coverage and meaningful warnings. Describe
  failed or incomplete products plainly.
- **Analysis:** lead with a few supported observations/conclusions and real plots.
  State units, calibration, valid/imputed support and timing limitations. Compare
  cells only on compatible quantities/ROIs/time or electrochemical states;
  distinguish repeated frames from independent cells. Report inhomogeneity
  measures when requested and show their spatial context.
- **Presentation:** favor concise, readable figures. If EC is selected, avoid
  duplicating a thickness-only curve already shown in a combined figure. For
  image panels, prefer documented OCV and half-cycle endpoints when available;
  otherwise label the time/index selection honestly. A shared scale bar on the
  first panel requires common geometry; label any exceptions.
- **Exports:** link requested native/comparison CSVs and actual videos. State
  playback timing and missing-data gaps. PDFs contain stills and links to movies;
  keep movie files and `report_assets/` with the shared report. Missing FFmpeg
  leaves video incomplete while useful numerical/figure outputs can remain.

Inspect rendered representative figures and PDF pages containing conclusions,
not just file existence. Check axes, legends, units, color scales, ROI placement,
clipping and agreement with saved numerical tables. Report observations separately
from hypotheses; contrast alone does not identify material or establish cause.
Finish in chat with findings, important limitations and working result links.

## Optional model orchestration

These are configurable defaults, not required dependencies of the pipeline:

| Task | Codex model family | Requested reasoning effort |
| --- | --- | --- |
| Plan scientific choices and interpret results | Astra | High |
| Execute recipes and check numerical outputs | Sol | High |
| Inspect rendered images, figures and PDFs | Terra | High |
| Resolve difficult scientific interpretation | Astra | Extra High when warranted |

Before assigning work, resolve the newest version **within each needed family**
that the current client advertises at the requested effort. Compare numeric
version components. Honor an explicit user choice. Check the native picker or
the configured CLI catalog (`codex debug models`). When the multi-agent skill
is installed, its `scripts/orchestrate.py models` command performs this lookup.
Use the entry matching the role and effort (Terra High is in its higher table).
If a named role or the parent chat is pinned to an older version, select the
resolved model explicitly in a fresh context when supported. Distinguish the
requested model from runtime-confirmed identity. If no match can launch, disclose
the limitation and honor any exact-model requirement.

For an authorized external plan or change review, request Claude Code's rolling
`opus` alias at the selected review effort (High or Max). For an authorized
Gemini subscription question, select Neon High for a focused counterexample or
Carbon High for a difficult methodological question. Query `agy models` before a
new handoff and choose the numerically newest listed High ID in that family.
With the multi-agent skill installed, `scripts/orchestrate.py adviser-model
--model neon` (or `carbon`) performs this lookup without sending a packet.
Honor an exact user pin and record the selector, requested ID or alias, and
serving ID when reported in the run record. Reuse completed handoffs on resume.
If a family is unavailable, record the gap. A new family, effort, billing route
or broader sharing scope requires a separate decision. Routine data runs use
native Codex roles. External consultation requires authorization covering the
provider and packet, with included quota and credit fallback disabled for Gemini.
The separately billed Deep Research API retains its explicit service ID.

Use only needed roles. The coordinator can do a small task directly. With native
delegation, assign exact inputs, decisions, expected outputs and file ownership;
give read-only review work to a separate context. Never let two agents write the
same result or main settings. Record actual model/effort when exposed by the
runtime, distinguishing requested settings from unverified ones. Text instructions
do not switch an active model. If a device has fewer models or no subagent support,
disclose and use its available agent unless the user explicitly required a model.

This workflow does not require a separate Claude review or another paid service.
Provider/data-sharing authorization for a previous synthetic source review does
not authorize sending real measurements to a new provider. Follow the user's
chosen execution environment and existing authorization.
