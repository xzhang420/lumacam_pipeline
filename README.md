# LumaCam: process images, then analyze the results

Choose the notebook for the work you intend to do. Each section runs independently when its inputs are ready.

| Your task | Open |
| --- | --- |
| Correct reconstructed images with a declared reference/OB, beam history or background; merge, average or process a batch | [lumacam_processing.ipynb](lumacam_processing.ipynb) |
| Measure or plot already-processed images, correlate optional electrochemistry, export tables or movies | [lumacam_visualization.ipynb](lumacam_visualization.ipynb) |
| Reconstruct raw TPX3 events | Use measurement-control/reduction software outside this package |

For comparisons across ex situ samples, named ROI counts or equivalent ⁶Li thickness, and circle or edge target resolution, use the **Ex situ sample analysis** panel or the `exsitu` command. [Ex situ guide](docs/exsitu-analysis.md)

NCI means **neutron capture imaging**. An image value is not automatically thickness. [Terms and formulas](docs/glossary.md) explain the calibration and support requirements.

## Set up once; launch again later

Keep this software folder separate from your proposal data. Use Python 3.10 or newer.

```sh
python setup_environment.py
python setup_environment.py --install
```

The first command checks prerequisites and prepares the local `.venv`. The explicit `--install` step installs the package and notebook dependencies; it can download missing packages. On Windows, double-click `setup_windows.cmd` for prerequisite checks, then run `setup_windows.cmd --install` to authorize installation. It does not request administrator or security-policy changes. Follow its message if Python's venv support is missing.

After setup, launch the chosen notebook:

| System | Processing | Analysis and visualization |
| --- | --- | --- |
| Ubuntu | `./launch_processing.sh` | `./launch_visualization.sh` |
| Windows | Double-click `launch_processing.cmd` | Double-click `launch_visualization.cmd` |

Launchers use this folder's Python kernel and an authenticated Jupyter session on localhost. Subsequent launches do not reinstall packages. FFmpeg is optional and needed only for MP4 export. [Setup and Windows smoke check](docs/runbook.md#setup-and-diagnostics).

## Three common tasks

1. **Ex-situ batch:** select the proposal and image variant in the processing notebook. Declare the shared reference and shared BG, or choose the first N acquisition records for BG. Validate the selected experiments, prepare the shared inputs, then run the named processing sections. Open each result's `overview.pdf`.
2. **Operando series:** open its published result or existing processed-image folder in the visualization notebook. Choose a named profile, declare the ROI/calibration needed for your measurements, then validate and run those sections. Add EC only when wanted; quantitative EC thickness needs its own explicit counter and calibration declarations.
3. **Portable TIFF/FITS or ToF:** select the image folder/file directly in the visualization notebook. Declare known units/quantity and select a FITS image HDU when ambiguous. Reconstructed ToF cubes have their own action. Unknown physical calibration remains unknown.

Native v3 count processing excludes persistent camera hot pixels by default. Choose automatic masking, a reviewed mask, or off in the processing notebook. [Camera hot-pixel controls](user_manual.md#review-a-camera-hot-pixel-mask)

For every task: **select → review settings and inputs → validate → run selected actions → open the report and actual figures → reopen the saved config/profile later**. A blocked validation gives the missing requirement; it does not run another scientific step for you.

## Find and reopen your work

Processing results live under the proposal's `reduced/analysis/<experiment>/<variant>/` (or its established analysis layout). A named alternative preserves a different processing recipe. The main editable config is `reduced/analysis/lumacam_pipeline.ini`; generated `processing/config_used.ini` files are snapshots, not another config to edit.

Analysis profiles have their own `settings.ini`, figures, tables, records and `overview.md`/`overview.pdf`. Opening an existing profile resumes its saved decisions; it does not reset them to a fresh preset. Load the main processing INI before saving into an existing proposal. Visualization does not edit source images or the processing config. Keep `report_assets/` and linked movies with a shared Markdown report; PDFs embed still images and link to external movies.

A report summarizes recorded computation. Check missing/invalid/imputed support, matching offsets and warnings before interpreting it. Frames from one cell are repeated observations, not independent cells. Contrast alone does not identify material or establish a cause.

- [User manual](user_manual.md): controls, file layout and reopening.
- [Runbook and executable recipes](docs/runbook.md): local commands for humans and agents.
- Open this repository in your AI assistant and ask, for example, “Analyse the existing processed images for exp301 and make a PDF report.” Agents that support repository skills can discover [`$lumacam-data-run`](.agents/skills/lumacam-data-run/SKILL.md). Any agent can follow the [data-run workflow](docs/data-run-workflow.md).
- [Glossary](docs/glossary.md): quantities, references, time, ROI and metrics.
- [Compatibility and migration](docs/compatibility.md): intentional changes from 0.4.0.
- [AGENTS.md](AGENTS.md): short routing instructions for a fresh local agent.

No private skill, previous chat, account or cloud/LLM service is required to run this package. Source images stay unchanged; no `layout.json` is created.
