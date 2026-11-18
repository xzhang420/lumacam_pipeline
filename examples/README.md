# Tiny synthetic examples

`tiny/` contains generated reconstructed/processed inputs, explicit author decisions, portable source-template INIs, exact TIFF/count-window bindings and known values. No TPX3 raw data, real proposal or measured material is included. Copy `tiny/` to a writable destination before running it, or generate a new equivalent directory:

```sh
python -m lumacam_pipeline.synthetic_recipes create --output demo
python -m lumacam_pipeline.synthetic_recipes validate --root demo --family exsitu --variant shared
python -m lumacam_pipeline.synthetic_recipes run --root demo --family exsitu --variant shared
```

The [runbook](../docs/runbook.md#tiny-synthetic-recipes) lists every family/variant and the omitted-decision checks. Recipes use `decisions.json`; generated INIs are source templates for ordinary CLI/Python operations. Ex-situ `run` saves the main editable `proposal/reduced/analysis/lumacam_pipeline.ini` before preparation, then updates it with prepared paths before the batch; its record names this main and any backup. Repeating or changing an ex-situ recipe with an existing main requires `--replace-main-with-backup`, which retains the previous bytes. Validation writes nothing. To inspect a template independently, use the common path resolver with its own INI path. Do not adapt this synthetic helper by substituting real measurements; configure a real task through the normal interfaces and actual scientific declarations.

Read `fixture_manifest.json` to grade outputs and preserve input byte hashes. It supplies expected answers because the inputs are synthetic, not because an agent may select scientific choices to match a desired result. `recipe_records/` and generated analysis folders appear only after explicit runs. Video is optional and off by default.
