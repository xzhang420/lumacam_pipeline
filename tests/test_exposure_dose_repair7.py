"""Bounded companion and historical-failure controls for the last repair."""
from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import tifffile

from lumacam_pipeline.batch import run_batch
from lumacam_pipeline.config import load_config
from lumacam_pipeline.handover import MANIFEST, load_processed_images
from lumacam_pipeline.presets import create_session
from lumacam_pipeline.result_layout import snapshot_path
from lumacam_pipeline.section import SectionState
from lumacam_pipeline.sections.corrections import _recorded_sample_failure_persists
from lumacam_pipeline.time_contract import ContractError
from test_background_cache_resume import setup, science
from test_exposure_dose_repair5 import metadata_clock, rerun_snapshot
from test_exposure_dose_repair6 import append_sample_run
from test_exposure_dose_normalization import fixture
from test_exposure_dose_repair3 import add_experiment


def record(name, **payload):
    destination = os.environ.get('LUMACAM_REPAIR7_EVIDENCE')
    if destination:
        target = Path(destination); target.mkdir(parents=True, exist_ok=True)
        (target/(name+'.json')).write_text(json.dumps(payload, indent=2, sort_keys=True)+'\n')


def write_states(path, invalid=(0, 0)):
    valid = np.ones((6, 6), bool)
    valid[invalid] = False
    np.savez_compressed(str(path)+'.validity.npz', valid=valid,
        imputed=np.zeros_like(valid), masked_out=np.zeros_like(valid))


def published_with_states(root, present):
    proposal, layout, sample, _, _, config, _ = setup(root, active=False)
    source = layout/'final'/sample/'3to1000'/(sample+'_00000_sumImage_3to1000.tiff')
    config['background']['enabled'] = False
    if present: write_states(source)
    with metadata_clock(5):
        first = run_batch(proposal, [sample], preset='exsitu', config=config,
            sections=['project', 'corrections', 'images'], batch_name='sidecars')
    if first.results[0].status != 'completed': raise AssertionError(first.results[0].message)
    return proposal, sample, source, first.results[0].results_dir, config


class CompanionAndFailureTests(unittest.TestCase):
    def test_historical_none_row_does_not_change_current_row_or_explicit_decisions(self):
        with tempfile.TemporaryDirectory() as temp:
            proposal, layout, sample, _, config = fixture(Path(temp), refs=(8., 8.), ref_durations=(2., 2.))
            other, _ = add_experiment(Path(temp), layout, 'exp004_current', (4.,))
            config['corrections']['beam_enabled'] = False
            original_config = deepcopy(config)
            historical = deepcopy(config)
            historical['corrections']['reference_beam_integral_per_minute'] = None
            args = dict(preset='exsitu', sections=['project', 'corrections', 'images'], batch_name='mixed')
            old = run_batch(proposal, [sample], config=historical, **args).results[0]
            new = run_batch(proposal, [other], config=config, **args).results[0]
            self.assertEqual([old.status, new.status], ['completed', 'completed'])
            old_record = json.loads((old.results_dir/'processing/batch_mixed.json').read_text())
            new_record = json.loads((new.results_dir/'processing/batch_mixed.json').read_text())
            self.assertNotEqual(old_record['recipe_hash'], new_record['recipe_hash'])
            before = {sample:science(old.results_dir), other:science(new.results_dir)}
            resumed = run_batch(proposal, [sample, other], config=config, **args)
            self.assertEqual([row.status for row in resumed.results], ['skipped', 'skipped'])
            self.assertEqual([row.recipe_hash for row in resumed.results],
                [old_record['recipe_hash'], new_record['recipe_hash']])
            self.assertEqual(config, original_config)
            self.assertEqual(before, {row.experiment:science(row.results_dir) for row in resumed.results})
            errors = []
            for section, key, value in (('corrections', 'reference_beam_integral_per_minute', 120.),
                    ('images', 'spatial_pixel_merge', 2)):
                changed = deepcopy(config); changed.setdefault(section, {})[key] = value
                with self.assertRaisesRegex(ContractError, 'DOSE_OUTPUT_CONFLICT') as caught:
                    run_batch(proposal, [sample], config=changed, **args)
                errors.append(str(caught.exception))
                self.assertEqual(before[sample], science(old.results_dir))
            record('mixed-historical-current', statuses=[row.status for row in resumed.results],
                recipe_hashes=[row.recipe_hash for row in resumed.results], config_unchanged=config==original_config,
                explicit_decision_conflicts=errors)

    def test_added_removed_changed_sample_companions_block_without_writes(self):
        for change in ('added', 'removed', 'hash'):
            for caller in ('batch', 'standalone'):
                with self.subTest(change=change, caller=caller), tempfile.TemporaryDirectory() as temp:
                    proposal, sample, source, root, config = published_with_states(Path(temp), change!='added')
                    sidecar = Path(str(source)+'.validity.npz')
                    if change == 'removed': sidecar.unlink()
                    else: write_states(source, invalid=(1, 1))
                    before = science(root); writes = []; message = None; status = None
                    writer = tifffile.imwrite
                    def observed_write(destination, *args, **kwargs):
                        if isinstance(destination, (str, Path)) and Path(destination).is_relative_to(root):
                            writes.append(str(Path(destination).relative_to(root)))
                        return writer(destination, *args, **kwargs)
                    with patch.object(tifffile, 'imwrite', side_effect=observed_write):
                        try:
                            if caller == 'batch':
                                result = run_batch(proposal, [sample], preset='exsitu', config=config,
                                    sections=['project', 'corrections', 'images'], batch_name='sidecars')
                                status = result.results[0].status; message = result.results[0].message
                            else:
                                preset, saved = load_config(snapshot_path(root))
                                session = create_session(preset, saved)
                                self.assertEqual(session.run('project').state, SectionState.COMPLETED)
                                outcome = session.run('corrections'); status = outcome.state.value; message = outcome.message
                        except (ContractError, ValueError) as exc: message = str(exc)
                    after = science(root); loaded = load_processed_images(root, scientific_policy='v3')
                    record('companion-'+change+'-'+caller, status=status, message=message, writes=writes,
                        before_sha256=before, after_sha256=after, dataset_id=loaded['dataset_id'])
                    self.assertIn('DOSE_OUTPUT_CONFLICT', message or '')
                    self.assertEqual(writes, [])
                    self.assertEqual(before, after)

    def test_unchanged_sample_companion_skips_and_reexecutes(self):
        with tempfile.TemporaryDirectory() as temp:
            proposal, sample, _, root, config = published_with_states(Path(temp), True)
            before = science(root)
            second = run_batch(proposal, [sample], preset='exsitu', config=config,
                sections=['project', 'corrections', 'images'], batch_name='sidecars')
            self.assertEqual(second.results[0].status, 'skipped', second.results[0].message)
            self.assertEqual(before, science(root))
            before_rerun = rerun_snapshot(root)
            preset, saved = load_config(snapshot_path(root)); session = create_session(preset, saved)
            with metadata_clock(6):
                for section in ('project', 'corrections', 'images'):
                    outcome = session.run(section)
                    self.assertEqual(outcome.state, SectionState.COMPLETED, outcome.message)
            self.assertEqual(before_rerun, rerun_snapshot(root))
            record('companion-unchanged', skipped=second.results[0].status,
                unchanged_scientific_hashes=True, clock_seconds=[5, 6])

    def test_state_invalid_and_all_invalid_unbound_samples_remain_partial(self):
        for failure in ('state_invalid', 'all_invalid'):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as temp:
                proposal, layout, sample, _, _, config, _ = setup(Path(temp), active=False)
                source = append_sample_run(layout, sample)
                if failure == 'state_invalid':
                    np.savez_compressed(str(source)+'.validity.npz', valid=np.ones((2, 2), bool))
                else: tifffile.imwrite(source, np.full((6, 6), np.nan, np.float32))
                config['corrections']['allow_partial'] = True
                config['background'].update(source_mode='first_frames', background_path='', n_images=2, allow_partial=True)
                session = create_session('exsitu', config)
                with metadata_clock(5):
                    for section in ('project', 'corrections', 'background', 'images'):
                        outcome = session.run(section)
                        self.assertEqual(outcome.state, SectionState.COMPLETED, outcome.message)
                root = Path(session.artifacts.require('results_dir'))
                manifest = json.loads((root/MANIFEST).read_text()); before = rerun_snapshot(root)
                preset, saved = load_config(snapshot_path(root))
                with metadata_clock(6):
                    summary = run_batch(proposal, [sample], preset=preset, config=saved,
                        sections=['project', 'corrections', 'background', 'images'], batch_name=failure)
                row = summary.results[0]; after = rerun_snapshot(root)
                record('failure-'+failure, status=row.status, message=row.message,
                    changed_science=[name for name in before if before[name]!=after.get(name)],
                    inventory=manifest['source_inventory']['failed_sources'],
                    current_dataset_id=load_processed_images(root, scientific_policy='v3')['dataset_id'])
                self.assertEqual(row.status, 'incomplete', row.message)
                self.assertEqual(before, {name:after[name] for name in before})
                self.assertEqual(manifest['dataset_id'], load_processed_images(root, scientific_policy='v3')['dataset_id'])

    def test_failure_recheck_preserves_recorded_path_spelling(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); real = root/'real'; real.mkdir()
            alias = root/'alias'; alias.symlink_to(real, target_is_directory=True)
            source = alias/'missing.tiff'
            try: source.read_bytes()
            except FileNotFoundError as exc: reason = str(exc)
            inventory = {'failed_sources':[{'source':str(source), 'reason':reason, 'code':'SOURCE_UNREADABLE'}]}
            self.assertTrue(_recorded_sample_failure_persists(str(source.resolve()), inventory))


if __name__ == '__main__': unittest.main()
