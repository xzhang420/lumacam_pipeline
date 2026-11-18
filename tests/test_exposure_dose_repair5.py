"""Bounded synthetic controls for admitted inputs and publication preservation."""
from copy import deepcopy
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import tifffile

from lumacam_pipeline import batch
from lumacam_pipeline.batch import prepare_shared_ob_background, run_batch
from lumacam_pipeline.config import load_config
from lumacam_pipeline.handover import MANIFEST
from lumacam_pipeline.legacy_backend import operando_data as data
from lumacam_pipeline.prepared_inputs import prepared_normalization, write_prepared_normalization
from lumacam_pipeline.presets import create_session
from lumacam_pipeline.section import SectionState
from lumacam_pipeline.time_contract import ContractError
from test_background_cache_resume import setup, replace_bg, science
from test_exposure_dose_normalization import fixture
from test_exposure_dose_repair3 import add_experiment


def record(name, before=None, after=None, **values):
    """Optional compact evidence; full per-file hashes stay in test assertions."""
    if before is not None:
        values.update(checked_files=len(before), changed_files=sorted(
            name for name in set(before) | set(after) if before.get(name) != after.get(name)))
    destination = os.environ.get('LUMACAM_REPAIR5_EVIDENCE')
    if destination:
        directory = Path(destination); directory.mkdir(parents=True, exist_ok=True)
        (directory/(name+'.json')).write_text(json.dumps(values, indent=2, sort_keys=True)+'\n')


def arguments(config, **extra):
    return dict(preset='exsitu', config=config,
        sections=['project', 'corrections', 'background', 'images'], batch_name='repair5', **extra)


def replace_reference(path):
    metadata = prepared_normalization(path, role='reference')
    tifffile.imwrite(path, tifffile.imread(path)*2)
    write_prepared_normalization(path, metadata)


def metadata_clock(second):
    """Cross the producer's metadata clock boundary without a wall-clock wait."""
    class Clock(datetime):
        @classmethod
        def now(cls, *args, **kwargs):
            return cls(2026, 1, 2, 3, 4, second)
    return patch.object(data, 'datetime', Clock)


def rerun_snapshot(root):
    """Only these inspected metadata timestamps refresh on explicit rerun."""
    hashes = science(root)
    refreshed = {
        'processing/processing_metadata.json': (
            ('updated_at',), ('sections', 'obint_correction', 'updated_at')),
        'processing/background_subtraction_metadata.json': (
            ('updated_at',), ('sections', 'background_processing', 'updated_at'),
            ('sections', 'background_processing', 'background_subtraction', 'updated_at')),
    }
    for relative, fields in refreshed.items():
        path = Path(root)/relative
        if not path.is_file(): continue
        payload = json.loads(path.read_text())
        for keys in fields:
            node = payload
            for key in keys[:-1]: node = node[key]
            node.pop(keys[-1])
        hashes[relative] = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    return hashes


class PublicationInputRepairTests(unittest.TestCase):
    def test_late_prepared_replacement_never_becomes_completion_basis(self):
        for role, partial in (('background', False), ('background', True), ('reference', False)):
            with self.subTest(role=role, partial=partial), tempfile.TemporaryDirectory() as temp:
                proposal, _, sample, _, _, config, prep = setup(Path(temp), partial=partial)
                args = arguments(config)
                path = prep.prepared_background_path if role == 'background' else prep.prepared_reference_path
                admitted = batch._dose_execution_basis(config)
                original = batch.save_config
                injections = []
                def late_change(destination, *a, **kw):
                    result = original(destination, *a, **kw)
                    if Path(destination).name == 'config_used.ini':
                        injections.append(str(destination))
                        (replace_bg if role == 'background' else replace_reference)(path)
                    return result
                with patch.object(batch, 'save_config', side_effect=late_change):
                    first = run_batch(proposal, [sample], **args)
                root = first.results[0].results_dir
                self.assertEqual(len(injections), 1)
                self.assertTrue((root/MANIFEST).is_file(), 'Fault must occur after actual publication')
                before = science(root)
                error = None; statuses = []
                try: statuses = [row.status for row in run_batch(proposal, [sample], **args).results]
                except (ContractError, ValueError) as exc: error = str(exc)
                record(f'late-{role}-{partial}', before, science(root), first=first.results[0].status,
                    first_message=first.results[0].message, resume=statuses, error=error,
                    admitted=admitted, changed=batch._dose_execution_basis(config))
                self.assertEqual(first.results[0].status, 'failed', first.results[0].message)
                self.assertIn('SOURCE_CONTENT_CHANGED', first.results[0].message)
                self.assertFalse((root/'processing/batch_repair5.json').exists())
                self.assertIsNotNone(error, 'A failed late-change run must not be reusable: '+repr(statuses))
                self.assertEqual(before, science(root))

    def test_preexisting_misbound_sentinel_rejects_consumed_bg_disagreement(self):
        for partial in (False, True):
            with self.subTest(partial=partial), tempfile.TemporaryDirectory() as temp:
                proposal, _, sample, _, _, config, prep = setup(Path(temp), partial=partial)
                override = {'background': deepcopy(config['background'])}
                config['background'] = dict(enabled=True, source_mode='first_frames', n_images=1)
                args = arguments(config, experiment_overrides={sample: override})
                first = run_batch(proposal, [sample], **args)
                root = first.results[0].results_dir
                self.assertEqual(first.results[0].status, 'incomplete' if partial else 'completed')
                replace_bg(prep.prepared_background_path)
                sentinel = root/'processing/batch_repair5.json'
                payload = json.loads(sentinel.read_text())
                effective = batch._batch_row_config(config, sample, {sample: override}, proposal, args['sections'])
                # The previous writer hashed this later BG into its sentinel,
                # while its publication/source inventory still bound the BG read.
                payload['dose_execution_basis'] = batch._dose_execution_basis(effective)
                sentinel.write_text(json.dumps(payload))
                before = science(root); error = None; statuses = []
                try: statuses = [row.status for row in run_batch(proposal, [sample], **args).results]
                except (ContractError, ValueError) as exc: error = str(exc)
                record(f'old-misbound-{partial}', before, science(root), resume=statuses, error=error)
                self.assertIsNotNone(error, 'Old false sentinel was reused: '+repr(statuses))
                self.assertEqual(before, science(root))

    def test_real_partial_bg_producer_accepts_empty_string_reason_without_rewrite(self):
        for active in (False, True):
            with self.subTest(active=active), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                proposal, layout, _, reference, config = fixture(root, refs=(8., 8.), ref_durations=(2., 2.))
                bg, _ = add_experiment(root, layout, 'exp003_BG', (2., 4.))
                config['corrections'].update(beam_enabled=active, allow_partial=True)
                config['background'] = dict(enabled=True, source_mode='shared', n_images=2, allow_partial=True)
                compute = data.compute_background_image
                read_states = data.read_pixel_states
                def produce_empty_failure(*a, **kw):
                    selected = str(kw['selected_sources'][0])
                    def empty_error(source, *args, **kwargs):
                        if str(source) == selected: raise OSError()
                        return read_states(source, *args, **kwargs)
                    with patch.object(data, 'read_pixel_states', side_effect=empty_error):
                        return compute(*a, **kw)
                with patch.object(data, 'compute_background_image', side_effect=produce_empty_failure):
                    prep = prepare_shared_ob_background(proposal, reference, bg, config=config)
                metadata = prepared_normalization(prep.prepared_background_path, role='background')
                self.assertEqual(metadata['source_inventory']['failed_sources'][0]['reason'], '')
                before = science(prep.prepared_background_path.parent)
                reused = prepare_shared_ob_background(proposal, reference, bg, config=config)
                record(f'empty-reason-{active}', before, science(prep.prepared_background_path.parent),
                    reused=reused.reused_background_cache, contributors=reused.background_tiff_count)
                self.assertTrue(reused.reused_background_cache)
                self.assertEqual(reused.background_tiff_count, 1)
                self.assertEqual(before, science(prep.prepared_background_path.parent))

    def test_invalid_failure_reasons_and_slot_inconsistency_still_reject(self):
        for reason in (None, 3, [], {}):
            with self.subTest(reason=reason), tempfile.TemporaryDirectory() as temp:
                proposal, _, _, reference, bg, config, prep = setup(Path(temp), partial=True)
                sidecar = Path(str(prep.prepared_background_path)+'.normalization.json')
                metadata = json.loads(sidecar.read_text())
                failed = metadata['source_inventory']['failed_sources'][0]
                if reason is None: failed.pop('reason')
                else: failed['reason'] = reason
                sidecar.write_text(json.dumps(metadata))
                before = science(prep.prepared_background_path.parent)
                with self.assertRaisesRegex(ContractError, 'new Preparation name'):
                    prepare_shared_ob_background(proposal, reference, bg, config=config)
                self.assertEqual(before, science(prep.prepared_background_path.parent))

    def test_inactive_changed_bg_or_recipe_blocks_before_existing_scientific_writes(self):
        for change in ('pixels', 'sidecar', 'path', 'recipe'):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as temp:
                proposal, _, sample, _, _, config, prep = setup(Path(temp), active=False, partial=True)
                args = arguments(config)
                first = run_batch(proposal, [sample], **args)
                self.assertEqual(first.results[0].status, 'incomplete', first.results[0].message)
                root = first.results[0].results_dir
                if change == 'pixels': replace_bg(prep.prepared_background_path)
                elif change == 'sidecar':
                    path = Path(str(prep.prepared_background_path)+'.normalization.json')
                    metadata = json.loads(path.read_text()); metadata['review_note'] = 'changed evidence'
                    path.write_text(json.dumps(metadata))
                elif change == 'path':
                    alternate = prep.prepared_background_path.with_name('alternate.tiff')
                    for suffix in ('', '.validity.npz', '.normalization.json'):
                        shutil.copy2(str(prep.prepared_background_path)+suffix, str(alternate)+suffix)
                    config['background']['background_path'] = str(alternate)
                else: config['background']['clip_negatives'] = False
                before = science(root); error = None; statuses = []
                writer = tifffile.imwrite
                writes = []
                def track_writes(destination, *a, **kw):
                    if isinstance(destination, (str, Path)) and Path(destination).is_relative_to(root):
                        writes.append(str(Path(destination).relative_to(root)))
                    return writer(destination, *a, **kw)
                with patch.object(tifffile, 'imwrite', side_effect=track_writes):
                    try: statuses = [row.status for row in run_batch(proposal, [sample], **args).results]
                    except (ContractError, ValueError) as exc: error = str(exc)
                after = science(root)
                record('inactive-'+change, before, after, statuses=statuses, error=error, image_write_calls=writes)
                self.assertTrue(error or statuses == ['failed'], repr(statuses))
                self.assertEqual(writes, [])
                self.assertEqual(before, after)

    def test_standalone_inactive_corrections_and_background_guard_publication(self):
        for section, change in (('corrections', 'pixels'), ('background', 'pixels'),
                ('corrections', 'path'), ('corrections', 'recipe')):
            with self.subTest(section=section, change=change), tempfile.TemporaryDirectory() as temp:
                proposal, _, sample, _, _, config, prep = setup(Path(temp), active=False)
                session = create_session('exsitu', config)
                for action in ('project', 'corrections', 'background', 'images'):
                    outcome = session.run(action)
                    self.assertEqual(outcome.state, SectionState.COMPLETED, outcome.message)
                root = session.artifacts.require('results_dir')
                if change == 'pixels': replace_bg(prep.prepared_background_path)
                elif change == 'path':
                    alternate = prep.prepared_background_path.with_name('new-path.tiff')
                    for suffix in ('', '.validity.npz', '.normalization.json'):
                        shutil.copy2(str(prep.prepared_background_path)+suffix, str(alternate)+suffix)
                    prepared_normalization(alternate, role='background')
                    session.config['background']['background_path'] = str(alternate)
                else: session.config['background']['clip_negatives'] = False
                before = science(root)
                outcome = session.run(section)
                record('standalone-'+section+'-'+change, before, science(root), state=outcome.state.value, message=outcome.message)
                self.assertEqual(outcome.state, SectionState.FAILED, outcome.message)
                self.assertIn('DOSE_OUTPUT_CONFLICT', outcome.message)
                self.assertEqual(before, science(root))

    def test_unchanged_inactive_no_bg_and_first_frames_remain_supported(self):
        for mode in ('none', 'first_frames'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as temp:
                proposal, _, sample, _, config = fixture(Path(temp), refs=(8., 8.), ref_durations=(2., 2.))
                config['corrections']['beam_enabled'] = False
                sections = ['project', 'corrections', 'images']
                if mode == 'first_frames':
                    config['background'] = dict(enabled=True, source_mode='first_frames', n_images=1)
                    sections.insert(2, 'background')
                args = dict(preset='exsitu', config=config, sections=sections, batch_name='repair5')
                with metadata_clock(5):
                    first = run_batch(proposal, [sample], **args)
                self.assertEqual(first.results[0].status, 'completed', first.results[0].message)
                root = first.results[0].results_dir; before = science(root)
                second = run_batch(proposal, [sample], **args)
                self.assertEqual(second.results[0].status, 'skipped', second.results[0].message)
                self.assertEqual(before, science(root))
                record('positive-inactive-'+mode, before, science(root), resumed='skipped')
                # Section use also remains available for the unchanged recipe;
                # the guard does not impose a new own-dose execution identity.
                before_rerun = rerun_snapshot(root)
                published = json.loads((root/MANIFEST).read_text())
                preset, saved = load_config(first.results[0].config_path)
                session = create_session(preset, saved)
                with metadata_clock(6):
                    for action in sections:
                        outcome = session.run(action)
                        self.assertEqual(outcome.state, SectionState.COMPLETED, outcome.message)
                self.assertEqual(before_rerun, rerun_snapshot(root))
                current = json.loads((root/MANIFEST).read_text())
                self.assertEqual(published['dataset_id'], current['dataset_id'])
                self.assertEqual(published['normalization_basis'], current['normalization_basis'])
                record('positive-inactive-reexecute-'+mode, before_rerun, rerun_snapshot(root),
                    dataset_id=current['dataset_id'], states='completed', clock_seconds=[5, 6])

    def test_configured_but_unselected_shared_bg_requires_no_consumed_bg_evidence(self):
        with tempfile.TemporaryDirectory() as temp:
            proposal, _, sample, _, _, config, _ = setup(Path(temp))
            args = dict(preset='exsitu', config=config, sections=['project', 'corrections'],
                batch_name='repair5')
            first = run_batch(proposal, [sample], **args)
            self.assertEqual(first.results[0].status, 'completed', first.results[0].message)
            root = first.results[0].results_dir; before = science(root)
            second = run_batch(proposal, [sample], **args)
            self.assertEqual(second.results[0].status, 'skipped', second.results[0].message)
            self.assertEqual(before, science(root))
            record('positive-unselected-bg', before, science(root), resumed='skipped')

    def test_inactive_prepared_inputs_allow_archived_originals(self):
        with tempfile.TemporaryDirectory() as temp:
            proposal, layout, sample, reference, bg, config, _ = setup(Path(temp), active=False)
            # A live unused reference_dir is independently validated by the
            # public readiness path. Declare prepared-only use before publishing.
            config['corrections']['reference_dir'] = ''
            args = arguments(config)
            first = run_batch(proposal, [sample], **args)
            self.assertEqual(first.results[0].status, 'completed', first.results[0].message)
            root = first.results[0].results_dir
            archived = []
            for experiment in (reference, bg):
                folder = layout/'final'/experiment
                destination = folder.with_name(experiment+'-archived')
                folder.rename(destination)
                archived.append(str(destination))
            before = science(root)
            second = run_batch(proposal, [sample], **args)
            self.assertEqual(second.results[0].status, 'skipped', second.results[0].message)
            self.assertEqual(before, science(root))
            record('positive-inactive-archived', before, science(root), resumed='skipped', archived=archived)


if __name__ == '__main__': unittest.main()
