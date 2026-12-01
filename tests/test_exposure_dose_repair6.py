"""Preserve already-published inactive v3 chains before upstream reruns."""
from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import tifffile

from lumacam_pipeline.batch import run_batch, prepare_shared_ob_background
from lumacam_pipeline.config import load_config, save_config
from lumacam_pipeline.handover import MANIFEST, load_processed_images
from lumacam_pipeline.presets import create_session
from lumacam_pipeline.result_layout import snapshot_path
from lumacam_pipeline.section import SectionState
from lumacam_pipeline.time_contract import ContractError
from test_background_cache_resume import setup, science
from test_exposure_dose_normalization import fixture, inventory
from test_exposure_dose_repair3 import add_experiment
from test_exposure_dose_repair5 import metadata_clock, rerun_snapshot


def evidence(name, **payload):
    destination = os.environ.get('LUMACAM_REPAIR6_EVIDENCE')
    if destination:
        path = Path(destination); path.mkdir(parents=True, exist_ok=True)
        (path/(name+'.json')).write_text(json.dumps(payload, indent=2, sort_keys=True)+'\n')


def append_sample_run(layout, sample):
    run = sample+'_00001'
    metadata = layout/'metadata'/sample
    record = json.loads((metadata/'experiment.json').read_text())
    record['expected_runs'].append(run); record['runs'][run] = {'status': 'completed'}
    (metadata/'experiment.json').write_text(json.dumps(record))
    destination = metadata/run; destination.mkdir()
    original = json.loads((metadata/(sample+'_00000')/'acquisition.json').read_text())
    (destination/'acquisition.json').write_text(json.dumps({**original, 'run': run, 'status': 'completed'}))
    (layout/'tpx3Files'/sample/run).mkdir()
    image = layout/'final'/sample/'3to1000'/(run+'_sumImage_3to1000.tiff')
    source = image.with_name(sample+'_00000_sumImage_3to1000.tiff')
    tifffile.imwrite(image, tifffile.imread(source)*2)
    return image


def publish(root, *, background=False):
    proposal, layout, sample, _, _, config, prep = setup(root, active=False)
    config['background']['enabled'] = background
    if background:
        config['background'].update(source_mode='first_frames', background_path='', n_images=1)
    session = create_session('exsitu', config)
    sections = ['project', 'corrections'] + (['background'] if background else []) + ['images']
    for action in sections:
        outcome = session.run(action)
        if outcome.state != SectionState.COMPLETED:
            raise AssertionError(outcome.message)
    return proposal, layout, sample, prep, session


def execute_changed(proposal, sample, session, config, caller):
    if caller == 'batch':
        sections = ['project', 'corrections'] + (['background'] if config['background']['enabled'] else []) + ['images']
        summary = run_batch(proposal, [sample], preset='exsitu', config=config, sections=sections, batch_name='repair6')
        row = summary.results[0]
        return row.status, row.message
    if caller == 'fresh':
        session = create_session('exsitu', config)
        project = session.run('project')
        if project.state != SectionState.COMPLETED: return project.state.value, project.message
    else:
        session.config = deepcopy(config)
    # Direct BG in the original session exercises its published input_dir rename;
    # fresh sessions exercise the correction entry point before it can write.
    outcome = session.run('background' if caller == 'same_background' else 'corrections')
    return outcome.state.value, outcome.message


class PublishedChainProtectionTests(unittest.TestCase):
    def assert_rejected_without_writes(self, proposal, sample, session, changed, caller, case,
                                       code='DOSE_OUTPUT_CONFLICT'):
        root = Path(session.artifacts.require('results_dir'))
        before = science(root)
        previous = load_processed_images(root, scientific_policy='v3')['dataset_id']
        writer = tifffile.imwrite; rename = Path.rename
        writes = []; renames = []; status = None; message = None
        def tracked_write(destination, *args, **kwargs):
            if isinstance(destination, (str, Path)) and Path(destination).is_relative_to(root):
                writes.append(str(Path(destination).relative_to(root)))
            return writer(destination, *args, **kwargs)
        def tracked_rename(source, target):
            if source.is_relative_to(root) or Path(target).is_relative_to(root):
                renames.append([str(source), str(target)])
            return rename(source, target)
        with patch.object(tifffile, 'imwrite', side_effect=tracked_write), patch.object(Path, 'rename', tracked_rename):
            try: status, message = execute_changed(proposal, sample, session, changed, caller)
            except (ContractError, ValueError) as exc: message = str(exc)
        after = science(root); load_error = None; current = None
        try: current = load_processed_images(root, scientific_policy='v3')['dataset_id']
        except (ValueError, ContractError) as exc: load_error = str(exc)
        evidence(case, caller=caller, status=status, message=message, image_writes=writes,
            renames=renames, checked_files=len(before), changed_files=sorted(
                name for name in set(before)|set(after) if before.get(name) != after.get(name)),
            load_error=load_error, previous_dataset_id=previous, current_dataset_id=current)
        self.assertRegex(message or '', code)
        self.assertIn('new Analysis name', message or '')
        self.assertEqual(writes, [])
        self.assertEqual(renames, [])
        self.assertEqual(before, after)
        self.assertIsNone(load_error)
        self.assertEqual(previous, current)

    def test_enabling_bg_on_no_bg_publication_blocks_batch_and_standalone(self):
        for mode in ('shared', 'first_frames'):
            for caller in ('batch', 'fresh', 'same_background'):
                with self.subTest(mode=mode, caller=caller), tempfile.TemporaryDirectory() as temp:
                    proposal, _, sample, prep, session = publish(Path(temp))
                    _, changed = load_config(snapshot_path(session.artifacts.require('results_dir')))
                    changed['background'].update(enabled=True, source_mode=mode, n_images=1,
                        background_path=str(prep.prepared_background_path) if mode == 'shared' else '')
                    self.assert_rejected_without_writes(proposal, sample, session, changed, caller,
                        f'no-bg-to-{mode}-{caller}')

    def test_downstream_images_change_blocks_before_upstream_writes(self):
        for setting, value in (('spatial_pixel_merge', 2), ('camera_hot_pixel_enabled', False)):
            for caller in ('batch', 'fresh', 'same_corrections'):
                with self.subTest(setting=setting, caller=caller), tempfile.TemporaryDirectory() as temp:
                    proposal, _, sample, _, session = publish(Path(temp), background=True)
                    _, changed = load_config(snapshot_path(session.artifacts.require('results_dir')))
                    changed['images'][setting] = value
                    self.assert_rejected_without_writes(proposal, sample, session, changed, caller,
                        f'images-{setting}-{caller}', code=(
                            'CAMERA_MASK_OUTPUT_CONFLICT|DOSE_OUTPUT_CONFLICT'
                            if setting == 'camera_hot_pixel_enabled' else 'DOSE_OUTPUT_CONFLICT'))

    def test_added_or_restored_acquisition_slots_block_before_first_frames_rewrite(self):
        for change in ('added', 'restored'):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                proposal, layout, sample, _, _, config, _ = setup(root, active=False)
                retained = None; failed = None
                if change == 'restored':
                    failed = append_sample_run(layout, sample)
                    retained = failed.read_bytes(); failed.write_bytes(b'corrupt selected acquisition')
                config['corrections']['allow_partial'] = True
                config['background'].update(source_mode='first_frames', background_path='', n_images=2, allow_partial=True)
                session = create_session('exsitu', config)
                for action in ('project', 'corrections', 'background', 'images'):
                    outcome = session.run(action)
                    self.assertEqual(outcome.state, SectionState.COMPLETED, outcome.message)
                if change == 'added': append_sample_run(layout, sample)
                else: failed.write_bytes(retained)
                _, changed = load_config(snapshot_path(session.artifacts.require('results_dir')))
                self.assert_rejected_without_writes(proposal, sample, session, changed, 'fresh', 'slots-'+change)

    def test_unchanged_historical_failed_sample_without_byteproof_still_resumes(self):
        from lumacam_pipeline.handover import dependency_path
        with tempfile.TemporaryDirectory() as temp:
            proposal, layout, sample, _, _, config, _ = setup(Path(temp), active=False)
            failed = append_sample_run(layout, sample)
            failed.write_bytes(b'corrupt selected acquisition')
            config['corrections']['allow_partial'] = True
            config['background'].update(source_mode='first_frames', background_path='', n_images=2, allow_partial=True)
            config.setdefault('images', {})['camera_hot_pixel_enabled'] = False
            session = create_session('exsitu', config)
            with metadata_clock(5):
                for action in ('project', 'corrections', 'background', 'images'):
                    outcome = session.run(action)
                    self.assertEqual(outcome.state, SectionState.COMPLETED, outcome.message)
            root = Path(session.artifacts.require('results_dir'))
            manifest = json.loads((root/MANIFEST).read_text())
            self.assertEqual(manifest['status'], 'incomplete')
            self.assertNotIn(str(failed), {str(dependency_path(root,row)) for row in manifest['source_dependencies']})
            before = rerun_snapshot(root)
            _, saved = load_config(snapshot_path(root))
            with metadata_clock(6):
                resumed = run_batch(proposal, [sample], preset='exsitu', config=saved,
                    sections=['project', 'corrections', 'background', 'images'], batch_name='historical')
            after = rerun_snapshot(root)
            result = resumed.results[0]
            evidence('unchanged-unbound-failed-sample', status=result.status, message=result.message,
                failed_payload_has_byteproof=False, clock_seconds=[5, 6],
                changed_science_files=[name for name in before if before[name] != after.get(name)],
                load_dataset_id=load_processed_images(root, scientific_policy='v3')['dataset_id'])
            self.assertEqual(result.status, 'incomplete', result.message)
            self.assertEqual(before, {name:after[name] for name in before})
            self.assertEqual(manifest['dataset_id'], load_processed_images(root, scientific_policy='v3')['dataset_id'])

    def test_relocated_active_corrections_only_uses_actual_restructure_writer(self):
        from lumacam_pipeline.restructure import apply_plan, sha256
        from lumacam_pipeline.proposal_paths import analysis_root_for_proposal
        with tempfile.TemporaryDirectory() as temp:
            proposal, _, sample, _, config = fixture(Path(temp), refs=(8., 8.), ref_durations=(2., 2.))
            prep = prepare_shared_ob_background(proposal, config['corrections']['reference_dir'].split('/')[-1],
                config=config, prepare_background=False)
            args = dict(preset='exsitu', config=config, sections=['project', 'corrections'], batch_name='relocated')
            first = run_batch(proposal, [sample], **args)
            self.assertEqual(first.results[0].status, 'completed', first.results[0].message)
            result = first.results[0].results_dir
            self.assertFalse((result/MANIFEST).exists())
            root = analysis_root_for_proposal(proposal)
            preset, saved = load_config(snapshot_path(result))
            old_main = root/'proposal_summary/lumacam_pipeline.ini'
            old_main.parent.mkdir(parents=True, exist_ok=True); save_config(old_main, preset, saved)
            old_shared = prep.prepared_reference_path.parent
            new_shared = root/'moved_shared'/old_shared.name
            mapping = {str(old_main): str(root/'lumacam_pipeline.ini'), str(old_shared): str(new_shared)}
            files = []
            for source in sorted(root.rglob('*')):
                if not source.is_file(): continue
                target = source
                for old, new in mapping.items():
                    if str(source) == old or str(source).startswith(old+'/'):
                        target = Path(new+str(source)[len(old):]); break
                stat = source.stat()
                files.append(dict(source=str(source), target=str(target), sha256=sha256(source),
                    size=stat.st_size, mtime_ns=stat.st_mtime_ns, duplicate=False))
            plan = dict(schema='lumacam-analysis-restructure-1', proposal=str(proposal), mapping=mapping,
                files=files, experiments=[dict(old=str(result), new=str(result), preset=preset, stage='corrections')])
            apply_plan(plan)
            preset, moved = load_config(snapshot_path(result))
            sentinel = result/'processing/batch_relocated.json'
            payload = json.loads(sentinel.read_text())
            self.assertEqual(payload['relocated_config_snapshot'], str(snapshot_path(result)))
            before = inventory(result)
            second = run_batch(proposal, [sample], preset=preset, config=moved,
                sections=['project', 'corrections'], batch_name='relocated')
            evidence('actual-relocated-corrections-only', status=second.results[0].status,
                no_manifest=not (result/MANIFEST).exists(), writer='restructure.apply_plan -> mark_relocated_batches',
                changed_result_files=[name for name in before if before[name] != inventory(result).get(name)])
            self.assertEqual(second.results[0].status, 'skipped', second.results[0].message)
            self.assertEqual(before, inventory(result))


if __name__ == '__main__': unittest.main()
