"""Automatic camera masking through image processing and portable publication."""
import errno
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import tifffile

from lumacam_pipeline.handover import (
    CAMERA_MASK_EVIDENCE, MANIFEST, _install_camera_evidence, file_digest,
    load_processed_images, publish_processed_dataset,
)
from lumacam_pipeline.preflight import preflight_processing
from lumacam_pipeline.processing import create_processing_session
from lumacam_pipeline.section import SectionState
from lumacam_pipeline.sections.images import ImageLoadSection, validate_image_declarations
from test_lumacam_pipeline import make_markerless_proposal


class AutomaticCameraMaskIntegrationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def fixture(self, values=(2, 4, 6), *, hot=True, images=None):
        proposal, layout, experiment, runs = make_markerless_proposal(self.root, values=values)
        variant = '3to1000'
        final = layout / 'final' / experiment / variant
        paths = [final / f'{run}_sumImage_{variant}.tiff' for run in runs]
        for index, (path, value) in enumerate(zip(paths, values)):
            image = np.full((16, 16), value, dtype=np.float32)
            if hot:
                image[2, 2] = 100
                if index == 2:
                    image[4, 4] = 30
            tifffile.imwrite(path, image)
        return paths, {
            'workflow': {'role': 'processing', 'scientific_policy': 'v3'},
            'project': {'data_path': str(proposal), 'experiment': experiment, 'variant': variant},
            'corrections': {'enabled': False},
            'background': {'enabled': False},
            'reports': {'enabled': False},
            'images': {'quantity_kind': 'reconstructed_counts', 'unit': 'counts', **(images or {})},
        }

    def run_actions(self, config, *actions):
        session = create_processing_session('exsitu', config)
        for action in actions:
            outcome = session.run(action)
            self.assertEqual(outcome.state, SectionState.COMPLETED, outcome.message)
        return session

    def test_original_counts_drive_mask_applied_after_background_before_crop_and_merge(self):
        paths, config = self.fixture(images={
            'frames_per_merge': 3, 'spatial_pixel_merge': 2,
            'crop_roi': {'x0': 4, 'y0': 4, 'r0': 4},
        })
        config['corrections'].update(enabled=True, beam_enabled=False, reference_enabled=False)
        config['background'].update(enabled=True, source_mode='first_frames', n_images=1)
        raw_digests = [file_digest(path) for path in paths]
        plan = preflight_processing('exsitu', config, ['project', 'corrections', 'background', 'images'])
        self.assertTrue(plan['valid'], plan['issues'])
        self.assertEqual(plan['image_declaration_evidence']['camera_hot_pixel_mask']['selected_coordinates_yx'], [[2, 2]])
        session = self.run_actions(config, 'project')
        result = session.artifacts.require('results_dir')
        self.assertFalse(result.exists())
        for action in ('corrections', 'background', 'images', 'average'):
            outcome = session.run(action)
            self.assertEqual(outcome.state, SectionState.COMPLETED, outcome.message)

        loaded = load_processed_images(result)
        mask = loaded['camera_hot_pixel_mask']
        self.assertEqual(mask['mode'], 'automatic')
        self.assertEqual(mask['status'], 'applied')
        self.assertEqual(mask['selected_coordinates_yx'], [[2, 2]])
        self.assertEqual([item['sha256'] for item in mask['sources']], raw_digests)
        self.assertTrue(all(not Path(item['path']).is_absolute() for item in mask['sources']))
        self.assertEqual([row['removed_signal'] for row in mask['application']['frames']], [0., 0., 0.])
        state = loaded['pixel_states'][0]
        self.assertEqual(np.argwhere(state['reason_CAMERA_HOT_PIXEL']).tolist(), [[1, 1]])
        self.assertEqual(state['spatial_area_fraction'][1, 1], .75)
        self.assertFalse(state['imputed'].any())
        np.testing.assert_allclose(loaded['images'][0][1, 1], 2.)
        np.testing.assert_allclose(loaded['images'][0][2, 2], 4.)
        self.assertEqual([file_digest(path) for path in paths], raw_digests)
        self.assertFalse((result / 'processing/white_spot_filter.json').exists())

        portable = self.root / 'portable'
        shutil.copytree(result, portable)
        shutil.rmtree(self.root / 'proposal')
        np.testing.assert_equal(load_processed_images(portable)['images'][0], loaded['images'][0])
        proof = portable / mask['published_evidence']['path']
        self.assertEqual(file_digest(proof), mask['published_evidence']['sha256'])
        proof.write_text('{}', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'provenance changed'):
            load_processed_images(portable)

    def test_clean_and_insufficient_publish_evidence_without_excluding_pixels(self):
        for values, hot, expect in [((2, 4), False, 'clean'), ((2,), True, 'insufficient')]:
            with self.subTest(status=expect), tempfile.TemporaryDirectory() as temporary:
                original_root, self.root = self.root, Path(temporary)
                try:
                    paths, config = self.fixture(values, hot=hot)
                    session = self.run_actions(config, 'project', 'images')
                    loaded = load_processed_images(session.artifacts.require('results_dir'))
                    evidence = loaded['camera_hot_pixel_mask']
                    self.assertEqual(evidence['status'], expect)
                    self.assertEqual(evidence['selected_coordinates_yx'], [])
                    for path, image, state in zip(paths, loaded['images'], loaded['pixel_states']):
                        np.testing.assert_equal(image, tifffile.imread(path))
                        self.assertNotIn('reason_CAMERA_HOT_PIXEL', state)
                finally:
                    self.root = original_root

    def test_partial_corrupt_original_keeps_slot_without_vote(self):
        paths, config = self.fixture(values=(2, 4), images={'allow_partial': True})
        paths[1].write_bytes(b'unreadable synthetic TIFF')
        session = self.run_actions(config, 'project', 'images')
        loaded = load_processed_images(session.artifacts.require('results_dir'))
        mask = loaded['camera_hot_pixel_mask']
        self.assertEqual(loaded['status'], 'incomplete')
        self.assertEqual([row['status'] for row in mask['sources']], ['eligible', 'unreadable'])
        self.assertEqual(mask['sources'][1]['sha256'], file_digest(paths[1]))
        self.assertEqual(mask['status'], 'insufficient')
        self.assertEqual(mask['selected_coordinates_yx'], [])
        self.assertEqual(mask['application']['frames'][0]['selected_source_index'], 0)
        np.testing.assert_equal(loaded['images'][0], tifffile.imread(paths[0]))

    def test_explicit_off_ignores_saved_manual_path_and_old_manifest_guards_new_mode(self):
        paths, config = self.fixture(images={
            'camera_hot_pixel_enabled': False,
            'camera_hot_pixel_mask_path': str(self.root / 'absent.json'),
            'camera_hot_pixel_mask_sha256': 'a' * 64,
        })
        session = self.run_actions(config, 'project', 'images')
        result = session.artifacts.require('results_dir')
        self.assertFalse((result / CAMERA_MASK_EVIDENCE).exists())
        loaded = load_processed_images(result)
        self.assertNotIn('camera_hot_pixel_mask', loaded)
        np.testing.assert_equal(loaded['images'][0], tifffile.imread(paths[0]))
        original = {path: file_digest(path) for path in result.rglob('*') if path.is_file()}
        for key in ('camera_hot_pixel_enabled', 'camera_hot_pixel_mask_path', 'camera_hot_pixel_mask_sha256'):
            config['images'].pop(key)
        session = self.run_actions(config, 'project')
        with self.assertRaisesRegex(ValueError, 'CAMERA_MASK_OUTPUT_CONFLICT'):
            validate_image_declarations(session)
        self.assertEqual(original, {path: file_digest(path) for path in result.rglob('*') if path.is_file()})

    def test_new_support_sidecar_invalidates_loaded_evidence_before_publication(self):
        paths, config = self.fixture()
        session = self.run_actions(config, 'project')
        outcome = ImageLoadSection().run(session, session.config['images'])
        for name, value in outcome.outputs.items():
            session.artifacts.put(name, value, 'images')
        result = session.artifacts.require('results_dir')
        (result / 'processing').mkdir(parents=True)
        (result / 'processing/config_used.ini').write_text('[workflow]\nscientific_policy=v3\n', encoding='utf-8')
        (result / 'processing/recipes.json').write_text('{}', encoding='utf-8')
        np.savez_compressed(str(paths[0]) + '.validity.npz', invalid=np.zeros((16, 16), bool))

        with self.assertRaisesRegex(ValueError, 'SOURCE_CONTENT_CHANGED'):
            publish_processed_dataset(session)
        for relative in (MANIFEST, CAMERA_MASK_EVIDENCE, 'images'):
            self.assertFalse((result / relative).exists())

    def test_existing_automatic_evidence_blocks_changed_source_proof_read_only(self):
        paths, config = self.fixture()
        session = self.run_actions(config, 'project', 'images')
        result = session.artifacts.require('results_dir')
        original = {path: file_digest(path) for path in result.rglob('*') if path.is_file()}
        changed = tifffile.imread(paths[0])
        changed[2, 2] = 125
        tifffile.imwrite(paths[0], changed)

        fresh = self.run_actions(config, 'project')
        with self.assertRaisesRegex(ValueError, 'CAMERA_MASK_OUTPUT_CONFLICT'):
            validate_image_declarations(fresh)
        self.assertEqual(original, {path: file_digest(path) for path in result.rglob('*') if path.is_file()})


    def test_default_handover_works_on_a_filesystem_without_hard_links(self):
        _, config = self.fixture()
        with patch('lumacam_pipeline.handover.os.link',
                   side_effect=OSError(errno.EOPNOTSUPP, 'hard links unavailable')) as hard_link:
            session = self.run_actions(config, 'project', 'images')
            self.assertEqual(session.run('images').state, SectionState.COMPLETED)
        hard_link.assert_not_called()
        result = session.artifacts.require('results_dir')
        proof = result / CAMERA_MASK_EVIDENCE
        self.assertEqual(load_processed_images(result)['camera_hot_pixel_mask']['published_evidence']['sha256'],
                         file_digest(proof))
        self.assertEqual(list(proof.parent.glob('.camera-mask-*')), [])
        self.assertFalse(proof.with_name(f'.{proof.name}.lock').exists())

    def test_evidence_install_preserves_collisions_and_cleans_up_failed_replace(self):
        path = self.root / 'camera_mask.json'
        lock = path.with_name(f'.{path.name}.lock')
        with patch('lumacam_pipeline.handover.os.replace', side_effect=OSError('replace interrupted')):
            with self.assertRaisesRegex(OSError, 'replace interrupted'):
                _install_camera_evidence(path, b'first')
        self.assertEqual(list(self.root.iterdir()), [])

        lock.mkdir()
        with self.assertRaisesRegex(ValueError, 'CAMERA_MASK_OUTPUT_BUSY'):
            _install_camera_evidence(path, b'first')
        self.assertEqual(list(self.root.iterdir()), [lock])
        lock.rmdir()

        _install_camera_evidence(path, b'first')
        _install_camera_evidence(path, b'first')
        with self.assertRaisesRegex(ValueError, 'CAMERA_MASK_OUTPUT_CONFLICT'):
            _install_camera_evidence(path, b'different')
        self.assertEqual(path.read_bytes(), b'first')
        self.assertEqual(list(self.root.iterdir()), [path])


    def test_read_and_prove_support_adjacent_to_selected_alias(self):
        paths, config = self.fixture(values=(2, 4))
        target = self.root / 'camera_payload.tiff'
        paths[0].rename(target)
        try:
            paths[0].symlink_to(target)
        except OSError as exc:
            self.skipTest(f'Symlink unavailable on the test filesystem: {exc}')
        sidecar = Path(str(paths[0]) + '.validity.npz')
        invalid = np.zeros((16, 16), bool)
        invalid[2, 2] = True
        np.savez_compressed(sidecar, invalid=invalid)

        session = self.run_actions(config, 'project', 'images')
        loaded = load_processed_images(session.artifacts.require('results_dir'))
        evidence = loaded['camera_hot_pixel_mask']
        original = evidence['sources'][0]
        self.assertEqual(Path(original['path']).name, paths[0].name)
        self.assertEqual(Path(original['resolved_target']['path']).name, target.name)
        self.assertEqual(original['sidecars'][0]['sha256'], file_digest(sidecar))
        self.assertEqual(Path(evidence['application']['frames'][0]['original_source']).name, paths[0].name)
        self.assertEqual(evidence['status'], 'clean')
        self.assertEqual(evidence['selected_coordinates_yx'], [])
        self.assertTrue(np.isnan(loaded['images'][0][2, 2]))
        self.assertEqual(loaded['images'][1][2, 2], 100)

    def test_retarget_after_reading_blocks_contradictory_automatic_mask(self):
        from lumacam_pipeline.automatic_camera_mask import compute_automatic_camera_mask

        paths, config = self.fixture(values=(2, 4), hot=False)
        clean = self.root / 'clean'
        hot = self.root / 'hot'
        clean.mkdir()
        hot.mkdir()
        for path in paths:
            path.rename(clean / path.name)
            changed = tifffile.imread(clean / path.name)
            changed[2, 2] = 200
            tifffile.imwrite(hot / path.name, changed)
            try:
                path.symlink_to(clean / path.name)
            except OSError as exc:
                self.skipTest(f'Symlink unavailable on the test filesystem: {exc}')
        session = self.run_actions(config, 'project')
        result = session.artifacts.require('results_dir')

        def retarget_and_scan(*args, **kwargs):
            for path in paths:
                path.unlink()
                path.symlink_to(hot / path.name)
            return compute_automatic_camera_mask(*args, **kwargs)

        with patch('lumacam_pipeline.automatic_camera_mask.compute_automatic_camera_mask', side_effect=retarget_and_scan):
            outcome = session.run('images')
        self.assertEqual(outcome.state, SectionState.FAILED)
        self.assertIn('SOURCE_CONTENT_CHANGED', outcome.message)
        self.assertFalse(result.exists())

    def test_validity_appearance_after_correction_blocks_automatic_mask(self):
        paths, config = self.fixture(values=(2, 4))
        config['corrections'].update(enabled=True, beam_enabled=False, reference_enabled=False)
        session = self.run_actions(config, 'project', 'corrections')
        result = session.artifacts.require('results_dir')
        original = {path: file_digest(path) for path in result.rglob('*') if path.is_file()}
        invalid = np.zeros((16, 16), bool)
        invalid[2, 2] = True
        np.savez_compressed(str(paths[0]) + '.validity.npz', invalid=invalid)

        outcome = session.run('images')
        self.assertEqual(outcome.state, SectionState.FAILED)
        self.assertIn('SOURCE_CONTENT_CHANGED', outcome.message)
        self.assertEqual(original, {path: file_digest(path) for path in result.rglob('*') if path.is_file()})

    def test_validity_alias_retarget_after_correction_blocks_even_with_equal_bytes(self):
        paths, config = self.fixture(values=(2, 4))
        config['corrections'].update(enabled=True, beam_enabled=False, reference_enabled=False)
        support = self.root / 'original.validity.npz'
        alternate = self.root / 'alternate.validity.npz'
        np.savez_compressed(support, invalid=np.zeros((16, 16), bool))
        shutil.copyfile(support, alternate)
        sidecar = Path(str(paths[0]) + '.validity.npz')
        try:
            sidecar.symlink_to(support)
        except OSError as exc:
            self.skipTest(f'Symlink unavailable on the test filesystem: {exc}')
        session = self.run_actions(config, 'project', 'corrections')
        result = session.artifacts.require('results_dir')
        original = {path: file_digest(path) for path in result.rglob('*') if path.is_file()}
        sidecar.unlink()
        sidecar.symlink_to(alternate)

        outcome = session.run('images')
        self.assertEqual(outcome.state, SectionState.FAILED)
        self.assertIn('SOURCE_CONTENT_CHANGED', outcome.message)
        self.assertEqual(original, {path: file_digest(path) for path in result.rglob('*') if path.is_file()})
