"""Numerical and provenance checks using invented reconstructed count images."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import tifffile

from lumacam_pipeline.automatic_camera_mask import (
    compute_automatic_camera_mask,
    verify_automatic_camera_mask_sources,
)


class AutomaticCameraMaskTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def frame(self, index, changes=(), *, data=None, description=None, extratags=()):
        image = np.ones((10, 10), np.uint16) if data is None else data
        for coordinate, value in changes:
            image[coordinate] = value
        path = self.root / f'run{index:03d}.tiff'
        tifffile.imwrite(path, image, metadata=None, description=description, extratags=extratags)
        return path

    def compute(self, paths, *, allow_partial=False):
        return compute_automatic_camera_mask(paths, experiment='exp001', variant='3to1000',
                                             allow_partial=allow_partial)

    def test_exact_brightness_recurrence_and_minimum_hit_boundaries(self):
        paths = []
        for index in range(20):
            changes = []
            if index < 3:
                changes += [((1, 1), 11), ((1, 2), 10)]
            if index < 2:
                changes.append(((2, 2), 11))
            if index == 0:
                changes.append(((4, 4), 10_000))
            paths.append(self.frame(index, changes))
        mask, evidence = self.compute(paths)
        self.assertEqual(evidence['status'], 'applied')
        self.assertEqual(evidence['selected_coordinates_yx'], [[1, 1]])
        self.assertEqual(evidence['selected_coordinate_votes'], [
            {'coordinate_yx': [1, 1], 'eligible_frames': 20, 'qualifying_frames': 3}
        ])
        self.assertTrue(mask[1, 1])
        self.assertEqual(mask.sum(), 1)
        self.assertEqual(evidence['statistics']['qualifying_pixel_observations'], 6)
        self.assertEqual(evidence['sources'][0]['p95'], 1)
        self.assertEqual(evidence['sources'][0]['threshold'], 10)
        self.assertEqual(evidence['sources'][0]['qualifying_pixels'], 3)
        self.assertFalse(self.compute(paths[:2])[0][4, 4])

    def test_positive_population_and_coordinate_specific_support(self):
        arrays = [np.zeros((10, 10), np.float32) for _ in range(20)]
        for array in arrays:
            array.flat[:45] = 1
        for array in arrays[:2]:
            array[6, 6] = 11
            array[6, 7] = 11
        paths = [self.frame(i, data=array) for i, array in enumerate(arrays)]
        self.frame(20, data=np.zeros((10, 10), np.uint16))
        paths.append(self.root / 'run020.tiff')
        invalid = np.zeros((10, 10), bool)
        invalid[6, 6] = True
        np.savez(str(paths[-2]) + '.validity.npz', invalid=invalid)
        mask, evidence = self.compute(paths)
        self.assertTrue(mask[6, 6])
        self.assertFalse(mask[6, 7])
        self.assertEqual(evidence['selected_coordinate_votes'][0]['eligible_frames'], 19)
        self.assertEqual(evidence['sources'][0]['positive_pixels'], 47)
        self.assertEqual(evidence['sources'][0]['eligible_pixels'], 100)
        self.assertEqual(evidence['sources'][0]['p95'], 1)
        self.assertEqual(evidence['sources'][-1]['status'], 'no_positive_population')
        self.assertEqual(evidence['statistics']['empty_positive_population_frames'], 1)
        self.assertEqual(evidence['source_content_records'][-2]['role'], 'support')

    def test_interpolated_cutoff_and_unsigned_counts_above_float_exactness(self):
        base = 2**53 + 1
        data = np.full((10, 10), base, np.uint64)
        # The positive population above this is less than five percent.
        data[0, 0] = 10 * base
        data[0, 1] = 10 * base + 1
        first = self.frame(0, data=data)
        second = self.frame(1, data=data)
        mask, _ = self.compute([first, second])
        self.assertFalse(mask[0, 0])
        self.assertTrue(mask[0, 1])

        data = np.ones((4, 5), np.uint16)
        data[-1, -2:] = [2, 21]
        paths = [self.frame(i, data=data) for i in range(2)]
        # P95 = 2.95, so a count of 21 is inside the strict cutoff.
        mask, evidence = self.compute(paths)
        self.assertEqual(evidence['sources'][0]['p95'], 2.95)
        self.assertFalse(mask.any())

    def test_pixel_state_exclusions_and_disjoint_support(self):
        first = self.frame(0, [((4, 4), 999), ((5, 5), 999), ((6, 6), 999), ((7, 7), 999)])
        second = self.frame(1, [((4, 4), 999), ((5, 5), 999), ((6, 6), 999), ((7, 7), 999)])
        invalid = np.zeros((10, 10), bool)
        imputed = invalid.copy()
        incomplete = invalid.copy()
        area = np.ones((10, 10))
        invalid[4, 4] = True
        imputed[5, 5] = True
        incomplete[6, 6] = True
        area[7, 7] = .5
        np.savez(str(first) + '.validity.npz', invalid=invalid, imputed=imputed,
                 incomplete_area_support=incomplete, spatial_area_fraction=area)
        mask, evidence = self.compute([first, second])
        self.assertFalse(mask.any())
        self.assertEqual(evidence['status'], 'clean')
        self.assertEqual(evidence['statistics']['coordinates_with_insufficient_support'], 4)

        np.savez(str(first) + '.validity.npz', invalid=np.indices((10, 10))[1] >= 5)
        np.savez(str(second) + '.validity.npz', invalid=np.indices((10, 10))[1] < 5)
        _, evidence = self.compute([first, second])
        self.assertEqual(evidence['status'], 'insufficient')
        self.assertEqual(evidence['statistics']['eligible_frames'], 2)
        self.assertEqual(evidence['statistics']['max_eligible_frames_at_coordinate'], 1)

    def test_partial_sources_and_compact_deterministic_evidence(self):
        first = self.frame(0, [((3, 4), 21)])
        corrupt = self.root / 'run001.tiff'
        corrupt.write_bytes(b'invalid TIFF')
        missing = self.root / 'run002.tiff'
        third = self.frame(3, [((3, 4), 21)])
        paths = [first, corrupt, missing, third]
        with self.assertRaises(OSError):
            self.compute(paths)
        mask, evidence = self.compute(paths, allow_partial=True)
        self.assertTrue(mask[3, 4])
        self.assertEqual(evidence['status'], 'applied')
        self.assertEqual([source['status'] for source in evidence['sources']],
                         ['eligible', 'unreadable', 'missing', 'eligible'])
        self.assertEqual(evidence['sources'][1]['sha256'], hashlib.sha256(b'invalid TIFF').hexdigest())
        self.assertEqual(len(evidence['source_content_records']), 3)
        self.assertEqual(evidence['statistics']['readable_frames'], 2)
        self.assertEqual(evidence['statistics']['missing_frames'], 1)
        self.assertEqual(evidence['statistics']['unreadable_frames'], 1)
        saved = json.dumps(evidence, sort_keys=True, allow_nan=False)
        self.assertEqual(saved, json.dumps(self.compute(paths, allow_partial=True)[1],
                                          sort_keys=True, allow_nan=False))
        verify_automatic_camera_mask_sources(json.loads(saved), paths=paths)
        with self.assertRaisesRegex(ValueError, 'selection changed'):
            verify_automatic_camera_mask_sources(evidence, paths=paths[::-1])
        mask, evidence = self.compute([first, missing], allow_partial=True)
        self.assertEqual(mask.shape, (10, 10))
        self.assertFalse(mask.any())
        self.assertEqual(evidence['status'], 'insufficient')
        empty, evidence = self.compute([missing], allow_partial=True)
        self.assertEqual(empty.shape, (0, 0))
        self.assertEqual(evidence['status'], 'insufficient')

    def test_grid_scope_and_corrected_inputs_fail_even_in_partial_mode(self):
        first = self.frame(0)
        examples = [
            (self.frame(1, data=np.ones((10, 11), np.uint16)), 'GRID_MISMATCH'),
            (self.frame(2, extratags=[(274, 'H', 1, 2, False)]), 'GRID_MISMATCH'),
            (self.frame(3, description='{"normalization_basis":{"method":"beam"}}'), 'ORIGINAL_COUNTS'),
            (self.frame(4, description='{"experiment":"exp002"}'), 'SCOPE_MISMATCH'),
            (self.frame(5, description='{"variant":"5to15"}'), 'SCOPE_MISMATCH'),
            (self.frame(6, description='{"unit":"um"}'), 'ORIGINAL_COUNTS'),
            (self.frame(7, data=np.full((10, 10), -1, np.int16)), 'ORIGINAL_COUNTS'),
        ]
        bad_validity = self.frame(8, description='{"validity_required":true}')
        np.savez(str(bad_validity) + '.validity.npz', invalid=np.zeros((10, 11), bool))
        examples.append((bad_validity, 'SOURCE_STATE_INVALID'))
        corrected = self.frame(9)
        Path(str(corrected) + '.normalization.json').write_text('{}')
        examples.append((corrected, 'ORIGINAL_COUNTS'))
        aggregate = self.root / 'exp001_sumAllRuns.tiff'
        aggregate.write_bytes(first.read_bytes())
        examples.append((aggregate, 'ORIGINAL_COUNTS'))
        for path, error in examples:
            with self.subTest(path=path.name), self.assertRaisesRegex(ValueError, error):
                self.compute([first, path], allow_partial=True)
        with self.assertRaisesRegex(ValueError, 'DUPLICATE_SOURCE'):
            self.compute([first, first])
        linked = self.root / 'linked.tiff'
        os.link(first, linked)
        with self.assertRaisesRegex(ValueError, 'DUPLICATE_SOURCE'):
            self.compute([first, linked])

    def test_partial_optional_validity_omission_and_required_validity_failure(self):
        first = self.frame(0)
        second = self.frame(1)
        support = Path(str(second) + '.validity.npz')
        support.write_bytes(b'invalid NPZ')
        with self.assertRaisesRegex(ValueError, 'SOURCE_STATE_INVALID'):
            self.compute([first, second])
        mask, evidence = self.compute([first, second], allow_partial=True)
        self.assertFalse(mask.any())
        self.assertEqual(evidence['status'], 'insufficient')
        self.assertEqual(evidence['sources'][1]['status'], 'unreadable')
        self.assertEqual(evidence['sources'][1]['unavailable_reason'], 'SOURCE_STATE_INVALID')
        self.assertEqual(evidence['sources'][1]['sidecars'][0]['sha256'],
                         hashlib.sha256(b'invalid NPZ').hexdigest())
        np.savez(support, invalid=np.zeros((3, 3), bool))
        _, evidence = self.compute([first, second], allow_partial=True)
        self.assertEqual(evidence['sources'][1]['status'], 'unreadable')
        digest = hashlib.sha256(support.read_bytes()).hexdigest()
        self.frame(1, description=json.dumps({'validity_sha256': digest}))
        with self.assertRaisesRegex(ValueError, 'SOURCE_STATE_INVALID'):
            self.compute([first, second], allow_partial=True)
        support.write_bytes(b'changed NPZ')
        with self.assertRaisesRegex(ValueError, 'SOURCE_CONTENT_CHANGED'):
            self.compute([first, second], allow_partial=True)

    def test_fits_count_units_and_native_dimensionality(self):
        try:
            from astropy.io import fits
        except ImportError:
            self.skipTest('Optional FITS dependency is unavailable.')
        paths = [self.root / f'run{index:03d}.fits' for index in range(2)]
        image = np.ones((10, 10), np.uint16)
        image[2, 3] = 11
        for path in paths:
            fits.PrimaryHDU(image, header=fits.Header({'BUNIT': 'counts'})).writeto(path)
        mask, evidence = self.compute(paths)
        self.assertTrue(mask[2, 3])
        self.assertEqual(evidence['selected_coordinates_yx'], [[2, 3]])
        fits.PrimaryHDU(image, header=fits.Header({'BUNIT': 'um'})).writeto(paths[1], overwrite=True)
        with self.assertRaisesRegex(ValueError, 'ORIGINAL_COUNTS'):
            self.compute(paths, allow_partial=True)

    def test_sources_read_once_and_stale_companions_detected(self):
        first = self.frame(0, [((3, 4), 21)])
        second = self.frame(1, [((3, 4), 21)])
        companion = Path(str(first) + '.validity.npz')
        np.savez(companion, invalid=np.zeros((10, 10), bool))
        original_open = Path.open
        reads = []

        def counting_open(path, *args, **kwargs):
            reads.append(path)
            return original_open(path, *args, **kwargs)

        with patch.object(Path, 'open', counting_open):
            _, evidence = self.compute([first, second])
            verify_automatic_camera_mask_sources(evidence, paths=[first, second])
        self.assertCountEqual(reads, [first, companion, second])

        with self.subTest('same-size changed bytes and restored mtime'):
            before = first.stat()
            payload = first.read_bytes()
            first.write_bytes(payload[:-1] + bytes([payload[-1] ^ 1]))
            os.utime(first, ns=(before.st_atime_ns, before.st_mtime_ns))
            with self.assertRaisesRegex(ValueError, 'SOURCE_CONTENT_CHANGED'):
                verify_automatic_camera_mask_sources(evidence, paths=[first, second])
        _, evidence = self.compute([first, second])
        Path(str(second) + '.metadata.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'SOURCE_CONTENT_CHANGED'):
            verify_automatic_camera_mask_sources(evidence, paths=[first, second])

    def test_symlink_companions_follow_selected_path_and_dedup_payload(self):
        first = self.frame(0, [((3, 4), 21)])
        second = self.frame(1, [((3, 4), 21)])
        alias = self.root / 'alias.tiff'
        try:
            alias.symlink_to(second)
        except (OSError, NotImplementedError):
            self.skipTest('File system does not permit test symlinks.')
        support = Path(str(alias) + '.validity.npz')
        invalid = np.zeros((10, 10), bool)
        invalid[3, 4] = True
        np.savez(support, invalid=invalid)
        np.savez(str(second) + '.validity.npz', invalid=np.zeros((10, 10), bool))

        mask, evidence = self.compute([first, alias])
        self.assertFalse(mask[3, 4])
        self.assertEqual(evidence['statistics']['qualifying_pixel_observations'], 1)
        source = evidence['sources'][1]
        self.assertEqual(source['path'], str(alias))
        self.assertEqual(source['resolved_target']['path'], str(second))
        self.assertEqual(source['sidecars'][0]['path'], str(support))
        self.assertIn({
            'role': 'support', 'path': str(support), 'sha256': hashlib.sha256(support.read_bytes()).hexdigest()
        }, evidence['source_content_records'])
        self.assertTrue(self.compute([first, second])[0][3, 4])
        with self.assertRaisesRegex(ValueError, 'DUPLICATE_SOURCE'):
            self.compute([alias, second])
        verify_automatic_camera_mask_sources(evidence, paths=[first, alias])
        verify_automatic_camera_mask_sources(json.loads(json.dumps(evidence)), paths=[first, alias])

        identical = self.root / 'identical.tiff'
        identical.write_bytes(second.read_bytes())
        alias.unlink()
        alias.symlink_to(identical)
        for stored in (evidence, json.loads(json.dumps(evidence))):
            with self.assertRaisesRegex(ValueError, 'SOURCE_CONTENT_CHANGED'):
                verify_automatic_camera_mask_sources(stored, paths=[first, alias])

    def test_alias_retarget_during_scan_fails_even_if_inode_is_unchanged(self):
        from lumacam_pipeline import automatic_camera_mask

        first = self.frame(0)
        second = self.frame(1)
        hardlink = self.root / 'hardlink.tiff'
        os.link(first, hardlink)
        alias = self.root / 'alias.tiff'
        try:
            alias.symlink_to(first)
        except (OSError, NotImplementedError):
            self.skipTest('File system does not permit test symlinks.')
        original = automatic_camera_mask._decode_image

        def redirect_first(path, content):
            if path == second:
                alias.unlink()
                alias.symlink_to(hardlink)
            return original(path, content)

        with patch.object(automatic_camera_mask, '_decode_image', side_effect=redirect_first):
            with self.assertRaisesRegex(ValueError, 'SOURCE_CONTENT_CHANGED'):
                self.compute([alias, second], allow_partial=True)

    def test_source_changed_while_later_frame_is_decoded(self):
        from lumacam_pipeline import automatic_camera_mask

        first = self.frame(0)
        second = self.frame(1)
        original = automatic_camera_mask._decode_image

        def modify_first(path, content):
            if path == second:
                Path(str(first) + '.metadata.json').write_text('{}')
            return original(path, content)

        with patch.object(automatic_camera_mask, '_decode_image', side_effect=modify_first):
            with self.assertRaisesRegex(ValueError, 'SOURCE_CONTENT_CHANGED'):
                self.compute([first, second], allow_partial=True)


if __name__ == '__main__':
    unittest.main()
