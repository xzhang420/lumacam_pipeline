"""Deterministic invented-count checks; no acquisition or proposal data."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from decimal import Decimal
from fractions import Fraction

import numpy as np
import tifffile

from lumacam_pipeline.camera_hot_pixels import (
    approve_camera_mask, inspect_camera_counts, load_camera_mask,
    preview_camera_mask, render_camera_mask, _brightness_cutoff,
)


class CameraHotPixelsTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def images(self, arrays):
        paths = []
        for index, array in enumerate(arrays):
            path = self.root / f'run{index:03d}.tiff'
            tifffile.imwrite(path, np.asarray(array, dtype=np.float64), metadata=None)
            paths.append(path)
        return paths

    def inspect(self, paths):
        return inspect_camera_counts(paths, experiment='exp001', variant='3to1000', alignment_confirmed=True)

    def preview(self, inspection, **kwargs):
        settings = dict(population='positive_only', percentile=50, multiplier=5, recurrence_percent=30)
        settings.update(kwargs)
        return preview_camera_mask(inspection, **settings)

    def series(self, n=10):
        arrays = [np.ones((6, 6)) for _ in range(n)]
        for image in arrays[:3]:
            image[1:3, 1:3] = 20
        for image in arrays:
            image[4, 4] = 30  # stationary feature: remains a separate review region
        arrays[-1][0, 5] = 1000  # one-time spike
        return self.images(arrays)

    def test_inspection_linear_percentiles_zero_and_positive_population(self):
        paths = self.images([[[0, 0], [0, 10]]])
        row = self.inspect(paths).rows[0]
        self.assertEqual(row['zero_fraction'], .75)
        self.assertEqual(row['eligible_pixels'], 4)
        self.assertAlmostEqual(row['percentiles']['all_valid']['P90'], 7)
        self.assertEqual(row['percentiles']['positive_only']['P95'], 10)

    def test_exact_three_of_ten_and_strict_brightness(self):
        paths = self.series()
        image = tifffile.imread(paths[0]); image[0, 0] = 5
        tifffile.imwrite(paths[0], image, metadata=None)
        preview = self.preview(self.inspect(paths), recurrence_percent='30.0')
        self.assertTrue(preview.candidates[1, 1])
        self.assertEqual(preview.hits[1, 1], 3)
        self.assertEqual(preview.required_hits[1, 1], 3)
        self.assertFalse(preview.candidates[0, 5])
        self.assertEqual(preview.hits[0, 0], 0)
        self.assertEqual(len(preview.regions), 2)
        self.assertEqual(preview.regions[0]['pixel_count'], 4)

    def test_decimal_brightness_tie_115_is_retained_116_exceeds(self):
        array = np.full((6, 6), 100.)
        array[0, :2] = [115, 116]
        inspection = self.inspect(self.images([array]))
        for multiplier in ('1.15', 1.15):
            with self.subTest(multiplier=repr(multiplier)):
                preview = self.preview(inspection, multiplier=multiplier, recurrence_percent=100)
                self.assertEqual(preview.statistics['thresholds'][0]['threshold'], 115)
                self.assertFalse(preview.statistics['thresholds'][0]['threshold_includes_equal_float'])
                self.assertFalse(preview.hits[0, 0])
                self.assertFalse(preview.candidates[0, 0])
                self.assertEqual(preview.hits[0, 1], 1)
                self.assertTrue(preview.candidates[0, 1])

    def test_exact_brightness_classifies_nearest_float_in_both_rounding_directions(self):
        for multiplier, quantile in [('1.15', 100.), ('0.1', 1.), ('0.3', 1.),
                                     ('1.0000000000000000000001', .1), ('1e-1000', 1.)]:
            exact = Fraction(Decimal(multiplier)) * Fraction.from_float(quantile)
            cutoff, includes_equal = _brightness_cutoff(Decimal(multiplier), quantile)
            pixels = np.array([np.nextafter(cutoff, -np.inf), cutoff, np.nextafter(cutoff, np.inf)])
            actual = (pixels >= cutoff) if includes_equal else (pixels > cutoff)
            expected = [Fraction.from_float(float(pixel)) > exact for pixel in pixels]
            np.testing.assert_array_equal(actual, expected)
        with self.assertRaisesRegex(ValueError, 'overflow'):
            _brightness_cutoff(Decimal('1e1000'), 100.)

    def test_long_decimal_percentage_is_not_rounded_to_boundary(self):
        inspection = self.inspect(self.series())
        preview = self.preview(inspection, recurrence_percent='30.00000000000000000000000000000000001')
        self.assertFalse(preview.candidates[1, 1])
        self.assertEqual(preview.required_hits[1, 1], 4)

    def test_strict_recurrence_exact_boundary_and_decimal_neighborhood(self):
        inspection = self.inspect(self.series())
        strict = self.preview(inspection, recurrence_percent='30.0', strict_recurrence=True)
        self.assertEqual(strict.required_hits[1, 1], 4)
        self.assertFalse(strict.mask[1, 1])
        below = self.preview(inspection, recurrence_percent='29.9999999999999999999999', strict_recurrence=True)
        self.assertEqual(below.required_hits[1, 1], 3)
        self.assertTrue(below.mask[1, 1])
        maximum = self.preview(inspection, recurrence_percent=100, strict_recurrence=True)
        self.assertFalse(maximum.mask.any())

    def test_frame_only_uses_same_positive_percentile_strict_tie_and_union(self):
        arrays = [np.ones((10, 10)) * 10 for _ in range(5)]
        for image in arrays[:2]: image[2, 2] = 60  # 40%: fixed under >20% rule.
        arrays[0][0, :2] = [115, 116]  # exact 11.5 x P95 boundary.
        arrays[1][0, 2] = 120
        paths = self.images(arrays)
        preview = self.preview(self.inspect(paths), percentile=95, multiplier=5, recurrence_percent=20,
                               strict_recurrence=True, single_frame_multiplier='11.5')
        self.assertTrue(preview.mask[2, 2])
        self.assertFalse(preview.mask[0, 1])
        self.assertEqual(preview.frame_only_coordinates_yx, {'0': [[0, 1]], '1': [[0, 2]]})
        self.assertEqual([row['excluded_pixels'] for row in preview.statistics['frames']], [2, 2, 1, 1, 1])
        self.assertEqual(preview.statistics['thresholds'][0]['percentile_value'], 10)
        self.assertEqual(preview.statistics['thresholds'][0]['single_frame_threshold'], 115)
        histogram = preview.statistics['histogram']
        np.testing.assert_array_equal(histogram['original'], np.add(histogram['retained'], histogram['excluded']))
        destination = self.root / 'hybrid.json'
        identity = approve_camera_mask(preview, destination)
        mask, evidence = load_camera_mask(destination, identity['camera_hot_pixel_mask_sha256'], paths=paths,
                                          experiment='exp001', variant='3to1000')
        np.testing.assert_array_equal(mask, preview.mask)
        self.assertEqual(evidence['frame_only_coordinates_yx'], preview.frame_only_coordinates_yx)

    def test_transient_only_approval_and_empty_union_support(self):
        arrays = [np.ones((10, 10)) for _ in range(5)]
        arrays[0][0, 0] = 10
        paths = self.images(arrays)
        inspection = self.inspect(paths)
        preview = self.preview(inspection, recurrence_percent=20, strict_recurrence=True,
                               single_frame_multiplier=9)
        self.assertFalse(preview.mask.any())
        self.assertEqual(preview.frame_only_coordinates_yx, {'0': [[0, 0]]})
        destination = self.root / 'transient.json'
        identity = approve_camera_mask(preview, destination)
        mask, evidence = load_camera_mask(destination, identity['camera_hot_pixel_mask_sha256'], paths=paths,
                                          experiment='exp001', variant='3to1000')
        self.assertFalse(mask.any())
        self.assertEqual(evidence['frame_only_coordinates_yx'], {'0': [[0, 0]]})
        empty_retained = self.preview(inspection, recurrence_percent=100, strict_recurrence=True,
                                      single_frame_multiplier='.5')
        with self.assertRaisesRegex(ValueError, 'empty usable support'):
            approve_camera_mask(empty_retained, self.root / 'empty-union.json')

    def test_transient_excludes_ineligible_and_is_bound_to_preview(self):
        arrays = [np.ones((10, 10)) for _ in range(5)]
        arrays[0][0, :3] = 100
        paths = self.images(arrays)
        invalid = np.zeros((10, 10), bool); invalid[0, 0] = True
        imputed = np.zeros_like(invalid); imputed[0, 1] = True
        np.savez(str(paths[0]) + '.validity.npz', invalid=invalid, imputed=imputed)
        preview = self.preview(self.inspect(paths), recurrence_percent=100, single_frame_multiplier=10)
        self.assertEqual(preview.frame_only_coordinates_yx, {'0': [[0, 2]]})
        preview.frame_only_coordinates_yx['0'].append([0, 3])
        with self.assertRaisesRegex(ValueError, 'changed'):
            approve_camera_mask(preview, self.root / 'changed-transient.json')

    def test_malformed_transient_proof_rejected_with_matching_hash(self):
        paths = self.series()
        preview = self.preview(self.inspect(paths), single_frame_multiplier=50)
        destination = self.root / 'transient-proof.json'
        approve_camera_mask(preview, destination)
        original = json.loads(destination.read_text())
        for malformed in ({'10': [[0, 0]]}, {'0': [[-1, 0]]}, {'0': [[0, 0], [0, 0]]},
                          {'0': [[4, 4]]}, {'0': [[True, 0]]}, {'0': []}):
            with self.subTest(malformed=malformed):
                value = {**original, 'frame_only_coordinates_yx': malformed}
                content = json.dumps(value).encode()
                destination.chmod(0o644); destination.write_bytes(content)
                with self.assertRaisesRegex(ValueError, 'Malformed'):
                    load_camera_mask(destination, hashlib.sha256(content).hexdigest(), paths=paths,
                                     experiment='exp001', variant='3to1000')

    def test_different_stack_lengths_same_recurrence(self):
        for n in (10, 50):
            arrays = [np.ones((5, 5)) for _ in range(n)]
            for image in arrays[:n // 5]: image[2, 2] = 20
            preview = self.preview(self.inspect(self.images(arrays)), recurrence_percent=20)
            self.assertTrue(preview.mask[2, 2])
            self.assertEqual(preview.required_hits[2, 2], n // 5)

    def test_distinct_per_coordinate_eligible_denominator_and_guard(self):
        paths = self.series()
        for path in paths[1:]:
            invalid = np.zeros((6, 6), bool); invalid[0, 0] = True
            np.savez(str(path) + '.validity.npz', invalid=invalid)
        image = tifffile.imread(paths[0]); image[0, 0] = 100
        tifffile.imwrite(paths[0], image, metadata=None)
        inspection = self.inspect(paths)
        preview = self.preview(inspection, recurrence_percent=100)
        self.assertTrue(preview.mask[0, 0])
        self.assertEqual(preview.eligible_frames[0, 0], 1)
        self.assertEqual(preview.statistics['low_coverage_candidate_pixels'], 1)
        guarded = self.preview(inspection, recurrence_percent=100, minimum_hits=2)
        self.assertFalse(guarded.mask[0, 0])
        region = preview.regions[0]
        for evidence in region['recurrence_extrema'].values():
            self.assertEqual(evidence['percent'], evidence['hits'] / evidence['eligible_frames'] * 100)

    def test_invalid_imputed_masked_and_zero_observations(self):
        paths = self.images([np.ones((4, 4)) * 10])
        masks = {}
        for name, position in [('invalid', (0, 0)), ('imputed', (0, 1)), ('masked_out', (0, 2))]:
            masks[name] = np.zeros((4, 4), bool); masks[name][position] = True
        np.savez(str(paths[0]) + '.validity.npz', **masks)
        row = self.inspect(paths).rows[0]
        self.assertEqual(row['eligible_pixels'], 13)

    def test_unavailable_zero_sparse_and_minimum_population(self):
        paths = self.images([np.zeros((10, 10)), np.pad([[100.]], ((0, 9), (0, 9)))])
        inspection = self.inspect(paths)
        all_valid = self.preview(inspection, population='all_valid', percentile=90)
        self.assertEqual([t['unavailable_reason'] for t in all_valid.statistics['thresholds']],
                         ['nonpositive_percentile', 'nonpositive_percentile'])
        self.assertFalse(all_valid.mask.any())
        self.assertTrue(all_valid.statistics['diagnostics'])
        positive = self.preview(inspection, minimum_population=2)
        self.assertEqual([t['unavailable_reason'] for t in positive.statistics['thresholds']],
                         ['empty_population', 'minimum_population'])
        self.assertTrue(positive.statistics['thresholds'][1]['diagnostics'])
        with self.assertRaisesRegex(ValueError, 'empty'):
            approve_camera_mask(positive, self.root / 'empty.json')
        self.assertFalse((self.root / 'empty.json').exists())

    def test_common_positive_frame_rescaling_preserves_votes(self):
        paths = self.series()
        original = self.preview(self.inspect(paths))
        for index, path in enumerate(paths):
            tifffile.imwrite(path, tifffile.imread(path) * (index + 1.5), metadata=None)
        rescaled = self.preview(self.inspect(paths))
        np.testing.assert_array_equal(original.candidates, rescaled.candidates)
        np.testing.assert_array_equal(original.hits, rescaled.hits)

    def test_selected_regions_conservation_and_retained_mean(self):
        inspection = self.inspect(self.series())
        selected = self.preview(inspection, regions=[1])
        self.assertEqual(selected.mask.sum(), 4)
        self.assertEqual(selected.candidates.sum(), 5)
        self.assertFalse(selected.mask[4, 4])
        histogram = selected.statistics['histogram']
        np.testing.assert_array_equal(histogram['original'], np.add(histogram['retained'], histogram['excluded']))
        self.assertEqual(sum(histogram['original']), 360)
        self.assertEqual(sum(histogram['excluded']), 40)
        self.assertEqual(histogram['edges'][0], .5)
        for frame in selected.statistics['frames']:
            self.assertEqual(frame['retained_pixels'], frame['eligible_pixels'] - frame['excluded_pixels'])
            self.assertAlmostEqual(frame['original_counts'], frame['retained_counts'] + frame['excluded_counts'])
            self.assertAlmostEqual(frame['retained_mean_counts'], frame['retained_counts'] / frame['retained_pixels'])

    def test_zero_histogram_and_no_selected_regions(self):
        arrays = [np.zeros((6, 6)) for _ in range(2)]
        for image in arrays: image[1, 1] = 100; image[2, 2] = 1
        preview = self.preview(self.inspect(self.images(arrays)), population='all_valid', percentile=0, regions=[])
        self.assertEqual(preview.statistics['histogram']['edges'][0], -.5)
        self.assertEqual(sum(preview.statistics['histogram']['original']), 72)
        self.assertFalse(preview.mask.any())

    def test_wide_integer_histogram_has_dedicated_zero_bin(self):
        array = np.zeros((6, 6)); array[1, 1] = 10000; array[2, 2] = 1
        preview = self.preview(self.inspect(self.images([array])))
        histogram = preview.statistics['histogram']
        self.assertEqual(histogram['edges'][:2], [-.5, .5])
        self.assertEqual(histogram['original'][0], 34)
        self.assertEqual(sum(histogram['original']), 36)

    def test_eight_connectivity(self):
        array = np.ones((6, 6)); array[1, 1] = 20; array[2, 2] = 20
        preview = self.preview(self.inspect(self.images([array])), recurrence_percent=100)
        self.assertEqual(len(preview.regions), 1)
        self.assertEqual(preview.regions[0]['pixels'], 2)

    def test_input_binding_alignment_duplicates_missing_and_shapes(self):
        paths = self.series()
        with self.assertRaisesRegex(ValueError, 'alignment'):
            inspect_camera_counts(paths, experiment='exp001', variant='v', alignment_confirmed=False)
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            self.inspect([paths[0], paths[0]])
        with self.assertRaises(FileNotFoundError): self.inspect([self.root / 'missing.tiff'])
        tifffile.imwrite(paths[-1], np.ones((2, 2)), metadata=None)
        with self.assertRaisesRegex(ValueError, 'shapes'): self.inspect(paths)

    def test_aggregate_negative_corrected_and_cube_rejected(self):
        for name, values in [('sumAllRuns.tiff', np.ones((2, 2))), ('negative.tiff', -np.ones((2, 2))),
                             ('cube.tiff', np.ones((3, 2, 2)))]:
            path = self.root / name; tifffile.imwrite(path, values, metadata=None, photometric='minisblack')
            with self.assertRaises(ValueError): self.inspect([path])
        path = self.root / 'corrected.tiff'
        tifffile.imwrite(path, np.ones((2, 2)), description=json.dumps({'normalization_basis': {'factor': 2}}))
        with self.assertRaisesRegex(ValueError, 'before corrections'): self.inspect([path])

    def test_fits_physical_counts_and_ambiguous_hdu(self):
        from astropy.io import fits
        path = self.root / 'counts.fits'
        fits.PrimaryHDU(np.arange(36).reshape(6, 6)).writeto(path)
        row = self.inspect([path]).rows[0]
        self.assertEqual(row['original_mean_counts'], 17.5)
        with fits.open(path, mode='update') as hdus: hdus[0].header['EXPTIME'] = 12
        self.assertEqual(self.inspect([path]).rows[0]['duration_s'], 12)
        self.assertEqual(self.preview(self.inspect([path])).statistics['frames'][0]['duration_s'], 12)
        ambiguous = self.root / 'ambiguous.fits'
        fits.HDUList([fits.PrimaryHDU(np.ones((2, 2))), fits.ImageHDU(np.ones((2, 2)))]).writeto(ambiguous)
        with self.assertRaisesRegex(ValueError, 'fits_hdu'): self.inspect([ambiguous])

    def test_trusted_duration_persists_beside_means_and_precedes_fits_fallback(self):
        paths = self.images([np.ones((6, 6))])
        with patch('lumacam_pipeline.camera_hot_pixels.image_beam_evidence',
                   return_value={'included_effective_exposure_s': 7.5}):
            self.assertEqual(self.inspect(paths).rows[0]['duration_s'], 7.5)
            stats = self.preview(self.inspect(paths)).statistics['frames'][0]
            self.assertEqual(stats['duration_s'], 7.5)
            self.assertEqual(stats['original_mean_counts'], 1)
        for invalid_duration in (True, np.bool_(True)):
            with self.subTest(invalid_duration=type(invalid_duration)):
                with patch('lumacam_pipeline.camera_hot_pixels.image_beam_evidence',
                           return_value={'exposure_duration_s': invalid_duration}):
                    self.assertIsNone(self.inspect(paths).rows[0]['duration_s'])
        from astropy.io import fits
        path = self.root / 'duration.fits'
        image = fits.PrimaryHDU(np.ones((6, 6))); image.header['EXPTIME'] = 12
        image.writeto(path)
        with patch('lumacam_pipeline.camera_hot_pixels.image_beam_evidence',
                   return_value={'included_effective_exposure_s': 7.5}):
            self.assertEqual(self.inspect([path]).rows[0]['duration_s'], 7.5)
            self.assertEqual(self.preview(self.inspect([path])).statistics['frames'][0]['duration_s'], 7.5)
        with patch('lumacam_pipeline.camera_hot_pixels.image_beam_evidence',
                   return_value={'included_effective_exposure_s': float('nan')}):
            self.assertEqual(self.inspect([path]).rows[0]['duration_s'], 12)

    def test_approval_immutable_exact_source_scope_and_preservation(self):
        paths = self.series()
        before = [path.read_bytes() for path in paths]
        preview = self.preview(self.inspect(paths), regions=[1])
        destination = self.root / 'approved.json'
        identity = approve_camera_mask(preview, destination)
        digest = identity['camera_hot_pixel_mask_sha256']
        mask, evidence = load_camera_mask(destination, digest, paths=paths, experiment='exp001', variant='3to1000')
        np.testing.assert_array_equal(mask, preview.mask)
        self.assertTrue(evidence['source_content_records'])
        self.assertNotIn('hits', evidence)
        self.assertNotIn('selected_coordinates_yx', evidence)
        self.assertNotIn('strict_recurrence', evidence['settings'])
        self.assertNotIn('single_frame_multiplier', evidence['settings'])
        self.assertNotIn('frame_only_coordinates_yx', evidence)
        self.assertEqual(destination.stat().st_mode & 0o222, 0)
        self.assertEqual(before, [path.read_bytes() for path in paths])
        with self.assertRaises(FileExistsError): approve_camera_mask(preview, destination)
        with self.assertRaisesRegex(ValueError, 'scope'):
            load_camera_mask(destination, digest, paths=paths, experiment='other', variant='3to1000')
        with self.assertRaisesRegex(ValueError, 'ordered'):
            load_camera_mask(destination, digest, paths=paths[::-1], experiment='exp001', variant='3to1000')

    def test_reopening_approval_never_decodes_images(self):
        paths = self.series()
        destination = self.root / 'approved.json'
        identity = approve_camera_mask(self.preview(self.inspect(paths)), destination)
        with patch('lumacam_pipeline.camera_hot_pixels.read_image', side_effect=AssertionError('Unexpected decode')):
            mask, _ = load_camera_mask(destination, identity['camera_hot_pixel_mask_sha256'],
                                      paths=paths, experiment='exp001', variant='3to1000')
        self.assertTrue(mask.any())

    def test_empty_retained_support_blocks_approval(self):
        paths = self.images([np.ones((4, 4))])
        preview = self.preview(self.inspect(paths), multiplier='.5')
        self.assertTrue(preview.mask.all())
        with self.assertRaisesRegex(ValueError, 'empty usable support'):
            approve_camera_mask(preview, self.root / 'all.json')
        self.assertFalse((self.root / 'all.json').exists())

    def test_stale_preview_and_changed_existing_support_block(self):
        paths = self.series()
        sidecar = Path(str(paths[0]) + '.validity.npz')
        np.savez(sidecar, invalid=np.zeros((6, 6), bool))
        inspection = self.inspect(paths)
        preview = self.preview(inspection)
        np.savez(sidecar, invalid=np.ones((6, 6), bool))
        with self.assertRaisesRegex(ValueError, 'Stale'): self.preview(inspection)
        with self.assertRaisesRegex(ValueError, 'Stale'): approve_camera_mask(preview, self.root / 'stale.json')

    def test_changed_source_sidecar_added_sidecar_and_changed_mask(self):
        for change in ('image', 'sidecar', 'artifact'):
            with self.subTest(change=change):
                paths = self.series()
                destination = self.root / f'{change}.json'
                identity = approve_camera_mask(self.preview(self.inspect(paths)), destination)
                if change == 'image': tifffile.imwrite(paths[0], np.ones((6, 6)), metadata=None)
                elif change == 'sidecar': np.savez(str(paths[0]) + '.validity.npz', invalid=np.zeros((6, 6), bool))
                else:
                    destination.chmod(0o644)
                    destination.write_text(destination.read_text() + ' ')
                with self.assertRaisesRegex(ValueError, 'Stale|SHA-256'):
                    load_camera_mask(destination, identity['camera_hot_pixel_mask_sha256'], paths=paths,
                                     experiment='exp001', variant='3to1000')
                for path in self.root.glob('*.validity.npz'): path.unlink()

    def test_changed_preview_cannot_be_approved(self):
        inspection = self.inspect(self.series())
        for field in ('mask', 'candidates', 'settings'):
            preview = self.preview(inspection)
            if field == 'settings': preview.settings['multiplier'] = '100000'
            else: getattr(preview, field)[0, 0] = True
            with self.assertRaises(ValueError):
                approve_camera_mask(preview, self.root / f'{field}.json')

    def test_malformed_mask_even_with_matching_hash_rejected(self):
        paths = self.series()
        destination = self.root / 'approved.json'
        approve_camera_mask(self.preview(self.inspect(paths)), destination)
        value = json.loads(destination.read_text()); value['selected_coordinates_yx'] = [[-1, 999]]
        content = json.dumps(value).encode(); destination.chmod(0o644); destination.write_bytes(content)
        with self.assertRaisesRegex(ValueError, 'Malformed'):
            load_camera_mask(destination, hashlib.sha256(content).hexdigest(), paths=paths,
                             experiment='exp001', variant='3to1000')

    def test_guard_parameter_validation(self):
        inspection = self.inspect(self.series())
        for kwargs in ({'minimum_hits': 1.5}, {'minimum_population': 0}, {'recurrence_percent': 0},
                       {'recurrence_percent': 101}, {'multiplier': 'NaN'}, {'multiplier': 0},
                       {'percentile': 101}, {'population': 'unknown'}, {'regions': [99]}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError): self.preview(inspection, **kwargs)
        for kwargs in ({'strict_recurrence': 1}, {'single_frame_multiplier': 0},
                       {'single_frame_multiplier': 'NaN'}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError): self.preview(inspection, **kwargs)

    def test_render_layout_shared_limits_and_high_impact_frame(self):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        paths = self.series()
        preview = self.preview(self.inspect(paths), regions=[1])
        stats = preview.statistics
        impact = max(range(10), key=lambda i: stats['frames'][i]['removed_count_fraction'])
        self.assertIn(impact, stats['display_frame_indices'])
        figures = list(render_camera_mask(preview))
        self.assertEqual(len(figures), 1 + len(stats['display_frame_indices']))
        for fig in figures[1:]:
            self.assertEqual(fig.axes[0].images[0].get_clim(), fig.axes[1].images[0].get_clim())
            self.assertIn('Reconstructed counts', fig.axes[2].get_xlabel())
            fig.canvas.draw()
        for figure in figures: plt.close(figure)


if __name__ == '__main__':
    unittest.main()
