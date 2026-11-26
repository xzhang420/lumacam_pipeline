"""Deterministic checks of the native-count target forward models."""

from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.special import chndtr, ndtr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lumacam_pipeline.exsitu_resolution import fit_target


SHAPE = (48, 54)
BOUNDS = [2, 1, 52, 47]
CENTER = (27.37, 23.78)
RADIUS = 12.2
FWHM_FACTOR = 2.3548200450309493


def synthetic(kind, sigma, *, dark=False, angle_deg=9, seed=2026, bright=1600, base=100,
              ellipse_ratio=1.0, center=CENTER, radius=RADIUS, order=12):
    """Integrate expected counts independently using finer two-axis quadrature."""
    y, x = np.indices(SHAPE, dtype=float)
    nodes, weights = np.polynomial.legendre.leggauss(order)
    response = np.zeros(SHAPE)
    angle = np.deg2rad(angle_deg)
    dx, dy = x - center[0], y - center[1]
    close = np.ones(SHAPE, dtype=bool)
    if kind == "circle":
        distance = np.hypot(dx, dy * ellipse_ratio)
        # Outside the transition, bound the omitted Gaussian tail by leaving
        # ten sigmas plus a conservative allowance for the square aperture.
        close = abs(distance - radius) < 10 * sigma + max(1.0, ellipse_ratio)
        response[~close] = distance[~close] < radius
    dx, dy = dx[close], dy[close]
    for x_offset, wx in zip(nodes / 2, weights / 2):
        for y_offset, wy in zip(nodes / 2, weights / 2):
            qx, qy = dx + x_offset, dy + y_offset
            if kind == "circle":
                distance_sq = qx**2 + (qy * ellipse_ratio)**2
                fraction = chndtr((radius / sigma)**2, 2, distance_sq / sigma**2)
            else:
                fraction = ndtr((-np.sin(angle) * qx + np.cos(angle) * qy) / sigma)
            response[close] += wx * wy * fraction
    if dark:
        response = 1 - response
    expected = base + bright * response
    if seed is None:
        return np.rint(expected).astype(np.uint32)
    return np.random.default_rng(seed).poisson(expected)


def target(kind, **options):
    return {"name": f"test {kind}", "type": kind, "bounds": BOUNDS, **options}


class TargetResolutionTests(unittest.TestCase):
    def assert_width(self, row, sigma, tolerance):
        self.assertEqual(row["status"], "ok", row)
        self.assertAlmostEqual(row["fwhm_px"], FWHM_FACTOR * sigma, delta=tolerance * FWHM_FACTOR * sigma)

    def test_circle_subpixel_fwhm_automatic_geometry_and_pixel_scale(self):
        image = synthetic("circle", 0.24)
        row, diagnostic = fit_target(image, target("circle"), pixel_size_um=3.4375)
        self.assert_width(row, 0.24, 0.08)
        self.assertEqual(row["method"], "finite_disk_gaussian_poisson")
        for key, actual in zip(("center_x", "center_y", "radius_px"), (*CENTER, RADIUS)):
            self.assertAlmostEqual(row[key], actual, delta=0.04)
        self.assertAlmostEqual(row["fwhm_um"], row["fwhm_px"] * 3.4375)
        self.assertGreater(row["fwhm_local_error_px"], 0)
        self.assertAlmostEqual(row["fwhm_local_error_px"], row["sigma_local_error_px"] * FWHM_FACTOR)
        self.assertAlmostEqual(row["fwhm_local_error_um"], row["fwhm_local_error_px"] * 3.4375)
        self.assertEqual(row["angular_coverage_deg"], 360)
        self.assertEqual(diagnostic["parameter_bounds"]["sigma_px"][0], row["sigma_min_px"])

    def test_disk_floor_against_24_point_quadrature_at_four_pixel_phases(self):
        for sigma in (0.15, 0.16, 0.18, 0.20):
            for phase_x, phase_y in ((0, 0), (0.18, 0.39), (0.51, 0.47), (0.82, 0.12)):
                with self.subTest(sigma=sigma, phase=(phase_x, phase_y)):
                    image = synthetic("circle", sigma, center=(26 + phase_x, 23 + phase_y), radius=10.07,
                                      order=24, seed=None, base=100_000, bright=2_000_000)
                    row, diagnostic = fit_target(image, target("circle"))
                    if sigma > 0.15:
                        self.assert_width(row, sigma, 0.003)
                        self.assertIsNone(row["fwhm_local_error_um"])
                    else:
                        self.assertEqual(row["status"], "failed", row)
                        self.assertIn("supported parameter bounds", row["reason"])
                        self.assertIsNone(row["fwhm_px"])
                        self.assertIsNone(row["fwhm_local_error_px"])
                        self.assertNotIn("center_x", row)
                        self.assertIn("center_x", diagnostic["candidate_parameters"])

    def test_dark_circle_declared_seed_and_fixed_seam_mask(self):
        image = synthetic("circle", 1.6, dark=True).astype(float)
        image[32, 35] = np.nan
        image[:, 18:20] = 1000000
        geometry = dict(center_x=CENTER[0] + 0.7, center_y=CENTER[1] - 0.8, radius_px=RADIUS + 0.5)
        options = target("circle", geometry=geometry, exclude_bounds=[[18, 0, 20, 48]], saturation_counts=4000)
        original = image.copy()
        row, diagnostic = fit_target(image, options)
        self.assert_width(row, 1.6, 0.06)
        self.assertIsNone(row["fwhm_um"])
        self.assertEqual(row["geometry_source"], "declared seed")
        np.testing.assert_array_equal(image, original)
        np.testing.assert_array_equal(diagnostic["observed"][diagnostic["mask"]], diagnostic["counts"])
        np.testing.assert_array_equal(diagnostic["expected"][diagnostic["mask"]], diagnostic["predicted"])
        self.assertFalse(diagnostic["mask"][:, 16:18].any())
        self.assertFalse(diagnostic["mask"][31, 33])
        self.assertTrue(np.isnan(diagnostic["residual"][~diagnostic["mask"]]).all())
        self.assertEqual(row["n_pixels"], diagnostic["mask"].sum())
        self.assertEqual(row["total_counts"], diagnostic["counts"].sum())

    def test_edge_ordinary_and_subpixel_width_with_both_polarities(self):
        for sigma, dark in ((1.6, False), (0.32, True)):
            with self.subTest(sigma=sigma):
                image = synthetic("edge", sigma, angle_deg=83, dark=dark)
                row, _ = fit_target(image, target("edge"))
                self.assert_width(row, sigma, 0.08)
                self.assertAlmostEqual(row["angle_deg"], 83, delta=0.15)
                self.assertAlmostEqual(row["slant_deg"], 7, delta=0.15)
                self.assertLess(row["phase_max_gap_px"], 0.10)
                self.assertEqual(row["method"], "slanted_edge_gaussian_poisson")

    def test_edge_rejects_axis_and_diagonal_sampling(self):
        for angle in (0, 45, 90):
            with self.subTest(angle=angle):
                image = synthetic("edge", 1.0, angle_deg=angle)
                row, diagnostic = fit_target(image, target("edge", geometry={"point": CENTER, "angle_deg": angle}))
                self.assertEqual(row["status"], "failed", row)
                self.assertIn("slanted-edge sampling", row["reason"])
                self.assertIsNone(row["fwhm_px"])
                self.assertIsNone(row["fwhm_local_error_px"])
                self.assertNotIn("angle_deg", row)
                self.assertNotIn("point_x", row)
                self.assertIn("angle_deg", diagnostic["candidate_parameters"])
                self.assertIn("expected", diagnostic)

    def test_empty_and_noisy_flat_counts_return_no_width(self):
        rng = np.random.default_rng(62409)
        for image in (np.zeros(SHAPE), np.full(SHAPE, 5), rng.poisson(6, SHAPE), rng.poisson(1600, SHAPE)):
            for kind in ("circle", "edge"):
                with self.subTest(kind=kind, counts=image.sum()):
                    row, _ = fit_target(image, target(kind))
                    self.assertEqual(row["status"], "failed", row)
                    self.assertTrue(row["reason"])
                    self.assertIsNone(row["fwhm_px"])
                    self.assertIsNone(row["fwhm_um"])

    def test_circle_width_requires_two_supported_plateaus(self):
        image = synthetic("circle", 3.8)
        row, diagnostic = fit_target(image, target("circle", geometry={"center_x": CENTER[0],
                                   "center_y": CENTER[1], "radius_px": RADIUS}))
        self.assertEqual(row["status"], "failed")
        self.assertIn("insufficient support for both count plateaus", row["reason"])
        self.assertIsNone(row["fwhm_px"])
        self.assertIn("expected", diagnostic)

    def test_non_native_data_saturation_and_invalid_scale(self):
        image = synthetic("edge", 1.0)
        for sample, options, scale, message in (
            (image - image.max(), target("edge"), None, "nonnegative integer"),
            (image / 3, target("edge"), None, "nonnegative integer"),
            (image, target("edge", saturation_counts=1200), None, "saturation threshold"),
            (image, target("edge"), float("inf"), "pixel_size_um"),
            (image, target("edge", bounds=[0, 0, 100, 200]), None, "window inside"),
        ):
            with self.subTest(message=message):
                row, _ = fit_target(sample, options, pixel_size_um=scale)
                self.assertEqual(row["status"], "failed")
                self.assertIn(message, row["reason"])
                self.assertIsNone(row["fwhm_px"])

    def test_misspecified_circle_model_warns_with_diagnostic_residuals(self):
        image = synthetic("circle", 1.5, ellipse_ratio=1.16)
        row, diagnostic = fit_target(image, target("circle"))
        self.assertEqual(row["status"], "review", row)
        self.assertGreater(row["max_group_deviance_residual"], 5)
        self.assertIsNotNone(row["fwhm_px"])
        self.assertIn("structured transition residuals", row["reason"])
        self.assertEqual(diagnostic["observed"].shape, diagnostic["expected"].shape)


if __name__ == "__main__":
    unittest.main()
