"""Known-answer native-grid OB footprint and blocked validation cases."""
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from lumacam_pipeline.ob_footprint import ReferencePosition, build_footprint, load_recipe, parse_recipe
from lumacam_pipeline.time_contract import ContractError


SHAPE = (242, 258)
CIRCLE = {"x": 124., "y": 115., "radius": 86.}
Y, X = np.ogrid[:SHAPE[0], :SHAPE[1]]
RADIUS = np.hypot(X - CIRCLE["x"], Y - CIRCLE["y"])
ANGLE = np.mod(np.arctan2(Y - CIRCLE["y"], X - CIRCLE["x"]), 2 * np.pi)
TRUSTED_RADIUS = CIRCLE["radius"] - 1.


def position(acquisition_id="first", *, circle=None, supplemental=False):
    declaration = {
        "acquisition_id": acquisition_id,
        "circle": dict(CIRCLE if circle is None else circle),
        "guard_px": 1.,
        "filter_radius_px": 0.,
        "edge_evidence": "Synthetic point samples with a one-pixel guard.",
        "basis_id": "same foil response on the same dose and detector scale",
    }
    if supplemental:
        declaration.update(
            source_dir=acquisition_id,
            equivalence_evidence="Known same reference material, optics, detector and illumination.",
            component_moved="Reference foil only",
            cell_opened_or_reclamped=False,
        )
    return declaration


def draft(mode="measured"):
    source = {
        "version": 1,
        "mode": mode,
        "grid_shape": list(SHAPE),
        "registration_evidence": "All arrays use unchanged native detector columns and rows.",
        "primary": position(),
        "target": {"circle": {"x": CIRCLE["x"] + 6, "y": CIRCLE["y"] + 2, "radius": 114.}},
    }
    if mode == "union":
        source["additional"] = [position("shifted", circle={**CIRCLE, "x": 159., "y": 133.}, supplemental=True)]
        source["overlap"] = {
            "block_y": 3, "block_x": 3, "buffer_px": 2, "min_overlap_pixels": 500,
            "min_blocks": 30, "equivalence_margin": .032, "dose_relative_uncertainty": .001,
            "max_directional_residual": .024, "confidence": .95, "resamples": 400,
            "seed": 173, "reference_uniformity_evidence": "Spectrally matched synthetic foil on both placements.",
        }
    if mode == "rim":
        source["continuous_illumination_evidence"] = "One illuminated synthetic detector segment."
        source["rim"] = {
            "sectors": 8, "distance_edges_px": [22.], "block_y": 1, "block_x": 1, "buffer_px": 1,
            "donor_width_px": 10., "min_donor_blocks": 30, "min_validation_blocks": 20,
            "min_validation_fraction": .6, "min_donor_mean": 5., "max_donor_cv": .06,
            "max_abs_bias": .025, "max_tail_error": .095, "max_directional_residual": .045,
            "confidence": .95, "resamples": 650, "seed": 72, "dose_relative_uncertainty": .002,
            "edge_and_additive_evidence": "A conservative synthetic guard and zero additive response.",
        }
    return source


def ref(acquisition_id="first", frames=None, *, masks=None, groups=None, target=10., frame_ids=None):
    if frames is None:
        frames = (np.where(RADIUS <= CIRCLE["radius"], 100., 250.),)
    if frame_ids is None:
        frame_ids = tuple(f"{acquisition_id}/{i}" for i in range(len(frames)))
    dose_evidence = {
        "target": target,
        "common_basis_id": "synthetic measured dose",
        "estimated_dose": False,
        "frames": [{"source": name, "dose": 1., "verification": "verified_measured"} for name in frame_ids],
    }
    return ReferencePosition(acquisition_id, tuple(frames), frame_ids, masks, groups, dose_evidence)


def run(settings, primary=None, **kwargs):
    return build_footprint(parse_recipe(settings, Path.cwd()), primary or ref(), **kwargs)


class FootprintGeometryTests(unittest.TestCase):
    def test_detector_coordinates_target_mask_exclusion_and_mixed_blocks(self):
        source = draft()
        source["primary"]["filter_radius_px"] = 1.
        inside = RADIUS <= TRUSTED_RADIUS - 1
        image = np.where(inside, np.broadcast_to(20. + X, SHAPE), 60000.)
        image[114, 123] = 0.  # retain the acquired zero in a complete 2×2 mean
        valid = np.ones(SHAPE, bool)
        valid[118, 122] = False
        with tempfile.TemporaryDirectory() as temp:
            temp = Path(temp)
            target = np.ones(SHAPE, bool)
            target[111, 124] = False
            exclusion = np.zeros(SHAPE, bool)
            exclusion[116, 125] = True
            np.save(temp / "target.npy", target)
            np.save(temp / "exclusion.npy", exclusion)
            source["target"] = {"mask": "target.npy"}
            source["exclusion_mask"] = "exclusion.npy"
            stored = temp / "recipe.json"
            stored.write_text(json.dumps(source))
            recipe = load_recipe(stored)
            result = build_footprint(recipe, ref(frames=(image,), masks=(valid,)), bin_y=2, bin_x=2)
            self.assertEqual(set(recipe.input_paths), {stored, temp / "target.npy", temp / "exclusion.npy"})
        self.assertTrue(result.measured[114, 123])
        self.assertTrue(result.measured[114, 122])
        self.assertEqual(result.denominator[114, 123], result.denominator[114, 122])
        self.assertLess(result.denominator[114, 123], 150.)
        self.assertFalse(result.measured[111, 124])
        self.assertTrue(result.unsupported[116, 125])
        self.assertTrue(result.unsupported[118, 122])
        self.assertTrue(result.measured[118, 123])
        self.assertEqual(result.denominator[118, 123], np.float32(result.diagnostics["measured_preparation"]["global_positive_mean"]))
        self.assertFalse(result.measured[115, 209])  # filter margin excludes r=85
        self.assertTrue(result.maps["primary_guard"][115, 209])
        self.assertGreater(np.count_nonzero(result.maps["primary_trusted"]), 20000)
        self.assertEqual(result.diagnostics["positions"][0]["trusted_zero_observations"], 1)
        np.testing.assert_array_equal(result.denominator[result.measured], result.measured_control[result.measured])
        with self.assertRaisesRegex(ContractError, "GRID_MISMATCH"):
            build_footprint(recipe, ref(frames=(image.T,)))

    def test_geometry_tiff_requires_native_orientation(self):
        import tifffile

        source = draft()
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "target.tiff"
            tifffile.imwrite(path, np.ones(SHAPE, np.uint8), extratags=[(274, "H", 1, 6, False)])
            source["target"] = {"mask": path.name}
            with self.assertRaisesRegex(ContractError, "native.*orientation"):
                parse_recipe(source, temp)

    def test_floor_saved_from_trusted_only_and_legacy_difference(self):
        source = draft()
        native = np.broadcast_to(np.where(X < 125, 10., 20.), SHAPE)
        observed = np.where(RADIUS <= TRUSTED_RADIUS, native, 500.)
        result = run(source, ref(frames=(observed,)), clip_roi={"x0": 151, "y0": 115, "r0": 5.},
                     clip_percentile=5., legacy_control=np.full(SHAPE, 500.))
        self.assertTrue(np.all(result.denominator[result.measured] == 20.))
        self.assertEqual(result.diagnostics["measured_preparation"]["percentile_floor"], 20.)
        self.assertEqual(result.diagnostics["off_mode_overlap_comparison"]["changed_pixels"], result.measured.sum())
        with self.assertRaisesRegex(ContractError, "CLIP_OUTSIDE_SUPPORT"):
            run(source, clip_roi={"x": 213, "y": 115, "radius": 5}, clip_percentile=5.)

    def test_empty_measured_target_has_no_published_denominator(self):
        source = draft()
        source["target"] = {"circle": {"x": 245., "y": 225., "radius": 3.}}
        output = run(source)
        self.assertFalse(output.measured.any())
        self.assertTrue(output.unsupported.any())
        self.assertTrue(np.isnan(output.denominator).all())
        self.assertIn("Original footprint mean is unavailable", output.diagnostics["warnings"][0])
        with self.assertRaisesRegex(ContractError, "at least one additional"):
            settings = draft("union")
            settings["additional"] = []
            parse_recipe(settings, Path.cwd())


class FootprintUnionTests(unittest.TestCase):
    def test_minimum_overlap_excludes_pixels_without_common_positive_observations(self):
        settings = draft("union")
        settings["overlap"]["min_overlap_pixels"] = 400
        sparse = np.where((X % 18 == 0) & (Y % 18 == 0), 100., 0.)
        result = run(settings, ref(frames=(sparse,)), additional=(ref("shifted", (sparse,)),))
        pair = result.diagnostics["overlap"]["pairs"][0]
        self.assertGreater(pair["overlap_pixels"], 400)
        self.assertLess(pair["tests"][0]["usable_overlap_pixels"], 400)
        self.assertEqual(pair["tests"][0]["status"], "insufficient_positive_overlap_pixels")
        np.testing.assert_array_equal(result.measured, result.first_measured)

    def test_measured_union_uses_native_placements_and_equal_frame_weights(self):
        source = draft("union")
        shifted = source["additional"][0]["circle"]
        second_radius = np.hypot(X - shifted["x"], Y - shifted["y"])
        # Known detector-fixed two-level gain and unrelated exterior values.
        field = np.broadcast_to(100. + 22 * (Y >= 128), SHAPE)
        p = ref(frames=(np.where(RADIUS <= 86., field, 5.), np.where(RADIUS <= 86., field, 50.)))
        s = ref("shifted", (np.where(second_radius <= 86., field + 2., 8888.),))
        result = run(source, p, additional=(s,))
        first = RADIUS <= 85.
        second = second_radius <= 85.
        expected = (first | second) & result.target
        np.testing.assert_array_equal(result.measured, expected)
        np.testing.assert_array_equal(result.first_measured, first & result.target)
        np.testing.assert_array_equal(result.maps["contributors"], 2 * first.astype(int) + second)
        high_overlap = result.target & first & second & (Y >= 128)
        np.testing.assert_allclose(result.denominator[high_overlap], 122. + 2 / 3., rtol=1e-7)
        np.testing.assert_array_equal(result.first_measured_control[high_overlap], 122.)
        self.assertEqual(result.diagnostics["overlap"]["status"], "passed")
        self.assertEqual(result.diagnostics["admitted_positions"], ["first", "shifted"])
        synthetic_thickness = np.broadcast_to(np.where(X < 144, .15, 1.8), SHAPE)
        # Area means on different physical footprints differ.  A ratio of
        # intensity sums weights the spatially heterogeneous detector response.
        synthetic_thickness = synthetic_thickness + .1 * (Y >= 128)
        effective_sample = result.denominator * synthetic_thickness
        ratios = effective_sample[result.measured] / result.denominator[result.measured]
        measured_area_mean = synthetic_thickness[result.measured].mean()
        np.testing.assert_allclose(ratios.mean(), measured_area_mean)
        self.assertGreater(abs(measured_area_mean - synthetic_thickness[result.first_measured].mean()), .1)
        self.assertGreater(abs(measured_area_mean - effective_sample[result.measured].sum() / result.denominator[result.measured].sum()), .0001)

    def test_contact_dose_disconnection_lost_and_repeat_disagreement_withhold_union(self):
        source = draft("union")
        p = ref()
        first_only = run(draft(), p)
        constant = np.full(SHAPE, 100.)
        scenarios = [
            ("contact", source, (ref("shifted", (constant * 1.2,)),), "inconsistent_overlap"),
            ("dose", source, (ref("shifted", (constant,), target=12.),), "supplemental_source_rejected"),
            ("lost", source, (), "supplemental_source_rejected"),
            ("repeat_cancels", source, (ref("shifted", (constant * .9, constant * 1.1), groups=("repeat1", "repeat2")),),
             "inconsistent_overlap"),
            ("wrong_grid", source, (ref("shifted", (constant.T,)),), "supplemental_source_rejected"),
        ]
        distant = deepcopy(source)
        distant["additional"][0]["circle"] = {"x": 257., "y": 240., "radius": 22.}
        first = ref(frames=(constant,))
        scenarios.append(("no_overlap", distant, (ref("shifted", (constant,)),), "disconnected_or_insufficient_overlap"))
        for label, setting, sources, status in scenarios:
            with self.subTest(label=label):
                result = run(setting, first if label == "no_overlap" else p, additional=sources)
                self.assertEqual(result.diagnostics["overlap"]["status"], status)
                np.testing.assert_array_equal(result.measured, first_only.measured)
                np.testing.assert_array_equal(result.denominator, first_only.denominator)

    def test_connected_chain_and_inconsistent_closed_overlap_loop(self):
        source = draft("union")
        source["primary"]["circle"] = {"x": 50., "y": 105., "radius": 54.}
        source["additional"][0]["circle"] = {"x": 126., "y": 105., "radius": 54.}
        source["additional"].append(position("third", circle={"x": 202., "y": 105., "radius": 54.}, supplemental=True))
        source["overlap"]["min_overlap_pixels"] = 350
        constant = np.full(SHAPE, 100.)
        third, shifted = ref("third", (constant,)), ref("shifted", (constant,))
        chain = run(source, ref(frames=(constant,)), additional=(shifted, third))
        self.assertEqual(chain.diagnostics["overlap"]["status"], "passed")
        self.assertEqual([row["status"] for row in chain.diagnostics["overlap"]["pairs"]],
                         ["passed", "disjoint", "passed"])
        self.assertEqual(len(chain.diagnostics["admitted_positions"]), 3)
        source["primary"]["circle"] = {"x": 70., "y": 45., "radius": 59.}
        source["additional"][0]["circle"] = {"x": 172., "y": 45., "radius": 59.}
        source["additional"][1]["circle"] = {"x": 121., "y": 133., "radius": 59.}
        source["overlap"].update(block_y=2, block_x=2, buffer_px=1, min_overlap_pixels=90, min_blocks=8,
                                 equivalence_margin=.025, max_directional_residual=.025)
        first_disk = np.hypot(X - 70., Y - 45.) <= 58.
        second_disk = np.hypot(X - 172., Y - 45.) <= 58.
        last_field = np.where(first_disk, 98., np.where(second_disk, 104., 100.))
        loop = run(source, ref(frames=(constant,)),
                   additional=(ref("shifted", (constant * 1.02,)), ref("third", (last_field,))))
        self.assertEqual([row["status"] for row in loop.diagnostics["overlap"]["pairs"]], ["passed"] * 3)
        self.assertEqual(loop.diagnostics["overlap"]["status"], "inconsistent_overlap")
        self.assertEqual(loop.diagnostics["overlap"]["loops"][0]["status"], "cycle_residual_failed")
        self.assertEqual(loop.diagnostics["admitted_positions"], ["first"])

    def test_cumulative_drift_and_unverified_intersecting_pair_withhold_union(self):
        source = draft("union")
        source["primary"]["circle"] = {"x": 50., "y": 105., "radius": 54.}
        source["additional"][0]["circle"] = {"x": 126., "y": 105., "radius": 54.}
        source["additional"].append(position("third", circle={"x": 202., "y": 105., "radius": 54.}, supplemental=True))
        source["overlap"].update(min_overlap_pixels=350, equivalence_margin=.05)
        uniform = np.ones(SHAPE)
        primary = ref(frames=(uniform * 100.,))
        p1 = ref("shifted", (uniform * 103.,))
        p2 = ref("third", (uniform * 106.,))
        result = run(source, primary, additional=(p1, p2))
        overlap = result.diagnostics["overlap"]
        self.assertEqual([pair["status"] for pair in overlap["pairs"]], ["passed", "disjoint", "passed"])
        self.assertEqual(overlap["status"], "cumulative_scale_drift_failed")
        path = next(item for item in overlap["scale_paths"] if item["positions"] == ["first", "third"])
        self.assertEqual(path["tree_path"], ["first", "shifted", "third"])
        self.assertAlmostEqual(path["relative_scale_difference"], .06)
        self.assertGreater(path["relative_scale_spread_upper"], .06)
        np.testing.assert_array_equal(result.measured, result.first_measured)

        source["overlap"]["dose_relative_uncertainty"] = .012
        p1 = ref("shifted", (uniform * 102.,))
        p2 = ref("third", (uniform * 104.,))
        result = run(source, primary, additional=(p1, p2))
        self.assertEqual(result.diagnostics["overlap"]["status"], "cumulative_scale_drift_failed")
        path = next(item for item in result.diagnostics["overlap"]["scale_paths"]
                    if item["positions"] == ["first", "third"])
        self.assertAlmostEqual(path["relative_scale_difference"], .04)
        self.assertGreater(path["relative_scale_spread_upper"], .05)

        source["additional"][1]["circle"]["x"] = 153.
        result = run(source, primary, additional=(ref("shifted", (uniform * 100.,)), ref("third", (uniform * 100.,))))
        overlap = result.diagnostics["overlap"]
        self.assertEqual(overlap["status"], "unverified_intersecting_pair")
        self.assertEqual([pair["status"] for pair in overlap["pairs"]],
                         ["passed", "insufficient_overlap_pixels", "passed"])
        self.assertGreater(overlap["pairs"][1]["overlap_pixels"], 0)

    def test_missing_overlap_dose_bound_preserves_primary(self):
        source = draft("union")
        del source["overlap"]["dose_relative_uncertainty"]
        counts = np.full(SHAPE, 100.)
        result = run(source, ref(frames=(counts,)), additional=(ref("shifted", (counts,)),))
        self.assertEqual(result.diagnostics["overlap"]["status"], "dose_relative_uncertainty_missing")
        self.assertEqual(result.diagnostics["admitted_positions"], ["first"])
        self.assertTrue(result.measured.any())
        np.testing.assert_array_equal(result.measured, result.first_measured)
        self.assertTrue(any("requires a declared relative dose uncertainty" in text for text in result.diagnostics["warnings"]))

    def test_minimum_overlap_area_only_uses_actual_buffered_test_blocks(self):
        source = draft("union")
        source["overlap"].update(block_y=2, block_x=2, buffer_px=10, min_overlap_pixels=1000)
        pair_frame = np.full(SHAPE, 100.)
        result = run(source, ref(frames=(pair_frame,)), additional=(ref("shifted", (pair_frame,)),))
        overlap = result.diagnostics["overlap"]
        pair = overlap["pairs"][0]
        self.assertGreater(pair["overlap_pixels"], 1000)
        self.assertLess(pair["tests"][0]["usable_overlap_pixels"], 1000)
        self.assertEqual(pair["tests"][0]["status"], "insufficient_positive_overlap_pixels")
        self.assertEqual(overlap["status"], "unverified_intersecting_pair")

    def test_foil_fixed_gradient_is_detected_after_real_placement_change(self):
        source = draft("union")
        shifted = source["additional"][0]["circle"]
        primary_field = np.broadcast_to(100. + .06 * (X - CIRCLE["x"]), SHAPE)
        transverse_gradient = .06 * (X - shifted["x"]) + .09 * (Y - shifted["y"])
        second_field = 100. + transverse_gradient
        # Deliberately loosen only the equivalence margin so the directional
        # check has to identify the incompatible field.
        source["overlap"]["equivalence_margin"] = .20
        source["overlap"]["max_directional_residual"] = .015
        result = run(source, ref(frames=(primary_field,)), additional=(ref("shifted", (second_field,)),))
        self.assertEqual(result.diagnostics["overlap"]["status"], "inconsistent_overlap")
        test = result.diagnostics["overlap"]["pairs"][0]["tests"][0]
        self.assertEqual(test["status"], "directional_residual_failed")
        self.assertGreater(abs(test["directional_residual_spans"]["y"]), .015)


class FootprintRimTests(unittest.TestCase):
    def test_flat_rim_spatial_holdout_distance_and_floor_are_separate(self):
        source = draft("rim")
        image = np.where(RADIUS <= 86., 100., 10000.)
        image[RADIUS < 39.] = 200.
        # Measured positive-mean floor rises above the prediction of the
        # unmodified adjacent donor response in every direction.
        result = run(source, ref(frames=(image,)), bin_y=2, bin_x=2)
        self.assertGreater(result.estimated.sum(), 8000)
        self.assertFalse((result.measured & result.estimated).any())
        self.assertFalse((result.estimated & result.maps["primary_guard"]).any())
        self.assertTrue((result.maps["rim_reach_px"][result.estimated] <= 22.).all())
        self.assertTrue((RADIUS[result.estimated] > 87.).all())
        self.assertTrue((RADIUS[result.estimated] <= 107.).all())
        self.assertGreater(result.diagnostics["measured_preparation"]["global_positive_mean"], 100.)
        np.testing.assert_array_equal(result.denominator[result.estimated], 100.)
        np.testing.assert_array_equal(result.measured_control[result.measured], result.denominator[result.measured])
        self.assertFalse((result.maps["rim_holdout_training_donor_pixels"] & result.maps["rim_holdout_pixels"]).any())
        self.assertEqual(result.diagnostics["rim"]["independent_reference_status"], "no_independent_reference_declared")
        self.assertFalse(result.externally_checked.any())

    def test_explicit_guard_excludes_edge_blur_and_additive_halo(self):
        source = draft("rim")
        edge_width = 3.8
        soft_edge = 100. / (1. + np.exp((RADIUS - 86.) / .55))
        additive_halo = 120. * np.exp(-((RADIUS - 86.) / 1.3) ** 2)
        observations = np.where(RADIUS <= 86. - edge_width, 100., soft_edge + additive_halo)
        insufficient_guard = run(source, ref(frames=(observations,)))
        self.assertFalse(insufficient_guard.estimated.any())
        source["primary"]["guard_px"] = 4.
        source["primary"]["edge_evidence"] = "Synthetic transition measured to about four pixels on each side."
        matched_guard = run(source, ref(frames=(observations,)))
        self.assertTrue(matched_guard.estimated.any())
        self.assertTrue((RADIUS[matched_guard.estimated] > 90.).all())
        np.testing.assert_array_equal(matched_guard.denominator[matched_guard.estimated], 100.)

    def test_hidden_boundary_step_sign_and_directional_rejection(self):
        source = draft("rim")
        affected_sector = (ANGLE >= np.pi / 4) & (ANGLE < np.pi / 2)
        step = affected_sector & (RADIUS >= 66.) & (RADIUS <= 73.)
        p = ref(frames=(np.where(step, 130., 100.),))
        result = run(source, p)
        row = next(row for row in result.diagnostics["rim"]["strata"] if row["sector"] == 1)
        self.assertEqual(row["status"], "absolute_bias_bound_failed")
        self.assertLess(row["holdout"]["signed_relative_denominator_bias"], 0)
        self.assertGreater(row["holdout"]["signed_inverse_denominator_bias"], 0)
        self.assertFalse((result.estimated & affected_sector).any())
        self.assertTrue((result.estimated & ~affected_sector).any())

    def test_external_step_escapes_internal_holdout_and_is_detected_by_independent_input(self):
        source = draft("rim")
        source["validation"] = position("independent", circle={**CIRCLE, "radius": 210.}, supplemental=True)
        exterior = RADIUS > 87.
        affected = (ANGLE >= np.pi / 4) & (ANGLE < np.pi / 2)
        actual = np.where(exterior & affected, 155., 100.)
        model = ref(frames=(actual,))
        only = run(source, model)
        validation = ref("independent", (actual,))
        checked = run(source, model, validation=validation)
        self.assertGreater((only.estimated & affected).sum(), 500)
        np.testing.assert_array_equal(only.estimated, checked.estimated)
        self.assertFalse((checked.externally_checked & affected).any())
        self.assertGreater((checked.externally_checked & ~affected).sum(), 1000)
        conflict = next(row for row in checked.diagnostics["rim"]["strata"]
                        if (row["sector"], row["stratum"]) == (1, 0))
        self.assertEqual(conflict["status"], "passed")
        evidence = conflict["independent_validation"]
        self.assertEqual(evidence["status"], "absolute_bias_bound_failed")
        self.assertEqual(evidence["dose_classification"], "contradicted")
        self.assertGreater(evidence["inverse_denominator_abs_bias_lower_for_best_dose"],
                           source["rim"]["max_abs_bias"])
        self.assertEqual(evidence["contradicted_blocks"], evidence["observed_blocks"])
        contradicted = checked.causes["rim_witness_contradicted_block"]
        self.assertEqual(contradicted.sum(), evidence["contradicted_pixels"])
        self.assertFalse((contradicted & ~affected).any())
        self.assertFalse((contradicted & checked.causes["rim_witness_unconfirmed_block"]).any())
        duplicate = ref("independent", (actual,), frame_ids=model.frame_ids)
        rejected = run(source, model, validation=duplicate)
        self.assertEqual(rejected.diagnostics["rim"]["independent_reference_status"], "source_or_acquisition_group_not_independent")
        self.assertFalse(rejected.externally_checked.any())
        np.testing.assert_array_equal(rejected.estimated, only.estimated)

    def test_external_reference_admission_requires_measured_matching_independent_dose(self):
        source = draft("rim")
        source["validation"] = position("independent", circle={**CIRCLE, "radius": 210.}, supplemental=True)
        flat = np.full(SHAPE, 100.)
        primary = ref(frames=(flat,), groups=("primary-run",))
        witness = ref("independent", (flat,), groups=("witness-run",))
        eligible = run(source, primary, validation=witness)
        self.assertEqual(eligible.diagnostics["rim"]["independent_reference_status"],
                         "eligible_for_independent_comparison")
        self.assertGreater(eligible.externally_checked.sum(), 0)

        def with_frame_evidence(**override):
            evidence = deepcopy(witness.dose_evidence)
            evidence["frames"][0].update(override)
            return replace(witness, dose_evidence=evidence)

        wrong_geometry = deepcopy(source)
        wrong_geometry["validation"]["basis_id"] = "different effective foil response"
        nominal_only = "unverified_common_reference_or_dose_basis"
        reused = "source_or_acquisition_group_not_independent"
        cases = (
            ("estimated", source, replace(witness, dose_evidence={**witness.dose_evidence, "estimated_dose": True}),
             "estimated_dose"),
            ("attested_only", source, with_frame_evidence(verification="legacy_count_window_attestation"), nominal_only),
            ("nonpositive_dose", source, with_frame_evidence(dose=0.), nominal_only),
            ("zero_observation", source, replace(witness, frames=(np.zeros(SHAPE),)), "no_acquired_positive_trusted_reference"),
            ("target_mismatch", source, replace(witness, dose_evidence={**witness.dose_evidence, "target": 11.}),
             "failed_dose_equivalence"),
            ("monitor_mismatch", source, replace(witness, dose_evidence={**witness.dose_evidence, "common_basis_id": "other"}),
             "failed_dose_equivalence"),
            ("geometry_basis_mismatch", wrong_geometry, witness, nominal_only),
            ("copy_primary", source, replace(witness, frame_ids=primary.frame_ids), reused),
            ("copy_primary_group", source, replace(witness, acquisition_groups=primary.acquisition_groups), reused),
        )
        for label, settings, candidate, expected in cases:
            with self.subTest(label=label):
                rejected = run(settings, primary, validation=candidate)
                self.assertEqual(rejected.diagnostics["rim"]["independent_reference_status"], expected)
                self.assertEqual(rejected.diagnostics["counts"]["externally_checked"], 0)
                np.testing.assert_array_equal(rejected.estimated, eligible.estimated)

        union = draft("union")
        source.update(additional=union["additional"], overlap=union["overlap"])
        supplemental = ref("shifted", (flat,), groups=("shifted-run",))
        independent = run(source, primary, additional=(supplemental,), validation=witness)
        self.assertEqual(independent.diagnostics["overlap"]["status"], "passed")
        self.assertGreater(independent.externally_checked.sum(), 0)
        copied = replace(witness, frame_ids=supplemental.frame_ids)
        for secondary in (supplemental, replace(supplemental, dose_evidence={**supplemental.dose_evidence, "target": 12.})):
            rejected = run(source, primary, additional=(secondary,), validation=copied)
            self.assertEqual(rejected.diagnostics["rim"]["independent_reference_status"], reused)
            self.assertEqual(rejected.diagnostics["counts"]["externally_checked"], 0)

    def test_witness_distinguishes_robust_ambiguous_and_irreconcilable_dose_scale(self):
        source = draft("rim")
        source["validation"] = position("independent", circle={**CIRCLE, "radius": 210.}, supplemental=True)
        source["rim"].update(dose_relative_uncertainty=.035, max_abs_bias=.05, max_tail_error=.05)
        flat = np.full(SHAPE, 100.)
        primary = ref(frames=(flat,))
        outputs = {}
        for comparison, ratio in (("robustly_within_tolerance", 1.), ("unconfirmed", 1.02), ("contradicted", 1.55)):
            with self.subTest(comparison=comparison):
                result = run(source, primary, validation=ref("independent", (flat * ratio,)))
                outputs[comparison] = result
                own = result.diagnostics["rim"]["strata"][0]["independent_validation"]
                self.assertGreater(own["observed_blocks"], 200)
                self.assertEqual(own["dose_classification"], comparison)
        eligible = outputs["robustly_within_tolerance"]
        ambiguous = outputs["unconfirmed"]
        contradicted = outputs["contradicted"]
        self.assertGreater(eligible.externally_checked.sum(), 1000)
        self.assertFalse(ambiguous.externally_checked.any())
        self.assertFalse(contradicted.externally_checked.any())
        np.testing.assert_array_equal(ambiguous.causes["rim_witness_unconfirmed_block"], eligible.externally_checked)
        self.assertFalse(ambiguous.causes["rim_witness_contradicted_block"].any())
        np.testing.assert_array_equal(contradicted.causes["rim_witness_contradicted_block"], eligible.externally_checked)
        self.assertFalse(contradicted.causes["rim_witness_unconfirmed_block"].any())
        ambiguous_score = ambiguous.diagnostics["rim"]["strata"][0]["independent_validation"]
        self.assertAlmostEqual(ambiguous_score["inverse_denominator_abs_bias_lower_for_best_dose"], 0.)
        self.assertAlmostEqual(ambiguous_score["inverse_denominator_abs_bias_upper"], .0557)

        central_sector = (ANGLE > .95) & (ANGLE < 1.4) & (RADIUS > 97) & (RADIUS < 101)
        points = np.argwhere(eligible.externally_checked & central_sector)
        mild, strong = tuple(points[len(points) // 4]), tuple(points[3 * len(points) // 4])
        field = flat.copy()
        field[mild], field[strong] = 102., 155.
        localized = run(source, primary, validation=ref("independent", (field,)))
        row = next(row for row in localized.diagnostics["rim"]["strata"] if row["sector"] == 1)
        self.assertEqual(row["independent_validation"]["status"], "passed")
        self.assertEqual(row["independent_validation"]["dose_ambiguous_blocks"], 1)
        self.assertEqual(row["independent_validation"]["best_dose_exceedance_blocks"], 1)
        self.assertEqual(row["independent_validation"]["contradicted_blocks"], 0)
        self.assertTrue(localized.causes["rim_witness_unconfirmed_block"][mild])
        self.assertTrue(localized.causes["rim_witness_unconfirmed_block"][strong])
        self.assertFalse(localized.causes["rim_witness_contradicted_block"].any())
        self.assertFalse(localized.externally_checked[mild])
        self.assertFalse(localized.externally_checked[strong])
        self.assertEqual(localized.externally_checked.sum(), eligible.externally_checked.sum() - 2)

    def test_sparse_witness_exceedances_are_unconfirmed_and_excluded_from_checked_mask(self):
        source = draft("rim")
        source["validation"] = position("independent", circle={**CIRCLE, "radius": 210.}, supplemental=True)
        flat = np.full(SHAPE, 100.)
        primary = ref(frames=(flat,))
        matched = run(source, primary, validation=ref("independent", (flat,)))
        central_sector1 = (ANGLE > .95) & (ANGLE < 1.4) & (RADIUS > 97) & (RADIUS < 101)
        locations = np.argwhere(matched.externally_checked & central_sector1)
        self.assertGreater(len(locations), 20)
        bad = locations[[len(locations) // 4, 3 * len(locations) // 4]]
        witness = flat.copy()
        witness[tuple(bad.T)] = 155.
        output = run(source, primary, validation=ref("independent", (witness,)))
        row = next(row for row in output.diagnostics["rim"]["strata"] if row["sector"] == 1)
        self.assertEqual(row["independent_validation"]["status"], "passed")
        self.assertEqual(row["independent_validation"]["best_dose_exceedance_blocks"], 2)
        self.assertEqual(row["independent_validation"]["contradicted_blocks"], 0)
        self.assertFalse(output.externally_checked[tuple(bad.T)].any())
        self.assertTrue(output.causes["rim_witness_unconfirmed_block"][tuple(bad.T)].all())
        self.assertFalse(output.causes["rim_witness_contradicted_block"].any())
        self.assertEqual(output.externally_checked.sum(), matched.externally_checked.sum() - 2)
        np.testing.assert_array_equal(output.estimated, matched.estimated)

    def test_noisy_good_witness_has_no_contradicted_blocks(self):
        source = draft("rim")
        source["validation"] = position("independent", circle={**CIRCLE, "radius": 210.}, supplemental=True)
        source["rim"].update(dose_relative_uncertainty=.001, max_abs_bias=.05, max_tail_error=.05)
        flat = np.full(SHAPE, 100.)
        primary = ref(frames=(flat,))
        matched = run(source, primary, validation=ref("independent", (flat,)))
        noisy = flat * (1 + np.random.default_rng(0).normal(0, .017, SHAPE))
        output = run(source, primary, validation=ref("independent", (noisy,)))
        scores = [row["independent_validation"] for row in output.diagnostics["rim"]["strata"]]
        self.assertEqual({score["dose_classification"] for score in scores}, {"robustly_within_tolerance"})
        self.assertGreater(sum(score["best_dose_exceedance_blocks"] for score in scores), 0)
        self.assertEqual(sum(score["contradicted_blocks"] for score in scores), 0)
        self.assertEqual(output.diagnostics["rim"]["witness_contradicted_block_pixels"], 0)
        self.assertFalse(output.causes["rim_witness_contradicted_block"].any())
        unconfirmed = output.causes["rim_witness_unconfirmed_block"]
        self.assertTrue(unconfirmed.any())
        self.assertFalse((unconfirmed & output.externally_checked).any())
        np.testing.assert_array_equal(unconfirmed | output.externally_checked, matched.externally_checked)
        np.testing.assert_array_equal(output.estimated, matched.estimated)

    def test_noisy_flat_witness_tail_failure_is_unconfirmed(self):
        source = draft("rim")
        source["validation"] = position("independent", circle={**CIRCLE, "radius": 210.}, supplemental=True)
        source["rim"].update(dose_relative_uncertainty=.001, max_abs_bias=.05, max_tail_error=.05)
        flat = np.full(SHAPE, 100.)
        primary = ref(frames=(flat,))
        matched = run(source, primary, validation=ref("independent", (flat,)))
        self.assertGreater(matched.externally_checked.sum(), 1000)
        noise = np.random.default_rng(0).normal(0, .035, SHAPE)
        alternating_response = np.where((X // 2 + Y // 2) % 2 == 0, .6, 1.4)
        for witness_ratio, failure in ((1 + noise, "tail_error_bound_failed"),
                                       (alternating_response, "absolute_bias_bound_failed")):
            with self.subTest(failure=failure):
                output = run(source, primary, validation=ref("independent", (flat * witness_ratio,)))
                scores = [row["independent_validation"] for row in output.diagnostics["rim"]["strata"]]
                self.assertEqual({score["status"] for score in scores}, {failure})
                self.assertEqual({score["dose_classification"] for score in scores}, {"unconfirmed"})
                self.assertTrue(all(score["inverse_denominator_abs_bias_lower_for_best_dose"] <= .05
                                    for score in scores))
                if failure == "absolute_bias_bound_failed":
                    self.assertTrue(all(score["signed_relative_denominator_bias"] > .05 for score in scores))
                self.assertFalse(output.externally_checked.any())
                self.assertFalse(output.causes["rim_witness_contradicted_block"].any())
                unconfirmed = output.causes["rim_witness_unconfirmed_block"]
                np.testing.assert_array_equal(unconfirmed, matched.externally_checked)
                np.testing.assert_array_equal(output.estimated, matched.estimated)

    def test_noisy_seven_percent_witness_shift_contradicts_signed_inverse_bias(self):
        source = draft("rim")
        source["validation"] = position("independent", circle={**CIRCLE, "radius": 210.}, supplemental=True)
        source["rim"].update(dose_relative_uncertainty=.001, max_abs_bias=.05, max_tail_error=.05)
        flat = np.full(SHAPE, 100.)
        primary = ref(frames=(flat,))
        matched = run(source, primary, validation=ref("independent", (flat,)))
        noise = np.random.default_rng(0).normal(0, .035, SHAPE)
        output = run(source, primary, validation=ref("independent", (flat * (1.07 + noise),)))
        scores = [row["independent_validation"] for row in output.diagnostics["rim"]["strata"]]
        self.assertEqual({score["dose_classification"] for score in scores}, {"contradicted"})
        self.assertTrue(all(score["inverse_denominator_signed_bias_interval_with_dose"][0] > .05
                            for score in scores))
        self.assertFalse(output.externally_checked.any())
        self.assertFalse(output.causes["rim_witness_unconfirmed_block"].any())
        np.testing.assert_array_equal(output.causes["rim_witness_contradicted_block"], matched.externally_checked)
        np.testing.assert_array_equal(output.estimated, matched.estimated)

    def test_witness_checks_include_exact_inverse_tolerance(self):
        source = draft("rim")
        source["validation"] = position("independent", circle={**CIRCLE, "radius": 210.}, supplemental=True)
        source["rim"].update(dose_relative_uncertainty=0., max_tail_error=.05)
        flat = np.full(SHAPE, 100.)
        primary = ref(frames=(flat,))
        cases = (
            (105., .05, "robustly_within_tolerance"),
            (95., .05, "unconfirmed"),  # The reciprocal bias is above 5%.
            (95., .06, "robustly_within_tolerance"),
            (105.002, .05, "contradicted"),
            (94.998, .05, "contradicted"),
        )
        for level, bias_limit, classification in cases:
            with self.subTest(level=level, bias_limit=bias_limit):
                source["rim"]["max_abs_bias"] = bias_limit
                output = run(source, primary, validation=ref("independent", (np.full(SHAPE, level),)))
                scores = [row["independent_validation"] for row in output.diagnostics["rim"]["strata"]]
                self.assertEqual({score["dose_classification"] for score in scores}, {classification})
                self.assertEqual(output.externally_checked.any(), classification == "robustly_within_tolerance")
                self.assertEqual(output.causes["rim_witness_contradicted_block"].any(), classification == "contradicted")
                self.assertEqual(output.causes["rim_witness_unconfirmed_block"].any(), classification == "unconfirmed")

    def test_witness_and_held_group_dose_uncertainty_widens_bounds_and_can_withhold(self):
        source = draft("rim")
        source["validation"] = position("independent", circle={**CIRCLE, "radius": 210.}, supplemental=True)
        flat = np.full(SHAPE, 100.)
        primary = ref(frames=(flat,))
        witness = ref("independent", (flat,))
        matches = run(source, primary, validation=witness)
        self.assertTrue(matches.externally_checked.any())
        source["rim"]["dose_relative_uncertainty"] = .035
        result = run(source, primary, validation=witness)
        np.testing.assert_array_equal(result.estimated, matches.estimated)
        self.assertFalse(result.externally_checked.any())
        row = result.diagnostics["rim"]["strata"][0]["independent_validation"]
        self.assertEqual(row["status"], "absolute_bias_bound_failed")
        self.assertAlmostEqual(row["inverse_denominator_abs_bias_upper"], .035)
        self.assertAlmostEqual(row["relative_denominator_abs_bias_upper"], 1. / .965 - 1.)
        groups = ref(frames=(flat, flat), groups=("train", "holdout"))
        grouped = run(source, groups)
        self.assertFalse(grouped.estimated.any())
        self.assertTrue(all(row["holdout"]["status"] == "absolute_bias_bound_failed"
                            for row in grouped.diagnostics["rim"]["strata"]))
        del source["rim"]["dose_relative_uncertainty"]
        result = run(source, primary, validation=witness)
        self.assertTrue(result.estimated.any())
        self.assertFalse(result.externally_checked.any())
        self.assertEqual(result.diagnostics["rim"]["independent_reference_status"], "dose_relative_uncertainty_missing")
        grouped = run(source, groups)
        self.assertFalse(grouped.estimated.any())
        self.assertEqual({row["status"] for row in grouped.diagnostics["rim"]["strata"]},
                         {"dose_relative_uncertainty_missing"})

    def test_exclusions_opaque_seam_and_invalid_donors_block_rays(self):
        source = draft("rim")
        with tempfile.TemporaryDirectory() as temp:
            temp = Path(temp)
            opaque = np.broadcast_to((X >= 211) & (X <= 213), SHAPE).copy()
            opaque[115:119, 16:20] = True
            np.save(temp / "opaque.npy", opaque)
            source["exclusion_mask"] = "opaque.npy"
            valid = ~((ANGLE > np.pi) & (ANGLE < 5 * np.pi / 4) & (RADIUS < 88.) & (RADIUS > 71.))
            output = build_footprint(parse_recipe(source, temp), ref(masks=(valid,)))
        self.assertGreater(output.estimated.sum(), 1000)
        self.assertFalse((output.estimated & opaque).any())
        self.assertFalse((output.estimated & (X > 213)).any())
        self.assertFalse((output.estimated & (ANGLE > np.pi + .05) & (ANGLE < 5 * np.pi / 4 - .05)).any())

    def test_whole_group_held_out_and_distant_strata_cannot_skip_failure(self):
        source = draft("rim")
        group_1 = np.full(SHAPE, 100.)
        group_2 = np.full(SHAPE, 122.)
        cohorts = ref(frames=(group_1, group_2), groups=("train-repeat", "held-repeat"))
        grouped = run(source, cohorts)
        self.assertEqual(grouped.diagnostics["rim"]["held_out_acquisition_group"], "held-repeat")
        self.assertFalse(grouped.estimated.any())
        for row in grouped.diagnostics["rim"]["strata"]:
            self.assertEqual(row["holdout_training_donor"]["mean"], 100.)
            self.assertEqual(row["status"], "absolute_bias_bound_failed")
        source["rim"]["distance_edges_px"] = [7., 22.]
        nested = run(source)
        self.assertFalse(nested.estimated.any())
        self.assertIn("nearer_stratum_withheld", {row["status"] for row in nested.diagnostics["rim"]["strata"]})

    def test_v3_reference_metadata_preserves_independent_run_groups(self):
        import tifffile

        from lumacam_pipeline.ob_footprint_io import prepare_reference
        from test_lumacam_pipeline import make_markerless_proposal

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            _, layout, experiment, runs = make_markerless_proposal(
                root, values=(100., 122.), experiment="exp002_OB",
            )
            reference_source = layout / "final" / experiment
            base_ns = 1_767_225_600_000_000_000
            for run_index, (run_id, value) in enumerate(zip(runs, (100., 122.))):
                frame = next((reference_source / "3to1000").glob(f"{run_id}_sumImage_*.tiff"))
                tifffile.imwrite(frame, np.full(SHAPE, value, np.float32))
                start = base_ns + run_index * 2_000_000_000
                window = {"file_name": f"{frame.stem}.tpx3", "start_unix_ns": start, "end_unix_ns": start + 2_000_000_000}
                manifest = layout / "metadata" / experiment / run_id / "tpx3_exposure_manifest.json"
                manifest.write_text(json.dumps({
                    "schema": "lumacam-tpx3-exposure-manifest", "schema_version": 1,
                    "proposal": "fixture", "experiment": experiment, "run": run_id,
                    "frames": [{"frame_index": 0, "timing_quality": "measured", **window}],
                }))
                Path(f"{frame}.count_windows.json").write_text(json.dumps({
                    "schema": "lumacam-count-window-binding", "schema_version": 1,
                    "source_sha256": hashlib.sha256(frame.read_bytes()).hexdigest(),
                    "included_records": [window["file_name"]], "included_windows": [window], "excluded_records": [],
                }))
            recipe_source = root / "rim.json"
            recipe_source.write_text(json.dumps(draft("rim")))
            config = {"corrections": {
                "ob_footprint_recipe": str(recipe_source), "beam_enabled": False,
                "reference_bin_y": 1, "reference_bin_x": 1,
            }}
            details, _ = prepare_reference(
                config, reference_source, beam_path=None, target_dose=None, file_filter="3to1000",
            )
            evidence = details["ob_footprint"]["diagnostics"]
            expected_groups = [str((layout / "metadata" / experiment / run_id).resolve()) for run_id in runs]
            self.assertEqual(list(evidence["positions"][0]["acquisition_groups"]), expected_groups)
            self.assertEqual(evidence["rim"]["held_out_acquisition_group"], expected_groups[-1])
            self.assertEqual(evidence["counts"]["estimated"], 0)
            self.assertEqual(evidence["rim"]["held_out_acquisition_basis_status"], "unverified_common_reference_or_dose_basis")
            self.assertTrue(any("single physical run" in comment for comment in evidence["warnings"]))
            beam = root / "beam.csv"
            beam.write_text("".join(f"2026-01-01T00:00:{second:02d}Z,2\n" for second in (0, 2, 4, 6)))
            config["corrections"]["beam_enabled"] = True
            config["timing"] = {"beam_max_interval_seconds": 2.}
            details, _ = prepare_reference(config, reference_source, beam_path=beam,
                                           target_dose=4., file_filter="3to1000")
            evidence = details["ob_footprint"]["diagnostics"]
            self.assertEqual(evidence["rim"]["held_out_acquisition_group"], expected_groups[-1])
            self.assertEqual(evidence["rim"]["held_out_acquisition_basis_status"], "eligible")
            self.assertEqual(evidence["counts"]["estimated"], 0)
            self.assertTrue(all(row["holdout_training_donor"]["mean"] == 100. for row in evidence["rim"]["strata"]))
            self.assertEqual({row["status"] for row in evidence["rim"]["strata"]}, {"absolute_bias_bound_failed"})

    def test_low_signal_zero_donors_and_buffered_small_cohort(self):
        source = draft("rim")
        below = run(source, ref(frames=(np.full(SHAPE, 1.),)))
        self.assertFalse(below.estimated.any())
        self.assertEqual({row["donor"]["status"] for row in below.diagnostics["rim"]["strata"]},
                         {"donor_signal_below_declared_minimum"})
        zeros = np.where((X % 4 == 0) & (Y % 4 == 0), 0., 100.)
        noisy = run(source, ref(frames=(zeros,)))
        self.assertFalse(noisy.estimated.any())
        for row in noisy.diagnostics["rim"]["strata"]:
            self.assertGreater(row["donor"]["zero_blocks"], 25)
            self.assertLess(row["donor"]["mean"], 100.)
            self.assertEqual(row["donor"]["status"], "donor_noise_failed")
        source["rim"]["buffer_px"] = 6
        sparse = run(source)
        self.assertFalse(sparse.estimated.any())
        self.assertTrue(any(row["status"] in {"insufficient_effective_blocks_or_tail_resolution", "donor_evidence_withheld"}
                            for row in sparse.diagnostics["rim"]["strata"]))

    def test_deterministic_poisson_repeats_distinguish_uniform_from_hidden_edge(self):
        source = draft("rim")
        for seed in (7, 17, 71):
            rng = np.random.default_rng(seed)
            frame = rng.poisson(6000., SHAPE).astype(float)
            uniform = run(source, ref(frames=(frame,)))
            self.assertGreater(uniform.estimated.sum(), 8000)
            response_step = (RADIUS >= 66.) & (RADIUS <= 74.)
            altered = np.where(response_step, frame * 1.18, frame)
            out_of_tolerance = run(source, ref(frames=(altered,)))
            self.assertFalse(out_of_tolerance.estimated.any())
            self.assertTrue(all(row["holdout"]["signed_inverse_denominator_bias"] > .025
                                for row in out_of_tolerance.diagnostics["rim"]["strata"]))


if __name__ == "__main__":
    unittest.main()
