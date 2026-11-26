"""Public correction, background, prepared cache and batch footprint contracts."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import tifffile

from lumacam_pipeline.batch import prepare_shared_ob_background, run_batch
from lumacam_pipeline.legacy_backend import operando_data as data
from lumacam_pipeline.ob_footprint_io import read_artifact
from lumacam_pipeline.pixel_states import read_pixel_states
from lumacam_pipeline.prepared_inputs import prepared_normalization
from lumacam_pipeline.presets import create_session
from lumacam_pipeline.section import SectionState
from lumacam_pipeline.time_contract import ContractError
from test_exposure_dose_normalization import fixture
from test_lumacam_pipeline import make_markerless_proposal


def measured_fixture(root, *, active=False, refs=(8., 8.)):
    proposal, layout, sample, reference, config = fixture(
        root, durations=(2., 2.), values=(4., 8.), refs=refs, ref_durations=(2.,) * len(refs))
    target = root / "target.npy"
    np.save(target, np.ones((6, 6), bool))
    recipe = root / "ob.json"
    recipe.write_text(json.dumps({
        "version": 1,
        "mode": "measured",
        "grid_shape": [6, 6],
        "registration_evidence": "Synthetic images use the same detector coordinate grid.",
        "primary": {
            "acquisition_id": "primary",
            "circle": {"x": 2.5, "y": 2.5, "radius": 3.},
            "guard_px": .5,
            "filter_radius_px": 0,
            "edge_evidence": "Synthetic guard has known zero blur.",
        },
        "target": {"mask": target.name},
    }))
    config["corrections"].update(ob_footprint_recipe=str(recipe), beam_enabled=active)
    return proposal, layout, sample, reference, target, config


def write_count_frames(metadata_dir, selections, *, declare_run=True):
    """Bind synthetic native TIFFs to measured half-open windows."""
    epoch_ns = 1_767_225_600_000_000_000
    frames = []
    for index, (source, start, end) in enumerate(selections):
        window = {"file_name": f"{source.stem}.tpx3", "start_unix_ns": epoch_ns + start * 1_000_000_000,
                  "end_unix_ns": epoch_ns + end * 1_000_000_000}
        Path(str(source) + ".count_windows.json").write_text(json.dumps({
            "schema": "lumacam-count-window-binding", "schema_version": 1,
            "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "included_records": [window["file_name"]], "included_windows": [window], "excluded_records": [],
        }))
        frames.append({"frame_index": index, "timing_quality": "measured", **window})
    manifest = {"schema": "lumacam-tpx3-exposure-manifest", "schema_version": 1, "frames": frames}
    if declare_run:
        manifest.update(proposal="fixture", experiment=metadata_dir.parent.name, run=metadata_dir.name)
    (metadata_dir / "tpx3_exposure_manifest.json").write_text(json.dumps(manifest))


def corrected(session):
    for section in ("project", "corrections"):
        result = session.run(section)
        if result.state != SectionState.COMPLETED:
            raise AssertionError(result.message)
    return session.artifacts.require("corrected_image_paths")


class FootprintWiringTests(unittest.TestCase):
    def test_direct_and_prepared_reference_match_on_both_beam_bases(self):
        for active in (False, True):
            with self.subTest(active=active), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                proposal, layout, sample, reference, _, config = measured_fixture(root, active=active)
                arguments = dict(reference_bin_x=1, reference_bin_y=1, file_filter="3to1000",
                    scientific_policy="v3", beam_enabled=active, beam_max_interval_seconds=180,
                    count_window_attestation=config["timing"]["count_window_attestation"],
                    ob_footprint_recipe=config["corrections"]["ob_footprint_recipe"],
                    beamhistory_path=config["corrections"]["beamhistory_path"])
                direct = data.run_operando_pipeline(layout / "final" / sample,
                    reference_dir=layout / "final" / reference, results_dir=root / "direct", **arguments)
                prep = prepare_shared_ob_background(proposal, reference, "", preset="exsitu", config=config,
                                                    prepare_background=False)
                prepared = data.run_operando_pipeline(layout / "final" / sample,
                    processed_reference_path=prep.prepared_reference_path, results_dir=root / "prepared", **arguments)
                self.assertEqual(direct["ob_footprint"]["identity"], prepared["ob_footprint"]["identity"])
                binding, maps = read_artifact(root / "direct/processing/effective_reference.tiff")
                self.assertGreater(binding["diagnostics"]["counts"]["unsupported"], 0)
                self.assertGreater(binding["diagnostics"]["counts"]["measured"], 0)
                duplicate = binding["diagnostics"]["position_dose"]["primary"]["excluded_duplicate_frames"]
                self.assertEqual(len(duplicate), 1)
                self.assertEqual(duplicate[0]["identity_kind"], "TIFF bytes")
                self.assertEqual(int(maps["contributors"].max()), 1)
                if active:
                    weights = direct["dose_normalization"]["reference_weights"]
                    self.assertEqual([row["weight"] for row in weights], [1., 0.])
                for first, second, expected in zip(direct["successful_outputs"], prepared["successful_outputs"], (.5, 1.)):
                    first_array, second_array = map(tifffile.imread, (first, second))
                    np.testing.assert_array_equal(first_array, second_array)
                    np.testing.assert_allclose(first_array[maps["ob_measured"]], expected, rtol=2e-7)
                    self.assertTrue(np.isnan(first_array[maps["ob_unsupported"]]).all())
                    state = read_pixel_states(first, first_array)
                    np.testing.assert_array_equal(state["ob_target"], maps["ob_target"])
                    np.testing.assert_array_equal(state["ob_measured"], maps["ob_measured"])
                Path(str(prep.prepared_reference_path) + ".footprint.npz").unlink()
                with self.assertRaisesRegex(ContractError, "PREPARED_OB_FOOTPRINT_INVALID"):
                    prepared_normalization(prep.prepared_reference_path, role="reference")

    def test_duplicate_frame_does_not_change_unique_arithmetic_mean(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _, _, _, _, _, config = measured_fixture(root, refs=(8., 16., 16.))
            session = create_session("exsitu", config)
            paths = corrected(session)
            artifact = session.artifacts.require("results_dir") / "processing/effective_reference.tiff"
            binding, maps = read_artifact(artifact)
            selected = maps["ob_measured"]
            np.testing.assert_array_equal(maps["contributors"][selected], 2)
            np.testing.assert_array_equal(tifffile.imread(artifact)[selected], 12.)
            np.testing.assert_allclose(tifffile.imread(paths[0])[selected], 1 / 3, rtol=1e-7)
            legacy_difference = binding["diagnostics"]["off_mode_overlap_comparison"]
            self.assertEqual(legacy_difference["changed_pixels"], int(selected.sum()))
            self.assertAlmostEqual(legacy_difference["mean_signed_relative_change"], -.1, places=6)

    def test_first_frame_and_shared_background_keep_footprint_support(self):
        for shared in (False, True):
            with self.subTest(shared=shared), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                proposal, _, sample, reference, _, config = measured_fixture(root)
                if shared:
                    _, _, background, runs = make_markerless_proposal(root, experiment="exp003_BG", values=(4.,))
                    bg_meta = proposal / "data/experiments/metadata" / background / runs[0] / "acquisition.json"
                    bg_meta.write_text(json.dumps({"started_at": "2026-01-01T00:00:00Z",
                                                   "ended_at": "2026-01-01T00:00:02Z"}))
                    config["background"] = {"enabled": True, "source_mode": "shared", "n_images": 1}
                    prep = prepare_shared_ob_background(proposal, reference, background, preset="exsitu", config=config,
                                                        prepare_background=True)
                    config["corrections"].update(reference_input_mode="prepared", prepared_reference_path=str(prep.prepared_reference_path))
                    config["background"]["background_path"] = str(prep.prepared_background_path)
                else:
                    config["background"] = {"enabled": True, "source_mode": "first_frames", "n_images": 1}
                session = create_session("exsitu", config)
                corrected(session)
                result = session.run("background")
                self.assertEqual(result.state, SectionState.COMPLETED, result.message)
                output = session.artifacts.require("analysis_image_paths")[1]
                image = tifffile.imread(output)
                state = read_pixel_states(output, image)
                np.testing.assert_array_equal(image[state["ob_measured"]], .5)
                np.testing.assert_array_equal(state["ob_first_measured_values"][state["ob_first_measured"]], .5)
                np.testing.assert_array_equal(np.isnan(image), state["ob_unsupported"])

    def test_changed_target_bytes_block_prepared_batch_resume(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            proposal, _, sample, _, target, config = measured_fixture(root)
            args = dict(preset="exsitu", config=deepcopy(config), sections=("corrections", "images", "average"),
                        batch_name="footprint")
            first = run_batch(proposal, [sample], **args)
            self.assertEqual(first.results[0].status, "completed", first.results[0].message)
            repeat = run_batch(proposal, [sample], **args)
            self.assertEqual(repeat.results[0].status, "skipped", repeat.results[0].message)
            existing = Path(first.results[0].results_dir)
            image = next((existing / "images").glob("average*.tiff"))
            digest = image.read_bytes()
            mask = np.load(target)
            mask[3, 3] = False
            np.save(target, mask)
            with self.assertRaisesRegex((ContractError, ValueError), "Preparation|footprint"):
                run_batch(proposal, [sample], **args)
            self.assertEqual(image.read_bytes(), digest)

    def test_batch_recipe_map_uses_a_different_declared_target_for_each_experiment(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            proposal, layout, first, _, _, config = measured_fixture(root)
            _, _, second, runs = make_markerless_proposal(root, experiment="exp005_sample", values=(4.,))
            meta = layout / "metadata" / second / runs[0] / "acquisition.json"
            meta.write_text(json.dumps({"started_at": "2026-01-01T00:00:00Z",
                                        "ended_at": "2026-01-01T00:00:02Z"}))
            first_recipe = Path(config["corrections"].pop("ob_footprint_recipe"))
            second_recipe = root / "second.json"
            values = json.loads(first_recipe.read_text())
            values["target"] = {"circle": {"x": 2.5, "y": 2.5, "radius": 1.}}
            second_recipe.write_text(json.dumps(values))
            mapping = root / "targets.json"
            mapping.write_text(json.dumps({first: first_recipe.name, second: second_recipe.name}))
            config["batch"] = {"ob_recipe_map": str(mapping)}
            result = run_batch(proposal, (first, second), preset="exsitu", config=config,
                               sections=("corrections", "images", "average"))
            self.assertEqual([item.status for item in result.results], ["completed", "completed"],
                             [item.message for item in result.results])
            footprints = [read_artifact(item.results_dir / "processing/effective_reference.tiff")
                          for item in result.results]
            self.assertEqual([maps["ob_target"].sum() for _, maps in footprints], [36, 4])

    def test_offset_placement_union_and_withheld_conflict_are_independently_bound(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _, layout, sample, reference, target, config = measured_fixture(root)
            proposal, _, shifted, shifted_runs = make_markerless_proposal(root, experiment="exp004_shifted", values=(8.,))
            shifted_read = proposal / "data/experiments/metadata" / shifted / shifted_runs[0] / "acquisition.json"
            shifted_read.write_text(json.dumps({"started_at": "2026-01-01T00:00:00Z",
                                               "ended_at": "2026-01-01T00:00:02Z"}))
            shifted_tiff = next((layout / "final" / shifted / "3to1000").glob("*00000*.tiff"))
            for experiment, initial in ((sample, (4., 8.)), (reference, (8., 8.02)), (shifted, (8.08,))):
                for path, value in zip(sorted((layout / "final" / experiment / "3to1000").glob(
                        f"{experiment}_0*.tiff")), initial):
                    tifffile.imwrite(path, np.full((64, 64), value, np.float32))
            np.save(target, np.ones((64, 64), bool))
            recipe = Path(config["corrections"]["ob_footprint_recipe"])
            values = json.loads(recipe.read_text())
            values.update(grid_shape=[64, 64], mode="union")
            values["primary"].update(circle={"x": 23, "y": 32, "radius": 23.}, basis_id="synthetic-counts")
            values["additional"] = [{
                "acquisition_id": "shifted", "circle": {"x": 40, "y": 32, "radius": 23.},
                "guard_px": .5, "filter_radius_px": 0., "edge_evidence": "Synthetic exact placement",
                "source_dir": str(layout / "final" / shifted), "basis_id": "synthetic-counts",
                "equivalence_evidence": "Same synthetic sheet sensitivity and nominal exposure",
                "component_moved": "reference foil", "cell_opened_or_reclamped": False,
            }]
            values["overlap"] = {
                "block_y": 2, "block_x": 2, "buffer_px": 1, "min_overlap_pixels": 50,
                "min_blocks": 10, "equivalence_margin": .03, "dose_relative_uncertainty": .001,
                "max_directional_residual": .01, "confidence": .95, "resamples": 300, "seed": 1729,
                "reference_uniformity_evidence": "Known uniform synthetic reference.",
            }
            recipe.write_text(json.dumps(values))
            arguments = dict(reference_dir=layout / "final" / reference,
                ob_footprint_recipe=str(recipe), scientific_policy="v3", beam_enabled=False,
                reference_bin_x=1, reference_bin_y=1, file_filter="3to1000")
            beam = root / "position-beam.csv"
            beam.write_text("".join(f"2026-01-01T00:00:{second:02d}Z,2\n" for second in (0, 2, 4, 6, 8, 12)))
            active = {**arguments, "beam_enabled": True, "beamhistory_path": beam, "beam_max_interval_seconds": 2.,
                      "count_window_attestation": "Synthetic sample counts match their documented windows."}
            primary_tiffs = sorted((layout / "final" / reference / "3to1000").glob(f"{reference}_0*.tiff"))
            primary_tiff = primary_tiffs[0]
            primary_metadata = sorted((layout / "metadata" / reference).glob("*/acquisition.json"))

            def bind_frame(path, metadata, second, *, run_override=None):
                start = 1_767_225_600_000_000_000 + second * 1_000_000_000
                window = {"file_name": f"{path.stem}.tpx3", "start_unix_ns": start, "end_unix_ns": start + 2_000_000_000}
                identity = (metadata.parent.parent.name, metadata.parent.name) if run_override is None else run_override
                metadata.with_name("tpx3_exposure_manifest.json").write_text(json.dumps({
                    "schema": "lumacam-tpx3-exposure-manifest", "schema_version": 1,
                    "proposal": "fixture", "experiment": identity[0], "run": identity[1],
                    "frames": [{"frame_index": 0, "timing_quality": "measured", **window}],
                }))
                Path(str(path) + ".count_windows.json").write_text(json.dumps({
                    "schema": "lumacam-count-window-binding", "schema_version": 1,
                    "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "included_records": [window["file_name"]], "included_windows": [window], "excluded_records": [],
                }))

            for reason, options in (("beam-disabled", arguments), ("attested-only", active)):
                unproven = data.run_operando_pipeline(layout / "final" / sample, results_dir=root / reason, **options)
                rejected = unproven["ob_footprint"]["diagnostics"]["overlap"]["rejected_sources"]
                self.assertEqual(rejected[0]["reason"], "unverified_common_reference_or_dose_basis")
            for path, metadata, second in zip(primary_tiffs, primary_metadata, (0, 2)):
                bind_frame(path, metadata, second)
            bind_frame(shifted_tiff, shifted_read, 4)
            union = data.run_operando_pipeline(layout / "final" / sample, results_dir=root / "union", **active)
            binding, maps = read_artifact(root / "union/processing/effective_reference.tiff")
            self.assertEqual(binding["diagnostics"]["overlap"]["status"], "passed")
            self.assertGreater(maps["ob_measured"].sum(), maps["ob_first_measured"].sum())
            frame = union["successful_outputs"][0]
            image = tifffile.imread(frame)
            state = read_pixel_states(frame, image)
            np.testing.assert_allclose(state["ob_first_measured_values"][state["ob_first_measured"]], 4 / 8.01, rtol=2e-7)
            self.assertTrue(np.any(image[state["ob_first_measured"]] < .499))
            self.assertTrue(any(row["path"] == str(shifted_tiff) for row in binding["source_content_records"]))
            for position in binding["diagnostics"]["position_dose"].values():
                self.assertIs(position["estimated_dose"], False)
                self.assertTrue(all(frame["verification"] == "verified_measured" for frame in position["frames"]))

            bounded = {**active, "beam_gap_policy": "bounded_hold", "beam_gap_hold_seconds": 5.}
            observed = data.run_operando_pipeline(layout / "final" / sample, results_dir=root / "bounded-observed", **bounded)
            self.assertEqual(observed["ob_footprint"]["diagnostics"]["overlap"]["status"], "passed")
            for position in observed["ob_footprint"]["diagnostics"]["position_dose"].values():
                self.assertIs(position["estimated_dose"], False)
                self.assertTrue(all(frame["beam_gap_audit"]["action"] == "observed" for frame in position["frames"]))

            primary_tiffs[1].write_bytes(primary_tiff.read_bytes())
            bind_frame(primary_tiffs[1], primary_metadata[1], 2)
            duplicate = data.run_operando_pipeline(
                layout / "final" / sample, results_dir=root / "conflicting-duplicate", **active)
            duplicate_qc = duplicate["ob_footprint"]["diagnostics"]
            self.assertEqual(duplicate_qc["overlap"]["rejected_sources"][0]["reason"],
                             "conflicting_duplicate_exposure_evidence")
            self.assertTrue(duplicate_qc["position_dose"]["primary"]["excluded_duplicate_frames"][0]["exposure_conflict"])
            self.assertEqual([row["weight"] for row in duplicate["dose_normalization"]["reference_weights"]], [1., 0.])
            tifffile.imwrite(primary_tiffs[1], np.full((64, 64), 8.02, np.float32))
            bind_frame(primary_tiffs[1], primary_metadata[1], 2)

            tifffile.imwrite(shifted_tiff, np.full((64, 64), 12., np.float32))
            bind_frame(shifted_tiff, shifted_read, 4)
            failed = data.run_operando_pipeline(layout / "final" / sample, results_dir=root / "failed", **active)
            self.assertNotEqual(failed["ob_footprint"]["identity"], union["ob_footprint"]["identity"])
            failed_binding, failed_maps = read_artifact(root / "failed/processing/effective_reference.tiff")
            self.assertNotEqual(failed_binding["diagnostics"]["overlap"]["status"], "passed")
            np.testing.assert_array_equal(failed_maps["ob_first_measured"], failed_maps["ob_measured"])

            shifted_tiff.write_bytes(primary_tiff.read_bytes())
            bind_frame(shifted_tiff, shifted_read, 4)
            copied = data.run_operando_pipeline(layout / "final" / sample, results_dir=root / "copied", **arguments)
            copied_binding, copied_maps = read_artifact(root / "copied/processing/effective_reference.tiff")
            rejection = copied_binding["diagnostics"]["failed_optional_positions"][0]
            self.assertEqual(rejection["identity_kind"], "TIFF bytes")
            self.assertEqual(rejection["matching_source"], str(primary_tiff))
            self.assertEqual(copied_binding["diagnostics"]["overlap"]["status"], "supplemental_source_rejected")
            np.testing.assert_array_equal(copied_maps["ob_first_measured"], copied_maps["ob_measured"])

            from test_ob_footprint_core import draft

            witness = deepcopy(values)
            witness["mode"] = "rim"
            witness["validation"] = witness.pop("additional")[0]
            witness.pop("overlap")
            rim = draft("rim")
            witness.update(rim=rim["rim"], continuous_illumination_evidence=rim["continuous_illumination_evidence"])
            recipe.write_text(json.dumps(witness))
            tifffile.imwrite(shifted_tiff, tifffile.imread(primary_tiff), compression="deflate")
            self.assertNotEqual(shifted_tiff.read_bytes(), primary_tiff.read_bytes())
            bind_frame(shifted_tiff, shifted_read, 4)
            reencoded = data.run_operando_pipeline(
                layout / "final" / sample, results_dir=root / "witness", **arguments)
            witness_binding, witness_maps = read_artifact(root / "witness/processing/effective_reference.tiff")
            self.assertEqual(witness_binding["identity"], reencoded["ob_footprint"]["identity"])
            self.assertEqual(witness_binding["diagnostics"]["failed_optional_positions"][0]["identity_kind"],
                             "detector pixels")
            self.assertEqual(witness_binding["diagnostics"]["rim"]["independent_reference_status"],
                             "source_or_acquisition_group_not_independent")
            self.assertFalse(witness_maps["ob_externally_checked"].any())

            tifffile.imwrite(shifted_tiff, np.full((64, 64), 8.08, np.float32))
            for case, primary_held, witness_mode in (
                    ("shifted-held", False, False), ("primary-held", True, False), ("witness-held", False, True)):
                with self.subTest(held_case=case):
                    starts = (8, 10) if primary_held else (0, 2)
                    for path, metadata, second in zip(primary_tiffs, primary_metadata, starts):
                        bind_frame(path, metadata, second)
                    bind_frame(shifted_tiff, shifted_read, 4 if primary_held else 8)
                    recipe.write_text(json.dumps(witness if witness_mode else values))
                    run = data.run_operando_pipeline(layout / "final" / sample, results_dir=root / case, **bounded)
                    qc, support = read_artifact(root / case / "processing/effective_reference.tiff")
                    info = qc["diagnostics"]
                    self.assertTrue(run["successful_outputs"])
                    np.testing.assert_array_equal(support["ob_first_measured"], support["ob_measured"])
                    self.assertFalse(support["ob_externally_checked"].any())
                    if witness_mode:
                        self.assertEqual(info["rim"]["independent_reference_status"], "estimated_dose")
                    else:
                        self.assertEqual(info["overlap"]["rejected_sources"][0]["reason"], "estimated_dose")
                    affected = "primary" if primary_held else "shifted"
                    audit = info["position_dose"][affected]["frames"][0]["beam_gap_audit"]
                    self.assertTrue(audit["estimated_dose"])
                    self.assertEqual(audit["action"], "held")
                    self.assertEqual(audit["total_gap_seconds"], 2.)
                    self.assertEqual(audit["intervals"][0]["overlap_duration_s"], 2.)
                    self.assertNotIn("supporting_intervals", audit)
                    self.assertTrue(any("estimated beam dose" in warning for warning in info["warnings"]))

            recipe.write_text(json.dumps(values))
            bind_frame(shifted_tiff, shifted_read, 4, run_override=(reference, primary_metadata[0].parent.name))
            reused_run = data.run_operando_pipeline(
                layout / "final" / sample, results_dir=root / "reused_run", **arguments)
            verified_alias = reused_run["ob_footprint"]["diagnostics"]["failed_optional_positions"][0]
            self.assertEqual(verified_alias["identity_kind"], "verified acquisition run")
            self.assertEqual(verified_alias["matching_source"], str(primary_tiff))

            # Two separately named supplements are recuts of partially
            # overlapping exposure time. Either selection order withholds both.
            _, _, alias, alias_runs = make_markerless_proposal(root, experiment="exp029_recut", values=(8.1,))
            alias_tiff = next((layout / "final" / alias / "3to1000").glob("*00000*.tiff"))
            tifffile.imwrite(alias_tiff, np.full((64, 64), 8.1, np.float32))
            write_count_frames(shifted_read.parent, [(shifted_tiff, 4, 6)], declare_run=False)
            alias_meta = layout / "metadata" / alias / alias_runs[0]
            write_count_frames(alias_meta, [(alias_tiff, 5, 7)], declare_run=False)
            other = {**values["additional"][0], "acquisition_id": "recut", "source_dir": str(layout / "final" / alias)}
            for index, order in enumerate(([values["additional"][0], other], [other, values["additional"][0]])):
                recipe.write_text(json.dumps({**values, "additional": order}))
                recut = data.run_operando_pipeline(layout / "final" / sample, results_dir=root / f"recut-{index}", **active)
                evidence = recut["ob_footprint"]["diagnostics"]
                self.assertEqual(evidence["admitted_positions"], ["primary"])
                rejected = evidence["failed_optional_positions"]
                self.assertEqual({row["acquisition_id"] for row in rejected}, {"shifted", "recut"})
                self.assertTrue(all(row["code"] == "OB_FOOTPRINT_EXPOSURE_OVERLAP" for row in rejected))
                self.assertTrue(all((row["overlap_window_ns"][1] - row["overlap_window_ns"][0]) == 10**9
                                    for row in rejected))

            recipe.write_text(json.dumps(values))
            shifted_tiff.unlink()
            lost = data.run_operando_pipeline(layout / "final" / sample, results_dir=root / "lost", **arguments)
            lost_binding = lost["ob_footprint"]
            self.assertNotEqual(lost_binding["identity"], failed["ob_footprint"]["identity"])
            self.assertEqual(lost_binding["diagnostics"]["failed_optional_positions"][0]["acquisition_id"], "shifted")

    def test_bound_half_open_windows_and_conflicting_reconstructions(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _, layout, sample, reference, _, config = measured_fixture(root, refs=(8., 16.))
            recipe = config["corrections"]["ob_footprint_recipe"]
            beam = root / "position-beam.csv"
            beam.write_text("2026-01-01T00:00:00Z,2\n2026-01-01T00:00:02Z,2\n2026-01-01T00:00:04Z,2\n")
            arguments = dict(ob_footprint_recipe=recipe, scientific_policy="v3", beamhistory_path=beam,
                             reference_bin_x=1, reference_bin_y=1, file_filter="3to1000",
                             beam_max_interval_seconds=2., n_tpx_per_image=1,
                             count_window_attestation="Synthetic sample windows are known.")
            split_reference = root / "split-reference"
            split_metadata = split_reference / "run/metadata"
            split_final = split_reference / "run/final"
            split_metadata.mkdir(parents=True)
            split_final.mkdir(parents=True)
            split_frames = [split_final / f"{index}_3to1000.tiff" for index in (0, 1)]
            for frame, value in zip(split_frames, (8., 16.)):
                tifffile.imwrite(frame, np.full((6, 6), value, np.float32))
            write_count_frames(split_metadata, [(split_frames[0], 0, 2), (split_frames[1], 2, 4)])
            split = data.run_operando_pipeline(layout / "final" / sample, reference_dir=split_reference,
                                               results_dir=root / "split", **arguments)
            position = split["ob_footprint"]["diagnostics"]["positions"][0]
            self.assertEqual(list(position["acquisition_groups"].values()), [2])
            self.assertEqual(len(position["frame_ids"]), 2)

            reference_source = layout / "final" / reference
            frames = sorted((reference_source / "3to1000").glob(f"{reference}_0*.tiff"))
            metadata = sorted((layout / "metadata" / reference).glob("*/acquisition.json"))
            for frame, info, start in zip(frames, metadata, (0, 1)):
                write_count_frames(info.parent, [(frame, start, start + 2)], declare_run=False)
            with self.assertRaisesRegex(ContractError, "OB_FOOTPRINT_EXPOSURE_OVERLAP"):
                data.run_operando_pipeline(layout / "final" / sample, reference_dir=reference_source,
                                           results_dir=root / "overlapping", **arguments)
            self.assertFalse((root / "overlapping").exists())

            from lumacam_pipeline.ob_footprint_io import plan_reference
            from lumacam_pipeline.prepared_inputs import _source_records

            config["corrections"].update(beam_enabled=True, beamhistory_path=str(beam), n_tpx_per_image=1)
            selected_rows = _source_records(reference_source, config, beam_path=beam, file_filter="3to1000",
                                            source_role="reference")
            selected_rows[0]["windows"][0]["file_name"] = "different-count-contributing-file.tpx3"
            with self.assertRaisesRegex(ContractError, "OB_FOOTPRINT_COUNT_WINDOWS_MISMATCH"):
                plan_reference(config, reference_source, beam_path=beam, target_dose=120.,
                               file_filter="3to1000", primary_records=selected_rows)

            for index, products in enumerate(((8., 16.), (16., 8.))):
                for frame, info, value in zip(frames, metadata, products):
                    tifffile.imwrite(frame, np.full((6, 6), value, np.float32))
                    write_count_frames(info.parent, [(frame, 0, 2)], declare_run=False)
                result_dir = root / f"reconstructions-{index}"
                with self.assertRaisesRegex(ContractError, "OB_FOOTPRINT_CONFLICTING_RECONSTRUCTIONS"):
                    data.run_operando_pipeline(layout / "final" / sample, reference_dir=reference_source,
                                               results_dir=result_dir, **arguments)
                self.assertFalse(result_dir.exists())

            frames[1].write_bytes(frames[0].read_bytes())
            write_count_frames(metadata[1].parent, [(frames[1], 0, 2)], declare_run=False)
            exact_copy = data.run_operando_pipeline(layout / "final" / sample, reference_dir=reference_source,
                                                    results_dir=root / "exact-copy", **arguments)
            weights = exact_copy["dose_normalization"]["reference_weights"]
            self.assertEqual([row["weight"] for row in weights], [1., 0.])

    def test_actual_witness_admission_and_checked_pixels(self):
        from test_ob_footprint_core import CIRCLE, RADIUS, SHAPE, draft, position

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _, layout, sample, reference, config = fixture(root, durations=(2.,), values=(4.,),
                                                            refs=(8.,), ref_durations=(2.,))
            _, _, witness, witness_runs = make_markerless_proposal(root, experiment="exp006_witness", values=(9.,))
            names = lambda experiment: layout / "final" / experiment / "3to1000"
            sample_frame = next(names(sample).glob("*00000*.tiff"))
            first_frame = next(names(reference).glob("*00000*.tiff"))
            witness_frame = next(names(witness).glob("*00000*.tiff"))
            tifffile.imwrite(sample_frame, np.full(SHAPE, 4., np.float32))
            tifffile.imwrite(first_frame, np.where(RADIUS <= CIRCLE["radius"], 100., 250.).astype(np.float32))
            witness_pixels = np.full(SHAPE, 100.5, np.float32)
            tifffile.imwrite(witness_frame, witness_pixels)
            witness_metadata = layout / "metadata" / witness / witness_runs[0]
            first_metadata = layout / "metadata" / reference / f"{reference}_00000"
            write_count_frames(first_metadata, [(first_frame, 0, 2)])
            recipe = root / "witness.json"
            selected = draft("rim")
            selected["rim"]["dose_relative_uncertainty"] = .001
            selected["validation"] = position("witness", circle={**CIRCLE, "radius": 210.}, supplemental=True)
            selected["validation"]["source_dir"] = str(layout / "final" / witness)
            recipe.write_text(json.dumps(selected))
            beam = root / "witness-beam.csv"
            arguments = dict(reference_dir=layout / "final" / reference, ob_footprint_recipe=recipe,
                             scientific_policy="v3", beamhistory_path=beam, beam_enabled=True,
                             reference_bin_x=1, reference_bin_y=1, file_filter="3to1000",
                             beam_max_interval_seconds=2., n_tpx_per_image=1,
                             count_window_attestation=config["timing"]["count_window_attestation"])

            expected = {
                "measured": "eligible_for_independent_comparison",
                "copied": "source_or_acquisition_group_not_independent",
                "recut": "overlapping_verified_exposure_windows",
                "attested": "unverified_common_reference_or_dose_basis",
                "nonpositive": "unverified_common_reference_or_dose_basis",
                "held": "estimated_dose",
            }
            for name, status in expected.items():
                with self.subTest(witness=name):
                    start = {"recut": 1, "held": 8}.get(name, 4)
                    tifffile.imwrite(witness_frame, witness_pixels)
                    if name == "copied":
                        witness_frame.write_bytes(first_frame.read_bytes())
                    write_count_frames(witness_metadata, [(witness_frame, start, start + 2)], declare_run=False)
                    if name == "attested":
                        Path(str(witness_frame) + ".count_windows.json").unlink()
                    beam.write_text("".join(f"2026-01-01T00:00:{sec:02d}Z,{0 if name == 'nonpositive' and sec == 4 else 2}\n"
                                            for sec in (0, 2, 4, 6, 8, 12)))
                    policy = ({"beam_gap_policy": "bounded_hold", "beam_gap_hold_seconds": 5.}
                              if name == "held" else {})
                    result = data.run_operando_pipeline(layout / "final" / sample, results_dir=root / name,
                                                        **arguments, **policy)
                    qc = result["ob_footprint"]["diagnostics"]
                    self.assertEqual(qc["rim"]["independent_reference_status"], status)
                    self.assertGreater(qc["counts"]["estimated"], 0)
                    if name == "measured":
                        self.assertGreater(qc["counts"]["externally_checked"], 0)
                    else:
                        self.assertEqual(qc["counts"]["externally_checked"], 0)
                    if name == "nonpositive":
                        self.assertEqual(qc["position_dose"]["witness"]["frames"][0]["verification"],
                                         "missing_or_nonpositive_dose")

    def test_invalid_orientation_and_legacy_usage_fail_before_writes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _, layout, sample, reference, _, config = measured_fixture(root)
            recipe = config["corrections"]["ob_footprint_recipe"]
            reference_dir = layout / "final" / reference
            arguments = dict(reference_dir=reference_dir, results_dir=root / "new", ob_footprint_recipe=recipe,
                             file_filter="3to1000", nominal_exposure_seconds=2.)
            with self.assertRaisesRegex(ContractError, "OB_FOOTPRINT_POLICY_REQUIRED"):
                data.run_operando_pipeline(layout / "final" / sample, **arguments)
            sample_tiff = next((layout / "final" / sample / "3to1000").glob("*00000*.tiff"))
            pixels = tifffile.imread(sample_tiff)
            tifffile.imwrite(sample_tiff, pixels, extratags=[(274, "H", 1, 6, False)])
            with self.assertRaisesRegex(ContractError, "OB_FOOTPRINT_GRID_MISMATCH"):
                data.run_operando_pipeline(layout / "final" / sample, scientific_policy="v3", **arguments)
            self.assertFalse((root / "new").exists())


if __name__ == "__main__":
    unittest.main()
