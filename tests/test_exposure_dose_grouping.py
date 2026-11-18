"""Sample-side legacy grouping continuity, including a short final group.

The fixture author supplies measured, disjoint windows and analytic doses; no
pipeline grouping/integration helper supplies the expected values. Serialized
float32 images use rtol=atol=1e-6; float64 dose/factor checks use 1e-10/1e-12.
"""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
import tifffile

from lumacam_pipeline import dose_normalization as contract
from lumacam_pipeline.batch import prepare_shared_ob_background
from lumacam_pipeline.legacy_backend import operando_data as data
from lumacam_pipeline.prepared_inputs import (
    prepared_normalization,
    validate_processing_correction_inputs,
)
from lumacam_pipeline.presets import create_session
from lumacam_pipeline.section import SectionState
from lumacam_pipeline.time_contract import ContractError


BASE = pd.Timestamp("2026-01-01T00:00:00Z")
VARIANT = "3to1000"
TARGET_DOSE = 9180.0 / 7.0  # 60 * (2*19 + 5*23) / (2+5).
SAMPLE_DURATIONS = (4.0, 6.0, 0.5)
SAMPLE_DOSES = (13.0, 58.0, 8.5)
SAMPLE_GROUPS = ((0, 1, 2), (3, 4, 5), (6,))
ATTESTATION = (
    "Synthetic author: each legacy TIFF was generated from precisely its "
    "listed TPX windows, with counts equal to two times the integrated dose."
)


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _inventory(root):
    return {
        str(path.relative_to(root)): _digest(path)
        for path in Path(root).rglob("*") if path.is_file()
    }


def _window(index, start, duration, *, prefix="sample"):
    return {
        "frame_index": index,
        "file_name": f"{prefix}_{index}.tpx3",
        "start_unix_ns": BASE.value + int(start * 10**9),
        "end_unix_ns": BASE.value + int((start + duration) * 10**9),
        "timing_source": "synthetic_count_generation",
        "timing_quality": "measured",
    }


def _binding_windows(windows):
    return [
        {key: row[key] for key in ("file_name", "start_unix_ns", "end_unix_ns")}
        for row in windows
    ]


def _write_manifest(folder, windows):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "tpx3_exposure_manifest.json").write_text(json.dumps({
        "schema": "lumacam-tpx3-exposure-manifest", "schema_version": 1,
        "frames": windows,
    }), encoding="utf-8")


def _write_binding(path, windows):
    Path(str(path) + ".count_windows.json").write_text(json.dumps({
        "schema": "lumacam-count-window-binding", "schema_version": 1,
        "source_sha256": _digest(path),
        "included_records": [row["file_name"] for row in windows],
        "excluded_records": [], "included_windows": _binding_windows(windows),
    }), encoding="utf-8")


def _fixture(root, *, verified):
    sample = root / "legacy_sample"
    final = sample / "sample_run" / "final"
    final.mkdir(parents=True)
    # Window dose = duration * forward-held beam. The acquisition gaps count
    # toward neither included duration nor dose, and the last TIFF has 1 TPX.
    windows = [
        _window(index, start, duration)
        for index, (start, duration) in enumerate(
            ((0, 1), (3, 2), (6, 1), (10, 3), (14, 1), (17, 2), (22, 0.5))
        )
    ]
    _write_manifest(sample / "sample_run" / "metadata", windows)
    sources = []
    for index, (dose, group) in enumerate(zip(SAMPLE_DOSES, SAMPLE_GROUPS)):
        source = final / f"sample_{index}_sumImage_{VARIANT}.tiff"
        counts = np.full((6, 6), 2 * dose, np.float32)
        counts[0, 0] = 0  # A supported zero count must remain valid.
        tifffile.imwrite(source, counts)
        if verified:
            _write_binding(source, [windows[slot] for slot in group])
        sources.append(source)

    # A canonical proposal permits the public shared-OB preparation API while
    # the sample remains an actual legacy, multi-TIFF run in every execution.
    proposal = root / "reference_proposal"
    layout = proposal / "data" / "experiments"
    reference = "exp001_OB"
    metadata = layout / "metadata" / reference
    runs = [f"{reference}_{index:05d}" for index in range(2)]
    metadata.mkdir(parents=True)
    (metadata / "experiment.json").write_text(json.dumps({
        "experiment": reference, "expected_runs": runs,
        "runs": {name: {"status": "completed"} for name in runs},
    }), encoding="utf-8")
    for index, (run, start, duration, dose) in enumerate(
        zip(runs, (30, 35), (2, 5), (38.0, 115.0))
    ):
        (layout / "tpx3Files" / reference / run).mkdir(parents=True)
        ref_windows = [_window(0, start, duration, prefix=f"reference_{index}")]
        _write_manifest(metadata / run, ref_windows)
        ref_final = layout / "final" / reference / VARIANT
        ref_final.mkdir(parents=True, exist_ok=True)
        path = ref_final / f"{run}_sumImage_{VARIANT}.tiff"
        tifffile.imwrite(path, np.full((6, 6), 4 * dose, np.float32))
        _write_binding(path, ref_windows)

    beam = root / "beam.csv"
    levels = ((0, 2), (3, 3), (6, 5), (10, 7), (14, 11),
              (17, 13), (22, 17), (30, 19), (35, 23), (40, 23))
    beam.write_text("".join(
        f"{(BASE + pd.Timedelta(seconds=second)).isoformat()},"
        f"{next(level for start, level in reversed(levels) if second >= start)}\n"
        for second in range(41)
    ), encoding="utf-8")
    config = {
        "workflow": {"role": "processing", "scientific_policy": "v3"},
        "project": {"data_path": str(sample), "variant": VARIANT,
                    "result_root": str(root / "session_results")},
        "corrections": {
            "beam_enabled": True, "beamhistory_path": str(beam),
            "reference_dir": str(layout / "final" / reference),
            "reference_beamhistory_path": str(beam),
            "reference_bin_x": 1, "reference_bin_y": 1,
            "n_tpx_per_image": 3, "file_filter": VARIANT,
        },
        "timing": {"beam_max_interval_seconds": 1,
                   "count_window_attestation": "" if verified else ATTESTATION},
        "background": {"enabled": False}, "reports": {"enabled": False},
    }
    return sample, proposal, reference, sources, windows, config


class ExposureDoseGroupingTests(unittest.TestCase):
    def _session(self, config, name):
        values = deepcopy(config)
        values["project"]["analysis_name"] = name
        session = create_session("exsitu", values)
        outcome = session.run("project")
        self.assertEqual(outcome.state, SectionState.COMPLETED, outcome.message)
        self.assertEqual(session.artifacts.require("dataset").layout_type, "legacy")
        self.assertEqual(len(session.artifacts.require("dataset").runs), 1)
        self.assertEqual(len(session.artifacts.require("source_products")), 3)
        return session

    def _assert_group_evidence(self, records, sources, windows, *, verified):
        self.assertEqual([row["source_path"] for row in records],
                         [str(path.resolve()) for path in sources])
        for row, source, group, duration, dose in zip(
            records, sources, SAMPLE_GROUPS, SAMPLE_DURATIONS, SAMPLE_DOSES
        ):
            with self.subTest(source=source.name):
                expected = [windows[slot] for slot in group]
                self.assertEqual(row["source_sha256"], _digest(source))
                np.testing.assert_allclose(row["included_effective_exposure_s"], duration,
                                           rtol=1e-10, atol=1e-12)
                np.testing.assert_allclose(row["total_beam_integral"], dose,
                                           rtol=1e-10, atol=1e-12)
                np.testing.assert_allclose(row["factor"], dose / TARGET_DOSE,
                                           rtol=1e-10, atol=1e-12)
                self.assertEqual(_binding_windows(row["windows"]), _binding_windows(expected))
                self.assertEqual(row["timing_classes"], ["measured"])
                identity = row["count_window_identity"]
                self.assertEqual(identity["included_records"],
                                 [item["file_name"] for item in expected])
                self.assertEqual(identity["excluded_records"], [])
                if verified:
                    self.assertEqual(identity["status"], "verified")
                    self.assertEqual(identity["source_sha256"], _digest(source))
                    self.assertEqual(identity["included_windows"], _binding_windows(expected))
                    self.assertEqual(row["count_window_binding_sha256"],
                                     _digest(str(source) + ".count_windows.json"))
                else:
                    self.assertEqual(identity["status"], "legacy_attested")
                    self.assertFalse(identity["independently_verified"])
                    self.assertEqual(identity["attestation"], ATTESTATION)
                    self.assertIsNone(row["count_window_binding_sha256"])

    def _assert_result(self, result, sources, windows, *, verified):
        self.assertEqual(result["status"], "complete")
        self.assertTrue(result["publication_allowed"])
        inventory = result["source_inventory"]
        self.assertEqual(inventory["failed_sources"], [])
        self.assertEqual(inventory["selected_sources"], [str(path) for path in sources])
        self.assertEqual(inventory["successful_sources"], [str(path) for path in sources])
        self.assertEqual(result["dose_input_frame_count"], 3)
        self.assertEqual(len(result["successful_outputs"]), 3)
        self._assert_group_evidence(result["dose_input_records"], sources, windows, verified=verified)
        basis = result[contract.FIELD]
        np.testing.assert_allclose(basis["target_dose"], TARGET_DOSE, rtol=1e-10, atol=1e-12)
        self.assertEqual(basis["reference_scale_source"], "selected_reference_images")
        self.assertEqual([row["weight"] for row in basis["reference_weights"]], [0.5, 0.5])
        self.assertEqual([row["total_beam_integral"] for row in basis["reference_frames"]], [38.0, 115.0])
        self.assertEqual([row["included_effective_exposure_s"] for row in basis["reference_frames"]], [2.0, 5.0])
        log = result["beam_log"]
        self.assertEqual([row["filename"] for row in log], [path.name for path in sources])
        self.assertEqual([row["image_index"] for row in log], [0, 1, 2])
        self.assertEqual([row["exposure_window_count"] for row in log], [3, 3, 1])
        np.testing.assert_allclose([row["relative_factor"] for row in log],
                                   np.array(SAMPLE_DOSES) / TARGET_DOSE, rtol=1e-10, atol=1e-12)
        expected_image = np.full((6, 6), 0.5, np.float32)
        expected_image[0, 0] = 0
        images = []
        for path in result["successful_outputs"]:
            image = tifffile.imread(path)
            np.testing.assert_allclose(image, expected_image, rtol=1e-6, atol=1e-6)
            with np.load(str(path) + ".validity.npz", allow_pickle=False) as states:
                self.assertTrue(np.all(states["valid"]))
                self.assertFalse(np.any(states["imputed"]))
                self.assertFalse(np.any(states["masked_out"]))
            images.append(image)
        return images

    def _exercise_parity(self, root, *, verified):
        sample, proposal, reference, sources, windows, config = _fixture(root, verified=verified)
        source_before = _inventory(sample)
        reference_before = _inventory(proposal / "data" / "experiments")
        session = self._session(config, "raw")
        before = _inventory(root)
        evidence = validate_processing_correction_inputs(
            session.config, session.artifacts.require("dataset"),
            session.artifacts.require("source_products"),
        )
        self.assertEqual(before, _inventory(root), "Preflight must be read-only")
        for row, group, duration, dose in zip(
            evidence["sample_records"], SAMPLE_GROUPS, SAMPLE_DURATIONS, SAMPLE_DOSES
        ):
            self.assertEqual(_binding_windows(row["windows"]),
                             _binding_windows([windows[index] for index in group]))
            self.assertEqual(row["beam_metrics"]["total_effective_exposure_s"], duration)
            self.assertEqual(row["beam_metrics"]["total_beam_integral"], dose)
        outcome = session.run("corrections")
        self.assertEqual(outcome.state, SectionState.COMPLETED, outcome.message)
        public = session.artifacts.require("correction_result")
        expected = self._assert_result(public, sources, windows, verified=verified)

        direct_options = {
            "beamhistory_path": config["corrections"]["beamhistory_path"],
            "scientific_policy": "v3", "n_tpx_per_image": 3,
            "reference_bin_x": 1, "reference_bin_y": 1, "file_filter": VARIANT,
            "beam_max_interval_seconds": 1,
            "count_window_attestation": None if verified else ATTESTATION,
        }
        direct = data.run_operando_pipeline(
            sample, reference_dir=config["corrections"]["reference_dir"],
            reference_beamhistory_path=config["corrections"]["reference_beamhistory_path"],
            results_dir=root / "direct_raw", **direct_options,
        )

        prepared_config = deepcopy(config)
        shared = prepare_shared_ob_background(
            proposal, reference, config=prepared_config, prepare_background=False,
        )
        prepared_meta = prepared_normalization(shared.prepared_reference_path, role="reference")
        self.assertEqual(prepared_meta[contract.FIELD], public[contract.FIELD])
        np.testing.assert_allclose(tifffile.imread(shared.prepared_reference_path),
                                   4 * TARGET_DOSE, rtol=1e-6, atol=1e-6)
        # Shared preparation selects its proposal; restore only the sample's
        # explicit project choice before consuming the prepared reference.
        prepared_config["project"] = deepcopy(config["project"])
        prepared_session = self._session(prepared_config, "shared")
        outcome = prepared_session.run("corrections")
        self.assertEqual(outcome.state, SectionState.COMPLETED, outcome.message)
        shared_public = prepared_session.artifacts.require("correction_result")
        shared_direct = data.run_operando_pipeline(
            sample, processed_reference_path=shared.prepared_reference_path,
            results_dir=root / "direct_shared", **direct_options,
        )
        for name, result in (("direct", direct), ("shared_public", shared_public),
                             ("shared_direct", shared_direct)):
            with self.subTest(entry_point=name):
                images = self._assert_result(result, sources, windows, verified=verified)
                self.assertEqual(result[contract.FIELD], public[contract.FIELD])
                self.assertEqual(result["dose_input_records"], public["dose_input_records"])
                for actual, baseline in zip(images, expected):
                    np.testing.assert_allclose(actual, baseline, rtol=1e-6, atol=1e-6)
        self.assertEqual(source_before, _inventory(sample), "Sample bytes/provenance changed")
        self.assertEqual(reference_before, _inventory(proposal / "data" / "experiments"),
                         "Reference bytes/provenance changed")

    def test_verified_sample_3_3_1_groups_public_direct_and_shared_parity(self):
        with tempfile.TemporaryDirectory() as temporary:
            self._exercise_parity(Path(temporary), verified=True)

    def test_attested_sample_3_3_1_groups_retains_nonverified_provenance(self):
        with tempfile.TemporaryDirectory() as temporary:
            self._exercise_parity(Path(temporary), verified=False)

    def test_wrong_final_group_binding_blocks_public_and_direct_without_writes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            sample, _, _, sources, windows, config = _fixture(root, verified=True)
            # Keep the correct final TIFF hash while claiming the first group's
            # records. This detects positional reassignment of the short group.
            binding_path = Path(str(sources[-1]) + ".count_windows.json")
            binding = json.loads(binding_path.read_text(encoding="utf-8"))
            binding["included_records"] = [windows[index]["file_name"] for index in SAMPLE_GROUPS[0]]
            binding["included_windows"] = _binding_windows([windows[index] for index in SAMPLE_GROUPS[0]])
            binding_path.write_text(json.dumps(binding), encoding="utf-8")
            session = self._session(config, "wrong_binding")
            before = _inventory(root)
            outcome = session.run("corrections")
            self.assertEqual(outcome.state, SectionState.FAILED)
            self.assertIn("COUNT_WINDOW_IDENTITY_MISMATCH", outcome.message)
            self.assertEqual(before, _inventory(root))
            with self.assertRaisesRegex(ContractError, "COUNT_WINDOW_IDENTITY_MISMATCH"):
                data.run_operando_pipeline(
                    sample, reference_dir=config["corrections"]["reference_dir"],
                    beamhistory_path=config["corrections"]["beamhistory_path"],
                    reference_beamhistory_path=config["corrections"]["reference_beamhistory_path"],
                    scientific_policy="v3", n_tpx_per_image=3, file_filter=VARIANT,
                    reference_bin_x=1, reference_bin_y=1, beam_max_interval_seconds=1,
                    results_dir=root / "direct_wrong_binding",
                )
            self.assertEqual(before, _inventory(root))
            self.assertFalse((root / "direct_wrong_binding").exists())


if __name__ == "__main__":
    unittest.main()
