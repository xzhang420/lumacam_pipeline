"""Storage and compatibility checks for the detailed beam-correction artifact."""

from copy import deepcopy
import csv
from datetime import timezone
import gzip
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from lumacam_pipeline import beam_log
from lumacam_pipeline.time_contract import ContractError


ORIGIN = pd.Timestamp("2026-01-01T00:00:00.000000007Z")


def _source(marker, identity):
    return {
        "data_identity": identity,
        "source_marker": marker,
        "timestamp_parsing": [
            {"line": index, "record": f"original timestamp and its interpretation {index}"}
            for index in range(250)
        ],
        "duplicate_groups": [{"source_row_count": 2, "mean": 3.0}],
    }


def _observations():
    first = _source("primary-marker", "same-identity")
    equal = deepcopy(first)
    equal["timestamp_parsing"] = [dict(reversed(tuple(row.items()))) for row in equal["timestamp_parsing"]]
    equal = dict(reversed(tuple(equal.items())))
    changed = _source("changed-marker", "same-identity")
    independent = _source("separate-marker", "second-identity")
    return first, equal, changed, independent


def _frame(index, source):
    time = ORIGIN + pd.Timedelta(index, unit="ns")
    delayed = index % 3 == 0
    return {
        "image_index": index,
        "filename": f"image_{index:04d}.tiff",
        "time": time,
        "beam_integral": None if delayed else 60.0 * index,
        "relative_factor": None if delayed else 2.0,
        "exposure_windows": [{"start_unix_ns": time.value, "end_unix_ns": time.value + 20}],
        "beam_provenance": {
            **source,
            "source_files": ["synthetic.csv"],
            "supporting_intervals": [{"sample": index, "beam_count": 3.0}],
            "gap_audit": {"action": "beam_disruption" if delayed else "held"},
        },
    }


class CompactBeamStorageTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.path = self.root / beam_log.BEAM_LOG_FILENAME

    def test_interleaved_sources_grow_by_local_payload_only(self):
        sources = _observations()
        observations = {id(source["timestamp_parsing"]) for source in sources}
        rows = [_frame(index, sources[index % len(sources)]) for index in range(192)]
        canonical_json = beam_log._canonical_json
        serialized_observations = []

        def count_observations(value):
            if id(value) in observations:
                serialized_observations.append(id(value))
            return canonical_json(value)

        small = self.root / "small.json.gz"
        beam_log.save_obint_beam_log(rows[:12], small)
        with patch.object(beam_log, "_canonical_json", side_effect=count_observations):
            self.assertEqual(beam_log.save_obint_beam_log(rows, self.path), self.path)
        self.assertCountEqual(serialized_observations, observations)

        small_payload = gzip.decompress(small.read_bytes())
        large_payload = gzip.decompress(self.path.read_bytes())
        decoded = beam_log.read_compact_beam_log(self.path)
        self.assertEqual(decoded["schema"], "lumacam.obint_beam_log.v1")
        self.assertEqual(len(decoded["shared_beam_provenance"]), 3)
        for marker in (b"primary-marker", b"changed-marker", b"separate-marker"):
            self.assertEqual(small_payload.count(marker), 1)
            self.assertEqual(large_payload.count(marker), 1)
        self.assertEqual(
            [row["beam_provenance"]["common_index"] for row in decoded["frames"]],
            [0, 0, 1, 2] * 48,
        )
        extra_frame_bytes = sum(
            1 + len(json.dumps(row, separators=(",", ":"))) for row in decoded["frames"][12:]
        )
        self.assertEqual(len(large_payload) - len(small_payload), extra_frame_bytes)
        self.assertGreater(len(large_payload), len(small_payload))
        self.assertGreater(self.path.stat().st_size, small.stat().st_size)

        restored = beam_log.load_obint_beam_log(self.path)
        self.assertEqual(restored, rows)
        self.assertEqual([row["time"].value for row in restored], list(range(ORIGIN.value, ORIGIN.value + 192)))
        self.assertIs(restored[0]["beam_provenance"]["timestamp_parsing"],
                      restored[1]["beam_provenance"]["timestamp_parsing"])

    def test_equal_serialized_values_and_nearby_scalar_types(self):
        records = [True, np.bool_(True), 1, np.int32(1), 1.0, np.float64(1.0), 0.0, -0.0, None, False]
        rows = [
            {"time": ORIGIN, "beam_provenance": {"data_identity": "one", "typed": scalar}}
            for scalar in records
        ]
        rows.extend([
            {"time": None, "beam_provenance": {"data_identity": "one", "typed": [ORIGIN, timezone.utc, {2: 0, "1": 1}]}},
            {"time": None, "beam_provenance": {"typed": (ORIGIN.isoformat(), "UTC", {"1": 1, "2": 0}), "data_identity": "one"}},
        ])
        beam_log.save_obint_beam_log(rows, self.path)
        packed = beam_log.read_compact_beam_log(self.path)
        self.assertEqual(
            [frame["beam_provenance"]["common_index"] for frame in packed["frames"]],
            [0, 0, 1, 1, 2, 2, 3, 4, 5, 6, 7, 7],
        )
        shared = packed["shared_beam_provenance"]
        self.assertIs(type(shared[0]["typed"]), bool)
        self.assertIs(type(shared[1]["typed"]), int)
        self.assertIs(type(shared[2]["typed"]), float)
        self.assertEqual(np.signbit(shared[3]["typed"]), False)
        self.assertEqual(np.signbit(shared[4]["typed"]), True)
        self.assertIsNone(shared[5]["typed"])
        self.assertEqual(shared[7]["typed"], [ORIGIN.isoformat(), "UTC", {"1": 1, "2": 0}])

    def test_missing_and_nonfinite_wire_values_are_preserved(self):
        rows = [
            {"time": pd.NaT, "integral": np.nan, "beam_provenance": {"marker": np.nan}},
            {"time": None, "integral": None, "beam_provenance": {"marker": float("nan")}},
            {"integral": 0, "beam_provenance": {"marker": np.float32("inf")}},
            {"time": ORIGIN, "integral": float("-inf"), "beam_provenance": {"marker": None}},
        ]
        beam_log.save_obint_beam_log(rows, self.path)
        self.assertEqual(len(beam_log.read_compact_beam_log(self.path)["shared_beam_provenance"]), 3)
        restored = beam_log.load_obint_beam_log(self.path)
        self.assertIs(restored[0]["time"], pd.NaT)
        self.assertTrue(np.isnan(restored[0]["integral"]))
        self.assertIsNone(restored[1]["time"])
        self.assertIsNone(restored[1]["integral"])
        self.assertNotIn("time", restored[2])
        self.assertEqual(restored[2]["integral"], 0)
        self.assertEqual(restored[2]["beam_provenance"]["marker"], float("inf"))
        self.assertEqual(restored[3]["integral"], float("-inf"))

    def test_previous_v1_and_legacy_csv_inputs(self):
        with gzip.open(self.path, "wt", encoding="utf-8") as handle:
            json.dump({
                "schema": "lumacam.obint_beam_log.v1",
                "shared_beam_provenance": [{"old": True, "original_timestamps": ["unchanged"]}],
                "frames": [{"filename": "old.tif", "time": ORIGIN.isoformat(),
                            "beam_provenance": {"common_index": 0, "frame": {"supporting_intervals": [4]}}}],
            }, handle)
        self.assertEqual(beam_log.load_obint_beam_log(self.path), [
            {"filename": "old.tif", "time": ORIGIN, "beam_provenance": {
                "old": True, "original_timestamps": ["unchanged"], "supporting_intervals": [4],
            }},
        ])

        legacy = self.root / "obint_beam_log.csv"
        legacy.write_text("filename,time,beam_provenance,beam_integral\n"
                          "one.tif,2026-01-01 00:00:00.123456,{'old': True},0\n"
                          "two.tif,invalid,,\n", encoding="utf-8")
        restored = beam_log.load_obint_beam_log(legacy)
        self.assertEqual(restored[0]["time"], pd.Timestamp("2026-01-01 00:00:00.123456"))
        self.assertEqual(restored[0]["beam_provenance"], "{'old': True}")
        self.assertEqual(restored[0]["beam_integral"], 0)
        self.assertIs(restored[1]["time"], pd.NaT)
        self.assertTrue(np.isnan(restored[1]["beam_integral"]))
        self.assertEqual(beam_log.load_obint_beam_log(self.root / "missing.csv"), [])

    def test_only_explicit_inspection_export_contains_scalar_columns(self):
        legacy = self.root / "obint_beam_log.csv"
        legacy.write_bytes(b"existing historical log\n")
        first = _frame(1, _source("source", "id"))
        first.update({"tpx3_beam_integrals_json": "[]", "json_text": '{"sample": 1}',
                      "repr_text": "({'old': True},)", "conditional": "image", "exact_ns": ORIGIN.value})
        second = _frame(2, _source("source", "id"))
        second["conditional"] = {"nested": "record"}
        with self.assertRaises(ValueError):
            beam_log.save_obint_beam_log([first, second], legacy)
        self.assertEqual(legacy.read_bytes(), b"existing historical log\n")

        inspection = self.root / beam_log.SCALAR_BEAM_LOG_FILENAME
        self.assertEqual(beam_log.export_beam_log_scalars([first, second], inspection), inspection)
        with inspection.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(rows, [
            {"image_index": "1", "filename": "image_0001.tiff", "time": "2026-01-01T00:00:00.000000008+00:00",
             "beam_integral": "60.0", "relative_factor": "2.0", "exact_ns": str(ORIGIN.value)},
            {"image_index": "2", "filename": "image_0002.tiff", "time": "2026-01-01T00:00:00.000000009+00:00",
             "beam_integral": "120.0", "relative_factor": "2.0", "exact_ns": ""},
        ])
        with self.assertRaisesRegex(ValueError, "omit evidence"):
            beam_log.load_obint_beam_log(inspection)

    def test_failed_serialization_preserves_artifact_and_successful_retry_is_deterministic(self):
        source = _source("source", "id")
        rows = [_frame(0, source), _frame(1, source)]
        record = beam_log.write_processing_beam_log(rows, self.root / "obint_metadata.json")
        self.assertEqual(record, {"beam_log_path": self.path.name, "beam_log_count": 2,
                                  "beam_log_sha256": beam_log.beam_log_sha256(self.path)})
        original = self.path.read_bytes()
        self.path.chmod(0o640)
        invalid = [*rows, {"time": ORIGIN, "unsupported": object()}]
        with self.assertRaises(TypeError):
            beam_log.save_obint_beam_log(invalid, self.path)
        self.assertEqual(self.path.read_bytes(), original)
        self.assertEqual(list(self.root.iterdir()), [self.path])
        with self.assertRaises(TypeError):
            beam_log.save_obint_beam_log(invalid, self.root / "new.json.gz")
        self.assertEqual(list(self.root.iterdir()), [self.path])

        reordered = [dict(reversed(tuple(row.items()))) for row in rows]
        beam_log.save_obint_beam_log(reordered, self.path)
        self.assertEqual(self.path.read_bytes(), original)
        self.assertEqual(self.path.stat().st_mode & 0o777, 0o640)
        self.assertEqual(beam_log.load_obint_beam_log(self.path), rows)

    def test_changed_frame_preserves_published_bytes(self):
        rows = [_frame(0, _source("source", "id"))]
        metadata_path = self.root / "obint_metadata.json"
        record = beam_log.write_processing_beam_log(rows, metadata_path)
        original = self.path.read_bytes()
        expected = record["beam_log_sha256"]
        changed = [{**rows[0], "beam_integral": 0}]
        with self.assertRaises(ContractError) as caught:
            beam_log.write_processing_beam_log(changed, metadata_path, expected_sha256=expected)
        self.assertEqual(caught.exception.code, "DOSE_OUTPUT_CONFLICT")
        self.assertEqual(self.path.read_bytes(), original)
        self.assertEqual(list(self.root.iterdir()), [self.path])
        self.assertEqual(beam_log.write_processing_beam_log(rows, metadata_path, expected_sha256=expected), record)

    def test_equivalent_rerun_preserves_different_published_gzip_encoding(self):
        rows = [
            {"time": ORIGIN, "notes": "synthetic evidence " * 70_000},
            {"time": ORIGIN + pd.Timedelta(1, unit="ns"), "beam_integral": None},
        ]
        metadata_path = self.root / "obint_metadata.json"
        canonical = beam_log.write_processing_beam_log(rows, metadata_path)
        content = gzip.decompress(self.path.read_bytes())
        with self.path.open("wb") as raw:
            with gzip.GzipFile(filename="other-host", fileobj=raw, mode="wb", compresslevel=9, mtime=123) as handle:
                handle.write(content)
        published = self.path.read_bytes()
        digest = beam_log.beam_log_sha256(self.path)
        self.assertNotEqual(digest, canonical["beam_log_sha256"])
        self.assertEqual(gzip.decompress(published), content)

        result = beam_log.write_processing_beam_log(rows, metadata_path, expected_sha256=digest)
        self.assertEqual(result, {**canonical, "beam_log_sha256": digest})
        self.assertEqual(self.path.read_bytes(), published)

        changed = [rows[0], {**rows[1], "beam_integral": 0}]
        with self.assertRaisesRegex(ContractError, "DOSE_OUTPUT_CONFLICT.*differs"):
            beam_log.write_processing_beam_log(changed, metadata_path, expected_sha256=digest)
        self.assertEqual(self.path.read_bytes(), published)
        self.assertEqual(list(self.root.iterdir()), [self.path])

    def test_bound_log_digest_is_verified_before_accepting_same_content(self):
        rows = [_frame(0, _source("source", "id"))]
        metadata_path = self.root / "obint_metadata.json"
        original = beam_log.write_processing_beam_log(rows, metadata_path)
        expected = original["beam_log_sha256"]
        rewrapped = gzip.compress(gzip.decompress(self.path.read_bytes()), mtime=123)
        self.path.write_bytes(rewrapped)

        with self.assertRaisesRegex(ContractError, "DOSE_OUTPUT_CONFLICT.*has changed"):
            beam_log.write_processing_beam_log(rows, metadata_path, expected_sha256=expected)
        self.assertEqual(self.path.read_bytes(), rewrapped)

        self.path.unlink()
        with self.assertRaisesRegex(ContractError, "DOSE_OUTPUT_CONFLICT.*verify"):
            beam_log.write_processing_beam_log(rows, metadata_path, expected_sha256=expected)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_packed_reader_checks_gzip_and_reference_bounds(self):
        for index in (-1, 1, True, "0"):
            with self.subTest(index=index):
                self.path.write_bytes(gzip.compress(json.dumps({
                    "schema": "lumacam.obint_beam_log.v1",
                    "shared_beam_provenance": [{}],
                    "frames": [{"beam_provenance": {"common_index": index, "frame": {}}}],
                }).encode("utf-8")))
                with self.assertRaisesRegex(ValueError, "provenance reference"):
                    beam_log.read_compact_beam_log(self.path)

        beam_log.save_obint_beam_log([], self.path)
        self.assertEqual(beam_log.load_obint_beam_log(self.path), [])
        self.path.write_bytes(self.path.read_bytes()[:-1])
        with self.assertRaises(EOFError):
            beam_log.read_compact_beam_log(self.path)
