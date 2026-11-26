"""Recorded beam-log links and provenance checks on synthetic processing runs."""

import gzip
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from lumacam_pipeline.batch import run_batch
from lumacam_pipeline.beam_log import BEAM_LOG_FILENAME, SCALAR_BEAM_LOG_FILENAME
from lumacam_pipeline.beam_log_reference import PROVENANCE_KEY
from lumacam_pipeline.handover import MANIFEST, _source_dependencies, file_digest, load_processed_images
from lumacam_pipeline.presets import create_session
from lumacam_pipeline.reports import create_report
from lumacam_pipeline.section import SectionState
from test_exposure_dose_normalization import fixture, inventory
from test_exposure_dose_repair1 import beam_only


def write_metadata(path, extra):
    path.write_text(json.dumps({"sections": {"obint_correction": {"extra": extra}}}), encoding="utf-8")


def read_extra(path):
    return json.loads(path.read_text(encoding="utf-8"))["sections"]["obint_correction"]["extra"]


class BeamLogConsumerTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.proposal, _, self.sample, _, self.config = fixture(self.root)
        beam_only(self.config)

    def completed(self, session, section):
        outcome = session.run(section)
        self.assertEqual(outcome.state, SectionState.COMPLETED, outcome.message)

    def corrected_session(self):
        session = create_session("exsitu", self.config)
        for section in ("project", "corrections"):
            self.completed(session, section)
        return session, Path(session.artifacts.require("results_dir"))

    def test_published_recorded_path_survives_relocation_and_detects_truncation(self):
        session, root = self.corrected_session()
        correction = session.artifacts.require("correction_result")
        metadata = Path(correction["metadata_path"])
        extra = read_extra(metadata)
        original = Path(correction["beam_log_path"])
        target = original.with_name("recorded beam evidence.json.gz")
        original.rename(target)
        extra["beam_log_path"] = target.name
        correction["beam_log_path"] = str(target)
        write_metadata(metadata, extra)
        self.completed(session, "images")

        relative = target.relative_to(root).as_posix()
        payload = json.loads((root / MANIFEST).read_text(encoding="utf-8"))
        self.assertEqual(payload["required_provenance"][PROVENANCE_KEY],
                         {"path": relative, "sha256": file_digest(target), "frame_count": 1})
        moved = self.root / "moved result"
        root.rename(moved)
        dataset = load_processed_images(moved, scientific_policy="v3")
        np.testing.assert_allclose(dataset["images"][0], 120)
        self.assertFalse(dataset["pixel_states"][0]["invalid"].any())
        with patch("lumacam_pipeline.beam_log_reference.read_compact_beam_log",
                   side_effect=AssertionError("Report must use the recorded compact-log identity.")):
            report = create_report(moved)["markdown"].read_text(encoding="utf-8")
        link = "[Detailed beam correction log](processing/recorded%20beam%20evidence.json.gz)"
        self.assertIn(link, report)
        self.assertNotIn(str(root), report)

        copied_log = moved / relative
        compressed = copied_log.read_bytes()
        (copied_log.parent / BEAM_LOG_FILENAME).write_bytes(compressed)
        copied_log.write_bytes(compressed[:-5])
        with self.assertRaisesRegex(ValueError, "Recorded beam correction log missing or changed"):
            load_processed_images(moved, scientific_policy="v3")
        report = create_report(moved)["markdown"].read_text(encoding="utf-8")
        self.assertIn("BEAM_LOG_UNAVAILABLE", report)
        self.assertIn("STALE_EVIDENCE", report)
        self.assertNotIn("[Detailed beam correction log]", report)

    def test_historical_absolute_csv_is_linked_without_reading_rows(self):
        self.config["corrections"]["enabled"] = False
        session = create_session("exsitu", self.config)
        for section in ("project", "images"):
            self.completed(session, section)
        root = Path(session.artifacts.require("results_dir"))
        metadata = root / "processing/processing_metadata.json"
        old_log = root / "processing/historical log.csv"
        old_log.write_text("time,beam_provenance\n2026-01-01 00:00:00.000000,{'large': [1]}\n", encoding="utf-8")
        (old_log.parent / SCALAR_BEAM_LOG_FILENAME).write_text("time\n", encoding="utf-8")
        write_metadata(metadata, {"beam_log_path": str(old_log), "beam_log_count": 1})
        open_path = Path.open

        def deny_historical_csv(path, *args, **kwargs):
            if path == old_log:
                raise AssertionError("Report must not open the historical CSV.")
            return open_path(path, *args, **kwargs)

        with patch.object(Path, "open", deny_historical_csv):
            report = create_report(root)["markdown"].read_text(encoding="utf-8")
        self.assertIn("[Detailed beam correction log](processing/historical%20log.csv)", report)
        self.assertEqual(load_processed_images(root)["status"], "complete")
        old_log.unlink()
        report = create_report(root)["markdown"].read_text(encoding="utf-8")
        self.assertIn("BEAM_LOG_UNAVAILABLE", report)
        self.assertNotIn("[Detailed beam correction log]", report)
        write_metadata(metadata, {"beam_log_path": None, "beam_log_count": 0})
        report = create_report(root)["markdown"].read_text(encoding="utf-8")
        self.assertNotIn("BEAM_LOG_UNAVAILABLE", report)

    def test_publication_checks_packed_evidence_even_with_matching_hash(self):
        session, root = self.corrected_session()
        correction = session.artifacts.require("correction_result")
        metadata = Path(correction["metadata_path"])
        path = Path(correction["beam_log_path"])
        extra = read_extra(metadata)
        # Gzip header followed by a reserved deflate block type.
        path.write_bytes(bytes.fromhex("1f8b08000000000000ff07"))
        extra["beam_log_sha256"] = correction["beam_log_sha256"] = file_digest(path)
        write_metadata(metadata, extra)

        outcome = session.run("images")
        self.assertEqual(outcome.state, SectionState.FAILED)
        self.assertIn("Invalid compact beam correction log", outcome.message)
        self.assertFalse((root / MANIFEST).exists())

    def test_compatible_repeat_retains_published_log_bytes_and_dataset_identity(self):
        session, root = self.corrected_session()
        self.completed(session, "images")
        manifest = root / MANIFEST
        original = json.loads(manifest.read_text(encoding="utf-8"))
        record = original["required_provenance"][PROVENANCE_KEY]
        path = root / record["path"]
        content = path.read_bytes()
        self.completed(session, "corrections")
        self.completed(session, "images")
        repeated = json.loads(manifest.read_text(encoding="utf-8"))
        self.assertEqual(path.read_bytes(), content)
        self.assertEqual(repeated["dataset_id"], original["dataset_id"])
        self.assertEqual(repeated["required_provenance"][PROVENANCE_KEY], record)

        repeated["required_provenance"][PROVENANCE_KEY]["frame_count"] += 1
        manifest.write_text(json.dumps(repeated), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "beam correction log row count differs"):
            load_processed_images(root)

    def test_corrections_only_batch_checks_bound_log_before_resume(self):
        args = dict(preset="exsitu", config=self.config,
                    sections=["project", "corrections"], batch_name="beam_resume")
        result = run_batch(self.proposal, [self.sample], **args).results[0]
        self.assertEqual(result.status, "completed", result.message)
        root = result.results_dir
        sentinel = root / "processing/batch_beam_resume.json"
        record = json.loads(sentinel.read_text(encoding="utf-8"))[PROVENANCE_KEY]
        log = root / record["path"]
        self.assertEqual(record["sha256"], file_digest(log))
        self.assertEqual(run_batch(self.proposal, [self.sample], **args).results[0].status, "skipped")

        log.rename(log.with_name("unrecorded.json.gz"))
        before = inventory(root)
        with patch("lumacam_pipeline.batch._prepare_reference_integral",
                   side_effect=AssertionError("A missing recorded log must block resume before preparation.")):
            with self.assertRaisesRegex(ValueError, "Recorded beam correction log missing or changed"):
                run_batch(self.proposal, [self.sample], **args)
        self.assertEqual(inventory(root), before)

    def test_corrections_only_batch_reruns_after_unpublished_log_is_superseded(self):
        self.config["corrections"]["beam_enabled"] = False
        args = dict(preset="exsitu", config=self.config,
                    sections=["project", "corrections"], batch_name="beam_resume")
        first = run_batch(self.proposal, [self.sample], **args).results[0]
        self.assertEqual(first.status, "completed", first.message)
        root = first.results_dir
        sentinel = root / "processing/batch_beam_resume.json"
        saved = json.loads(sentinel.read_text(encoding="utf-8"))[PROVENANCE_KEY]

        # A fresh corrections run on the same reconstructed image has revised
        # timing metadata. The unverified completion should remain on disk.
        layout = self.proposal / "data/experiments"
        acquisition = next((layout / "metadata" / self.sample).glob("*/acquisition.json"))
        acquisition.write_text(json.dumps({"started_at": "2026-01-01T00:00:04+00:00",
                                           "ended_at": "2026-01-01T00:00:06+00:00"}), encoding="utf-8")
        session, superseded = self.corrected_session()
        correction = session.artifacts.require("correction_result")
        self.assertEqual(superseded, root)
        self.assertFalse((root / MANIFEST).exists())
        current = file_digest(correction["beam_log_path"])
        self.assertNotEqual(current, saved["sha256"])
        self.assertEqual(json.loads(sentinel.read_text(encoding="utf-8"))[PROVENANCE_KEY], saved)

        result = run_batch(self.proposal, [self.sample], **args).results[0]
        self.assertEqual(result.status, "completed", result.message)
        self.assertEqual(json.loads(sentinel.read_text(encoding="utf-8"))[PROVENANCE_KEY]["sha256"], current)

    def test_valid_superseded_completion_path_does_not_skip_current_publication(self):
        args = dict(preset="exsitu", config=self.config,
                    sections=["project", "corrections", "images"], batch_name="beam_resume")
        first = run_batch(self.proposal, [self.sample], **args).results[0]
        self.assertEqual(first.status, "completed", first.message)
        root = first.results_dir
        sentinel = root / "processing/batch_beam_resume.json"
        saved = json.loads(sentinel.read_text(encoding="utf-8"))
        record = dict(saved[PROVENANCE_KEY])
        previous_log = root / "processing/previous-beam.json.gz"
        previous_log.write_bytes((root / record["path"]).read_bytes())
        saved[PROVENANCE_KEY]["path"] = previous_log.relative_to(root).as_posix()
        sentinel.write_text(json.dumps(saved), encoding="utf-8")

        result = run_batch(self.proposal, [self.sample], **args).results[0]
        self.assertEqual(result.status, "completed", result.message)
        self.assertEqual(json.loads(sentinel.read_text(encoding="utf-8"))[PROVENANCE_KEY], record)
        self.assertEqual(file_digest(previous_log), record["sha256"])

    def test_old_published_compact_log_and_metadata_remain_unchanged(self):
        session, root = self.corrected_session()
        self.completed(session, "images")
        manifest = root / MANIFEST
        payload = json.loads(manifest.read_text(encoding="utf-8"))
        record = payload["required_provenance"].pop(PROVENANCE_KEY)
        manifest.write_text(json.dumps(payload), encoding="utf-8")
        path = root / record["path"]
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            packed = json.load(handle)
        original = path.read_bytes()
        with gzip.open(path, "wt", encoding="utf-8", compresslevel=3) as handle:
            json.dump({key: packed[key] for key in ("schema", "shared_beam_provenance", "frames")}, handle)
        self.assertNotEqual(path.read_bytes(), original)
        metadata = root / "processing/processing_metadata.json"
        write_metadata(metadata, {"beam_log_path": str(path), "beam_log_count": record["frame_count"]})
        before = inventory(root)
        with patch("lumacam_pipeline.legacy_backend.operando_data.collect_and_copy_tiffs",
                   side_effect=AssertionError("The historical compact log must be protected before copies.")):
            outcome = session.run("corrections")
        self.assertEqual(outcome.state, SectionState.FAILED, outcome.message)
        self.assertIn("Existing published compact beam log", outcome.message)
        self.assertIn("Choose a new Analysis name", outcome.message)
        self.assertEqual(inventory(root), before)
        self.assertEqual(load_processed_images(root)["status"], "complete")

    def test_standalone_historical_compact_log_and_metadata_remain_unchanged(self):
        session, root = self.corrected_session()
        correction = session.artifacts.require("correction_result")
        log = Path(correction["beam_log_path"])
        metadata = Path(correction["metadata_path"])
        write_metadata(metadata, {"beam_log_path": str(log), "beam_log_count": 1})
        self.assertFalse((root / MANIFEST).exists())
        before = inventory(root)
        outcome = session.run("corrections")
        self.assertEqual(outcome.state, SectionState.FAILED, outcome.message)
        self.assertIn("Existing historical compact beam log", outcome.message)
        self.assertEqual(inventory(root), before)

    def test_shared_audit_traversal_retains_nested_source_dependencies(self):
        class CountVisits(dict):
            visits = 0

            def items(self):
                self.visits += 1
                return super().items()

        source = self.root / "beam-history.csv"
        source.write_text("synthetic source\n", encoding="utf-8")
        shared = CountVisits(source_content_records=[
            {"role": "beam_history", "path": str(source), "sha256": file_digest(source)},
        ])
        audit = {"beam_log": [{"beam_provenance": shared} for _ in range(20)]}
        session = SimpleNamespace(artifacts={"correction_result": audit}, config={})
        rows, _ = _source_dependencies(session, self.root)
        self.assertEqual(shared.visits, 1)
        self.assertEqual([(row["path"], row["sha256"]) for row in rows], [(source.name, file_digest(source))])
