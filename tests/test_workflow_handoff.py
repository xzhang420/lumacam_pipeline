"""Regressions at the public processing-to-analysis boundary."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import tifffile

from lumacam_pipeline.cli import main
from lumacam_pipeline.config import load_config, save_config
from lumacam_pipeline.handover import MANIFEST, file_digest, load_processed_images
from lumacam_pipeline.prepared_inputs import write_prepared_normalization
from lumacam_pipeline.processing import create_processing_session
from lumacam_pipeline.result_layout import snapshot_path
from test_exposure_dose_normalization import fixture
from test_lumacam_pipeline import make_markerless_proposal


def cli(*args):
    output = io.StringIO()
    with redirect_stdout(output):
        code = main(list(map(str, args)))
    return code, json.loads(output.getvalue())


class WorkflowHandoffTests(unittest.TestCase):
    def test_batch_admission_partial_status_and_bound_handoff(self):
        for damaged in (None, 0, 1):
            with self.subTest(damaged=damaged), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                proposal, layout, sample, runs = make_markerless_proposal(root, values=(1, 2, 3))
                if damaged is not None:
                    source = layout/'final'/sample/'3to1000'/f'{runs[damaged]}_sumImage_3to1000.tiff'
                    source.write_bytes(b'unreadable synthetic frame')
                reference = root/'reference.tif'
                tifffile.imwrite(reference, np.ones((6, 6), np.float32))
                write_prepared_normalization(reference, {'role':'reference', 'quantity_kind':'reconstructed_counts',
                                                         'nominal_effective_exposure_s':30})
                config = {'workflow':{'role':'processing','scientific_policy':'v3'},
                          'project':{'data_path':str(proposal),'variant':'3to1000'},
                          'corrections':{'allow_partial':True, 'reference_input_mode':'prepared',
                                         'prepared_reference_path':str(reference)}, 'reports':{'enabled':False}}
                template = save_config(root/'template.ini', 'exsitu', config)
                batch = ['--config', template, 'process-batch', '--experiments', sample, '--sections', 'corrections', 'images']
                code, dry = cli(*batch, '--validate-only')
                self.assertEqual(code, 0, dry)
                self.assertTrue(dry['batch_validation']['rows'][0]['valid'])
                code, result = cli(*batch)
                self.assertEqual(code, 0 if damaged is None else 3, result)
                row = result['experiments'][0]
                self.assertEqual(row['status'], 'completed' if damaged is None else 'incomplete')
                receipt = row['publication']
                self.assertEqual(file_digest(receipt['path']), receipt['sha256'])
                manifest = json.loads(Path(receipt['path']).read_text())
                if damaged is not None:
                    self.assertEqual(Path(manifest['source_inventory']['failed_sources'][0]['source']), source)
                viz = ['visualize', '--input', receipt['path'], '--output-root', root/'profiles', '--sections', 'selection']
                for flags in (['--validate-only'], []):
                    self.assertNotEqual(cli(*viz, '--require-complete-manifest', 'wrong', *flags)[0], 0)
                    code, state = cli(*viz, '--require-complete-manifest', receipt['sha256'], *flags)
                    self.assertEqual(code, 0 if damaged is None else 1, state)
                if damaged is not None:
                    self.assertFalse((root/'profiles').exists())
                    # Explicit standalone analysis of a known subset remains supported.
                    self.assertEqual(cli(*viz)[0], 0)
                    self.assertIn(source.name, (root/'profiles/overview/overview.md').read_text())

    def test_upstream_beam_rerun_preserves_published_manifest_and_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, _, _, _, config = fixture(Path(tmp))
            session = create_processing_session('exsitu', config)
            for step in ('project', 'corrections', 'images'):
                self.assertEqual(session.run(step).state.value, 'completed')
            dest = session.artifacts.require('results_dir')
            snapshot = snapshot_path(dest)
            bound = [snapshot, dest/MANIFEST, dest/'processing/recipes.json']
            before = [file_digest(path) for path in bound]
            preset, saved = load_config(snapshot)
            reopened = create_processing_session(preset, saved)
            self.assertEqual(reopened.run('project').state.value, 'completed')
            self.assertEqual(reopened.run('corrections').state.value, 'completed')
            reopened.configure('images', frames_per_merge=2)
            changed = reopened.run('corrections')
            self.assertIn('DOSE_OUTPUT_CONFLICT', changed.message)
            self.assertEqual([file_digest(path) for path in bound], before)
            self.assertEqual(load_processed_images(dest, scientific_policy='v3')['manifest_sha256'], before[1])

    def test_guard_checks_inherited_exclusions_and_requires_manifest(self):
        from lumacam_pipeline.handover import require_complete_manifest
        dataset = {"status": "complete", "manifest": "processing/processed_dataset.json",
                   "manifest_sha256": "known", "source_inventory": {"status": "complete"}}
        require_complete_manifest(dataset, "known")
        for key in ("upstream_background_inventory", "upstream_reference_inventory"):
            dataset["source_inventory"][key] = {"failed_sources": [{"source": "missing.tif"}]}
            with self.assertRaisesRegex(ValueError, "HANDOFF_INCOMPLETE"):
                require_complete_manifest(dataset, "known")
            del dataset["source_inventory"][key]
        with self.assertRaisesRegex(ValueError, "HANDOFF_MISMATCH"):
            require_complete_manifest({**dataset, "manifest": None}, "known")
