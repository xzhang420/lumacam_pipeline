"""Source quantity controls automatic detector masking on passthrough images."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import tifffile

from lumacam_pipeline.handover import load_processed_images
from lumacam_pipeline.preflight import automatic_camera_mask_enabled, preflight_processing
from lumacam_pipeline.processing import create_processing_session
from lumacam_pipeline.section import SectionState
from test_lumacam_pipeline import make_markerless_proposal


class CameraMaskQuantityScopeTests(unittest.TestCase):
    def test_calibrated_passthrough_keeps_repeated_bright_value(self):
        with tempfile.TemporaryDirectory() as tmp:
            proposal, layout, exp, runs = make_markerless_proposal(Path(tmp), values=(1., 1.))
            for run in runs:
                path = layout/'final'/exp/'3to1000'/f'{run}_sumImage_3to1000.tiff'
                data = np.ones((12, 12), dtype=np.float32)
                data[2, 2] = 99.
                tifffile.imwrite(path, data)
            config = {'project': {'data_path': str(proposal), 'experiment': exp, 'variant': '3to1000'},
                      'corrections': {'enabled': False}, 'background': {'enabled': False},
                      'images': {'quantity_kind':'calibrated_thickness', 'unit':'um'}}
            report = preflight_processing('exsitu', config, ['project','images'])
            self.assertTrue(report['valid'], report['issues'])
            self.assertNotIn('camera_hot_pixel_mask', report)
            session = create_processing_session('exsitu', config)
            for action in ('project','images'):
                outcome = session.run(action)
                self.assertEqual(outcome.state, SectionState.COMPLETED, outcome.message)
            dataset = load_processed_images(session.artifacts.require('results_dir'))
            self.assertFalse(dataset.get('camera_hot_pixel_mask'))
            self.assertEqual([float(frame[2,2]) for frame in dataset['images']], [99.,99.])

    def test_reference_output_quantity_does_not_relabel_native_source_counts(self):
        config = {'workflow': {'role':'processing', 'scientific_policy':'v3'},
                  'images': {'quantity_kind':'calibrated_thickness','unit':'um'},
                  'corrections': {'reference_dir':'ref', 'enabled':True}}
        self.assertTrue(automatic_camera_mask_enabled(config))
        config['input'] = {'quantity_kind':'reference_ratio', 'unit':'1'}
        self.assertFalse(automatic_camera_mask_enabled(config))

    def test_nonfinal_tof_selection_skips_automatic_mask(self):
        config = {'workflow': {'role':'processing','scientific_policy':'v3'},
                  'project': {'product_kinds':'derived_photon'}}
        self.assertFalse(automatic_camera_mask_enabled(config))

    def test_batch_requires_saved_camera_proof_and_manifest(self):
        from lumacam_pipeline.batch import run_batch
        from lumacam_pipeline.handover import CAMERA_MASK_EVIDENCE, MANIFEST
        with tempfile.TemporaryDirectory() as tmp:
            proposal, _, exp, _ = make_markerless_proposal(Path(tmp), values=(1., 2.))
            config = {'workflow':{'role':'processing','scientific_policy':'v3'},
                      'project':{'variant':'3to1000'}, 'corrections':{'enabled':False},
                      'background':{'enabled':False}, 'reports':{'enabled':False}}
            options = dict(preset='exsitu', config=config, sections=('project','images','average'),
                           batch_name='automatic_resume')
            first = run_batch(proposal, [exp], **options).results[0]
            self.assertEqual(first.status, 'completed', first.message)
            self.assertEqual(run_batch(proposal, [exp], **options).results[0].status, 'skipped')
            manifest, proof = (first.results_dir / f for f in (MANIFEST, CAMERA_MASK_EVIDENCE))
            original=proof.read_bytes()
            proof.write_text('{}')
            with self.assertRaisesRegex(ValueError, 'CAMERA_MASK_OUTPUT_CONFLICT'):
                run_batch(proposal,[exp],**options)
            self.assertEqual(proof.read_text(), '{}')
            proof.write_bytes(original)
            original_manifest = manifest.read_bytes()
            edited = json.loads(original_manifest)
            edited['camera_hot_pixel_mask']['selected_coordinates_yx'] = [[0, 0]]
            manifest.write_text(json.dumps(edited))
            with self.assertRaisesRegex(ValueError, 'CAMERA_MASK_OUTPUT_CONFLICT'):
                run_batch(proposal,[exp],**options)
            manifest.write_bytes(original_manifest)
            manifest.unlink()
            with self.assertRaisesRegex(ValueError, 'CAMERA_MASK_OUTPUT_CONFLICT'):
                run_batch(proposal,[exp],**options)
            self.assertFalse(manifest.exists())
