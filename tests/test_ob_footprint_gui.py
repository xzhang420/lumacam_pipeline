"""Notebook coverage selection, portable configuration and read-only geometry."""
import json
from pathlib import Path
import tempfile
import unittest

import matplotlib.pyplot as plt
import numpy as np

from lumacam_pipeline.config import initialize_config, save_config, load_config
from lumacam_pipeline.gui import LumacamPipelineGUI
from lumacam_pipeline.ob_footprint_gui import geometry_preview
from lumacam_pipeline.processing import resolve_processing_paths

EXAMPLE = Path(__file__).resolve().parents[1] / 'examples' / 'ob-coverage' / 'measured.json'


class FootprintEditorTests(unittest.TestCase):
    def test_native_tiff_mask_orientation_is_verified_before_preview_and_preparation(self):
        import tifffile
        from lumacam_pipeline.ob_footprint_recipe import parse_recipe
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            recipe = json.loads(EXAMPLE.read_text())
            recipe['target'] = {'mask': 'target.tiff'}
            mask = np.eye(16, dtype=np.uint8)
            tifffile.imwrite(root/'target.tiff', mask, extratags=[(274, 'H', 1, 3, False)])
            with self.assertRaisesRegex(ValueError, 'orientation'):
                parse_recipe(recipe, root)
            tifffile.imwrite(root/'target.tiff', mask, extratags=[(274, 'H', 1, 1, False)])
            np.testing.assert_array_equal(parse_recipe(recipe, root).target, mask.astype(bool))

    def test_preview_uses_guard_filter_target_and_exclusions(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)
            recipe = json.loads(EXAMPLE.read_text())
            recipe['primary']['filter_radius_px'] = 1
            excluded = np.zeros((16, 16), bool)
            excluded[7, 6] = True
            np.save(p/'excluded.npy', excluded)
            recipe['exclusion_mask'] = 'excluded.npy'
            figure, covered, total = geometry_preview(recipe, p)
            try:
                y, x = np.ogrid[:16, :16]
                target = (x-9)**2 + (y-7)**2 <= 25
                overlap = target & ((x-6)**2 + (y-7)**2 <= 16) & ~excluded
                self.assertEqual((covered,total), (int(overlap.sum()),int(target.sum())))
                self.assertEqual(figure.axes[0].get_xlabel(), 'Detector column (px)')
            finally:
                plt.close(figure)
            with self.assertRaisesRegex(ValueError,'shape'):
                geometry_preview(recipe, p, np.zeros((13, 16)))

    def test_editor_roundtrip_retains_advanced_fields_and_detects_external_edits(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            recipe = json.loads(EXAMPLE.read_text())
            recipe['primary']['basis_id'] = 'synthetic-foil'
            src = root/'recipe.json'
            src.write_text(json.dumps(recipe))
            gui = LumacamPipelineGUI('exsitu',workspace='processing')
            gui.data_path.value = str(root)
            editor = gui.ob_footprint_editor
            editor.recipe_path.value = src.name
            editor.load()
            self.assertEqual(editor.draft(), recipe)
            editor.target[0].value = 8
            editor.save()
            self.assertEqual(json.loads(src.read_text())['target']['circle']['x'], 8)
            src.write_text(json.dumps(recipe))
            with self.assertRaisesRegex(ValueError,'Load the existing recipe'):
                editor.save()
            self.assertEqual(json.loads(src.read_text()), recipe)
            gui._sync_config()
            self.assertEqual(gui.session.section_config('corrections')['ob_footprint_recipe'],src.name)
            config = initialize_config(preset='exsitu',values=gui.session.config)
            path = root/'analysis'/'processing.ini'
            save_config(path, 'exsitu', config, portable=True)
            saved = resolve_processing_paths(load_config(path)[1], path)
            self.assertEqual(Path(saved['corrections']['ob_footprint_recipe']),src)
            gui.widget.close()

    def test_per_experiment_map_resolves_short_names_and_blocks_omitted_sample(self):
        from lumacam_pipeline.config import footprint_batch_overrides
        from test_lumacam_pipeline import make_markerless_proposal
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            proposal, _, sample, _ = make_markerless_proposal(root, experiment='exp001_a')
            make_markerless_proposal(root,experiment='exp002_b')
            m = proposal/'plans'/'map.json'
            m.parent.mkdir()
            m.write_text(json.dumps({'exp001':'a.json','exp002':'b.json'}))
            cfg={'project':{'data_path':str(proposal)},'batch':{'ob_recipe_map':'plans/map.json'}}
            self.assertEqual(footprint_batch_overrides(cfg,['exp001'])[sample]['corrections']['ob_footprint_recipe'],
                             str(m.parent/'a.json'))
            m.write_text(json.dumps({'exp001':'a.json'}))
            with self.assertRaisesRegex(ValueError,'OB_BATCH_MAP_INCOMPLETE'):
                footprint_batch_overrides(cfg,['exp002'])
