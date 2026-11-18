"""Bounded background persistence controls using actual synthetic processing APIs."""
from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import tifffile

from lumacam_pipeline import batch
from lumacam_pipeline.batch import run_batch, prepare_shared_ob_background
from lumacam_pipeline.handover import MANIFEST
from lumacam_pipeline.legacy_backend import operando_data as data
from lumacam_pipeline.prepared_inputs import prepared_normalization, write_prepared_normalization
from lumacam_pipeline.sections import corrections
from lumacam_pipeline.time_contract import ContractError
from test_exposure_dose_normalization import fixture, inventory
from test_exposure_dose_repair3 import add_experiment


def science(root):
    return {name:sha for name,sha in inventory(root).items() if not name.endswith('.log')}


def evidence(name, **values):
    directory = os.environ.get('LUMACAM_REPAIR4_EVIDENCE')
    if directory:
        target = Path(directory); target.mkdir(parents=True, exist_ok=True)
        (target/(name+'.json')).write_text(json.dumps(values, indent=2, sort_keys=True))


def setup(root, *, active=True, partial=False):
    proposal, layout, sample, reference, config = fixture(root, refs=(8.,8.), ref_durations=(2.,2.))
    bg, _ = add_experiment(root, layout, 'exp003_BG', (2.,4.))
    config['corrections'].update(beam_enabled=active, allow_partial=partial)
    config['background'] = dict(enabled=True, source_mode='shared', n_images=2, allow_partial=partial)
    if partial:
        failed=Path(data.resolve_nci_experiment(layout/'final'/bg)['runs'][1]['image_files'][0])
        failed.write_bytes(b'corrupt selected synthetic BG')
    prep=prepare_shared_ob_background(proposal, reference, bg, config=config)
    return proposal, layout, sample, reference, bg, config, prep


def replace_bg(path):
    metadata=prepared_normalization(path, role='background')
    tifffile.imwrite(path, tifffile.imread(path)*2)
    write_prepared_normalization(path, metadata)
    prepared_normalization(path, role='background')


class BackgroundCacheResumeTests(unittest.TestCase):
    def test_effective_row_bg_changes_block_complete_and_incomplete_before_writes(self):
        for mode in ('independent', 'inactive_base', 'forced'):
            for partial in (False, True):
                with self.subTest(mode=mode, partial=partial), tempfile.TemporaryDirectory() as temp:
                    proposal, _, sample, _, _, config, prep=setup(Path(temp), partial=partial)
                    row={'background':deepcopy(config['background'])}
                    # Remove the dependency from the base recipe; only the effective
                    # active row consumes it. A selected section forces enabled=True.
                    config['background']={'enabled':True,'source_mode':'first_frames','n_images':1}
                    if mode=='inactive_base':
                        config['corrections']['beam_enabled']=False
                        config['corrections']['reference_input_mode']='source'
                        config['corrections'].pop('prepared_reference_path',None)
                        config['shared_setup']['reference_set']='inactive-base'
                        row['corrections']={'beam_enabled':True,'reference_input_mode':'prepared',
                            'prepared_reference_path':str(prep.prepared_reference_path)}
                    if mode=='forced':row['background']['enabled']=False
                    args=dict(preset='exsitu',config=config,sections=['project','corrections','background','images'],
                        experiment_overrides={sample:row},batch_name='row')
                    first=run_batch(proposal,[sample],**args)
                    self.assertEqual(first.results[0].status,'incomplete' if partial else 'completed',first.results[0].message)
                    before=science(first.results[0].results_dir)
                    unchanged=run_batch(proposal,[sample],**args)
                    self.assertEqual(unchanged.results[0].status,'incomplete' if partial else 'skipped')
                    self.assertEqual(before,science(first.results[0].results_dir))
                    replace_bg(prep.prepared_background_path)
                    before=science(first.results[0].results_dir)
                    error=None;statuses=[]
                    try:statuses=[r.status for r in run_batch(proposal,[sample],**args).results]
                    except (ContractError,ValueError) as exc:error=str(exc)
                    after=science(first.results[0].results_dir)
                    evidence(f'F1-{mode}-{partial}',statuses=statuses,error=error,before=before,after=after)
                    self.assertIsNotNone(error,'Changed effective row BG was reused: '+repr(statuses))
                    self.assertIn('DOSE_OUTPUT_CONFLICT',error)
                    self.assertEqual(before,after)

    def test_final_skip_rechecks_effective_row_basis_after_admission(self):
        for partial in (False,True):
            with self.subTest(partial=partial),tempfile.TemporaryDirectory() as temp:
                proposal,_,sample,_,_,config,prep=setup(Path(temp),partial=partial)
                row={'background':deepcopy(config['background'])};config['background']={'enabled':True,'source_mode':'first_frames','n_images':1}
                args=dict(preset='exsitu',config=config,sections=['project','corrections','background','images'],
                    experiment_overrides={sample:row},batch_name='final')
                first=run_batch(proposal,[sample],**args);root=first.results[0].results_dir
                before=science(root);original=batch._write_recipe
                def changed_after_admission(*a,**kw):
                    original(*a,**kw);replace_bg(prep.prepared_background_path)
                error=None;statuses=[]
                with patch.object(batch,'_write_recipe',side_effect=changed_after_admission):
                    try:statuses=[r.status for r in run_batch(proposal,[sample],**args).results]
                    except (ContractError,ValueError) as exc:error=str(exc)
                after=science(root)
                evidence(f'F1-final-{partial}',statuses=statuses,error=error,before=before,after=after)
                self.assertIsNotNone(error,'Changed BG passed final skip: '+repr(statuses))
                self.assertEqual(before,after)

    def test_invalid_recognized_cache_never_rebuilds(self):
        for active,damage in ((False,'sidecar'),(False,'validity'),(False,'missing_inventory'),
                (False,'malformed_inventory'),(True,'missing_inventory'),(True,'malformed_inventory'),
                (True,'sidecar'),(True,'validity'),(False,'missing_sidecar'),(True,'missing_sidecar'),
                (False,'missing_setup'),(True,'malformed_setup'),(True,'inconsistent_slots')):
            with self.subTest(active=active,damage=damage),tempfile.TemporaryDirectory() as temp:
                proposal,_,_,reference,bg,config,prep=setup(Path(temp),active=active)
                sidecar=Path(str(prep.prepared_background_path)+'.normalization.json')
                if damage=='sidecar':sidecar.write_text('{malformed')
                elif damage=='missing_sidecar':sidecar.unlink()
                elif damage=='missing_setup':prep.metadata_path.unlink()
                elif damage=='malformed_setup':prep.metadata_path.write_text('{}')
                elif damage=='validity':Path(str(prep.prepared_background_path)+'.validity.npz').write_bytes(b'corrupt validity')
                else:
                    metadata=json.loads(sidecar.read_text())
                    if damage=='missing_inventory':metadata.pop('source_inventory')
                    elif damage=='inconsistent_slots':metadata['source_inventory']['successful_sources']=metadata['source_inventory']['successful_sources'][:1]
                    else:metadata['source_inventory']={'successful_sources':'not a source list'}
                    sidecar.write_text(json.dumps(metadata))
                before=science(prep.prepared_background_path.parent);error=None;reused=None
                try:reused=prepare_shared_ob_background(proposal,reference,bg,config=config).reused_background_cache
                except (ContractError,ValueError,KeyError,TypeError) as exc:error=str(exc)
                after=science(prep.prepared_background_path.parent)
                evidence(f'F2-{active}-{damage}',error=error,reused=reused,before=before,after=after)
                self.assertIsNotNone(error,'Invalid recognized cache was reused/rebuilt')
                self.assertIn('new Preparation name',error)
                self.assertEqual(before,after)

    def test_missing_active_row_basis_blocks_but_old_inactive_sentinel_reuses(self):
        for active,partial in ((True,False),(True,True),(False,False)):
            with self.subTest(active=active,partial=partial),tempfile.TemporaryDirectory() as temp:
                proposal,_,sample,_,_,config,_=setup(Path(temp),active=active,partial=partial)
                args=dict(preset='exsitu',config=config,sections=['project','corrections','background','images'],batch_name='basis')
                first=run_batch(proposal,[sample],**args);root=first.results[0].results_dir
                sentinel=root/'processing/batch_basis.json';record=json.loads(sentinel.read_text())
                record.pop('dose_execution_basis',None);sentinel.write_text(json.dumps(record))
                before=science(root);error=None;statuses=[]
                try:statuses=[r.status for r in run_batch(proposal,[sample],**args).results]
                except ContractError as exc:error=str(exc)
                evidence(f'F1-missing-basis-{active}-{partial}',error=error,statuses=statuses,before=before,after=science(root))
                if active:self.assertIn('DOSE_OUTPUT_CONFLICT',error or '')
                else:self.assertEqual(statuses,['skipped'])
                self.assertEqual(before,science(root))

    def test_disabled_base_selected_background_remains_fail_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            proposal,_,sample,_,_,config,_=setup(Path(temp))
            config['background']['enabled']=False;before=science(proposal)
            with self.assertRaisesRegex(ValueError,'ACTION_DISABLED'):
                run_batch(proposal,[sample],preset='exsitu',config=config,
                    sections=['project','corrections','background','images'])
            self.assertEqual(before,science(proposal))
            evidence('F1-disabled-base',error='ACTION_DISABLED',before=before,after=science(proposal))

    def test_fresh_and_cached_contributors_remain_supported_in_both_modes(self):
        for active in (False,True):
            with self.subTest(active=active),tempfile.TemporaryDirectory() as temp:
                proposal,_,_,reference,bg,config,prep=setup(Path(temp),active=active,partial=True)
                self.assertFalse(prep.reused_background_cache)
                self.assertEqual(prep.background_tiff_count,1)
                before=science(prep.prepared_background_path.parent)
                reused=prepare_shared_ob_background(proposal,reference,bg,config=config)
                self.assertTrue(reused.reused_background_cache)
                self.assertEqual(reused.background_tiff_count,1)
                self.assertEqual(before,science(prep.prepared_background_path.parent))

    def test_earlier_inactive_incomplete_publication_resumes_without_new_identity(self):
        from test_exposure_dose_repair5 import metadata_clock, rerun_snapshot
        with tempfile.TemporaryDirectory() as temp:
            proposal,_,sample,_,_,config,prep=setup(Path(temp),active=False,partial=True)
            args=dict(preset='exsitu',config=config,sections=['project','corrections','background','images'],batch_name='old')
            original=corrections._v3_background
            def earlier_background(*a,**kw):
                outcome=original(*a,**kw)
                # Reproduce the pre-round producer: same real subtraction and
                # incomplete status, without the newly added inherited field.
                outcome.outputs['source_inventory'].pop('upstream_background_inventory',None)
                return outcome
            with metadata_clock(5), patch.object(corrections,'_v3_background',side_effect=earlier_background):
                first=run_batch(proposal,[sample],**args)
            self.assertEqual(first.results[0].status,'incomplete',first.results[0].message)
            root=first.results[0].results_dir;before=science(root)
            manifest=json.loads((root/MANIFEST).read_text())
            self.assertNotIn('upstream_background_inventory',manifest['source_inventory'])
            before_rerun=rerun_snapshot(root)
            with metadata_clock(6):
                resumed=run_batch(proposal,[sample],**args)
            after=science(root)
            evidence('F3-inactive',statuses=[r.status for r in resumed.results],message=resumed.results[0].message,before=before,after=after)
            self.assertEqual(resumed.results[0].status,'incomplete',resumed.results[0].message)
            self.assertEqual(manifest['dataset_id'],json.loads((root/MANIFEST).read_text())['dataset_id'])
            # Completion timestamps may be refreshed; scientific publication
            # bytes and its identity must remain exactly the same.
            protected={name:sha for name,sha in before_rerun.items() if not name.startswith('processing/batch_')}
            current=rerun_snapshot(root)
            self.assertEqual(protected,{name:current[name] for name in protected})
            replace_bg(prep.prepared_background_path)
            manifest_before=(root/MANIFEST).read_bytes()
            before_changed=science(root)
            with self.assertRaisesRegex(ContractError,'DOSE_OUTPUT_CONFLICT') as caught:
                run_batch(proposal,[sample],**args)
            after_changed=science(root)
            evidence('F3-inactive-changed',error=str(caught.exception),before=before_changed,after=after_changed)
            self.assertEqual(before_changed,after_changed)
            self.assertEqual(manifest_before,(root/MANIFEST).read_bytes())
            published={name:sha for name,sha in before_changed.items() if name.startswith('images/processed_frames/')}
            self.assertTrue(published)
            self.assertEqual(published,{name:after_changed[name] for name in published})


if __name__=='__main__':unittest.main()
