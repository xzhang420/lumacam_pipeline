"""Original-row beam means and operation-level notices, synthetic inputs only."""
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import hashlib
from io import StringIO
import itertools
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import warnings
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import tifffile

from lumacam_pipeline.beam_contract import canonical_beam, integrate_windows, correction_factor, correct_array
from lumacam_pipeline.beam_warnings import BeamDuplicateAveragingWarning, beam_warning_operation
from lumacam_pipeline.legacy_backend import operando_data as data
from lumacam_pipeline.time_contract import ContractError
from test_lumacam_pipeline import make_markerless_proposal

BASE = datetime(2026, 8, 20, 12, tzinfo=timezone.utc)


def table(values=(2, 2, 8), tail=(6, 100)):
    return pd.DataFrame({"timestamp": [BASE] * len(values) + [BASE + timedelta(seconds=i+1) for i in range(len(tail))],
                         "beam_count": list(values) + list(tail)})


def window():
    return [{"start": BASE, "end": BASE + timedelta(seconds=2), "duration_s": 2}]


def averaging_notices(records):
    return [row for row in records if issubclass(row.category, BeamDuplicateAveragingWarning)]


class BeamAveragingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.fixtures = {}

    def tearDown(self):
        for path, digest in self.fixtures.items():
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest, str(path))
        self.temp.cleanup()

    def source(self, name='beam.csv', rows=None):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = rows if rows is not None else [(BASE.isoformat(), v) for v in (2, 2, 8)] + [
            ((BASE+timedelta(seconds=i)).isoformat(), v) for i, v in ((1, 6), (2, 100))]
        path.write_text(''.join(f'{t},{v}\n' for t, v in rows))
        self.fixtures[path] = hashlib.sha256(path.read_bytes()).hexdigest()
        return path

    def load(self, source, **kwargs):
        return data.load_beamhistory(source, scientific_policy='v3', warn_on_gaps=False, **kwargs)

    def test_silent_kernel_arithmetic_oracle_and_auditable_idempotent_provenance(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            result = canonical_beam(table())
        self.assertEqual(caught, [])
        self.assertEqual(result.beam_count.tolist(), [4, 6, 100])
        self.assertEqual(canonical_beam(table((10, 20, 30, 40, 50))).beam_count.iloc[0], 30)
        provenance = result.attrs['beam_provenance']
        self.assertEqual((provenance['raw_row_count'], provenance['averaged_timestamp_count'],
                          provenance['averaged_source_row_count'], provenance['identical_duplicate_count']), (5, 1, 3, 0))
        self.assertEqual(provenance['duplicate_groups'][0]['value_multiplicities'],
                         [{'beam_count': 2., 'row_count': 2}, {'beam_count': 8., 'row_count': 1}])
        self.assertEqual(canonical_beam(result).attrs, result.attrs)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            metrics = integrate_windows(result, window(), max_interval_seconds=1)
        self.assertEqual(len(averaging_notices(caught)), 1)
        self.assertEqual((metrics['total_beam_integral'], metrics['beam_integral_per_minute']), (10, 300))
        self.assertEqual(metrics['beam_provenance']['duplicate_groups'], provenance['duplicate_groups'])
        self.assertEqual(metrics['beam_provenance']['raw_row_count'], 5)
        self.assertEqual(correction_factor(300, 600, 2, 2), .5)
        np.testing.assert_equal(correct_array([10], .5)['image'], [20])
        duplicate_means = pd.concat([result, result], ignore_index=True)
        duplicate_means.attrs = deepcopy(result.attrs)
        with self.assertRaisesRegex(ContractError, 'BEAM_ALREADY_AVERAGED_DUPLICATES'):
            canonical_beam(duplicate_means)

    def test_original_rows_across_files_and_decimal_order_partition_invariance(self):
        self.source('uneven/a.csv', [(BASE.isoformat(), v) for v in (2, 2, 8)])
        self.source('uneven/b.csv', [(BASE.isoformat(), 12)])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            result = self.load(self.root/'uneven')
        self.assertEqual(result.beam_count.iloc[0], 6)
        self.assertEqual(result.attrs['beam_provenance']['raw_row_count'], 4)
        self.assertEqual(len(result.attrs['beam_provenance']['source_sha256']), 2)
        self.assertEqual(len(averaging_notices(caught)), 1)
        self.source('identical_file/a.csv', [(BASE.isoformat(), 2)]*2)
        self.source('identical_file/b.csv', [(BASE.isoformat(), 8)])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            constant_file = self.load(self.root/'identical_file')
        self.assertEqual(constant_file.beam_count.tolist(), [4])
        self.assertEqual(len(averaging_notices(caught)), 1)
        weighted = table((2, 2, 8, 12))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', BeamDuplicateAveragingWarning)
            metrics = integrate_windows(weighted, window(), max_interval_seconds=1)
        self.assertEqual((metrics['total_beam_integral'], metrics['beam_integral_per_minute']), (12, 360))
        answers = []
        for index, values in enumerate(itertools.permutations((.1, .2, .3))):
            for split in (1, 2):
                folder = f'partition{index}_{split}'
                self.source(f'{folder}/a.csv', [(BASE.isoformat(), v) for v in values[:split]])
                self.source(f'{folder}/b.csv', [(BASE.isoformat(), v) for v in values[split:]])
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore', BeamDuplicateAveragingWarning)
                    answers.append(self.load(self.root/folder).beam_count.iloc[0])
        self.assertEqual(len(set(answers)), 1)
        self.assertAlmostEqual(answers[0], .2, places=15)

    def test_identical_groups_quiet_and_mixed_invalid_rows_rejected(self):
        source = self.source(rows=[(BASE.isoformat(), 2)]*3)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            result = self.load(source)
            integrate_windows(table((0, 0), tail=(0, 0)), window(), max_interval_seconds=1)
        self.assertEqual(caught, [])
        self.assertEqual(result.attrs['beam_provenance']['identical_duplicate_count'], 2)
        for value in (np.nan, np.inf, -1):
            with self.subTest(value=value), self.assertRaisesRegex(ContractError, 'BEAM_VALUE_INVALID'):
                canonical_beam(table((2, value, 8)))

    def test_large_nonnegative_means_are_finite_and_order_invariant(self):
        largest = np.finfo(float).max
        for values in ((largest, largest), (0, largest), (largest/2, largest, largest)):
            result = canonical_beam(table(values))
            self.assertTrue(np.isfinite(result.beam_count.iloc[0]))
            self.assertEqual(result.beam_count.iloc[0], canonical_beam(table(values[::-1])).beam_count.iloc[0])
        self.assertEqual(canonical_beam(table((largest, largest))).beam_count.iloc[0], largest)

    def test_mixed_fold_mapping_keys_preserve_precedence_and_warning_identity(self):
        source = self.source(rows=[('2026-10-25T02:30:00', value) for value in (2, 8)])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            with beam_warning_operation():
                result = self.load(source, source_timezone='Europe/Zurich', dst_folds={0: 0, '0': 1, '1': 0})
                again = self.load(source, source_timezone='Europe/Zurich', dst_folds={'1': 0, '0': 0})
        self.assertEqual(result.beam_count.tolist(), [5])
        self.assertEqual(result.timestamp.iloc[0].isoformat(), '2026-10-25T00:30:00+00:00')
        self.assertEqual(result.attrs['beam_provenance']['source_folds'], {'0': 0, '1': 0})
        self.assertEqual(result.attrs['beam_provenance'], again.attrs['beam_provenance'])
        self.assertEqual(len(averaging_notices(caught)), 1)
        json.dumps(result.attrs['beam_provenance'], sort_keys=True)

    def test_nanosecond_unix_and_iso_precision_and_equivalent_offsets(self):
        for index, tokens in enumerate((('1700000000.123456789', '1700000000.123456790'),
                                       ('1700000000000000001', '1700000000000000002'),
                                       ('2026-01-01T00:00:00.123456789Z', '2026-01-01T00:00:00.123456790Z'))):
            result = self.load(self.source(f'precision{index}.csv', list(zip(tokens, (2, 8)))))
            self.assertEqual(len(result), 2)
            self.assertEqual(result.timestamp.iloc[1].value-result.timestamp.iloc[0].value, 1)
            self.assertEqual(canonical_beam(result).timestamp.tolist(), result.timestamp.tolist())
        tokens = ('2026-01-01T00:00:00.5Z', '2026-01-01T00:00:00.500Z', '2026-01-01T01:00:00.500+01:00')
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            result = self.load(self.source('offset.csv', list(zip(tokens, (2, 2, 8)))))
        self.assertEqual(result.beam_count.tolist(), [4])
        self.assertEqual(len(averaging_notices(caught)), 1)
        for index, token in enumerate(('1700000000.1234567891', '2026-01-01T00:00:00.1234567891Z',
                                       '1700000000.1234567890000000000000000000000001')):
            with self.assertRaisesRegex(ContractError, 'TIMESTAMP_PRECISION_UNSUPPORTED'):
                self.load(self.source(f'subns{index}.csv', [(token, 1)]))

    def test_nested_scope_summary_counts_default_repeat_filter_and_exception_reset(self):
        source = self.source()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('default')
            for _ in range(2):
                with beam_warning_operation():
                    for _ in range(5):
                        loaded = self.load(source)
                        integrate_windows(loaded, window(), max_interval_seconds=1)
        notices = averaging_notices(caught)
        self.assertEqual(len(notices), 2)
        for notice in notices:
            self.assertIn('3 original rows at 1 timestamp(s)', str(notice.message))
            self.assertIn('1 distinct source selection(s)', str(notice.message))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            with self.assertRaisesRegex(RuntimeError, 'original'):
                with beam_warning_operation():
                    self.load(source)
                    raise RuntimeError('original')
            self.load(source)
        self.assertEqual(len(averaging_notices(caught)), 2)

    def test_in_memory_integration_notice_and_distinct_source_summaries(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('default')
            for _ in range(2):
                with beam_warning_operation():
                    for _ in range(3):
                        integrate_windows(table(), window(), max_interval_seconds=1)
        self.assertEqual(len(averaging_notices(caught)), 2)
        first, second = self.source(), self.source('second.csv')
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            with beam_warning_operation():
                self.load(first)
                self.load(second)
        self.assertEqual(len(averaging_notices(caught)), 1)
        self.assertIn('6 original rows at 2 timestamp(s)', str(averaging_notices(caught)[0].message))
        self.assertIn('2 distinct source selection(s)', str(averaging_notices(caught)[0].message))

    def test_error_and_ignore_filters_preserve_original_failure_and_other_warnings(self):
        source = self.source()
        with warnings.catch_warnings():
            warnings.simplefilter('error', BeamDuplicateAveragingWarning)
            with self.assertRaisesRegex(RuntimeError, 'original'):
                with beam_warning_operation():
                    self.load(source)
                    raise RuntimeError('original')
            with self.assertRaises(BeamDuplicateAveragingWarning):
                self.load(source)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('ignore', BeamDuplicateAveragingWarning)
            self.load(source)
        self.assertEqual(caught, [])
        gaps = self.source('gaps.csv', [(BASE.isoformat(), 2), (BASE.isoformat(), 8)] + [
            ((BASE+timedelta(seconds=s)).isoformat(), 6) for s in (1, 2, 100)])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            with beam_warning_operation():
                data.load_beamhistory(gaps, scientific_policy='v3')
                warnings.warn('unrelated notice')
        self.assertEqual(len(averaging_notices(caught)), 1)
        self.assertTrue(any('cadence' in str(row.message) for row in caught))
        self.assertTrue(any('unrelated notice' in str(row.message) for row in caught))

    def proposal_config(self):
        proposal, layout, sample, runs = make_markerless_proposal(self.root, experiment='exp101', values=(10,))
        experiments = [sample]
        for experiment, value in (('exp102', 12), ('exp103_OB', 20), ('exp104_BG', 2)):
            _, _, name, more_runs = make_markerless_proposal(self.root, experiment=experiment, values=(value,))
            experiments.append(name)
            runs += more_runs
        for experiment, run in zip(experiments, runs):
            path = layout/'metadata'/experiment/run/'acquisition.json'
            metadata = json.loads(path.read_text())
            metadata.update(started_at=BASE.isoformat(), ended_at=(BASE+timedelta(seconds=2)).isoformat())
            path.write_text(json.dumps(metadata))
        source = self.source()
        config = {'workflow': {'role': 'processing', 'scientific_policy': 'v3'},
                  'project': {'data_path': str(proposal), 'variant': '3to1000', 'experiment': sample},
                  'corrections': {'enabled': True, 'beam_enabled': True, 'reference_enabled': False,
                                  'beamhistory_path': str(source), 'reference_beam_integral_per_minute': 600.,
                                  'tpx_time': 2, 'n_tpx_per_image': 1, 'reference_bin_x': 1, 'reference_bin_y': 1},
                  'background': {'enabled': True, 'source_mode': 'first_frames', 'n_images': 1},
                  'timing': {'beam_max_interval_seconds': 1,
                             'count_window_attestation': 'Synthetic TIFF values represent exactly the explicit acquisition windows'},
                  'reports': {'enabled': False}}
        return proposal, layout, experiments, config

    def test_real_session_corrections_background_cycle_and_settings_reset(self):
        from lumacam_pipeline.processing import create_processing_session
        proposal, layout, experiments, config = self.proposal_config()
        session = create_processing_session('exsitu', config)
        session.config['timing']['beam_folds'] = {0: 0, '1': 0}
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('default')
            self.assertEqual(session.run('project').state.value, 'completed')
            outcome = session.run('corrections')
            self.assertEqual(outcome.state.value, 'completed', outcome.message)
            np.testing.assert_allclose(tifffile.imread(session.artifacts.require('corrected_image_paths')[0]), 600,rtol=1e-6,atol=1e-6)
            outcome = session.run('background')
            self.assertEqual(outcome.state.value, 'completed', outcome.message)
            self.assertEqual(len(averaging_notices(caught)), 1)
            outcome = session.run('corrections')
            self.assertEqual(outcome.state.value, 'completed', outcome.message)
            self.assertEqual(len(averaging_notices(caught)), 2)
            session.config['timing']['beam_max_interval_seconds'] = 2
            outcome = session.run('background')
            self.assertEqual(outcome.state.value, 'completed', outcome.message)
            self.assertEqual(len(averaging_notices(caught)), 3)
        metadata = json.loads((session.artifacts.require('results_dir')/'processing/processing_metadata.json').read_text())
        provenance = metadata['sections']['obint_correction']['extra']['beam_provenance'][0]
        self.assertEqual((provenance['duplicate_policy'], provenance['averaged_timestamp_count'],
                          provenance['averaged_source_row_count'], provenance['raw_row_count']), ('arithmetic_mean_v1', 1, 3, 5))
        self.assertTrue(provenance['source_sha256'])

    def test_real_two_experiment_batch_one_warning_and_provenance(self):
        from lumacam_pipeline.batch import run_batch
        proposal, layout, experiments, config = self.proposal_config()
        with warnings.catch_warnings(record=True) as caught, redirect_stdout(StringIO()):
            warnings.simplefilter('always')
            result = run_batch(proposal, experiments[:2], preset='exsitu', config=config,
                               sections=['corrections', 'background'], batch_name='duplicate_mean')
        self.assertEqual(result.failed_count, 0, [row.message for row in result.results])
        self.assertEqual(len(averaging_notices(caught)), 1)
        self.assertIn('3 original rows at 1 timestamp(s)', str(averaging_notices(caught)[0].message))
        for row in result.results:
            metadata = json.loads((row.results_dir/'processing/processing_metadata.json').read_text())
            provenance = metadata['sections']['obint_correction']['extra']['beam_provenance'][0]
            self.assertEqual((provenance['averaged_timestamp_count'], provenance['averaged_source_row_count'],
                              provenance['raw_row_count']), (1, 3, 5))

    def test_real_shared_ob_bg_preparation_one_warning(self):
        from lumacam_pipeline.batch import prepare_shared_ob_background
        proposal, layout, experiments, config = self.proposal_config()
        config['corrections'].pop('reference_beam_integral_per_minute')
        config['corrections']['reference_enabled'] = True
        config['background'].update(source_mode='shared')
        with warnings.catch_warnings(record=True) as caught, redirect_stdout(StringIO()):
            warnings.simplefilter('always')
            result = prepare_shared_ob_background(proposal, experiments[2], experiments[3], config=config)
        self.assertEqual(len(averaging_notices(caught)), 1)
        np.testing.assert_allclose(tifffile.imread(result.prepared_background_path), .1, rtol=0, atol=1e-7)

    def test_standalone_preflight_and_batch_validation_are_ready_and_scoped(self):
        from lumacam_pipeline.preflight import preflight_processing
        from lumacam_pipeline.batch import validate_batch
        proposal, layout, experiments, config = self.proposal_config()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('default')
            readiness = preflight_processing('exsitu', config, ['project', 'corrections', 'background'], experiments=experiments[:2])
            self.assertTrue(readiness['valid'], readiness['issues'])
            self.assertIn('arithmetic_mean_v1', json.dumps(readiness))
            self.assertEqual(len(averaging_notices(caught)), 1)
            readiness = validate_batch(proposal, experiments[:2], preset='exsitu', config=config, sections=['corrections', 'background'])
            self.assertTrue(readiness.valid)
            self.assertEqual(len(averaging_notices(caught)), 2)

    def test_direct_reference_loader_and_correction_establish_outer_scopes(self):
        proposal, layout, experiments, config = self.proposal_config()
        options = {'scientific_policy': 'v3', 'beamhistory_path': config['corrections']['beamhistory_path'],
                   'reference_beam_integral_per_minute': 600., 'tpx_time': 2, 'file_filter': '3to1000',
                   'beam_max_interval_seconds': 1,
                   'count_window_attestation': config['timing']['count_window_attestation']}
        with warnings.catch_warnings(record=True) as caught, redirect_stdout(StringIO()):
            warnings.simplefilter('default')
            series = data.load_reference_image_series(layout/'final'/experiments[0], **options)
            self.assertEqual(len(averaging_notices(caught)), 1)
            # Two-second nominal scaling becomes a reference minute: x30.
            np.testing.assert_allclose(series[0], 600,rtol=1e-6,atol=1e-6)
            result = data.intensity_correct_experiment(layout/'final'/experiments[0], self.root/'direct',
                n_tpx_per_image=1, return_details=True, **options)
            self.assertEqual(len(averaging_notices(caught)), 2)
            np.testing.assert_allclose(tifffile.imread(result['successful_outputs'][0]), 600,rtol=1e-6,atol=1e-6)

    def test_direct_two_image_correction_plan_has_one_notice_per_operation(self):
        _,layout,sample,runs=make_markerless_proposal(self.root,experiment='exp201_direct',values=(10,20))
        for run in runs:
            path=layout/'metadata'/sample/run/'acquisition.json'
            metadata=json.loads(path.read_text())
            metadata.update(started_at=BASE.isoformat(),ended_at=(BASE+timedelta(seconds=2)).isoformat())
            path.write_text(json.dumps(metadata))
        source=self.source()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            for operation,policy in enumerate(('strict','legacy_hold','bounded_hold'),1):
                _,rows,enabled=data._correction_plan(layout/'final'/sample,beamhistory_path=source,
                    reference_beam_integral_per_minute=600.,scientific_policy='v3',file_filter='3to1000',
                    beam_max_interval_seconds=1,beam_gap_policy=policy,beam_gap_hold_seconds=11,
                    count_window_attestation='Synthetic exact count-window selection')
                self.assertTrue(enabled)
                self.assertEqual(len(rows),2)
                self.assertEqual(len(averaging_notices(caught)),operation)

    def test_direct_backend_timezone_objects_write_complete_metadata(self):
        proposal, layout, experiments, config = self.proposal_config()
        # No duplicates: an accepted timezone object must not introduce a new
        # failure after correction, including when provenance comes from a folder.
        source = self.source('timezone_folder/beam.csv', [
            ((BASE+timedelta(seconds=i)).isoformat(), value) for i, value in ((0, 4), (1, 6), (2, 100))])
        for index, clock_zone in enumerate((timezone.utc, ZoneInfo('Europe/Zurich'))):
            with self.subTest(timezone=str(clock_zone)), redirect_stdout(StringIO()):
                result = data.run_operando_pipeline(layout/'final'/experiments[0],
                    beamhistory_path=source.parent, scientific_policy='v3', beam_timezone=clock_zone,
                    reference_beam_integral_per_minute=600, tpx_time=2, n_tpx_per_image=1,
                    file_filter='3to1000', beam_max_interval_seconds=1,
                    count_window_attestation=config['timing']['count_window_attestation'],
                    results_dir=self.root/f'timezone_output_{index}')
            self.assertTrue(Path(result['metadata_path']).is_file())
            metadata = json.loads(Path(result['metadata_path']).read_text())
            provenance = metadata['sections']['obint_correction']['extra']['beam_provenance'][0]
            self.assertEqual(provenance['source_timezone'], str(clock_zone))
            self.assertEqual(provenance['source_parsing'][0]['source_timezone'], str(clock_zone))
            self.assertEqual(provenance['averaged_timestamp_count'], 0)
            np.testing.assert_allclose(tifffile.imread(result['successful_outputs'][0]), 600,rtol=1e-6,atol=1e-6)

    def test_legacy_overlap_warning_retains_call_site_and_module_filter(self):
        self.source('legacy/a.csv', [(BASE.isoformat(), 2)])
        self.source('legacy/b.csv', [(BASE.isoformat(), 8)])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('default')
            result = data.load_beamhistory(self.root/'legacy', warn_on_gaps=False, scientific_policy='legacy')
        overlaps = [row for row in caught if 'overlapping timestamp' in str(row.message)]
        self.assertEqual(len(overlaps), 1)
        self.assertEqual(Path(overlaps[0].filename).resolve(), Path(__file__).resolve())
        self.assertEqual(result.beam_count.tolist(), [8])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            warnings.filterwarnings('ignore', message='.*overlapping timestamp.*', module=__name__)
            data.load_beamhistory(self.root/'legacy', warn_on_gaps=False, scientific_policy='legacy')
        self.assertEqual(caught, [])

    def test_real_cli_preflight_plus_process_and_process_batch(self):
        from lumacam_pipeline.cli import main
        from lumacam_pipeline.config import save_config
        proposal, layout, experiments, config = self.proposal_config()
        config_path = self.root/'settings.ini'
        save_config(config_path, 'exsitu', config)
        for command in ('process', 'process-batch'):
            arguments = ['--config', str(config_path), command]
            if command == 'process-batch':
                arguments += ['--experiments'] + experiments[:2] + ['--name', 'cli_duplicates']
            arguments += ['--sections', 'project', 'corrections', 'background']
            # The second command deliberately resumes the main created above.
            if command == 'process-batch':
                arguments[1] = str(proposal/'analysis/lumacam_pipeline.ini')
            with warnings.catch_warnings(record=True) as caught, redirect_stdout(StringIO()) as output, redirect_stderr(StringIO()):
                warnings.simplefilter('always')
                result = main(arguments)
            self.assertEqual(result, 0, output.getvalue())
            self.assertEqual(len(averaging_notices(caught)), 1, command)

    def test_cli_import_and_doctor_remain_available_without_scientific_imports(self):
        script = '''import sys
from importlib.abc import MetaPathFinder
class Block(MetaPathFinder):
 def find_spec(self, fullname, path=None, target=None):
  if fullname.split('.')[0] in {'numpy','pandas','scipy','matplotlib','tifffile','astropy'}:
   raise ImportError('blocked scientific import: '+fullname)
sys.meta_path.insert(0,Block())
from lumacam_pipeline.cli import main
assert 'numpy' not in sys.modules and 'pandas' not in sys.modules
status=main(['doctor','--json'])
assert status in (0,1)
'''
        result = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('numpy', result.stdout)
