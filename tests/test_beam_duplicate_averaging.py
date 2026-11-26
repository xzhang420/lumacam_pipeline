"""Original-row beam means and operation-level notices, synthetic inputs only."""
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import csv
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
from unittest.mock import patch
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


def recorded_beam_rows(test, metadata_path):
    metadata_path = Path(metadata_path)
    summary = json.loads(metadata_path.read_text())['sections']['obint_correction']['extra']
    test.assertEqual(summary['beam_log_path'], 'obint_beam_log.json.gz')
    test.assertNotIn('beam_provenance', summary)
    path = metadata_path.parent / summary['beam_log_path']
    test.assertEqual(summary['beam_log_sha256'], hashlib.sha256(path.read_bytes()).hexdigest())
    rows = data.load_obint_beam_log(path)
    test.assertEqual(summary['beam_log_count'], len(rows))
    return path, rows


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
        result = session.artifacts.require('correction_result')
        path, rows = recorded_beam_rows(self, result['metadata_path'])
        self.assertEqual(Path(result['beam_log_path']), path)
        self.assertFalse(path.with_name('obint_beam_log.csv').exists())
        self.assertFalse(path.with_name('obint_beam_log_scalars.csv').exists())
        provenance = rows[0]['beam_provenance']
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
            _, rows = recorded_beam_rows(self, row.results_dir/'processing/processing_metadata.json')
            provenance = rows[0]['beam_provenance']
            self.assertEqual((provenance['averaged_timestamp_count'], provenance['averaged_source_row_count'],
                              provenance['raw_row_count']), (1, 3, 5))

    def test_many_native_frames_encode_bulk_shared_evidence_once(self):
        from lumacam_pipeline import beam_log
        from lumacam_pipeline.processing import create_processing_session

        frame_count = 160
        proposal, layout, sample, runs = make_markerless_proposal(self.root, values=(10.,) * frame_count)
        for index, run in enumerate(runs):
            metadata_path = layout/'metadata'/sample/run/'acquisition.json'
            metadata = json.loads(metadata_path.read_text())
            start = BASE + timedelta(seconds=2 * index)
            metadata.update(started_at=start.isoformat(), ended_at=(start + timedelta(seconds=2)).isoformat())
            metadata_path.write_text(json.dumps(metadata))
        first = self.source('history/first.csv', [
            ((BASE + timedelta(seconds=second)).isoformat(), 8 if second % 8 == 0 and second < 4096 else 10)
            for second in range(4097)
        ])
        second = self.source('history/second.csv', [
            ((BASE + timedelta(seconds=second)).isoformat(), 12) for second in range(0, 4096, 8)
        ])
        bulk_fields = ('source_parsing', 'duplicate_groups')
        field_by_identity = {}
        encoded = Counter()
        shared_content = beam_log._shared_content
        canonical_json = beam_log._canonical_json

        def observe_common(provenance, *args, **kwargs):
            for field in bulk_fields:
                field_by_identity[id(provenance[field])] = field
            return shared_content(provenance, *args, **kwargs)

        def count_encodings(value):
            field = field_by_identity.get(id(value))
            if field is not None:
                encoded[field] += 1
            return canonical_json(value)

        config = {
            'project': {'data_path': str(proposal), 'variant': '3to1000', 'experiment': sample},
            'corrections': {'enabled': True, 'beam_enabled': True, 'reference_enabled': False,
                            'beamhistory_path': str(first.parent), 'reference_beam_integral_per_minute': 600.,
                            'tpx_time': 2, 'n_tpx_per_image': 1},
            'background': {'enabled': False},
            'timing': {'beam_max_interval_seconds': 1,
                       'count_window_attestation': 'Synthetic TIFFs represent exactly the supplied windows'},
            'reports': {'enabled': False},
        }
        session = create_processing_session('exsitu', config)
        with warnings.catch_warnings(), redirect_stdout(StringIO()):
            warnings.simplefilter('ignore', BeamDuplicateAveragingWarning)
            self.assertEqual(session.run('project').state.value, 'completed')
            with patch.object(beam_log, '_shared_content', side_effect=observe_common), \
                 patch.object(beam_log, '_canonical_json', side_effect=count_encodings):
                outcome = session.run('corrections')
            self.assertEqual(outcome.state.value, 'completed', outcome.message)
        result = session.artifacts.require('correction_result')
        path, rows = recorded_beam_rows(self, result['metadata_path'])
        self.assertEqual(encoded, Counter(source_parsing=1, duplicate_groups=1))
        self.assertEqual(Counter(field_by_identity.values()), encoded)
        self.assertEqual(len(rows), frame_count)
        packed = beam_log.read_compact_beam_log(path)
        shared, = packed['shared_beam_provenance']
        self.assertEqual(set(shared['source_sha256']), {str(first), str(second)})
        self.assertEqual([len(source['timestamp_parsing']) for source in shared['source_parsing']], [4097, 512])
        self.assertEqual(len(shared['duplicate_groups']), 512)
        self.assertEqual(shared['raw_row_count'], 4609)
        self.assertEqual([row['beam_provenance']['common_index'] for row in packed['frames']], [0] * frame_count)
        for index, row in enumerate(rows):
            self.assertEqual(row['time'], BASE + timedelta(seconds=2*index + 1))
            self.assertEqual(row['total_beam_integral'], 20.)
            self.assertEqual(row['relative_factor'], 1/30)
            self.assertEqual(len(row['beam_provenance']['supporting_intervals']), 2)
        for image in (result['successful_outputs'][0], result['successful_outputs'][-1]):
            np.testing.assert_allclose(tifffile.imread(image), 300., rtol=1e-6)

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
            with self.subTest(timezone=str(clock_zone)):
                with redirect_stdout(StringIO()):
                    result = data.run_operando_pipeline(layout/'final'/experiments[0],
                        beamhistory_path=source.parent, scientific_policy='v3', beam_timezone=clock_zone,
                        reference_beam_integral_per_minute=600, tpx_time=2, n_tpx_per_image=1,
                        file_filter='3to1000', beam_max_interval_seconds=1,
                        count_window_attestation=config['timing']['count_window_attestation'],
                        results_dir=self.root/f'timezone_output_{index}')
                self.assertTrue(Path(result['metadata_path']).is_file())
                _, rows = recorded_beam_rows(self, result['metadata_path'])
                provenance = rows[0]['beam_provenance']
                self.assertEqual(provenance['source_timezone'], str(clock_zone))
                self.assertEqual(provenance['source_parsing'][0]['source_timezone'], str(clock_zone))
                self.assertEqual(provenance['averaged_timestamp_count'], 0)
                np.testing.assert_allclose(tifffile.imread(result['successful_outputs'][0]), 600,rtol=1e-6,atol=1e-6)

    def test_direct_scalar_inspection_retry_keeps_detailed_evidence_and_pixels(self):
        _, layout, experiments, config = self.proposal_config()
        sample_path = layout/'final'/experiments[0]
        sample = next(path for path in sample_path.rglob('*.tiff') if 'sumAllRuns' not in path.name)
        source_bytes = sample.read_bytes()
        masked = np.zeros((6, 6), dtype=bool)
        masked[0, 0] = True
        source_mask = Path(str(sample) + '.validity.npz')
        np.savez_compressed(source_mask, valid=~masked, imputed=np.zeros_like(masked), masked_out=masked)
        mask_bytes = source_mask.read_bytes()
        output_dir = self.root/'direct'
        processing_dir = output_dir/'metadata'
        options = {
            'beamhistory_path': config['corrections']['beamhistory_path'],
            'scientific_policy': 'v3', 'reference_beam_integral_per_minute': 600,
            'tpx_time': 2, 'n_tpx_per_image': 1, 'file_filter': '3to1000',
            'beam_max_interval_seconds': 1,
            'count_window_attestation': config['timing']['count_window_attestation'],
            'results_dir': output_dir, 'metadata_path': processing_dir/'science.json',
        }
        with warnings.catch_warnings(), redirect_stdout(StringIO()):
            warnings.simplefilter('ignore', BeamDuplicateAveragingWarning)
            result = data.run_operando_pipeline(sample_path, **options)
            path, rows = recorded_beam_rows(self, result['metadata_path'])
            compact_bytes = path.read_bytes()
            historical_path = processing_dir/'obint_beam_log.csv'
            historical_bytes = b'filename,total_beam_integral\nsaved.tiff,123\n'
            historical_path.write_bytes(historical_bytes)
            retry = data.run_operando_pipeline(sample_path, compact_beam_log=False, **options)
        self.assertEqual(path, processing_dir/'obint_beam_log.json.gz')
        self.assertEqual(Path(result['beam_log_path']), path)
        self.assertEqual(Path(retry['beam_log_path']), path)
        self.assertEqual(path.read_bytes(), compact_bytes)
        self.assertIsNone(result['beam_log_scalar_path'])
        scalar_path = Path(retry['beam_log_scalar_path'])
        self.assertEqual(scalar_path, processing_dir/'obint_beam_log_scalars.csv')
        with scalar_path.open(newline='') as handle:
            inspected, = csv.DictReader(handle)
        self.assertEqual(float(inspected['relative_factor']), 1/60)
        self.assertEqual(float(inspected['total_beam_integral']), 10.)
        self.assertEqual(inspected['corrected_filename'], rows[0]['corrected_filename'])
        for nested in ('beam_provenance', 'exposure_windows', 'tpx3_beam_integrals_json'):
            self.assertIn(nested, rows[0])
            self.assertNotIn(nested, inspected)
        self.assertEqual(historical_path.read_bytes(), historical_bytes)
        self.assertEqual(sample.read_bytes(), source_bytes)
        self.assertEqual(source_mask.read_bytes(), mask_bytes)
        for corrected in (result, retry):
            image_path, = corrected['successful_outputs']
            pixels = tifffile.imread(image_path)
            self.assertTrue(np.isnan(pixels[0, 0]))
            np.testing.assert_allclose(pixels[~masked], 600., rtol=1e-6)
            with np.load(image_path + '.validity.npz', allow_pickle=False) as masks:
                np.testing.assert_array_equal(masks['valid'], ~masked)
                np.testing.assert_array_equal(masks['masked_out'], masked)
                np.testing.assert_array_equal(masks['imputed'], np.zeros_like(masked))

    def test_published_log_conflict_preserves_the_bound_evidence(self):
        from lumacam_pipeline.handover import MANIFEST
        from lumacam_pipeline.processing import create_processing_session

        _, _, _, config = self.proposal_config()
        config['background']['enabled'] = False
        session = create_processing_session('exsitu', config)
        with warnings.catch_warnings(), redirect_stdout(StringIO()):
            warnings.simplefilter('ignore', BeamDuplicateAveragingWarning)
            for section in ('project', 'corrections', 'images'):
                outcome = session.run(section)
                self.assertEqual(outcome.state.value, 'completed', outcome.message)
            result = session.artifacts.require('correction_result')
            metadata_path = Path(result['metadata_path'])
            log_path, _ = recorded_beam_rows(self, metadata_path)
            self.assertEqual(result['beam_log_sha256'], hashlib.sha256(log_path.read_bytes()).hexdigest())
            self.assertEqual(result['beam_log_count'], 1)
            manifest = session.artifacts.require('results_dir')/MANIFEST
            self.assertTrue(manifest.is_file())
            log_bytes = log_path.read_bytes()
            session.artifacts.put('compact_beam_log', False, 'test')
            outcome = session.run('corrections')
            self.assertEqual(outcome.state.value, 'completed', outcome.message)
            self.assertEqual(log_path.read_bytes(), log_bytes)
            scalar = Path(session.artifacts.require('correction_result')['beam_log_scalar_path'])
            self.assertEqual(scalar, log_path.with_name('obint_beam_log_scalars.csv'))
            self.assertTrue(scalar.is_file())
            published = {path: path.read_bytes() for path in (log_path, metadata_path, manifest)}
            correct = data.intensity_correct_experiment

            def different_log(*args, **kwargs):
                corrected = correct(*args, **kwargs)
                corrected['beam_log'][0]['additional_evidence'] = 'synthetic divergent detail'
                return corrected

            with patch.object(data, 'intensity_correct_experiment', side_effect=different_log):
                outcome = session.run('corrections')
            self.assertEqual(outcome.state.value, 'failed', outcome.message)
            self.assertIn('DOSE_OUTPUT_CONFLICT', outcome.message)
            for path, previous_bytes in published.items():
                self.assertEqual(path.read_bytes(), previous_bytes, str(path))

            log_path.write_bytes(b'truncated synthetic observation')
            with patch.object(data, 'intensity_correct_experiment') as correction:
                outcome = session.run('corrections')
            self.assertEqual(outcome.state.value, 'failed', outcome.message)
            self.assertIn('Recorded beam correction log missing or changed', outcome.message)
            correction.assert_not_called()
            self.assertEqual(log_path.read_bytes(), b'truncated synthetic observation')
            self.assertEqual(metadata_path.read_bytes(), published[metadata_path])
            self.assertEqual(manifest.read_bytes(), published[manifest])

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
            directories = [proposal/'analysis'/experiments[0]/'3to1000']
            if command == 'process-batch':
                directories = [Path(row['result_dir']) for row in json.loads(output.getvalue())['experiments']]
            for directory in directories:
                path, _ = recorded_beam_rows(self, directory/'processing/processing_metadata.json')
                self.assertFalse(path.with_name('obint_beam_log.csv').exists())
                self.assertFalse(path.with_name('obint_beam_log_scalars.csv').exists())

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
