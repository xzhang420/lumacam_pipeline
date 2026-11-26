"""No-copy arithmetic with full provenance: deterministic synthetic regressions."""
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import gzip
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from lumacam_pipeline.beam_contract import canonical_beam, integrate_windows
from lumacam_pipeline.time_contract import ContractError

BASE=datetime(2026,1,1,tzinfo=timezone.utc)


class CopyTrackedDict(dict):
    copies=0
    def __deepcopy__(self,memo):
        type(self).copies+=1
        return type(self)({deepcopy(key,memo):deepcopy(value,memo) for key,value in self.items()})


def marked(times=(0,2,4,6),values=(2,3,4,5)):
    frame=pd.DataFrame({'timestamp':pd.to_datetime([BASE+timedelta(seconds=t) for t in times],utc=True),
        'beam_count':np.asarray(values,dtype=float)})
    frame.attrs={'beam_provenance':CopyTrackedDict(duplicate_policy='arithmetic_mean_v1',data_identity='synthetic-identity',
        timestamp_parsing=[{'original':str(i),'utc':str(i),'quality':{'declared':True}} for i in range(200)],
        duplicate_groups=[{'timestamp':'2026-01-01T00:00:00+00:00','value_multiplicities':[{'beam_count':2.,'row_count':1}]}]),
        'beamhistory_source_files':['SYNTHETIC.csv'],'extra':{'retained':[1,2,3]}}
    return frame


def window(a,b):
    return [{'start':BASE+timedelta(seconds=a),'end':BASE+timedelta(seconds=b),'duration_s':b-a}]


class ProvenancePerformanceTests(unittest.TestCase):
    def test_compact_beam_log_deduplicates_without_losing_frame_evidence(self):
        from lumacam_pipeline.legacy_backend.operando_data import (
            load_obint_beam_log, save_obint_beam_log,
        )

        time = pd.Timestamp('2026-01-01T00:00:00.000000007Z')
        common = {'data_identity': 'source-1', 'timestamp_parsing': [{'text': 't'}]}
        rows = [
            {'time': time, 'total_beam_integral': None,
             'beam_provenance': {**common, 'gap_audit': {'action': 'beam_disruption'}}},
            {'time': time + pd.Timedelta(1, 'ns'), 'total_beam_integral': 9,
             'beam_provenance': {**common, 'gap_audit': {'action': 'held'},
                                 'supporting_intervals': [{'seconds': 2}]}},
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'beam.json.gz'
            save_obint_beam_log(rows, path)
            with gzip.open(path, 'rt', encoding='utf-8') as stream:
                self.assertEqual(json.load(stream)['shared_beam_provenance'], [common])
            self.assertEqual(load_obint_beam_log(path), rows)

    def test_marked_and_raw_math_do_not_deepcopy_provenance(self):
        for policy in ('strict','legacy_hold','bounded_hold'):
            with self.subTest(policy=policy):
                frame=marked();before_values=pd.DataFrame(frame,copy=False).to_numpy(copy=True)
                before_attrs=deepcopy(frame.attrs);CopyTrackedDict.copies=0
                result=integrate_windows(frame,window(0,4),max_interval_seconds=2,gap_policy=policy,
                    **({'gap_hold_seconds':11} if policy=='bounded_hold' else {}))
                self.assertEqual(CopyTrackedDict.copies,0)
                self.assertEqual(result['total_beam_integral'],10.)
                self.assertEqual(frame.attrs,before_attrs)
                np.testing.assert_array_equal(pd.DataFrame(frame,copy=False).to_numpy(),before_values)
                for key,value in frame.attrs['beam_provenance'].items():
                    self.assertEqual(result['beam_provenance'][key],value)
                self.assertEqual(result['beam_provenance']['source_files'],['SYNTHETIC.csv'])
        frame=marked();frame.attrs['beam_provenance'].pop('duplicate_policy')
        CopyTrackedDict.copies=0
        canonical_beam(frame)
        self.assertEqual(CopyTrackedDict.copies,0)

    def test_returned_numeric_data_independent_and_metadata_alias_unchanged(self):
        frame=marked();canonical=canonical_beam(frame)
        self.assertEqual(canonical.attrs,frame.attrs)
        self.assertIs(canonical.attrs['beam_provenance'],frame.attrs['beam_provenance'])
        canonical.loc[0,'beam_count']=99.
        self.assertEqual(pd.DataFrame(frame,copy=False).iloc[0].beam_count,2.)
        canonical.loc[0,'timestamp']=pd.Timestamp(BASE)+pd.Timedelta(1,'ns')
        self.assertEqual(pd.DataFrame(frame,copy=False).iloc[0].timestamp,pd.Timestamp(BASE))

    def test_ns_dst_duplicates_and_mutable_invalid_observations(self):
        frame=marked();plain=pd.DataFrame(frame,copy=False)
        plain.loc[0,'timestamp']=pd.Timestamp('2026-01-01T00:00:00.000000007Z')
        self.assertEqual(canonical_beam(frame).timestamp.iloc[0].value%1000,7)
        for value in (float('nan'),float('inf'),-1.):
            invalid=marked();invalid.loc[0,'beam_count']=value
            with self.assertRaisesRegex(ContractError,'BEAM_VALUE_INVALID'):canonical_beam(invalid)
        repeated=marked((0,0,2,4))
        with self.assertRaisesRegex(ContractError,'BEAM_ALREADY_AVERAGED_DUPLICATES'):canonical_beam(repeated)
        raw=pd.DataFrame({'timestamp':['2026-10-25T02:30:00','2026-10-25T02:30:00'], 'beam_count':[2.,4.]})
        canonical=canonical_beam(raw,source_timezone='Europe/Zurich',folds={0:0,1:1})
        self.assertEqual((canonical.timestamp.iloc[1]-canonical.timestamp.iloc[0]).total_seconds(),3600)
        duplicate=pd.DataFrame({'timestamp':['2026-01-01T00:00:00.000000007Z']*2+['2026-01-01T00:00:02.000000007Z'],
            'beam_count':[2.,6.,10.]})
        averaged=canonical_beam(duplicate)
        self.assertEqual(averaged.beam_count.tolist(),[4.,10.])
        self.assertEqual(averaged.attrs['beam_provenance']['averaged_source_row_count'],2)
        self.assertEqual(averaged.timestamp.iloc[0].value%1000,7)

    def test_held_and_rejected_gap_results_preserve_full_metadata(self):
        frame=marked((0,8,16,18))
        accepted=integrate_windows(frame,window(0,1),max_interval_seconds=2,gap_policy='bounded_hold',gap_hold_seconds=11)
        rejected=integrate_windows(frame,window(2,16),max_interval_seconds=2,gap_policy='bounded_hold',gap_hold_seconds=11)
        self.assertEqual(accepted['beam_gap_audit']['action'],'held')
        self.assertEqual(accepted['total_beam_integral'],2.)
        self.assertEqual(rejected['beam_gap_audit']['action'],'beam_disruption')
        self.assertIsNone(rejected['total_beam_integral'])
        for result in (accepted,rejected):
            self.assertEqual(result['beam_provenance']['timestamp_parsing'],frame.attrs['beam_provenance']['timestamp_parsing'])
            self.assertEqual(result['beam_provenance']['duplicate_groups'],frame.attrs['beam_provenance']['duplicate_groups'])
