"""Analytical v3 beam/time/background contracts; synthetic sources only."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import tifffile

from lumacam_pipeline.time_contract import ContractError, normalize_timestamp, normalize_timestamps
from lumacam_pipeline.beam_contract import (
    integrate_windows, correction_factor, correct_array, exposure_centroid,
    validate_count_window_identity, validate_nominal_exposures,
)
from lumacam_pipeline.legacy_backend import operando_data as data

UTC = timezone.utc
BASE = datetime(2026, 1, 1, tzinfo=UTC)

def windows(*pairs):
    return [{"start": BASE + timedelta(seconds=a), "end": BASE + timedelta(seconds=b),
             "duration_s": b-a, "file_name": str(i)} for i, (a,b) in enumerate(pairs)]

def beam(times=(0,2,5,9), values=(2,4,6,100)):
    return pd.DataFrame({"timestamp": [BASE+timedelta(seconds=t) for t in times], "beam_count": values})

class TimeContractTests(unittest.TestCase):
    def test_v3_unix_units_preserve_nanoseconds(self):
        with tempfile.TemporaryDirectory() as temp:
            for unit,scale in (("s",1),("ms",1000),("us",1000000),("ns",1000000000)):
                source=Path(temp)/f"{unit}.csv"
                base=1700000000*scale
                source.write_text(f"{base},1\n{base+2*scale},2\n")
                loaded=data.load_beamhistory(source,scientific_policy="v3",warn_on_gaps=False)
                self.assertEqual(loaded["timestamp"].iloc[0].value,1700000000000000000)
            source=Path(temp)/"ns.csv"
            source.write_text("1700000000000000001,1\n1700000000000000002,2\n")
            loaded=data.load_beamhistory(source,scientific_policy="v3",warn_on_gaps=False)
            self.assertEqual(loaded["timestamp"].iloc[0].value,1700000000000000001)

    def test_metadata_naive_time_is_interpreted_before_conversion(self):
        with tempfile.TemporaryDirectory() as temp:
            metadata=Path(temp)
            (metadata/"acquisition.json").write_text(json.dumps({"started_at":"2026-07-01T12:00:00", "ended_at":"2026-07-01T12:00:02"}))
            with self.assertRaisesRegex(ContractError,"TIMEZONE_REQUIRED"):
                data.get_exposure_windows(metadata_dir=metadata,scientific_policy="v3")
            result=data.get_exposure_windows(metadata_dir=metadata,scientific_policy="v3",source_timezone="Europe/Zurich")
            self.assertEqual(result[0]["start"].isoformat(),"2026-07-01T10:00:00+00:00")

    def test_host_timezone_does_not_change_utc_or_dose(self):
        original = os.environ.get("TZ")
        try:
            for host in ("UTC", "Europe/Zurich", "America/New_York"):
                os.environ["TZ"] = host
                time.tzset()
                dt, provenance = normalize_timestamp("2026-07-01 12:00:00", source_timezone="Europe/Zurich")
                self.assertEqual(dt.isoformat(), "2026-07-01T10:00:00+00:00")
                self.assertEqual(provenance["original"], "2026-07-01 12:00:00")
                self.assertEqual(integrate_windows(beam(), windows((1,7)), max_interval_seconds=4)["total_beam_integral"],26)
        finally:
            if original is None: os.environ.pop("TZ", None)
            else: os.environ["TZ"] = original
            time.tzset()

    def test_naive_and_dst_errors_are_explicit(self):
        for value, tz, code in (("2026-01-01 00:00",None,"TIMEZONE_REQUIRED"),
                                ("2026-10-25 02:30","Europe/Zurich","DST_AMBIGUOUS"),
                                ("2026-03-29 02:30","Europe/Zurich","DST_NONEXISTENT")):
            with self.subTest(code=code), self.assertRaises(ContractError) as caught:
                normalize_timestamp(value, source_timezone=tz)
            self.assertEqual(caught.exception.code, code)
        result, _ = normalize_timestamps(["2026-10-25 02:30"]*2, source_timezone="Europe/Zurich", folds=[0,1])
        self.assertEqual([x.isoformat() for x in result], ["2026-10-25T00:30:00+00:00","2026-10-25T01:30:00+00:00"])
        keyed,_=normalize_timestamps(["2026-10-25 02:30"]*2,source_timezone="Europe/Zurich",folds={"0":0,"1":1})
        self.assertEqual(keyed,result)

    def test_v3_loader_preserves_utc_and_duplicates_provenance(self):
        with tempfile.TemporaryDirectory() as temp:
            source=Path(temp)/"beam.csv"
            source.write_text("2026-01-01T00:00:00Z,2\n2026-01-01T00:00:00Z,2\n2026-01-01T00:00:02Z,4\n")
            loaded=data.load_beamhistory(source, scientific_policy="v3", warn_on_gaps=False)
            self.assertEqual(str(loaded["timestamp"].dt.tz), "UTC")
            self.assertEqual(len(loaded), 2)
            self.assertEqual(loaded.attrs["beam_provenance"]["identical_duplicate_count"],1)

class BeamContractTests(unittest.TestCase):
    def test_frozen_forward_intervals_and_excluded_acquisition_gaps(self):
        first=integrate_windows(beam(), windows((1,7)), max_interval_seconds=4)
        self.assertEqual((first["total_beam_integral"], first["total_effective_exposure_s"], first["beam_integral_per_minute"]),(26,6,260))
        second=integrate_windows(beam(), windows((0,1),(8,9)), max_interval_seconds=4)
        self.assertEqual((second["total_beam_integral"],second["beam_integral_per_minute"]),(8,240))
        self.assertEqual(correction_factor(260,520,6,6),.5)
        self.assertEqual(float(correct_array([10],correction_factor(260,520,6,6))["image"][0]),20)
        self.assertEqual(float(correct_array([10],correction_factor(260,520,3,6))["image"][0]),40)
        self.assertEqual(float(correct_array([10],correction_factor(1,1,4,4.25))["image"][0]),10.625)

    def test_gaps_duplicates_endpoint_and_window_consistency(self):
        cases=[(beam(),windows((1,7)),{},"BEAM_INTERVAL_REQUIRED"),
               (beam(),windows((1,7)),{"max_interval_seconds":2},"BEAM_UNSUPPORTED_INTERVAL"),
               (beam(),windows((9,10)),{"max_interval_seconds":4},"BEAM_COVERAGE_INCOMPLETE"),
               (beam(),windows((0,3),(2,4)),{"max_interval_seconds":4},"EXPOSURE_WINDOWS_OVERLAP"),
               (beam(values=(2,-4,6,100)),windows((1,7)),{"max_interval_seconds":4},"BEAM_VALUE_INVALID")]
        for bh,win,kwargs,code in cases:
            with self.subTest(code=code),self.assertRaises(ContractError) as caught:
                integrate_windows(bh,win,**kwargs)
            self.assertEqual(caught.exception.code,code)
        with self.assertWarnsRegex(UserWarning, "averaged 2 original rows"):
            averaged = integrate_windows(beam((0,0,2),(1,2,3)), windows((0,1)), max_interval_seconds=4)
        self.assertEqual((averaged["total_beam_integral"], averaged["beam_integral_per_minute"]), (1.5,90))
        held=integrate_windows(beam(),windows((1,7)),gap_policy="legacy_hold")
        self.assertEqual(held["total_beam_integral"],26)
        self.assertEqual(held["beam_provenance"]["gap_policy"],"legacy_hold")
        bad=windows((0,1));bad[0]["duration_s"]=2
        with self.assertRaisesRegex(ContractError,"EXPOSURE_DURATION_MISMATCH"):
            integrate_windows(beam(),bad,max_interval_seconds=4)

    def test_centroid_and_count_binding_and_nominal_targets(self):
        centroid=exposure_centroid(windows((0,10),(20,40)))
        self.assertAlmostEqual((centroid-BASE).total_seconds(),21.666667,places=6)
        with tempfile.TemporaryDirectory() as temp:
            source=Path(temp)/"sample.tiff";source.write_bytes(b"synthetic")
            win=windows((0,1))
            with self.assertRaisesRegex(ContractError,"COUNT_WINDOW_IDENTITY_REQUIRED"):
                validate_count_window_identity(source,win)
            binding={"source_sha256":hashlib.sha256(b"synthetic").hexdigest(),"included_records":["0"],"excluded_records":[]}
            binding["included_windows"]=[{"file_name":"0","start_unix_ns":pd.Timestamp(BASE).value,
                                         "end_unix_ns":pd.Timestamp(BASE+timedelta(seconds=1)).value}]
            self.assertEqual(validate_count_window_identity(source,win,binding=binding)["status"],"verified")
            binding["included_records"]=["different"]
            with self.assertRaisesRegex(ContractError,"COUNT_WINDOW_IDENTITY_MISMATCH"):
                validate_count_window_identity(source,win,binding=binding)
            self.assertEqual(validate_count_window_identity(source,win,legacy_attestation="Counts match these windows") ["status"],"legacy_attested")
        with self.assertRaisesRegex(ContractError,"EXPOSURE_TARGET_MISMATCH"):
            validate_nominal_exposures([{"nominal_effective_exposure_s":4},{"nominal_effective_exposure_s":8}])

    def test_missing_and_negative_reference_never_become_zero(self):
        corrected=correct_array([0,10,10,10],1,reference=[2,0,-1,np.nan])
        np.testing.assert_equal(corrected["image"],[0,np.nan,np.nan,np.nan])
        self.assertEqual(corrected["valid_mask"].tolist(),[True,False,False,False])
        self.assertTrue(np.isnan(correct_array([10],0)["image"][0]))
        self.assertEqual(correct_array([10],1e-8)["image"][0],1e9)

    def test_reference_operator_retains_invalid_and_imputed_states(self):
        prepared=data.process_reference_images([np.array([[0,2],[4,6.]])],bin_y=1,bin_x=1,scientific_policy="v3",return_details=True)
        np.testing.assert_equal(prepared["image"], [[np.nan,4],[4,6]])
        self.assertTrue(prepared["imputed_mask"][0,1])
        self.assertFalse(prepared["valid_mask"][0,0])

    def test_reference_zero_counts_contribute_before_denominator_validity(self):
        prepared=data.process_reference_images([np.array([[0.,8.]]),np.array([[4.,8.]])],
            bin_y=1,bin_x=1,scientific_policy="v3",return_details=True)
        np.testing.assert_equal(prepared["image"],[[5.,8.]])
        np.testing.assert_equal(prepared["contributors"],[[2,2]])
        np.testing.assert_equal(prepared["valid_mask"],[[True,True]])
        np.testing.assert_equal(prepared["imputed_mask"],[[True,False]])

    def test_reference_supported_block_average_is_aggregation_not_imputation(self):
        prepared=data.process_reference_images([np.array([[1.,1.,5.,7.],[1.,1.,6.,8.]])],
            bin_y=2,bin_x=2,scientific_policy="v3",return_details=True)
        np.testing.assert_equal(prepared["image"],[[3.75,3.75,6.5,6.5],[3.75,3.75,6.5,6.5]])
        np.testing.assert_equal(prepared["imputed_mask"],[[True,True,False,False],[True,True,False,False]])
        self.assertEqual(prepared["preparation"]["aggregation_changed_pixels"],4)
        self.assertEqual(prepared["preparation"]["spatial_contributor_counts"],[[4,4]])
        from lumacam_pipeline.measurements import measure_stack
        corrected=correct_array(np.full((2,4),10.),1,reference=prepared["image"],reference_imputed=prepared["imputed_mask"])
        table,_,_,_=measure_stack([corrected["image"]],[None],{'include_imputed':False},
            pixel_states=[{'invalid':~corrected['valid_mask'],'imputed':corrected['imputed_mask'],
                'masked_out':corrected['masked_out_mask']}],quantity_kind='reference_ratio',unit='1')
        self.assertAlmostEqual(table.value.iloc[0],10/6.5)
        self.assertEqual(table.eligible_pixels.iloc[0],4)

    def test_reference_invalid_acquisition_and_zero_averaged_denominator_are_not_repaired(self):
        prepared=data.process_reference_images([np.array([[np.nan,0.,-1.,8.]]),np.array([[4.,0.,5.,8.]])],
            bin_y=1,bin_x=2,scientific_policy="v3",return_details=True)
        np.testing.assert_equal(prepared["image"],[[np.nan,np.nan,np.nan,8.]])
        np.testing.assert_equal(prepared["contributors"],[[1,2,1,2]])
        self.assertFalse(prepared["imputed_mask"].any())

    def test_reference_imputation_propagates_only_from_imputed_contributors(self):
        prepared=data.process_reference_images([np.array([[1.,7.],[7.,7.]])],
            bin_y=2,bin_x=2,scientific_policy="v3",return_details=True)
        self.assertTrue(prepared["imputed_mask"].all())
        self.assertEqual(prepared["preparation"]["floor_changed_pixels"],1)
        self.assertEqual(prepared["preparation"]["imputed_pixels"],4)

class SourceInventoryTests(unittest.TestCase):
    def test_sources_use_individual_factors_and_strict_inventory(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); runs=[]
            for index in range(2):
                directory=root/str(index);directory.mkdir()
                metadata=directory/"metadata";metadata.mkdir()
                (metadata/"acquisition.json").write_text(json.dumps({
                    "started_at":(BASE+timedelta(seconds=2*index)).isoformat(),
                    "ended_at":(BASE+timedelta(seconds=2*index+2)).isoformat(),
                    "planned_effective_exposure_s":2}))
                source=directory/"image.tiff";tifffile.imwrite(source,np.full((2,2),10,np.float32))
                runs.append({"name":str(index),"layout_type":"v2","image_files":[str(source)],"metadata_dir":str(metadata)})
            layout={"layout_type":"v2","layout_root":str(root),"experiment":"synthetic","experiment_dir":str(root),"runs":runs}
            beam_path=root/"beam.csv"
            beam_path.write_text("2026-01-01T00:00:00Z,1\n2026-01-01T00:00:02Z,2\n2026-01-01T00:00:04Z,99\n")
            result=data.intensity_correct_experiment(layout,root/"corrected",beamhistory_path=beam_path,
                reference_beam_integral_per_minute=120,scientific_policy="v3",beam_max_interval_seconds=2,
                count_window_attestation="Synthetic fixture exact generation",return_details=True,verbose=False)
            corrected=np.stack([tifffile.imread(path) for path in result["successful_outputs"]])
            # Doses 2/4 and common reference-minute dose 120 give 600/300.
            np.testing.assert_equal(corrected[:,0,0],[600,300])
            self.assertEqual(corrected[:,0,0].mean(),450)
            self.assertEqual(corrected[:,0,0].sum(),900)
            # A missing explicitly selected path must stay in the source inventory.
            Path(runs[0]["image_files"][0]).unlink()
            result=data.intensity_correct_experiment(layout,root/"corrected",scientific_policy="v3",return_details=True,verbose=False)
            self.assertEqual(len(result["selected_sources"]),2)
            self.assertEqual(len(result["successful_outputs"]),1)
            self.assertEqual(len(result["failed_sources"]),1)
            self.assertFalse(result["publication_allowed"])
            self.assertEqual(result["publishable_outputs"],[])

    def test_background_selects_first_records_and_keeps_genuine_zero(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            for index,value in enumerate((0,10,100)):
                tifffile.imwrite(root/f"{index}.tiff",np.full((2,2),value,np.float32))
            result=data.compute_background_image(root,n_images=2,scientific_policy="v3",return_details=True)
            np.testing.assert_equal(result["image"],np.full((2,2),5))
            self.assertEqual([Path(p).name for p in result["selected_sources"]],["0.tiff","1.tiff"])
            (root/"0.tiff").write_bytes(b"unreadable")
            with self.assertRaisesRegex(ContractError,"SOURCE_INVENTORY_INCOMPLETE"):
                data.compute_background_image(root,n_images=2,scientific_policy="v3")
            result=data.compute_background_image(root,n_images=2,scientific_policy="v3",allow_partial=True,return_details=True)
            np.testing.assert_equal(result["image"],np.full((2,2),10))
            self.assertEqual(len(result["failed_sources"]),1)
            self.assertEqual(result["status"],"incomplete")

    def test_signed_background_and_exact_failure_inventory(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); source=root/"sources";source.mkdir()
            tifffile.imwrite(source/"valid.tiff",np.array([[1,np.nan]],np.float32))
            (source/"bad.tiff").write_bytes(b"bad")
            bg=root/"bg.tiff";tifffile.imwrite(bg,np.array([[2,2]],np.float32))
            result=data.background_subtract_directory(source,root/"out",bg,scientific_policy="v3")
            self.assertEqual(result["status"],"incomplete")
            self.assertEqual([Path(p).name for p in result["successful_outputs"]],["valid.tiff"])
            np.testing.assert_equal(tifffile.imread(root/"out/valid.tiff"),[[-1,np.nan]])
            self.assertEqual(len(result["failed_sources"]),1)

if __name__ == "__main__": unittest.main()
