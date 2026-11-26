"""Integration checks for quantity declarations, support and matched-acquisition evidence."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
import tifffile

from lumacam_pipeline.catalog import v3_defaults
from lumacam_pipeline.config import ConfigValues
from lumacam_pipeline.exsitu_analysis import run_exsitu, _match_signal
from lumacam_pipeline.preflight import validate_action_settings
from lumacam_pipeline.prepared_inputs import output_quantity


class ExSituContract(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.p = self.root / "input.json"
        self.out = self.root / "result"
        self.image = self.root / "image.tiff"
        tifffile.imwrite(self.image, np.array([[0, 0.5], [1, 3]], np.float32))
        self.sample = dict(sample="sample", variant="a", quantity_kind="calibrated_thickness", unit="µm",
                           calibration={"basis":"measured reference foil", "reference_thickness_um":2.0},
                           pixel_size_um=1000, scale_basis="object-plane standard", images=[{"path":"image.tiff"}],
                           rois=[dict(name="footprint", region="whole", mask=[[True, True], [True, False]],
                                      active_threshold=0.1, electrode_area_mm2=4.)])

    def run_recipe(self, validate=False):
        self.p.write_text(json.dumps({"schema_version":1, "samples":[self.sample]}))
        return run_exsitu(self.p, self.out, validate_only=validate)

    def test_exact_thickness_and_replay(self):
        self.assertEqual(self.run_recipe(True)["status"], "ready")
        self.assertFalse(self.out.exists())
        paths = self.run_recipe()["artifacts"]
        tab = pd.read_csv(paths["roi_frames"]).iloc[0]
        self.assertEqual(tab["eligible_pixels"],3)
        self.assertEqual(tab["nci_mean_um"],.5)
        self.assertEqual(tab["nci_active_mean_um"],.75)
        self.assertEqual(tab["nci_area_normalized_um"],.375)
        self.assertTrue(pd.isna(tab["total_counts"]))
        self.assertTrue(Path(paths["overview_pdf"]).read_bytes().startswith(b"%PDF"))
        self.assertEqual(run_exsitu(paths["recipe"], self.root / "again", validate_only=True)["images"],1)
        with self.assertRaises(FileExistsError): self.run_recipe()
        tifffile.imwrite(self.image, np.ones((2,2)))
        with self.assertRaisesRegex(ValueError,"Replay input changed"):
            run_exsitu(paths["recipe"], self.root/"replay", validate_only=True)

    def test_missing_evidence_and_late_failure_do_not_publish(self):
        del self.sample["calibration"]
        with self.assertRaisesRegex(ValueError,"reference thickness"): self.run_recipe()
        self.sample.update(quantity_kind="reconstructed_counts", unit="counts", rois=[{"name":"a","region":"whole"}])
        self.sample["images"].append({"path":"absent.tif"})
        with self.assertRaises(FileNotFoundError): self.run_recipe()
        self.assertFalse(self.out.exists())
        self.sample["images"].pop()
        self.sample["targets"]=[{"name":"test","type":"edge","bounds":[0,0,2,2]}]
        with self.assertRaisesRegex(ValueError,"count_statistic"): self.run_recipe()
        self.sample["count_statistic"]="native"
        self.assertEqual(self.run_recipe(True)["fit_statuses"][0]["status"],"failed")

    def test_recipe_cannot_relabel_image_bound_unit(self):
        tifffile.imwrite(self.image, np.ones((5,5)), description=json.dumps({"quantity_kind":"reference_ratio","unit":"1"}))
        with self.assertRaisesRegex(ValueError,"reference_ratio"): self.run_recipe(True)

    def test_legacy_beam_factor_blocks_raw_count_claim_and_multiple_recorded_runs_are_not_one(self):
        from lumacam_pipeline.exsitu_sources import _identity_and_duration
        self.sample.update(quantity_kind="reconstructed_counts",unit="counts",rois=[{"name":"r","region":"whole"}])
        tifffile.imwrite(self.image,np.array([[1,2],[3,4]],np.uint16),extratags=[(65001,"d",1,2.,False)])
        with self.assertRaisesRegex(ValueError,"Normalized dose evidence"): self.run_recipe(True)
        with self.assertRaisesRegex(ValueError,"multiple recorded runs"):
            _identity_and_duration({"run_id":"one"}, {}, [{"run_id":"a"},{"run_id":"b"}], None, "sum", [], {})

    def test_fits_beam_factor_and_partially_identified_contributors(self):
        from astropy.io import fits
        from lumacam_pipeline.exsitu_sources import _identity_and_duration
        file = self.root / "factor.fits"
        hdu = fits.PrimaryHDU(np.array([[1, 2], [3, 4]], np.int16))
        hdu.header["HIERARCH BeamCorrectionFactor"] = 2
        hdu.writeto(file)
        self.sample.update(quantity_kind="reconstructed_counts", unit="counts", images=[{"path":file.name}],
                           rois=[{"name":"footprint","region":"whole"}])
        with self.assertRaisesRegex(ValueError, "Normalized dose evidence"): self.run_recipe(True)
        for key in ("run_id","frame_id"):
            for members in ([{key:"a"}, {key:None}], [{key:"a"}, {key:"a","status":"failed"}]):
                with self.subTest(key=key,members=members), self.assertRaisesRegex(ValueError,"contributor"):
                    _identity_and_duration({key:"b"}, {}, members,None,"native",[],{})

    def test_no_implicit_reference_micrometre(self):
        defaults, origins = v3_defaults("exsitu", {"corrections":{"reference_enabled":True,
                                "reference_dir":"ref","quantity_kind":"calibrated_thickness"}})
        self.assertIsNone(defaults["corrections"]["reference_thickness_um"])
        with self.assertRaisesRegex(ValueError,"REFERENCE_CALIBRATION_REQUIRED"): output_quantity(defaults,True,False)
        defaults["corrections"]["reference_thickness_um"]=1
        conf=ConfigValues(defaults, origins=origins)
        self.assertIn("REFERENCE_CALIBRATION_REQUIRED",
                      [x["code"] for x in validate_action_settings(conf, ["corrections"])])
        conf.origins["corrections.reference_thickness_um"]="user_config"
        self.assertEqual(output_quantity(conf,True,False)["unit"],"um")

    def test_physical_coverage_counts_partial_pixel_area(self):
        from lumacam_pipeline.exsitu_roi import measure_rois
        row, = measure_rois(np.array([[2.]]), [{"name":"area","region":"whole","active_threshold":1,
                                                "electrode_area_mm2":1}], quantity_kind="calibrated_thickness",
                            unit="um",pixel_size_um=1000,pixel_states={"spatial_area_fraction":[[.25]]})
        self.assertEqual(row["remaining_roi_area_mm2"],.25)
        self.assertEqual(row["valid_area_mm2"],.25)
        self.assertEqual(row["active_area_mm2"],.25)
        self.assertEqual(row["area_normalized"],.5)
        masked, = measure_rois(np.array([[2.]]), [{"name":"area","region":"whole","active_threshold":1}],
                              quantity_kind="calibrated_thickness", unit="um",pixel_size_um=1000,
                              pixel_states={"incomplete_area_support":[[True]]})
        self.assertTrue(pd.isna(masked["active_area_mm2"]) and pd.isna(masked["valid_area_mm2"]))

    def test_corrections_cannot_create_thickness_without_reference_or_with_counts_unit(self):
        conf = {"corrections":{"quantity_kind":"calibrated_thickness", "reference_thickness_um":1.}}
        with self.assertRaisesRegex(ValueError,"REFERENCE_CALIBRATION_REQUIRED"): output_quantity(conf,False,False)
        conf["corrections"]["unit"]="counts"
        with self.assertRaisesRegex(ValueError,"CALIBRATION_UNIT_CONFLICT"): output_quantity(conf,True,False)

    def test_matched_acquisitions_need_exact_support_and_exposure(self):
        base = dict(sample="s", target="t", cohort_id="c", run_id="r", frame_id="0", status="ok",
                    count_statistic="native", independent_run=True, support_id="pixels", target_definition="geometry", scale_key=0, exposure_s=60.)
        a, b = dict(base,variant="a"), dict(base,variant="b")
        self.assertTrue(_match_signal([a,b]).comparison_status.eq("matched").all())
        for attr, value in (("run_id",""),("support_id","different"),("exposure_s",59),
                            ("frame_id","1"),("count_statistic","sum"),("independent_run",False),("status","review")):
            self.assertFalse(_match_signal([a,{**b,attr:value}]).comparison_status.eq("matched").any())
