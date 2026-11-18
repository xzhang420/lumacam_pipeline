"""Text-only calibration provenance must not infer material identity in v3."""
from datetime import datetime, timezone
import unittest

import numpy as np
import pandas as pd

from lumacam_pipeline.csv_export import native_tables
from lumacam_pipeline.section import PipelineSession
from lumacam_pipeline.sections.images import ImageMeasurementSection


class CsvBasisTests(unittest.TestCase):
    def session(self, *, revised=True, policy=None):
        session=PipelineSession([],{'workflow':{'scientific_policy':'v3' if revised else 'legacy'}})
        timestamp=datetime(2026,1,1,tzinfo=timezone.utc)
        values={'image_metrics_table':pd.DataFrame({'time':[timestamp],'frame':[0],'value':[2.],'label':['Thickness (μm)']}),
            'echem_times':[timestamp],'echem_potential':np.array([.1]),'echem_thickness':np.array([.5]),
            'echem_provenance':{'capacity':{'policy':policy or {'capacity_semantics':'signed_cumulative',
                'capacity_anchor':'zero_at_first','conversion_basis':'synthetic direct calibration; no material claim'}}}}
        for name,value in values.items():session.artifacts.put(name,value,'test')
        return session

    def test_v3_declared_generic_calibration_and_zero_baseline_are_material_neutral(self):
        _,table=native_tables(self.session())
        basis=table.thickness_basis.iloc[0]
        self.assertIn('synthetic direct calibration; no material claim',basis)
        self.assertIn('relative to first observed valid capacity sample',basis)
        self.assertNotIn('Li',basis);self.assertNotIn('lithium',basis.lower())
        np.testing.assert_array_equal(table.ec_thickness_um,[.5])
        np.testing.assert_array_equal(table.potential_V,[.1])

    def test_v3_declared_earlier_origin_and_disabled_conversion_are_explicit(self):
        _,table=native_tables(self.session(policy={'capacity_semantics':'signed_cumulative',
            'capacity_anchor':'include_initial','earlier_origin':'declared prior counter origin',
            'conversion_basis':'synthetic calibration'}))
        self.assertIn('includes declared earlier origin: declared prior counter origin',table.thickness_basis.iloc[0])
        _,disabled=native_tables(self.session(policy={'capacity_semantics':'disabled'}))
        self.assertEqual(disabled.thickness_basis.iloc[0],'EC thickness conversion disabled')

    def test_legacy_text_stays_explicitly_compatible(self):
        _,table=native_tables(self.session(revised=False))
        self.assertEqual(table.thickness_basis.iloc[0],'net transferred charge; unknown initial Li inventory')

    def test_v3_direct_image_section_uses_neutral_calibration_and_preserves_user_label(self):
        section=ImageMeasurementSection()
        for revised,label,expected in [(True,None,'Thickness (μm)'),(True,'Declared coating thickness (μm)','Declared coating thickness (μm)'),
            (False,None,'Li thickness (μm)')]:
            with self.subTest(revised=revised,label=label):
                session=self.session(revised=revised)
                session.artifacts.put('image_stack',[np.full((2,2),2.)],'test')
                session.artifacts.put('nci_calibrated',True,'test')
                outcome=section.run(session,{'label':label} if label else {})
                self.assertEqual(outcome.outputs['image_metric_label'],expected)
                self.assertEqual(outcome.outputs['image_metric_values'],[2.])


if __name__=='__main__':unittest.main()
