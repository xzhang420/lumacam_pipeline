"""Independent electrochemistry and image/electrochemistry synchronization."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .. import backends
from ..ec_contracts import validate_capacity_policy, nearest_time_table, ECContractError
from ..section import PipelineSection, SectionOutcome, SectionState


class ElectrochemistrySection(PipelineSection):
    id = "electrochemistry"
    title = "Electrochemistry"
    produces = ("echem_times", "echem_potential", "echem_thickness", "echem_cycles", "echem_current", "echem_capacity", "echem_provenance")

    def is_configured(self, config):
        return bool(config.get("enabled", True) and str(config.get("path", "")).strip())

    def run(self, session, config):
        path = Path(config["path"]).expanduser().resolve()
        if not path.exists():
            raise ValueError(f"Electrochemistry path does not exist: {path}")
        revised = session.config.get('workflow', {}).get('scientific_policy') == 'v3'
        if revised:
            requested = bool(config.get('thickness_requested', False)) or config.get('capacity_semantics') not in (None, '', 'disabled')
            policy = validate_capacity_policy(config, requested=requested)
            values = backends.nci_plots().load_echem_data(
                str(path), conv_thickness=policy.get('capacity_to_thickness'),
                time_column=str(config.get('time_column', 'time/s')),
                report_summary=bool(config.get('report_summary', True)),
                include_cycle=True, include_current=True, include_capacity=True, include_provenance=True,
                cycle_column=str(config.get('cycle_column', 'cycle number')),
                capacity_policy=policy, unit_mapping=config.get('unit_mapping') or {},
                source_timezone=config.get('timestamp_timezone') or None,
                dst_folds=config.get('timestamp_folds') or None,
                time_origin=config.get('time_origin') or None, strict_contract=True)
        else:
            values = backends.nci_plots().load_echem_data(str(path),
                conv_thickness=float(config.get('capacity_to_thickness', 3.66)),
                time_column=str(config.get('time_column', 'time/s')),
                report_summary=bool(config.get('report_summary', True)),
                include_cycle=True, include_current=True, include_capacity=True, include_provenance=True,
                zero_current_ma=float(config.get('zero_current_ma', .01)),
                cycle_column=str(config.get('cycle_column', 'cycle number')),
                window_start=config.get('window_start'), window_end=config.get('window_end'),
                thickness_capacity_mode=str(config.get('thickness_capacity_mode', 'current_sign_half_cycle')))
        # Older/custom backends may still return the original six-item tuple.
        times, potential, thickness, cycles, current, capacity = values[:6]
        provenance = values[6] if len(values)>6 else {}
        return SectionOutcome(
            self.id,
            SectionState.COMPLETED,
            f"Loaded {len(times)} electrochemistry points.",
            {
                "echem_times": list(times),
                "echem_potential": np.asanyarray(potential),
                "echem_thickness": np.asanyarray(thickness),
                "echem_cycles": np.asarray(cycles),
                "echem_current": None if current is None else np.asanyarray(current),
                "echem_capacity": np.asarray(capacity),
                "echem_provenance": provenance,
            },
        )


class SynchronizationSection(PipelineSection):
    id = "synchronization"
    title = "Synchronize and correlate"
    requires = (
        "image_times",
        "image_metric_values",
        "echem_times",
        "echem_potential",
    )
    optional_inputs = ("image_metrics_table",)
    produces = ("synchronized_table",)

    def run(self, session, config):
        if config.get('allow_extrapolation', False):
            raise ECContractError('EC_EXTRAPOLATION_FORBIDDEN', 'EC matching cannot extrapolate beyond observed electrochemistry support.')
        values = {'potential': np.asarray(session.artifacts.require('echem_potential'), dtype=float)}
        for artifact, column in (('echem_thickness', 'echem_thickness'), ('echem_cycles', 'cycle'), ('echem_current', 'current_ma')):
            value = session.artifacts.get(artifact)
            if value is not None:
                values[column] = np.asarray(value)
        revised = session.config.get('workflow', {}).get('scientific_policy') == 'v3'
        table = nearest_time_table(session.artifacts.require('image_times'),
            np.asarray(session.artifacts.require('image_metric_values'), dtype=float),
            session.artifacts.require('echem_times'), values,
            tolerance_seconds=config.get('tolerance_seconds', 30),
            direction=str(config.get('direction', 'nearest')), strict_time=revised)
        metrics = session.artifacts.get("image_metrics_table")
        if metrics is not None and "ob_support_policy" in metrics:
            support = metrics.set_index("frame").filter(regex=r"^ob_")
            for name in support:
                table[name] = table["image_index"].map(support[name])
        table.attrs['matching'] = {'method':'nearest point time', 'exposure_averaged':False,
            'tolerance_seconds':float(config.get('tolerance_seconds', 30)), 'allow_extrapolation':False}
        matched = int(table['echem_time'].notna().sum())
        return SectionOutcome(self.id, SectionState.COMPLETED,
            f'Matched {matched}/{len(table)} image measurements with electrochemistry; {len(table)-matched} unmatched.',
            {'synchronized_table':table})
