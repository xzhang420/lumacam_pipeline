"""Typed public settings and action contracts shared by every entry point.

The registry is deliberately explicit: accepting a key because some Python
consumer ignores it would turn misspelled scientific decisions into defaults.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from copy import deepcopy
from difflib import get_close_matches
import math
from typing import Any, Mapping

SCHEMA_VERSION = 3
POLICY_VERSION = "portable-v3"

# Existing supported settings plus the approved v3 declarations. None means
# optional/unset, never an inferred scientific choice.
_DEFAULTS = {'average': {'collect_in_proposal': False, 'enabled': True, 'filename': None, 'method': 'mean'},
 'background': {'allow_partial': False,
                'background_path': '',
                'clip_negatives': False,
                'enabled': False,
                'n_images': 7,
                'normalization_compatibility': '',
                'prepared_metadata': {},
                'source_mode': 'auto',
                'zero_policy': 'valid'},
 'batch': {'ob_recipe_map': '', 'experiments': [], 'name': '', 'overwrite': False, 'sections': []},
 'combined_plot': {'clean_layout': True,
                   'dpi': 300,
                   'enabled': True,
                   'image_gap_minutes': 5,
                   'image_methods': None,
                   'image_trace_label': None,
                   'marker_tolerance_seconds': 90,
                   'pause_gap_minutes': 5,
                   'potential_ylim': None,
                   'show_current': True,
                   'thickness_layout': 'separate',
                   'thickness_traces': 'both'},
 'combined_video': {'clean_titles': None,
                    'cmap': 'inferno',
                    'colorbar_label': None,
                    'colorbar_ticks': 5,
                    'columns': None,
                    'dpi': 150,
                    'dt_seconds': 60,
                    'enabled': False,
                    'format': None,
                    'fps': 10,
                    'image_gap_minutes': 5,
                    'image_origin': None,
                    'image_tolerance_seconds': None,
                    'limit_to_overlap': False,
                    'pause_gap_minutes': 5,
                    'pixel_size_um': 55,
                    'render_3d': False,
                    'scalebar_label': '5 mm',
                    'scalebar_length_um': 5000,
                    'surface_azim': None,
                    'surface_elev': None,
                    'surface_stride': None,
                    'surface_zlim': None,
                    'thickness_layout': 'overlay',
                    'thickness_traces': 'both',
                    'vmax': None,
                    'vmin': None},
 'corrections': {'allow_partial': False,
                 'ob_footprint_recipe': '',
                 'beam_enabled': None,
                 'beamhistory_path': '',
                 'clip_reference': False,
                 'count_window_attestation': '',
                 'enabled': True,
                 'file_filter': '3to1000',
                 'n_tpx_per_image': 30,
                 'nominal_exposure_seconds': None,
                 'normalization_compatibility': '',
                 'prepared_reference_metadata': {},
                 'prepared_reference_path': None,
                 'quantity_kind': 'unknown',
                 'reference_beam_integral_per_minute': None,
                 'reference_beamhistory_path': '',
                 'reference_bin_x': 2,
                 'reference_bin_y': 2,
                 'reference_clip_percentile': 5.0,
                 'reference_clip_roi': None,
                 'reference_dir': '',
                 'reference_enabled': None,
                 'reference_final_subfolder': 'final',
                 'reference_input_mode': None,
                 'reference_preparation_metadata': {},
                 'reference_thickness_um': None,
                 'scientific_policy': 'v3',
                 'tpx_time': 2,
                 'unit': '',
                 'verbose': True},
 'csv_export': {'include_comparison': True, 'scope': 'full', 'tolerance_seconds': 30},
 'cycle_summary': {'dpi': 160},
 'electrochemistry': {'adding_current_sign': '',
                      'capacity_anchor': '',
                      'capacity_semantics': 'disabled',
                      'capacity_to_thickness': None,
                      'conversion_basis': '',
                      'cycle_column': 'cycle number',
                      'enabled': True,
                      'file_boundary_overrides': {},
                      'file_boundary_policy': '',
                      'path': '',
                      'report_summary': True,
                      'reset_policy': '',
                      'reset_tolerance_mah': None,
                      'segments': [],
                      'thickness_capacity_mode': 'current_sign_half_cycle',
                      'thickness_requested': False,
                      'time_column': 'time/s',
                      'timestamp_folds': {},
                      'timestamp_timezone': '',
                      'unit_mapping': {},
                      'window_end': None,
                      'window_start': None,
                      'zero_current_ma': None},
 'event_detection': {'conversion': 1.0,
                     'enabled': True,
                     'exclude_zero_mean_images': True,
                     'initial_ocv_image_count': None,
                     'match_tolerance_seconds': 90,
                     'method': 'auto',
                     'min_phase_seconds': 30,
                     'n_tpx_per_image': 30,
                     'plating_current_sign': None,
                     'tpx_time': 2,
                     'zero_current_ma': 0.01},
 'gui': {'batch_section_selection': [], 'show_all_sections': False},
 'image_measurements': {'active_threshold': None,
                        'ob_support_policy': 'measured',
                        'calibrated': False,
                        'electrode_area_mm2': None,
                        'electrode_boundary_confirmed': False,
                        'electrode_diameter_mm': None,
                        'enabled': True,
                        'include_imputed': True,
                        'label': None,
                        'mask': None,
                        'methods': None,
                        'primary_method': None,
                        'region': None,
                        'roi': {},
                        'trim_fraction': 0.1,
                        'zero_policy': 'valid'},
 'image_plot': {'clean_layout': True,
                'clean_titles': None,
                'cmap': 'inferno',
                'color_scale': 'global',
                'colorbar_label': None,
                'colorbar_mode': 'shared left',
                'colorbar_ticks': 4,
                'colorbar_unit': '',
                'columns': None,
                'display_roi': None,
                'dpi': 150,
                'enabled': True,
                'figsize': None,
                'format': None,
                'image_origin': None,
                'image_tolerance_seconds': None,
                'indices': None,
                'pixel_size_um': 55,
                'render_3d': False,
                'scalebar_label': '5 mm',
                'scalebar_length_um': 5000,
                'surface_azim': None,
                'surface_elev': None,
                'surface_stride': None,
                'surface_zlabel': None,
                'surface_zlim': None,
                'timestamp_timezone': '',
                'vmax': None,
                'vmin': None},
 'image_video': {'clean_layout': True,
                 'clean_titles': None,
                 'cmap': 'inferno',
                 'color_scale': 'global',
                 'colorbar_label': None,
                 'colorbar_ticks': 5,
                 'columns': None,
                 'display_roi': None,
                 'dpi': 150,
                 'dt_seconds': 60,
                 'enabled': False,
                 'figsize': (6, 6),
                 'format': None,
                 'fps': 10,
                 'image_origin': None,
                 'image_tolerance_seconds': None,
                 'indices': None,
                 'pixel_size_um': 55,
                 'render_3d': False,
                 'scalebar_label': None,
                 'scalebar_length_um': None,
                 'surface_azim': None,
                 'surface_elev': None,
                 'surface_stride': None,
                 'surface_zlabel': None,
                 'surface_zlim': None,
                 'timestamp_timezone': '',
                 'timing_mode': None,
                 'vmax': None,
                 'vmin': None},
 'images': {'allow_partial': False,
            'camera_hot_pixel_enabled': True,
            'camera_hot_pixel_mask_path': '',
            'camera_hot_pixel_mask_sha256': '',
            'crop_roi': None,
            'enabled': True,
            'frames_per_merge': 1,
            'include_imputed': True,
            'merge_method': 'mean',
            'pixel_size_um': None,
            'quantity_kind': 'unknown',
            'skip_unreadable': True,
            'spatial_pixel_merge': 1,
            'tpx_time': 2,
            'unit': '',
            'white_spot_enabled': False,
            'white_spot_method': 'mad',
            'white_spot_size': 3,
            'white_spot_threshold': 8.0,
            'zero_policy': 'valid'},
 'individual_image_plots': {'clean_layout': True,
                            'clean_titles': None,
                            'cmap': 'inferno',
                            'color_scale': 'global',
                            'colorbar_label': None,
                            'colorbar_mode': 'shared right',
                            'colorbar_ticks': 4,
                            'colorbar_unit': '',
                            'columns': None,
                            'display_roi': None,
                            'dpi': 300,
                            'enabled': False,
                            'figsize': None,
                            'format': None,
                            'image_origin': None,
                            'image_tolerance_seconds': None,
                            'indices': '',
                            'pixel_size_um': 55,
                            'render_3d': False,
                            'scalebar_label': '5 mm',
                            'scalebar_length_um': 5000,
                            'subfolder': 'individual_images',
                            'surface_azim': None,
                            'surface_elev': None,
                            'surface_stride': None,
                            'surface_zlabel': None,
                            'surface_zlim': None,
                            'timestamp_timezone': '',
                            'vmax': None,
                            'vmin': None},
 'inhomogeneity': {'active_threshold': None,
                   'dpi': 150,
                   'gap_minutes': 5,
                   'include_imputed': True,
                   'centre_radius_fraction': 0.5,
                   'edge_start_fraction': 0.8,
                   'inner_fraction': None,
                   'min_mean_signal': None,
                   'noise_floor': None,
                   'outer_fraction': None,
                   'radial_bins': 12,
                   'zero_policy': 'valid'},
 'input': {'cube': False,
           'fits_hdu': '',
           'interval_seconds': None,
           'path': '',
           'pattern': '',
           'pixel_size_um': None,
           'quantity_kind': 'unknown',
           'start_time': '',
           'timestamp_folds': {},
           'timestamp_timezone': '',
           'unit': ''},
 'layout': {'images_pattern': '', 'metadata_pattern': '', 'run_regex': ''},
 'nci_event_outputs': {'clean_titles': None,
                       'cmap': 'inferno',
                       'colorbar_mode': 'shared left',
                       'colorbar_ticks': 4,
                       'columns': None,
                       'enabled': True,
                       'format': None,
                       'image_origin': None,
                       'image_tolerance_seconds': None,
                       'pixel_size_um': 55,
                       'plot_thickness': True,
                       'render_3d': False,
                       'scalebar_label': '5 mm',
                       'scalebar_length_um': 5000,
                       'surface_azim': None,
                       'surface_elev': None,
                       'surface_stride': None,
                       'surface_zlim': None,
                       'thickness_layout': 'separate',
                       'thickness_traces': 'both',
                       'vmax': None,
                       'vmin': None},
 'nci_plating_metrics': {'enabled': False,
                         'pixel_size_um': 55,
                         'roi': {},
                         'threshold': None,
                         'threshold_fraction': 0.05},
 'photon_hyperspectral': {'enabled': False, 'photon_max': 100, 'photon_min': 2, 'rgb_bands': None},
 'project': {'analysis_name': '',
             'data_path': '',
             'experiment': '',
             'include_aggregates': False,
             'input_mapping': None,
             'product_kinds': 'final',
             'result_root': '',
             'variant': '3to1000'},
 'quality': {'baseline_indices': [],
             'baseline_is_independent': False,
             'centre_estimation': {},
             'dpi': 140,
             'include_imputed': None,
             'zero_policy': None},
 'reports': {'enabled': True,
             'movies': False,
             'notes': [],
             'output_root': '',
             'proposal_summary': True,
             'proposal_title': '',
             'style': 'concise',
             'title': ''},
 'section': {'enabled': True},
 'selection': {'enabled': True, 'indices': '', 'representative_count': 4, 'use_detected_events': True},
 'shared_setup': {'background_experiment': '',
                  'background_n_images': 7,
                  'background_source_tiff_count': 0,
                  'background_tiff_count': 0,
                  'count_window_attestation': '',
                  'metadata_path': '',
                  'normalization_compatibility': '',
                  'ob_experiment': '',
                  'prepare_background': False,
                  'prepared_background_path': '',
                  'prepared_reference_path': '',
                  'reference_set': '',
                  'reference_source_path': '',
                  'reference_tiff_count': 0},
 'synchronization': {'allow_extrapolation': False,
                     'direction': 'nearest',
                     'enabled': True,
                     'tolerance_seconds': 30},
 'time_window': {'apply_figures': True,
                 'apply_panels': True,
                 'apply_videos': True,
                 'enabled': None,
                 'end': None,
                 'mode': None,
                 'start': None},
 'timing': {'acquisition_folds': {},
            'acquisition_timezone': '',
            'beam_folds': {},
            'beam_gap_policy': 'strict',
            'beam_gap_hold_seconds': None,
            'beam_max_interval_seconds': None,
            'beam_timezone': '',
            'count_window_attestation': ''},
 'tof_cube': {'axis_label': 'tof',
              'axis_order': 'CYX',
              'axis_start': 0,
              'axis_step': 1,
              'axis_values': None,
              'bands': (),
              'enabled': False,
              'npz_key': 'cube',
              'path': ''},
 'visualization': {'beam_disruption_annotation_seconds': None, 'dataset_id': '', 'export_layout': 'versioned', 'output_root': '', 'profile': 'overview'},
 'workflow': {'role': '', 'scientific_policy': 'v3'}}

# Shared appearance is supported per output, never implicitly copied by the GUI.
for _section in ('image_plot','individual_image_plots','image_video','combined_video','nci_event_outputs'):
    for _key,_value in {'dpi':150,'cmap':'inferno','scalebar_length_um':0,'scalebar_label':'','pixel_size_um':None}.items():
        _DEFAULTS[_section].setdefault(_key,_value)
_DEFAULTS['reports'].update(combined_profiles=[],combined_output='..',combined_profiles_root='.')
_DEFAULTS['corrections']['input_already_beam_ob_corrected'] = False
_DEFAULTS['electrochemistry']['gap_before_indices'] = []
_DEFAULTS['batch'].update(recipe_hash='',updated_at='')
_DEFAULTS['images'].update(merge_timestamp_policy='index',exposure_weights=[],timestamp_timezone='',timestamp_folds={})
for _section in ('quality','inhomogeneity','cycle_summary','csv_export','time_window','image_measurements'):
    _DEFAULTS[_section].setdefault('enabled', True)

_BOOL_KEYS = set('beam_enabled reference_enabled input_already_beam_ob_corrected enabled include_aggregates clip_negatives calibrated collect_in_proposal prepare_background overwrite show_all_sections use_detected_events white_spot_enabled render_3d allow_extrapolation limit_to_overlap clean_titles include_comparison include_imputed electrode_boundary_confirmed baseline_is_independent apply_figures apply_panels apply_videos clip_reference verbose skip_unreadable allow_partial thickness_requested cube recompute use_exposure_windows exclude_zero_mean_images'.split())
_INT_KEYS = set('frames_per_merge spatial_pixel_merge n_images n_tpx_per_image reference_bin_x reference_bin_y white_spot_size representative_count dpi columns surface_stride photon_min photon_max radial_bins initial_ocv_image_count colorbar_ticks background_n_images reference_tiff_count background_tiff_count background_source_tiff_count'.split())
_NUMBER_KEYS = set('beam_gap_hold_seconds beam_disruption_annotation_seconds pixel_size_um scalebar_length_um reference_thickness_um tpx_time fps dt_seconds tolerance_seconds image_tolerance_seconds surface_elev surface_azim vmin vmax active_threshold min_mean_signal noise_floor trim_fraction electrode_area_mm2 electrode_diameter_mm threshold threshold_fraction white_spot_threshold reference_beam_integral_per_minute reference_clip_percentile capacity_to_thickness zero_current_ma reset_tolerance_mah nominal_exposure_seconds beam_max_interval_seconds interval_seconds gap_minutes match_tolerance_seconds min_phase_seconds inner_fraction outer_fraction centre_radius_fraction edge_start_fraction conversion'.split())
_LIST_KEYS = set('segments bands axis_values rgb_bands figsize surface_zlim image_methods baseline_indices notes'.split())
_DICT_KEYS = set('roi crop_roi input_mapping unit_mapping file_boundary_overrides timestamp_folds acquisition_folds beam_folds centre_estimation reference_preparation_metadata prepared_reference_metadata prepared_metadata'.split())
_MIXED_KEYS = set('plating_current_sign indices methods experiments sections batch_section_selection product_kinds start end mask reference_clip_roi'.split())
_USER_KEYS = set('fits_hdu acquisition_timezone beam_timezone timestamp_timezone beam_max_interval_seconds count_window_attestation reference_dir prepared_reference_path background_path ob_experiment background_experiment normalization_compatibility capacity_semantics file_boundary_policy file_boundary_overrides reset_policy reset_tolerance_mah segments capacity_anchor adding_current_sign zero_current_ma capacity_to_thickness conversion_basis electrode_area_mm2 active_threshold nominal_exposure_seconds allow_partial pixel_size_um reference_thickness_um'.split())
_USER_KEYS.update({'ob_footprint_recipe','ob_support_policy','camera_hot_pixel_mask_path','camera_hot_pixel_mask_sha256'})
_METADATA_KEYS = {'dataset_id','recipe_hash','updated_at','calibrated','reference_tiff_count','background_tiff_count','background_source_tiff_count','metadata_path','reference_source_path'}
_SUGGEST_KEYS = {'images_pattern','metadata_pattern','run_regex','roi','electrode_diameter_mm'}
_PREREQUISITES = {
    'image_measurements.electrode_area_mm2': ('calibrated micrometre image quantity','known pixel size'),
    'image_measurements.active_threshold': ('declared image units',),
    'timing.beam_max_interval_seconds': ('beam intensity correction requested',),
    'timing.count_window_attestation': ('legacy count-window identity without trusted TIFF binding',),
    'electrochemistry.capacity_anchor': ('quantitative EC thickness requested',),
    'electrochemistry.conversion_basis': ('quantitative EC thickness requested',),
    'corrections.reference_thickness_um': ('explicit calibrated_thickness quantity declaration',),
}
_ENUMS = {
 ('workflow','role'): ('','processing','visualization'),
 ('timing','beam_gap_policy'): ('strict','bounded_hold','legacy_hold'),
 ('images','merge_method'): ('mean','median','sum'),
 ('images','merge_timestamp_policy'): ('index','legacy_middle','exposure_centroid'),
 ('average','method'): ('mean','median','sum'),
 ('visualization','export_layout'): ('flat','versioned'),
 ('electrochemistry','capacity_semantics'): ('disabled','resetting_counter','signed_cumulative'),
 ('electrochemistry','file_boundary_policy'): ('','continuation','restart'),
 ('electrochemistry','reset_policy'): ('','declared_segments','legacy_restart_on_decrease'),
 ('electrochemistry','capacity_anchor'): ('','zero_at_first','include_initial'),
 ('electrochemistry','adding_current_sign'): ('','negative','positive'),
 ('synchronization','direction'): ('nearest',),
 ('image_measurements','ob_support_policy'): ('measured','include_exploratory'),
 ('image_measurements','zero_policy'): ('valid','legacy_zero_invalid'),
 ('images','zero_policy'): ('valid','legacy_zero_invalid'),
 ('background','zero_policy'): ('valid','legacy_zero_invalid'),
 ('inhomogeneity','zero_policy'): ('valid','legacy_zero_invalid'),
 ('quality','zero_policy'): ('valid','legacy_zero_invalid'),
}

@dataclass(frozen=True)
class SettingSpec:
    section: str
    name: str
    type: str
    unit: str
    default: Any
    prerequisites: tuple[str, ...] = ()
    inference_class: str = 'non-scientific-default'
    source: str = 'builtin_policy:portable-v3'
    validation: str = 'typed; optional unset values are validated when required by the action'
    choices: tuple[str, ...] = ()

@dataclass(frozen=True)
class ActionSpec:
    name: str
    role: str
    prerequisites: tuple[str, ...]
    products: tuple[str, ...]
    error_codes: tuple[str, ...] = ('UNKNOWN_ACTION','UNKNOWN_SETTING','INVALID_TYPE','INPUT_REQUIRED','INPUT_UNREADABLE','PREREQUISITE_REQUIRED')


def _type_for(key, default):
    if key == 'mask': return 'array'
    if key == 'fits_hdu': return 'string|integer'
    if key in _BOOL_KEYS or isinstance(default, bool): return 'boolean'
    if key in _INT_KEYS: return 'integer'
    if key in _MIXED_KEYS: return 'string|array|number|object'
    if key in _NUMBER_KEYS or isinstance(default, (float,int)): return 'number'
    if key in _DICT_KEYS or isinstance(default, dict): return 'object'
    if key in _MIXED_KEYS: return 'string|array|number|object'
    if key in _LIST_KEYS or isinstance(default, (list,tuple)): return 'array'
    return 'string'


def _unit(key):
    if key.endswith('_seconds') or key == 'tpx_time': return 's'
    if key.endswith('_um'): return 'um'
    if key.endswith('_mm2'): return 'mm2'
    if key.endswith('_mm'): return 'mm'
    if key.endswith('_ma'): return 'mA'
    if key.endswith('_mah'): return 'mAh'
    if key == 'capacity_to_thickness': return 'um/mAh'
    if key == 'fps': return 'frame/s'
    if key in {'surface_elev','surface_azim'}: return 'degree'
    if key in {'active_threshold','min_mean_signal','noise_floor','vmin','vmax'}: return 'input image unit'
    if key in {'centre_radius_fraction','edge_start_fraction','inner_fraction','outer_fraction','trim_fraction'}:return 'dimensionless'
    return 'dimensionless' if key in _BOOL_KEYS or key in _INT_KEYS else 'not applicable'

SETTINGS = {
    f'{section}.{key}': SettingSpec(section, key, _type_for(key, value), _unit(key), deepcopy(value),
        prerequisites=_PREREQUISITES.get(f'{section}.{key}',()),
        inference_class=('metadata-derived' if key in _METADATA_KEYS else 'user-required' if key in _USER_KEYS
                         else 'suggest-only' if key in _SUGGEST_KEYS else 'non-scientific-default'),
        choices=_ENUMS.get((section,key), ()))
    for section, values in _DEFAULTS.items() for key, value in values.items()
}

PARAMETER_ALIASES={'inhomogeneity.inner_fraction':'inhomogeneity.centre_radius_fraction',
    'inhomogeneity.outer_fraction':'inhomogeneity.edge_start_fraction',
    'inhomogeneity.noise_floor':'inhomogeneity.min_mean_signal'}
for _alias,_canonical in PARAMETER_ALIASES.items():
    SETTINGS[_alias]=SettingSpec(**{**asdict(SETTINGS[_alias]),
        'validation':'Compatibility alias of '+_canonical+'; conflicting spellings are rejected.'})
for _name in ('quality.include_imputed','quality.zero_policy'):
    SETTINGS[_name]=SettingSpec(**{**asdict(SETTINGS[_name]),'validation':'Unset inherits the corresponding image_measurements policy; an explicit value overrides it.'})
SETTINGS['image_measurements.mask']=SettingSpec(**{**asdict(SETTINGS['image_measurements.mask']),
    'validation':'2D boolean inclusion array in image row/column coordinates; true includes, false geometrically excludes; shape must match input.'})

# The scientific defaults were explicitly approved with this policy version.
for _name in ('images.camera_hot_pixel_enabled','background.clip_negatives','synchronization.tolerance_seconds','image_measurements.include_imputed','images.zero_policy'):
    _old = SETTINGS[_name]
    SETTINGS[_name] = SettingSpec(**{**asdict(_old), 'source':'approved_scientific_policy:portable-v3'})


def action_catalog(role=None):
    # Lazy imports avoid a dependency cycle with PipelineSession.
    from .sections import default_sections
    from .processing import PROCESSING_SECTIONS
    actions = {}
    for section in default_sections():
        stage = 'processing' if section.id in PROCESSING_SECTIONS else 'visualization'
        actions[section.id] = ActionSpec(section.id, stage, tuple(section.requires), tuple(section.produces))
    # Visualization replaces several legacy actions with portable equivalents.
    from .visualization import (FrameFigureSection, FrameIndividualSection, FrameVideoSection,
        SpatialMeasurementsSection, ImageQualitySection, InhomogeneitySection,
        TimeWindowSection, CsvExportSection, CycleSummarySection)
    for cls in (FrameFigureSection, FrameIndividualSection, FrameVideoSection, SpatialMeasurementsSection,
                ImageQualitySection, InhomogeneitySection, TimeWindowSection, CsvExportSection, CycleSummarySection):
        section = cls()
        actions[section.id] = ActionSpec(section.id, 'visualization', tuple(section.requires), tuple(section.produces))
    codes = {
        'corrections': ('REFERENCE_REQUIRED','BEAM_INPUT_REQUIRED','BEAM_INTERVAL_REQUIRED','TIMEZONE_REQUIRED',
                        'DST_AMBIGUOUS','COUNT_WINDOW_IDENTITY_REQUIRED','EXPOSURE_TARGET_MISMATCH',
                        'PREPARED_NORMALIZATION_REQUIRED','REFERENCE_BEAM_BASIS_CONFLICT'),
        'background': ('BACKGROUND_REQUIRED','PREPARED_NORMALIZATION_REQUIRED','EXPOSURE_TARGET_MISMATCH'),
        'images': ('QUANTITY_REDUCER_INCOMPATIBLE','INPUT_UNREADABLE','INCOMPLETE_SOURCE_INVENTORY'),
        'electrochemistry': ('EC_TIME_ORIGIN_REQUIRED','TIMEZONE_REQUIRED','CAPACITY_SEMANTICS_REQUIRED',
                            'EC_UNIT_MAPPING_REQUIRED','COUNTER_POLARITY_CONFLICT'),
        'image_measurements': ('ACTIVE_THRESHOLD_REQUIRED','ELECTRODE_AREA_REQUIRED','CALIBRATION_REQUIRED'),
        'synchronization': ('MATCH_TOLERANCE_REQUIRED','EXTRAPOLATION_UNSUPPORTED'),
    }
    result = {}
    for name,spec in actions.items():
        allowed_roles = ['processing','visualization'] if name == 'tof_cube' else [spec.role]
        if role is not None and role not in allowed_roles: continue
        row = asdict(spec)
        row['allowed_workflow_roles'] = allowed_roles
        row['error_codes'] = list(dict.fromkeys((*spec.error_codes,*codes.get(name,()))))
        result[name] = row
    return result


def setting_catalog():
    actions = action_catalog()
    from .paths import path_catalog
    paths = path_catalog()
    return {name: {**asdict(spec),
                   'allowed_workflow_roles': actions.get(spec.section,{}).get('allowed_workflow_roles',['processing','visualization']),
                   'products': actions.get(spec.section,{}).get('products',[]),
                   'path_semantics':paths.get(name),**({'alias_of':PARAMETER_ALIASES[name]} if name in PARAMETER_ALIASES else {})}
            for name,spec in SETTINGS.items() if not name.startswith('images.white_spot_')}


def issue(code, message, *, setting=None, action=None, question=None):
    row = {'code':code, 'message':message, 'severity':'error'}
    if setting: row['setting'] = setting
    if action: row['action'] = action
    if question: row['question'] = question
    return row


def pattern_options(options):
    """Resolve documented spellings of existing pattern parameters; no guessing."""
    resolved=dict(options or {})
    for canonical,alias,default in (('centre_radius_fraction','inner_fraction',.5),
        ('edge_start_fraction','outer_fraction',.8),('min_mean_signal','noise_floor',None)):
        primary=resolved.get(canonical);secondary=resolved.get(alias)
        present=lambda value:value is not None and value!=''
        if present(primary) and present(secondary) and primary!=secondary:
            raise ValueError(f'PARAMETER_ALIAS_CONFLICT: inhomogeneity.{canonical} and {alias} name the same parameter; declare one value.')
        resolved[canonical]=primary if present(primary) else secondary if present(secondary) else default
    inner,outer=resolved['centre_radius_fraction'],resolved['edge_start_fraction']
    if any(not isinstance(value,(int,float)) or isinstance(value,bool) or not math.isfinite(value) for value in (inner,outer)) or not 0<inner<outer<1:
        raise ValueError('PATTERN_GEOMETRY_INVALID: require 0 < centre_radius_fraction < edge_start_fraction < 1.')
    for key in ('active_threshold','min_mean_signal'):
        value=resolved.get(key)
        if value not in (None,'') and (not isinstance(value,(int,float)) or isinstance(value,bool) or not math.isfinite(value) or value<0):
            raise ValueError(f'PATTERN_FLOOR_INVALID: inhomogeneity.{key} must be finite and nonnegative.')
    return resolved


def validate_config(values, *, actions=None, role=None):
    """Validate structure and declarations without touching the filesystem."""
    issues = []
    if not isinstance(values, Mapping): return [issue('INVALID_TYPE','Configuration must be a mapping of sections.')]
    for section, options in values.items():
        if section not in _DEFAULTS:
            issues.append(issue('UNKNOWN_SECTION', f'Unknown configuration section {section!r}.'))
            continue
        if not isinstance(options, Mapping):
            issues.append(issue('INVALID_TYPE', f'{section} must be a mapping.'))
            continue
        for key, value in options.items():
            name = f'{section}.{key}'
            spec = SETTINGS.get(name)
            if spec is None:
                guesses = get_close_matches(name, SETTINGS, n=1)
                hint = f' Did you mean {guesses[0]}?' if guesses else ' Consult the settings catalog.'
                issues.append(issue('UNKNOWN_SETTING', f'Unknown setting {name}.{hint}', setting=name))
                continue
            if value is None and (key in {'reference_enabled','beam_enabled'} or (section=='quality' and key=='include_imputed')): continue
            if value is None or isinstance(value,str) and value == '':
                # Blank is a legacy representation of an optional value, except
                # boolean blanks which are never a declaration of false.
                if spec.type == 'boolean':
                    issues.append(issue('INVALID_BOOLEAN', f'{name} must be true or false.', setting=name))
                continue
            valid = True
            if spec.type == 'boolean': valid = isinstance(value, bool)
            elif spec.type == 'integer': valid = isinstance(value, int) and not isinstance(value, bool)
            elif spec.type == 'number': valid = isinstance(value, (int,float)) and not isinstance(value, bool) and math.isfinite(value)
            elif spec.type == 'string': valid = isinstance(value, str)
            elif spec.type == 'string|integer': valid = isinstance(value,str) or isinstance(value,int) and not isinstance(value,bool)
            elif spec.type == 'array': valid = isinstance(value,(list,tuple))
            elif spec.type == 'object': valid = isinstance(value,Mapping)
            if not valid:
                issues.append(issue('INVALID_BOOLEAN' if spec.type == 'boolean' else 'INVALID_TYPE',
                    f'{name} must have type {spec.type}; received {value!r}.', setting=name))
            elif spec.choices and value not in spec.choices:
                issues.append(issue('INVALID_CHOICE', f'{name} must be one of {list(spec.choices)}.', setting=name))
            elif key in {'frames_per_merge','spatial_pixel_merge','n_tpx_per_image',
                         'reference_bin_x','reference_bin_y','dpi','surface_stride','tpx_time','fps',
                         'interval_seconds','reference_thickness_um','pixel_size_um'} and value <= 0:
                issues.append(issue('INVALID_RANGE',f'{name} must be positive.',setting=name))
            elif key == 'beam_disruption_annotation_seconds' and value < 0:
                issues.append(issue('INVALID_RANGE',f'{name} must be nonnegative.',setting=name))
            elif key == 'trim_fraction' and not 0 <= value < .5:
                issues.append(issue('INVALID_RANGE',f'{name} must be in [0, 0.5).',setting=name))
            elif section == 'background' and key == 'n_images' and value <= 0:
                # A prepared shared TIFF uses every pixel of that one image;
                # its old count control is inactive. Legacy shared-stack zero
                # also meant all selected frames. First-N selection is the
                # operation that requires a strictly positive count.
                mode = options.get('source_mode','auto') or 'auto'
                first_frames = mode == 'first_frames' or (mode == 'auto' and not options.get('background_path'))
                if first_frames:
                    issues.append(issue('INVALID_RANGE',f'{name} must be positive for first_frames.',setting=name))
            if key=='mask' and value is not None:
                if not isinstance(value,(list,tuple)) or not value or any(not isinstance(row,(list,tuple)) for row in value) or not value[0] or any(len(row)!=len(value[0]) or any(not isinstance(item,bool) for item in row) for row in value):
                    issues.append(issue('MEASUREMENT_MASK_INVALID','image_measurements.mask must be a rectangular 2D array of booleans; true includes a pixel, false geometrically excludes it.',setting=name))
        if section=='inhomogeneity':
            try:pattern_options(options)
            except ValueError as exc:issues.append(issue(str(exc).split(':',1)[0],str(exc),setting='inhomogeneity'))
    images = values.get('images', {})
    mask_path = images.get('camera_hot_pixel_mask_path')
    mask_digest = images.get('camera_hot_pixel_mask_sha256')
    if bool(mask_path) != bool(mask_digest):
        issues.append(issue('CAMERA_MASK_APPROVAL_REQUIRED', 'Camera masking requires both the explicitly approved mask path and its SHA-256.', setting='images.camera_hot_pixel_mask_path'))
    if mask_digest and (not isinstance(mask_digest, str) or len(mask_digest) != 64 or any(char not in '0123456789abcdef' for char in mask_digest)):
        issues.append(issue('CAMERA_MASK_APPROVAL_REQUIRED', 'The approved camera mask SHA-256 must contain 64 lowercase hexadecimal characters.', setting='images.camera_hot_pixel_mask_sha256'))
    if mask_path and images.get('camera_hot_pixel_enabled', True):
        workflow = values.get('workflow', {})
        if ((role is not None and role != 'processing')
                or ('role' in workflow and workflow['role'] != 'processing')
                or ('scientific_policy' in workflow and workflow['scientific_policy'] != 'v3')):
            issues.append(issue('CAMERA_MASK_STAGE_INVALID', 'Camera masking is available only in native-grid v3 processing.'))
        if 'project' in values and not str(values['project'].get('analysis_name') or '').strip():
            issues.append(issue('CAMERA_MASK_ALTERNATIVE_REQUIRED', 'An approved camera mask requires a named processing alternative.', setting='project.analysis_name'))
    if actions is not None:
        known = action_catalog()
        for action in actions:
            if action not in known:
                issues.append(issue('UNKNOWN_ACTION',f'Unknown action {action!r}; consult the action catalog.', action=action))
            elif role == 'processing' and role not in known[action]['allowed_workflow_roles']:
                issues.append(issue('WORKFLOW_ROLE_MISMATCH',f'{action} belongs to analysis/visualization.',action=action))
            elif role == 'visualization' and role not in known[action]['allowed_workflow_roles']:
                issues.append(issue('WORKFLOW_ROLE_MISMATCH',f'{action} belongs to processing.',action=action))
    return issues


def require_valid_config(values, *, actions=None, role=None):
    issues = validate_config(values, actions=actions, role=role)
    if issues:
        raise ValueError('; '.join(f"{row['code']}: {row['message']}" for row in issues))
    return values


def effective_settings(preset, values):
    """Merge only versioned defaults; keep every effective value's origin."""
    from .presets import preset_config
    effective = preset_config(preset)
    legacy = getattr(values, 'migration_required', False)
    origins = {f'{s}.{k}': 'legacy_default' if legacy else SETTINGS.get(f'{s}.{k}', SettingSpec(s,k,'string','',None)).source
               for s, opts in effective.items() for k in opts}
    if legacy:
        effective['background']['clip_negatives'] = True
        # Blank legacy matching is unresolved, not a new 30-second decision.
        effective['synchronization']['tolerance_seconds'] = ''
    for section, options in values.items():
        effective.setdefault(section, {}).update(deepcopy(options))
        for key in options:
            origins[f'{section}.{key}'] = getattr(values, 'origins', {}).get(f'{section}.{key}', 'legacy_config' if legacy else 'user_config')
    return effective, origins

# These declarations supplement the capacity schema; they are required only
# for the corresponding origin/anchor contract, never guessed from filenames.
for _key in ('earlier_origin','time_origin'):
    _DEFAULTS['electrochemistry'][_key] = ''
    SETTINGS['electrochemistry.'+_key] = SettingSpec('electrochemistry',_key,'string','ISO datetime','',
        inference_class='user-required')


def v3_defaults(preset='operando_nci', values=None):
    """New-policy defaults for revised entry points; legacy APIs stay compatible."""
    effective,origins = effective_settings(preset, values or {})
    if not getattr(values, 'migration_required', False):
        for section,keys in {
            'background': ('clip_negatives',),
            'corrections': ('reference_thickness_um',),
            'synchronization': ('tolerance_seconds','allow_extrapolation'),
            'electrochemistry': ('capacity_to_thickness','capacity_semantics','thickness_requested',
                'file_boundary_policy','file_boundary_overrides','reset_policy','reset_tolerance_mah',
                'segments','capacity_anchor','adding_current_sign','zero_current_ma','conversion_basis',
                'unit_mapping','timestamp_timezone','timestamp_folds','earlier_origin','time_origin'),
            'timing': tuple(_DEFAULTS['timing']),
            'images': ('allow_partial','zero_policy','include_imputed','camera_hot_pixel_enabled'),
            'image_measurements': ('include_imputed','zero_policy'),
        }.items():
            for key in keys:
                if (section == 'timing' and key == 'beam_gap_hold_seconds'
                        and effective.get('timing',{}).get('beam_gap_policy','strict') != 'bounded_hold'):
                    continue
                if key not in (values or {}).get(section,{}):
                    effective.setdefault(section,{})[key] = deepcopy(_DEFAULTS[section][key])
                    origins[f'{section}.{key}'] = SETTINGS[f'{section}.{key}'].source
    if getattr(values,'migration_required',False):
        effective.setdefault('workflow',{}).pop('scientific_policy',None)
    else:
        effective.setdefault('workflow',{})['scientific_policy'] = 'v3'
    return effective, origins
