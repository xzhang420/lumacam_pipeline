"""Portable LumaCam entry points, imported lazily for dependency diagnostics."""
from importlib import import_module

__version__ = '0.5.0.dev0'

_EXPORTS = {
    'LayoutError':'layout','discover_dataset':'layout','find_layout_root':'layout','is_layout_root':'layout',
    'list_experiments':'layout','resolve_experiment_name':'layout',
    'Dataset':'models','ImageProduct':'models','RunRecord':'models',
    'PipelineSection':'section','PipelineSession':'section','SectionOutcome':'section','SectionState':'section',
    'PRESETS':'presets','create_session':'presets','preset_config':'presets',
    'DEFAULT_BATCH_SECTIONS':'batch','discover_batch_experiments':'batch','prepare_shared_ob_background':'batch',
    'run_batch':'batch','validate_batch':'batch',
    'ExperimentMetadataRange':'metadata_ranges','ProposalMetadataRange':'metadata_ranges',
    'inspect_metadata_time_ranges':'metadata_ranges','save_metadata_time_ranges_csv':'metadata_ranges',
    'create_processing_session':'processing','inspect_layout':'inspection',
    'open_visualization':'visualization','load_visualization_settings':'visualization',
    'create_report':'reports','derive_background_variant':'processed_variant',
    'initialize_config':'config','migration_preview':'config','migrate_config':'config',
    'preflight_processing':'preflight','preflight_visualization':'preflight',
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    module = _EXPORTS.get(name)
    if module is None: raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
    value = getattr(import_module(f'.{module}',__name__),name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
