"""Typed, atomic INI configuration and explicit legacy migration helpers."""
from __future__ import annotations

import ast
import configparser
from copy import deepcopy
import io
import json
import os
from pathlib import Path
import tempfile


class ConfigValues(dict):
    """Tuple-compatible config mapping carrying non-setting policy provenance."""
    def __init__(self, *args, schema_version=3, policy_version='portable-v3', origins=None,
                 migration_required=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.schema_version = schema_version
        self.policy_version = policy_version
        self.origins = dict(origins or {})
        self.migration_required = migration_required


def _decode(value):
    text = str(value).strip()
    lower = text.lower()
    if lower in {'true','yes','on'}: return True
    if lower in {'false','no','off'}: return False
    if lower in {'none','null'}: return None
    if not text: return ''
    try: return json.loads(text)
    except (ValueError,TypeError): pass
    try: return ast.literal_eval(text)
    except (ValueError,SyntaxError): return text


def load_config(path):
    from .catalog import require_valid_config, SCHEMA_VERSION, POLICY_VERSION, SETTINGS
    parser = configparser.ConfigParser()
    from .paths import resolve_local_path
    path = resolve_local_path(path,Path.cwd(),field='configuration file')
    with Path(path).expanduser().open(encoding='utf-8-sig') as handle:
        parser.read_file(handle)
    allowed = {'preset','schema_version','policy_version','sources'}
    unexpected = set(parser['pipeline']) - allowed if parser.has_section('pipeline') else set()
    if unexpected: raise ValueError(f'UNKNOWN_SETTING: pipeline.{sorted(unexpected)[0]}')
    preset = parser.get('pipeline','preset',fallback='operando_nci')
    from .presets import PRESETS
    if preset not in PRESETS: raise ValueError(f'UNKNOWN_PRESET: {preset}')
    schema = parser.getint('pipeline','schema_version',fallback=0)
    if schema not in {0,SCHEMA_VERSION}: raise ValueError(f'UNSUPPORTED_SCHEMA: configuration schema {schema}')
    policy = parser.get('pipeline','policy_version',fallback='legacy-0.4.0')
    if schema and policy != POLICY_VERSION: raise ValueError(f'UNSUPPORTED_POLICY: {policy}')
    origins = json.loads(parser.get('pipeline','sources',fallback='{}'))
    values = ConfigValues(schema_version=schema,policy_version=policy,origins=origins,migration_required=not schema)
    for section in parser.sections():
        if section != 'pipeline':
            values[section] = {}
            for name,value in parser.items(section):
                decoded = _decode(value)
                spec = SETTINGS.get(f'{section}.{name}')
                # Old INIs stored strings without quotes. Use the declared
                # type to retain e.g. profile=2026 and unit=1 during migration.
                if spec and spec.type == 'string' and not isinstance(decoded,str):
                    if decoded is not None or (not schema and spec.default is not None):
                        decoded = value.strip()
                values[section][name] = decoded
    require_valid_config(values)
    values.source_path = str(Path(path).expanduser().resolve())
    for section,options in values.items():
        for key in options: values.origins.setdefault(f'{section}.{key}', 'legacy_config' if not schema else 'user_config')
    return preset, values


def _serialize(preset, values):
    from .catalog import require_valid_config, SCHEMA_VERSION, POLICY_VERSION
    require_valid_config(values)
    from .presets import PRESETS
    if preset not in PRESETS: raise ValueError(f'UNKNOWN_PRESET: {preset}')
    parser = configparser.ConfigParser()
    # A saved legacy config remains visibly legacy until migrate_config is used.
    legacy = getattr(values,'migration_required',False)
    pipeline = {'preset':preset}
    if not legacy:
        pipeline.update(schema_version=str(SCHEMA_VERSION),policy_version=POLICY_VERSION)
    origins = getattr(values,'origins',{})
    if origins: pipeline['sources'] = json.dumps(origins,sort_keys=True).replace('%','%%')
    parser['pipeline'] = pipeline
    for section,options in values.items():
        encoded = {}
        for name,value in options.items():
            if legacy and section == 'workflow' and name == 'scientific_policy':
                continue  # Only explicit migration can adopt the v3 policy marker.
            if isinstance(value,(str,dict,list,tuple)): encoded[name] = json.dumps(value,ensure_ascii=False)
            elif value is None: encoded[name] = 'null'
            else: encoded[name] = str(value)
        parser[section] = {key:value.replace('%','%%') for key,value in encoded.items()}
    output = io.StringIO()
    parser.write(output)
    return output.getvalue().encode('utf-8')


def _atomic_bytes(target, payload):
    """Fsync a sibling temporary then replace; never truncate the old target."""
    target = Path(target)
    target.parent.mkdir(parents=True,exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f'.{target.name}.',suffix='.tmp',dir=target.parent)
    try:
        with os.fdopen(descriptor,'wb') as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        if target.exists(): os.chmod(temporary,target.stat().st_mode & 0o777)
        os.replace(temporary,target)
    finally:
        if os.path.exists(temporary): os.unlink(temporary)
    return target


def backup_config(path):
    """Create a byte-exact, non-overwriting backup beside an existing INI."""
    target = Path(path).expanduser()
    payload = target.read_bytes()
    index = 0
    while True:
        suffix = '.bak' if index == 0 else f'.bak.{index}'
        backup = target.with_name(target.name + suffix)
        try:
            with backup.open('xb') as handle:
                handle.write(payload); handle.flush(); os.fsync(handle.fileno())
            if backup.read_bytes() != payload: raise OSError('Backup verification failed')
            return backup
        except FileExistsError: index += 1
        except Exception:
            backup.unlink(missing_ok=True)
            raise


def save_config(path, preset, values, *, backup=False, portable=False):
    from .paths import resolve_local_path, validate_output_name
    target = Path(resolve_local_path(path,Path.cwd(),field='configuration save destination'))
    validate_output_name(target.name,field='configuration filename')
    if portable:
        from .paths import portable_processing_config
        values=portable_processing_config(values,target)
    payload = _serialize(preset,values)  # validate before any directory write
    if backup and target.exists(): backup_config(target)
    return _atomic_bytes(target,payload)


def initialize_config(path=None, preset='operando_nci', *, values=None, replace=False):
    """Initialize a v3 config, optionally atomically saving with explicit backup."""
    from .catalog import v3_defaults, require_valid_config
    require_valid_config(values or {})
    effective, origins = v3_defaults(preset,values)
    result = ConfigValues(effective,origins=origins)
    if path is not None:
        target = Path(path).expanduser()
        if target.exists() and not replace:
            raise FileExistsError(f'CONFIG_EXISTS: {target}; load/resume it or explicitly replace with backup.')
        save_config(target,preset,result,backup=replace)
    return result


def migration_preview(path):
    """Read and resolve the old preset without silently adopting new choices."""
    from .catalog import effective_settings
    preset,values = load_config(path)
    effective,origins = effective_settings(preset,values)
    issues = []
    if values.migration_required:
        issues.append({'code':'MIGRATION_REQUIRED','message':'Review effective legacy values and supply applicable v3 declarations before migration.'})
    if effective.get('synchronization',{}).get('tolerance_seconds') in (None,''):
        issues.append({'code':'MATCH_TOLERANCE_REQUIRED','setting':'synchronization.tolerance_seconds',
                       'message':'Select a finite positive nearest-time tolerance in seconds.'})
    if values.migration_required and _legacy_capacity_review_required(effective,values):
        issues.append({'code':'CAPACITY_SEMANTICS_REQUIRED','setting':'electrochemistry.capacity_semantics',
            'message':'Legacy electrochemical thickness has no declared capacity semantics.',
            'question':'Use potential/current only (disabled), or declare resetting_counter/signed_cumulative with boundaries, anchor, polarity, deadband and conversion basis before quantitative thickness?'})
    else:
        ec = effective.get('electrochemistry',{})
        if ec.get('thickness_requested',False) or ec.get('capacity_semantics','disabled') not in {'disabled','',None}:
            from .ec_contracts import validate_capacity_policy, ECContractError
            try: validate_capacity_policy(ec,requested=True)
            except ECContractError as exc:
                issues.append({'code':exc.code,'message':str(exc),'question':str(exc)})
    return {'preset':preset,'schema_version':values.schema_version,'policy_version':values.policy_version,
            'migration_required':values.migration_required,'effective_settings':effective,'origins':origins,'issues':issues}


def _legacy_capacity_review_required(effective, original):
    ec = effective.get('electrochemistry',{})
    if not ec.get('path') or ec.get('enabled',True) is False:
        return False
    if 'capacity_semantics' in original.get('electrochemistry',{}):
        return False
    traces = [effective.get(section,{}).get('thickness_traces','both') for section in ('combined_plot','combined_video')]
    return bool(ec.get('capacity_to_thickness') or ec.get('thickness_requested')
                or any(value in {'both','echem','electrochemistry'} for value in traces))


def migrate_config(path, *, decisions=None, output=None):
    """Explicitly accept a reviewed migration and atomically save with backup."""
    from .catalog import require_valid_config
    preview = migration_preview(path)
    values = ConfigValues(deepcopy(preview['effective_settings']),origins=preview['origins'])
    require_valid_config(decisions or {})
    for section,options in (decisions or {}).items():
        values.setdefault(section,{}).update(options)
        for key in options: values.origins[f'{section}.{key}'] = 'migration_user_decision'
    if any(row['code'] == 'CAPACITY_SEMANTICS_REQUIRED' for row in preview['issues']):
        ec = values.setdefault('electrochemistry',{})
        if 'capacity_semantics' not in (decisions or {}).get('electrochemistry',{}):
            raise ValueError('CAPACITY_SEMANTICS_REQUIRED: explicitly choose potential/current only (disabled), or declare quantitative capacity semantics before migration.')
    ec = values.get('electrochemistry',{})
    if ec.get('thickness_requested',False) or ec.get('capacity_semantics','disabled') not in {'disabled','',None}:
        from .ec_contracts import validate_capacity_policy
        validate_capacity_policy(ec,requested=True)
    tolerance = values.get('synchronization',{}).get('tolerance_seconds')
    if not isinstance(tolerance,(int,float)) or isinstance(tolerance,bool) or not (0 < tolerance < float('inf')):
        raise ValueError('MATCH_TOLERANCE_REQUIRED: declare a finite positive matching tolerance before migration.')
    values.setdefault('workflow',{})['scientific_policy'] = 'v3'
    values.origins['workflow.scientific_policy'] = 'migration_policy:portable-v3'
    from .paths import resolve_local_path
    target=Path(resolve_local_path(output or path,Path.cwd(),field='migration destination'))
    original=Path(resolve_local_path(path,Path.cwd(),field='migration source'))
    if target != original:
        if target.parent != original.parent:
            raise ValueError('CONFIG_COPY_SCOPE: save the migrated copy beside the source INI, or explicitly relocate paths before changing its folder.')
        if target.exists():raise FileExistsError(f'CONFIG_EXISTS: migrated-copy target exists: {target}')
    save_config(target,preview['preset'],values,backup=target == original)
    values.source_path=str(target)
    return values


def discover_project_config(path, preset, values, *, existing='error'):
    """Validate a dataset before first save; resume or explicitly replace an INI.

    Returns (preset, config, dataset, saved_path). No save occurs for failed
    discovery or existing='resume'. This public API is also the GUI contract.
    """
    from .catalog import require_valid_config
    from .inspection import discover_for_config
    def checked_dataset(settings):
        dataset = discover_for_config(settings)
        project = settings.get('project',{})
        kinds = project.get('product_kinds','final')
        if isinstance(kinds,str): kinds = [part.strip() for part in kinds.split(',') if part.strip()]
        products = dataset.image_products(variant=project.get('variant') or None,kinds=kinds,include_aggregates=False)
        if not products:
            raise ValueError('No per-frame images match the intended experiment/variant/product selection.')
        if settings.get('workflow',{}).get('role') == 'processing' and len({product.variant for product in products}) > 1:
            raise ValueError('Select exactly one image variant before discovery/save.')
        return dataset
    target = Path(path).expanduser()
    if existing not in {'error','resume','replace'}: raise ValueError('existing must be error, resume or replace')
    if target.exists() and existing == 'resume':
        loaded_preset, loaded = load_config(target)
        from .processing import resolve_processing_paths
        resolved = resolve_processing_paths(loaded,target)
        return loaded_preset, loaded, checked_dataset(resolved), target
    require_valid_config(values)
    dataset = checked_dataset(values)
    if target.exists() and existing != 'replace':
        raise FileExistsError(f'CONFIG_EXISTS: {target}; choose resume/load or explicit replace-with-backup.')
    saved = save_config(target,preset,values,backup=target.exists())
    return preset, values, dataset, saved


def footprint_batch_overrides(config, experiments):
    """Resolve an optional experiment → footprint recipe map once per batch plan."""
    from .batch import discover_batch_experiments
    from .layout import resolve_experiment_name
    from .paths import resolve_local_path

    name = config.get('batch', {}).get('ob_recipe_map')
    if not name:
        return {}
    data_path = config['project']['data_path']
    path = Path(resolve_local_path(name, data_path, field='batch.ob_recipe_map'))
    with path.open(encoding='utf-8') as stream:
        raw = json.load(stream)
    if not isinstance(raw, dict) or not raw:
        raise ValueError('OB_BATCH_MAP_INVALID: expected a nonempty object mapping experiments to recipe filenames.')
    available = discover_batch_experiments(data_path, hide_setup=False, config=config)
    selected = {resolve_experiment_name(key, available) for key in experiments}
    mapping = {}
    for key, filename in raw.items():
        experiment = resolve_experiment_name(key, available)
        if experiment in mapping or not isinstance(filename, str) or not filename.strip():
            raise ValueError(f'OB_BATCH_MAP_INVALID: duplicate experiment or missing filename for {key!r}.')
        mapping[experiment] = {'corrections': {'ob_footprint_recipe':
            resolve_local_path(filename, path.parent, field='OB batch recipe')}}
    missing = sorted(selected - mapping.keys())
    if missing:
        raise ValueError(f'OB_BATCH_MAP_INCOMPLETE: specify a recipe for {", ".join(missing)}.')
    return {key: mapping[key] for key in sorted(selected)}
