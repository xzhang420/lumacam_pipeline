"""Explicit path scopes, portable names and preview-only cross-device relocation."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re


class PathContractError(ValueError):
    def __init__(self,code,message): self.code=code;super().__init__(f'{code}: {message}')


@dataclass(frozen=True)
class PathSpec:
    processing: str
    visualization: str
    kind: str = 'path'
    description: str = ''
    absolute_semantics: str = 'explicit external absolute path; preserved, never silently rebased'


PATH_FIELDS = {
    'project.data_path':PathSpec('config','config',description='Source/proposal root relative to its editable INI.'),
    'project.result_root':PathSpec('reduced','profile',description='Processing output parent; legacy reduced-root convention retained.'),
    'input.path':PathSpec('config','profile',description='Selected processed input relative to visualization settings.ini.'),
    'visualization.output_root':PathSpec('config','profile',description='Parent of named visualization profiles.'),
    'corrections.beamhistory_path':PathSpec('proposal','profile'),
    'corrections.reference_beamhistory_path':PathSpec('proposal','profile'),
    'batch.ob_recipe_map':PathSpec('proposal','profile',description='Optional experiment to OB coverage recipe map.'),
    'corrections.ob_footprint_recipe':PathSpec('proposal','profile',description='OB coverage recipe; nested files resolve against the recipe directory.'),
    'corrections.reference_dir':PathSpec('proposal','profile'),
    'corrections.prepared_reference_path':PathSpec('proposal','profile'),
    'background.background_path':PathSpec('proposal','profile'),
    'images.camera_hot_pixel_mask_path':PathSpec('proposal','profile'),
    'shared_setup.reference_source_path':PathSpec('proposal','profile'),
    'shared_setup.prepared_reference_path':PathSpec('proposal','profile'),
    'shared_setup.prepared_background_path':PathSpec('proposal','profile'),
    'shared_setup.metadata_path':PathSpec('proposal','profile'),
    'electrochemistry.path':PathSpec('proposal','profile'),
    'electrochemistry.file_boundary_overrides':PathSpec('ec-source','ec-source',kind='source-key-map',description='Keys are explicit full source identities or basename selectors; bare names remain selectors.'),
    'tof_cube.path':PathSpec('proposal','profile'),
    'reports.output_root':PathSpec('config','profile'),
    'reports.combined_output':PathSpec('config','profile'),
    'reports.combined_profiles_root':PathSpec('config','profile'),
    'reports.combined_profiles':PathSpec('report-profile-root','report-profile-root',kind='output-names'),
    'layout.images_pattern':PathSpec('source','source',kind='relative-pattern'),
    'layout.metadata_pattern':PathSpec('source','source',kind='relative-pattern'),
    'corrections.reference_final_subfolder':PathSpec('reference','reference',kind='relative-pattern'),
    'individual_image_plots.subfolder':PathSpec('output-category','output-category',kind='output-name'),
    'average.filename':PathSpec('output-images','output-images',kind='output-name'),
}


def path_catalog(): return {key:asdict(value) for key,value in PATH_FIELDS.items()}


def foreign_path(value):
    text=str(value)
    windows=bool(PureWindowsPath(text).drive) or text.startswith('\\\\')
    if os.name != 'nt' and (windows or '\\' in text): return 'Windows'
    if os.name == 'nt' and PurePosixPath(text).is_absolute() and not windows: return 'POSIX'
    return None


def resolve_local_path(value, base, *, field='path'):
    if value in (None,''): return value
    windows=PureWindowsPath(str(value))
    if windows.drive and not windows.is_absolute():
        raise PathContractError('AMBIGUOUS_PATH',f'{field} uses a drive-relative path; supply an explicit absolute Windows path before relocation: {value!r}')
    if re.match(r'^[A-Za-z][A-Za-z0-9+.-]*://',str(value)):
        raise PathContractError('UNSUPPORTED_PATH_SCHEME',f'{field} must be a local filesystem path, not a service URL.')
    dialect=foreign_path(value)
    if dialect: raise PathContractError('FOREIGN_PATH',f'{field} uses a foreign {dialect} path {value!r}. Preview an explicit relocation mapping; no path was reinterpreted.')
    path=Path(value).expanduser()
    return str((path if path.is_absolute() else Path(base)/path).resolve())


def validate_output_name(value, *, field='output name', allow_empty=False):
    name=str(value)
    if not name and allow_empty: return name
    if (not name or name in {'.','..'} or name != name.strip() or name.endswith('.')
            or any(ord(char)<32 or char in '<>:"/\\|?*' for char in name)):
        raise PathContractError('OUTPUT_NAME_INVALID',f'{field} must be a single portable name without separators, reserved characters, leading/trailing spaces or a trailing dot: {name!r}')
    stem=name.split('.')[0].upper()
    if stem in {'CON','PRN','AUX','NUL',*(f'COM{i}' for i in range(1,10)),*(f'LPT{i}' for i in range(1,10))}:
        raise PathContractError('OUTPUT_NAME_RESERVED',f'{field} is a reserved Windows device name: {name!r}; choose a different output name.')
    return name


def validate_config_paths(values):
    """Check dialect/name declarations without resolving or touching disk."""
    for field,spec in PATH_FIELDS.items():
        section,key=field.split('.',1);value=values.get(section,{}).get(key)
        if value in (None,''): continue
        if spec.kind == 'source-key-map':
            for name in value:
                if not isinstance(name,str) or not name.strip():
                    raise PathContractError('FILE_BOUNDARY_INVALID',f'{field} keys must be nonempty source paths or unique basename selectors.')
                if foreign_path(name):raise PathContractError('FOREIGN_PATH',f'{field} source key needs explicit relocation: {name!r}')
            continue  # bare basenames remain source identity selectors
        if spec.kind == 'output-names':
            for name in value: validate_output_name(name,field=field)
        elif spec.kind == 'output-name': validate_output_name(value,field=field)
        elif foreign_path(value):
            raise PathContractError('FOREIGN_PATH',f'{field} requires an explicit relocation mapping for {value!r}.')
        elif spec.kind == 'relative-pattern' and (Path(value).is_absolute() or '..' in Path(value).parts):
            raise PathContractError('RELATIVE_PATH_REQUIRED',f'{field} must stay relative to its {spec.processing} directory; choose the input root explicitly instead of escaping it.')
    for field in ('project.analysis_name','visualization.profile','batch.name','shared_setup.reference_set'):
        section,key=field.split('.',1);value=values.get(section,{}).get(key)
        if value not in (None,''):validate_output_name(value,field=field)
    return values


def resolve_config_paths(values, config_path, *, role='processing'):
    if role not in {'processing','visualization'}: raise ValueError('role must be processing or visualization')
    result=deepcopy(values)
    validate_config_paths(result)
    config_dir=Path(resolve_local_path(config_path,Path.cwd(),field='configuration file')).parent
    source_declared=result.get('project',{}).get('data_path')
    source=resolve_local_path(source_declared or '.',config_dir,field='project.data_path')
    if source_declared:result['project']['data_path']=source
    from .proposal_paths import reduced_root_for_proposal
    bases={'config':config_dir,'profile':config_dir,'proposal':Path(source),'source':Path(source),
           'reduced':reduced_root_for_proposal(source)}
    for field,spec in PATH_FIELDS.items():
        section,key=field.split('.',1);value=result.get(section,{}).get(key)
        if value in (None,'') or spec.kind != 'path' or field == 'project.data_path':continue
        scope=getattr(spec,role)
        result[section][key]=resolve_local_path(value,bases[scope],field=field)
    overrides=result.get('electrochemistry',{}).get('file_boundary_overrides')
    if overrides:
        ec=Path(result.get('electrochemistry',{}).get('path') or config_dir)
        ec_base=ec.parent if ec.is_file() or not ec.exists() and ec.suffix else ec
        resolved = {}
        for name,policy in overrides.items():
            key = resolve_local_path(name,ec_base,field='electrochemistry.file_boundary_overrides') if '/' in name or Path(name).is_absolute() else name
            if key in resolved and resolved[key] != policy:
                raise PathContractError('FILE_BOUNDARY_SOURCE_CONFLICT',f'Conflicting boundary overrides resolve to {key!r}; keep one policy for that source.')
            resolved[key] = policy
        result['electrochemistry']['file_boundary_overrides']=resolved
    return result


def portable_processing_config(values,config_path):
    """Relativize proposal-contained paths in a main INI; preserve externals."""
    result=deepcopy(values)
    source=result.get('project',{}).get('data_path')
    if not source or foreign_path(source):return result
    config_dir=Path(config_path).expanduser().resolve().parent
    root=Path(source).expanduser()
    if not root.is_absolute():return result  # already declared relative
    _portable_ec_boundary_keys(result,config_dir)
    # A main INI saved inside its source/proposal travels with that proposal.
    # Do not turn separately located datasets into implied portable dependencies.
    if not config_dir.is_relative_to(root):return result
    result['project']['data_path']=Path(os.path.relpath(root,config_dir)).as_posix()
    for field,spec in PATH_FIELDS.items():
        if spec.processing not in {'proposal','reduced'} or spec.kind!='path':continue
        section,key=field.split('.',1);raw=result.get(section,{}).get(key)
        if not raw or foreign_path(raw):continue
        path=Path(raw).expanduser()
        if path.is_absolute() and path.is_relative_to(root):
            if spec.processing=='reduced':
                from .proposal_paths import reduced_root_for_proposal
                base=reduced_root_for_proposal(root)
            else:base=root
            result[section][key]=Path(os.path.relpath(path,base)).as_posix()
    return result


def _portable_ec_boundary_keys(values, config_dir):
    ec = values.get('electrochemistry',{})
    overrides = ec.get('file_boundary_overrides') or {}
    if not ec.get('path') or not overrides: return
    root = Path(ec['path']).expanduser()
    if not root.is_absolute(): root = Path(config_dir)/root
    root = root.resolve()
    if root.is_file(): root = root.parent
    portable = {}
    for name,policy in overrides.items():
        path = Path(name).expanduser()
        if path.is_absolute() and path.is_relative_to(root):
            name = path.relative_to(root).as_posix()
            # A root-level identity must remain distinct from a basename selector.
            if '/' not in name: name = './'+name
        if name in portable and portable[name] != policy:
            raise PathContractError('FILE_BOUNDARY_SOURCE_CONFLICT',f'Conflicting boundary overrides select {name!r}; keep one policy for that source.')
        portable[name] = policy
    ec['file_boundary_overrides'] = portable


def portable_visualization_config(values,config_path):
    """Save all profile-scoped dependencies relative to their own INI."""
    result = deepcopy(values)
    config_dir = Path(config_path).expanduser().resolve().parent
    _portable_ec_boundary_keys(result,config_dir)
    for field,spec in PATH_FIELDS.items():
        if spec.kind != 'path' or spec.visualization != 'profile': continue
        section,key=field.split('.',1);value=result.get(section,{}).get(key)
        if not value or foreign_path(value): continue
        path=Path(value).expanduser()
        if not path.is_absolute(): continue
        try: result[section][key]=Path(os.path.relpath(path,config_dir)).as_posix()
        except ValueError: pass  # Different Windows drive remains explicitly absolute.
    return result


def relocation_preview(values, mappings, *, config_path=None, role='processing'):
    """Apply only explicit longest-prefix mappings to a copy; never save/move."""
    if not isinstance(mappings,dict) or any(not key or not isinstance(value,str) for key,value in mappings.items()):
        raise ValueError('Relocation mappings must be a JSON object of nonempty old prefixes to new prefixes.')
    result=deepcopy(values);changes=[]
    def mapped(text,field):
        raw=str(text)
        for old,new in sorted(mappings.items(),key=lambda item:len(item[0]),reverse=True):
            windows=bool(PureWindowsPath(old).drive) or '\\' in old
            lhs=raw.replace('\\','/') if windows else raw
            rhs=old.replace('\\','/').rstrip('/') if windows else old.rstrip('/')
            match=lhs.casefold() if windows else lhs
            prefix=rhs.casefold() if windows else rhs
            if match == prefix or match.startswith(prefix+'/'):
                suffix=lhs[len(rhs):].lstrip('/')
                replacement=str(Path(new).expanduser()/Path(suffix)) if suffix else str(Path(new).expanduser())
                changes.append({'setting':field,'old':raw,'new':replacement,'mapping':old})
                return replacement
        return text
    for field,spec in PATH_FIELDS.items():
        section,key=field.split('.',1);value=result.get(section,{}).get(key)
        if value in (None,''):continue
        if spec.kind == 'path':result[section][key]=mapped(value,field)
        elif spec.kind == 'source-key-map':result[section][key]={mapped(name,field):policy for name,policy in value.items()}
    issues=[]
    try:
        validate_config_paths(result)
        resolved=resolve_config_paths(result,config_path,role=role) if config_path else result
    except ValueError as exc:
        issues.append({'code':getattr(exc,'code','PATH_INVALID'),'message':str(exc)});resolved=None
    return {'read_only':True,'valid':not issues,'changes':changes,'issues':issues,'config':result,'resolved_config':resolved}
