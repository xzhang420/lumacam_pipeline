"""Immutable, action-scoped evidence for saved numerical and visual products.

IDs bind profile/dataset, artifact bytes, relevant settings, input identities and
producer code. Dependencies follow actions; an unrelated export is not a global
generation counter. Reading this graph never executes a pipeline action.
"""
from copy import deepcopy
import hashlib
import importlib
import inspect
import json
import os
from pathlib import Path

from .handover import file_digest,dependency_path


SCHEMA_VERSION = 2
_COMMON = {"input"}
_SETTINGS = {
    "image_measurements": {"input", "image_measurements"},
    "quality": {"input", "image_measurements", "quality"},
    "inhomogeneity": {"input", "image_measurements", "inhomogeneity", "quality"},
    "electrochemistry": {"electrochemistry"},
    "synchronization": {"input", "image_measurements", "electrochemistry", "synchronization"},
    "event_detection": {"electrochemistry", "event_detection"},
    "selection": {"selection", "event_detection"},
    "image_plot": {"input", "image_plot", "selection", "image_measurements", "time_window"},
    "individual_image_plots": {"input", "individual_image_plots", "time_window"},
    "combined_plot": {"input", "combined_plot", "selection", "image_measurements", "electrochemistry", "synchronization", "time_window"},
    "image_video": {"input", "image_video", "time_window"},
    "combined_video": {"input", "combined_video", "image_measurements", "electrochemistry", "synchronization", "time_window"},
    "nci_event_outputs": {"input", "nci_event_outputs", "image_plot", "combined_plot", "selection", "image_measurements", "electrochemistry", "event_detection", "time_window"},
    "cycle_summary": {"input", "cycle_summary", "image_measurements", "inhomogeneity", "electrochemistry", "event_detection"},
    "csv_export": {"input", "csv_export", "image_measurements", "electrochemistry", "synchronization", "time_window"},
    "tof_cube": {"input", "tof_cube"},
    "nci_plating_metrics": {"input", "nci_plating_metrics"},
    "time_window": {"input", "time_window"},
}
_EC_ACTIONS = {"electrochemistry", "synchronization", "event_detection", "combined_plot", "combined_video", "cycle_summary", "nci_event_outputs", "csv_export"}
_OB_POLICY_ACTIONS = {"image_plot", "individual_image_plots", "image_video", "combined_video",
                      "nci_event_outputs", "nci_plating_metrics"}
_MODULES = {
    "image_measurements": ["measurements", "reducers"], "inhomogeneity": ["inhomogeneity", "reducers"],
    "quality": ["quality", "reducers"], "electrochemistry": ["ec_contracts", "sections.electrochemistry"],
    "synchronization": ["sections.electrochemistry", "ec_contracts"], "event_detection": ["sections.events", "ec_contracts"],
    "cycle_summary": ["cycles"], "csv_export": ["csv_export"], "tof_cube": ["sections.tof"],
    "nci_plating_metrics": ["measurements", "reducers", "legacy_backend.operando_plots"],
}


def digest_value(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


def _value_identity(value):
    import numpy as np
    if isinstance(value,np.ndarray):
        return {"dtype":str(value.dtype),"shape":list(value.shape),
                "sha256":hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()}
    if isinstance(value,dict):return {str(key):_value_identity(item) for key,item in value.items()}
    if isinstance(value,(list,tuple)):return [_value_identity(item) for item in value]
    if hasattr(value,"isoformat"):return value.isoformat()
    if isinstance(value,np.generic):return value.item()
    return value


def scope_identity(dataset_id, profile_id):
    return "scope:" + digest_value({"dataset_id": dataset_id, "profile_id": profile_id})


def relevant_settings(config, section, *, sections=None):
    """Paths bind content separately; appearance belongs only to its own action."""
    names = _SETTINGS.get(section, _COMMON | {section}) if sections is None else set(sections)
    ignored = {"enabled", "verbose", "recompute", "path", "output_root", "dataset_id", "profile"}
    settings={name: {key: deepcopy(value) for key, value in config.get(name, {}).items() if key not in ignored}
              for name in sorted(names)}
    # read_image defines numeric HDU strings and integers as the same explicit
    # selector; a typed INI roundtrip must not turn that into changed science.
    hdu=settings.get("input",{}).get("fits_hdu")
    if isinstance(hdu,str) and hdu.isdigit():settings["input"]["fits_hdu"]=int(hdu)
    if 'inhomogeneity' in settings:
        from .catalog import pattern_options
        settings['inhomogeneity']=pattern_options(settings['inhomogeneity'])
        for alias in ('inner_fraction','outer_fraction','noise_floor'):settings['inhomogeneity'].pop(alias,None)
    return settings


def _code_nodes(section, producer=None):
    nodes = []
    for name in _MODULES.get(section, []):
        module = importlib.import_module("lumacam_pipeline." + name)
        nodes.append({"kind": "module", "name": module.__name__, "sha256": file_digest(module.__file__)})
    if producer is not None:
        cls = producer.__class__
        nodes.append({"kind": "object", "module": cls.__module__, "name": cls.__qualname__,
                      "sha256": hashlib.sha256(inspect.getsource(cls).encode()).hexdigest()})
    return nodes


def _code_current(nodes):
    for node in nodes:
        try:
            module = importlib.import_module(node.get("module", node.get("name")))
            if node["kind"] == "module":
                actual = file_digest(module.__file__)
            else:
                obj = module
                for part in node["name"].split("."): obj = getattr(obj, part)
                actual = hashlib.sha256(inspect.getsource(obj).encode()).hexdigest()
            if actual != node["sha256"]: return False
        except (OSError, ImportError, AttributeError, TypeError):
            return False
    return True


def _input_digest(path, selector=None):
    """Bind the producing frame contract, excluding a later unrelated average.

    Raw source/support bytes still use their full file hashes. Selectors are
    explicit in the saved graph; older graphs keep their original byte binding.
    """
    if selector == 'processed_frames_manifest':
        value=json.loads(Path(path).read_text(encoding='utf-8'))
        value.pop('average',None)
        value['required_provenance']={key:{'path':row['path']} for key,row in value.get('required_provenance',{}).items()}
    elif selector == 'processing_config_without_average':
        from .config import load_config
        preset,settings=load_config(path)
        value={'preset':preset,'settings':{key:options for key,options in settings.items() if key!='average'}}
    elif selector == 'processing_recipes_without_average':
        value=json.loads(Path(path).read_text(encoding='utf-8'))
        value.pop('average',None)
    elif selector is None:
        return file_digest(path)
    else:
        raise ValueError('Unknown recorded input selector: '+str(selector))
    return digest_value(value)


def _input_files(session, section):
    root = Path(session.artifacts.require("results_dir"))
    dataset = session.artifacts.require("source_dataset")
    paths = [Path(path) for path in dataset["paths"]]
    expected={str((Path(dataset["root"])/row["path"]).resolve()):row.get("sha256") for row in dataset.get("records",[])}
    manifest = dataset.get("manifest")
    selectors={}
    if manifest:
        paths.append(Path(manifest))
        selectors[str(Path(manifest).resolve())]='processed_frames_manifest'
        payload = json.loads(Path(manifest).read_text(encoding="utf-8"))
        for label,record in payload.get("required_provenance",{}).items():
            path=Path(dataset["root"])/record["path"]
            paths.append(path);expected[str(path.resolve())]=record.get("sha256")
            if label in {'config_snapshot','recipes'}:
                selectors[str(path.resolve())]='processing_config_without_average' if label=='config_snapshot' else 'processing_recipes_without_average'
        for frame in payload.get("frames", []):
            support = frame.get("support") or {}
            if support.get("path"):
                path=Path(dataset["root"])/support["path"]
                paths.append(path);expected[str(path.resolve())]=support.get("sha256")
        for record in payload.get('source_dependencies',[]):
            path=dependency_path(dataset['root'],record)
            paths.append(path);expected[str(path)]=record['sha256']
    for path in list(paths):
        support = Path(str(path) + ".validity.npz")
        if support.is_file(): paths.append(support)
    if section in _EC_ACTIONS:
        path = session.config.get("electrochemistry", {}).get("path")
        if path and Path(path).is_file(): paths.append(Path(path))
    result = []
    for path in dict.fromkeys(path.resolve() for path in paths):
        if path.is_file():
            actual=file_digest(path)
            if expected.get(str(path)) and actual!=expected[str(path)]:
                raise ValueError("INPUT_CHANGED_DURING_ANALYSIS: input or required support/provenance bytes changed after loading: "+str(path))
            selector=selectors.get(str(path))
            result.append({"path": Path(os.path.relpath(path, root)).as_posix(),
                "sha256":_input_digest(path,selector),**({'selector':selector,'recorded_file_sha256':actual} if selector else {})})
        elif expected.get(str(path)):
            result.append({"path":Path(os.path.relpath(path,root)).as_posix(),"sha256":expected[str(path)]})
    return result


def capture_export_evidence(session, section, outputs):
    """Build an export graph after a successful action, using actual artifacts."""
    root = Path(session.artifacts.require("results_dir"))
    dataset = session.artifacts.require("source_dataset")
    identity = json.loads((root / "dataset.json").read_text(encoding="utf-8"))
    scope = scope_identity(dataset["dataset_id"], identity["profile_id"])
    producers = session.sections[section]
    records = session.artifacts.get("evidence_records", {})
    upstream = []
    used_sections={section,"input"}
    for name in set(producers.requires) | set(producers.optional_inputs):
        artifact = session.artifacts._artifacts.get(name)
        source = artifact.producer if artifact else None
        if source != section and source in records and records[source] not in upstream:
            upstream.append(records[source])
            used_sections.add(source)
    if section in {"quality","inhomogeneity"}:used_sections.add("image_measurements")
    if section in _OB_POLICY_ACTIONS:
        states = session.artifacts.get("image_pixel_states") or []
        if any(isinstance(state, dict) and "ob_target" in state for state in states):
            used_sections.add("image_measurements")
    if section in {"image_plot","individual_image_plots","image_video","combined_plot","combined_video","nci_event_outputs","csv_export"}:
        used_sections.add("time_window")
    if section=="nci_event_outputs":
        used_sections.add("image_plot")
        if session.artifacts.get("echem_times"):used_sections.add("combined_plot")
    if section in {"image_plot","individual_image_plots","image_video"} and session.config.get(section,{}).get("show_electrode_roi"):
        used_sections.add("image_measurements")
    context = {"scope_id": scope, "dataset_id": dataset["dataset_id"], "profile_id": identity["profile_id"],
               "action": section, "settings": relevant_settings(session.config, section,sections=used_sections),
               "inputs": _input_files(session, section), "upstream": upstream,
               "producer_code": _code_nodes(section, producers),
               "quantity": dataset.get("quantity"), "source_inventory": dataset.get("source_inventory"),
               "source_dependencies":dataset.get('source_dependencies',[]),"normalization_basis":dataset.get('normalization_basis',{}),
               "calibration": {"unit": dataset.get("unit"), "pixel_size_um": dataset.get("pixel_size_um"),
                               "nci_calibrated": dataset.get("nci_calibrated")}}
    array_names={"image_times","image_pixel_states","image_exposure_windows","image_metric_values","echem_times",
                 "echem_potential","echem_current","echem_capacity","echem_thickness","selected_image_indices","event_context"}
    applicable=set(producers.requires)|set(producers.optional_inputs)
    if section in {"image_measurements","quality","inhomogeneity"}:applicable|={"image_pixel_states","image_exposure_windows","image_times"}
    if section=="electrochemistry":applicable|={name for name in array_names if name.startswith("echem_")}
    context["array_identities"]={name:digest_value(_value_identity(session.artifacts.get(name))) for name in sorted(array_names&applicable)
                                 if session.artifacts.has(name)}
    from . import __version__
    context["software_version"]=__version__
    context_id = "context:" + digest_value(context)
    bound = [{**item, "evidence_id": "evidence:" + digest_value({"context_id": context_id, "sha256": item["sha256"],
                                                               "artifact": item["path"]})} for item in outputs]
    return {"schema_version": SCHEMA_VERSION, "scope_id": scope, "profile_id": identity["profile_id"],
            "context_id": context_id, "context": context, "outputs": bound}


def validate_export(root, row, config, identity, *, cache=None, active=None):
    """Return current/stale/legacy_unverified and reasons, without writes."""
    root = Path(root)
    if row.get("schema_version") != SCHEMA_VERSION or not row.get("context"):
        return {"status": "legacy_unverified", "reasons": ["Dependency evidence was not recorded by this legacy export."]}
    context = row["context"]
    reasons, unavailable = [], []
    if row.get("context_id") != "context:" + digest_value(context): reasons.append("Recorded context bytes do not match their identity.")
    if context.get("scope_id") != scope_identity(identity.get("dataset_id"), identity.get("profile_id")):
        reasons.append("Dataset/profile identity differs.")
    recorded_settings=relevant_settings(context.get("settings",{}),row["section"],sections=context.get("settings",{}))
    if recorded_settings != relevant_settings(config, row["section"],sections=context.get("settings",{})): reasons.append("Relevant numerical or rendering settings changed.")
    if not _code_current(context.get("producer_code", [])): reasons.append("Relevant producing code changed.")
    for item in context.get("inputs", []):
        path = (root / item["path"]).resolve()
        if not path.is_file(): unavailable.append(item["path"])
        else:
            try:actual=_input_digest(path,item.get('selector'))
            except (OSError,ValueError,KeyError,TypeError) as exc:
                reasons.append('Upstream input contract is unreadable: '+item['path']+'; '+str(exc));continue
            if actual!=item["sha256"]:reasons.append("Upstream input bytes or relevant contract changed: " + item["path"])
    for item in row.get("outputs", []):
        path = (root / item["path"]).resolve()
        expected = "evidence:" + digest_value({"context_id": row["context_id"], "sha256": item.get("sha256"), "artifact": item["path"]})
        if not path.is_relative_to(root.resolve()) or not path.is_file() or file_digest(path) != item.get("sha256"):
            reasons.append("Missing or changed export excluded: " + item["path"])
        if item.get("evidence_id") != expected: reasons.append("Artifact evidence identity differs.")
    cache = {} if cache is None else cache
    active = set() if active is None else active
    for dependency in context.get("upstream", []):
        path = (root / dependency["path"]).resolve()
        if not path.is_relative_to(root.resolve()) or not path.is_file():
            reasons.append("Upstream export record is unavailable."); continue
        if str(path) in active:
            reasons.append("Evidence dependency cycle."); continue
        if str(path) not in cache:
            try:saved = json.loads(path.read_text(encoding="utf-8"))
            except (ValueError,OSError):
                reasons.append("Upstream export record is unreadable.");continue
            if saved.get("context_id") != dependency.get("context_id"):
                reasons.append("Upstream export identity differs."); continue
            cache[str(path)] = validate_export(root, saved, config, identity, cache=cache, active=active | {str(path)})
        if cache[str(path)]["status"] != "current": reasons.append("Upstream action evidence is stale or unverified.")
    return {"status": "stale" if reasons else "current", "reasons": list(dict.fromkeys(reasons)),
            "unavailable_inputs": unavailable}


def collect_profile_evidence(root):
    """Index every immutable artifact by full scope, never by profile basename."""
    from .config import load_config
    root = Path(root).resolve()
    identity = json.loads((root / "dataset.json").read_text(encoding="utf-8"))
    _, config = load_config(root / "settings.ini")
    result = {"schema_version": SCHEMA_VERSION,
              "scope_id": scope_identity(identity.get("dataset_id"), identity.get("profile_id")),
              "dataset_id": identity.get("dataset_id"), "profile_id": identity.get("profile_id"),
              "artifacts": {}, "records": {},"contexts":{}}
    cache = {}
    for path in sorted((root / "records").glob("*/export.json")):
        try:row = json.loads(path.read_text(encoding="utf-8"))
        except (ValueError,OSError) as exc:
            result["records"][path.relative_to(root).as_posix()]={"status":"unreadable","reasons":[str(exc)]}
            continue
        if row.get("context_id"):result["contexts"][row["context_id"]]=row.get("context")
        state = validate_export(root, row, config, identity, cache=cache)
        result["records"][path.relative_to(root).as_posix()] = {**state, "context_id": row.get("context_id"), "section": row.get("section")}
        for item in row.get("outputs", []):
            if item.get("evidence_id"):
                result["artifacts"][item["evidence_id"]] = {**item, **state, "scope_id": result["scope_id"],
                    "section": row["section"], "record": path.relative_to(root).as_posix()}
    return result


def collect_result_evidence(root):
    """Index a processing handover, including support and required provenance."""
    from .handover import MANIFEST
    root=Path(root).resolve()
    if (root/"dataset.json").is_file(): return collect_profile_evidence(root)
    payload=json.loads((root/MANIFEST).read_text(encoding="utf-8"))
    dataset_id=payload.get("dataset_id") or file_digest(root/MANIFEST)
    scope=scope_identity(dataset_id,"processing:"+dataset_id)
    required=[]
    for row in payload.get("frames",[]):
        required.append({"path":row["path"],"sha256":row.get("sha256")})
        if row.get("support"):required.append(row["support"])
    required.extend(payload.get("required_provenance",{}).values())
    reasons=[]
    for row in required:
        path=(root/row["path"]).resolve()
        if not path.is_relative_to(root) or not path.is_file() or file_digest(path)!=row.get("sha256"):
            reasons.append("Missing or changed processing evidence: "+row["path"])
    upstream=payload.get('source_dependencies',[]);unavailable=[]
    for record in upstream:
        path=dependency_path(root,record)
        if not path.is_file():
            if record.get('required'):reasons.append('Missing required source artifact: '+record['path'])
            else:unavailable.append(record['path'])
        elif file_digest(path)!=record['sha256']:
            reasons.append('Changed bound '+record.get('role','source')+' content: '+record['path'])
    context={"scope_id":scope,"manifest_sha256":file_digest(root/MANIFEST),
             "producer_code":payload.get("producing_code"),"quantity":payload.get("quantity"),
             "settings":payload.get("processing_settings"),"dependencies":required,
             'source_dependencies':upstream,'normalization_basis':payload.get('normalization_basis',{})}
    context_id="context:"+digest_value(context)
    entries=[{"path":MANIFEST,"sha256":file_digest(root/MANIFEST)}]+required+upstream
    if payload.get("average") and (root/payload["average"]).is_file():
        entries.append({"path":payload["average"],"sha256":file_digest(root/payload["average"])})
    artifacts={}
    for row in entries:
        key="evidence:"+digest_value({"context_id":context_id,"sha256":row.get("sha256"),"artifact":row["path"]})
        artifacts[key]={**row,"evidence_id":key,"scope_id":scope,"section":"processing",
                        "status":"stale" if reasons else "current" if payload.get("producing_code") else "legacy_unverified",
                        "reasons":reasons,'unavailable_inputs':unavailable,"record":MANIFEST}
    return {"schema_version":SCHEMA_VERSION,"scope_id":scope,"dataset_id":dataset_id,
            "profile_id":"processing:"+dataset_id,"artifacts":artifacts,"records":{}}
