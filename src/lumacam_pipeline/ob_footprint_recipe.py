"""Explicit declarations for guarded open-beam footprints on a native grid."""
from dataclasses import asdict, dataclass, fields
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np

from .time_contract import ContractError


def _invalid(message):
    return ContractError("OB_FOOTPRINT_RECIPE_INVALID", message)


def read_native_tiff(source):
    """Load a single detector-plane TIFF without silently rotating a footprint."""
    import tifffile
    with tifffile.TiffFile(source) as tif:
        if len(tif.pages) != 1:
            raise _invalid("Select a single native detector plane for the footprint.")
        page = tif.pages[0]
        orientation = page.tags.get("Orientation")
        if orientation is not None and int(orientation.value) != 1:
            raise _invalid("The footprint TIFF must use native top-left detector orientation.")
        return page.asarray()


def _mapping(value, required, optional=()):
    if not isinstance(value, dict):
        raise _invalid("Footprint recipe sections must be JSON objects.")
    missing = set(required) - value.keys()
    unknown = value.keys() - set(required) - set(optional)
    if missing or unknown:
        raise _invalid(f"Footprint recipe fields are invalid (missing {sorted(missing)}, unknown {sorted(unknown)}).")
    return value


def _number(value, name, *, minimum=0, inclusive=True):
    if (
        type(value) not in (int, float)
        or not math.isfinite(value)
        or (value < minimum if inclusive else value <= minimum)
    ):
        raise _invalid(f"{name} must be finite and {'at least' if inclusive else 'greater than'} {minimum}.")
    return float(value)


def _integer(value, name, minimum=1):
    if type(value) is not int or value < minimum:
        raise _invalid(f"{name} must be an integer of at least {minimum}.")
    return value


def _evidence(value, name):
    if not isinstance(value, str) or not value.strip():
        raise _invalid(f"Declare {name} explicitly.")
    return value.strip()


@dataclass(frozen=True)
class Circle:
    x: float
    y: float
    radius: float

    @classmethod
    def parse(cls, source):
        source = _mapping(source, ("x", "y", "radius"))
        return cls(
            _number(source["x"], "circle x", minimum=-math.inf),
            _number(source["y"], "circle y", minimum=-math.inf),
            _number(source["radius"], "circle radius", inclusive=False),
        )


@dataclass(frozen=True)
class PositionGeometry:
    acquisition_id: str
    circle: Circle
    guard_px: float
    filter_radius_px: float
    edge_evidence: str
    source_dir: Path | None
    valid_mask: np.ndarray | None
    basis_id: str | None
    equivalence_evidence: str | None
    component_moved: str | None
    cell_opened_or_reclamped: bool | None

    @property
    def margin(self):
        return self.guard_px + self.filter_radius_px

    @property
    def trusted_radius(self):
        return self.circle.radius - self.margin


@dataclass(frozen=True)
class OverlapPolicy:
    block_y: int
    block_x: int
    buffer_px: int
    min_overlap_pixels: int
    min_blocks: int
    equivalence_margin: float
    max_directional_residual: float
    confidence: float
    resamples: int
    seed: int
    reference_uniformity_evidence: str
    dose_relative_uncertainty: float | None = None


@dataclass(frozen=True)
class RimPolicy:
    sectors: int
    distance_edges_px: tuple[float, ...]
    block_y: int
    block_x: int
    buffer_px: int
    donor_width_px: float
    min_donor_blocks: int
    min_validation_blocks: int
    min_validation_fraction: float
    min_donor_mean: float
    max_donor_cv: float
    max_abs_bias: float
    max_tail_error: float
    max_directional_residual: float
    confidence: float
    resamples: int
    seed: int
    edge_and_additive_evidence: str
    dose_relative_uncertainty: float | None = None


@dataclass(frozen=True)
class FootprintRecipe:
    mode: str
    grid_shape: tuple[int, int]
    registration_evidence: str
    primary: PositionGeometry
    target: np.ndarray
    exclusions: np.ndarray
    segments: np.ndarray
    continuous_illumination_evidence: str | None
    additional: tuple[PositionGeometry, ...]
    validation: PositionGeometry | None
    overlap: OverlapPolicy | None
    rim: RimPolicy | None
    input_paths: tuple[Path, ...]
    sha256: dict
    target_circle: Circle | None = None

    def provenance(self):
        def describe(position):
            return {
                "acquisition_id": position.acquisition_id,
                "circle": asdict(position.circle),
                "guard_px": position.guard_px,
                "filter_radius_px": position.filter_radius_px,
                "edge_evidence": position.edge_evidence,
                "source_dir": str(position.source_dir) if position.source_dir else None,
                "basis_id": position.basis_id,
                "equivalence_evidence": position.equivalence_evidence,
                "component_moved": position.component_moved,
                "cell_opened_or_reclamped": position.cell_opened_or_reclamped,
            }

        return {
            "mode": self.mode,
            "grid_shape": list(self.grid_shape),
            "registration_evidence": self.registration_evidence,
            "primary": describe(self.primary),
            "additional": [describe(pos) for pos in self.additional],
            "validation": describe(self.validation) if self.validation else None,
            "target_circle": asdict(self.target_circle) if self.target_circle else None,
            "continuous_illumination_evidence": self.continuous_illumination_evidence,
            "overlap": asdict(self.overlap) if self.overlap else None,
            "rim": asdict(self.rim) if self.rim else None,
            "sha256": dict(self.sha256),
        }


def radial_grid(shape, circle):
    y, x = np.ogrid[:shape[0], :shape[1]]
    return np.hypot(x - circle.x, y - circle.y)


def _parse_policy(source, kind):
    names = [field.name for field in fields(kind)]
    optional = ("dose_relative_uncertainty",)
    source = _mapping(source, [key for key in names if key not in optional], optional)
    parsed = {}
    integer_minima = {
        "sectors": 4, "block_y": 1, "block_x": 1, "buffer_px": 0, "resamples": 1,
        "seed": 0, "min_overlap_pixels": 1, "min_blocks": 3, "min_donor_blocks": 2,
        "min_validation_blocks": 2,
    }
    for key, value in source.items():
        if key in integer_minima:
            parsed[key] = _integer(value, key, integer_minima[key])
        elif key.endswith("_evidence"):
            parsed[key] = _evidence(value, key)
        elif key == "distance_edges_px":
            if not isinstance(value, list) or not value:
                raise _invalid("distance_edges_px must be a nonempty list.")
            edges = tuple(_number(edge, key, inclusive=False) for edge in value)
            if any(b <= a for a, b in zip(edges, edges[1:])):
                raise _invalid("distance_edges_px must be strictly increasing.")
            parsed[key] = edges
        else:
            parsed[key] = _number(
                value, key, inclusive=key not in {"confidence", "min_validation_fraction", "donor_width_px", "min_donor_mean"}
            )
    if not 0 < parsed["confidence"] < 1:
        raise _invalid("confidence must lie between zero and one.")
    if kind is RimPolicy and parsed["min_validation_fraction"] > 1:
        raise _invalid("min_validation_fraction must be at most one.")
    if parsed.get("dose_relative_uncertainty", 0) >= 1:
        raise _invalid("dose_relative_uncertainty must be less than one.")
    return kind(**parsed)


def load_recipe(path):
    """Read a versioned JSON recipe and freeze exact recipe and mask bytes."""
    path = Path(path).expanduser().resolve()
    try:
        content = path.read_bytes()
        source = json.loads(content)
    except OSError as exc:
        raise _invalid(f"Cannot read footprint recipe {path}.") from exc
    except (ValueError, UnicodeDecodeError) as exc:
        raise _invalid("The footprint recipe must be valid JSON.") from exc
    return _parse_recipe(source, path.parent, {str(path): hashlib.sha256(content).hexdigest()})


def parse_recipe(source, base_directory):
    """Validate and preview a draft without writing a recipe or modifying its sources."""
    return _parse_recipe(source, Path(base_directory).expanduser().resolve(), {})


def _parse_recipe(source, base_directory, sha256):
    def read(file):
        try:
            content = file.read_bytes()
        except OSError as exc:
            raise _invalid(f"Cannot read footprint input {file}.") from exc
        identity = hashlib.sha256(content).hexdigest()
        if str(file) in sha256 and sha256[str(file)] != identity:
            raise _invalid(f"Footprint input changed during loading: {file}.")
        sha256[str(file)] = identity
        return content

    def resolve(value, name):
        return (base_directory / Path(_evidence(value, name)).expanduser()).resolve()

    def mask(value, name, *, segments=False):
        file = resolve(value, name)
        content = io.BytesIO(read(file))
        try:
            if file.suffix.lower() == ".npy":
                values = np.load(content, allow_pickle=False)
            elif file.suffix.lower() in {".tif", ".tiff"}:
                values = read_native_tiff(content)
            else:
                raise _invalid(f"{name} requires a 2D NPY or TIFF file.")
        except (ValueError, OSError, EOFError) as exc:
            if isinstance(exc, ContractError):
                raise
            raise _invalid(f"Cannot decode {name}.") from exc
        if not isinstance(values, np.ndarray) or values.shape != shape:
            raise _invalid(f"{name} must match the declared native grid shape.")
        if segments:
            if values.dtype.kind not in "bui" or np.any(values < 0) or np.any(values > np.iinfo(np.int32).max):
                raise _invalid(f"{name} must use nonnegative integer segment IDs (zero excludes a pixel).")
            result = values.astype(np.int32, copy=False)
        else:
            if values.dtype.kind not in "bui" or not np.isin(values, (0, 1)).all():
                raise _invalid(f"{name} must be boolean or binary integer.")
            result = values.astype(bool, copy=False)
        result.setflags(write=False)
        return result

    def position(value, *, supplemental=False):
        required = ("acquisition_id", "circle", "guard_px", "filter_radius_px", "edge_evidence")
        optional = ("source_dir", "valid_mask", "basis_id", "equivalence_evidence", "component_moved", "cell_opened_or_reclamped")
        if supplemental:
            required += tuple(key for key in optional if key != "valid_mask")
            optional = ("valid_mask",)
        value = _mapping(value, required, optional)
        reclamped = value.get("cell_opened_or_reclamped")
        if "cell_opened_or_reclamped" in value and type(reclamped) is not bool:
            raise _invalid("cell_opened_or_reclamped requires a boolean declaration.")
        geometry = PositionGeometry(
            _evidence(value["acquisition_id"], "acquisition_id"),
            Circle.parse(value["circle"]),
            _number(value["guard_px"], "guard_px", inclusive=False),
            _number(value["filter_radius_px"], "filter_radius_px"),
            _evidence(value["edge_evidence"], "edge evidence"),
            resolve(value["source_dir"], "source_dir") if "source_dir" in value else None,
            mask(value["valid_mask"], "valid_mask") if "valid_mask" in value else None,
            _evidence(value["basis_id"], "basis_id") if "basis_id" in value else None,
            _evidence(value["equivalence_evidence"], "equivalence_evidence") if "equivalence_evidence" in value else None,
            _evidence(value["component_moved"], "component_moved") if "component_moved" in value else None,
            reclamped,
        )
        if geometry.trusted_radius <= 0:
            raise _invalid("The circle radius must exceed the combined guard and upstream filter radius.")
        return geometry

    source = _mapping(
        source,
        ("version", "mode", "grid_shape", "registration_evidence", "primary", "target"),
        ("exclusion_mask", "segment_mask", "continuous_illumination_evidence", "additional", "validation", "overlap", "rim"),
    )
    if type(source["version"]) is not int or source["version"] != 1:
        raise _invalid("Unsupported OB footprint recipe version.")
    mode = source["mode"]
    if mode not in ("measured", "union", "rim"):
        raise _invalid("OB footprint mode must be measured, union or rim.")
    if not isinstance(source["grid_shape"], list) or len(source["grid_shape"]) != 2:
        raise _invalid("grid_shape must declare native [rows, columns].")
    shape = tuple(_integer(size, "grid dimensions") for size in source["grid_shape"])
    target_source = _mapping(source["target"], (), ("circle", "mask"))
    if len(target_source) != 1:
        raise _invalid("Declare exactly one target circle or native target mask.")
    target_circle = Circle.parse(target_source["circle"]) if "circle" in target_source else None
    target = radial_grid(shape, target_circle) <= target_circle.radius if target_circle else mask(target_source["mask"], "target mask")
    exclusions = mask(source["exclusion_mask"], "exclusion_mask") if "exclusion_mask" in source else np.zeros(shape, bool)
    segments = mask(source["segment_mask"], "segment_mask", segments=True) if "segment_mask" in source else np.ones(shape, np.int32)
    for array in (target, exclusions, segments):
        array.setflags(write=False)
    continuous = _evidence(source["continuous_illumination_evidence"], "continuous illumination evidence") if "continuous_illumination_evidence" in source else None
    additional = source.get("additional", [])
    if not isinstance(additional, list):
        raise _invalid("additional must be a list of reference positions.")
    validation = position(source["validation"], supplemental=True) if "validation" in source else None
    primary = position(source["primary"])
    if additional or validation:
        if not primary.basis_id:
            raise _invalid("Declare primary basis_id to compare independent acquisitions.")
    if (mode == "measured" and additional) or (mode != "rim" and validation):
        raise _invalid("Supplementary positions require union or rim mode; external validation requires rim mode.")
    if mode == "union" and not additional:
        raise _invalid("Union mode requires at least one additional reference position.")
    if (mode == "union" or additional) and "overlap" not in source:
        raise _invalid("Declare the overlap policy to compare measured reference placements.")
    if mode == "rim" and ("rim" not in source or ("segment_mask" not in source and not continuous)):
        raise _invalid("Rim mode requires a rim policy and a segment mask or continuous-illumination declaration.")
    if mode != "rim" and "rim" in source:
        raise _invalid("Rim settings require rim mode.")
    supplemental = tuple(position(pos, supplemental=True) for pos in additional)
    declared_positions = (primary, *supplemental, *((validation,) if validation else ()))
    if len({pos.acquisition_id for pos in declared_positions}) != len(declared_positions):
        raise _invalid("Primary, supplemental and validation acquisition IDs must be distinct.")
    overlap = _parse_policy(source["overlap"], OverlapPolicy) if "overlap" in source else None
    rim = _parse_policy(source["rim"], RimPolicy) if mode == "rim" else None
    paired_positions = (primary, *supplemental)
    limits = (
        (overlap, paired_positions, "overlap"),
        (rim, (primary, validation) if validation else (primary,), "rim"),
    )
    for policy, positions, name in limits:
        if policy and policy.buffer_px + 1 <= 2 * max(pos.filter_radius_px for pos in positions):
            raise _invalid(f"The {name} block buffer must separate the declared upstream filter footprints.")
    return FootprintRecipe(
        mode, shape, _evidence(source["registration_evidence"], "native-grid registration evidence"),
        primary, target, exclusions, segments, continuous,
        supplemental, validation, overlap, rim, tuple(Path(name) for name in sha256), sha256, target_circle,
    )
