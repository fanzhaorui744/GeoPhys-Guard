"""Canonical scene schema, rigid coordinate transforms, and semantic support classifier."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial.transform import Rotation
from shapely.geometry import Polygon

# Exact right-handed coordinate transforms (det = +1):
# Y-up [x, y, z] -> Z-up [x, -z, y]
T_Y_TO_Z = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
        [0.0, 1.0, 0.0],
    ],
    dtype=np.float64,
)
# Z-up [X, Y, Z] -> Y-up [X, Z, -Y]
T_Z_TO_Y = T_Y_TO_Z.T


DEFAULT_ALPHA_CAT: Dict[str, float] = {
    "Bed": 0.485,
    "Sofa": 0.392,
    "Table": 0.545,
    "Cabinet_Shelf_Desk": 0.999,
    "Chair": 1.000,
    "Pier_Stool": 1.000,
    "Others": 1.000,
    "Lighting": 1.000,
}

DEFAULT_ALPHA_BAND: Dict[str, Tuple[float, float]] = {
    "Bed": (0.392, 0.730),
    "Sofa": (0.290, 0.832),
    "Table": (0.337, 1.002),
    "Cabinet_Shelf_Desk": (0.536, 1.014),
    "Chair": (0.950, 1.020),
    "Pier_Stool": (0.950, 1.020),
    "Others": (0.950, 1.020),
    "Lighting": (0.950, 1.020),
}

CEILING_CATS = {"Lighting"}
RIGID_FLOOR_CATS = {"Chair", "Pier_Stool", "Others"}
SOFT_FLOOR_CATS = {"Bed", "Sofa", "Table", "Cabinet_Shelf_Desk"}


def to_py(x: Any) -> Any:
    """Recursively convert NumPy objects into JSON-serializable Python primitives."""
    if isinstance(x, np.ndarray):
        return [to_py(v) for v in x.tolist()]
    if isinstance(x, (list, tuple)):
        return [to_py(v) for v in x]
    if isinstance(x, dict):
        return {k: to_py(v) for k, v in x.items()}
    if isinstance(x, (np.floating, float)):
        return float(x)
    if isinstance(x, (np.integer, int)):
        return int(x)
    return x


def quat_wxyz_to_rotmat(q_wxyz: Tuple[float, float, float, float] | np.ndarray) -> np.ndarray:
    """Convert quaternion (w, x, y, z) to 3x3 rotation matrix."""
    w, x, y, z = [float(v) for v in q_wxyz]
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n <= 1e-8:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def quat_xyzw_to_rotmat(q_xyzw: Tuple[float, float, float, float] | np.ndarray) -> np.ndarray:
    """Convert scipy-convention quaternion (x, y, z, w) to 3x3 rotation matrix."""
    arr = np.asarray(q_xyzw, dtype=np.float64)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-8:
        return np.eye(3, dtype=np.float64)
    return Rotation.from_quat(arr / norm).as_matrix()


def rotmat_to_quat_xyzw(R: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to unit quaternion (x, y, z, w)."""
    return Rotation.from_matrix(np.asarray(R, dtype=np.float64)).as_quat()


def rotvec_to_rotmat(rot_vec: Tuple[float, float, float] | np.ndarray) -> np.ndarray:
    """Convert compact axis-angle rotation vector (rad) to 3x3 rotation matrix."""
    vec = np.asarray(rot_vec, dtype=np.float64)
    angle = float(np.linalg.norm(vec))
    if angle < 1e-8:
        return np.eye(3, dtype=np.float64)
    axis = vec / angle
    half = 0.5 * angle
    s = math.sin(half)
    c = math.cos(half)
    return quat_wxyz_to_rotmat((c, axis[0] * s, axis[1] * s, axis[2] * s))


def rotmat_to_rotvec(R: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to compact axis-angle vector (rad)."""
    return Rotation.from_matrix(np.asarray(R, dtype=np.float64)).as_rotvec()


@dataclass
class CanonicalObject:
    """Unified 3D object state in canonical right-handed Z-up world coordinates (meters)."""

    obj_id: str
    category: str
    support_role: str  # "floor_rigid" | "floor_soft" | "ceiling_or_wall"
    center: np.ndarray  # (3,) float64 [X, Y, Z]
    size: np.ndarray    # (3,) float64 [sx, sy, sz] along local axes
    rot_mat: np.ndarray  # (3, 3) float64, columns are local axes in canonical Z-up
    is_cubic_proxy: bool = False
    locked: bool = False
    sigma_xyz: Optional[np.ndarray] = None  # (3,) empirical std in Z-up
    metadata: Dict[str, Any] = field(default_factory=dict)

    def copy(self) -> "CanonicalObject":
        return CanonicalObject(
            obj_id=self.obj_id,
            category=self.category,
            support_role=self.support_role,
            center=self.center.copy(),
            size=self.size.copy(),
            rot_mat=self.rot_mat.copy(),
            is_cubic_proxy=self.is_cubic_proxy,
            locked=self.locked,
            sigma_xyz=None if self.sigma_xyz is None else self.sigma_xyz.copy(),
            metadata=dict(self.metadata),
        )


@dataclass
class RoomPolygon:
    """Canonical room floor polygon in XY with vertical [z_min, z_max] bounds."""

    floor_polygon: Polygon
    z_min: float
    z_max: float
    is_rectangular: bool
    raw_bounds_bottom: List[List[float]] = field(default_factory=list)
    raw_bounds_top: List[List[float]] = field(default_factory=list)


@dataclass
class CanonicalScene:
    """Unified scene container holding canonical objects and optional room polygon."""

    objects: List[CanonicalObject]
    room: Optional[RoomPolygon] = None
    scene_id: str = ""
    room_type: str = "unknown"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def copy(self) -> "CanonicalScene":
        return CanonicalScene(
            objects=[o.copy() for o in self.objects],
            room=self.room,
            scene_id=self.scene_id,
            room_type=self.room_type,
            metadata=dict(self.metadata),
        )


@dataclass
class GateReport:
    """Deterministic geometry & physics verification telemetry."""

    syntax_valid: bool
    syntax_error: Optional[str] = None
    oob: bool = True
    oob_penetration_m: float = float("inf")
    xy_outside_area_m2: float = float("inf")
    z_violation_m: float = float("inf")
    collision_strict: bool = True
    collision_tol: bool = True
    max_sat_penetration_m: float = float("inf")
    colliding_pairs: List[Tuple[int, int]] = field(default_factory=list)
    floor_float_count: int = 0
    floor_float_rate: float = 0.0
    walkway_acceptable: bool = True
    walkway_severed: bool = False
    navigable_area_m2: float = 0.0
    navigable_components: int = 1
    passed: bool = False
    passed_strict: bool = False
    cpu_verify_ms: float = 0.0
    scale_xy_applied: float = 1.0

    def violation_score(self) -> float:
        if not self.syntax_valid:
            return 1e6
        oob_p = self.oob_penetration_m if math.isfinite(self.oob_penetration_m) else 1e3
        sat_p = self.max_sat_penetration_m if math.isfinite(self.max_sat_penetration_m) else 1e3
        walk_p = 1.0 if self.walkway_severed else 0.0
        return 100.0 * oob_p + 100.0 * sat_p + 10.0 * self.floor_float_rate + walk_p

    def to_dict(self) -> Dict[str, Any]:
        return {
            "syntax_valid": self.syntax_valid,
            "syntax_error": self.syntax_error,
            "oob": self.oob,
            "oob_penetration_m": round(self.oob_penetration_m, 5) if math.isfinite(self.oob_penetration_m) else None,
            "xy_outside_area_m2": round(self.xy_outside_area_m2, 5) if math.isfinite(self.xy_outside_area_m2) else None,
            "z_violation_m": round(self.z_violation_m, 5) if math.isfinite(self.z_violation_m) else None,
            "collision_strict": self.collision_strict,
            "collision_tol": self.collision_tol,
            "max_sat_penetration_m": round(self.max_sat_penetration_m, 5) if math.isfinite(self.max_sat_penetration_m) else None,
            "colliding_pairs": [list(p) for p in self.colliding_pairs],
            "floor_float_count": self.floor_float_count,
            "floor_float_rate": round(self.floor_float_rate, 5),
            "walkway_acceptable": self.walkway_acceptable,
            "walkway_severed": self.walkway_severed,
            "navigable_area_m2": round(self.navigable_area_m2, 4),
            "navigable_components": self.navigable_components,
            "passed": self.passed,
            "passed_strict": self.passed_strict,
            "cpu_verify_ms": round(self.cpu_verify_ms, 4),
            "scale_xy_applied": round(self.scale_xy_applied, 4),
        }


@dataclass
class Telemetry:
    """Inference routing, escalation, and CPU/GPU timing telemetry."""

    llm_calls: int = 0
    escalated: bool = False
    early_stopped: bool = False
    refined: bool = False
    projected: bool = False
    used_uncertainty: bool = False
    cpu_verify_ms: float = 0.0
    cpu_refine_or_proj_ms: float = 0.0
    llm_time_s: float = 0.0
    wall_clock_s: float = 0.0
    attempts: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class PluginConfig:
    """Unified configuration for GeoPhysPlugin."""

    mode: str = "auto"  # "incremental" | "whole_scene" | "auto"
    collision_tol_m: float = 0.02
    max_sys2_samples: int = 3
    sys2_temperature: float = 0.8
    sys2_top_p: float = 0.95
    sys2_top_k: int = 50
    enable_escalation: bool = True
    enable_refinement: bool = True
    enable_projection_fallback: bool = True
    use_uncertainty: bool = True
    use_support_hierarchy: bool = True
    aggregate_median: bool = False
    enforce_floor_in_gate: bool = False
    floor_float_tol_m: float = 0.05
    polygon_margin_m: float = 0.02
    polygon_barrier_weight: float = 25.0
    strict_0cm_gate: bool = False
    projection_safety_margin_m: float = 0.0025
    enable_discrete_rot_search: bool = True
    enable_walkability_gate: bool = False
    min_walkway_radius_m: float = 0.22
    enable_safe_parse_fallback: bool = True
    map_metric_mode: str = "full_cov"  # "equal" | "diag" | "full_cov"
    cov_shrinkage_alpha: float = 0.25
    cov_reg_eps_m2: float = 0.0004
    allow_scale_shrink: bool = False
    incremental_local_optimizer: str = "Powell"  # "Powell" | "Nelder-Mead"
    alpha_cat: Dict[str, float] = field(default_factory=lambda: dict(DEFAULT_ALPHA_CAT))
    alpha_band: Dict[str, Tuple[float, float]] = field(default_factory=lambda: dict(DEFAULT_ALPHA_BAND))


# Zero-GT-oracle category-median [sx, sy, sz] (Y-up meters) calibrated from SSR-3DFRONT train split
TRAIN_CATEGORY_PRIORS_YUP: Dict[str, Tuple[float, float, float]] = {
    "Bed": (2.02, 1.06, 2.22),
    "Sofa": (2.00, 0.82, 0.89),
    "Cabinet_Shelf_Desk": (1.335, 1.025, 0.50),
    "Table": (0.51, 0.56, 0.43),
    "Chair": (0.59, 0.82, 0.62),
    "Pier_Stool": (0.47, 0.625, 0.47),
    "Lighting": (0.67, 0.77, 0.59),
    "Others": (0.55, 1.09, 0.46),
}


@dataclass
class PluginResult:
    """Complete output returned by GeoPhysPlugin."""

    output_native: Any
    canonical_scene: Optional[CanonicalScene]
    gate_report: GateReport
    telemetry: Telemetry


class SemanticRoleClassifier:
    """Maps HoloCode categories or free-text descriptions to semantic support roles."""

    _CEILING_EXCLUDE_RE = re.compile(
        r"\b(floor lamp|standing lamp|table lamp|desk lamp|bedside lamp|nightstand lamp|night light)\b",
        re.IGNORECASE,
    )
    _CEILING_WALL_RE = re.compile(
        r"\b(ceiling|chandelier|pendant|sconce|wall[- ]mounted|wall lamp|wall light|wall art|"
        r"painting|picture frame|hanging light|track light|recessed light|ceiling fan|lighting)\b",
        re.IGNORECASE,
    )
    _BED_RE = re.compile(r"\b(bed|bunk|crib|mattress|daybed)\b", re.IGNORECASE)
    _SOFA_RE = re.compile(r"\b(sofa|couch|sectional|loveseat|chaise|settee)\b", re.IGNORECASE)
    _TABLE_RE = re.compile(r"\b(table|coffee table|dining table|end table|side table|console table|nightstand)\b", re.IGNORECASE)
    _CABINET_RE = re.compile(
        r"\b(cabinet|wardrobe|closet|bookcase|bookshelf|shelf|shelving|desk|dresser|sideboard|"
        r"credenza|chest of drawers|cupboard|tv stand|media console|vanity)\b",
        re.IGNORECASE,
    )
    _CHAIR_RE = re.compile(r"\b(chair|armchair|recliner|rocker|dining chair|office chair)\b", re.IGNORECASE)
    _STOOL_RE = re.compile(r"\b(stool|ottoman|pouf|bench|pier)\b", re.IGNORECASE)

    @classmethod
    def classify(cls, label: str) -> Tuple[str, str]:
        """Return (canonical_category, support_role)."""
        clean = (label or "").strip()
        if clean in CEILING_CATS:
            return "Lighting", "ceiling_or_wall"
        if clean in RIGID_FLOOR_CATS:
            return clean, "floor_rigid"
        if clean in SOFT_FLOOR_CATS:
            return clean, "floor_soft"

        if cls._CEILING_WALL_RE.search(clean) and not cls._CEILING_EXCLUDE_RE.search(clean):
            return "Lighting", "ceiling_or_wall"
        if cls._BED_RE.search(clean):
            return "Bed", "floor_soft"
        if cls._SOFA_RE.search(clean):
            return "Sofa", "floor_soft"
        if cls._CABINET_RE.search(clean):
            return "Cabinet_Shelf_Desk", "floor_soft"
        if cls._TABLE_RE.search(clean):
            return "Table", "floor_soft"
        if cls._CHAIR_RE.search(clean):
            return "Chair", "floor_rigid"
        if cls._STOOL_RE.search(clean):
            return "Pier_Stool", "floor_rigid"
        return "Others", "floor_rigid"

    @staticmethod
    def pair_collision_policy(obj_i: CanonicalObject, obj_j: CanonicalObject) -> Tuple[float, float]:
        """Return (pair_weight, slack_margin_m) reflecting semantic nesting tolerances."""
        ci, cj = obj_i.category, obj_j.category
        pair_set = {ci, cj}
        if (pair_set & {"Chair", "Pier_Stool"}) and (pair_set & {"Table", "Cabinet_Shelf_Desk"}):
            return 0.15, 0.08
        if pair_set == {"Bed", "Cabinet_Shelf_Desk"}:
            return 0.25, 0.06
        if ci == "Cabinet_Shelf_Desk" and cj == "Cabinet_Shelf_Desk":
            return 0.40, 0.05
        return 1.0, 0.01
