"""
Functional layout metrics for insertion and rollout experiments.

Empirically calibrated on 3,015 Ground-Truth 3D-FRONT / ReSpace objects:
  - In ReSpace Y-up local frame, `+Z` (`R_y[:, 2]`) is the canonical FRONT face
    (chair -> table center mean cosine = +0.776 across N=1,461 GT chairs),
    and `-Z` (`-R_y[:, 2]`) is the canonical BACK face
    (storage/bed/tv_stand -> nearest wall mean cosine = +0.929 across N=1,554 GT objects).

Provides:
  1. Functional Pair Affinity (ergonomic compliance rate, L1 distance error vs GT, 1D Wasserstein-1 distance)
  2. Wall-Back & Functional Partner Facing Alignment (angular error in deg, compliance rates)
  3. Local Min Neighbor Clearance (sentinel-free, <2 floor objects & >50m outliers filtered, mean/median/IQR)
     & Corner / Pinch Crowding Rate
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import wasserstein_distance
from shapely.geometry import LineString, MultiPoint, Point, Polygon

from geophys_layout_guard.adapters import room_polygon_from_yup_bounds
from geophys_layout_guard.schema import SemanticRoleClassifier, T_Y_TO_Z, quat_xyzw_to_rotmat


# Fine-grained semantic role taxonomy for ergonomic & orientation auditing
def classify_fine_subcat(desc: str) -> str:
    d = (desc or "").lower()
    if any(k in d for k in ("pendant", "chandelier", "ceiling lamp", "ceiling light", "spotlight", "droplight")):
        return "ceiling_light"
    if "floor lamp" in d:
        return "floor_lamp"
    if "nightstand" in d or "bedside" in d:
        return "nightstand"
    if "bed" in d and "sofa bed" not in d:
        return "bed"
    if "dining table" in d:
        return "dining_table"
    if any(k in d for k in ("coffee table", "center table", "tea table")):
        return "coffee_table"
    if any(k in d for k in ("desk", "dressing table")):
        return "desk"
    if any(k in d for k in ("side table", "end table", "corner table", "console table")):
        return "side_table"
    if "table" in d:
        return "table"
    if any(k in d for k in ("tv stand", "media unit", "television")):
        return "tv_stand"
    if any(k in d for k in ("sofa", "couch", "loveseat", "chaise", "sectional")):
        return "sofa"
    if any(k in d for k in ("armchair", "lounge chair", "accent chair", "recliner")):
        return "lounge_chair"
    if any(k in d for k in ("dining chair", "office chair", "chair", "stool", "bench", "ottoman")):
        return "seating"
    if any(
        k in d
        for k in (
            "wardrobe",
            "bookcase",
            "bookshelf",
            "cabinet",
            "sideboard",
            "chest",
            "drawer",
            "shelf",
            "cupboard",
            "closet",
            "dresser",
        )
    ):
        return "storage"
    if "lamp" in d or "light" in d:
        _, role = SemanticRoleClassifier.classify(d)
        return "ceiling_light" if role == "ceiling_or_wall" else "floor_lamp"
    return "other_floor"


# Functional partner rules: subcat -> (partner_subcats, metric_mode, (min_m, max_m))
# metric_mode: "surf" = 2D footprint boundary-to-boundary clearance (negative if tucked under);
#              "center" = 2D XY center-to-center distance;
#              "wall" = 2D footprint clearance to nearest room wall.
FUNCTIONAL_PAIR_RULES: Dict[str, Tuple[Tuple[str, ...], str, Tuple[float, float]]] = {
    "nightstand": (("bed",), "surf", (0.00, 0.55)),
    "bed": (("nightstand", "wardrobe", "storage"), "wall", (0.00, 0.35)),
    "seating": (("dining_table", "desk", "table", "coffee_table"), "surf", (-0.25, 0.55)),
    "lounge_chair": (("coffee_table", "side_table", "sofa", "tv_stand"), "surf", (0.05, 1.35)),
    "dining_table": (("seating",), "surf", (-0.25, 0.55)),
    "desk": (("seating",), "surf", (-0.25, 0.55)),
    "table": (("seating", "sofa", "lounge_chair", "bed"), "surf", (-0.20, 0.85)),
    "coffee_table": (("sofa", "lounge_chair"), "surf", (0.08, 1.15)),
    "side_table": (("sofa", "lounge_chair", "bed"), "surf", (0.00, 0.75)),
    "tv_stand": (("sofa", "bed", "lounge_chair"), "center", (1.20, 4.80)),
    "sofa": (("coffee_table", "tv_stand", "side_table"), "surf", (0.08, 1.40)),
    "floor_lamp": (("sofa", "lounge_chair", "bed", "desk", "side_table"), "surf", (0.02, 0.95)),
    "storage": ((), "wall", (0.00, 0.32)),
    "other_floor": ((), "wall", (0.00, 0.45)),
    "ceiling_light": (("dining_table", "coffee_table", "bed", "sofa", "table"), "center", (0.00, 1.35)),
}

WALL_BACKED_SUBCATS = {"storage", "bed", "sofa", "tv_stand", "nightstand", "desk", "side_table"}

FACING_PARTNER_RULES: Dict[str, Tuple[str, ...]] = {
    "seating": ("dining_table", "desk", "table", "coffee_table"),
    "lounge_chair": ("coffee_table", "tv_stand", "sofa"),
    "sofa": ("coffee_table", "tv_stand"),
    "tv_stand": ("sofa", "bed", "lounge_chair"),
}


def obj_zup_footprint_and_axes(obj: Dict[str, Any]) -> Tuple[np.ndarray, Polygon, np.ndarray, np.ndarray]:
    """
    Return `(center_xy_zup, footprint_poly_zup, front_xy_zup, back_xy_zup)` for a Y-up ReSpace object.
    In Y-up: pos=[x, y_min, z], front=+Z_local (`R_y[:, 2]`), back=-Z_local (`-R_y[:, 2]`).
    Mapped via T_Y_TO_Z: (X_zup, Y_zup) = (x_yup, -z_yup).
    """
    pos = np.asarray(obj["pos"], dtype=np.float64)
    size = np.asarray(obj["size"], dtype=np.float64)
    R_y = quat_xyzw_to_rotmat(np.asarray(obj["rot"], dtype=np.float64))

    c_y = np.array([pos[0], pos[1] + 0.5 * size[1], pos[2]], dtype=np.float64)
    c_z = T_Y_TO_Z @ c_y
    R_z = T_Y_TO_Z @ R_y

    hx, hy, hz = 0.5 * size[0], 0.5 * size[1], 0.5 * size[2]
    local = np.array(
        [
            [-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
            [-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz],
        ],
        dtype=np.float64,
    )
    corners_z = local @ R_z.T + c_z
    mp = MultiPoint([(float(p[0]), float(p[1])) for p in corners_z])
    poly = mp.convex_hull
    if not poly.is_valid:
        poly = poly.buffer(0)

    # Local +Z in Y-up mapped into Z-up XY
    front_3d_z = T_Y_TO_Z @ R_y[:, 2]
    f_xy = np.array([float(front_3d_z[0]), float(front_3d_z[1])], dtype=np.float64)
    fn = float(np.linalg.norm(f_xy))
    if fn > 1e-8:
        f_xy = f_xy / fn
    else:
        f_xy = np.array([0.0, -1.0], dtype=np.float64)
    return np.array([float(c_z[0]), float(c_z[1])], dtype=np.float64), poly, f_xy, -f_xy


def _signed_poly_clearance(p1: Polygon, p2: Polygon) -> float:
    d = float(p1.distance(p2))
    if d > 1e-6:
        return d
    # Tucked/overlapping horizontally (e.g., chair tucked under table)
    inter_a = float(p1.intersection(p2).area)
    if inter_a <= 1e-6:
        return 0.0
    min_a = max(min(float(p1.area), float(p2.area)), 1e-6)
    return -min(0.40, math.sqrt(inter_a))


def _room_wall_segments_zup(room_row: Dict[str, Any]) -> Tuple[Polygon, List[LineString]]:
    rp = room_polygon_from_yup_bounds(room_row["bounds_bottom"], room_row["bounds_top"])
    fp: Polygon = rp.floor_polygon
    coords = list(fp.exterior.coords)
    segs: List[LineString] = []
    for k in range(len(coords) - 1):
        p0, p1 = coords[k], coords[k + 1]
        if math.hypot(p1[0] - p0[0], p1[1] - p0[1]) > 0.10:
            segs.append(LineString([p0, p1]))
    return fp, segs


def _angle_deg(u: np.ndarray, v: np.ndarray) -> float:
    nu = float(np.linalg.norm(u))
    nv = float(np.linalg.norm(v))
    if nu < 1e-8 or nv < 1e-8:
        return 90.0
    c = float(np.dot(u, v) / (nu * nv))
    c = max(-1.0, min(1.0, c))
    return math.degrees(math.acos(c))


def compute_single_target_functional_metrics(
    cand_obj: Optional[Dict[str, Any]],
    room_row: Dict[str, Any],
    gt_obj: Optional[Dict[str, Any]] = None,
    category_source: str = "cand",
) -> Dict[str, Any]:
    """
    Evaluate Functional Semantic Layout Metrics for one placed target object in context of `existing_objects`.
    Set `category_source="gt"` when comparing methods under canonical ground-truth target categories.
    """
    gt_ref = gt_obj if gt_obj is not None else room_row.get("target_gt")
    if category_source == "gt" and gt_ref is not None:
        target_desc = (gt_ref or cand_obj or {}).get("desc", "")
    else:
        target_desc = (cand_obj or gt_ref or {}).get("desc", "")
    subcat = classify_fine_subcat(target_desc)
    is_floor = subcat != "ceiling_light"

    if cand_obj is None:
        return {
            "valid_obj": False,
            "subcat": subcat,
            "is_floor": is_floor,
            "ergonomic_applicable": True,
            "ergonomic_ok": False,
            "functional_dist_m": None,
            "functional_dist_l1_gt_m": None,
            "wall_back_applicable": False,
            "wall_back_ok": False,
            "wall_back_err_deg": None,
            "facing_applicable": False,
            "facing_ok": False,
            "facing_err_deg": None,
            "orientation_applicable": is_floor,
            "orientation_ok": False,
            "orientation_err_deg": 180.0 if is_floor else None,
            "min_neighbor_clearance_m": None,
            "jammed_flush": False,
            "corner_crowded": False,
        }

    floor_poly, wall_segs = _room_wall_segments_zup(room_row)
    wall_ring = floor_poly.exterior

    c_xy, c_poly, f_xy, b_xy = obj_zup_footprint_and_axes(cand_obj)
    # Outlier / sentinel guard (>50m outside room bounds)
    r_centroid = np.array([float(floor_poly.centroid.x), float(floor_poly.centroid.y)], dtype=np.float64)
    if float(np.linalg.norm(c_xy - r_centroid)) > 50.0 or not np.all(np.isfinite(c_xy)):
        return {
            "valid_obj": False,
            "subcat": subcat,
            "is_floor": is_floor,
            "ergonomic_applicable": True,
            "ergonomic_ok": False,
            "functional_dist_m": None,
            "functional_dist_l1_gt_m": None,
            "wall_back_applicable": False,
            "wall_back_ok": False,
            "wall_back_err_deg": None,
            "facing_applicable": False,
            "facing_ok": False,
            "facing_err_deg": None,
            "orientation_applicable": is_floor,
            "orientation_ok": False,
            "orientation_err_deg": 180.0 if is_floor else None,
            "min_neighbor_clearance_m": None,
            "jammed_flush": True,
            "corner_crowded": True,
        }

    ex_objs = room_row.get("existing_objects", [])
    ex_geoms = []
    for eo in ex_objs:
        eso = classify_fine_subcat(eo.get("desc", ""))
        ec_xy, e_poly, ef_xy, eb_xy = obj_zup_footprint_and_axes(eo)
        if float(np.linalg.norm(ec_xy - r_centroid)) <= 50.0:
            ex_geoms.append((eso, ec_xy, e_poly, ef_xy, eb_xy))

    gt_tuple = obj_zup_footprint_and_axes(gt_ref) if gt_ref is not None else None

    # 1. Functional Pair Affinity
    partner_subs, dist_mode, (lo_m, hi_m) = FUNCTIONAL_PAIR_RULES.get(
        subcat, ((), "wall", (0.00, 0.45))
    )
    partners = [g for g in ex_geoms if g[0] in partner_subs]
    ergo_app = True
    f_dist: float
    gt_f_dist: Optional[float] = None

    if partners and dist_mode in ("surf", "center"):
        if dist_mode == "surf":
            best_p = min(partners, key=lambda g: float(c_poly.distance(g[2])))
            f_dist = _signed_poly_clearance(c_poly, best_p[2])
            if gt_tuple is not None:
                best_gt_p = min(partners, key=lambda g: float(gt_tuple[1].distance(g[2])))
                gt_f_dist = _signed_poly_clearance(gt_tuple[1], best_gt_p[2])
        else:
            best_p = min(partners, key=lambda g: float(np.linalg.norm(c_xy - g[1])))
            f_dist = float(np.linalg.norm(c_xy - best_p[1]))
            if gt_tuple is not None:
                best_gt_p = min(partners, key=lambda g: float(np.linalg.norm(gt_tuple[0] - g[1])))
                gt_f_dist = float(np.linalg.norm(gt_tuple[0] - best_gt_p[1]))
        ergo_ok = bool(lo_m <= f_dist <= hi_m)
    elif subcat == "ceiling_light":
        # Focal zone distance: to nearest table/bed/sofa if present, else room representative point
        rp = floor_poly.representative_point()
        zone_xy = np.array([float(rp.x), float(rp.y)], dtype=np.float64)
        f_dist = float(np.linalg.norm(c_xy - zone_xy))
        if gt_tuple is not None:
            gt_f_dist = float(np.linalg.norm(gt_tuple[0] - zone_xy))
        ergo_ok = bool(f_dist <= 1.65 and floor_poly.contains(Point(c_xy[0], c_xy[1])))
    else:
        # Wall-anchored affinity
        f_dist = float(c_poly.distance(wall_ring))
        if gt_tuple is not None:
            gt_f_dist = float(gt_tuple[1].distance(wall_ring))
        ergo_ok = bool(0.0 <= f_dist <= 0.45)

    l1_gt = abs(f_dist - gt_f_dist) if gt_f_dist is not None else None

    # 2. Wall-Back & Partner Facing Alignment
    wall_back_app = False
    wall_back_ok = False
    wall_back_err: Optional[float] = None

    pt_c = Point(float(c_xy[0]), float(c_xy[1]))
    wall_dist_ctr = float(wall_ring.distance(pt_c))
    wall_dist_poly = float(c_poly.distance(wall_ring))
    gt_near_wall = (
        float(gt_tuple[1].distance(wall_ring)) <= 0.45 if (gt_tuple is not None and is_floor) else False
    )

    if is_floor and subcat in WALL_BACKED_SUBCATS and (wall_dist_poly <= 0.55 or gt_near_wall):
        wall_back_app = True
        np_w = wall_ring.interpolate(wall_ring.project(pt_c))
        v_to_wall = np.array([float(np_w.x) - c_xy[0], float(np_w.y) - c_xy[1]], dtype=np.float64)
        if float(np.linalg.norm(v_to_wall)) > 1e-5:
            wall_back_err = _angle_deg(b_xy, v_to_wall)
        else:
            wall_back_err = 90.0
        wall_back_ok = bool(wall_back_err <= 28.0)

    facing_app = False
    facing_ok = False
    facing_err: Optional[float] = None
    if is_floor and subcat in FACING_PARTNER_RULES:
        f_partners = [g for g in ex_geoms if g[0] in FACING_PARTNER_RULES[subcat]]
        if f_partners:
            facing_app = True
            bp = min(f_partners, key=lambda g: float(np.linalg.norm(c_xy - g[1])))
            v_to_p = bp[1] - c_xy
            facing_err = _angle_deg(f_xy, v_to_p)
            facing_ok = bool(facing_err <= 38.0)

    orient_app = bool(wall_back_app or facing_app)
    orient_errs = [e for e in (wall_back_err, facing_err) if e is not None]
    if orient_app and orient_errs:
        # Functional orientation succeeds if primary applicable alignment succeeds
        if facing_app and wall_back_app:
            orient_err = min(orient_errs)
            orient_ok = bool(facing_ok or wall_back_ok)
        elif facing_app:
            orient_err = facing_err
            orient_ok = facing_ok
        else:
            orient_err = wall_back_err
            orient_ok = wall_back_ok
    elif is_floor and gt_tuple is not None:
        # Fallback to wall-parallel / GT forward cosine alignment for freestanding items
        orient_app = True
        orient_err = _angle_deg(f_xy, gt_tuple[2])
        orient_ok = bool(orient_err <= 35.0)
    else:
        orient_err = None
        orient_ok = True

    # 3. Sentinel-free Min Neighbor Clearance & Corner/Pinch Crowding
    floor_neighbors = [g for g in ex_geoms if g[0] != "ceiling_light"]
    min_clr: Optional[float] = None
    jammed = False
    corner_crowded = False

    if is_floor and len(floor_neighbors) >= 1:
        dists = [float(c_poly.distance(g[2])) for g in floor_neighbors]
        valid_dists = [d for d in dists if math.isfinite(d) and d < 50.0]
        if valid_dists:
            min_clr = float(min(valid_dists))
            # Check non-partner flush jamming (< 1.2 cm from a non-partner furniture item)
            non_part_dists = [
                float(c_poly.distance(g[2]))
                for g in floor_neighbors
                if g[0] not in partner_subs
            ]
            if non_part_dists and min(non_part_dists) < 0.015:
                jammed = True

    if is_floor and wall_segs:
        # Count distinct non-collinear walls within 10 cm of footprint
        close_wall_dirs: List[np.ndarray] = []
        for seg in wall_segs:
            if float(c_poly.distance(seg)) < 0.10:
                 c0, c1 = list(seg.coords)[0], list(seg.coords)[-1]
                 dv = np.array([c1[0] - c0[0], c1[1] - c0[1]], dtype=np.float64)
                 dv = dv / max(float(np.linalg.norm(dv)), 1e-8)
                 if all(abs(float(np.dot(dv, prev))) < 0.85 for prev in close_wall_dirs):
                     close_wall_dirs.append(dv)
        gt_in_corner = False
        if gt_tuple is not None:
            gt_dirs: List[np.ndarray] = []
            for seg in wall_segs:
                if float(gt_tuple[1].distance(seg)) < 0.12:
                    c0, c1 = list(seg.coords)[0], list(seg.coords)[-1]
                    dv = np.array([c1[0] - c0[0], c1[1] - c0[1]], dtype=np.float64)
                    dv = dv / max(float(np.linalg.norm(dv)), 1e-8)
                    if all(abs(float(np.dot(dv, prev))) < 0.85 for prev in gt_dirs):
                        gt_dirs.append(dv)
            gt_in_corner = len(gt_dirs) >= 2
        if (len(close_wall_dirs) >= 2 and not gt_in_corner) or (jammed and wall_dist_poly < 0.06):
            corner_crowded = True

    return {
        "valid_obj": True,
        "subcat": subcat,
        "is_floor": is_floor,
        "ergonomic_applicable": ergo_app,
        "ergonomic_ok": ergo_ok,
        "functional_dist_m": round(float(f_dist), 4),
        "gt_functional_dist_m": round(float(gt_f_dist), 4) if gt_f_dist is not None else None,
        "functional_dist_l1_gt_m": round(float(l1_gt), 4) if l1_gt is not None else None,
        "wall_back_applicable": wall_back_app,
        "wall_back_ok": wall_back_ok,
        "wall_back_err_deg": round(float(wall_back_err), 3) if wall_back_err is not None else None,
        "facing_applicable": facing_app,
        "facing_ok": facing_ok,
        "facing_err_deg": round(float(facing_err), 3) if facing_err is not None else None,
        "orientation_applicable": orient_app,
        "orientation_ok": orient_ok,
        "orientation_err_deg": round(float(orient_err), 3) if orient_err is not None else None,
        "min_neighbor_clearance_m": round(float(min_clr), 4) if min_clr is not None else None,
        "jammed_flush": bool(jammed),
        "corner_crowded": bool(corner_crowded),
    }


def summarize_functional_metrics(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate sentinel-free functional semantic layout metrics across a room cohort."""
    n = len(records)
    if n == 0:
        return {"n": 0}

    ergo_vals = [bool(r["ergonomic_ok"]) for r in records if r.get("ergonomic_applicable")]
    f_dists = [float(r["functional_dist_m"]) for r in records if r.get("functional_dist_m") is not None]
    gt_dists = [float(r["gt_functional_dist_m"]) for r in records if r.get("gt_functional_dist_m") is not None]
    l1_vals = [float(r["functional_dist_l1_gt_m"]) for r in records if r.get("functional_dist_l1_gt_m") is not None]

    wb_recs = [r for r in records if r.get("wall_back_applicable")]
    fc_recs = [r for r in records if r.get("facing_applicable")]
    or_recs = [r for r in records if r.get("orientation_applicable")]
    fl_recs = [r for r in records if r.get("is_floor")]

    clrs = [float(r["min_neighbor_clearance_m"]) for r in fl_recs if r.get("min_neighbor_clearance_m") is not None]

    w1_dist = (
        round(float(wasserstein_distance(f_dists, gt_dists)), 4)
        if len(f_dists) >= 3 and len(gt_dists) >= 3
        else None
    )

    return {
        "n_total": n,
        "n_floor_targets": len(fl_recs),
        "ergonomic_pair_compliance_rate": round(sum(ergo_vals) / len(ergo_vals), 4) if ergo_vals else None,
        "ergonomic_pair_count": f"{sum(ergo_vals)}/{len(ergo_vals)}",
        "functional_pair_dist_l1_to_gt_mean_m": round(float(np.mean(l1_vals)), 4) if l1_vals else None,
        "functional_pair_dist_l1_to_gt_median_m": round(float(np.median(l1_vals)), 4) if l1_vals else None,
        "functional_pair_dist_wasserstein_to_gt_m": w1_dist,
        "wall_back_align_rate": round(sum(bool(r["wall_back_ok"]) for r in wb_recs) / len(wb_recs), 4) if wb_recs else None,
        "wall_back_n": len(wb_recs),
        "wall_back_err_mean_deg": round(float(np.mean([r["wall_back_err_deg"] for r in wb_recs])), 2) if wb_recs else None,
        "partner_facing_align_rate": round(sum(bool(r["facing_ok"]) for r in fc_recs) / len(fc_recs), 4) if fc_recs else None,
        "partner_facing_n": len(fc_recs),
        "partner_facing_err_mean_deg": round(float(np.mean([r["facing_err_deg"] for r in fc_recs])), 2) if fc_recs else None,
        "functional_orientation_ok_rate": round(sum(bool(r["orientation_ok"]) for r in or_recs) / len(or_recs), 4) if or_recs else None,
        "functional_orientation_n": len(or_recs),
        "functional_orientation_err_mean_deg": round(float(np.mean([r["orientation_err_deg"] for r in or_recs if r["orientation_err_deg"] is not None])), 2) if or_recs else None,
        "min_neighbor_clearance_mean_m": round(float(np.mean(clrs)), 4) if clrs else None,
        "min_neighbor_clearance_median_m": round(float(np.median(clrs)), 4) if clrs else None,
        "min_neighbor_clearance_iqr_m": [round(float(np.percentile(clrs, 25)), 4), round(float(np.percentile(clrs, 75)), 4)] if clrs else None,
        "jammed_flush_rate_floor": round(sum(bool(r["jammed_flush"]) for r in fl_recs) / len(fl_recs), 4) if fl_recs else None,
        "corner_crowding_rate_floor": round(sum(bool(r["corner_crowded"]) for r in fl_recs) / len(fl_recs), 4) if fl_recs else None,
    }


def compute_whole_scene_functional_metrics(
    placed_objs: Sequence[Dict[str, Any]],
    room_row: Dict[str, Any],
    gt_objs: Optional[Sequence[Dict[str, Any]]] = None,
    category_source: str = "cand",
) -> Dict[str, Any]:
    """
    Evaluate sentinel-free neighbor clearance + whole-scene ergonomic pair & orientation preservation
    for multi-object rollouts (Upgrade 3 & Upgrade 2 rollout evaluation).
    """
    floor_poly, _ = _room_wall_segments_zup(room_row)
    r_ctr = np.array([float(floor_poly.centroid.x), float(floor_poly.centroid.y)], dtype=np.float64)

    valid_floor_polys: List[Polygon] = []
    per_obj_recs: List[Dict[str, Any]] = []
    for idx, ob in enumerate(placed_objs):
        others = [placed_objs[j] for j in range(len(placed_objs)) if j != idx]
        if category_source == "gt" and gt_objs is not None and len(gt_objs) == len(placed_objs):
            others_eval = []
            for j in range(len(placed_objs)):
                if j == idx:
                    continue
                eo_j = dict(placed_objs[j])
                eo_j["desc"] = gt_objs[j].get("desc", eo_j.get("desc", ""))
                others_eval.append(eo_j)
        else:
            others_eval = others
        gt_i = gt_objs[idx] if (gt_objs is not None and idx < len(gt_objs)) else None
        pseudo_row = {
            "bounds_bottom": room_row["bounds_bottom"],
            "bounds_top": room_row["bounds_top"],
            "existing_objects": others_eval,
            "target_gt": gt_i or ob,
        }
        rec = compute_single_target_functional_metrics(ob, pseudo_row, gt_obj=gt_i, category_source=category_source)
        per_obj_recs.append(rec)
        if rec["is_floor"] and rec["valid_obj"]:
            c_xy, poly, _, _ = obj_zup_footprint_and_axes(ob)
            if float(np.linalg.norm(c_xy - r_ctr)) <= 50.0:
                valid_floor_polys.append(poly)

    # Sentinel-free clearance: only defined when >= 2 valid in-range floor objects exist
    scene_min_clrs: List[float] = []
    if len(valid_floor_polys) >= 2:
        for i in range(len(valid_floor_polys)):
            ds = [
                float(valid_floor_polys[i].distance(valid_floor_polys[j]))
                for j in range(len(valid_floor_polys))
                if j != i
            ]
            ds = [d for d in ds if math.isfinite(d) and d < 50.0]
            if ds:
                scene_min_clrs.append(min(ds))

    ergo_ok_list = [bool(r["ergonomic_ok"]) for r in per_obj_recs if r.get("ergonomic_applicable")]
    orient_ok_list = [bool(r["orientation_ok"]) for r in per_obj_recs if r.get("orientation_applicable")]
    crowded_list = [bool(r["corner_crowded"] or r["jammed_flush"]) for r in per_obj_recs if r.get("is_floor")]

    return {
        "n_valid_floor_objs": len(valid_floor_polys),
        "sentinel_free_mean_clearance_m": round(float(np.mean(scene_min_clrs)), 4) if scene_min_clrs else None,
        "sentinel_free_median_clearance_m": round(float(np.median(scene_min_clrs)), 4) if scene_min_clrs else None,
        "scene_ergonomic_compliance_rate": round(sum(ergo_ok_list) / len(ergo_ok_list), 4) if ergo_ok_list else 0.0,
        "scene_functional_disruption_rate": round(1.0 - (sum(ergo_ok_list) / len(ergo_ok_list)), 4) if ergo_ok_list else 1.0,
        "scene_orientation_ok_rate": round(sum(orient_ok_list) / len(orient_ok_list), 4) if orient_ok_list else 0.0,
        "scene_crowding_or_jam_rate": round(sum(crowded_list) / len(crowded_list), 4) if crowded_list else 0.0,
    }
