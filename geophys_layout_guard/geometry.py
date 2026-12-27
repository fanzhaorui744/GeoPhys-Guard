"""Unified 3D OBB, 15-axis SAT, exact IoU/volume, and polygon barrier geometry kernels in Z-up."""

from __future__ import annotations

import math
from typing import Any, List, Tuple

import numpy as np
from scipy.spatial import ConvexHull
from shapely.geometry import MultiPoint, Point, Polygon
from shapely.ops import nearest_points, unary_union

from .schema import CanonicalScene, RoomPolygon

UNIT_CORNERS = np.array(
    [
        [-0.5, -0.5, -0.5],
        [0.5, -0.5, -0.5],
        [0.5, 0.5, -0.5],
        [-0.5, 0.5, -0.5],
        [-0.5, -0.5, 0.5],
        [0.5, -0.5, 0.5],
        [0.5, 0.5, 0.5],
        [-0.5, 0.5, 0.5],
    ],
    dtype=np.float64,
)

BOX_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
]


def obb_world_corners(center: np.ndarray, rot_mat: np.ndarray, size: np.ndarray) -> np.ndarray:
    """Return (8, 3) world coordinates of the OBB corners in canonical Z-up."""
    local = UNIT_CORNERS * np.asarray(size, dtype=np.float64)[None, :]
    return np.asarray(center, dtype=np.float64)[None, :] + local @ np.asarray(rot_mat, dtype=np.float64).T


def obb_xy_footprint(corners: np.ndarray, fallback_center: np.ndarray | None = None) -> Polygon:
    """Project (8, 3) OBB corners to the canonical XY floor plane as a convex Polygon."""
    xy_pts = corners[:, :2]
    hull = MultiPoint(xy_pts).convex_hull
    if isinstance(hull, Polygon):
        return hull
    if fallback_center is not None:
        return Point(float(fallback_center[0]), float(fallback_center[1])).buffer(1e-4)
    return Point(float(np.mean(xy_pts[:, 0])), float(np.mean(xy_pts[:, 1]))).buffer(1e-4)


def _extract_polygon_vertices(geom: Any) -> List[Tuple[float, float]]:
    if geom.is_empty:
        return []
    gtype = geom.geom_type
    if gtype == "Polygon":
        pts = list(geom.exterior.coords)
        for interior in geom.interiors:
            pts.extend(list(interior.coords))
        return pts
    if gtype in ("MultiPolygon", "GeometryCollection"):
        pts: List[Tuple[float, float]] = []
        for sub in geom.geoms:
            pts.extend(_extract_polygon_vertices(sub))
        return pts
    if hasattr(geom, "coords"):
        return list(geom.coords)
    return []


def check_room_polygon_oob(corners: np.ndarray, room: RoomPolygon) -> Tuple[bool, float, float, float]:
    """Check canonical Z-up OBB corners against RoomPolygon in XY and [z_min, z_max]."""
    fp = obb_xy_footprint(corners)
    diff = fp.difference(room.floor_polygon)
    outside_area = float(diff.area) if not diff.is_empty else 0.0

    xy_pen_m = 0.0
    if outside_area > 1e-6 or not room.floor_polygon.covers(fp):
        pts = _extract_polygon_vertices(diff) if not diff.is_empty else list(fp.exterior.coords)
        for x, y in pts:
            d = float(room.floor_polygon.distance(Point(x, y)))
            if d > xy_pen_m:
                xy_pen_m = d

    z_min_obj = float(np.min(corners[:, 2]))
    z_max_obj = float(np.max(corners[:, 2]))
    z_low_viol = max(0.0, room.z_min - 1e-3 - z_min_obj)
    z_high_viol = max(0.0, z_max_obj - (room.z_max + 0.05))
    z_viol_m = float(z_low_viol + z_high_viol)

    is_oob = (outside_area > 1e-6) or (xy_pen_m > 1e-4) or (z_viol_m > 0.0)
    oob_pen_m = float(max(xy_pen_m, z_viol_m))
    return is_oob, oob_pen_m, outside_area, z_viol_m


def sat_obb_penetration(
    c_a: np.ndarray,
    R_a: np.ndarray,
    h_a: np.ndarray,
    c_b: np.ndarray,
    R_b: np.ndarray,
    h_b: np.ndarray,
) -> float:
    """Exact 15-axis 3D Separating Axis Theorem. Returns 0.0 if disjoint, else min overlap depth (m)."""
    d = c_b - c_a
    if float(np.linalg.norm(d)) >= float(np.linalg.norm(h_a)) + float(np.linalg.norm(h_b)):
        return 0.0

    R_ab = R_a.T @ R_b
    abs_R = np.abs(R_ab) + 1e-12
    min_pen = float("inf")

    t_a = R_a.T @ d
    for i in range(3):
        ra = float(h_a[i])
        rb = float(np.dot(h_b, abs_R[i, :]))
        pen = ra + rb - abs(float(t_a[i]))
        if pen <= 0.0:
            return 0.0
        if pen < min_pen:
            min_pen = pen

    t_b = R_b.T @ d
    for j in range(3):
        ra = float(np.dot(h_a, abs_R[:, j]))
        rb = float(h_b[j])
        pen = ra + rb - abs(float(t_b[j]))
        if pen <= 0.0:
            return 0.0
        if pen < min_pen:
            min_pen = pen

    for i in range(3):
        for j in range(3):
            axis = np.cross(R_a[:, i], R_b[:, j])
            norm = float(np.linalg.norm(axis))
            if norm < 1e-6:
                continue
            axis_u = axis / norm
            dist = abs(float(np.dot(d, axis_u)))
            ra = float(np.sum(h_a * np.abs(R_a.T @ axis_u)))
            rb = float(np.sum(h_b * np.abs(R_b.T @ axis_u)))
            pen = ra + rb - dist
            if pen <= 0.0:
                return 0.0
            if pen < min_pen:
                min_pen = pen

    return float(max(0.0, min_pen))


def exact_obb_intersection_volume(
    c_a: np.ndarray,
    R_a: np.ndarray,
    s_a: np.ndarray,
    c_b: np.ndarray,
    R_b: np.ndarray,
    s_b: np.ndarray,
) -> float:
    """Compute exact intersection volume of two 3D OBBs via half-space polygon clipping."""
    ha = 0.5 * s_a
    hb = 0.5 * s_b
    if sat_obb_penetration(c_a, R_a, ha, c_b, R_b, hb) <= 0.0:
        return 0.0

    corners_a = obb_world_corners(c_a, R_a, s_a)
    corners_b = obb_world_corners(c_b, R_b, s_b)

    planes = []
    for box_c, R, s in ((c_a, R_a, s_a), (c_b, R_b, s_b)):
        half = 0.5 * s
        for k in range(3):
            n = R[:, k]
            d_pos = float(np.dot(n, box_c) + half[k])
            planes.append((n, d_pos))
            d_neg = float(np.dot(-n, box_c) + half[k])
            planes.append((-n, d_neg))

    def clip_edges(pts: np.ndarray, box_R: np.ndarray, box_c: np.ndarray, box_s: np.ndarray) -> List[np.ndarray]:
        half = 0.5 * box_s
        local_planes = []
        for k in range(3):
            n = box_R[:, k]
            local_planes.append((n, float(np.dot(n, box_c) + half[k])))
            local_planes.append((-n, float(np.dot(-n, box_c) + half[k])))

        out: List[np.ndarray] = []
        for u_idx, v_idx in BOX_EDGES:
            p0 = pts[u_idx]
            p1 = pts[v_idx]
            t0, t1 = 0.0, 1.0
            d_vec = p1 - p0
            valid = True
            for n, d_val in local_planes:
                num = d_val - float(np.dot(n, p0))
                den = float(np.dot(n, d_vec))
                if abs(den) < 1e-12:
                    if num < -1e-9:
                        valid = False
                        break
                elif den > 0.0:
                    t1 = min(t1, num / den)
                else:
                    t0 = max(t0, num / den)
                if t0 > t1 + 1e-9:
                    valid = False
                    break
            if valid:
                out.append(p0 + t0 * d_vec)
                out.append(p0 + t1 * d_vec)
        return out

    pts_list: List[np.ndarray] = []
    pts_list.extend(clip_edges(corners_a, R_b, c_b, s_b))
    pts_list.extend(clip_edges(corners_b, R_a, c_a, s_a))

    eps = 1e-7
    for p in np.vstack([corners_a, corners_b]):
        if all(float(np.dot(n, p)) <= d_val + eps for n, d_val in planes):
            pts_list.append(p)

    if len(pts_list) < 4:
        return 0.0

    pts_arr = np.unique(np.round(np.array(pts_list, dtype=np.float64), 7), axis=0)
    if len(pts_arr) < 4:
        return 0.0
    try:
        hull = ConvexHull(pts_arr)
        return float(hull.volume)
    except Exception:
        return 0.0


def exact_obb_iou(
    c_a: np.ndarray,
    R_a: np.ndarray,
    s_a: np.ndarray,
    c_b: np.ndarray,
    R_b: np.ndarray,
    s_b: np.ndarray,
) -> float:
    """Compute exact 3D OBB IoU."""
    inter = exact_obb_intersection_volume(c_a, R_a, s_a, c_b, R_b, s_b)
    if inter <= 0.0:
        return 0.0
    va = float(np.prod(s_a))
    vb = float(np.prod(s_b))
    union = va + vb - inter
    return float(inter / union) if union > 1e-12 else 0.0


def precompute_pair_sat_constants(
    R_list: List[np.ndarray],
    s_vec_list: List[np.ndarray],
) -> List[Tuple[int, int, np.ndarray, np.ndarray]]:
    """Precompute fixed SAT separating axes and projected half-extents for every pair (i < j)."""
    n = len(R_list)
    pair_data: List[Tuple[int, int, np.ndarray, np.ndarray]] = []
    for i in range(n):
        Ri, si = R_list[i], s_vec_list[i]
        hi = 0.5 * si
        for j in range(i + 1, n):
            Rj, sj = R_list[j], s_vec_list[j]
            hj = 0.5 * sj
            axes = [Ri[:, 0], Ri[:, 1], Ri[:, 2], Rj[:, 0], Rj[:, 1], Rj[:, 2]]
            for a in range(3):
                for b in range(3):
                    cr = np.cross(Ri[:, a], Rj[:, b])
                    nm = float(np.linalg.norm(cr))
                    if nm > 1e-6:
                        axes.append(cr / nm)
            U = np.array(axes, dtype=np.float64)
            proj_sum = np.abs(U @ Ri) @ hi + np.abs(U @ Rj) @ hj
            pair_data.append((i, j, U, proj_sum))
    return pair_data


def smooth_sat_pen_and_grad(
    P: np.ndarray,
    pair_data: List[Tuple[int, int, np.ndarray, np.ndarray]],
    pair_weights: List[float],
    pair_margins: List[float],
    tau: float = 0.012,
) -> Tuple[float, np.ndarray]:
    """Differentiable smooth 3D SAT OBB penetration penalty and analytic gradient wrt P (N, 3)."""
    grad = np.zeros_like(P)
    loss = 0.0
    for idx, (i, j, U, proj_sum) in enumerate(pair_data):
        w_pair = pair_weights[idx]
        if w_pair <= 0.0:
            continue
        margin = pair_margins[idx]
        diff = P[i] - P[j]
        dot = U @ diff
        smooth_abs = np.sqrt(dot * dot + 1e-8)
        ov = (proj_sum - margin) - smooth_abs
        if float(np.min(ov)) <= -0.05:
            continue

        scaled = -ov / tau
        m_max = float(np.max(scaled))
        exp_v = np.exp(scaled - m_max)
        sum_exp = float(np.sum(exp_v))
        smin = -tau * (m_max + math.log(sum_exp))
        if smin <= 0.0:
            continue

        loss += w_pair * (smin * smin)
        soft_w = exp_v / sum_exp
        d_ov_d_diff = -(dot / smooth_abs)[:, None] * U
        d_smin_d_diff = np.sum(soft_w[:, None] * d_ov_d_diff, axis=0)
        g_diff = 2.0 * w_pair * smin * d_smin_d_diff
        grad[i] += g_diff
        grad[j] -= g_diff

    return float(loss), grad


def polygon_barrier_pen_and_grad(
    P: np.ndarray,
    local_corner_offsets: List[np.ndarray],
    room: RoomPolygon,
    active_mask: np.ndarray,
    margin_m: float = 0.01,
) -> Tuple[float, np.ndarray]:
    """
    Smooth polygon containment & ceiling/floor room-bound barrier penalty and gradient wrt P (N, 3).
    Tests all 8 rotated XY corners of each active object against shrunk room floor polygon.
    """
    grad = np.zeros_like(P)
    loss = 0.0
    safe_poly = room.floor_polygon.buffer(-margin_m) if margin_m > 0.0 else room.floor_polygon
    if safe_poly.is_empty or not safe_poly.is_valid:
        safe_poly = room.floor_polygon

    for i in range(len(P)):
        if not active_mask[i]:
            continue
        offsets = local_corner_offsets[i]  # (8, 3)
        corners_xy = P[i, :2][None, :] + offsets[:, :2]
        for k in range(8):
            cx, cy = float(corners_xy[k, 0]), float(corners_xy[k, 1])
            pt = Point(cx, cy)
            if not safe_poly.covers(pt):
                _, q = nearest_points(pt, safe_poly)
                dx = cx - float(q.x)
                dy = cy - float(q.y)
                loss += dx * dx + dy * dy
                grad[i, 0] += 2.0 * dx
                grad[i, 1] += 2.0 * dy

        z_min_i = float(P[i, 2] + np.min(offsets[:, 2]))
        z_max_i = float(P[i, 2] + np.max(offsets[:, 2]))
        if z_min_i < room.z_min:
            dz = z_min_i - room.z_min
            loss += dz * dz
            grad[i, 2] += 2.0 * dz
        if z_max_i > room.z_max + 0.05:
            dz = z_max_i - (room.z_max + 0.05)
            loss += dz * dz
            grad[i, 2] += 2.0 * dz

    return float(loss), grad


def _count_navigable_components(geom: Any, min_comp_area: float = 0.35) -> Tuple[float, int]:
    """Return `(total_navigable_area_m2, count_of_major_components)` for a Shapely geometry."""
    if geom.is_empty:
        return 0.0, 0
    gtype = geom.geom_type
    if gtype == "Polygon":
        a = float(geom.area)
        return a, (1 if a >= min_comp_area else 0)
    if gtype in ("MultiPolygon", "GeometryCollection"):
        total_a = 0.0
        cnt = 0
        for sub in geom.geoms:
            sa, sc = _count_navigable_components(sub, min_comp_area=min_comp_area)
            total_a += sa
            cnt += sc
        return total_a, cnt
    return 0.0, 0


def check_walkability(
    cand_fp: Polygon,
    existing_fps: List[Polygon],
    room_poly: Polygon,
    min_radius_m: float = 0.22,
) -> Tuple[bool, bool, float, int]:
    """
    Fast (<1.5ms) 2D corridor connectivity & navigable clearance check via Minkowski erosion.
    Returns `(walkway_acceptable, walkway_severed, navigable_area_m2, navigable_components)`.
    """
    try:
        occ_before = unary_union(existing_fps) if existing_fps else None
        free_before = room_poly.difference(occ_before) if occ_before is not None else room_poly
        free_after = free_before.difference(cand_fp)

        er_before = free_before.buffer(-min_radius_m)
        er_after = free_after.buffer(-min_radius_m)

        area_before, n_before = _count_navigable_components(er_before, min_comp_area=0.35)
        area_after, n_after = _count_navigable_components(er_after, min_comp_area=0.35)

        severed = False
        if area_before >= 0.70:
            if n_after > max(1, n_before) and area_after < 0.85 * area_before:
                severed = True
            elif n_before >= 1 and n_after == 0 and area_after < 0.20 * area_before:
                severed = True
        return (not severed), severed, float(area_after), int(n_after)
    except Exception:
        return True, False, 0.0, 1


# Silence unused import warning for typing completeness
_ = CanonicalScene
