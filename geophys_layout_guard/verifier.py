"""<2ms deterministic geometry, non-rectangular polygon OOB, SAT collision, and floor-support verifier."""

from __future__ import annotations

import time
from typing import List, Tuple

import numpy as np

from .geometry import check_room_polygon_oob, check_walkability, obb_xy_footprint, obb_world_corners, sat_obb_penetration
from .schema import CanonicalObject, CanonicalScene, GateReport, PluginConfig, SemanticRoleClassifier


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    """Compute weighted median for 1D arrays."""
    order = np.argsort(values)
    v_s = values[order]
    w_s = weights[order]
    cum = np.cumsum(w_s)
    cutoff = 0.5 * float(np.sum(w_s))
    idx = int(np.searchsorted(cum, cutoff))
    idx = min(idx, len(v_s) - 1)
    return float(v_s[idx])


def _effective_size_and_height(obj: CanonicalObject, cfg: PluginConfig) -> Tuple[np.ndarray, float, float]:
    """Return (core_size_for_sat, alpha, world_z_height) in canonical Z-up."""
    if obj.is_cubic_proxy:
        s = float(np.max(obj.size))
        alpha = 1.0 if obj.support_role == "ceiling_or_wall" else cfg.alpha_cat.get(obj.category, 1.0)
        if obj.support_role == "ceiling_or_wall":
            core = np.array([0.85 * s, 0.85 * s, 0.85 * s], dtype=np.float64)
        elif obj.support_role == "floor_rigid":
            core = np.array([0.82 * s, 0.82 * s, 0.95 * s], dtype=np.float64)
        else:
            core = np.array([0.70 * s, 0.70 * s, alpha * s], dtype=np.float64)
        return core, alpha, s

    h_z = float(np.sum(np.abs(obj.rot_mat[2, :]) * obj.size))
    return obj.size.copy(), 1.0, h_z


def verify_incremental(candidate: CanonicalObject, scene_ctx: CanonicalScene, cfg: PluginConfig) -> GateReport:
    """Fast <2ms check for placing a single CanonicalObject into an existing CanonicalScene."""
    t0 = time.perf_counter()
    corners = obb_world_corners(candidate.center, candidate.rot_mat, candidate.size)

    if scene_ctx.room is not None:
        is_oob, oob_pen, xy_area, z_viol = check_room_polygon_oob(corners, scene_ctx.room)
    else:
        is_oob, oob_pen, xy_area, z_viol = False, 0.0, 0.0, 0.0

    ha = 0.5 * candidate.size
    max_sat = 0.0
    pairs_strict: List[Tuple[int, int]] = []
    pairs_tol: List[Tuple[int, int]] = []
    for idx, eg in enumerate(scene_ctx.objects):
        pen = sat_obb_penetration(
            candidate.center,
            candidate.rot_mat,
            ha,
            eg.center,
            eg.rot_mat,
            0.5 * eg.size,
        )
        if pen > 0.0:
            pairs_strict.append((len(scene_ctx.objects), idx))
            if pen > cfg.collision_tol_m:
                pairs_tol.append((len(scene_ctx.objects), idx))
            if pen > max_sat:
                max_sat = pen

    floor_float_count = 0
    floor_float_rate = 0.0
    if cfg.enforce_floor_in_gate and candidate.support_role == "floor_rigid":
        z_ref = scene_ctx.room.z_min if scene_ctx.room is not None else 0.0
        z_bot = float(np.min(corners[:, 2]))
        if abs(z_bot - z_ref) > cfg.floor_float_tol_m:
            floor_float_count = 1
            floor_float_rate = 1.0

    col_strict = len(pairs_strict) > 0
    col_tol = len(pairs_tol) > 0
    floor_bad = cfg.enforce_floor_in_gate and floor_float_count > 0

    walkway_ok = True
    walkway_sev = False
    nav_area = 0.0
    nav_comps = 1
    if cfg.enable_walkability_gate and scene_ctx.room is not None:
        cand_fp = obb_xy_footprint(corners, fallback_center=candidate.center)
        ex_fps = [
            obb_xy_footprint(obb_world_corners(eg.center, eg.rot_mat, eg.size), fallback_center=eg.center)
            for eg in scene_ctx.objects
        ]
        walkway_ok, walkway_sev, nav_area, nav_comps = check_walkability(
            cand_fp, ex_fps, scene_ctx.room.floor_polygon, min_radius_m=cfg.min_walkway_radius_m
        )

    passed_strict = (not is_oob) and (not col_strict) and (not floor_bad) and (walkway_ok if cfg.enable_walkability_gate else True)
    passed_tol = (not is_oob) and (not col_tol) and (not floor_bad) and (walkway_ok if cfg.enable_walkability_gate else True)
    if cfg.strict_0cm_gate:
        passed_tol = passed_strict

    dt_ms = (time.perf_counter() - t0) * 1000.0

    return GateReport(
        syntax_valid=True,
        syntax_error=None,
        oob=is_oob,
        oob_penetration_m=oob_pen,
        xy_outside_area_m2=xy_area,
        z_violation_m=z_viol,
        collision_strict=col_strict,
        collision_tol=col_tol,
        max_sat_penetration_m=max_sat,
        colliding_pairs=pairs_tol,
        floor_float_count=floor_float_count,
        floor_float_rate=floor_float_rate,
        walkway_acceptable=walkway_ok,
        walkway_severed=walkway_sev,
        navigable_area_m2=nav_area,
        navigable_components=nav_comps,
        passed=passed_tol,
        passed_strict=passed_strict,
        cpu_verify_ms=dt_ms,
    )


def verify_whole_scene(scene: CanonicalScene, cfg: PluginConfig) -> GateReport:
    """Verify full-scene OOB, pairwise SAT collisions, and optional semantic floor support."""
    t0 = time.perf_counter()
    objs = scene.objects
    n = len(objs)
    if n == 0:
        return GateReport(
            syntax_valid=True,
            oob=False,
            oob_penetration_m=0.0,
            xy_outside_area_m2=0.0,
            z_violation_m=0.0,
            collision_strict=False,
            collision_tol=False,
            max_sat_penetration_m=0.0,
            passed=True,
            passed_strict=True,
            cpu_verify_ms=(time.perf_counter() - t0) * 1000.0,
        )

    is_oob_any = False
    max_oob_pen = 0.0
    total_xy_area = 0.0
    total_z_viol = 0.0
    if scene.room is not None:
        for obj in objs:
            corners = obb_world_corners(obj.center, obj.rot_mat, obj.size)
            oob_i, pen_i, area_i, zv_i = check_room_polygon_oob(corners, scene.room)
            is_oob_any = is_oob_any or oob_i
            if pen_i > max_oob_pen:
                max_oob_pen = pen_i
            total_xy_area += area_i
            total_z_viol += zv_i

    core_sizes: List[np.ndarray] = []
    alphas = np.ones(n, dtype=np.float64)
    heights = np.zeros(n, dtype=np.float64)
    for i, obj in enumerate(objs):
        core, alpha, h_z = _effective_size_and_height(obj, cfg)
        core_sizes.append(core)
        alphas[i] = alpha
        heights[i] = h_z

    max_sat = 0.0
    pairs_strict: List[Tuple[int, int]] = []
    pairs_tol: List[Tuple[int, int]] = []
    for i in range(n):
        ci, Ri, hi = objs[i].center, objs[i].rot_mat, 0.5 * core_sizes[i]
        for j in range(i + 1, n):
            cj, Rj, hj = objs[j].center, objs[j].rot_mat, 0.5 * core_sizes[j]
            raw_pen = sat_obb_penetration(ci, Ri, hi, cj, Rj, hj)
            if objs[i].is_cubic_proxy or objs[j].is_cubic_proxy:
                _, slack = SemanticRoleClassifier.pair_collision_policy(objs[i], objs[j])
                pen = max(0.0, raw_pen - slack)
            else:
                pen = raw_pen
            if pen > 0.0:
                pairs_strict.append((i, j))
                if pen > cfg.collision_tol_m:
                    pairs_tol.append((i, j))
                if pen > max_sat:
                    max_sat = pen

    floor_float_count = 0
    floor_float_rate = 0.0
    floor_indices = [i for i, o in enumerate(objs) if o.support_role != "ceiling_or_wall"]
    if floor_indices:
        cand_bots = np.array(
            [objs[i].center[2] - 0.5 * alphas[i] * heights[i] for i in floor_indices],
            dtype=np.float64,
        )
        cand_w = np.array(
            [2.5 if objs[i].support_role == "floor_rigid" else 1.0 for i in floor_indices],
            dtype=np.float64,
        )
        floor_z_hat = weighted_median(cand_bots, cand_w)
        n_floor_checked = 0
        for idx_k, i in enumerate(floor_indices):
            obj = objs[i]
            raw_z_bot = float(obj.center[2] - 0.5 * heights[i])
            if obj.support_role == "floor_soft" and (raw_z_bot - floor_z_hat) > 0.25:
                continue  # skip high wall-mounted units
            n_floor_checked += 1
            if abs(cand_bots[idx_k] - floor_z_hat) > cfg.floor_float_tol_m:
                floor_float_count += 1
        floor_float_rate = float(floor_float_count / max(n_floor_checked, 1))

    col_strict = len(pairs_strict) > 0
    col_tol = len(pairs_tol) > 0
    floor_bad = cfg.enforce_floor_in_gate and floor_float_count > 0
    dt_ms = (time.perf_counter() - t0) * 1000.0

    return GateReport(
        syntax_valid=True,
        syntax_error=None,
        oob=is_oob_any,
        oob_penetration_m=max_oob_pen,
        xy_outside_area_m2=total_xy_area,
        z_violation_m=total_z_viol,
        collision_strict=col_strict,
        collision_tol=col_tol,
        max_sat_penetration_m=max_sat,
        colliding_pairs=pairs_tol,
        floor_float_count=floor_float_count,
        floor_float_rate=floor_float_rate,
        passed=(not is_oob_any) and (not col_tol) and (not floor_bad),
        passed_strict=(not is_oob_any) and (not col_strict) and (not floor_bad),
        cpu_verify_ms=dt_ms,
    )
