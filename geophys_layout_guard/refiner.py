"""Stage-2 whole-scene semantic-uncertainty refiner and incremental polygon projection fallback."""

from __future__ import annotations

import math
import time
from typing import List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize
from shapely.geometry import Point, Polygon
from shapely.ops import nearest_points, unary_union

from .geometry import (
    UNIT_CORNERS,
    obb_world_corners,
    obb_xy_footprint,
    polygon_barrier_pen_and_grad,
    precompute_pair_sat_constants,
    smooth_sat_pen_and_grad,
)
from .schema import (
    T_Y_TO_Z,
    T_Z_TO_Y,
    CanonicalObject,
    CanonicalScene,
    GateReport,
    PluginConfig,
    SemanticRoleClassifier,
    quat_xyzw_to_rotmat,
    rotmat_to_quat_xyzw,
    rotmat_to_rotvec,
    rotvec_to_rotmat,
)
from .verifier import verify_incremental, weighted_median


def estimate_draw_stats(draws: List[CanonicalScene]) -> Tuple[CanonicalScene, Optional[np.ndarray]]:
    """
    Compute coordinate-wise median scene (center, size, sign-aligned rotvec) and per-object
    per-axis empirical std `sigma_xyz` of shape (N, 3) across K >= 2 draws.
    """
    if not draws:
        raise ValueError("draws must be non-empty")
    base = draws[0].copy()
    n = len(base.objects)
    if n == 0 or len(draws) < 2:
        return base, None

    valid_draws = [d for d in draws if len(d.objects) == n]
    if len(valid_draws) < 2:
        return base, None

    centers = np.array([[o.center for o in d.objects] for d in valid_draws], dtype=np.float64)  # (K, N, 3)
    sizes = np.array([[o.size for o in d.objects] for d in valid_draws], dtype=np.float64)      # (K, N, 3)
    med_centers = np.median(centers, axis=0)
    med_sizes = np.median(sizes, axis=0)
    sigma_xyz = np.std(centers, axis=0, ddof=1)

    for i, obj in enumerate(base.objects):
        r0 = rotmat_to_rotvec(valid_draws[0].objects[i].rot_mat)
        rvecs = []
        for d in valid_draws:
            rv = rotmat_to_rotvec(d.objects[i].rot_mat)
            if float(np.dot(rv, r0)) < 0.0 and float(np.linalg.norm(rv)) > math.pi - 0.5:
                angle = float(np.linalg.norm(rv))
                rv = -rv / max(angle, 1e-8) * (2.0 * math.pi - angle)
            rvecs.append(rv)
        med_rvec = np.median(np.array(rvecs, dtype=np.float64), axis=0)

        obj.center = med_centers[i].copy()
        obj.size = med_sizes[i].copy()
        obj.rot_mat = rotvec_to_rotmat(med_rvec)
        obj.sigma_xyz = sigma_xyz[i].copy()
        if obj.is_cubic_proxy:
            obj.metadata["native_scale"] = float(np.max(obj.size))
            obj.metadata["native_rot"] = [float(v) for v in med_rvec.tolist()]
        else:
            obj.metadata.pop("native_rot", None)
            obj.metadata.pop("native_scale", None)
            obj.metadata.pop("native_rot_xyzw", None)

    return base, sigma_xyz


def refine_whole_scene(
    scene: CanonicalScene,
    cfg: PluginConfig,
    sigma_xyz: Optional[np.ndarray] = None,
) -> Tuple[CanonicalScene, float]:
    """
    Unified L-BFGS-B whole-scene refiner merging:
    - Exp 1 semantic support hierarchy (rigid floor snap, soft aspect band, ceiling preservation)
    - Exp 1 inverse-variance uncertainty weighting from K-draw empirical spread
    - Exp 3 differentiable non-rectangular RoomPolygon containment barrier (when room is present)
    Locked objects remain fixed (`grad[locked] = 0`).
    """
    t0 = time.perf_counter()
    n = len(scene.objects)
    if n == 0:
        return scene.copy(), (time.perf_counter() - t0) * 1000.0

    objs = scene.objects
    P0 = np.array([o.center for o in objs], dtype=np.float64)
    R_list = [o.rot_mat for o in objs]
    locked_mask = np.array([o.locked for o in objs], dtype=bool)
    active_mask = ~locked_mask

    if not np.any(active_mask):
        return scene.copy(), (time.perf_counter() - t0) * 1000.0

    # Assemble sigma_xyz from argument or object fields
    if sigma_xyz is None and all(o.sigma_xyz is not None for o in objs):
        sigma_xyz = np.array([o.sigma_xyz for o in objs], dtype=np.float64)

    if cfg.use_uncertainty and sigma_xyz is not None:
        eps_var = 0.015 ** 2
        raw_w = 1.0 / (np.asarray(sigma_xyz, dtype=np.float64) ** 2 + eps_var)
        norm_factor = float(np.median(raw_w))
        W_anchor = np.clip(raw_w / max(norm_factor, 1e-8), 0.15, 12.0)
    else:
        W_anchor = np.ones((n, 3), dtype=np.float64)

    # Determine effective vertical span and semantic aspect band
    heights = np.zeros(n, dtype=np.float64)
    alphas = np.ones(n, dtype=np.float64)
    a_mins = np.ones(n, dtype=np.float64)
    a_maxs = np.ones(n, dtype=np.float64)
    for i, ob in enumerate(objs):
        if ob.is_cubic_proxy:
            h = float(np.max(ob.size))
            heights[i] = h
            if ob.support_role == "ceiling_or_wall":
                alphas[i] = 1.0
                a_mins[i], a_maxs[i] = 1.0, 1.0
            else:
                alphas[i] = cfg.alpha_cat.get(ob.category, 1.0)
                a_mins[i], a_maxs[i] = cfg.alpha_band.get(ob.category, (0.95, 1.02))
        else:
            h = float(np.sum(np.abs(ob.rot_mat[2, :]) * ob.size))
            heights[i] = h
            alphas[i] = 1.0
            a_mins[i], a_maxs[i] = 1.0, 1.0

    if cfg.use_support_hierarchy:
        floor_indices = [i for i, ob in enumerate(objs) if ob.support_role != "ceiling_or_wall"]
        if floor_indices:
            cand_bots = np.array(
                [P0[i, 2] - 0.5 * alphas[i] * heights[i] for i in floor_indices],
                dtype=np.float64,
            )
            cand_w = np.array([W_anchor[i, 2] for i in floor_indices], dtype=np.float64)
            for k, i in enumerate(floor_indices):
                if objs[i].support_role == "floor_rigid":
                    cand_w[k] *= 2.5
            floor_z_hat = weighted_median(cand_bots, cand_w)
        elif scene.room is not None:
            floor_z_hat = float(scene.room.z_min)
        else:
            floor_z_hat = float(np.min(P0[:, 2] - 0.5 * heights))

        eff_s_vecs: List[np.ndarray] = []
        for i, ob in enumerate(objs):
            if ob.is_cubic_proxy:
                s = heights[i]
                if ob.support_role == "ceiling_or_wall":
                    eff_s_vecs.append(np.array([0.85 * s, 0.85 * s, 0.85 * s], dtype=np.float64))
                elif ob.support_role == "floor_rigid":
                    eff_s_vecs.append(np.array([0.82 * s, 0.82 * s, 0.95 * s], dtype=np.float64))
                else:
                    eff_s_vecs.append(np.array([0.70 * s, 0.70 * s, alphas[i] * s], dtype=np.float64))
            else:
                eff_s_vecs.append(ob.size.copy())

        pair_data = precompute_pair_sat_constants(R_list, eff_s_vecs)
        pair_weights: List[float] = []
        pair_margins: List[float] = []
        for i, j, _, _ in pair_data:
            if objs[i].is_cubic_proxy or objs[j].is_cubic_proxy:
                pw, pm = SemanticRoleClassifier.pair_collision_policy(objs[i], objs[j])
            else:
                pw, pm = 1.0, -0.01
            pair_weights.append(pw)
            pair_margins.append(pm)

        z_low = floor_z_hat + 0.5 * a_mins * heights
        z_high = floor_z_hat + 0.5 * a_maxs * heights
        is_rigid_floor = np.array(
            [active_mask[i] and (ob.support_role == "floor_rigid") for i, ob in enumerate(objs)],
            dtype=bool,
        )
        is_soft_floor = np.array(
            [
                active_mask[i]
                and (ob.support_role == "floor_soft")
                and ((P0[i, 2] - 0.5 * heights[i] - floor_z_hat) <= 0.25)
                for i, ob in enumerate(objs)
            ],
            dtype=bool,
        )
        target_z_rigid = floor_z_hat + 0.5 * alphas * heights
    else:
        floor_z_hat = float(scene.room.z_min) if scene.room is not None else float(np.min(P0[:, 2] - 0.5 * heights))
        s_vecs = [np.repeat(heights[i], 3) if objs[i].is_cubic_proxy else objs[i].size.copy() for i in range(n)]
        pair_data = precompute_pair_sat_constants(R_list, s_vecs)
        pair_weights = [1.0] * len(pair_data)
        pair_margins = [0.0] * len(pair_data)
        z_low = floor_z_hat + 0.5 * heights
        z_high = z_low
        is_rigid_floor = active_mask.copy()
        is_soft_floor = np.zeros(n, dtype=bool)
        target_z_rigid = z_low

    local_corner_offsets = [
        (UNIT_CORNERS * objs[i].size[None, :]) @ objs[i].rot_mat.T for i in range(n)
    ]

    has_non_cubic = any(not o.is_cubic_proxy for o in objs)
    lam_anchor = 1.0
    lam_floor_rigid = 5.0
    lam_floor_band = 5.0
    if not cfg.use_support_hierarchy:
        lam_col = 8.0
    elif has_non_cubic:
        lam_col = 24.0
    else:
        lam_col = 6.0
    lam_poly = cfg.polygon_barrier_weight if scene.room is not None else 0.0

    def obj_and_grad(x: np.ndarray) -> Tuple[float, np.ndarray]:
        P = x.reshape(n, 3)
        diff0 = P - P0
        loss = lam_anchor * float(np.sum(W_anchor * (diff0 * diff0)))
        grad = 2.0 * lam_anchor * W_anchor * diff0

        if np.any(is_rigid_floor):
            dz_r = P[is_rigid_floor, 2] - target_z_rigid[is_rigid_floor]
            loss += lam_floor_rigid * float(np.sum(dz_r * dz_r))
            grad[is_rigid_floor, 2] += 2.0 * lam_floor_rigid * dz_r

        if np.any(is_soft_floor):
            z_s = P[is_soft_floor, 2]
            zl = z_low[is_soft_floor]
            zh = z_high[is_soft_floor]
            viol = np.where(z_s < zl, z_s - zl, np.where(z_s > zh, z_s - zh, 0.0))
            loss += lam_floor_band * float(np.sum(viol * viol))
            grad[is_soft_floor, 2] += 2.0 * lam_floor_band * viol

        col_l, col_g = smooth_sat_pen_and_grad(P, pair_data, pair_weights, pair_margins)
        loss += lam_col * col_l
        grad += lam_col * col_g

        if scene.room is not None and lam_poly > 0.0:
            poly_l, poly_g = polygon_barrier_pen_and_grad(
                P,
                local_corner_offsets,
                scene.room,
                active_mask,
                margin_m=0.01,
            )
            loss += lam_poly * poly_l
            grad += lam_poly * poly_g

        if np.any(locked_mask):
            grad[locked_mask] = 0.0
        return loss, grad.reshape(-1)

    res = minimize(
        obj_and_grad,
        P0.reshape(-1),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 120, "ftol": 1e-8},
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    P_opt = res.x.reshape(n, 3)

    out_scene = scene.copy()
    for i, ob in enumerate(out_scene.objects):
        if active_mask[i]:
            ob.center = P_opt[i].copy()
        if sigma_xyz is not None:
            ob.sigma_xyz = sigma_xyz[i].copy()
    return out_scene, elapsed_ms


def _extract_poly_seeds(geom: object, max_parts: int = 8) -> List[Tuple[float, float]]:
    """Extract interior representative points and centroids from largest Polygon components."""
    polys: List[Polygon] = []
    if hasattr(geom, "is_empty") and not geom.is_empty:
        gtype = getattr(geom, "geom_type", "")
        if gtype == "Polygon":
            polys.append(geom)  # type: ignore[arg-type]
        elif gtype in ("MultiPolygon", "GeometryCollection"):
            for sub in geom.geoms:  # type: ignore[attr-defined]
                if getattr(sub, "geom_type", "") == "Polygon" and not sub.is_empty:
                    polys.append(sub)
    polys.sort(key=lambda p: float(p.area), reverse=True)
    pts: List[Tuple[float, float]] = []
    for p in polys[:max_parts]:
        if float(p.area) < 0.02:
            continue
        rp = p.representative_point()
        pts.append((float(rp.x), float(rp.y)))
        ct = p.centroid
        if p.contains(ct):
            pts.append((float(ct.x), float(ct.y)))
    return pts


def _quantize_for_native(cand: CanonicalObject) -> CanonicalObject:
    """Apply exact native 4-decimal pos / 5-decimal quat round-trip so strict checks match serialized output."""
    q = cand.copy()
    if q.metadata.get("native_axis_up") == "y":
        c_y = T_Z_TO_Y @ q.center
        s = q.size
        pos_y = np.array(
            [round(float(c_y[0]), 4), round(float(c_y[1] - 0.5 * s[1]), 4), round(float(c_y[2]), 4)],
            dtype=np.float64,
        )
        c_y_rt = np.array([pos_y[0], pos_y[1] + 0.5 * s[1], pos_y[2]], dtype=np.float64)
        q.center = T_Y_TO_Z @ c_y_rt
        if "native_rot_xyzw" in q.metadata:
            r_xyzw = [round(float(v), 5) for v in q.metadata["native_rot_xyzw"]]
        else:
            R_y = T_Z_TO_Y @ q.rot_mat
            r_xyzw = [round(float(v), 5) for v in rotmat_to_quat_xyzw(R_y).tolist()]
            q.metadata["native_rot_xyzw"] = r_xyzw
        q.rot_mat = T_Y_TO_Z @ quat_xyzw_to_rotmat(np.asarray(r_xyzw, dtype=np.float64))
    else:
        q.center = np.round(q.center, 4)
    return q


def _discrete_yaw_candidates(
    orig_rot: np.ndarray,
    room_poly: Optional[Polygon],
    enable_discrete: bool,
) -> List[Tuple[np.ndarray, float]]:
    """
    Generate `(R_cand, angle_penalty)` starting with identity (0 deg), then +/-90, 180 deg,
    plus longest room wall-tangent alignments when `enable_discrete` is True.
    """
    out: List[Tuple[np.ndarray, float]] = [(orig_rot.copy(), 0.0)]
    if not enable_discrete:
        return out

    def _rz(theta: float) -> np.ndarray:
        c, s = math.cos(theta), math.sin(theta)
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    for deg in (90.0, -90.0, 180.0):
        rad = math.radians(deg)
        out.append((_rz(rad) @ orig_rot, 0.06 * (1.0 - math.cos(rad))))

    if room_poly is not None:
        coords = list(room_poly.exterior.coords)
        edges = []
        for k in range(len(coords) - 1):
            dx = float(coords[k + 1][0] - coords[k][0])
            dy = float(coords[k + 1][1] - coords[k][1])
            length = math.hypot(dx, dy)
            if length > 0.35:
                edges.append((length, math.atan2(dy, dx)))
        edges.sort(key=lambda t: t[0], reverse=True)
        # Current local X axis azimuth in Z-up XY
        cur_ang = math.atan2(float(orig_rot[1, 0]), float(orig_rot[0, 0]))
        seen_angs = [0.0, math.pi / 2.0, -math.pi / 2.0, math.pi]
        for _, wall_ang in edges[:4]:
            for offset in (0.0, 0.5 * math.pi, math.pi, -0.5 * math.pi):
                d_ang = math.atan2(math.sin(wall_ang + offset - cur_ang), math.cos(wall_ang + offset - cur_ang))
                if all(abs(math.atan2(math.sin(d_ang - s), math.cos(d_ang - s))) > 0.08 for s in seen_angs):
                    seen_angs.append(d_ang)
                    out.append((_rz(d_ang) @ orig_rot, 0.06 * (1.0 - math.cos(d_ang))))
    return out


def project_incremental_object(
    candidate: CanonicalObject,
    scene_ctx: CanonicalScene,
    cfg: PluginConfig,
    sigma_xyz: Optional[np.ndarray] = None,
    mu_xyz: Optional[np.ndarray] = None,
    cov_xyz: Optional[np.ndarray] = None,
) -> Tuple[CanonicalObject, GateReport, float]:
    """
    Deterministic constrained SE(2) MAP projection fallback in canonical Z-up coordinates.
    - Semantic-safe Z clamping (preserves ceiling/wall elevation unless outside ceiling/floor envelope)
    - Empirical prior (mu_hat, Sigma_hat) Mahalanobis displacement under full-covariance shrinkage,
      diagonal variance, or equal Euclidean distance (`cfg.map_metric_mode`)
    - Free-space interior pocket seeding + discrete {0, +/-90, 180, wall-tangent} yaw search + Powell
    - Post-quantization strict 0cm + walkability verification; rigid fixed-size by default unless
      `cfg.allow_scale_shrink` is explicitly enabled
    """
    t0 = time.perf_counter()
    orig_center = candidate.center.copy()
    orig_size = candidate.size.copy()
    orig_rot = candidate.rot_mat.copy()

    h_z = float(np.sum(np.abs(orig_rot[2, :]) * orig_size))
    z_center = float(orig_center[2])
    if scene_ctx.room is not None:
        z_min_obj = z_center - 0.5 * h_z
        if z_min_obj < scene_ctx.room.z_min:
            z_center = scene_ctx.room.z_min + 0.5 * h_z
        if z_center + 0.5 * h_z > scene_ctx.room.z_max + 0.05:
            z_center = max(scene_ctx.room.z_min + 0.5 * h_z, scene_ctx.room.z_max - 0.5 * h_z)

    metric_mode = getattr(cfg, "map_metric_mode", "full_cov")
    if (not cfg.use_uncertainty) or metric_mode == "equal":
        ref_xy = np.array([float(orig_center[0]), float(orig_center[1])], dtype=np.float64)
        P_norm = np.eye(2, dtype=np.float64)
    else:
        ref_xy = (
            np.array([float(mu_xyz[0]), float(mu_xyz[1])], dtype=np.float64)
            if mu_xyz is not None
            else np.array([float(orig_center[0]), float(orig_center[1])], dtype=np.float64)
        )
        eps_m2 = max(float(getattr(cfg, "cov_reg_eps_m2", 0.0004)), 1e-6)
        if cov_xyz is not None and metric_mode == "full_cov":
            C2 = np.array(cov_xyz[:2, :2], dtype=np.float64)
            C2 = 0.5 * (C2 + C2.T)
            eigvals, eigvecs = np.linalg.eigh(C2)
            eigvals = np.maximum(eigvals, eps_m2)
            C2_spd = (eigvecs * eigvals[None, :]) @ eigvecs.T
            det_c = max(float(np.linalg.det(C2_spd)), eps_m2 * eps_m2)
            P_norm = np.linalg.inv(C2_spd) * math.sqrt(det_c)
        else:
            if cov_xyz is not None:
                vx = max(float(cov_xyz[0, 0]), eps_m2)
                vy = max(float(cov_xyz[1, 1]), eps_m2)
            elif sigma_xyz is not None:
                vx = max(float(sigma_xyz[0]) ** 2 + eps_m2, eps_m2)
                vy = max(float(sigma_xyz[1]) ** 2 + eps_m2, eps_m2)
            else:
                vx, vy = 1.0, 1.0
            inv_vx = 1.0 / vx
            inv_vy = 1.0 / vy
            gmean = math.sqrt(inv_vx * inv_vy)
            wx = float(np.clip(inv_vx / max(gmean, 1e-6), 0.15, 6.0))
            wy = float(np.clip(inv_vy / max(gmean, 1e-6), 0.15, 6.0))
            P_norm = np.diag([wx, wy])

    margin_poly = max(cfg.polygon_margin_m, cfg.projection_safety_margin_m)
    if scene_ctx.room is not None:
        safe_poly = scene_ctx.room.floor_polygon.buffer(-margin_poly)
        if safe_poly.is_empty or not safe_poly.is_valid:
            safe_poly = scene_ctx.room.floor_polygon
        room_poly = scene_ctx.room.floor_polygon
    else:
        safe_poly = None
        room_poly = None

    def _is_vr_ok(vr: GateReport) -> bool:
        return vr.passed_strict if cfg.strict_0cm_gate else vr.passed

    def eval_candidate(
        x: float,
        y: float,
        rot_cand: np.ndarray,
        rot_pen: float,
        scale_xy: float = 1.0,
        exact_roundtrip: bool = False,
    ) -> Tuple[float, GateReport, CanonicalObject]:
        cand = candidate.copy()
        cand.size = np.array(
            [
                round(float(orig_size[0] * scale_xy), 4),
                round(float(orig_size[1]), 4) if cand.metadata.get("native_axis_up") == "y" else round(float(orig_size[1] * scale_xy), 4),
                round(float(orig_size[2] * scale_xy), 4) if cand.metadata.get("native_axis_up") == "y" else round(float(orig_size[2]), 4),
            ],
            dtype=np.float64,
        )
        cand.center = np.array([round(float(x), 4), round(float(y), 4), float(z_center)], dtype=np.float64)
        cand.rot_mat = rot_cand.copy()
        cand.metadata["scale_xy_applied"] = float(scale_xy)
        if np.max(np.abs(rot_cand - orig_rot)) > 1e-6:
            cand.metadata.pop("native_rot_xyzw", None)
            cand.metadata.pop("native_rot", None)

        if exact_roundtrip:
            cand = _quantize_for_native(cand)
            vr = verify_incremental(cand, scene_ctx, cfg)
            vr_pad = vr
        else:
            vr = verify_incremental(cand, scene_ctx, cfg)
            if cfg.projection_safety_margin_m > 0.0:
                pad_cand = cand.copy()
                pad = 2.0 * cfg.projection_safety_margin_m
                pad_cand.size = cand.size + np.array(
                    [pad, 0.0 if cand.metadata.get("native_axis_up") == "y" else pad, pad if cand.metadata.get("native_axis_up") == "y" else 0.0],
                    dtype=np.float64,
                )
                vr_pad = verify_incremental(pad_cand, scene_ctx, cfg)
            else:
                vr_pad = vr
        vr.scale_xy_applied = float(scale_xy)

        d_xy = np.array([x - float(ref_xy[0]), y - float(ref_xy[1])], dtype=np.float64)
        disp = math.sqrt(max(0.0, float(d_xy @ P_norm @ d_xy)))
        shrink_pen = 5.0 * (1.0 - scale_xy)
        walk_pen = 2.5 if vr.walkway_severed else 0.0
        pad_pen = 5.0 * vr_pad.oob_penetration_m + 5.0 * vr_pad.max_sat_penetration_m + (0.05 if not _is_vr_ok(vr_pad) else 0.0)
        cost = (
            1000.0 * vr.oob_penetration_m
            + 1000.0 * vr.max_sat_penetration_m
            + (0.5 if not _is_vr_ok(vr) else 0.0)
            + pad_pen
            + walk_pen
            + 0.05 * disp
            + rot_pen
            + shrink_pen
        )
        return cost, vr, cand

    ox, oy = float(orig_center[0]), float(orig_center[1])
    seeds: List[Tuple[float, float]] = [(float(ref_xy[0]), float(ref_xy[1])), (ox, oy)]
    if safe_poly is not None and room_poly is not None:
        p_ref = Point(float(ref_xy[0]), float(ref_xy[1]))
        if not safe_poly.contains(p_ref):
            _, p_in = nearest_points(p_ref, safe_poly)
            seeds.append((float(p_in.x), float(p_in.y)))
        p_orig = Point(ox, oy)
        if not safe_poly.contains(p_orig):
            _, p_in_o = nearest_points(p_orig, safe_poly)
            seeds.append((float(p_in_o.x), float(p_in_o.y)))
        rep = safe_poly.representative_point()
        seeds.append((float(rep.x), float(rep.y)))

        # Free-space pocket seeds (crucial for tight or non-rectangular dense rooms)
        try:
            ex_fps = [
                obb_xy_footprint(obb_world_corners(eg.center, eg.rot_mat, eg.size), fallback_center=eg.center)
                for eg in scene_ctx.objects
            ]
            free_poly = safe_poly.difference(unary_union(ex_fps)) if ex_fps else safe_poly
            seeds.extend(_extract_poly_seeds(free_poly, max_parts=8))
            min_dim = float(min(orig_size[0], orig_size[2] if candidate.metadata.get("native_axis_up") == "y" else orig_size[1]))
            er_r = max(0.08, min(0.35, 0.4 * min_dim))
            seeds.extend(_extract_poly_seeds(free_poly.buffer(-er_r), max_parts=6))
        except Exception:
            free_poly = safe_poly

        cx0, cy0 = seeds[2] if len(seeds) > 2 and not safe_poly.contains(p_ref) else (float(ref_xy[0]), float(ref_xy[1]))
        for r in (0.10, 0.25, 0.45, 0.70, 1.00, 1.40, 1.90):
            for k in range(8):
                ang = 2.0 * math.pi * k / 8.0
                px = cx0 + r * math.cos(ang)
                py = cy0 + r * math.sin(ang)
                if room_poly.contains(Point(px, py)):
                    seeds.append((px, py))
        minx, miny, maxx, maxy = room_poly.bounds
        for gx in np.linspace(minx + 0.12, maxx - 0.12, 8):
            for gy in np.linspace(miny + 0.12, maxy - 0.12, 8):
                if room_poly.contains(Point(float(gx), float(gy))):
                    seeds.append((float(gx), float(gy)))
    else:
        for r in (0.10, 0.25, 0.45, 0.70, 1.00, 1.40, 1.90):
            for k in range(8):
                ang = 2.0 * math.pi * k / 8.0
                seeds.append((float(ref_xy[0]) + r * math.cos(ang), float(ref_xy[1]) + r * math.sin(ang)))

    # Deduplicate close seeds (2cm grid) for speed
    dedup_seeds: List[Tuple[float, float]] = []
    seen_grid = set()
    for sx, sy in seeds:
        gk = (round(sx * 50.0), round(sy * 50.0))
        if gk not in seen_grid:
            seen_grid.add(gk)
            dedup_seeds.append((sx, sy))

    rot_cands = _discrete_yaw_candidates(orig_rot, room_poly, cfg.enable_discrete_rot_search)

    best_cost = float("inf")
    best_vr: Optional[GateReport] = None
    best_cand: Optional[CanonicalObject] = None
    best_xy = (float(ref_xy[0]), float(ref_xy[1]))
    best_rot = orig_rot
    best_rot_pen = 0.0

    local_opt = getattr(cfg, "incremental_local_optimizer", "Powell")
    opt_options = (
        {"maxiter": 65, "xtol": 0.008, "ftol": 1e-4}
        if local_opt == "Powell"
        else {"maxiter": 65, "xatol": 0.008, "fatol": 1e-4}
    )

    def _search_rot(rot_cand: np.ndarray, rot_pen: float, scale_xy: float, seed_list: List[Tuple[float, float]]) -> Tuple[float, GateReport, CanonicalObject, Tuple[float, float]]:
        lc_best = float("inf")
        lvr: Optional[GateReport] = None
        lcand: Optional[CanonicalObject] = None
        lxy = seed_list[0]
        for sx, sy in seed_list:
            c, vr, cand = eval_candidate(sx, sy, rot_cand, rot_pen, scale_xy, exact_roundtrip=False)
            if c < lc_best:
                lc_best, lvr, lcand, lxy = c, vr, cand, (sx, sy)
        assert lvr is not None and lcand is not None
        if (not _is_vr_ok(lvr)) or (lvr.max_sat_penetration_m > 0.0) or (lvr.oob_penetration_m > 0.0):
            def local_obj(vec: np.ndarray) -> float:
                c, _, _ = eval_candidate(float(vec[0]), float(vec[1]), rot_cand, rot_pen, scale_xy, exact_roundtrip=False)
                return c

            res = minimize(
                local_obj,
                x0=np.array(lxy, dtype=np.float64),
                method=local_opt,
                options=opt_options,
            )
            c2, vr2, cand2 = eval_candidate(float(res.x[0]), float(res.x[1]), rot_cand, rot_pen, scale_xy, exact_roundtrip=True)
            if c2 < lc_best:
                lc_best, lvr, lcand, lxy = c2, vr2, cand2, (float(res.x[0]), float(res.x[1]))
        else:
            c2, vr2, cand2 = eval_candidate(lxy[0], lxy[1], rot_cand, rot_pen, scale_xy, exact_roundtrip=True)
            lc_best, lvr, lcand = c2, vr2, cand2
        return lc_best, lvr, lcand, lxy

    # Phase 1: Try original orientation (0 deg) at scale 1.0
    c0, vr0, cand0, xy0 = _search_rot(orig_rot, 0.0, 1.0, dedup_seeds)
    best_cost, best_vr, best_cand, best_xy = c0, vr0, cand0, xy0

    # Phase 2: Try discrete 90-deg & wall-tangent rotations if 0 deg failed OR displaced far (>0.65m)
    if (not _is_vr_ok(best_vr)) or best_cost > 0.08:
        for r_cand, r_pen in rot_cands[1:]:
            cr, vrr, candr, xyr = _search_rot(r_cand, r_pen, 1.0, dedup_seeds)
            if (_is_vr_ok(vrr) and not _is_vr_ok(best_vr)) or (
                _is_vr_ok(vrr) == _is_vr_ok(best_vr) and cr < best_cost
            ):
                best_cost, best_vr, best_cand, best_xy = cr, vrr, candr, xyr
                best_rot, best_rot_pen = r_cand, r_pen
            if _is_vr_ok(best_vr) and best_cost < 0.12:
                break

    # Phase 3: Optional engineering XY scale shrink (0.90, 0.85, 0.80) ONLY when explicitly enabled
    if getattr(cfg, "allow_scale_shrink", False) and best_vr is not None and not _is_vr_ok(best_vr):
        top_rots = rot_cands[:4]
        for sc in (0.90, 0.85, 0.80):
            for r_cand, r_pen in top_rots:
                cs, vrs, cands, xys = _search_rot(r_cand, r_pen, sc, [best_xy] + dedup_seeds[:24])
                if (_is_vr_ok(vrs) and not _is_vr_ok(best_vr)) or (
                    _is_vr_ok(vrs) == _is_vr_ok(best_vr) and cs < best_cost
                ):
                    best_cost, best_vr, best_cand, best_xy = cs, vrs, cands, xys
                if _is_vr_ok(best_vr):
                    break
            if _is_vr_ok(best_vr):
                break

    assert best_cand is not None and best_vr is not None
    if sigma_xyz is not None:
        best_cand.sigma_xyz = sigma_xyz.copy()
    proj_ms = (time.perf_counter() - t0) * 1000.0
    return best_cand, best_vr, proj_ms
