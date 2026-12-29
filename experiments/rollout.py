"""Shared strict box evaluator, fallback proposal and batched sampling."""
from __future__ import annotations
from itertools import combinations
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from shapely.geometry import Polygon
from geophys_layout_guard import PluginConfig, ReSpaceAdapter, verify_incremental
from geophys_layout_guard.adapters import room_polygon_from_yup_bounds
from geophys_layout_guard.geometry import check_walkability, exact_obb_intersection_volume, obb_world_corners, obb_xy_footprint
from geophys_layout_guard.schema import (T_Y_TO_Z, TRAIN_CATEGORY_PRIORS_YUP, CanonicalObject,
                                         CanonicalScene, SemanticRoleClassifier)
from compute_spatial_metrics import _obj_zup_geom


def _safe_fallback_canonical(
    target_desc: str,
    ctx: CanonicalScene,
    target_size: Optional[List[float]] = None,
) -> CanonicalObject:
    cat, role = SemanticRoleClassifier.classify(target_desc)
    if target_size is not None and len(target_size) == 3:
        sx, sy, sz = float(target_size[0]), float(target_size[1]), float(target_size[2])
    else:
        sx, sy, sz = TRAIN_CATEGORY_PRIORS_YUP.get(cat, (0.6, 0.8, 0.6))
    if ctx.room is not None:
        rp = ctx.room.floor_polygon.representative_point()
        cx, cy = float(rp.x), float(rp.y)
        z_min = float(ctx.room.z_min)
    else:
        cx, cy, z_min = 0.0, 0.0, 0.0
    cz = z_min + 0.5 * sy
    if role == "ceiling_or_wall" and ctx.room is not None:
        cz = max(z_min + 0.5 * sy, ctx.room.z_max - 0.5 * sy - 0.05)
    return CanonicalObject(
        obj_id="safe_fallback",
        category=cat,
        support_role=role,
        center=np.array([cx, cy, cz], dtype=np.float64),
        size=np.array([sx, sy, sz], dtype=np.float64),
        rot_mat=T_Y_TO_Z.copy(),
        is_cubic_proxy=False,
        locked=False,
        metadata={"native_axis_up": "y", "desc": target_desc, "safe_parse_fallback": True},
    )


def evaluate_full_scene_state(
    objs: List[Dict[str, Any]],
    expected_n: int,
    room_row: Dict[str, Any],
    adapter: ReSpaceAdapter,
    cfg_v2: PluginConfig,
) -> Dict[str, Any]:
    """Compute exact whole-scene polygon OOB, strict pairwise SAT OBB volume, walkability, and clearance."""
    room_poly = room_polygon_from_yup_bounds(room_row["bounds_bottom"], room_row["bounds_top"])
    floor_poly = room_poly.floor_polygon
    floor_area = max(float(floor_poly.area), 1e-6)

    canons = [adapter.obj_to_canonical(o, obj_id=f"obj_{i}", locked=False) for i, o in enumerate(objs)]
    n_placed = len(canons)
    missing = max(0, expected_n - n_placed)

    corners_list = [obb_world_corners(c.center, c.rot_mat, c.size) for c in canons]
    z_spans = [(float(cr[:, 2].min()), float(cr[:, 2].max())) for cr in corners_list]

    n_oob = 0
    oob_area_sum = 0.0
    for c, cr in zip(canons, corners_list):
        # 2D polygon check against floor_poly (consistent with GeoPhysPlugin v2 gate)
        fp = obb_xy_footprint(cr)
        if not fp.is_valid:
            fp = fp.buffer(0)
        outside = float(fp.difference(floor_poly).area)
        if outside > 1e-5:
            n_oob += 1
        oob_area_sum += outside

    n_col_pairs = 0
    total_pen_vol = 0.0
    max_sat_pen = 0.0
    polys: List[Polygon] = []
    for c in canons:
        _, _, poly_z = _obj_zup_geom(adapter.canonical_to_obj(c))
        polys.append(poly_z)

    for i, j in combinations(range(n_placed), 2):
        ci, cj = canons[i], canons[j]
        # Only collide objects whose vertical spans overlap strictly (>0m)
        zi0, zi1 = z_spans[i]
        zj0, zj1 = z_spans[j]
        if min(zi1, zj1) - max(zi0, zj0) <= 0.0:
            continue
        vol = exact_obb_intersection_volume(ci.center, ci.rot_mat, ci.size, cj.center, cj.rot_mat, cj.size)
        if vol > 1e-6:
            n_col_pairs += 1
            total_pen_vol += float(vol)
        # Approximate XY penetration metric for consistency with strict check
        inter_xy = float(polys[i].intersection(polys[j]).area)
        if inter_xy > 1e-6 and vol > 1e-7:
            # Estimate penetration via exact SAT check on pair
            tmp_ctx = CanonicalScene(scene_id="pair", room=room_poly, objects=[ci], metadata={})
            p_vr = verify_incremental(cj, tmp_ctx, cfg_v2)
            if p_vr.max_sat_penetration_m > max_sat_pen:
                max_sat_pen = float(p_vr.max_sat_penetration_m)

    # Walkability check across the entire scene
    if polys:
        walk_ok, walk_sev, nav_area, _ = check_walkability(
            polys[-1], polys[:-1], floor_poly, min_radius_m=cfg_v2.min_walkway_radius_m
        )
    else:
        walk_ok, walk_sev, nav_area = True, False, floor_area

    # Mean nearest-neighbor XY clearance across placed objects
    clearances = []
    for i in range(n_placed):
        dists = [polys[i].distance(polys[j]) for j in range(n_placed) if j != i]
        if dists:
            clearances.append(float(min(dists)))

    strict_valid = (missing == 0) and (n_oob == 0) and (n_col_pairs == 0) and bool(walk_ok)
    return {
        "n_expected": expected_n,
        "n_placed": n_placed,
        "n_missing": missing,
        "all_objects_strict_valid": bool(strict_valid),
        "n_oob_objects": int(n_oob),
        "oob_area_sum_m2": round(oob_area_sum, 5),
        "n_colliding_pairs": int(n_col_pairs),
        "total_pairwise_obb_vol_m3": round(total_pen_vol, 6),
        "max_sat_pen_m": round(max_sat_pen, 5),
        "walkable_ok": bool(walk_ok),
        "walkway_severed": bool(walk_sev),
        "navigable_area_m2": round(float(nav_area), 4),
        "navigable_free_ratio": round(float(nav_area / floor_area), 4),
        "mean_neighbor_clearance_m": round(float(np.mean(clearances)), 4) if clearances else 0.0,
    }


def _batched_sys2_generate(gen: Any, toks: Dict[str, Any], k: int = 3, max_new_tokens: int = 112) -> Tuple[List[str], float]:
    """Generate K System-2 candidates in one batched pass on GPU."""
    import torch

    tokenizer = getattr(gen, "_tokenizer", None) or getattr(gen, "tokenizer", None) or getattr(gen, "_tok", None)
    model = getattr(gen, "_model", None) or getattr(gen, "model", None)
    if tokenizer is None or model is None:
        outs, dt_sum = [], 0.0
        for _ in range(k):
            raw_k, dt_k = gen(toks, do_sample=True, temperature=0.8, top_p=0.95, top_k=50, max_new_tokens=max_new_tokens)
            outs.append(raw_k)
            dt_sum += dt_k
        return outs, dt_sum
    t0 = time.perf_counter()
    prompt_len = int(toks["input_ids"].shape[1])
    with torch.inference_mode():
        out_ids = model.generate(
            input_ids=toks["input_ids"],
            attention_mask=toks["attention_mask"],
            do_sample=True,
            temperature=0.8,
            top_p=0.95,
            top_k=50,
            num_return_sequences=k,
            max_new_tokens=max_new_tokens,
            pad_token_id=151643,
            eos_token_id=151645,
        )
    dt = time.perf_counter() - t0
    texts = [tokenizer.decode(out_ids[i, prompt_len:], skip_special_tokens=True) for i in range(out_ids.shape[0])]
    return texts, dt
