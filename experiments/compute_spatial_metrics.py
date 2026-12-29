"""Paired statistics and coordinate conversion used by the rollout evaluator."""
from __future__ import annotations
import math
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from scipy import stats
from shapely.geometry import MultiPoint, Polygon
from geophys_layout_guard.schema import T_Y_TO_Z, quat_xyzw_to_rotmat


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def exact_mcnemar(a: List[bool], b: List[bool]) -> Dict[str, Any]:
    assert len(a) == len(b)
    n11 = sum(1 for x, y in zip(a, b) if x and y)
    n10 = sum(1 for x, y in zip(a, b) if x and (not y))
    n01 = sum(1 for x, y in zip(a, b) if (not x) and y)
    n00 = sum(1 for x, y in zip(a, b) if (not x) and (not y))
    disc = n10 + n01
    p_val = float(stats.binomtest(min(n10, n01), n=disc, p=0.5, alternative="two-sided").pvalue) if disc > 0 else 1.0
    return {
        "n": len(a),
        "n11": n11,
        "n10_a_only": n10,
        "n01_b_only": n01,
        "n00": n00,
        "discordant": disc,
        "rate_a": round(sum(a) / len(a), 5),
        "rate_b": round(sum(b) / len(b), 5),
        "diff": round((sum(a) - sum(b)) / len(a), 5),
        "p_value": p_val,
    }


def paired_wilcoxon(a: List[Optional[float]], b: List[Optional[float]]) -> Dict[str, Any]:
    pairs = [
        (float(x), float(y)) for x, y in zip(a, b)
        if x is not None and y is not None and math.isfinite(x) and math.isfinite(y)
    ]
    if not pairs:
        return {"n_pairs": 0, "n_nonzero": 0, "mean_diff": 0.0, "median_diff": 0.0, "p_value": 1.0}
    diffs = np.array([x - y for x, y in pairs], dtype=np.float64)
    nz = diffs[np.abs(diffs) > 1e-9]
    if len(nz) < 1:
        return {"n_pairs": len(pairs), "n_nonzero": 0, "mean_diff": 0.0, "median_diff": 0.0, "p_value": 1.0}
    stat, p_val = stats.wilcoxon(nz, alternative="two-sided")
    return {
        "n_pairs": len(pairs),
        "n_nonzero": int(len(nz)),
        "mean_diff": round(float(np.mean(diffs)), 5),
        "median_diff": round(float(np.median(diffs)), 5),
        "stat": float(stat),
        "p_value": float(p_val),
    }


def _obj_zup_geom(obj: Dict[str, Any]) -> Tuple[np.ndarray, float, Polygon]:
    pos = np.asarray(obj["pos"], dtype=np.float64)
    size = np.asarray(obj["size"], dtype=np.float64)
    R_y = quat_xyzw_to_rotmat(np.asarray(obj["rot"], dtype=np.float64))
    c_y = np.array([pos[0], pos[1] + 0.5 * size[1], pos[2]], dtype=np.float64)
    c_z = T_Y_TO_Z @ c_y
    R_z = T_Y_TO_Z @ R_y

    fwd_xy = (R_z @ np.array([0.0, 0.0, 1.0]))[:2]
    if float(np.linalg.norm(fwd_xy)) < 1e-6:
        fwd_xy = (R_z @ np.array([1.0, 0.0, 0.0]))[:2]
    yaw = math.atan2(float(fwd_xy[1]), float(fwd_xy[0]))

    hx, hy, hz = 0.5 * size[0], 0.5 * size[1], 0.5 * size[2]
    corners_local = np.array(
        [
            [-hx, -hy, -hz], [-hx, -hy, hz],
            [ hx, -hy, -hz], [ hx, -hy, hz],
            [ hx,  hy, -hz], [ hx,  hy, hz],
            [-hx,  hy, -hz], [-hx,  hy, hz],
        ],
        dtype=np.float64,
    )
    pts2d = (c_z[None, :] + corners_local @ R_z.T)[:, :2]
    hull = MultiPoint(pts2d).convex_hull
    if hull.geom_type != "Polygon":
        hull = hull.buffer(1e-4)
    return c_z, yaw, hull
