"""Reproduce the controlled insertion and rollout experiments (8D, 8E, 8F)."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import binomtest, wilcoxon

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from compute_spatial_metrics import _obj_zup_geom, exact_mcnemar, paired_wilcoxon, wilson_ci
from functional_semantics import (
    compute_single_target_functional_metrics,
    compute_whole_scene_functional_metrics,
    summarize_functional_metrics,
)
from geophys_layout_guard import (
    HuggingFaceReSpaceGenerator,
    PluginConfig,
    ReSpaceAdapter,
    verify_incremental,
)
from geophys_layout_guard.refiner import project_incremental_object
from geophys_layout_guard.schema import CanonicalObject, CanonicalScene, GateReport
from rollout import _safe_fallback_canonical, _batched_sys2_generate, evaluate_full_scene_state

ROOT = Path(os.environ.get("GPG_WORK_DIR", REPO / "work")).expanduser().resolve()
EXP4_DIR = ROOT / "experiments" / "exp4_full_670_vlm_eval"
EXP5_DIR = ROOT / "experiments" / "exp5_gpt62sol_suite"
EXP8_DIR = ROOT / "experiments" / "exp8_rigor_ablations"
MODEL_PATH = os.environ.get("GPG_MODEL", str(ROOT / "models" / "respace-sg-llm-1.5b"))


def _rollout_rows():
    # Only IDs are needed for the controlled comparisons. Historical shrink
    # trajectories are optional and never substituted for the rigid results.
    archive = EXP5_DIR / "todo3_rollout_respace100.jsonl"
    ids = json.loads(Path(__file__).with_name("rollout_ids.json").read_text(encoding="utf-8"))
    if not archive.is_file():
        return ids
    rows = [json.loads(line) for line in archive.read_text(encoding="utf-8").splitlines() if line.strip()]
    if [r["scene_idx"] for r in rows] != [r["scene_idx"] for r in ids]:
        raise ValueError("Historical rollout IDs or ordering differ from the paired benchmark")
    return rows


def _require_cuda():
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("Generation needs a CUDA GPU. For CPU-only validation use audit.py.")
    free, total = torch.cuda.mem_get_info()
    print(f"CUDA: {free/2**30:.2f} of {total/2**30:.2f} GiB available")
    # Avoid silently switching to the plugin's low-memory quantized path.
    if free < 3800 * 1024**2 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Use BF16-capable CUDA with at least 3800 MiB free for unquantized inference")
    if not Path(MODEL_PATH).is_dir():
        raise FileNotFoundError("Set GPG_MODEL to the local ReSpace model directory")


def _projection_count_tests(mb_projs: Sequence[int], idp_projs: Sequence[int]) -> Dict[str, Any]:
    """Paired Wilcoxon, exact sign test, and 50k-bootstrap 95% CI on forced projection reduction."""
    a = np.asarray(mb_projs, dtype=np.float64)
    b = np.asarray(idp_projs, dtype=np.float64)
    diff = b - a
    wins = int(np.sum(a < b))
    ties = int(np.sum(a == b))
    losses = int(np.sum(a > b))
    w_res = wilcoxon(a, b, alternative="two-sided", zero_method="wilcox") if np.any(diff != 0) else None
    s_res = binomtest(wins, wins + losses, 0.5, alternative="two-sided") if (wins + losses) > 0 else None
    rng = np.random.default_rng(42)
    boot = rng.choice(diff, size=(50000, len(diff)), replace=True).mean(axis=1)
    ci = np.percentile(boot, [2.5, 97.5])
    return {
        "n_rooms": int(len(diff)),
        "mean_modeb": round(float(np.mean(a)), 4),
        "mean_directproj": round(float(np.mean(b)), 4),
        "mean_reduction": round(float(np.mean(diff)), 4),
        "rel_reduction_pct": round(float(100.0 * np.mean(diff) / max(float(np.mean(b)), 1e-9)), 2),
        "wins_fewer_modeb": wins,
        "ties": ties,
        "losses_more_modeb": losses,
        "wilcoxon_p": float(w_res.pvalue) if w_res is not None else 1.0,
        "sign_test_p": float(s_res.pvalue) if s_res is not None else 1.0,
        "bootstrap_95ci_reduction": [round(float(ci[0]), 4), round(float(ci[1]), 4)],
    }


def _estimate_incremental_cov(
    canons: Sequence[CanonicalObject],
    cfg: PluginConfig,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    """Compute shrunk empirical prior (sigma_xyz, mu_xyz, cov_xyz) matching GeoPhysPlugin."""
    if not cfg.use_uncertainty or len(canons) < 2:
        return None, None, None
    centers = np.array([c.center for c in canons], dtype=np.float64)
    mu_xyz = np.mean(centers, axis=0)
    s_emp = np.cov(centers, rowvar=False, ddof=1)
    alpha = float(np.clip(cfg.cov_shrinkage_alpha, 0.0, 1.0))
    eps_m2 = max(float(cfg.cov_reg_eps_m2), 1e-6)
    cov_xyz = (
        (1.0 - alpha) * s_emp
        + alpha * np.diag(np.diag(s_emp))
        + eps_m2 * np.eye(3, dtype=np.float64)
    )
    sigma_xyz = np.sqrt(np.maximum(np.diag(cov_xyz), eps_m2))
    return sigma_xyz, mu_xyz, cov_xyz


def _make_cfg(metric_mode: str = "full_cov", allow_shrink: bool = False, use_unc: bool = True) -> PluginConfig:
    return PluginConfig(
        mode="incremental",
        max_sys2_samples=3,
        sys2_temperature=0.8,
        enable_escalation=True,
        enable_projection_fallback=True,
        use_uncertainty=use_unc,
        map_metric_mode=metric_mode,
        cov_shrinkage_alpha=0.25,
        cov_reg_eps_m2=0.0004,
        enforce_floor_in_gate=False,
        strict_0cm_gate=True,
        projection_safety_margin_m=0.0025,
        enable_discrete_rot_search=True,
        enable_walkability_gate=True,
        enable_safe_parse_fallback=True,
        allow_scale_shrink=allow_shrink,
        incremental_local_optimizer="Powell",
    )


def _lock_canonical_size(
    canon: CanonicalObject,
    fixed_size: Sequence[float],
    ctx: CanonicalScene,
) -> CanonicalObject:
    """Lock W/H/D size to fixed_size while keeping predicted horizontal pose and yaw."""
    locked = canon.copy()
    old_hz = float(np.sum(np.abs(locked.rot_mat[2, :]) * locked.size))
    locked.size = np.array(fixed_size, dtype=np.float64)
    new_hz = float(np.sum(np.abs(locked.rot_mat[2, :]) * locked.size))
    if ctx.room is not None:
        old_zmin = float(locked.center[2]) - 0.5 * old_hz
        if old_zmin < ctx.room.z_min + 0.05:
            locked.center[2] = ctx.room.z_min + 0.5 * new_hz
        elif locked.center[2] + 0.5 * new_hz > ctx.room.z_max + 0.05:
            locked.center[2] = max(ctx.room.z_min + 0.5 * new_hz, ctx.room.z_max - 0.5 * new_hz)
    return locked


def _init_gpu_gen() -> HuggingFaceReSpaceGenerator:
    import torch

    _require_cuda()
    gen = HuggingFaceReSpaceGenerator(MODEL_PATH, attn_implementation="sdpa")
    gen.load()
    try:
        torch.cuda.empty_cache()
        torch.cuda.set_per_process_memory_fraction(0.70)
    except Exception:
        pass
    return gen


def _release_gpu_gen(gen: HuggingFaceReSpaceGenerator) -> None:
    import torch

    del gen
    gc.collect()
    torch.cuda.empty_cache()


def _run_inc_directproj_respace100(rooms_670_map: Dict[int, Dict[str, Any]], rollout_rows: Sequence[Dict[str, Any]], limit: Optional[int] = None) -> Dict[int, Dict[str, Any]]:
    import torch

    out_jsonl = EXP8_DIR / "exp8c_rollout100_inc_directproj.jsonl"
    cached: Dict[int, Dict[str, Any]] = {}
    if out_jsonl.exists():
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                cached[int(rec["scene_idx"])] = rec

    target_rows = list(rollout_rows[:limit] if limit else rollout_rows)
    rem = [r for r in target_rows if int(r["scene_idx"]) not in cached]
    print(f"[Exp 8C Live Incremental DirectProj] {len(cached)} done, {len(rem)} remaining of {len(target_rows)}.")
    if not rem:
        return cached

    adapter = ReSpaceAdapter()
    cfg_rigid = PluginConfig(
        mode="incremental",
        enable_escalation=False,
        enable_projection_fallback=True,
        use_uncertainty=False,
        enforce_floor_in_gate=False,
        strict_0cm_gate=True,
        projection_safety_margin_m=0.0025,
        enable_discrete_rot_search=True,
        enable_walkability_gate=True,
        enable_safe_parse_fallback=True,
        allow_scale_shrink=False,
        incremental_local_optimizer="Powell",
    )
    cfg_shrink = copy.deepcopy(cfg_rigid)
    cfg_shrink.allow_scale_shrink = True

    gen = _init_gpu_gen()
    t0 = time.perf_counter()
    with out_jsonl.open("a", encoding="utf-8") as fout:
        for idx, r in enumerate(rem, 1):
            sidx = int(r["scene_idx"])
            base_row = rooms_670_map[sidx]
            seq = list(base_row["existing_objects"]) + [base_row["target_gt"]]

            placed_rigid: List[Dict[str, Any]] = []
            placed_shrink: List[Dict[str, Any]] = []
            llm_s = 0.0
            cpu_ms = 0.0
            proj_count = 0

            for step_t, tgt in enumerate(seq, 1):
                desc = tgt["desc"]
                # Run greedy on rigid prefix
                sc_in = {"room_type": base_row["room_type"], "bounds_top": base_row["bounds_top"], "bounds_bottom": base_row["bounds_bottom"], "objects": placed_rigid}
                toks = gen.format_prompt_tensors(desc, sc_in)
                torch.manual_seed(7000 + sidx * 30 + step_t)
                raw0, dt0 = gen(toks, do_sample=False, max_new_tokens=112)
                llm_s += dt0

                ctx_r = adapter.build_context(base_row["file_id"], sc_in, placed_rigid)
                ctx_r.metadata["target_desc"] = desc
                t_p = time.perf_counter()
                ok0, p0, _ = adapter.parse_raw(raw0, context=ctx_r)
                c0 = adapter.to_canonical(p0, context=ctx_r).objects[0] if (ok0 and p0 is not None) else _safe_fallback_canonical(desc, ctx_r, tgt.get("size"))
                vr0 = verify_incremental(c0, ctx_r, cfg_rigid)
                cpu_ms += vr0.cpu_verify_ms + (time.perf_counter() - t_p) * 1000.0

                if not vr0.passed_strict:
                    proj_count += 1
                    fc_r, _, pms_r = project_incremental_object(c0, ctx_r, cfg_rigid)
                    cpu_ms += pms_r
                else:
                    fc_r = c0
                placed_rigid.append(adapter.canonical_to_obj(fc_r))

                # Also compute shrink-allowed rollout trajectory using same prefix if rigid stayed valid else own prefix
                if placed_shrink == placed_rigid[:-1]:
                    if vr0.passed_strict:
                        placed_shrink.append(placed_rigid[-1])
                    else:
                        fc_s, _, _ = project_incremental_object(c0, ctx_r, cfg_shrink)
                        placed_shrink.append(adapter.canonical_to_obj(fc_s))
                else:
                    sc_s = {"room_type": base_row["room_type"], "bounds_top": base_row["bounds_top"], "bounds_bottom": base_row["bounds_bottom"], "objects": placed_shrink}
                    toks_s = gen.format_prompt_tensors(desc, sc_s)
                    torch.manual_seed(7000 + sidx * 30 + step_t)
                    raw_s, dt_s = gen(toks_s, do_sample=False, max_new_tokens=112)
                    ctx_s = adapter.build_context(base_row["file_id"], sc_s, placed_shrink)
                    oks, ps, _ = adapter.parse_raw(raw_s, context=ctx_s)
                    cs = adapter.to_canonical(ps, context=ctx_s).objects[0] if (oks and ps is not None) else _safe_fallback_canonical(desc, ctx_s, tgt.get("size"))
                    vrs = verify_incremental(cs, ctx_s, cfg_shrink)
                    if not vrs.passed_strict:
                        fc_s, _, _ = project_incremental_object(cs, ctx_s, cfg_shrink)
                    else:
                        fc_s = cs
                    placed_shrink.append(adapter.canonical_to_obj(fc_s))
                    del toks_s
                del toks

            rec = {
                "scene_idx": sidx,
                "file_id": base_row["file_id"],
                "n_objects_total": len(seq),
                "llm_calls": len(seq),
                "projections": proj_count,
                "wall_clock_s": round(llm_s + cpu_ms / 1000.0, 4),
                "final_objects_rigid": placed_rigid,
                "final_objects_shrink": placed_shrink,
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            cached[sidx] = rec
            if idx % 10 == 0 or idx == len(rem):
                torch.cuda.empty_cache()
                elapsed = time.perf_counter() - t0
                print(f"[Exp 8C Live Incremental DirectProj] {idx}/{len(rem)} done in {elapsed:.1f}s ({elapsed/idx:.2f}s/room)")

    del gen
    gc.collect()
    torch.cuda.empty_cache()
    return cached


def _get_target_ids(rows_670: Sequence[Dict[str, Any]]) -> Tuple[List[int], List[int], List[int]]:
    adapter = ReSpaceAdapter()
    cfg_check = _make_cfg(metric_mode="full_cov", allow_shrink=False, use_unc=False)
    orig_fail: List[int] = []
    gt_fail: List[int] = []
    for r in rows_670:
        sidx = int(r["scene_idx"])
        if not r["S0"]["strict_valid"]:
            orig_fail.append(sidx)
        obj = r["S0"].get("final_obj")
        if obj is None:
            gt_fail.append(sidx)
            continue
        ctx = adapter.build_context(
            r["file_id"],
            {"room_type": r["room_type"], "bounds_top": r["bounds_top"], "bounds_bottom": r["bounds_bottom"], "objects": r["existing_objects"]},
            r["existing_objects"],
        )
        c = _lock_canonical_size(adapter.obj_to_canonical(obj, obj_id="s0", locked=False), r["target_gt"]["size"], ctx)
        if not verify_incremental(c, ctx, cfg_check).passed_strict:
            gt_fail.append(sidx)
    union_ids = sorted(set(orig_fail) | set(gt_fail))
    return orig_fail, gt_fail, union_ids


def harvest_draws(seeds: Sequence[int] = (0, 1, 2), limit: Optional[int] = None) -> Dict[Tuple[int, int], Dict[str, Any]]:
    """Harvest K=3 stochastic draws per seed for union of failure cohorts."""
    import torch

    rows_670 = [json.loads(l) for l in (EXP4_DIR / "rooms_670_v2.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    rows_670.sort(key=lambda r: int(r["scene_idx"]))
    rows_map = {int(r["scene_idx"]): r for r in rows_670}
    orig_fail, gt_fail, union_ids = _get_target_ids(rows_670)
    if limit is not None:
        union_ids = union_ids[:limit]

    out_jsonl = EXP8_DIR / "exp8d_draws_349.jsonl"
    cached: Dict[Tuple[int, int], Dict[str, Any]] = {}
    if out_jsonl.exists():
        for l in out_jsonl.read_text(encoding="utf-8").splitlines():
            if l.strip():
                rec = json.loads(l)
                cached[(int(rec["scene_idx"]), int(rec["seed_idx"]))] = rec

    todos = [(seed_idx, sidx) for seed_idx in seeds for sidx in union_ids if (sidx, seed_idx) not in cached]
    print(f"[8D draws] orig_fail={len(orig_fail)}, gt_fail={len(gt_fail)}, union={len(union_ids)}, cached={len(cached)}, rem={len(todos)}.")
    if not todos:
        return cached

    adapter = ReSpaceAdapter()
    gen = _init_gpu_gen()
    t0 = time.perf_counter()
    with out_jsonl.open("a", encoding="utf-8") as fout:
        for idx, (seed_idx, sidx) in enumerate(todos, 1):
            r = rows_map[sidx]
            sc_in = {
                "room_type": r["room_type"],
                "bounds_top": r["bounds_top"],
                "bounds_bottom": r["bounds_bottom"],
                "objects": r["existing_objects"],
            }
            toks = gen.format_prompt_tensors(r["target_gt"]["desc"], sc_in)
            torch.manual_seed(10000 + seed_idx * 1000 + sidx)
            texts, dt_batch = _batched_sys2_generate(gen, toks, k=3, max_new_tokens=112)
            ctx = adapter.build_context(r["file_id"], sc_in, r["existing_objects"])
            parsed_objs: List[Optional[Dict[str, Any]]] = []
            for txt in texts:
                ok_k, p_k, _ = adapter.parse_raw(txt, context=ctx)
                if ok_k and p_k is not None:
                    parsed_objs.append(adapter.canonical_to_obj(adapter.to_canonical(p_k, context=ctx).objects[0]))
                else:
                    parsed_objs.append(None)

            rec = {
                "scene_idx": sidx,
                "seed_idx": seed_idx,
                "llm_batch_s": round(dt_batch, 4),
                "draws_raw": parsed_objs,
                "raw_texts": texts,
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            cached[(sidx, seed_idx)] = rec
            del toks
            if idx % 20 == 0 or idx == len(todos):
                torch.cuda.empty_cache()
                elapsed = time.perf_counter() - t0
                print(f"[8D draws] {idx}/{len(todos)} in {elapsed:.1f}s ({elapsed/idx:.2f}s/item)")

    _release_gpu_gen(gen)
    return cached


def _evaluate_policy_single_room(
    r: Dict[str, Any],
    k3_objs: Sequence[Optional[Dict[str, Any]]],
    adapter: ReSpaceAdapter,
    cfg: PluginConfig,
    use_resampling: bool,
    fixed_size: Optional[Sequence[float]],
) -> Dict[str, Any]:
    """Run DirectProj or Selective-Resampling + MAP cleanly (respecting Sys2 early exit)."""
    sc_in = {
        "room_type": r["room_type"],
        "bounds_top": r["bounds_top"],
        "bounds_bottom": r["bounds_bottom"],
        "objects": r["existing_objects"],
    }
    ctx = adapter.build_context(r["file_id"], sc_in, r["existing_objects"])
    ctx.metadata["target_desc"] = r["target_gt"]["desc"]

    s0_obj = r["S0"].get("final_obj")
    if s0_obj is not None:
        s0_c = adapter.obj_to_canonical(s0_obj, obj_id="s0", locked=False)
        if fixed_size is not None:
            s0_c = _lock_canonical_size(s0_c, fixed_size, ctx)
    else:
        s0_c = _safe_fallback_canonical(r["target_gt"]["desc"], ctx, target_size=list(fixed_size) if fixed_size else None)

    vr0 = verify_incremental(s0_c, ctx, cfg)
    canons: List[CanonicalObject] = [s0_c] if s0_obj is not None else []
    best_c, best_vr = s0_c, vr0
    escalated = False
    early_stopped = False
    used_proj = False
    proj_ms = 0.0

    if not vr0.passed_strict and use_resampling:
        escalated = True
        for k_idx, ko in enumerate(k3_objs):
            if ko is None:
                continue
            ck = adapter.obj_to_canonical(ko, obj_id=f"k_{k_idx}", locked=False)
            if fixed_size is not None:
                ck = _lock_canonical_size(ck, fixed_size, ctx)
            canons.append(ck)
            vrk = verify_incremental(ck, ctx, cfg)
            if vrk.violation_score() < best_vr.violation_score():
                best_c, best_vr = ck, vrk
            if vrk.passed_strict:
                best_c, best_vr = ck, vrk
                early_stopped = True
                break

    if not best_vr.passed_strict:
        used_proj = True
        sig, mu, cov = _estimate_incremental_cov(canons, cfg)
        final_c, vr_fin, proj_ms = project_incremental_object(best_c, ctx, cfg, sigma_xyz=sig, mu_xyz=mu, cov_xyz=cov)
    else:
        final_c, vr_fin = best_c, best_vr

    obj_out = adapter.canonical_to_obj(final_c)
    vr_rt = verify_incremental(adapter.obj_to_canonical(obj_out, obj_id="rt", locked=False), ctx, cfg)
    func_rec = compute_single_target_functional_metrics(obj_out, r, category_source="gt")
    gt_c, _, _ = _obj_zup_geom(r["target_gt"])
    c_xy, _, _ = _obj_zup_geom(obj_out)

    return {
        "scene_idx": int(r["scene_idx"]),
        "strict_valid": bool(vr_rt.passed_strict),
        "oob": bool(vr_rt.oob),
        "collision_strict": bool(vr_rt.collision_strict),
        "walkable_ok": bool(vr_rt.walkway_acceptable),
        "escalated": escalated,
        "early_stopped": early_stopped,
        "used_projection": used_proj,
        "proj_ms": round(proj_ms, 2),
        "gt_xz_dist_m": float(math.hypot(c_xy[0] - gt_c[0], c_xy[1] - gt_c[1])),
        "final_size": [float(x) for x in obj_out["size"]],
        **func_rec,
    }


def _eval_chunk_worker(
    args: Tuple[List[Tuple[Dict[str, Any], Sequence[Optional[Dict[str, Any]]], Optional[Sequence[float]]]], PluginConfig, bool],
) -> List[Dict[str, Any]]:
    items, cfg, use_resampling = args
    adapter = ReSpaceAdapter()
    return [
        _evaluate_policy_single_room(r, k3, adapter, cfg, use_resampling=use_resampling, fixed_size=fsz)
        for r, k3, fsz in items
    ]


def _parallel_eval_policy(
    items: Sequence[Tuple[Dict[str, Any], Sequence[Optional[Dict[str, Any]]], Optional[Sequence[float]]]],
    cfg: PluginConfig,
    use_resampling: bool,
    workers: int = 8,
) -> List[Dict[str, Any]]:
    if workers <= 1 or len(items) < 20:
        adapter = ReSpaceAdapter()
        return [
            _evaluate_policy_single_room(r, k3, adapter, cfg, use_resampling=use_resampling, fixed_size=fsz)
            for r, k3, fsz in items
        ]
    chunk_sz = max(12, math.ceil(len(items) / workers))
    tasks = [(list(items[i : i + chunk_sz]), cfg, use_resampling) for i in range(0, len(items), chunk_sz)]
    out: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(_eval_chunk_worker, tasks):
            out.extend(res)
    return out


def eval_fixed_and_670(seeds: Sequence[int] = (0, 1, 2), workers: int = 8) -> Dict[str, Any]:
    """Evaluate 670-room consistency audit + multi-seed fixed-asset benchmark from cached draws."""
    rows_670 = [json.loads(l) for l in (EXP4_DIR / "rooms_670_v2.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    rows_670.sort(key=lambda r: int(r["scene_idx"]))
    rows_map = {int(r["scene_idx"]): r for r in rows_670}

    draws_path = EXP8_DIR / "exp8d_draws_349.jsonl"
    cached: Dict[Tuple[int, int], List[Optional[Dict[str, Any]]]] = {}
    for l in draws_path.read_text(encoding="utf-8").splitlines():
        if l.strip():
            rec = json.loads(l)
            cached[(int(rec["scene_idx"]), int(rec["seed_idx"]))] = rec["draws_raw"]

    orig_fail, gt_fail, union_ids = _get_target_ids(rows_670)
    avail_seeds = [s for s in seeds if all((sidx, s) in cached for sidx in union_ids)]
    if not avail_seeds or len(avail_seeds) != len(seeds):
        raise ValueError("Missing draws for requested seeds; run the draws phase to completion first.")
    print(f"[P1 Eval] Available complete seeds: {avail_seeds}")

    adapter = ReSpaceAdapter()
    cfg_full = _make_cfg("full_cov", allow_shrink=False, use_unc=True)
    cfg_diag = _make_cfg("diag", allow_shrink=False, use_unc=True)
    cfg_equal = _make_cfg("equal", allow_shrink=False, use_unc=False)
    cfg_dp = _make_cfg("equal", allow_shrink=False, use_unc=False)
    cfg_dp.enable_escalation = False

    # Part 1: Full 670-Room Latest Consistency Audit (free size, Rigid FullCov + Powell, seed=avail_seeds[0])
    s0_seed = avail_seeds[0]
    items_670 = [(r, cached.get((int(r["scene_idx"]), s0_seed), []), None) for r in rows_670]
    audit_670: Dict[str, List[Dict[str, Any]]] = {
        "S0_DirectProj_LatestRigid": _parallel_eval_policy(items_670, cfg_dp, use_resampling=False, workers=workers),
        "GeoPhys_Guard_LatestRigid": _parallel_eval_policy(items_670, cfg_full, use_resampling=True, workers=workers),
    }

    dp_670_ok = [x["strict_valid"] for x in audit_670["S0_DirectProj_LatestRigid"]]
    g_670_ok = [x["strict_valid"] for x in audit_670["GeoPhys_Guard_LatestRigid"]]
    n_tot = len(rows_670)
    dp_lo, dp_hi = wilson_ci(sum(dp_670_ok), n_tot)
    g_lo, g_hi = wilson_ci(sum(g_670_ok), n_tot)
    consistency_670 = {
        "n_rooms": n_tot,
        "seed_idx": s0_seed,
        "S0_DirectProj_LatestRigid": {
            "strict_valid_count": sum(dp_670_ok),
            "strict_valid_pct": round(100.0 * sum(dp_670_ok) / n_tot, 2),
            "wilson_ci95_pct": [round(100 * dp_lo, 2), round(100 * dp_hi, 2)],
            "failed_ids": [x["scene_idx"] for x in audit_670["S0_DirectProj_LatestRigid"] if not x["strict_valid"]],
            "mean_proj_ms": round(float(np.mean([x["proj_ms"] for x in audit_670["S0_DirectProj_LatestRigid"]])), 2),
        },
        "GeoPhys_Guard_LatestRigid": {
            "strict_valid_count": sum(g_670_ok),
            "strict_valid_pct": round(100.0 * sum(g_670_ok) / n_tot, 2),
            "wilson_ci95_pct": [round(100 * g_lo, 2), round(100 * g_hi, 2)],
            "failed_ids": [x["scene_idx"] for x in audit_670["GeoPhys_Guard_LatestRigid"] if not x["strict_valid"]],
            "n_rescued_by_sys2": sum(1 for x in audit_670["GeoPhys_Guard_LatestRigid"] if x["early_stopped"]),
            "n_projected": sum(1 for x in audit_670["GeoPhys_Guard_LatestRigid"] if x["used_projection"]),
            "mean_proj_ms": round(float(np.mean([x["proj_ms"] for x in audit_670["GeoPhys_Guard_LatestRigid"]])), 2),
        },
        "paired_mcnemar_strict_valid": exact_mcnemar(g_670_ok, dp_670_ok),
    }

    # Part 2: Fixed-Asset Semantic Preservation Benchmark
    def _run_fixed_track(cohort_ids: Sequence[int], size_source: str) -> Dict[str, Any]:
        cohort_rows = [rows_map[sidx] for sidx in cohort_ids]
        methods = {
            "DirectProj_FixedAsset": (cfg_dp, False),
            "Resampling_EqualMAP": (cfg_equal, True),
            "Resampling_DiagCovMAP": (cfg_diag, True),
            "GeoPhys_Guard_FixedAsset": (cfg_full, True),
        }
        per_seed: Dict[str, Any] = {}
        dp_items = [
            (r, [], r["target_gt"]["size"] if size_source == "gt" else r["S0"]["final_obj"]["size"])
            for r in cohort_rows
        ]
        dp_cache_recs = _parallel_eval_policy(dp_items, cfg_dp, use_resampling=False, workers=workers)

        for seed_idx in avail_seeds:
            recs_by_m: Dict[str, List[Dict[str, Any]]] = {"DirectProj_FixedAsset": dp_cache_recs}
            seed_items = [
                (
                    r,
                    cached[(int(r["scene_idx"]), seed_idx)],
                    r["target_gt"]["size"] if size_source == "gt" else r["S0"]["final_obj"]["size"],
                )
                for r in cohort_rows
            ]
            for mname, (mcfg, use_r) in methods.items():
                if mname == "DirectProj_FixedAsset":
                    continue
                recs_by_m[mname] = _parallel_eval_policy(seed_items, mcfg, use_resampling=use_r, workers=workers)

            rescued_flags = [bool(x["early_stopped"]) for x in recs_by_m["GeoPhys_Guard_FixedAsset"]]
            rescued_idx = [i for i, fl in enumerate(rescued_flags) if fl]
            proj_idx = [i for i, fl in enumerate(rescued_flags) if not fl]

            def _pack_pair(ra: Sequence[Dict[str, Any]], rb: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
                sa = summarize_functional_metrics(ra)
                sb = summarize_functional_metrics(rb)
                or_i = [i for i in range(len(ra)) if ra[i].get("orientation_applicable") and rb[i].get("orientation_applicable")]
                or_a = [bool(ra[i]["orientation_ok"]) for i in or_i]
                or_b = [bool(rb[i]["orientation_ok"]) for i in or_i]
                err_a = [float(ra[i]["orientation_err_deg"]) for i in or_i if ra[i]["orientation_err_deg"] is not None]
                err_b = [float(rb[i]["orientation_err_deg"]) for i in or_i if rb[i]["orientation_err_deg"] is not None]
                erg_i = [i for i in range(len(ra)) if ra[i].get("ergonomic_applicable") and rb[i].get("ergonomic_applicable")]
                erg_a = [bool(ra[i]["ergonomic_ok"]) for i in erg_i]
                erg_b = [bool(rb[i]["ergonomic_ok"]) for i in erg_i]
                return {
                    "n": len(ra),
                    "strict_valid_a": round(100.0 * sum(x["strict_valid"] for x in ra) / len(ra), 2) if ra else 0.0,
                    "strict_valid_b": round(100.0 * sum(x["strict_valid"] for x in rb) / len(rb), 2) if rb else 0.0,
                    "summary_a": sa,
                    "summary_b": sb,
                    "n_paired_ergonomic": len(erg_i),
                    "n_paired_orientation": len(or_i),
                    "mcnemar_ergonomic": exact_mcnemar(erg_a, erg_b) if erg_i else None,
                    "mcnemar_orientation_ok": exact_mcnemar(or_a, or_b) if or_i else None,
                    "wilcoxon_orientation_err": paired_wilcoxon(err_a, err_b) if err_a else None,
                }

            var_summary = {}
            for mname, recs in recs_by_m.items():
                var_summary[mname] = {
                    "strict_valid_count": sum(1 for x in recs if x["strict_valid"]),
                    "strict_valid_pct": round(100.0 * sum(1 for x in recs if x["strict_valid"]) / len(recs), 2),
                    "n_rescued_sys2": sum(1 for x in recs if x["early_stopped"]),
                    **summarize_functional_metrics(recs),
                }

            per_seed[str(seed_idx)] = {
                "n_cohort": len(cohort_rows),
                "n_rescued_sys2": len(rescued_idx),
                "n_projected": len(proj_idx),
                "variants_all": var_summary,
                "guard_vs_dp_all": _pack_pair(recs_by_m["GeoPhys_Guard_FixedAsset"], dp_cache_recs),
                "guard_vs_dp_rescued_only": _pack_pair([recs_by_m["GeoPhys_Guard_FixedAsset"][i] for i in rescued_idx], [dp_cache_recs[i] for i in rescued_idx]),
                "guard_vs_dp_projected_only": _pack_pair([recs_by_m["GeoPhys_Guard_FixedAsset"][i] for i in proj_idx], [dp_cache_recs[i] for i in proj_idx]),
                "equal_vs_dp_all": _pack_pair(recs_by_m["Resampling_EqualMAP"], dp_cache_recs),
                "diag_vs_dp_all": _pack_pair(recs_by_m["Resampling_DiagCovMAP"], dp_cache_recs),
                "guard_vs_equal_all": _pack_pair(recs_by_m["GeoPhys_Guard_FixedAsset"], recs_by_m["Resampling_EqualMAP"]),
            }

        # Multi-seed aggregation (strictly using unified paired denominators where comparing pairs)
        agg: Dict[str, Any] = {}
        for mname in methods:
            or_rates = [per_seed[str(s)]["variants_all"][mname]["functional_orientation_ok_rate"] for s in avail_seeds]
            erg_rates = [per_seed[str(s)]["variants_all"][mname]["ergonomic_pair_compliance_rate"] for s in avail_seeds]
            val_rates = [per_seed[str(s)]["variants_all"][mname]["strict_valid_pct"] for s in avail_seeds]
            agg[mname] = {
                "strict_valid_mean_std": [round(float(np.mean(val_rates)), 2), round(float(np.std(val_rates)), 2)],
                "ergonomic_mean_std": [round(float(np.mean(erg_rates)), 4), round(float(np.std(erg_rates)), 4)],
                "orientation_ok_mean_std": [round(float(np.mean(or_rates)), 4), round(float(np.std(or_rates)), 4)],
            }
        res_or_a = [per_seed[str(s)]["guard_vs_dp_rescued_only"]["mcnemar_orientation_ok"]["rate_a"] for s in avail_seeds]
        res_or_b = [per_seed[str(s)]["guard_vs_dp_rescued_only"]["mcnemar_orientation_ok"]["rate_b"] for s in avail_seeds]
        res_n = [per_seed[str(s)]["guard_vs_dp_rescued_only"]["mcnemar_orientation_ok"]["n"] for s in avail_seeds]
        res_p = [per_seed[str(s)]["guard_vs_dp_rescued_only"]["mcnemar_orientation_ok"]["p_value"] for s in avail_seeds]

        def _paired_agg(pair_key: str) -> Dict[str, Any]:
            ra = [per_seed[str(s)][pair_key]["mcnemar_orientation_ok"]["rate_a"] for s in avail_seeds]
            rb = [per_seed[str(s)][pair_key]["mcnemar_orientation_ok"]["rate_b"] for s in avail_seeds]
            ns = [per_seed[str(s)][pair_key]["mcnemar_orientation_ok"]["n"] for s in avail_seeds]
            ps = [per_seed[str(s)][pair_key]["mcnemar_orientation_ok"]["p_value"] for s in avail_seeds]
            ea = [per_seed[str(s)][pair_key]["mcnemar_ergonomic"]["rate_a"] for s in avail_seeds]
            eb = [per_seed[str(s)][pair_key]["mcnemar_ergonomic"]["rate_b"] for s in avail_seeds]
            eps = [per_seed[str(s)][pair_key]["mcnemar_ergonomic"]["p_value"] for s in avail_seeds]
            return {
                "orient_paired_rate_a_mean_std": [round(float(np.mean(ra)), 4), round(float(np.std(ra)), 4)],
                "orient_paired_rate_b_mean_std": [round(float(np.mean(rb)), 4), round(float(np.std(rb)), 4)],
                "orient_paired_n_per_seed": ns,
                "orient_p_values_per_seed": [round(float(x), 5) for x in ps],
                "ergonomic_rate_a_mean_std": [round(float(np.mean(ea)), 4), round(float(np.std(ea)), 4)],
                "ergonomic_rate_b_mean_std": [round(float(np.mean(eb)), 4), round(float(np.std(eb)), 4)],
                "ergonomic_p_values_per_seed": [round(float(x), 5) for x in eps],
            }

        return {
            "size_source": size_source,
            "category_source": "gt",
            "n_cohort": len(cohort_rows),
            "seeds": avail_seeds,
            "multi_seed_aggregate": agg,
            "paired_cohort_comparisons": {
                "equal_vs_dp_all": _paired_agg("equal_vs_dp_all"),
                "diag_vs_dp_all": _paired_agg("diag_vs_dp_all"),
                "guard_vs_dp_all": _paired_agg("guard_vs_dp_all"),
                "guard_vs_equal_all": _paired_agg("guard_vs_equal_all"),
            },
            "rescued_subset_orient_ok_mean_std": {
                "guard": [round(float(np.mean(res_or_a)), 4), round(float(np.std(res_or_a)), 4)],
                "directproj": [round(float(np.mean(res_or_b)), 4), round(float(np.std(res_or_b)), 4)],
                "paired_n_per_seed": res_n,
                "p_values_per_seed": [round(float(x), 5) for x in res_p],
                "unified_paired_denominator": True,
            },
            "per_seed": per_seed,
        }

    fixed_gt = _run_fixed_track(gt_fail, "gt")
    s0_with_sz = [sidx for sidx in orig_fail if rows_map[sidx]["S0"].get("final_obj") is not None]
    fixed_s0 = _run_fixed_track(s0_with_sz, "s0")

    out = {
        "consistency_670_latest_rigid": consistency_670,
        "fixed_asset_gt_326": fixed_gt,
        "fixed_asset_s0size_sensitivity": fixed_s0,
    }
    (EXP8_DIR / "exp8d_fixed_asset_and_670_consistency.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("[P1 Eval] Saved exp8d_fixed_asset_and_670_consistency.json.")
    return out


def run_rigid_modeb_rollout100(limit: Optional[int] = None) -> Dict[str, Any]:
    """Fair strict-rigid ModeB 100-room empty-to-full rollout with latest FullCov + Powell."""
    import torch

    rooms_670 = {
        int(r["scene_idx"]): r
        for r in (json.loads(l) for l in (EXP4_DIR / "rooms_670_v2.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())
    }
    roll100 = _rollout_rows()
    targets = roll100[:limit] if limit is not None else roll100

    out_jsonl = EXP8_DIR / "exp8e_rollout100_modeb_rigid.jsonl"
    cached: Dict[int, Dict[str, Any]] = {}
    if out_jsonl.exists():
        for l in out_jsonl.read_text(encoding="utf-8").splitlines():
            if l.strip():
                rec = json.loads(l)
                cached[int(rec["scene_idx"])] = rec

    rem = [r for r in targets if int(r["scene_idx"]) not in cached]
    print(f"[P1 Rigid ModeB Rollout100] {len(cached)} cached, {len(rem)} remaining of {len(targets)}.")

    if rem:
        adapter = ReSpaceAdapter()
        cfg_rigid = _make_cfg("full_cov", allow_shrink=False, use_unc=True)
        gen = _init_gpu_gen()
        t0 = time.perf_counter()

        with out_jsonl.open("a", encoding="utf-8") as fout:
            for idx, r in enumerate(rem, 1):
                sidx = int(r["scene_idx"])
                base_row = rooms_670[sidx]
                seq = list(base_row["existing_objects"]) + [base_row["target_gt"]]
                placed: List[Dict[str, Any]] = []
                step_metrics: List[Dict[str, Any]] = []
                llm_s = 0.0
                cpu_ms = 0.0
                calls = 0
                escalations = 0
                projections = 0

                for step_t, tgt in enumerate(seq, 1):
                    desc = tgt["desc"]
                    sc_in = {
                        "room_type": base_row["room_type"],
                        "bounds_top": base_row["bounds_top"],
                        "bounds_bottom": base_row["bounds_bottom"],
                        "objects": placed,
                    }
                    toks = gen.format_prompt_tensors(desc, sc_in)
                    torch.manual_seed(5000 + sidx * 30 + step_t)
                    raw0, dt0 = gen(toks, do_sample=False, max_new_tokens=112)
                    calls += 1
                    llm_s += dt0
                    ctx = adapter.build_context(base_row["file_id"], sc_in, placed)
                    ctx.metadata["target_desc"] = desc

                    t_p = time.perf_counter()
                    ok0, p0, _ = adapter.parse_raw(raw0, context=ctx)
                    if ok0 and p0 is not None:
                        c0 = adapter.to_canonical(p0, context=ctx).objects[0]
                        vr0 = verify_incremental(c0, ctx, cfg_rigid)
                    else:
                        c0 = None
                        vr0 = GateReport(syntax_valid=False, cpu_verify_ms=(time.perf_counter() - t_p) * 1000.0)
                    cpu_ms += vr0.cpu_verify_ms

                    canons: List[CanonicalObject] = [c0] if c0 is not None else []
                    best_c, best_vr = c0, vr0
                    if not vr0.passed_strict:
                        escalations += 1
                        torch.manual_seed(6000 + sidx * 100 + step_t * 5)
                        raw_ks, dt_batch = _batched_sys2_generate(gen, toks, k=3, max_new_tokens=112)
                        llm_s += dt_batch
                        for raw_k in raw_ks:
                            calls += 1
                            okk, pk, _ = adapter.parse_raw(raw_k, context=ctx)
                            if okk and pk is not None:
                                ck = adapter.to_canonical(pk, context=ctx).objects[0]
                                vrk = verify_incremental(ck, ctx, cfg_rigid)
                                cpu_ms += vrk.cpu_verify_ms
                                canons.append(ck)
                                if best_c is None or vrk.violation_score() < best_vr.violation_score():
                                    best_c, best_vr = ck, vrk
                                if vrk.passed_strict:
                                    best_c, best_vr = ck, vrk
                                    break

                    if best_c is None:
                        best_c = _safe_fallback_canonical(desc, ctx, target_size=None)
                        best_vr = verify_incremental(best_c, ctx, cfg_rigid)

                    if not best_vr.passed_strict:
                        projections += 1
                        sig, mu, cov = _estimate_incremental_cov(canons, cfg_rigid)
                        fc, _, pms = project_incremental_object(best_c, ctx, cfg_rigid, sigma_xyz=sig, mu_xyz=mu, cov_xyz=cov)
                        cpu_ms += pms
                    else:
                        fc = best_c

                    placed.append(adapter.canonical_to_obj(fc))
                    step_metrics.append(evaluate_full_scene_state(placed, step_t, base_row, adapter, cfg_rigid))
                    del toks

                rec = {
                    "scene_idx": sidx,
                    "file_id": base_row["file_id"],
                    "n_objects_total": len(seq),
                    "ModeB_Rigid_Latest": {
                        **step_metrics[-1],
                        "llm_calls": calls,
                        "escalations": escalations,
                        "projections": projections,
                        "llm_time_s": round(llm_s, 4),
                        "cpu_overhead_ms": round(cpu_ms, 2),
                        "wall_clock_s": round(llm_s + cpu_ms / 1000.0, 4),
                        "step_curve": step_metrics,
                        "final_objects": placed,
                    },
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                cached[sidx] = rec
                if idx % 5 == 0 or idx == len(rem):
                    torch.cuda.empty_cache()
                    elapsed = time.perf_counter() - t0
                    print(f"[P1 Rigid ModeB Rollout100] {idx}/{len(rem)} done in {elapsed:.1f}s ({elapsed/idx:.2f}s/room)")

        _release_gpu_gen(gen)

    # Summarize when complete or partial
    adapter = ReSpaceAdapter()
    cfg_rigid = _make_cfg("full_cov", allow_shrink=False, use_unc=True)
    recs = []
    tot_init = 0
    tot_esc = 0
    for r in targets:
        sidx = int(r["scene_idx"])
        base_row = rooms_670[sidx]
        gt_seq = list(base_row["existing_objects"]) + [base_row["target_gt"]]
        mb = cached[sidx]["ModeB_Rigid_Latest"]
        tot_init += len(gt_seq)
        tot_esc += int(mb.get("escalations", 0))
        m = evaluate_full_scene_state(mb["final_objects"], len(gt_seq), base_row, adapter, cfg_rigid)
        f = compute_whole_scene_functional_metrics(mb["final_objects"], base_row, gt_seq)
        recs.append({**m, **f, "llm_calls": mb["llm_calls"], "wall_clock_s": mb["wall_clock_s"], "projections": mb["projections"]})

    n = len(recs)
    valid_cnt = sum(1 for x in recs if x["all_objects_strict_valid"])
    lo, hi = wilson_ci(valid_cnt, n)
    paired_tests: Dict[str, Any] = {}
    inc_dp_path = EXP8_DIR / "exp8c_rollout100_inc_directproj.jsonl"
    if limit is None and not inc_dp_path.exists():
        raise FileNotFoundError("Run --phase directproj before the full free-size comparison")
    if limit is None and n == len(roll100) and inc_dp_path.exists():
        inc_dp_map = {
            int(row["scene_idx"]): row
            for row in (json.loads(l) for l in inc_dp_path.read_text(encoding="utf-8").splitlines() if l.strip())
        }
        inc_recs = []
        orig_mb_recs = []
        idp_projs = []
        for r in targets:
            sidx = int(r["scene_idx"])
            base_row = rooms_670[sidx]
            gt_seq = list(base_row["existing_objects"]) + [base_row["target_gt"]]
            dp_row = inc_dp_map[sidx]
            idp_projs.append(int(dp_row["projections"]))
            inc_recs.append({
                **evaluate_full_scene_state(dp_row["final_objects_rigid"], len(gt_seq), base_row, adapter, cfg_rigid),
                **compute_whole_scene_functional_metrics(dp_row["final_objects_rigid"], base_row, gt_seq),
            })
            if "ModeB_Incremental_GeoPhys_v2" in r:
                orig_objs = r["ModeB_Incremental_GeoPhys_v2"]["final_objects"]
                orig_mb_recs.append({
                    **evaluate_full_scene_state(orig_objs, len(gt_seq), base_row, adapter, cfg_rigid),
                    **compute_whole_scene_functional_metrics(orig_objs, base_row, gt_seq),
                })
        paired_tests["vs_Incremental_DirectProj_Rigid"] = {
            "mcnemar_joint_valid": exact_mcnemar([x["all_objects_strict_valid"] for x in recs], [x["all_objects_strict_valid"] for x in inc_recs]),
            "wilcoxon_disruption": paired_wilcoxon([x["scene_functional_disruption_rate"] for x in recs], [x["scene_functional_disruption_rate"] for x in inc_recs]),
            "wilcoxon_orientation_ok": paired_wilcoxon([x["scene_orientation_ok_rate"] for x in recs], [x["scene_orientation_ok_rate"] for x in inc_recs]),
            "projections_reduction": _projection_count_tests([x["projections"] for x in recs], idp_projs),
        }
        if len(orig_mb_recs) == n:
            paired_tests["vs_Orig_ModeB"] = {
                "mcnemar_joint_valid": exact_mcnemar([x["all_objects_strict_valid"] for x in recs], [x["all_objects_strict_valid"] for x in orig_mb_recs]),
                "wilcoxon_disruption": paired_wilcoxon([x["scene_functional_disruption_rate"] for x in recs], [x["scene_functional_disruption_rate"] for x in orig_mb_recs]),
                "wilcoxon_orientation_ok": paired_wilcoxon([x["scene_orientation_ok_rate"] for x in recs], [x["scene_orientation_ok_rate"] for x in orig_mb_recs]),
            }

    summary = {
        "n_rooms": n,
        "allow_scale_shrink": False,
        "strict_valid_count": valid_cnt,
        "strict_valid_pct": round(100.0 * valid_cnt / n, 2),
        "wilson_ci95_pct": [round(100 * lo, 2), round(100 * hi, 2)],
        "failed_ids": [int(targets[i]["scene_idx"]) for i, x in enumerate(recs) if not x["all_objects_strict_valid"]],
        "completeness_pct": round(100.0 * sum(1 for x in recs if x["n_missing"] == 0) / n, 2),
        "functional_pair_disruption_rate": round(float(np.mean([x["scene_functional_disruption_rate"] for x in recs])), 4),
        "functional_orientation_ok_rate": round(float(np.mean([x["scene_orientation_ok_rate"] for x in recs])), 4),
        "mean_llm_calls": round(float(np.mean([x["llm_calls"] for x in recs])), 2),
        "mean_projections": round(float(np.mean([x["projections"] for x in recs])), 2),
        "mean_wall_clock_s": round(float(np.mean([x["wall_clock_s"] for x in recs])), 2),
        "call_accounting": {
            "initial_greedy_requests": tot_init,
            "sys2_escalations": tot_esc,
            "total_generation_requests": tot_init + tot_esc,
            "total_candidates_generated": tot_init + 3 * tot_esc,
            "total_candidates_verified": sum(int(x["llm_calls"]) for x in recs),
            "total_forced_projections": sum(int(x["projections"]) for x in recs),
            "mean_gen_requests_per_room": round((tot_init + tot_esc) / n, 2),
            "mean_candidates_generated_per_room": round((tot_init + 3 * tot_esc) / n, 2),
            "mean_candidates_verified_per_room": round(sum(int(x["llm_calls"]) for x in recs) / n, 2),
        },
        "paired_tests": paired_tests,
    }
    if limit is None and n == len(roll100):
        (EXP8_DIR / "exp8e_rollout100_modeb_rigid_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[P1 Rigid ModeB Rollout100] Summary ({n} rooms): {summary}")
    return summary


def run_locked_rollout100(limit: Optional[int] = None) -> Dict[str, Any]:
    """
    Exp 8F (P1-B): Controlled Locked-Dimension 100-Room Autoregressive Rollout.
    Locks every object's W/H/D to target_gt dimensions (`_lock_canonical_size`) across BOTH
    Incremental_DirectProj_Locked and ModeB_Rigid_Locked under identical `allow_scale_shrink=False`
    and `EqualWeight MAP` (`use_uncertainty=False`) + `Powell` optimization, isolating System-2
    selective resampling when furniture dimensions are bit-identical across all rooms.
    """
    import torch

    rooms_670 = {
        int(r["scene_idx"]): r
        for r in (json.loads(l) for l in (EXP4_DIR / "rooms_670_v2.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())
    }
    roll100 = _rollout_rows()
    targets = roll100[:limit] if limit is not None else roll100

    out_jsonl = EXP8_DIR / "exp8f_locked_rollout100.jsonl"
    cached: Dict[int, Dict[str, Any]] = {}
    if out_jsonl.exists():
        for l in out_jsonl.read_text(encoding="utf-8").splitlines():
            if l.strip():
                rec = json.loads(l)
                cached[int(rec["scene_idx"])] = rec

    rem = [r for r in targets if int(r["scene_idx"]) not in cached]
    print(f"[Exp 8F Locked Rollout100] {len(cached)} cached, {len(rem)} remaining of {len(targets)}.")

    if rem:
        adapter = ReSpaceAdapter()
        cfg_dp = _make_cfg("equal", allow_shrink=False, use_unc=False)
        cfg_dp.enable_escalation = False
        cfg_mb = _make_cfg("equal", allow_shrink=False, use_unc=False)
        gen = _init_gpu_gen()
        t0 = time.perf_counter()

        def _parse_and_lock(
            raw_txt: str, desc: str, target_sz: Sequence[float], ctx: CanonicalScene, cfg: PluginConfig
        ) -> Tuple[Optional[CanonicalObject], GateReport]:
            t_p = time.perf_counter()
            ok, parsed, _ = adapter.parse_raw(raw_txt, context=ctx)
            if ok and parsed is not None:
                c = _lock_canonical_size(adapter.to_canonical(parsed, context=ctx).objects[0], target_sz, ctx)
                vr = verify_incremental(c, ctx, cfg)
                return c, vr
            return None, GateReport(syntax_valid=False, cpu_verify_ms=(time.perf_counter() - t_p) * 1000.0)

        with out_jsonl.open("a", encoding="utf-8") as fout:
            for idx, r in enumerate(rem, 1):
                sidx = int(r["scene_idx"])
                base_row = rooms_670[sidx]
                seq = list(base_row["existing_objects"]) + [base_row["target_gt"]]

                placed_dp: List[Dict[str, Any]] = []
                placed_mb: List[Dict[str, Any]] = []
                step_dp: List[Dict[str, Any]] = []
                step_mb: List[Dict[str, Any]] = []
                llm_s_dp = llm_s_mb = cpu_ms_dp = cpu_ms_mb = 0.0
                req_dp = req_mb = cands_gen_mb = cands_ver_dp = cands_ver_mb = esc_mb = proj_dp = proj_mb = 0

                for step_t, tgt in enumerate(seq, 1):
                    desc = tgt["desc"]
                    tsz = tgt["size"]

                    # --- Arm A: Incremental DirectProj (Locked Size) ---
                    sc_dp = {
                        "room_type": base_row["room_type"],
                        "bounds_top": base_row["bounds_top"],
                        "bounds_bottom": base_row["bounds_bottom"],
                        "objects": list(placed_dp),
                    }
                    toks_dp = gen.format_prompt_tensors(desc, sc_dp)
                    torch.manual_seed(7100 + sidx * 30 + step_t)
                    raw0_dp, dt0_dp = gen(toks_dp, do_sample=False, max_new_tokens=112)
                    req_dp += 1
                    cands_ver_dp += 1
                    llm_s_dp += dt0_dp

                    ctx_dp = adapter.build_context(base_row["file_id"], sc_dp, placed_dp)
                    ctx_dp.metadata["target_desc"] = desc
                    c0_dp, vr0_dp = _parse_and_lock(raw0_dp, desc, tsz, ctx_dp, cfg_dp)
                    cpu_ms_dp += vr0_dp.cpu_verify_ms
                    if c0_dp is None:
                        c0_dp = _safe_fallback_canonical(desc, ctx_dp, target_size=tsz)
                        vr0_dp = verify_incremental(c0_dp, ctx_dp, cfg_dp)
                    if not vr0_dp.passed_strict:
                        proj_dp += 1
                        fc_dp, _, pms_dp = project_incremental_object(c0_dp, ctx_dp, cfg_dp)
                        cpu_ms_dp += pms_dp
                    else:
                        fc_dp = c0_dp
                    placed_dp.append(adapter.canonical_to_obj(fc_dp))
                    step_dp.append(evaluate_full_scene_state(placed_dp, step_t, base_row, adapter, cfg_dp))

                    # --- Arm B: ModeB Rigid EqualMAP (Locked Size) ---
                    same_prefix = (placed_mb == placed_dp[:-1])
                    if same_prefix:
                        raw0_mb, dt0_mb = raw0_dp, dt0_dp
                        toks_mb = toks_dp
                    else:
                        sc_mb = {
                            "room_type": base_row["room_type"],
                            "bounds_top": base_row["bounds_top"],
                            "bounds_bottom": base_row["bounds_bottom"],
                            "objects": list(placed_mb),
                        }
                        toks_mb = gen.format_prompt_tensors(desc, sc_mb)
                        torch.manual_seed(7100 + sidx * 30 + step_t)
                        raw0_mb, dt0_mb = gen(toks_mb, do_sample=False, max_new_tokens=112)
                    sc_mb_cur = sc_dp if same_prefix else sc_mb
                    req_mb += 1
                    cands_ver_mb += 1
                    llm_s_mb += dt0_mb

                    ctx_mb = adapter.build_context(base_row["file_id"], sc_mb_cur, placed_mb)
                    ctx_mb.metadata["target_desc"] = desc
                    c0_mb, vr0_mb = _parse_and_lock(raw0_mb, desc, tsz, ctx_mb, cfg_mb)
                    cpu_ms_mb += vr0_mb.cpu_verify_ms

                    best_c, best_vr = c0_mb, vr0_mb
                    cands_gen_mb += 1
                    if not vr0_mb.passed_strict:
                        esc_mb += 1
                        torch.manual_seed(8100 + sidx * 100 + step_t * 5)
                        raw_ks, dt_batch = _batched_sys2_generate(gen, toks_mb, k=3, max_new_tokens=112)
                        req_mb += 1
                        cands_gen_mb += len(raw_ks)
                        llm_s_mb += dt_batch
                        for raw_k in raw_ks:
                            cands_ver_mb += 1
                            ck, vrk = _parse_and_lock(raw_k, desc, tsz, ctx_mb, cfg_mb)
                            cpu_ms_mb += vrk.cpu_verify_ms
                            if ck is not None:
                                if best_c is None or vrk.violation_score() < best_vr.violation_score():
                                    best_c, best_vr = ck, vrk
                                if vrk.passed_strict:
                                    best_c, best_vr = ck, vrk
                                    break
                    if best_c is None:
                        best_c = _safe_fallback_canonical(desc, ctx_mb, target_size=tsz)
                        best_vr = verify_incremental(best_c, ctx_mb, cfg_mb)
                    if not best_vr.passed_strict:
                        proj_mb += 1
                        fc_mb, _, pms_mb = project_incremental_object(best_c, ctx_mb, cfg_mb)
                        cpu_ms_mb += pms_mb
                    else:
                        fc_mb = best_c
                    placed_mb.append(adapter.canonical_to_obj(fc_mb))
                    step_mb.append(evaluate_full_scene_state(placed_mb, step_t, base_row, adapter, cfg_mb))
                    if not same_prefix:
                        del toks_mb
                    del toks_dp

                rec = {
                    "scene_idx": sidx,
                    "file_id": base_row["file_id"],
                    "n_objects_total": len(seq),
                    "Incremental_DirectProj_Locked": {
                        **step_dp[-1],
                        "generation_requests": req_dp,
                        "candidates_generated": req_dp,
                        "candidates_verified": cands_ver_dp,
                        "projections": proj_dp,
                        "llm_time_s": round(llm_s_dp, 4),
                        "cpu_overhead_ms": round(cpu_ms_dp, 2),
                        "wall_clock_s": round(llm_s_dp + cpu_ms_dp / 1000.0, 4),
                        "step_curve": step_dp,
                        "final_objects": placed_dp,
                    },
                    "ModeB_Rigid_Locked": {
                        **step_mb[-1],
                        "generation_requests": req_mb,
                        "candidates_generated": cands_gen_mb,
                        "candidates_verified": cands_ver_mb,
                        "escalations": esc_mb,
                        "projections": proj_mb,
                        "llm_time_s": round(llm_s_mb, 4),
                        "cpu_overhead_ms": round(cpu_ms_mb, 2),
                        "wall_clock_s": round(llm_s_mb + cpu_ms_mb / 1000.0, 4),
                        "step_curve": step_mb,
                        "final_objects": placed_mb,
                    },
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                cached[sidx] = rec
                if idx % 5 == 0 or idx == len(rem):
                    torch.cuda.empty_cache()
                    elapsed = time.perf_counter() - t0
                    print(f"[Exp 8F Locked Rollout100] {idx}/{len(rem)} done in {elapsed:.1f}s ({elapsed/idx:.2f}s/room)")

        _release_gpu_gen(gen)

    # Summarize
    adapter = ReSpaceAdapter()
    cfg_eval = _make_cfg("equal", allow_shrink=False, use_unc=False)
    dp_recs, mb_recs = [], []
    max_size_diff_m = 0.0
    total_objs_checked = 0
    for r in targets:
        sidx = int(r["scene_idx"])
        base_row = rooms_670[sidx]
        gt_seq = list(base_row["existing_objects"]) + [base_row["target_gt"]]
        dp_arm = cached[sidx]["Incremental_DirectProj_Locked"]
        mb_arm = cached[sidx]["ModeB_Rigid_Locked"]
        if not len(dp_arm["final_objects"]) == len(mb_arm["final_objects"]) == len(gt_seq):
            raise ValueError(f"Incomplete locked rollout: {sidx}")
        for obj_d, obj_m, obj_g in zip(dp_arm["final_objects"], mb_arm["final_objects"], gt_seq):
            total_objs_checked += 1
            sd = float(np.max(np.abs(np.asarray(obj_d["size"]) - np.asarray(obj_g["size"]))))
            sm = float(np.max(np.abs(np.asarray(obj_m["size"]) - np.asarray(obj_g["size"]))))
            max_size_diff_m = max(max_size_diff_m, sd, sm)
            if max_size_diff_m != 0.0:
                raise ValueError(f"Dimension mismatch in locked rollout: {sidx}")
        dp_recs.append({
            **evaluate_full_scene_state(dp_arm["final_objects"], len(gt_seq), base_row, adapter, cfg_eval),
            **compute_whole_scene_functional_metrics(dp_arm["final_objects"], base_row, gt_seq, category_source="gt"),
            "gen_requests": dp_arm["generation_requests"],
            "cands_gen": dp_arm["candidates_generated"],
            "cands_ver": dp_arm["candidates_verified"],
            "projections": dp_arm["projections"],
            "wall_clock_s": dp_arm["wall_clock_s"],
        })
        mb_recs.append({
            **evaluate_full_scene_state(mb_arm["final_objects"], len(gt_seq), base_row, adapter, cfg_eval),
            **compute_whole_scene_functional_metrics(mb_arm["final_objects"], base_row, gt_seq, category_source="gt"),
            "gen_requests": mb_arm["generation_requests"],
            "cands_gen": mb_arm["candidates_generated"],
            "cands_ver": mb_arm["candidates_verified"],
            "escalations": mb_arm["escalations"],
            "projections": mb_arm["projections"],
            "wall_clock_s": mb_arm["wall_clock_s"],
        })

    n = len(targets)

    def _agg_arm(recs_list: Sequence[Dict[str, Any]], include_esc: bool = False) -> Dict[str, Any]:
        vc = sum(1 for x in recs_list if x["all_objects_strict_valid"])
        lo, hi = wilson_ci(vc, n)
        d_arm = {
            "strict_valid_count": vc,
            "strict_valid_pct": round(100.0 * vc / n, 2),
            "wilson_ci95_pct": [round(100 * lo, 2), round(100 * hi, 2)],
            "failed_ids": [int(targets[i]["scene_idx"]) for i, x in enumerate(recs_list) if not x["all_objects_strict_valid"]],
            "completeness_pct": round(100.0 * sum(1 for x in recs_list if x["n_missing"] == 0) / n, 2),
            "functional_pair_disruption_rate": round(float(np.mean([x["scene_functional_disruption_rate"] for x in recs_list])), 4),
            "functional_orientation_ok_rate": round(float(np.mean([x["scene_orientation_ok_rate"] for x in recs_list])), 4),
            "mean_gen_requests": round(float(np.mean([x["gen_requests"] for x in recs_list])), 2),
            "mean_candidates_generated": round(float(np.mean([x["cands_gen"] for x in recs_list])), 2),
            "mean_candidates_verified": round(float(np.mean([x["cands_ver"] for x in recs_list])), 2),
            "mean_projections": round(float(np.mean([x["projections"] for x in recs_list])), 2),
            "mean_wall_clock_s": round(float(np.mean([x["wall_clock_s"] for x in recs_list])), 2),
        }
        if include_esc:
            d_arm["mean_escalations"] = round(float(np.mean([x["escalations"] for x in recs_list])), 2)
        return d_arm

    summary = {
        "n_rooms": n,
        "locked_dimension_source": "target_gt.size",
        "category_source": "gt",
        "map_metric_mode": "equal",
        "allow_scale_shrink": False,
        "total_objects_checked": total_objs_checked,
        "max_size_diff_vs_gt_m": round(max_size_diff_m, 6),
        "Incremental_DirectProj_Locked": _agg_arm(dp_recs, include_esc=False),
        "ModeB_Rigid_Locked": _agg_arm(mb_recs, include_esc=True),
        "paired_tests": {
            "mcnemar_joint_valid": exact_mcnemar([x["all_objects_strict_valid"] for x in mb_recs], [x["all_objects_strict_valid"] for x in dp_recs]),
            "wilcoxon_disruption": paired_wilcoxon([x["scene_functional_disruption_rate"] for x in mb_recs], [x["scene_functional_disruption_rate"] for x in dp_recs]),
            "wilcoxon_orientation_ok": paired_wilcoxon([x["scene_orientation_ok_rate"] for x in mb_recs], [x["scene_orientation_ok_rate"] for x in dp_recs]),
            "projections_reduction": _projection_count_tests([x["projections"] for x in mb_recs], [x["projections"] for x in dp_recs]),
        },
    }
    if limit is None and n == len(roll100):
        (EXP8_DIR / "exp8f_locked_rollout100_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Exp 8F Locked Rollout100] Summary ({n} rooms): {summary}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--phase",
        choices=["directproj", "draws", "eval_fixed_and_670", "rigid_rollout100", "locked_rollout100", "all"],
        required=True,
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    EXP8_DIR.mkdir(parents=True, exist_ok=True)
    if args.limit is not None and (args.limit < 1 or args.phase in ("eval_fixed_and_670", "all")):
        parser.error("Use a positive limit only for an individual generation phase")
    if args.phase in ("directproj", "all"):
        rows = {r["scene_idx"]: r for r in map(json.loads, (EXP4_DIR / "rooms_670_v2.jsonl").read_text(encoding="utf8").splitlines())}
        _run_inc_directproj_respace100(rows, _rollout_rows(), limit=args.limit)
    if args.phase in ("draws", "all"):
        harvest_draws(seeds=args.seeds, limit=args.limit)
    if args.phase in ("eval_fixed_and_670", "all"):
        eval_fixed_and_670(seeds=args.seeds, workers=args.workers)
    if args.phase in ("rigid_rollout100", "all"):
        run_rigid_modeb_rollout100(limit=args.limit)
    if args.phase in ("locked_rollout100", "all"):
        run_locked_rollout100(limit=args.limit)


if __name__ == "__main__":
    main()
