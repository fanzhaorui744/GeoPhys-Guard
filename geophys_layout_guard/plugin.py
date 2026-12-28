"""GeoPhysPlugin: Unified geometry-gated selective Sys1->Sys2 & semantic-uncertainty 3D layout orchestrator."""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from .adapters import BaseLayoutAdapter
from .refiner import estimate_draw_stats, project_incremental_object, refine_whole_scene
from .schema import (
    T_Y_TO_Z,
    TRAIN_CATEGORY_PRIORS_YUP,
    CanonicalObject,
    CanonicalScene,
    GateReport,
    PluginConfig,
    PluginResult,
    SemanticRoleClassifier,
    Telemetry,
)
from .verifier import verify_incremental, verify_whole_scene


def _invoke_generator(
    generator: Callable[..., Any],
    prompt: Any,
    *,
    do_sample: bool,
    temperature: Optional[float] = None,
    top_p: Optional[float] = None,
    top_k: Optional[int] = None,
) -> Tuple[Any, float]:
    """Call generator and normalize return value to `(raw_output, llm_time_s)`."""
    t0 = time.perf_counter()
    res = generator(
        prompt,
        do_sample=do_sample,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
    )
    dt = time.perf_counter() - t0
    if isinstance(res, tuple) and len(res) == 2 and isinstance(res[1], (int, float)):
        return res[0], float(res[1])
    return res, dt


class GeoPhysPlugin:
    """
    Plug-and-play inference wrapper unifying:
    - <2ms deterministic geometry gate (polygon OOB, 15-axis SAT collision, floor support)
    - Selective System-1 -> System-2 early-stopping escalation
    - Semantic-support-hierarchy & inverse-variance uncertainty-weighted L-BFGS-B whole-scene refiner
    - Deterministic polygon-constrained minimal-displacement projection fallback
    """

    def __init__(self, adapter: BaseLayoutAdapter, config: Optional[PluginConfig] = None) -> None:
        self.adapter = adapter
        self.config = config if config is not None else PluginConfig()

    def infer_incremental(
        self,
        generator: Callable[..., Any],
        prompt: Any,
        context: CanonicalScene,
    ) -> PluginResult:
        """Execute Stage-1 greedy pass, selective Sys2 escalation, and Stage-2 projection fallback."""
        cfg = self.config
        t_wall0 = time.perf_counter()

        # Pass 1: System-1 Greedy
        raw0, llm_dt0 = _invoke_generator(generator, prompt, do_sample=False)
        ok0, parsed0, err0 = self.adapter.parse_raw(raw0, context=context)
        if ok0 and parsed0 is not None:
            canon0 = self.adapter.to_canonical(parsed0, context=context).objects[0]
            vr0 = verify_incremental(canon0, context, cfg)
        else:
            canon0 = None
            vr0 = GateReport(syntax_valid=False, syntax_error=err0)

        llm_calls = 1
        total_llm_s = llm_dt0
        total_cpu_verify_ms = vr0.cpu_verify_ms
        total_cpu_stage2_ms = 0.0
        attempts = [{"stage": "sys1_greedy", "verification": vr0.to_dict()}]

        best_vr = vr0
        best_canon: Optional[CanonicalObject] = canon0
        valid_canons: List[CanonicalObject] = [canon0] if canon0 is not None else []
        escalated = False
        early_stopped = False
        projected = False
        used_uncertainty = False

        if not (vr0.passed_strict if cfg.strict_0cm_gate else vr0.passed) and cfg.enable_escalation:
            escalated = True
            for k in range(cfg.max_sys2_samples):
                raw_k, llm_dt_k = _invoke_generator(
                    generator,
                    prompt,
                    do_sample=True,
                    temperature=cfg.sys2_temperature,
                    top_p=cfg.sys2_top_p,
                    top_k=cfg.sys2_top_k,
                )
                llm_calls += 1
                total_llm_s += llm_dt_k

                ok_k, parsed_k, err_k = self.adapter.parse_raw(raw_k, context=context)
                if ok_k and parsed_k is not None:
                    canon_k = self.adapter.to_canonical(parsed_k, context=context).objects[0]
                    vr_k = verify_incremental(canon_k, context, cfg)
                    valid_canons.append(canon_k)
                else:
                    canon_k = None
                    vr_k = GateReport(syntax_valid=False, syntax_error=err_k)

                total_cpu_verify_ms += vr_k.cpu_verify_ms
                attempts.append({"stage": f"sys2_sample_{k + 1}", "verification": vr_k.to_dict()})

                if canon_k is not None and vr_k.violation_score() < best_vr.violation_score():
                    best_vr = vr_k
                    best_canon = canon_k
                if (vr_k.passed_strict if cfg.strict_0cm_gate else vr_k.passed):
                    best_vr = vr_k
                    best_canon = canon_k
                    early_stopped = True
                    break

        if best_canon is None and cfg.enable_safe_parse_fallback and cfg.enable_projection_fallback:
            desc_hint = str(
                context.metadata.get("target_desc")
                or (prompt[0] if isinstance(prompt, tuple) and prompt else "")
                or "furniture item"
            )
            cat, role = SemanticRoleClassifier.classify(desc_hint)
            sx, sy, sz = TRAIN_CATEGORY_PRIORS_YUP.get(cat, (0.6, 0.8, 0.6))
            if context.room is not None:
                rp = context.room.floor_polygon.representative_point()
                cx, cy = float(rp.x), float(rp.y)
                z_min = float(context.room.z_min)
            else:
                cx, cy, z_min = 0.0, 0.0, 0.0
            cz = z_min + 0.5 * sy
            if role == "ceiling_or_wall" and context.room is not None:
                cz = max(z_min + 0.5 * sy, context.room.z_max - 0.5 * sy - 0.05)
            best_canon = CanonicalObject(
                obj_id="safe_fallback",
                category=cat,
                support_role=role,
                center=np.array([cx, cy, cz], dtype=np.float64),
                size=np.array([sx, sy, sz], dtype=np.float64),
                rot_mat=T_Y_TO_Z.copy(),
                is_cubic_proxy=False,
                locked=False,
                metadata={"native_axis_up": "y", "desc": desc_hint, "safe_parse_fallback": True},
            )
            best_vr = verify_incremental(best_canon, context, cfg)

        best_ok = best_vr.passed_strict if cfg.strict_0cm_gate else best_vr.passed
        if not best_ok and best_canon is not None and cfg.enable_projection_fallback:
            projected = True
            sigma_xyz: Optional[np.ndarray] = None
            mu_xyz: Optional[np.ndarray] = None
            cov_xyz: Optional[np.ndarray] = None
            if cfg.use_uncertainty and len(valid_canons) >= 2:
                centers = np.array([c.center for c in valid_canons], dtype=np.float64)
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
                used_uncertainty = True

            proj_canon, proj_vr, proj_ms = project_incremental_object(
                best_canon,
                context,
                cfg,
                sigma_xyz=sigma_xyz,
                mu_xyz=mu_xyz,
                cov_xyz=cov_xyz,
            )
            best_canon = proj_canon
            best_vr = proj_vr
            total_cpu_stage2_ms += proj_ms

        wall_dt = time.perf_counter() - t_wall0
        if best_canon is not None:
            out_scene = CanonicalScene(
                objects=[best_canon],
                room=context.room,
                scene_id=context.scene_id,
                room_type=context.room_type,
            )
            native_out = self.adapter.from_canonical(out_scene)
        else:
            out_scene = None
            native_out = None

        return PluginResult(
            output_native=native_out,
            canonical_scene=out_scene,
            gate_report=best_vr,
            telemetry=Telemetry(
                llm_calls=llm_calls,
                escalated=escalated,
                early_stopped=early_stopped,
                refined=False,
                projected=projected,
                used_uncertainty=used_uncertainty,
                cpu_verify_ms=round(total_cpu_verify_ms, 4),
                cpu_refine_or_proj_ms=round(total_cpu_stage2_ms, 4),
                llm_time_s=round(total_llm_s, 4),
                wall_clock_s=round(wall_dt, 4),
                attempts=attempts,
            ),
        )

    def infer_whole_scene(
        self,
        generator: Optional[Callable[..., Any]],
        prompt: Any,
        context: Optional[CanonicalScene] = None,
        precomputed_draws: Optional[List[Any]] = None,
    ) -> PluginResult:
        """
        Execute whole-scene generation or refinement over live multi-draw escalation
        or offline `precomputed_draws` using Exp 1 + Exp 3 unified refiner.
        """
        cfg = self.config
        t_wall0 = time.perf_counter()

        raw_draws: List[Tuple[Any, float, str]] = []
        if precomputed_draws is not None:
            for idx, d in enumerate(precomputed_draws):
                raw_draws.append((d, 0.0, "precomputed_0" if idx == 0 else f"precomputed_{idx}"))
        else:
            if generator is None:
                raise ValueError("Either generator or precomputed_draws must be provided")
            raw0, dt0 = _invoke_generator(generator, prompt, do_sample=False)
            raw_draws.append((raw0, dt0, "sys1_greedy"))

        valid_scenes: List[CanonicalScene] = []
        attempts: List[Dict[str, Any]] = []
        total_llm_s = 0.0
        total_cpu_verify_ms = 0.0
        llm_calls = 0
        escalated = False

        # Evaluate initial draw (or all precomputed draws)
        for idx, (raw_item, llm_dt, stage) in enumerate(raw_draws):
            if precomputed_draws is None:
                llm_calls += 1
            total_llm_s += llm_dt
            ok, parsed, err = self.adapter.parse_raw(raw_item, context=context)
            if ok and parsed is not None:
                sc = self.adapter.to_canonical(parsed, context=context)
                vr = verify_whole_scene(sc, cfg)
                valid_scenes.append(sc)
            else:
                vr = GateReport(syntax_valid=False, syntax_error=err)
            total_cpu_verify_ms += vr.cpu_verify_ms
            attempts.append({"stage": stage, "verification": vr.to_dict()})

            # Selective System-2 escalation for live generator
            if precomputed_draws is None and idx == 0 and (not vr.passed) and cfg.enable_escalation:
                escalated = True
                for k in range(cfg.max_sys2_samples):
                    raw_k, dt_k = _invoke_generator(
                        generator,
                        prompt,
                        do_sample=True,
                        temperature=cfg.sys2_temperature,
                        top_p=cfg.sys2_top_p,
                        top_k=cfg.sys2_top_k,
                    )
                    llm_calls += 1
                    total_llm_s += dt_k
                    ok_k, parsed_k, err_k = self.adapter.parse_raw(raw_k, context=context)
                    if ok_k and parsed_k is not None:
                        sc_k = self.adapter.to_canonical(parsed_k, context=context)
                        vr_k = verify_whole_scene(sc_k, cfg)
                        valid_scenes.append(sc_k)
                    else:
                        vr_k = GateReport(syntax_valid=False, syntax_error=err_k)
                    total_cpu_verify_ms += vr_k.cpu_verify_ms
                    attempts.append({"stage": f"sys2_sample_{k + 1}", "verification": vr_k.to_dict()})

        if not valid_scenes:
            last_err = attempts[-1]["verification"].get("syntax_error", "no_valid_scene") if attempts else "empty"
            return PluginResult(
                output_native=None,
                canonical_scene=None,
                gate_report=GateReport(syntax_valid=False, syntax_error=last_err),
                telemetry=Telemetry(
                    llm_calls=llm_calls,
                    escalated=escalated,
                    cpu_verify_ms=round(total_cpu_verify_ms, 4),
                    llm_time_s=round(total_llm_s, 4),
                    wall_clock_s=round(time.perf_counter() - t_wall0, 4),
                    attempts=attempts,
                ),
            )

        sigma_xyz: Optional[np.ndarray] = None
        used_uncertainty = False
        if cfg.use_uncertainty and len(valid_scenes) >= 2:
            med_scene, sigma_xyz = estimate_draw_stats(valid_scenes)
            if sigma_xyz is not None:
                used_uncertainty = True
            work_scene = med_scene if cfg.aggregate_median else valid_scenes[0].copy()
            if (not cfg.aggregate_median) and sigma_xyz is not None:
                for i, obj in enumerate(work_scene.objects):
                    obj.sigma_xyz = sigma_xyz[i].copy()
        else:
            work_scene = valid_scenes[0].copy()

        refined = False
        refine_ms = 0.0
        if cfg.enable_refinement:
            refined = True
            work_scene, refine_ms = refine_whole_scene(work_scene, cfg, sigma_xyz=sigma_xyz)

        final_vr = verify_whole_scene(work_scene, cfg)
        total_cpu_verify_ms += final_vr.cpu_verify_ms
        native_out = self.adapter.from_canonical(work_scene)
        wall_dt = time.perf_counter() - t_wall0

        return PluginResult(
            output_native=native_out,
            canonical_scene=work_scene,
            gate_report=final_vr,
            telemetry=Telemetry(
                llm_calls=llm_calls,
                escalated=escalated,
                early_stopped=False,
                refined=refined,
                projected=False,
                used_uncertainty=used_uncertainty,
                cpu_verify_ms=round(total_cpu_verify_ms, 4),
                cpu_refine_or_proj_ms=round(refine_ms, 4),
                llm_time_s=round(total_llm_s, 4),
                wall_clock_s=round(wall_dt, 4),
                attempts=attempts,
            ),
        )

    def infer(
        self,
        generator: Optional[Callable[..., Any]],
        prompt: Any,
        context: Optional[CanonicalScene] = None,
        precomputed_draws: Optional[List[Any]] = None,
    ) -> PluginResult:
        """Auto-dispatch to incremental or whole-scene execution based on PluginConfig and adapter."""
        mode = self.config.mode
        if mode == "incremental":
            if context is None:
                raise ValueError("context is required for incremental mode")
            if generator is None:
                raise ValueError("generator is required for incremental mode")
            return self.infer_incremental(generator, prompt, context)
        if mode == "whole_scene":
            return self.infer_whole_scene(generator, prompt, context=context, precomputed_draws=precomputed_draws)

        # Auto dispatch
        if precomputed_draws is not None:
            return self.infer_whole_scene(generator, prompt, context=context, precomputed_draws=precomputed_draws)
        if self.adapter.supports_incremental and context is not None and len(context.objects) > 0:
            if generator is None:
                raise ValueError("generator is required for incremental inference")
            return self.infer_incremental(generator, prompt, context)
        return self.infer_whole_scene(generator, prompt, context=context, precomputed_draws=precomputed_draws)
