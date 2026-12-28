"""Unit and cross-consistency tests for geophys_layout_guard."""

from __future__ import annotations

import json
import math
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PLUGIN_PARENT = Path(r"g:\company\plugins")
EXP3_DIR = Path(r"g:\company\experiments\exp3_respace_sys1_sys2")
if str(PLUGIN_PARENT) not in sys.path:
    sys.path.insert(0, str(PLUGIN_PARENT))
if str(EXP3_DIR) not in sys.path:
    sys.path.insert(0, str(EXP3_DIR))

import geometry_verifier as exp3_gv  # type: ignore  # noqa: E402
from geophys_layout_guard import (  # noqa: E402
    CanonicalObject,
    CanonicalScene,
    DictSceneAdapter,
    GeoPhysPlugin,
    HoloCodeAdapter,
    PluginConfig,
    ReSpaceAdapter,
    SemanticRoleClassifier,
    refine_whole_scene,
    room_polygon_from_zup_xy,
    verify_incremental,
    verify_whole_scene,
)


class TestGeoPhysPlugin(unittest.TestCase):
    def test_1_respace_yup_zup_isometry_and_exp3_parity(self) -> None:
        """Verify Y-up <-> Z-up round-trip and exact verifier parity with Exp 3 on 5 real SSR scenes."""
        parquet_path = r"g:\company\data\SSR-3DFRONT\data\test-00000-of-00001.parquet"
        df = pd.read_parquet(parquet_path)
        adapter = ReSpaceAdapter()
        cfg = PluginConfig(mode="incremental", enforce_floor_in_gate=False)

        checked = 0
        for _, row in df.iterrows():
            scene = exp3_gv.to_py(row["scene"])
            objs = scene.get("objects", [])
            if len(objs) < 5 or exp3_gv.is_rectangular_room(scene["bounds_bottom"]):
                continue
            existing = objs[:-1]
            held_out = {
                "desc": objs[-1]["desc"],
                "size": objs[-1]["size"],
                "pos": objs[-1]["pos"],
                "rot": objs[-1]["rot"],
            }
            exp3_ctx = exp3_gv.build_scene_context(str(row["file_id"]), scene, existing)
            exp3_vr = exp3_gv.verify_object_geom(held_out, exp3_ctx, tol_m=0.02)

            canon_ctx = adapter.build_context(str(row["file_id"]), scene, existing)
            canon_cand = adapter.to_canonical(held_out, context=canon_ctx).objects[0]
            plugin_vr = verify_incremental(canon_cand, canon_ctx, cfg)

            # Lossless round-trip check
            rebuilt = adapter.from_canonical(
                CanonicalScene(objects=[canon_cand], room=canon_ctx.room)
            )
            self.assertLess(np.max(np.abs(np.array(rebuilt["pos"]) - np.array(held_out["pos"]))), 2e-4)
            self.assertLess(np.max(np.abs(np.array(rebuilt["size"]) - np.array(held_out["size"]))), 2e-4)

            # Exact parity with Exp 3 geometry verifier
            self.assertEqual(plugin_vr.oob, exp3_vr.oob)
            self.assertEqual(plugin_vr.collision_strict, exp3_vr.collision_strict)
            self.assertEqual(plugin_vr.collision_tol, exp3_vr.collision_tol2cm)
            self.assertAlmostEqual(plugin_vr.oob_penetration_m, exp3_vr.oob_penetration_m, places=5)
            self.assertAlmostEqual(plugin_vr.max_sat_penetration_m, exp3_vr.max_sat_penetration_m, places=5)

            checked += 1
            if checked >= 5:
                break
        self.assertEqual(checked, 5)

    def test_2_holocode_ast_parse_and_code_emit_roundtrip(self) -> None:
        """Verify HoloCodeAdapter parses real create(...) code blocks and emits valid code after refinement."""
        jsonl_path = Path(r"g:\company\data\holocode_samples\test_3dfront.jsonl")
        sample_code = None
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                code = row["messages"][2]["content"]
                if code.count("create(") >= 3:
                    sample_code = code
                    break
        self.assertIsNotNone(sample_code)

        adapter = HoloCodeAdapter(emit_code=True)
        ok, parsed, err = adapter.parse_raw(sample_code)
        self.assertTrue(ok, msg=f"parse failed: {err}")
        assert parsed is not None
        self.assertGreaterEqual(len(parsed), 3)

        plugin = GeoPhysPlugin(adapter, PluginConfig(mode="whole_scene", enforce_floor_in_gate=True))
        res = plugin.infer(generator=None, prompt=None, precomputed_draws=[sample_code])
        self.assertTrue(res.gate_report.syntax_valid)
        self.assertIsInstance(res.output_native, str)
        ok2, parsed2, err2 = adapter.parse_raw(res.output_native)
        self.assertTrue(ok2, msg=f"re-parse failed: {err2}")
        assert parsed2 is not None
        self.assertEqual(len(parsed2), len(parsed))

    def test_3_semantic_role_classification(self) -> None:
        """Verify ceiling vs floor lamp exclusion and chair-table nesting policy."""
        self.assertEqual(SemanticRoleClassifier.classify("Lighting"), ("Lighting", "ceiling_or_wall"))
        self.assertEqual(SemanticRoleClassifier.classify("A modern ceiling chandelier"), ("Lighting", "ceiling_or_wall"))
        self.assertEqual(SemanticRoleClassifier.classify("wall-mounted wooden shelf"), ("Lighting", "ceiling_or_wall"))
        self.assertNotEqual(SemanticRoleClassifier.classify("minimalist floor lamp")[1], "ceiling_or_wall")
        self.assertNotEqual(SemanticRoleClassifier.classify("ceramic table lamp")[1], "ceiling_or_wall")
        self.assertEqual(SemanticRoleClassifier.classify("wooden dining chair"), ("Chair", "floor_rigid"))
        self.assertEqual(SemanticRoleClassifier.classify("round dining table"), ("Table", "floor_soft"))

        c_chair = CanonicalObject("c", "Chair", "floor_rigid", np.zeros(3), np.ones(3), np.eye(3))
        c_table = CanonicalObject("t", "Table", "floor_soft", np.zeros(3), np.ones(3), np.eye(3))
        w, margin = SemanticRoleClassifier.pair_collision_policy(c_chair, c_table)
        self.assertAlmostEqual(w, 0.15)
        self.assertAlmostEqual(margin, 0.08)

    def test_4_exp1_exp3_synergy_l_room_whole_scene(self) -> None:
        """
        Verify L-shaped RoomPolygon barrier + uncertainty weighting + ceiling preservation
        work jointly inside refine_whole_scene.
        """
        # L-shaped polygon: [0,4]x[0,4] minus notch [2,4]x[2,4]
        l_room = room_polygon_from_zup_xy(
            [(0.0, 0.0), (4.0, 0.0), (4.0, 2.0), (2.0, 2.0), (2.0, 4.0), (0.0, 4.0)],
            z_min=0.0,
            z_max=2.8,
        )
        # Confident Bed safely inside bottom-left
        bed = CanonicalObject(
            "bed_1", "Bed", "floor_soft",
            center=np.array([1.0, 1.0, 0.48]), size=np.array([1.5, 1.8, 0.9]),
            rot_mat=np.eye(3), sigma_xyz=np.array([0.02, 0.02, 0.02]),
        )
        # Table inside left wing
        table = CanonicalObject(
            "table_1", "Table", "floor_soft",
            center=np.array([1.1, 3.0, 0.40]), size=np.array([1.0, 1.0, 0.8]),
            rot_mat=np.eye(3), sigma_xyz=np.array([0.03, 0.03, 0.03]),
        )
        # Uncertain Chair placed inside the L-notch (OOB at x=2.6, y=3.0) and slightly overlapping table
        chair = CanonicalObject(
            "chair_1", "Chair", "floor_rigid",
            center=np.array([2.5, 3.0, 0.52]), size=np.array([0.55, 0.55, 0.85]),
            rot_mat=np.eye(3), sigma_xyz=np.array([0.35, 0.35, 0.15]),
        )
        # Ceiling chandelier at z=2.55
        light = CanonicalObject(
            "light_1", "Lighting", "ceiling_or_wall",
            center=np.array([1.0, 1.0, 2.55]), size=np.array([0.4, 0.4, 0.4]),
            rot_mat=np.eye(3), sigma_xyz=np.array([0.05, 0.05, 0.05]),
        )
        scene = CanonicalScene(objects=[bed, table, chair, light], room=l_room)
        cfg = PluginConfig(mode="whole_scene", enforce_floor_in_gate=True, polygon_barrier_weight=40.0)

        pre_vr = verify_whole_scene(scene, cfg)
        self.assertTrue(pre_vr.oob)

        refined, _ = refine_whole_scene(scene, cfg)
        post_vr = verify_whole_scene(refined, cfg)
        self.assertFalse(post_vr.oob, msg=f"Still OOB: {post_vr.to_dict()}")
        self.assertFalse(post_vr.collision_tol, msg=f"Still colliding: {post_vr.to_dict()}")
        # Confident bed scarcely moves; floor chair snaps to floor; ceiling light stays up
        bed_shift = float(np.linalg.norm(refined.objects[0].center - bed.center))
        self.assertLess(bed_shift, 0.05)
        self.assertAlmostEqual(float(refined.objects[2].center[2]), 0.5 * 0.85, delta=0.04)
        self.assertAlmostEqual(float(refined.objects[3].center[2]), 2.55, delta=0.02)

    def test_5_selective_escalation_and_anisotropic_projection(self) -> None:
        """Verify selective Sys2 early-stop and anisotropic uncertainty-guided projection fallback."""
        room = room_polygon_from_zup_xy([(0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0)], 0.0, 2.8)
        adapter = DictSceneAdapter(axis_up="z", pos_key="center", size_key="size", rot_key="rot", cat_key="category")
        ctx = CanonicalScene(
            objects=[
                CanonicalObject(
                    "existing_sofa", "Sofa", "floor_soft",
                    center=np.array([1.2, 1.2, 0.45]), size=np.array([1.2, 1.0, 0.9]), rot_mat=np.eye(3), locked=True
                )
            ],
            room=room,
        )

        # Case A: [bad_json, colliding, valid] -> early stops at call 3
        draws_a = [
            "{bad_json",
            json.dumps({"category": "Chair", "center": [1.2, 1.2, 0.4], "size": [0.6, 0.6, 0.8], "rot": [0, 0, 0]}),
            json.dumps({"category": "Chair", "center": [3.0, 3.0, 0.4], "size": [0.6, 0.6, 0.8], "rot": [0, 0, 0]}),
            json.dumps({"category": "Chair", "center": [3.2, 3.2, 0.4], "size": [0.6, 0.6, 0.8], "rot": [0, 0, 0]}),
        ]
        idx_a = {"i": 0}

        def gen_a(prompt, **kwargs):
            out = draws_a[idx_a["i"]]
            idx_a["i"] += 1
            return out, 0.01

        plugin = GeoPhysPlugin(adapter, PluginConfig(mode="incremental", max_sys2_samples=3))
        res_a = plugin.infer(gen_a, prompt="chair", context=ctx)
        self.assertTrue(res_a.gate_report.passed)
        self.assertTrue(res_a.telemetry.escalated)
        self.assertTrue(res_a.telemetry.early_stopped)
        self.assertFalse(res_a.telemetry.projected)
        self.assertEqual(res_a.telemetry.llm_calls, 3)

        # Case B: All draws OOB just outside corner, with much larger X variance than Y variance
        # Nearest safe corner pushes mostly along whichever axis is penalized less when sigma_x >> sigma_y
        draws_b = [
            json.dumps({"category": "Chair", "center": [4.35, 3.85, 0.4], "size": [0.5, 0.5, 0.8], "rot": [0, 0, 0]}),
            json.dumps({"category": "Chair", "center": [3.65, 3.92, 0.4], "size": [0.5, 0.5, 0.8], "rot": [0, 0, 0]}),
            json.dumps({"category": "Chair", "center": [4.95, 3.90, 0.4], "size": [0.5, 0.5, 0.8], "rot": [0, 0, 0]}),
            json.dumps({"category": "Chair", "center": [4.45, 3.88, 0.4], "size": [0.5, 0.5, 0.8], "rot": [0, 0, 0]}),
        ]
        idx_b = {"i": 0}

        def gen_b(prompt, **kwargs):
            out = draws_b[idx_b["i"]]
            idx_b["i"] += 1
            return out, 0.01

        res_b = plugin.infer(gen_b, prompt="chair", context=ctx)
        self.assertTrue(res_b.gate_report.passed)
        self.assertTrue(res_b.telemetry.projected)
        self.assertTrue(res_b.telemetry.used_uncertainty)
        self.assertEqual(res_b.telemetry.llm_calls, 4)

    def test_6_v2_strict_0cm_discrete_rot_walkability_and_parse_fallback(self) -> None:
        """Verify strict 0cm gate, 90-deg SE(2) rotation rescue, walkability gate, and safe parse fallback."""
        # Narrow hallway-like pocket: 3.0m x 1.2m free zone along Y
        room = room_polygon_from_zup_xy([(0.0, 0.0), (1.3, 0.0), (1.3, 3.2), (0.0, 3.2)], 0.0, 2.8)
        adapter = ReSpaceAdapter()
        ctx = CanonicalScene(objects=[], room=room, metadata={"target_desc": "Modern fabric sofa"})

        # Sofa is 2.2m along local X and 0.85m along local Z -> cannot fit horizontally in 1.3m width without 90-deg rotation!
        # Wait: in ReSpace Y-up -> Z-up, size=[sx, sy, sz] maps local X->sx, local Y(up)->sy, local Z->sz.
        # Identity R_y -> R_z = T_Y_TO_Z has local X along +X, local Z along -Y. So 2.2m along X won't fit in 1.3m X!
        bad_sofa_json = json.dumps({
            "desc": "Modern fabric sofa",
            "size": [2.2, 0.8, 0.85],
            "pos": [0.65, 0.0, -1.6],
            "rot": [0.0, 0.0, 0.0, 1.0],
        })
        cfg = PluginConfig(
            mode="incremental",
            strict_0cm_gate=True,
            enable_escalation=False,
            enable_discrete_rot_search=True,
            enable_walkability_gate=True,
        )
        plugin = GeoPhysPlugin(adapter, cfg)
        res = plugin.infer(lambda *_a, **_kw: (bad_sofa_json, 0.01), prompt=("Modern fabric sofa", {}), context=ctx)
        self.assertTrue(res.gate_report.passed_strict, msg=f"90-deg rescue failed: {res.gate_report.to_dict()}")
        self.assertTrue(res.telemetry.projected)
        # Re-parse serialized ReSpace dict to verify zero quantization graze
        re_canon = adapter.to_canonical(res.output_native, context=ctx).objects[0]
        re_vr = verify_incremental(re_canon, ctx, cfg)
        self.assertTrue(re_vr.passed_strict)

        # Walkability test: blocking middle of a 1.0m corridor severs 2 navigable components
        corridor = room_polygon_from_zup_xy([(0.0, 0.0), (4.0, 0.0), (4.0, 1.2), (0.0, 1.2)], 0.0, 2.8)
        ctx_corr = CanonicalScene(objects=[], room=corridor)
        blocker = CanonicalObject(
            "blk", "Cabinet_Shelf_Desk", "floor_soft",
            center=np.array([2.0, 0.6, 0.45]), size=np.array([0.6, 1.05, 0.9]), rot_mat=np.eye(3)
        )
        vr_blk = verify_incremental(blocker, ctx_corr, cfg)
        self.assertTrue(vr_blk.walkway_severed)
        self.assertFalse(vr_blk.passed_strict)

        # Safe parse fallback test when LLM emits invalid syntax
        res_fb = plugin.infer(lambda *_a, **_kw: ("NOT_JSON!!!", 0.01), prompt=("Modern fabric sofa", {}), context=ctx)
        self.assertTrue(res_fb.gate_report.passed_strict)
        self.assertIsNotNone(res_fb.output_native)

    def test_7_full_cov_mahalanobis_map_powell_and_fixed_size(self) -> None:
        """Verify rigid fixed-size SE(2) default, optional shrink fallback, full-covariance MAP, and Powell."""
        # 1. Fixed-size rigid SE(2) vs allow_scale_shrink=True on an intentionally oversized box
        tight_room = room_polygon_from_zup_xy([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)], 0.0, 2.8)
        adapter = ReSpaceAdapter()
        ctx_tight = CanonicalScene(objects=[], room=tight_room, metadata={"target_desc": "Oversized table"})
        oversized_json = json.dumps({
            "desc": "Oversized table",
            "size": [1.10, 0.75, 1.10],
            "pos": [0.5, 0.0, -0.5],
            "rot": [0.0, 0.0, 0.0, 1.0],
        })

        cfg_rigid = PluginConfig(
            mode="incremental",
            strict_0cm_gate=True,
            enable_escalation=False,
            allow_scale_shrink=False,
            incremental_local_optimizer="Powell",
        )
        res_rigid = GeoPhysPlugin(adapter, cfg_rigid).infer(
            lambda *_a, **_kw: (oversized_json, 0.01), prompt=("Oversized table", {}), context=ctx_tight
        )
        self.assertFalse(res_rigid.gate_report.passed_strict)
        self.assertAlmostEqual(res_rigid.gate_report.scale_xy_applied, 1.0, places=4)
        self.assertAlmostEqual(float(res_rigid.output_native["size"][0]), 1.10, places=4)
        self.assertAlmostEqual(float(res_rigid.output_native["size"][2]), 1.10, places=4)

        cfg_shrink = PluginConfig(
            mode="incremental",
            strict_0cm_gate=True,
            enable_escalation=False,
            allow_scale_shrink=True,
            incremental_local_optimizer="Powell",
        )
        res_shrink = GeoPhysPlugin(adapter, cfg_shrink).infer(
            lambda *_a, **_kw: (oversized_json, 0.01), prompt=("Oversized table", {}), context=ctx_tight
        )
        self.assertTrue(res_shrink.gate_report.passed_strict)
        self.assertLess(res_shrink.gate_report.scale_xy_applied, 1.0)
        self.assertLess(float(res_shrink.output_native["size"][0]), 1.10)

        # 2. Correlated full-covariance Mahalanobis MAP vs equal-weight & diagonal
        open_room = room_polygon_from_zup_xy([(0.0, 0.0), (5.0, 0.0), (5.0, 5.0), (0.0, 5.0)], 0.0, 2.8)
        blocker = CanonicalObject(
            "blk", "Sofa", "floor_soft",
            center=np.array([2.5, 2.5, 0.4]), size=np.array([0.8, 0.8, 0.8]), rot_mat=np.eye(3), locked=True
        )
        dict_ad = DictSceneAdapter(axis_up="z", pos_key="center", size_key="size", rot_key="rot", cat_key="category")
        ctx_cov = CanonicalScene(objects=[blocker], room=open_room)

        # Correlated draws along diagonal x == y with mean near (2.5, 2.5) colliding with blocker
        draws_cov = [
            json.dumps({"category": "Chair", "center": [2.50, 2.50, 0.4], "size": [0.5, 0.5, 0.8], "rot": [0, 0, 0]}),
            json.dumps({"category": "Chair", "center": [3.30, 3.30, 0.4], "size": [0.5, 0.5, 0.8], "rot": [0, 0, 0]}),
            json.dumps({"category": "Chair", "center": [1.70, 1.70, 0.4], "size": [0.5, 0.5, 0.8], "rot": [0, 0, 0]}),
            json.dumps({"category": "Chair", "center": [2.90, 2.90, 0.4], "size": [0.5, 0.5, 0.8], "rot": [0, 0, 0]}),
        ]
        # Force all 4 draws invalid by keeping a second overlapping check? Wait: draws[1] is valid!
        # Let's make all 4 draws collide with a wide diagonal obstacle along x-y=0 or use 4 OOB draws along x=y.
        draws_oob_cov = [
            json.dumps({"category": "Chair", "center": [5.25, 5.25, 0.4], "size": [0.5, 0.5, 0.8], "rot": [0, 0, 0]}),
            json.dumps({"category": "Chair", "center": [4.95, 4.95, 0.4], "size": [0.5, 0.5, 0.8], "rot": [0, 0, 0]}),
            json.dumps({"category": "Chair", "center": [5.55, 5.55, 0.4], "size": [0.5, 0.5, 0.8], "rot": [0, 0, 0]}),
            json.dumps({"category": "Chair", "center": [5.15, 5.15, 0.4], "size": [0.5, 0.5, 0.8], "rot": [0, 0, 0]}),
        ]
        # All 4 points are OOB (corner (5,5) needs center <= (4.75, 4.75)); equal variance in x and y, strong +xy covariance!
        # Also place an obstacle at (4.6, 4.6) so moving along x=y to (4.0, 4.0) vs off-diagonal (4.7, 4.1) differs!
        corner_blk = CanonicalObject(
            "cblk", "Table", "floor_soft",
            center=np.array([4.65, 4.65, 0.4]), size=np.array([0.45, 0.45, 0.8]), rot_mat=np.eye(3), locked=True
        )
        ctx_cov2 = CanonicalScene(objects=[corner_blk], room=open_room)

        def run_mode(mode_name: str):
            idx = {"i": 0}
            def gen(_p, **_kw):
                out = draws_oob_cov[idx["i"]]
                idx["i"] += 1
                return out, 0.01
            cfg = PluginConfig(
                mode="incremental",
                strict_0cm_gate=True,
                max_sys2_samples=3,
                map_metric_mode=mode_name,
                cov_shrinkage_alpha=0.10,
                allow_scale_shrink=False,
                incremental_local_optimizer="Powell",
            )
            return GeoPhysPlugin(dict_ad, cfg).infer(gen, prompt="chair", context=ctx_cov2)

        r_eq = run_mode("equal")
        r_dg = run_mode("diag")
        r_fc = run_mode("full_cov")
        for r in (r_eq, r_dg, r_fc):
            self.assertTrue(r.gate_report.passed_strict)
        # Full covariance strongly prefers staying on the x == y manifold (|x - y| smaller than diagonal/equal)
        c_fc = r_fc.canonical_scene.objects[0].center
        c_dg = r_dg.canonical_scene.objects[0].center
        self.assertLessEqual(abs(float(c_fc[0] - c_fc[1])), abs(float(c_dg[0] - c_dg[1])) + 0.05)


if __name__ == "__main__":
    unittest.main()
