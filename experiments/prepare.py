"""Construct benchmark inputs from a user-supplied SSR-3DFRONT test parquet."""
from __future__ import annotations
import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple
import pandas as pd
import numpy as np
from run import EXP4_DIR, _init_gpu_gen, _make_cfg, _rollout_rows, ReSpaceAdapter, verify_incremental
from geophys_layout_guard.adapters import is_rectangular_room, room_polygon_from_yup_bounds
from geophys_layout_guard.schema import to_py


def select_all_non_rect_dense(parquet_path: str) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Select ALL dense (n_objects >= 5) non-rectangular rooms from SSR-3DFRONT test parquet (census=670)."""
    df = pd.read_parquet(parquet_path)
    non_rect_dense: List[Dict[str, Any]] = []

    for idx, row in df.iterrows():
        scene = to_py(row["scene"])
        bb = scene.get("bounds_bottom", [])
        bt = scene.get("bounds_top", [])
        objs = scene.get("objects", [])
        if not bb or not bt or len(bb) != len(bt) or len(objs) < 2:
            continue
        valid_objs = [
            o for o in objs
            if isinstance(o.get("desc"), str)
            and len(o["desc"].strip()) > 0
            and isinstance(o.get("size"), list)
            and len(o["size"]) == 3
            and all(float(v) > 1e-4 for v in o["size"])
            and isinstance(o.get("pos"), list)
            and len(o["pos"]) == 3
            and isinstance(o.get("rot"), list)
            and len(o["rot"]) == 4
        ]
        if len(valid_objs) < 2:
            continue
        room_poly = room_polygon_from_yup_bounds(bb, bt)
        if not room_poly.floor_polygon.is_valid or room_poly.floor_polygon.area <= 0.1:
            continue

        rect = is_rectangular_room(bb)
        if (not rect) and len(valid_objs) >= 5:
            non_rect_dense.append({
                "parquet_idx": int(idx),
                "file_id": str(row["file_id"]),
                "room_type": str(scene.get("room_type", row["room_type"])),
                "is_rectangular": False,
                "n_objects_total": len(valid_objs),
                "n_polygon_vertices": len(bb),
                "floor_area_m2": round(float(room_poly.floor_polygon.area), 4),
                "scene": {
                    "room_type": str(scene.get("room_type", row["room_type"])),
                    "bounds_top": bt,
                    "bounds_bottom": bb,
                    "objects": valid_objs,
                },
            })

    stats = {
        "parquet_path": parquet_path,
        "census_mode": "100pct_all_non_rectangular_dense_rooms",
        "total_parquet_rows": int(len(df)),
        "selected_count": int(len(non_rect_dense)),
        "selected_non_rectangular": int(len(non_rect_dense)),
        "selected_rectangular": 0,
        "selected_room_types": pd.Series([s["room_type"] for s in non_rect_dense]).value_counts().to_dict(),
        "selected_n_objects_min": int(min(s["n_objects_total"] for s in non_rect_dense)),
        "selected_n_objects_max": int(max(s["n_objects_total"] for s in non_rect_dense)),
        "selected_n_objects_mean": round(float(np.mean([s["n_objects_total"] for s in non_rect_dense])), 3),
    }
    return non_rect_dense, stats


def census(path):
    rooms, _ = select_all_non_rect_dense(str(path))
    if len(rooms) != 670:
        raise ValueError(f"Expected 670 eligible rooms, got {len(rooms)}. Check the test split.")
    rows = []
    for idx, room in enumerate(rooms):
        scene = room.pop("scene")
        items = [{key: ob[key] for key in ("desc", "size", "pos", "rot")} for ob in scene["objects"]]
        rows.append(dict(room, scene_idx=idx, bounds_top=scene["bounds_top"], bounds_bottom=scene["bounds_bottom"],
                         existing_objects=items[:-1], target_gt=items[-1]))
    eligible = [r["scene_idx"] for r in rows if r["n_polygon_vertices"] >= 6 and 6 <= r["n_objects_total"] <= 15]
    random.Random(42).shuffle(eligible)
    if sorted(eligible[:100]) != sorted(r["scene_idx"] for r in _rollout_rows()):
        raise ValueError("Room ordering does not reproduce the published rollout IDs")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", type=Path)
    parser.add_argument("--geometry-only", action="store_true", help="Prepare 8E/F and GT audit inputs without S0 generation")
    args = parser.parse_args()
    rows = census(args.parquet)
    EXP4_DIR.mkdir(parents=True, exist_ok=True)
    dest = EXP4_DIR / "rooms_670_v2.jsonl"
    if dest.exists():
        raise FileExistsError(f"Use a fresh GPG_WORK_DIR. Refusing to overwrite {dest}")
    if not args.geometry_only:
        gen = _init_gpu_gen()
        adapter, cfg = ReSpaceAdapter(), _make_cfg()
        for r in rows:
            scene = {k: r[k] for k in ("room_type", "bounds_top", "bounds_bottom")}
            scene["objects"] = r["existing_objects"]
            ctx = adapter.build_context(r["file_id"], scene, scene["objects"])
            tokens = gen.format_prompt_tensors(r["target_gt"]["desc"], scene)
            raw, _ = gen(tokens, do_sample=False, max_new_tokens=256)
            ok, parsed, _ = adapter.parse_raw(raw, context=ctx)
            obj = adapter.canonical_to_obj(adapter.to_canonical(parsed, context=ctx).objects[0]) if ok and parsed is not None else None
            valid = obj is not None and verify_incremental(adapter.obj_to_canonical(obj, obj_id="eval", locked=False), ctx, cfg).passed_strict
            r["S0"] = {"final_obj": obj, "strict_valid": bool(valid)}
    with dest.open("x", encoding="utf8") as fh:
        for r in rows:
            print(json.dumps(r, ensure_ascii=False), file=fh)
    print(f"Prepared {len(rows)} rooms at {dest}")


if __name__ == "__main__":
    main()
