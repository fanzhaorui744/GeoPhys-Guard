"""Plug-and-play layout adapters (HoloCode, ReSpace, generic Dict/JSON) and RTX 4050 generator wrapper."""

from __future__ import annotations

import ast
import copy
import json
import math
import re
import time
from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from shapely.geometry import Polygon

from .schema import (
    T_Y_TO_Z,
    T_Z_TO_Y,
    CanonicalObject,
    CanonicalScene,
    RoomPolygon,
    SemanticRoleClassifier,
    quat_wxyz_to_rotmat,
    quat_xyzw_to_rotmat,
    rotmat_to_quat_xyzw,
    rotmat_to_rotvec,
    rotvec_to_rotmat,
    to_py,
)


def is_rectangular_room(bounds_bottom: List[List[float]]) -> bool:
    """Return True if bounds_bottom defines an axis-aligned 4-vertex rectangle in Y-up XZ."""
    if len(bounds_bottom) != 4:
        return False
    coords = [(float(pt[0]), float(pt[2])) for pt in bounds_bottom]
    xs = sorted(set(c[0] for c in coords))
    zs = sorted(set(c[1] for c in coords))
    if len(xs) != 2 or len(zs) != 2:
        return False
    expected = {(xs[0], zs[0]), (xs[0], zs[1]), (xs[1], zs[0]), (xs[1], zs[1])}
    return expected == set(coords)


def room_polygon_from_yup_bounds(
    bounds_bottom: List[List[float]],
    bounds_top: Optional[List[List[float]]] = None,
) -> RoomPolygon:
    """Convert Y-up room boundary points [x, y, z] to canonical Z-up RoomPolygon."""
    bb = to_py(bounds_bottom)
    bt = to_py(bounds_top) if bounds_top is not None else bb
    # Y-up [x, y, z] -> Z-up [X=x, Y=-z, Z=y]
    poly_pts = [(float(pt[0]), -float(pt[2])) for pt in bb]
    floor_poly = Polygon(poly_pts)
    if not floor_poly.is_valid:
        floor_poly = floor_poly.buffer(0)
    z_min = float(min(float(pt[1]) for pt in bb))
    z_max = float(max(float(pt[1]) for pt in bt))
    return RoomPolygon(
        floor_polygon=floor_poly,
        z_min=z_min,
        z_max=z_max,
        is_rectangular=is_rectangular_room(bb),
        raw_bounds_bottom=bb,
        raw_bounds_top=bt,
    )


def room_polygon_from_zup_xy(
    xy_vertices: List[Tuple[float, float]],
    z_min: float = 0.0,
    z_max: float = 3.0,
) -> RoomPolygon:
    """Construct a RoomPolygon directly from Z-up XY vertices."""
    pts = [(float(x), float(y)) for x, y in xy_vertices]
    poly = Polygon(pts)
    if not poly.is_valid:
        poly = poly.buffer(0)
    xs = sorted(set(p[0] for p in pts))
    ys = sorted(set(p[1] for p in pts))
    is_rect = len(pts) == 4 and len(xs) == 2 and len(ys) == 2 and set(pts) == {
        (xs[0], ys[0]), (xs[0], ys[1]), (xs[1], ys[0]), (xs[1], ys[1])
    }
    return RoomPolygon(
        floor_polygon=poly,
        z_min=float(z_min),
        z_max=float(z_max),
        is_rectangular=is_rect,
        raw_bounds_bottom=[[x, z_min, -y] for x, y in pts],
        raw_bounds_top=[[x, z_max, -y] for x, y in pts],
    )


class BaseLayoutAdapter(ABC):
    """Interface converting framework-native layouts to and from CanonicalScene."""

    supports_incremental: bool = False
    supports_whole_scene: bool = True

    @abstractmethod
    def parse_raw(
        self, raw_output: Any, context: Optional[CanonicalScene] = None
    ) -> Tuple[bool, Optional[Any], Optional[str]]:
        """Validate and parse raw LLM text or structured objects."""

    @abstractmethod
    def to_canonical(
        self, native: Any, context: Optional[CanonicalScene] = None
    ) -> CanonicalScene:
        """Convert parsed native object(s) into a canonical Z-up CanonicalScene."""

    @abstractmethod
    def from_canonical(
        self, canonical: CanonicalScene, template: Any = None
    ) -> Any:
        """Convert refined/projected CanonicalScene back to native schema."""


class HoloCodeAdapter(BaseLayoutAdapter):
    """
    Adapter for HoloCode whole-scene `create(name=..., loc=..., rot=..., scale=..., des=...)`
    Python code or structured object lists `[{'name', 'loc', 'rot', 'scale', 'des'}, ...]`.
    """

    supports_incremental = False
    supports_whole_scene = True

    _CODE_FENCE_RE = re.compile(r"```(?:python)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)

    def __init__(self, emit_code: bool = False, rot_mode: str = "axis_angle") -> None:
        self.emit_code = emit_code
        self.rot_mode = rot_mode

    @staticmethod
    def _extract_create_calls_from_ast(tree: ast.AST) -> List[Dict[str, Any]]:
        items: List[Dict[str, Any]] = []
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            func_name = func.id if isinstance(func, ast.Name) else None
            if func_name != "create":
                continue

            arg_names = ["name", "loc", "rot", "scale", "obj_name", "des", "eval"]
            kw: Dict[str, Any] = {}
            valid_args = True
            for idx, arg in enumerate(node.args):
                if idx >= len(arg_names):
                    break
                try:
                    kw[arg_names[idx]] = ast.literal_eval(arg)
                except Exception:
                    valid_args = False
                    break
            if not valid_args:
                continue
            for k in node.keywords:
                if k.arg is None:
                    continue
                try:
                    kw[k.arg] = ast.literal_eval(k.value)
                except Exception:
                    valid_args = False
                    break
            if not valid_args or "name" not in kw or "loc" not in kw or "scale" not in kw:
                continue

            name = str(kw["name"]).strip()
            loc_raw = kw.get("loc", (0.0, 0.0, 0.0))
            rot_raw = kw.get("rot", (0.0, 0.0, 0.0))
            scale_raw = kw.get("scale", 1.0)
            des = str(kw.get("des") or kw.get("obj_name") or name).strip()

            try:
                loc = [float(v) for v in loc_raw]
                rot = [float(v) for v in rot_raw]
                if len(loc) != 3 or not all(math.isfinite(v) for v in loc):
                    continue
                if len(rot) not in (3, 4) or not all(math.isfinite(v) for v in rot):
                    continue
                if isinstance(scale_raw, (list, tuple)):
                    scale_val: Any = [float(v) for v in scale_raw]
                    if len(scale_val) != 3 or any(v <= 1e-4 or not math.isfinite(v) for v in scale_val):
                        continue
                else:
                    scale_val = float(scale_raw)
                    if scale_val <= 1e-4 or not math.isfinite(scale_val):
                        continue
            except Exception:
                continue

            items.append(
                {
                    "name": name,
                    "loc": loc,
                    "rot": rot,
                    "scale": scale_val,
                    "des": des,
                }
            )
        return items

    def parse_raw(
        self, raw_output: Any, context: Optional[CanonicalScene] = None
    ) -> Tuple[bool, Optional[List[Dict[str, Any]]], Optional[str]]:
        if isinstance(raw_output, list):
            cleaned: List[Dict[str, Any]] = []
            for idx, o in enumerate(raw_output):
                if not isinstance(o, dict) or "loc" not in o or "scale" not in o:
                    return False, None, f"invalid_object_at_{idx}"
                loc = [float(v) for v in o["loc"]]
                rot = [float(v) for v in o.get("rot", (0.0, 0.0, 0.0))]
                sc = o["scale"]
                scale_val: Any = [float(v) for v in sc] if isinstance(sc, (list, tuple, np.ndarray)) else float(sc)
                cleaned.append(
                    {
                        "name": str(o.get("name", f"obj_{idx}")),
                        "loc": loc,
                        "rot": rot,
                        "scale": scale_val,
                        "des": str(o.get("des", "Others")),
                    }
                )
            if not cleaned:
                return False, None, "empty_object_list"
            return True, cleaned, None

        if not isinstance(raw_output, str) or not raw_output.strip():
            return False, None, "empty_output"

        text = raw_output.strip()
        fenced = self._CODE_FENCE_RE.findall(text)
        if fenced:
            text = "\n".join(fenced)

        items: List[Dict[str, Any]] = []
        try:
            tree = ast.parse(text)
            items = self._extract_create_calls_from_ast(tree)
        except SyntaxError:
            for line in text.splitlines():
                s = line.strip()
                if "create(" not in s:
                    continue
                try:
                    tree = ast.parse(s)
                    items.extend(self._extract_create_calls_from_ast(tree))
                except Exception:
                    continue

        if not items:
            return False, None, "no_valid_create_calls"
        return True, items, None

    def _rot_to_mat(self, rot: List[float]) -> np.ndarray:
        if len(rot) == 4:
            return quat_wxyz_to_rotmat(tuple(rot))  # type: ignore[arg-type]
        if self.rot_mode == "axis_angle":
            return rotvec_to_rotmat(tuple(rot))  # type: ignore[arg-type]
        return rotvec_to_rotmat(tuple(rot))  # type: ignore[arg-type]

    def to_canonical(
        self, native: Any, context: Optional[CanonicalScene] = None
    ) -> CanonicalScene:
        objs_list: List[Dict[str, Any]]
        if isinstance(native, str):
            ok, parsed, err = self.parse_raw(native, context=context)
            if not ok or parsed is None:
                raise ValueError(f"Failed to parse HoloCode output: {err}")
            objs_list = parsed
        else:
            objs_list = list(native)

        canon_objs: List[CanonicalObject] = []
        for idx, ob in enumerate(objs_list):
            des = str(ob.get("des", "Others"))
            cat, role = SemanticRoleClassifier.classify(des)
            sc = ob["scale"]
            if isinstance(sc, (list, tuple, np.ndarray)):
                size_arr = np.array([float(sc[0]), float(sc[1]), float(sc[2])], dtype=np.float64)
                is_cubic = False
            else:
                s = float(sc)
                size_arr = np.array([s, s, s], dtype=np.float64)
                is_cubic = True

            rot_list = [float(v) for v in ob.get("rot", (0.0, 0.0, 0.0))]
            rot_mat = self._rot_to_mat(rot_list)
            center = np.asarray(ob["loc"], dtype=np.float64)

            canon_objs.append(
                CanonicalObject(
                    obj_id=str(ob.get("name", f"obj_{idx}")),
                    category=cat,
                    support_role=role,
                    center=center,
                    size=size_arr,
                    rot_mat=rot_mat,
                    is_cubic_proxy=is_cubic,
                    locked=False,
                    metadata={
                        "native_name": str(ob.get("name", f"obj_{idx}")),
                        "native_des": des,
                        "native_rot": rot_list,
                        "native_scale": to_py(sc),
                    },
                )
            )

        return CanonicalScene(
            objects=canon_objs,
            room=context.room if context is not None else None,
            scene_id=context.scene_id if context is not None else "",
            room_type=context.room_type if context is not None else "unknown",
        )

    @staticmethod
    def format_create_code(objs: List[Dict[str, Any]]) -> str:
        """Render a list of HoloCode dicts into executable `create(...)` lines."""
        lines = []
        for ob in objs:
            loc = [round(float(v), 4) for v in ob["loc"]]
            rot = [round(float(v), 4) for v in ob["rot"]]
            sc = ob["scale"]
            sc_repr = [round(float(v), 4) for v in sc] if isinstance(sc, (list, tuple)) else round(float(sc), 4)
            lines.append(
                f"create(name={ob['name']!r}, loc={loc}, rot={rot}, scale={sc_repr}, des={ob['des']!r})"
            )
        return "\n".join(lines)

    def from_canonical(
        self, canonical: CanonicalScene, template: Any = None
    ) -> Any:
        out_objs: List[Dict[str, Any]] = []
        for ob in canonical.objects:
            if "native_scale" in ob.metadata and ob.is_cubic_proxy:
                scale_out = ob.metadata["native_scale"]
            elif ob.is_cubic_proxy:
                scale_out = float(np.max(ob.size))
            else:
                scale_out = [round(float(v), 4) for v in ob.size.tolist()]

            rot_out = ob.metadata.get("native_rot")
            if rot_out is None:
                rot_out = [round(float(v), 4) for v in rotmat_to_rotvec(ob.rot_mat).tolist()]

            out_objs.append(
                {
                    "name": ob.metadata.get("native_name", ob.obj_id),
                    "loc": ob.center.copy(),
                    "rot": rot_out,
                    "scale": scale_out,
                    "des": ob.metadata.get("native_des", ob.category),
                }
            )
        if self.emit_code:
            return self.format_create_code(out_objs)
        return out_objs


class ReSpaceAdapter(BaseLayoutAdapter):
    """
    Lossless Y-up <-> Z-up adapter for ReSpace SSR JSON objects and rooms.
    Follows ReSpace convention: `pos = [cx, y_min, cz]`, `size = [sx, sy, sz]`, `rot = [qx, qy, qz, qw]`.
    """

    supports_incremental = True
    supports_whole_scene = True

    def parse_raw(
        self, raw_output: Any, context: Optional[CanonicalScene] = None
    ) -> Tuple[bool, Optional[Any], Optional[str]]:
        if isinstance(raw_output, dict):
            if "objects" in raw_output and isinstance(raw_output["objects"], list):
                cleaned_objs = []
                for idx, o in enumerate(raw_output["objects"]):
                    ok, co, err = self._validate_obj_dict(o)
                    if not ok or co is None:
                        return False, None, f"obj_{idx}_{err}"
                    cleaned_objs.append(co)
                scene_copy = dict(raw_output)
                scene_copy["objects"] = cleaned_objs
                return True, scene_copy, None
            return self._validate_obj_dict(raw_output)

        if not isinstance(raw_output, str) or not raw_output.strip():
            return False, None, "empty_output"

        text = raw_output.strip()
        # Strip markdown fences if present
        fenced = re.findall(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
        if fenced:
            text = fenced[-1].strip()
        obj = None
        try:
            obj = json.loads(text)
        except Exception as exc:
            # Recover balanced JSON object embedded inside explanatory text
            start = text.find("{")
            end = text.rfind("}")
            if start >= 0 and end > start:
                try:
                    obj = json.loads(text[start : end + 1])
                except Exception:
                    return False, None, f"json_decode_error: {exc}"
            else:
                return False, None, f"json_decode_error: {exc}"

        if not isinstance(obj, dict):
            return False, None, "not_a_dict"
        if "objects" in obj and isinstance(obj["objects"], list):
            return self.parse_raw(obj, context=context)
        return self._validate_obj_dict(obj)

    @staticmethod
    def _validate_obj_dict(obj: Any) -> Tuple[bool, Optional[Dict[str, Any]], Optional[str]]:
        if not isinstance(obj, dict):
            return False, None, "not_a_dict"
        desc = obj.get("desc")
        if not isinstance(desc, str) or len(desc.strip()) == 0:
            return False, None, "invalid_desc"

        for key, expected_len in (("size", 3), ("pos", 3), ("rot", 4)):
            val = obj.get(key)
            if not isinstance(val, list) or len(val) != expected_len:
                return False, None, f"invalid_{key}_shape"
            try:
                floats = [float(v) for v in val]
            except Exception:
                return False, None, f"non_numeric_{key}"
            if not all(math.isfinite(v) for v in floats):
                return False, None, f"non_finite_{key}"
            obj = dict(obj)
            obj[key] = floats

        if any(s <= 1e-4 for s in obj["size"]):
            return False, None, "non_positive_size"
        qnorm = math.sqrt(sum(v * v for v in obj["rot"]))
        if qnorm <= 1e-6:
            return False, None, "zero_norm_quaternion"

        return True, {
            "desc": desc,
            "size": obj["size"],
            "pos": obj["pos"],
            "rot": obj["rot"],
        }, None

    @staticmethod
    def obj_to_canonical(obj: Dict[str, Any], obj_id: str = "candidate", locked: bool = False) -> CanonicalObject:
        pos = np.asarray(obj["pos"], dtype=np.float64)
        size = np.asarray(obj["size"], dtype=np.float64)
        rot_xyzw = np.asarray(obj["rot"], dtype=np.float64)
        R_y = quat_xyzw_to_rotmat(rot_xyzw)
        center_y = np.array([pos[0], pos[1] + 0.5 * size[1], pos[2]], dtype=np.float64)

        center_z = T_Y_TO_Z @ center_y
        R_z = T_Y_TO_Z @ R_y
        cat, role = SemanticRoleClassifier.classify(str(obj["desc"]))

        return CanonicalObject(
            obj_id=obj_id,
            category=cat,
            support_role=role,
            center=center_z,
            size=size.copy(),
            rot_mat=R_z,
            is_cubic_proxy=False,
            locked=locked,
            metadata={
                "native_axis_up": "y",
                "desc": str(obj["desc"]),
                "native_rot_xyzw": [float(v) for v in rot_xyzw.tolist()],
            },
        )

    @staticmethod
    def canonical_to_obj(obj: CanonicalObject) -> Dict[str, Any]:
        center_y = T_Z_TO_Y @ obj.center
        size = obj.size
        pos_y = [
            round(float(center_y[0]), 4),
            round(float(center_y[1] - 0.5 * size[1]), 4),
            round(float(center_y[2]), 4),
        ]
        rot_out = obj.metadata.get("native_rot_xyzw")
        if rot_out is None:
            R_y = T_Z_TO_Y @ obj.rot_mat
            rot_out = [round(float(v), 5) for v in rotmat_to_quat_xyzw(R_y).tolist()]

        return {
            "desc": obj.metadata.get("desc", obj.category),
            "size": [round(float(v), 4) for v in size.tolist()],
            "pos": pos_y,
            "rot": list(rot_out),
        }

    def build_context(
        self,
        file_id: str,
        scene_dict: Dict[str, Any],
        existing_objects: List[Dict[str, Any]],
    ) -> CanonicalScene:
        """Build a CanonicalScene context from a ReSpace scene dict and locked existing objects."""
        room = room_polygon_from_yup_bounds(
            scene_dict["bounds_bottom"],
            scene_dict.get("bounds_top"),
        )
        canon_objs = [
            self.obj_to_canonical(o, obj_id=f"ctx_{idx}", locked=True)
            for idx, o in enumerate(existing_objects)
        ]
        return CanonicalScene(
            objects=canon_objs,
            room=room,
            scene_id=file_id,
            room_type=str(scene_dict.get("room_type", "unknown")),
            metadata={
                "bounds_bottom": to_py(scene_dict["bounds_bottom"]),
                "bounds_top": to_py(scene_dict.get("bounds_top", scene_dict["bounds_bottom"])),
            },
        )

    def to_canonical(
        self, native: Any, context: Optional[CanonicalScene] = None
    ) -> CanonicalScene:
        if isinstance(native, str):
            ok, parsed, err = self.parse_raw(native, context=context)
            if not ok or parsed is None:
                raise ValueError(f"Failed to parse ReSpace output: {err}")
            native = parsed

        if isinstance(native, dict) and "objects" in native:
            room = (
                room_polygon_from_yup_bounds(native["bounds_bottom"], native.get("bounds_top"))
                if "bounds_bottom" in native
                else (context.room if context is not None else None)
            )
            canon_objs = [
                self.obj_to_canonical(o, obj_id=f"obj_{idx}", locked=False)
                for idx, o in enumerate(native["objects"])
            ]
            return CanonicalScene(
                objects=canon_objs,
                room=room,
                scene_id=context.scene_id if context is not None else "",
                room_type=str(native.get("room_type", context.room_type if context else "unknown")),
            )

        cand = self.obj_to_canonical(native, obj_id="candidate", locked=False)
        return CanonicalScene(
            objects=[cand],
            room=context.room if context is not None else None,
            scene_id=context.scene_id if context is not None else "",
            room_type=context.room_type if context is not None else "unknown",
        )

    def from_canonical(
        self, canonical: CanonicalScene, template: Any = None
    ) -> Any:
        if len(canonical.objects) == 1 and (template is None or (isinstance(template, dict) and "objects" not in template)):
            return self.canonical_to_obj(canonical.objects[0])
        out: Dict[str, Any] = {
            "room_type": canonical.room_type,
            "objects": [self.canonical_to_obj(o) for o in canonical.objects],
        }
        if canonical.room is not None:
            out["bounds_bottom"] = canonical.room.raw_bounds_bottom
            out["bounds_top"] = canonical.room.raw_bounds_top
        return out


class DictSceneAdapter(BaseLayoutAdapter):
    """Generic plug-and-play adapter for custom VLM JSON scene schemas."""

    supports_incremental = True
    supports_whole_scene = True

    def __init__(
        self,
        axis_up: str = "z",
        pos_key: str = "center",
        size_key: str = "size",
        rot_key: str = "rot",
        cat_key: str = "category",
        origin: str = "center",  # "center" | "bottom_center"
    ) -> None:
        self.axis_up = axis_up.lower()
        self.pos_key = pos_key
        self.size_key = size_key
        self.rot_key = rot_key
        self.cat_key = cat_key
        self.origin = origin

    def parse_raw(
        self, raw_output: Any, context: Optional[CanonicalScene] = None
    ) -> Tuple[bool, Optional[Any], Optional[str]]:
        if isinstance(raw_output, str):
            try:
                raw_output = json.loads(raw_output.strip())
            except Exception as exc:
                return False, None, f"json_decode_error: {exc}"
        if isinstance(raw_output, dict) and "objects" in raw_output:
            if not isinstance(raw_output["objects"], list) or not raw_output["objects"]:
                return False, None, "invalid_objects_list"
            return True, raw_output, None
        if isinstance(raw_output, list) and raw_output:
            return True, raw_output, None
        if isinstance(raw_output, dict) and self.pos_key in raw_output and self.size_key in raw_output:
            return True, raw_output, None
        return False, None, "unrecognized_dict_schema"

    def _dict_to_canonical_obj(self, ob: Dict[str, Any], idx: int) -> CanonicalObject:
        pos = np.asarray(ob[self.pos_key], dtype=np.float64)
        size = np.asarray(ob[self.size_key], dtype=np.float64)
        rot_raw = ob.get(self.rot_key, [0.0, 0.0, 0.0])
        if len(rot_raw) == 4:
            R_native = quat_xyzw_to_rotmat(tuple(rot_raw))  # type: ignore[arg-type]
        else:
            R_native = rotvec_to_rotmat(tuple(rot_raw))  # type: ignore[arg-type]

        center_native = pos.copy()
        if self.origin == "bottom_center":
            up_idx = 1 if self.axis_up == "y" else 2
            center_native[up_idx] += 0.5 * size[up_idx]

        if self.axis_up == "y":
            center_z = T_Y_TO_Z @ center_native
            R_z = T_Y_TO_Z @ R_native
        else:
            center_z = center_native
            R_z = R_native

        cat_text = str(ob.get(self.cat_key, "Others"))
        cat, role = SemanticRoleClassifier.classify(cat_text)
        return CanonicalObject(
            obj_id=str(ob.get("id", f"obj_{idx}")),
            category=cat,
            support_role=role,
            center=center_z,
            size=size.copy(),
            rot_mat=R_z,
            is_cubic_proxy=False,
            metadata={"raw_dict": copy.deepcopy(ob), "native_axis_up": self.axis_up},
        )

    def _canonical_to_dict(self, obj: CanonicalObject) -> Dict[str, Any]:
        out = copy.deepcopy(obj.metadata.get("raw_dict", {}))
        center_native = (T_Z_TO_Y @ obj.center) if self.axis_up == "y" else obj.center.copy()
        if self.origin == "bottom_center":
            up_idx = 1 if self.axis_up == "y" else 2
            center_native[up_idx] -= 0.5 * obj.size[up_idx]
        out[self.pos_key] = [round(float(v), 4) for v in center_native.tolist()]
        out[self.size_key] = [round(float(v), 4) for v in obj.size.tolist()]
        out.setdefault(self.cat_key, obj.category)
        return out

    def to_canonical(
        self, native: Any, context: Optional[CanonicalScene] = None
    ) -> CanonicalScene:
        if isinstance(native, str):
            ok, parsed, err = self.parse_raw(native, context=context)
            if not ok or parsed is None:
                raise ValueError(f"Failed to parse DictScene output: {err}")
            native = parsed
        objs_in = native["objects"] if isinstance(native, dict) and "objects" in native else (native if isinstance(native, list) else [native])
        canon_objs = [self._dict_to_canonical_obj(o, idx) for idx, o in enumerate(objs_in)]
        return CanonicalScene(
            objects=canon_objs,
            room=context.room if context is not None else None,
            scene_id=context.scene_id if context is not None else "",
            room_type=context.room_type if context is not None else "unknown",
        )

    def from_canonical(
        self, canonical: CanonicalScene, template: Any = None
    ) -> Any:
        items = [self._canonical_to_dict(o) for o in canonical.objects]
        if isinstance(template, dict) and "objects" in template:
            out = dict(template)
            out["objects"] = items
            return out
        if len(items) == 1 and not isinstance(template, list):
            return items[0]
        return items


class HuggingFaceReSpaceGenerator:
    """
    Lazy-loaded local RTX 4050 wrapper for `gradient-spaces/respace-sg-llm-1.5b`.
    Applies PyTorch 2.0.1 `_safe_triu` bfloat16 patch and `use_fast=False` tokenizer handling.
    """

    SYSTEM_PROMPT = (
        "You are a world-class leading interior design expert. Your task is to add furniture "
        "given the descriptions in the header and the current list of furniture in the body. "
        "You must respond ONLY with a valid JSON string that matches precisely the *format* "
        "of the existing JSON in the request. Only output the JSON as a plain string and nothing else."
    )

    def __init__(
        self,
        model_path: str = r"g:\company\models\respace-sg-llm-1.5b",
        attn_implementation: Optional[str] = None,
    ) -> None:
        self.model_path = model_path
        self.attn_implementation = attn_implementation
        self._model = None
        self._tokenizer = None
        self.hw_info: Dict[str, Any] = {}

    def load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        torch_ver = tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2])
        if torch_ver < (2, 1) and not getattr(torch.triu, "_geophys_patched", False):
            orig_triu = torch.triu

            def _safe_triu(input: torch.Tensor, diagonal: int = 0, *, out: Optional[torch.Tensor] = None) -> torch.Tensor:
                if input.dtype == torch.bfloat16:
                    res = orig_triu(input.float(), diagonal=diagonal).to(torch.bfloat16)
                    if out is not None:
                        out.copy_(res)
                        return out
                    return res
                return orig_triu(input, diagonal=diagonal, out=out)

            _safe_triu._geophys_patched = True  # type: ignore[attr-defined]
            torch.triu = _safe_triu  # type: ignore[assignment]

        free_bytes, total_bytes = torch.cuda.mem_get_info()
        free_mb = free_bytes / (1024 ** 2)
        total_mb = total_bytes / (1024 ** 2)

        tokenizer = AutoTokenizer.from_pretrained(self.model_path, use_fast=False)
        tokenizer.pad_token_id = 151643

        import sys

        attn_impl = self.attn_implementation or ("sdpa" if torch_ver >= (2, 1) else "eager")

        if attn_impl == "sdpa" and sys.platform == "win32":
            if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
                torch.backends.cuda.enable_cudnn_sdp(False)
            if hasattr(torch.backends.cuda, "enable_mem_efficient_sdp"):
                torch.backends.cuda.enable_mem_efficient_sdp(True)
            try:
                import transformers.integrations.sdpa_attention as _sa

                if not getattr(_sa.use_gqa_in_sdpa, "_geophys_patched", False):
                    def _no_gqa_sdpa(*_args: Any, **_kwargs: Any) -> bool:
                        return False

                    _no_gqa_sdpa._geophys_patched = True  # type: ignore[attr-defined]
                    _sa.use_gqa_in_sdpa = _no_gqa_sdpa  # type: ignore[assignment]
            except Exception:
                pass

        if free_mb >= 3800.0:
            dtype_str = "bfloat16" if torch.cuda.is_bf16_supported() else "float16"
            torch_dtype = torch.bfloat16 if dtype_str == "bfloat16" else torch.float16
            model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                torch_dtype=torch_dtype,
                attn_implementation=attn_impl,
                device_map="cuda",
            )
            quant_mode = f"none ({dtype_str})"
        else:
            bnb_cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
            model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                quantization_config=bnb_cfg,
                attn_implementation=attn_impl,
                device_map="auto",
            )
            quant_mode = "4-bit NF4 (compute float16)"

        model.config.use_cache = True
        model.eval()
        self._model = model
        self._tokenizer = tokenizer
        self.hw_info = {
            "gpu_name": torch.cuda.get_device_name(0),
            "torch_version": torch.__version__,
            "free_vram_before_load_mb": round(free_mb, 1),
            "total_vram_mb": round(total_mb, 1),
            "attn_implementation": attn_impl,
            "quantization_dtype": quant_mode,
            "tokenizer_class": type(tokenizer).__name__,
        }

    def format_prompt_tensors(self, prompt_desc: str, sg_input_dict: Dict[str, Any]) -> Dict[str, Any]:
        """Format and tokenize a ReSpace `<instruction>` / `<scenegraph>` prompt for CUDA."""
        self.load()
        ordered = {
            "room_type": sg_input_dict["room_type"],
            "bounds_top": sg_input_dict["bounds_top"],
            "bounds_bottom": sg_input_dict["bounds_bottom"],
            "objects": [
                {
                    "desc": o["desc"],
                    "size": o["size"],
                    "pos": o["pos"],
                    "rot": o["rot"],
                }
                for o in sg_input_dict["objects"]
            ],
        }
        user_msg = (
            f"<instruction>\n\t<add>{prompt_desc}</add>\n</instruction>\n"
            f"<scenegraph>\n\t{json.dumps(ordered)}\n</scenegraph>"
        )
        messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ]
        chat_text = self._tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        toks = self._tokenizer(chat_text, return_tensors="pt")
        return {
            "input_ids": toks["input_ids"].to("cuda"),
            "attention_mask": toks["attention_mask"].to("cuda"),
            "input_tokens": int(toks["input_ids"].shape[1]),
        }

    def __call__(
        self,
        prompt: Any,
        *,
        do_sample: bool = False,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        max_new_tokens: int = 256,
    ) -> Tuple[str, float]:
        import torch

        self.load()
        if isinstance(prompt, dict) and "input_ids" in prompt:
            input_ids = prompt["input_ids"]
            attention_mask = prompt["attention_mask"]
        elif isinstance(prompt, tuple) and len(prompt) == 2:
            toks = self.format_prompt_tensors(prompt[0], prompt[1])
            input_ids = toks["input_ids"]
            attention_mask = toks["attention_mask"]
        else:
            raise TypeError("prompt must be pre-tokenized dict or (prompt_desc, sg_input_dict)")

        gen_cfg = copy.deepcopy(self._model.generation_config)
        gen_cfg.do_sample = do_sample
        gen_cfg.pad_token_id = 151643
        gen_cfg.eos_token_id = 151645
        if do_sample:
            gen_cfg.temperature = temperature
            gen_cfg.top_p = top_p
            gen_cfg.top_k = top_k
        else:
            gen_cfg.temperature = None
            gen_cfg.top_p = None
            gen_cfg.top_k = None

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = self._model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                generation_config=gen_cfg,
                max_new_tokens=max_new_tokens,
                use_cache=True,
            )
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0

        gen_ids = out[0][input_ids.shape[1]:]
        raw_text = self._tokenizer.decode(gen_ids, skip_special_tokens=True)
        return raw_text, dt


GeneratorFn = Callable[..., Any]
