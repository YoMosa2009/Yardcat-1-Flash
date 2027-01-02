#!/usr/bin/env python3
"""Zero-Dependency Multi-Dialect 3D Spatial Geometry Critic, Blueprint Renderer & Repair Engine.

Designed for YardCat-1-Flash (GLM-5.3-Flash) Closed-Loop Test-Time Compute (TTC) with ZERO retraining
and ZERO external 3D runtime dependencies (pure Python 3.10+ standard library).

Supported 3D Procedural & Mesh Dialects:
  1. Three.js / WebGL JavaScript & TypeScript (`THREE.BoxGeometry`, `CylinderGeometry`, `SphereGeometry`,
     `ConeGeometry`, `TorusGeometry`, `PlaneGeometry`, `CapsuleGeometry`, `THREE.Group` hierarchies,
     `const`/`let` arithmetic, array/loop symmetry unrolling).
  2. OpenSCAD (`cube`, `cylinder`, `sphere`, `translate`, `rotate`, `scale`, `union`, `difference` CSG
     cutters, `module` expansion, `for` loops, parametric variables).
  3. Blender Python (`bpy.ops.mesh.primitive_*_add`, `active_object.scale/dimensions/location/rotation_euler`,
     safe AST loop/variable evaluation, Z-up frame).
  4. Roblox Luau (`Instance.new("Part"|"WedgePart")`, `Vector3.new`, `CFrame.new`, `CFrame.Angles`,
     `math.rad`, `Enum.PartType.Cylinder` local-X height-axis trap detection, Y-up frame).
  5. Wavefront OBJ (`v` / `f` mesh topology: connected components, degenerate triangles, open boundary
     edges, and Divergence-Theorem signed-volume / inverted-normal winding-order verification).

Outputs:
  - Exact World-Space OBB -> AABB bounds for every primitive
  - Union-Find 3D Contact Graph connectivity (detects floating/detached islands + exact snap delta vectors)
  - Solid-body volumetric intersection / duplicate-at-origin clipping audit (CSG-cutter aware)
  - Ground-plane alignment, gravity Center-of-Mass (CoM) support-polygon stability, bilateral symmetry,
    and Y-up vs Z-up coordinate-frame confusion checks
  - Multi-View Orthographic ASCII Blueprint (Front + Side + Top) for text-only LLMs + Vector SVG Blueprint
  - Deterministic Geometric Quality Score in [0.0, 1.0] for Best-of-N selection & 1-turn self-repair prompts.
"""

from __future__ import annotations

import ast
import json
import math
import re
from dataclasses import dataclass, field
from typing import Any


# ==============================================================================
# 1. Core 3D Linear Algebra, OBB -> World AABB, and Safe Expression Evaluator
# ==============================================================================

Vec3 = tuple[float, float, float]
Mat3 = tuple[Vec3, Vec3, Vec3]

IDENTITY_MAT3: Mat3 = (
    (1.0, 0.0, 0.0),
    (0.0, 1.0, 0.0),
    (0.0, 0.0, 1.0),
)


def vec_add(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def vec_sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def vec_mul(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] * b[0], a[1] * b[1], a[2] * b[2])


def vec_scale(a: Vec3, s: float) -> Vec3:
    return (a[0] * s, a[1] * s, a[2] * s)


def vec_dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def vec_cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def vec_norm(a: Vec3) -> float:
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def mat3_mul(A: Mat3, B: Mat3) -> Mat3:
    return tuple(
        tuple(sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3))  # type: ignore[return-value]
        for i in range(3)
    )  # type: ignore[return-value]


def mat3_vec(A: Mat3, v: Vec3) -> Vec3:
    return (
        A[0][0] * v[0] + A[0][1] * v[1] + A[0][2] * v[2],
        A[1][0] * v[0] + A[1][1] * v[1] + A[1][2] * v[2],
        A[2][0] * v[0] + A[2][1] * v[1] + A[2][2] * v[2],
    )


def rot_x(rx: float) -> Mat3:
    c, s = math.cos(rx), math.sin(rx)
    return ((1.0, 0.0, 0.0), (0.0, c, -s), (0.0, s, c))


def rot_y(ry: float) -> Mat3:
    c, s = math.cos(ry), math.sin(ry)
    return ((c, 0.0, s), (0.0, 1.0, 0.0), (-s, 0.0, c))


def rot_z(rz: float) -> Mat3:
    c, s = math.cos(rz), math.sin(rz)
    return ((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0))


def euler_matrix(rx: float, ry: float, rz: float, order: str = "XYZ_INTRINSIC") -> Mat3:
    """Construct exact 3x3 rotation matrix respecting dialect convention:
    - Three.js default Euler('XYZ') & Roblox CFrame.Angles(rx,ry,rz): R = Rx(rx) @ Ry(ry) @ Rz(rz)
    - Blender default Euler('XYZ') & OpenSCAD rotate([rx,ry,rz]): extrinsic XYZ = Rz(rz) @ Ry(ry) @ Rx(rx)
    """
    if order == "EXTRINSIC_XYZ":
        return mat3_mul(rot_z(rz), mat3_mul(rot_y(ry), rot_x(rx)))
    return mat3_mul(rot_x(rx), mat3_mul(rot_y(ry), rot_z(rz)))


@dataclass
class AABB3D:
    min_pt: Vec3
    max_pt: Vec3

    @property
    def size(self) -> Vec3:
        return (
            max(0.0, self.max_pt[0] - self.min_pt[0]),
            max(0.0, self.max_pt[1] - self.min_pt[1]),
            max(0.0, self.max_pt[2] - self.min_pt[2]),
        )

    @property
    def center(self) -> Vec3:
        return (
            0.5 * (self.min_pt[0] + self.max_pt[0]),
            0.5 * (self.min_pt[1] + self.max_pt[1]),
            0.5 * (self.min_pt[2] + self.max_pt[2]),
        )

    @property
    def volume(self) -> float:
        sx, sy, sz = self.size
        return sx * sy * sz

    def intersection_volume(self, other: AABB3D) -> float:
        ox = max(0.0, min(self.max_pt[0], other.max_pt[0]) - max(self.min_pt[0], other.min_pt[0]))
        oy = max(0.0, min(self.max_pt[1], other.max_pt[1]) - max(self.min_pt[1], other.min_pt[1]))
        oz = max(0.0, min(self.max_pt[2], other.max_pt[2]) - max(self.min_pt[2], other.min_pt[2]))
        return ox * oy * oz

    def gap_vector_to(self, other: AABB3D) -> Vec3:
        """Shortest translation delta (dx, dy, dz) applied to `self` so `self` touches `other`'s AABB."""
        dx = 0.0
        if self.max_pt[0] < other.min_pt[0]:
            dx = other.min_pt[0] - self.max_pt[0]
        elif self.min_pt[0] > other.max_pt[0]:
            dx = other.max_pt[0] - self.min_pt[0]

        dy = 0.0
        if self.max_pt[1] < other.min_pt[1]:
            dy = other.min_pt[1] - self.max_pt[1]
        elif self.min_pt[1] > other.max_pt[1]:
            dy = other.max_pt[1] - self.min_pt[1]

        dz = 0.0
        if self.max_pt[2] < other.min_pt[2]:
            dz = other.min_pt[2] - self.max_pt[2]
        elif self.min_pt[2] > other.max_pt[2]:
            dz = other.max_pt[2] - self.min_pt[2]
        return (dx, dy, dz)

    def surface_distance(self, other: AABB3D) -> float:
        return vec_norm(self.gap_vector_to(other))


@dataclass
class Primitive3D:
    name: str
    kind: str  # box, cylinder, sphere, cone, torus, plane, wedge, mesh
    center: Vec3
    local_extents: Vec3  # full (width_x, height_y, depth_z) before rotation
    rotation_mat: Mat3 = IDENTITY_MAT3
    euler_rad: Vec3 = (0.0, 0.0, 0.0)
    is_cutter: bool = False  # True for OpenSCAD difference() negative volumes
    meta: dict[str, Any] = field(default_factory=dict)

    def world_aabb(self) -> AABB3D:
        hx, hy, hz = 0.5 * abs(self.local_extents[0]), 0.5 * abs(self.local_extents[1]), 0.5 * abs(self.local_extents[2])
        R = self.rotation_mat
        # Exact analytical OBB -> AABB half-extents: ex_i = sum_j |R_{i,j}| * h_j
        wx = abs(R[0][0]) * hx + abs(R[0][1]) * hy + abs(R[0][2]) * hz
        wy = abs(R[1][0]) * hx + abs(R[1][1]) * hy + abs(R[1][2]) * hz
        wz = abs(R[2][0]) * hx + abs(R[2][1]) * hy + abs(R[2][2]) * hz
        cx, cy, cz = self.center
        return AABB3D((cx - wx, cy - wy, cz - wz), (cx + wx, cy + wy, cz + wz))


@dataclass
class GeometryIssue:
    severity: str  # "CRITICAL", "WARNING"
    code: str      # "FLOATING_PART", "SOLID_CLIPPING", "DUPLICATE_MESH", "GROUND_OFFSET", "COM_TIPPING", "AXIS_CONFUSION", "ROBLOX_CYLINDER_AXIS", "ASYMMETRY", "INVERTED_NORMALS", "NON_MANIFOLD"
    parts: list[str]
    message: str
    repair_hint: str


@dataclass
class GeometryAuditReport:
    dialect: str
    up_axis: str  # "Y" or "Z"
    part_count: int
    connected_components: int
    scene_aabb: AABB3D | None
    center_of_mass: Vec3 | None
    score: float
    passed: bool
    issues: list[GeometryIssue]
    parts_summary: list[dict[str, Any]]
    ascii_multiview: str
    svg_multiview: str


# ==============================================================================
# 2. Safe Parametric Arithmetic Evaluator (JS / Python / OpenSCAD / Luau)
# ==============================================================================

class SafeMathEnv:
    """Evaluates arithmetic expressions & named variables safely via Python AST (never raw eval)."""

    SAFE_FUNCS: dict[str, Any] = {
        "sin": math.sin,
        "cos": math.cos,
        "tan": math.tan,
        "asin": math.asin,
        "acos": math.acos,
        "atan": math.atan,
        "atan2": math.atan2,
        "sqrt": math.sqrt,
        "abs": abs,
        "min": min,
        "max": max,
        "floor": math.floor,
        "ceil": math.ceil,
        "round": round,
        "pow": pow,
        "radians": math.radians,
        "rad": math.radians,
        "degrees": math.degrees,
        "deg": math.degrees,
        # OpenSCAD degree trig functions
        "sind": lambda d: math.sin(math.radians(d)),
        "cosd": lambda d: math.cos(math.radians(d)),
        "tand": lambda d: math.tan(math.radians(d)),
    }

    def __init__(self, openscad_deg_trig: bool = False) -> None:
        self.vars: dict[str, Any] = {
            "PI": math.pi,
            "pi": math.pi,
            "TAU": 2.0 * math.pi,
            "tau": 2.0 * math.pi,
            "E": math.e,
            "true": True,
            "false": False,
            "True": True,
            "False": False,
        }
        self.openscad_deg_trig = openscad_deg_trig

    def clone(self) -> SafeMathEnv:
        c = SafeMathEnv(openscad_deg_trig=self.openscad_deg_trig)
        c.vars = dict(self.vars)
        return c

    def _preprocess(self, expr: str) -> str:
        s = expr.strip().rstrip(";,")
        s = re.sub(r"\bMath\.PI\b", "PI", s)
        s = re.sub(r"\bmath\.pi\b", "PI", s)
        s = re.sub(r"\bMath\.([a-zA-Z0-9_]+)\b", r"\1", s)
        s = re.sub(r"\bmath\.([a-zA-Z0-9_]+)\b", r"\1", s)
        # JS ternary `cond ? a : b` -> simple fallback if no nested colons
        if "?" in s and ":" in s:
            m = re.match(r"^([^?]+)\?([^:]+):(.+)$", s)
            if m:
                s = f"({m.group(2).strip()}) if ({m.group(1).strip()}) else ({m.group(3).strip()})"
        return s

    def eval_any(self, expr: str) -> Any:
        s = self._preprocess(expr)
        if not s:
            return 0.0
        node = ast.parse(s, mode="eval").body
        return self._eval_node(node)

    def eval_float(self, expr: str, default: float = 0.0) -> float:
        try:
            v = self.eval_any(expr)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
                return float(v)
        except Exception:
            pass
        return default

    def eval_vec3(self, expr: str, default: Vec3 = (0.0, 0.0, 0.0)) -> Vec3:
        try:
            v = self.eval_any(expr)
            if isinstance(v, (list, tuple)) and len(v) >= 3:
                return (float(v[0]), float(v[1]), float(v[2]))
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                f = float(v)
                return (f, f, f)
        except Exception:
            pass
        return default

    def _eval_node(self, node: ast.AST) -> Any:
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            if node.id in self.vars:
                return self.vars[node.id]
            raise KeyError(node.id)
        if isinstance(node, (ast.List, ast.Tuple)):
            return [self._eval_node(e) for e in node.elts]
        if isinstance(node, ast.UnaryOp):
            val = self._eval_node(node.operand)
            if isinstance(node.op, ast.USub):
                if isinstance(val, list):
                    return [-float(x) for x in val]
                return -val
            if isinstance(node.op, ast.UAdd):
                return +val
            if isinstance(node.op, ast.Not):
                return not bool(val)
        if isinstance(node, ast.BinOp):
            l = self._eval_node(node.left)
            r = self._eval_node(node.right)
            if isinstance(l, list) and isinstance(r, list) and len(l) == len(r):
                if isinstance(node.op, ast.Add):
                    return [a + b for a, b in zip(l, r)]
                if isinstance(node.op, ast.Sub):
                    return [a - b for a, b in zip(l, r)]
            if isinstance(l, list) and isinstance(r, (int, float)):
                if isinstance(node.op, ast.Mult):
                    return [a * r for a in l]
                if isinstance(node.op, ast.Div):
                    return [a / r for a in l]
            if isinstance(node.op, ast.Add):
                return l + r
            if isinstance(node.op, ast.Sub):
                return l - r
            if isinstance(node.op, ast.Mult):
                return l * r
            if isinstance(node.op, ast.Div):
                return l / r
            if isinstance(node.op, ast.FloorDiv):
                return l // r
            if isinstance(node.op, ast.Mod):
                return l % r
            if isinstance(node.op, ast.Pow):
                return l ** r
        if isinstance(node, ast.IfExp):
            cond = self._eval_node(node.test)
            return self._eval_node(node.body if cond else node.orelse)
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and len(node.comparators) == 1:
            l = self._eval_node(node.left)
            r = self._eval_node(node.comparators[0])
            op = node.ops[0]
            if isinstance(op, ast.Lt):
                return l < r
            if isinstance(op, ast.LtE):
                return l <= r
            if isinstance(op, ast.Gt):
                return l > r
            if isinstance(op, ast.GtE):
                return l >= r
            if isinstance(op, ast.Eq):
                return l == r
            if isinstance(op, ast.NotEq):
                return l != r
        if isinstance(node, ast.Subscript):
            arr = self._eval_node(node.value)
            idx = self._eval_node(node.slice)
            return arr[int(idx)]
        if isinstance(node, ast.Call):
            fn_name = ""
            if isinstance(node.func, ast.Name):
                fn_name = node.func.id
            elif isinstance(node.func, ast.Attribute):
                fn_name = node.func.attr
            if fn_name in ("new", "Vector3"):
                return [self._eval_node(a) for a in node.args]
            if self.openscad_deg_trig and fn_name in ("sin", "cos", "tan"):
                fn_name = fn_name + "d"
            fn = self.SAFE_FUNCS.get(fn_name)
            if fn is not None:
                args = [self._eval_node(a) for a in node.args]
                return fn(*args)
        raise ValueError(f"Unsupported AST expression: {ast.dump(node)}")


def split_top_level_args(arg_str: str) -> list[str]:
    out: list[str] = []
    cur: list[str] = []
    depth = 0
    in_str: str | None = None
    for ch in arg_str:
        if in_str:
            cur.append(ch)
            if ch == in_str:
                in_str = None
            continue
        if ch in ("'", '"'):
            in_str = ch
            cur.append(ch)
        elif ch in "([{":
            depth += 1
            cur.append(ch)
        elif ch in ")]}":
            depth = max(0, depth - 1)
            cur.append(ch)
        elif ch == "," and depth == 0:
            s = "".join(cur).strip()
            if s:
                out.append(s)
            cur = []
        else:
            cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        out.append(tail)
    return out


def _extract_balanced_call(text: str, fn_name: str) -> str | None:
    """Extract argument substring inside `fn_name(...)` supporting nested parentheses like `math.rad(90)`."""
    m = re.search(rf"\b{re.escape(fn_name)}\s*\(", text)
    if not m:
        return None
    p_start = m.end() - 1
    depth = 0
    for i in range(p_start, len(text)):
        if text[i] == "(":
            depth += 1
        elif text[i] == ")":
            depth -= 1
            if depth == 0:
                return text[p_start + 1 : i]
    return text[p_start + 1 :]


def strip_markdown_code(raw: str) -> str:
    blocks = re.findall(r"```(?:javascript|js|typescript|ts|html|python|py|openscad|scad|lua|luau|obj)?\s*\n(.*?)```", raw, re.S | re.I)
    if blocks:
        # Prefer the longest code block (typically the full 3D scene implementation)
        return max(blocks, key=len)
    return raw


def detect_3d_dialect(code: str) -> str:
    c = code
    if "THREE." in c or "BoxGeometry" in c or "CylinderGeometry" in c or "MeshStandardMaterial" in c:
        return "threejs"
    if "bpy.ops.mesh" in c or "import bpy" in c or "bmesh" in c:
        return "blender_bpy"
    if "Instance.new" in c or "Vector3.new" in c or "CFrame.new" in c:
        return "roblox_luau"
    if re.search(r"\b(cube|cylinder|sphere|translate|difference|union)\s*\(", c) and ";" in c:
        return "openscad"
    if re.search(r"(?m)^v\s+-?\d", c) and re.search(r"(?m)^f\s+\d", c):
        return "obj_mesh"
    return "unknown"


# ==============================================================================
# 3. Dialect 1: Three.js / WebGL Static Scene-Graph & Loop-Unrolling Parser
# ==============================================================================

def _extract_js_block(text: str, open_brace_idx: int) -> tuple[str, int]:
    depth = 0
    for i in range(open_brace_idx, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[open_brace_idx + 1 : i], i + 1
    return text[open_brace_idx + 1 :], len(text)


def _unroll_simple_js_loops(code: str, env: SafeMathEnv) -> str:
    """Unroll common 3D symmetry loops like `for (const sx of [-1, 1])` or `[[-1,-1],[1,1]].forEach(...)`."""
    out = code
    # Pattern A: for (const/let x of [a, b, ...]) { body }
    pat_of = re.compile(r"for\s*\(\s*(?:const|let|var)\s+(\[[^\]]+\]|[a-zA-Z_$][a-zA-Z0-9_$]*)\s+of\s+(\[.*?\])\s*\)\s*\{", re.S)
    for _ in range(6):
        m = pat_of.search(out)
        if not m:
            break
        var_pat = m.group(1).strip()
        arr_expr = m.group(2).strip()
        brace_idx = m.end() - 1
        body, end_idx = _extract_js_block(out, brace_idx)
        try:
            items = env.eval_any(arr_expr)
            if not isinstance(items, list) or len(items) > 32:
                break
        except Exception:
            break
        expanded = []
        for idx_i, item in enumerate(items):
            chunk = body
            if var_pat.startswith("[") and isinstance(item, list):
                names = [n.strip() for n in var_pat.strip("[]").split(",")]
                decls = "; ".join(f"const {nm} = {repr(val)}" for nm, val in zip(names, item))
            else:
                decls = f"const {var_pat} = {repr(item)}"
            # Make inner const/let variable names unique per loop iteration so meshes don't overwrite each other!
            local_vars = re.findall(r"\b(?:const|let|var)\s+([a-zA-Z_$][a-zA-Z0-9_$]*)\s*=", chunk)
            for lv in set(local_vars):
                chunk = re.sub(rf"\b{re.escape(lv)}\b", f"{lv}__iter{idx_i}", chunk)
            expanded.append(f"{decls};\n{chunk}")
        out = out[: m.start()] + "\n".join(expanded) + out[end_idx:]

    # Pattern B: for (let i = 0; i < N; i++) { body } for small N <= 24
    pat_c = re.compile(
        r"for\s*\(\s*(?:let|var)\s+([a-zA-Z_$][a-zA-Z0-9_$]*)\s*=\s*(-?\d+)\s*;\s*\1\s*(<=|<)\s*(-?\d+)\s*;\s*\1(?:\+\+|\+=\s*1)\s*\)\s*\{",
        re.S,
    )
    for _ in range(6):
        m = pat_c.search(out)
        if not m:
            break
        vname, start_s, op_s, lim_s = m.group(1), m.group(2), m.group(3), m.group(4)
        start_v, lim_v = int(start_s), int(lim_s)
        stop_v = lim_v + 1 if op_s == "<=" else lim_v
        if stop_v - start_v > 24 or stop_v < start_v:
            break
        body, end_idx = _extract_js_block(out, m.end() - 1)
        expanded = []
        for idx_i, val in enumerate(range(start_v, stop_v)):
            chunk = body
            local_vars = re.findall(r"\b(?:const|let|var)\s+([a-zA-Z_$][a-zA-Z0-9_$]*)\s*=", chunk)
            for lv in set(local_vars):
                chunk = re.sub(rf"\b{re.escape(lv)}\b", f"{lv}__for{idx_i}", chunk)
            chunk = re.sub(rf"\b{re.escape(vname)}\b", str(val), chunk)
            expanded.append(chunk)
        out = out[: m.start()] + "\n".join(expanded) + out[end_idx:]
    return out


def _three_geom_extents(gtype: str, args: list[float]) -> tuple[str, Vec3]:
    gt = gtype.replace("BufferGeometry", "Geometry")
    if gt == "BoxGeometry":
        w = args[0] if len(args) > 0 else 1.0
        h = args[1] if len(args) > 1 else 1.0
        d = args[2] if len(args) > 2 else 1.0
        return "box", (w, h, d)
    if gt == "CylinderGeometry":
        rt = args[0] if len(args) > 0 else 1.0
        rb = args[1] if len(args) > 1 else rt
        h = args[2] if len(args) > 2 else 1.0
        rmax = max(abs(rt), abs(rb))
        return "cylinder", (2.0 * rmax, h, 2.0 * rmax)
    if gt == "ConeGeometry":
        r = args[0] if len(args) > 0 else 1.0
        h = args[1] if len(args) > 1 else 1.0
        return "cone", (2.0 * r, h, 2.0 * r)
    if gt == "SphereGeometry":
        r = args[0] if len(args) > 0 else 1.0
        return "sphere", (2.0 * r, 2.0 * r, 2.0 * r)
    if gt == "CapsuleGeometry":
        r = args[0] if len(args) > 0 else 0.5
        length = args[1] if len(args) > 1 else 1.0
        return "cylinder", (2.0 * r, length + 2.0 * r, 2.0 * r)
    if gt == "TorusGeometry":
        R = args[0] if len(args) > 0 else 1.0
        tube = args[1] if len(args) > 1 else 0.4
        outer = 2.0 * (R + tube)
        # Three.js TorusGeometry lies in XY plane by default!
        return "torus", (outer, outer, 2.0 * tube)
    if gt == "PlaneGeometry":
        w = args[0] if len(args) > 0 else 1.0
        h = args[1] if len(args) > 1 else 1.0
        # Three.js PlaneGeometry lies in XY plane by default (thin Z)!
        return "plane", (w, h, 0.01)
    return "box", (1.0, 1.0, 1.0)


def parse_threejs_scene(raw_code: str) -> list[Primitive3D]:
    code = strip_markdown_code(raw_code)
    # Remove single-line and block comments
    code = re.sub(r"//[^\n]*", "", code)
    code = re.sub(r"/\*.*?\*/", "", code, flags=re.S)

    env = SafeMathEnv()
    # Expand comma-chained JS declarations `const a = 1, b = 2, c = 3;` -> individual `const` statements!
    def _expand_chained_decl(m_decl: re.Match[str]) -> str:
        kw, body_decl = m_decl.group(1), m_decl.group(2)
        clauses = split_top_level_args(body_decl)
        if len(clauses) > 1 and all("=" in cl for cl in clauses):
            return "; ".join(f"{kw} {cl}" for cl in clauses)
        return m_decl.group(0)

    code = re.sub(r"\b(const|let|var)\s+([^;\n]+)", _expand_chained_decl, code)

    # Pre-load top-level scalar/array constants first so loop bounds can reference them
    for m in re.finditer(r"\b(?:const|let|var)\s+([a-zA-Z_$][a-zA-Z0-9_$]*)\s*=\s*([^;\n]+)", code):
        vname, expr = m.group(1), m.group(2).strip()
        if "THREE." not in expr and "new " not in expr and "document." not in expr:
            try:
                env.vars[vname] = env.eval_any(expr)
            except Exception:
                pass

    code = _unroll_simple_js_loops(code, env)

    geoms: dict[str, tuple[str, Vec3]] = {}
    nodes: dict[str, dict[str, Any]] = {}

    def ensure_node(name: str, is_mesh: bool = False, kind: str = "group", ext: Vec3 = (0.0, 0.0, 0.0)) -> dict[str, Any]:
        if name not in nodes:
            nodes[name] = {
                "name": name,
                "is_mesh": is_mesh,
                "kind": kind,
                "extents": ext,
                "pos": [0.0, 0.0, 0.0],
                "rot": [0.0, 0.0, 0.0],
                "scale": [1.0, 1.0, 1.0],
                "parent": None,
            }
        return nodes[name]

    # Split statements by semicolon or newline
    stmts = [s.strip() for s in re.split(r"[;\n]+", code) if s.strip()]
    for st in stmts:
        # 0. Scalar/array constant update
        m_var = re.match(r"^(?:const|let|var)\s+([a-zA-Z_$][a-zA-Z0-9_$]*)\s*=\s*(.+)$", st)
        if m_var:
            vname, rhs = m_var.group(1), m_var.group(2).strip()
            if "THREE." not in rhs and "new " not in rhs:
                try:
                    env.vars[vname] = env.eval_any(rhs)
                    continue
                except Exception:
                    pass

            # 1. Geometry variable: const boxGeo = new THREE.BoxGeometry(w, h, d)
            m_geo = re.match(r"^new\s+(?:THREE\.)?([A-Za-z]+(?:Buffer)?Geometry)\s*\((.*)\)$", rhs)
            if m_geo:
                gtype = m_geo.group(1)
                args = [env.eval_float(a, 1.0) for a in split_top_level_args(m_geo.group(2))]
                geoms[vname] = _three_geom_extents(gtype, args)
                continue

            # 2. Group node: const car = new THREE.Group() / Object3D()
            if re.match(r"^new\s+(?:THREE\.)?(?:Group|Object3D|Scene)\s*\(", rhs):
                ensure_node(vname, is_mesh=False)
                continue

            # 3. Mesh with inline geometry: const body = new THREE.Mesh(new THREE.BoxGeometry(...), mat)
            m_inline = re.match(
                r"^new\s+(?:THREE\.)?Mesh\s*\(\s*new\s+(?:THREE\.)?([A-Za-z]+(?:Buffer)?Geometry)\s*\((.*?)\)\s*(?:,.*)?\)$",
                rhs,
            )
            if m_inline:
                gtype = m_inline.group(1)
                args = [env.eval_float(a, 1.0) for a in split_top_level_args(m_inline.group(2))]
                kind, ext = _three_geom_extents(gtype, args)
                ensure_node(vname, is_mesh=True, kind=kind, ext=ext)
                continue

            # 4. Mesh referencing named geometry variable: const wheel1 = new THREE.Mesh(wheelGeo, mat)
            m_ref = re.match(r"^new\s+(?:THREE\.)?Mesh\s*\(\s*([a-zA-Z_$][a-zA-Z0-9_$]*)\s*(?:,.*)?\)$", rhs)
            if m_ref:
                gvar = m_ref.group(1)
                if gvar in geoms:
                    kind, ext = geoms[gvar]
                    ensure_node(vname, is_mesh=True, kind=kind, ext=ext)
                    continue

        # 5. Transform setters: obj.position.set(x, y, z) / rotation.set / scale.set / scale.setScalar(s)
        m_set = re.match(r"^([a-zA-Z_$][a-zA-Z0-9_$]*)\.(position|rotation|scale)\.set\s*\((.*)\)$", st)
        if m_set and m_set.group(1) in nodes:
            nd = nodes[m_set.group(1)]
            prop = m_set.group(2)
            vals = [env.eval_float(a, 0.0) for a in split_top_level_args(m_set.group(3))]
            key = {"position": "pos", "rotation": "rot", "scale": "scale"}[prop]
            if len(vals) >= 3:
                nd[key] = [vals[0], vals[1], vals[2]]
            continue

        m_scalar = re.match(r"^([a-zA-Z_$][a-zA-Z0-9_$]*)\.scale\.setScalar\s*\((.*)\)$", st)
        if m_scalar and m_scalar.group(1) in nodes:
            sv = env.eval_float(m_scalar.group(2), 1.0)
            nodes[m_scalar.group(1)]["scale"] = [sv, sv, sv]
            continue

        # 6. Axis assignment: obj.position.y = ... / += ...
        m_ax = re.match(r"^([a-zA-Z_$][a-zA-Z0-9_$]*)\.(position|rotation|scale)\.([xyz])\s*(=|\+=|-=)\s*(.+)$", st)
        if m_ax and m_ax.group(1) in nodes:
            nd = nodes[m_ax.group(1)]
            key = {"position": "pos", "rotation": "rot", "scale": "scale"}[m_ax.group(2)]
            ax_i = {"x": 0, "y": 1, "z": 2}[m_ax.group(3)]
            op = m_ax.group(4)
            val = env.eval_float(m_ax.group(5), 0.0)
            if op == "=":
                nd[key][ax_i] = val
            elif op == "+=":
                nd[key][ax_i] += val
            elif op == "-=":
                nd[key][ax_i] -= val
            continue

        # 7. Hierarchy parenting: parent.add(child1, child2, ...)
        m_add = re.match(r"^([a-zA-Z_$][a-zA-Z0-9_$]*)\.add\s*\((.*)\)$", st)
        if m_add:
            pname = m_add.group(1)
            if pname not in nodes:
                ensure_node(pname, is_mesh=False)
            for ch_arg in split_top_level_args(m_add.group(2)):
                cname = ch_arg.strip()
                if cname in nodes and cname != pname:
                    nodes[cname]["parent"] = pname

    # Resolve parent-child world transforms
    def resolve_world(name: str, visited: set[str] | None = None) -> tuple[Vec3, Mat3, Vec3]:
        visited = visited or set()
        nd = nodes[name]
        lpos: Vec3 = (nd["pos"][0], nd["pos"][1], nd["pos"][2])
        lrot = euler_matrix(nd["rot"][0], nd["rot"][1], nd["rot"][2], order="XYZ_INTRINSIC")
        lscale: Vec3 = (nd["scale"][0], nd["scale"][1], nd["scale"][2])
        p = nd["parent"]
        if p and p in nodes and p not in visited:
            visited.add(name)
            p_pos, p_rot, p_scale = resolve_world(p, visited)
            scaled_local = vec_mul(p_scale, lpos)
            w_pos = vec_add(p_pos, mat3_vec(p_rot, scaled_local))
            w_rot = mat3_mul(p_rot, lrot)
            w_scale = vec_mul(p_scale, lscale)
            return w_pos, w_rot, w_scale
        return lpos, lrot, lscale

    prims: list[Primitive3D] = []
    for name, nd in nodes.items():
        if not nd["is_mesh"]:
            continue
        w_pos, w_rot, w_scale = resolve_world(name)
        ext = vec_mul(nd["extents"], (abs(w_scale[0]), abs(w_scale[1]), abs(w_scale[2])))
        clean_name = re.sub(r"__(?:iter|for)\d+", lambda m: "_" + m.group(0).split("r")[-1], name)
        prims.append(
            Primitive3D(
                name=clean_name,
                kind=nd["kind"],
                center=w_pos,
                local_extents=ext,
                rotation_mat=w_rot,
                euler_rad=(nd["rot"][0], nd["rot"][1], nd["rot"][2]),
            )
        )
    return prims


# ==============================================================================
# 4. Dialect 2: OpenSCAD Recursive CSG & Transform-Tree Parser
# ==============================================================================

def _parse_scad_kwargs(args_str: str, env: SafeMathEnv) -> tuple[list[Any], dict[str, Any]]:
    pos: list[Any] = []
    kw: dict[str, Any] = {}
    for a in split_top_level_args(args_str):
        if "=" in a and not any(op in a for op in ("==", "!=", "<=", ">=")):
            k, v = a.split("=", 1)
            k = k.strip()
            try:
                kw[k] = env.eval_any(v)
            except Exception:
                kw[k] = v.strip()
        else:
            try:
                pos.append(env.eval_any(a))
            except Exception:
                pos.append(a.strip())
    return pos, kw


def parse_openscad_scene(raw_code: str) -> list[Primitive3D]:
    code = strip_markdown_code(raw_code)
    code = re.sub(r"//[^\n]*", "", code)
    code = re.sub(r"/\*.*?\*/", "", code, flags=re.S)

    env = SafeMathEnv(openscad_deg_trig=True)
    modules: dict[str, tuple[list[tuple[str, Any]], str]] = {}
    prims: list[Primitive3D] = []
    counter = [0]

    # Tokenize OpenSCAD top-level / nested statements recursively
    def parse_block(
        src: str,
        cur_env: SafeMathEnv,
        cur_pos: Vec3,
        cur_rot: Mat3,
        cur_scale: Vec3,
        is_cutter: bool,
        label_prefix: str,
    ) -> None:
        i = 0
        n = len(src)
        while i < n:
            while i < n and src[i] in " \t\r\n;":
                i += 1
            if i >= n:
                break
            # Skip CSG debug modifiers %, #, !, *
            if src[i] in "%#!":
                i += 1
                continue
            if src[i] == "*":
                # Disabled subtree in OpenSCAD: skip statement or block
                semi = src.find(";", i)
                brace = src.find("{", i)
                if brace != -1 and (semi == -1 or brace < semi):
                    _, i = _extract_js_block(src, brace)
                elif semi != -1:
                    i = semi + 1
                else:
                    break
                continue

            # Module definition: module name(params) { body }
            m_mod = re.match(r"module\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(([^)]*)\)\s*\{", src[i:])
            if m_mod:
                mname = m_mod.group(1)
                raw_params = split_top_level_args(m_mod.group(2))
                params: list[tuple[str, Any]] = []
                for rp in raw_params:
                    if "=" in rp:
                        pk, pv = rp.split("=", 1)
                        try:
                            params.append((pk.strip(), cur_env.eval_any(pv)))
                        except Exception:
                            params.append((pk.strip(), 0.0))
                    else:
                        params.append((rp.strip(), 0.0))
                body, next_i = _extract_js_block(src, i + m_mod.end() - 1)
                modules[mname] = (params, body)
                i = next_i
                continue

            # Variable assignment: name = expr;
            m_assign = re.match(r"(\$?[a-zA-Z_][a-zA-Z0-9_]*)\s*=\s*([^;{]+);", src[i:])
            if m_assign:
                vname, vexpr = m_assign.group(1), m_assign.group(2)
                try:
                    cur_env.vars[vname] = cur_env.eval_any(vexpr)
                except Exception:
                    pass
                i += m_assign.end()
                continue

            # Parse chained transforms + leaf/block: e.g. translate([..]) rotate([..]) cube([..]);
            transforms: list[tuple[str, str]] = []
            while True:
                while i < n and src[i] in " \t\r\n":
                    i += 1
                m_call = re.match(r"([a-zA-Z_][a-zA-Z0-9_]*)\s*\(", src[i:])
                if not m_call:
                    break
                cname = m_call.group(1)
                # Find matching closing paren
                p_start = i + m_call.end() - 1
                depth = 0
                p_end = p_start
                for k in range(p_start, n):
                    if src[k] == "(":
                        depth += 1
                    elif src[k] == ")":
                        depth -= 1
                        if depth == 0:
                            p_end = k
                            break
                arg_text = src[p_start + 1 : p_end]
                transforms.append((cname, arg_text))
                i = p_end + 1
                while i < n and src[i] in " \t\r\n":
                    i += 1
                if i < n and src[i] in ";{":
                    break

            if not transforms:
                i += 1
                continue

            has_block = i < n and src[i] == "{"
            block_body = ""
            if has_block:
                block_body, i = _extract_js_block(src, i)
            elif i < n and src[i] == ";":
                i += 1

            # Handle `for (v = [...])` or `for (v = [start:end])` or `for (v = [start:step:end])`
            if transforms[0][0] == "for":
                for_arg = transforms[0][1]
                # Support multiple comma-separated loop vars in OpenSCAD: for (x=[-1,1], y=[-1,1])
                loop_bindings: list[tuple[str, list[Any]]] = []
                for clause in split_top_level_args(for_arg):
                    if "=" not in clause:
                        continue
                    lv, lexpr = clause.split("=", 1)
                    lv = lv.strip()
                    lexpr = lexpr.strip()
                    if ":" in lexpr and lexpr.startswith("[") and lexpr.endswith("]"):
                        parts = [cur_env.eval_float(p, 0.0) for p in lexpr[1:-1].split(":")]
                        vals: list[Any] = []
                        if len(parts) == 2:
                            cur_v = parts[0]
                            while cur_v <= parts[1] + 1e-9 and len(vals) < 32:
                                vals.append(cur_v)
                                cur_v += 1.0
                        elif len(parts) == 3 and abs(parts[1]) > 1e-9:
                            cur_v = parts[0]
                            step_v = parts[1]
                            while ((step_v > 0 and cur_v <= parts[2] + 1e-9) or (step_v < 0 and cur_v >= parts[2] - 1e-9)) and len(vals) < 32:
                                vals.append(cur_v)
                                cur_v += step_v
                        loop_bindings.append((lv, vals))
                    else:
                        try:
                            arr = cur_env.eval_any(lexpr)
                            if isinstance(arr, list) and len(arr) <= 32:
                                loop_bindings.append((lv, arr))
                        except Exception:
                            pass

                def run_loops(b_idx: int, env_l: SafeMathEnv, suffix: str) -> None:
                    if b_idx >= len(loop_bindings):
                        parse_block(block_body, env_l, cur_pos, cur_rot, cur_scale, is_cutter, label_prefix + suffix)
                        return
                    v_nm, v_list = loop_bindings[b_idx]
                    for idx_v, val_v in enumerate(v_list):
                        e2 = env_l.clone()
                        e2.vars[v_nm] = val_v
                        run_loops(b_idx + 1, e2, f"{suffix}_{idx_v}")

                if loop_bindings and has_block:
                    run_loops(0, cur_env, "")
                continue

            # Accumulate spatial transforms left-to-right up to CSG/primitive leaf
            t_pos, t_rot, t_scale = cur_pos, cur_rot, cur_scale
            leaf_op, leaf_args = transforms[-1]
            chain = transforms[:-1] if (has_block or leaf_op in ("cube", "cylinder", "sphere") or leaf_op in modules) else transforms
            if has_block and leaf_op in ("translate", "rotate", "scale", "color"):
                chain = transforms
                leaf_op = "union"

            for op_name, op_args in chain:
                pos_a, kw_a = _parse_scad_kwargs(op_args, cur_env)
                if op_name == "translate" and pos_a:
                    v = pos_a[0] if isinstance(pos_a[0], list) else [0.0, 0.0, 0.0]
                    tv: Vec3 = (float(v[0]), float(v[1]), float(v[2]))
                    t_pos = vec_add(t_pos, mat3_vec(t_rot, vec_mul(t_scale, tv)))
                elif op_name == "rotate" and pos_a:
                    v = pos_a[0]
                    if isinstance(v, list) and len(v) >= 3:
                        rmat = euler_matrix(
                            math.radians(float(v[0])),
                            math.radians(float(v[1])),
                            math.radians(float(v[2])),
                            order="EXTRINSIC_XYZ",
                        )
                        t_rot = mat3_mul(t_rot, rmat)
                    elif isinstance(v, (int, float)) and "v" in kw_a and isinstance(kw_a["v"], list):
                        ax = kw_a["v"]
                        ang = math.radians(float(v))
                        if abs(ax[2]) > 0.9:
                            t_rot = mat3_mul(t_rot, rot_z(ang))
                        elif abs(ax[1]) > 0.9:
                            t_rot = mat3_mul(t_rot, rot_y(ang))
                        elif abs(ax[0]) > 0.9:
                            t_rot = mat3_mul(t_rot, rot_x(ang))
                elif op_name == "scale" and pos_a:
                    v = pos_a[0]
                    if isinstance(v, list) and len(v) >= 3:
                        t_scale = vec_mul(t_scale, (float(v[0]), float(v[1]), float(v[2])))

            if has_block:
                if leaf_op == "difference":
                    # Split top-level child statements inside difference(): child 0 is positive, children 1+ are cutters!
                    children = _split_scad_statements(block_body)
                    for c_idx, ch_stmt in enumerate(children):
                        parse_block(ch_stmt, cur_env.clone(), t_pos, t_rot, t_scale, is_cutter or (c_idx > 0), label_prefix)
                else:
                    parse_block(block_body, cur_env.clone(), t_pos, t_rot, t_scale, is_cutter, label_prefix)
                continue

            # Leaf primitive or user module invocation!
            pos_a, kw_a = _parse_scad_kwargs(leaf_args, cur_env)
            if leaf_op in modules:
                m_params, m_body = modules[leaf_op]
                m_env = cur_env.clone()
                for idx_p, (p_nm, p_def) in enumerate(m_params):
                    if idx_p < len(pos_a):
                        m_env.vars[p_nm] = pos_a[idx_p]
                    elif p_nm in kw_a:
                        m_env.vars[p_nm] = kw_a[p_nm]
                    else:
                        m_env.vars[p_nm] = p_def
                parse_block(m_body, m_env, t_pos, t_rot, t_scale, is_cutter, f"{leaf_op}{counter[0]}")
                continue

            if leaf_op == "cube":
                sz_raw = kw_a.get("size", pos_a[0] if pos_a else [1.0, 1.0, 1.0])
                if isinstance(sz_raw, (int, float)):
                    sx = sy = sz = float(sz_raw)
                elif isinstance(sz_raw, list) and len(sz_raw) >= 3:
                    sx, sy, sz = float(sz_raw[0]), float(sz_raw[1]), float(sz_raw[2])
                else:
                    sx = sy = sz = 1.0
                centered = bool(kw_a.get("center", pos_a[1] if len(pos_a) > 1 else False))
                local_offset: Vec3 = (0.0, 0.0, 0.0) if centered else (0.5 * sx, 0.5 * sy, 0.5 * sz)
                w_center = vec_add(t_pos, mat3_vec(t_rot, vec_mul(t_scale, local_offset)))
                ext = vec_mul((sx, sy, sz), (abs(t_scale[0]), abs(t_scale[1]), abs(t_scale[2])))
                counter[0] += 1
                nm = f"{label_prefix + '_' if label_prefix else ''}cube_{counter[0]}"
                prims.append(Primitive3D(name=nm, kind="box", center=w_center, local_extents=ext, rotation_mat=t_rot, is_cutter=is_cutter))

            elif leaf_op == "cylinder":
                h = float(kw_a.get("h", pos_a[0] if pos_a else 1.0))
                if "d" in kw_a:
                    rmax = 0.5 * float(kw_a["d"])
                elif "d1" in kw_a or "d2" in kw_a:
                    rmax = 0.5 * max(float(kw_a.get("d1", 0.0)), float(kw_a.get("d2", 0.0)))
                elif "r1" in kw_a or "r2" in kw_a:
                    rmax = max(float(kw_a.get("r1", 0.0)), float(kw_a.get("r2", 0.0)))
                else:
                    rmax = float(kw_a.get("r", pos_a[1] if len(pos_a) > 1 else 1.0))
                centered = bool(kw_a.get("center", False))
                # OpenSCAD cylinder is along Z! If center=false, spans z in [0, h] -> local center (0, 0, h/2)
                local_offset = (0.0, 0.0, 0.0) if centered else (0.0, 0.0, 0.5 * h)
                w_center = vec_add(t_pos, mat3_vec(t_rot, vec_mul(t_scale, local_offset)))
                ext = vec_mul((2.0 * rmax, 2.0 * rmax, h), (abs(t_scale[0]), abs(t_scale[1]), abs(t_scale[2])))
                counter[0] += 1
                nm = f"{label_prefix + '_' if label_prefix else ''}cyl_{counter[0]}"
                prims.append(Primitive3D(name=nm, kind="cylinder", center=w_center, local_extents=ext, rotation_mat=t_rot, is_cutter=is_cutter))

            elif leaf_op == "sphere":
                if "d" in kw_a:
                    r = 0.5 * float(kw_a["d"])
                else:
                    r = float(kw_a.get("r", pos_a[0] if pos_a else 1.0))
                ext = vec_mul((2.0 * r, 2.0 * r, 2.0 * r), (abs(t_scale[0]), abs(t_scale[1]), abs(t_scale[2])))
                counter[0] += 1
                nm = f"{label_prefix + '_' if label_prefix else ''}sph_{counter[0]}"
                prims.append(Primitive3D(name=nm, kind="sphere", center=t_pos, local_extents=ext, rotation_mat=t_rot, is_cutter=is_cutter))

    parse_block(code, env, (0.0, 0.0, 0.0), IDENTITY_MAT3, (1.0, 1.0, 1.0), False, "")
    return prims


def _split_scad_statements(block: str) -> list[str]:
    stmts: list[str] = []
    cur: list[str] = []
    p_depth = 0
    b_depth = 0
    for ch in block:
        cur.append(ch)
        if ch in "([":
            p_depth += 1
        elif ch in ")]":
            p_depth = max(0, p_depth - 1)
        elif ch == "{":
            b_depth += 1
        elif ch == "}":
            b_depth = max(0, b_depth - 1)
            if b_depth == 0 and p_depth == 0:
                s = "".join(cur).strip()
                if s:
                    stmts.append(s)
                cur = []
        elif ch == ";" and b_depth == 0 and p_depth == 0:
            s = "".join(cur).strip()
            if s:
                stmts.append(s)
            cur = []
    tail = "".join(cur).strip()
    if tail:
        stmts.append(tail)
    return stmts


# ==============================================================================
# 5. Dialect 3: Blender Python (`bpy`) Safe AST Symbolic Interpreter
# ==============================================================================

def parse_blender_bpy_scene(raw_code: str) -> list[Primitive3D]:
    """Symbolically executes safe subset of Blender Python (`bpy.ops.mesh.primitive_*_add` + loops/math)."""
    code = strip_markdown_code(raw_code)
    tree = ast.parse(code)
    env = SafeMathEnv()
    prims: list[Primitive3D] = []
    active_obj: Primitive3D | None = None
    var_to_prim: dict[str, Primitive3D] = {}

    def eval_val(node: ast.AST) -> Any:
        return env._eval_node(node)

    def handle_call(call: ast.Call) -> Primitive3D | None:
        nonlocal active_obj
        # Extract full dotted attribute chain
        chain: list[str] = []
        cur: ast.AST = call.func
        while isinstance(cur, ast.Attribute):
            chain.append(cur.attr)
            cur = cur.value
        if isinstance(cur, ast.Name):
            chain.append(cur.id)
        dotted = ".".join(reversed(chain))

        if not dotted.startswith("bpy.ops.mesh.primitive_"):
            return None
        op = dotted.split(".")[-1]
        kw = {}
        for k in call.keywords:
            if k.arg:
                try:
                    kw[k.arg] = eval_val(k.value)
                except Exception:
                    pass
        loc = tuple(float(x) for x in kw.get("location", (0.0, 0.0, 0.0)))
        rot = tuple(float(x) for x in kw.get("rotation", (0.0, 0.0, 0.0)))
        sc = tuple(float(x) for x in kw.get("scale", (1.0, 1.0, 1.0)))

        if "cube" in op:
            sz = float(kw.get("size", 2.0))  # Blender default cube size is 2.0m!
            base_ext = (sz * sc[0], sz * sc[1], sz * sc[2])
            kind = "box"
        elif "cylinder" in op:
            r = float(kw.get("radius", 1.0))
            d = float(kw.get("depth", 2.0))
            base_ext = (2.0 * r * sc[0], 2.0 * r * sc[1], d * sc[2])
            kind = "cylinder"
        elif "cone" in op:
            r = max(float(kw.get("radius1", 1.0)), float(kw.get("radius2", 0.0)))
            d = float(kw.get("depth", 2.0))
            base_ext = (2.0 * r * sc[0], 2.0 * r * sc[1], d * sc[2])
            kind = "cone"
        elif "sphere" in op:
            r = float(kw.get("radius", 1.0))
            base_ext = (2.0 * r * sc[0], 2.0 * r * sc[1], 2.0 * r * sc[2])
            kind = "sphere"
        elif "torus" in op:
            R = float(kw.get("major_radius", 1.0))
            r = float(kw.get("minor_radius", 0.25))
            base_ext = (2.0 * (R + r), 2.0 * (R + r), 2.0 * r)
            kind = "torus"
        elif "plane" in op:
            sz = float(kw.get("size", 2.0))
            base_ext = (sz * sc[0], sz * sc[1], 0.01)
            kind = "plane"
        else:
            base_ext = (2.0 * sc[0], 2.0 * sc[1], 2.0 * sc[2])
            kind = "box"

        p = Primitive3D(
            name=f"{kind}_{len(prims) + 1}",
            kind=kind,
            center=(loc[0], loc[1], loc[2]),
            local_extents=base_ext,
            rotation_mat=euler_matrix(rot[0], rot[1], rot[2], order="EXTRINSIC_XYZ"),
            euler_rad=(rot[0], rot[1], rot[2]),
            meta={"unit_size": base_ext},
        )
        prims.append(p)
        active_obj = p
        return p

    def exec_stmts(stmts: list[ast.stmt], depth: int = 0) -> None:
        nonlocal active_obj
        if depth > 6:
            return
        for st in stmts:
            if isinstance(st, ast.FunctionDef):
                # Store simple helper functions so calls to build_car() / add_part(...) execute!
                env.vars[f"__fn_{st.name}"] = st
            elif isinstance(st, ast.Expr) and isinstance(st.value, ast.Call):
                if handle_call(st.value) is None and isinstance(st.value.func, ast.Name):
                    fn_def = env.vars.get(f"__fn_{st.value.func.id}")
                    if isinstance(fn_def, ast.FunctionDef):
                        saved = dict(env.vars)
                        for arg_def, arg_val in zip(fn_def.args.args, st.value.args):
                            try:
                                env.vars[arg_def.arg] = eval_val(arg_val)
                            except Exception:
                                pass
                        for kw_node in st.value.keywords:
                            if kw_node.arg:
                                try:
                                    env.vars[kw_node.arg] = eval_val(kw_node.value)
                                except Exception:
                                    pass
                        exec_stmts(fn_def.body, depth + 1)
                        env.vars = saved
            elif isinstance(st, ast.Assign) and len(st.targets) == 1:
                tgt = st.targets[0]
                if isinstance(tgt, ast.Name):
                    # obj = bpy.context.active_object
                    rhs_dump = ast.dump(st.value)
                    if "active_object" in rhs_dump and active_obj is not None:
                        var_to_prim[tgt.id] = active_obj
                    elif isinstance(st.value, ast.Call) and isinstance(st.value.func, ast.Name) and f"__fn_{st.value.func.id}" in env.vars:
                        fn_def = env.vars[f"__fn_{st.value.func.id}"]
                        saved = dict(env.vars)
                        # apply defaults
                        n_defs = len(fn_def.args.defaults)
                        for arg_d, def_v in zip(fn_def.args.args[len(fn_def.args.args) - n_defs :], fn_def.args.defaults):
                            try:
                                env.vars[arg_d.arg] = eval_val(def_v)
                            except Exception:
                                pass
                        for arg_d, arg_v in zip(fn_def.args.args, st.value.args):
                            try:
                                env.vars[arg_d.arg] = eval_val(arg_v)
                            except Exception:
                                pass
                        for kw_n in st.value.keywords:
                            if kw_n.arg:
                                try:
                                    env.vars[kw_n.arg] = eval_val(kw_n.value)
                                except Exception:
                                    pass
                        exec_stmts(fn_def.body, depth + 1)
                        env.vars = saved
                        if active_obj is not None:
                            var_to_prim[tgt.id] = active_obj
                    else:
                        try:
                            env.vars[tgt.id] = eval_val(st.value)
                        except Exception:
                            pass
                elif isinstance(tgt, ast.Tuple):
                    try:
                        vals = eval_val(st.value)
                        for elt, v in zip(tgt.elts, vals):
                            if isinstance(elt, ast.Name):
                                env.vars[elt.id] = v
                    except Exception:
                        pass
                elif isinstance(tgt, ast.Attribute):
                    # obj.name / obj.scale / obj.dimensions / obj.location / obj.rotation_euler
                    target_prim = None
                    if isinstance(tgt.value, ast.Name) and tgt.value.id in var_to_prim:
                        target_prim = var_to_prim[tgt.value.id]
                    elif "active_object" in ast.dump(tgt.value):
                        target_prim = active_obj
                    if target_prim is not None:
                        try:
                            val = eval_val(st.value)
                            if tgt.attr == "name" and isinstance(val, str):
                                target_prim.name = val
                            elif tgt.attr == "location" and isinstance(val, list) and len(val) >= 3:
                                target_prim.center = (float(val[0]), float(val[1]), float(val[2]))
                            elif tgt.attr == "dimensions" and isinstance(val, list) and len(val) >= 3:
                                target_prim.local_extents = (float(val[0]), float(val[1]), float(val[2]))
                            elif tgt.attr == "scale" and isinstance(val, list) and len(val) >= 3:
                                u = target_prim.meta.get("unit_size", target_prim.local_extents)
                                target_prim.local_extents = (u[0] * float(val[0]), u[1] * float(val[1]), u[2] * float(val[2]))
                            elif tgt.attr == "rotation_euler" and isinstance(val, list) and len(val) >= 3:
                                r3 = (float(val[0]), float(val[1]), float(val[2]))
                                target_prim.euler_rad = r3
                                target_prim.rotation_mat = euler_matrix(r3[0], r3[1], r3[2], order="EXTRINSIC_XYZ")
                        except Exception:
                            pass
            elif isinstance(st, ast.For):
                try:
                    if isinstance(st.iter, ast.Call) and isinstance(st.iter.func, ast.Name) and st.iter.func.id == "range":
                        rargs = [int(eval_val(a)) for a in st.iter.args]
                        items: list[Any] = list(range(*rargs))[:32]
                    else:
                        items = list(eval_val(st.iter))[:32]
                    for it in items:
                        if isinstance(st.target, ast.Name):
                            env.vars[st.target.id] = it
                        elif isinstance(st.target, ast.Tuple) and isinstance(it, (list, tuple)):
                            for elt, sub in zip(st.target.elts, it):
                                if isinstance(elt, ast.Name):
                                    env.vars[elt.id] = sub
                        exec_stmts(st.body, depth + 1)
                except Exception:
                    pass

    exec_stmts(tree.body)
    return prims


# ==============================================================================
# 6. Dialect 4: Roblox Luau (`Instance.new("Part")`, `Vector3`, `CFrame`) Parser
# ==============================================================================

def parse_roblox_luau_scene(raw_code: str) -> list[Primitive3D]:
    code = strip_markdown_code(raw_code)
    code = re.sub(r"--\[\[.*?\]\]", "", code, flags=re.S)
    code = re.sub(r"--[^\n]*", "", code)

    env = SafeMathEnv()
    parts: dict[str, dict[str, Any]] = {}

    for raw_line in code.splitlines():
        line = raw_line.strip().rstrip(";")
        if not line:
            continue

        # local PART = Instance.new("Part" | "WedgePart" | "CornerWedgePart")
        m_inst = re.match(r"^(?:local\s+)?([a-zA-Z_][a-zA-Z0-9_]*)\s*=\s*Instance\.new\s*\(\s*['\"]([A-Za-z]+)['\"]", line)
        if m_inst:
            vname, ptype = m_inst.group(1), m_inst.group(2)
            if ptype in ("Part", "WedgePart", "CornerWedgePart", "TrussPart", "SpawnLocation"):
                parts[vname] = {
                    "name": vname,
                    "kind": "wedge" if "Wedge" in ptype else "box",
                    "size": (4.0, 1.2, 2.0),  # Roblox default Part size!
                    "pos": (0.0, 0.0, 0.0),
                    "rot": (0.0, 0.0, 0.0),
                    "roblox_shape": "Block",
                }
            continue

        # local CONST = expr
        m_loc = re.match(r"^(?:local\s+)?([a-zA-Z_][a-zA-Z0-9_]*)\s*=\s*(.+)$", line)
        if m_loc and "." not in m_loc.group(1) and "Instance.new" not in m_loc.group(2) and "CFrame" not in m_loc.group(2):
            try:
                env.vars[m_loc.group(1)] = env.eval_any(m_loc.group(2))
                continue
            except Exception:
                pass

        # Property assignments: part.Name / part.Shape / part.Size / part.Position / part.Orientation / part.CFrame
        m_prop = re.match(r"^([a-zA-Z_][a-zA-Z0-9_]*)\.([A-Za-z]+)\s*=\s*(.+)$", line)
        if m_prop and m_prop.group(1) in parts:
            p = parts[m_prop.group(1)]
            prop, rhs = m_prop.group(2), m_prop.group(3).strip()
            if prop == "Name":
                p["name"] = rhs.strip("'\" ")
            elif prop == "Shape":
                if "Cylinder" in rhs:
                    p["roblox_shape"] = "Cylinder"
                    p["kind"] = "cylinder"
                elif "Ball" in rhs:
                    p["roblox_shape"] = "Ball"
                    p["kind"] = "sphere"
            elif prop == "Size":
                m_v = re.search(r"Vector3\.new\s*\((.*)\)", rhs)
                if m_v:
                    vals = [env.eval_float(a, 1.0) for a in split_top_level_args(m_v.group(1))]
                    if len(vals) >= 3:
                        p["size"] = (vals[0], vals[1], vals[2])
            elif prop == "Position":
                m_v = re.search(r"Vector3\.new\s*\((.*)\)", rhs)
                if m_v:
                    vals = [env.eval_float(a, 0.0) for a in split_top_level_args(m_v.group(1))]
                    if len(vals) >= 3:
                        p["pos"] = (vals[0], vals[1], vals[2])
            elif prop == "Orientation":
                m_v = re.search(r"Vector3\.new\s*\((.*)\)", rhs)
                if m_v:
                    vals = [math.radians(env.eval_float(a, 0.0)) for a in split_top_level_args(m_v.group(1))]
                    if len(vals) >= 3:
                        p["rot"] = (vals[0], vals[1], vals[2])
            elif prop == "CFrame":
                cf_args_str = _extract_balanced_call(rhs, "CFrame.new")
                if cf_args_str is not None:
                    cargs = split_top_level_args(cf_args_str)
                    if len(cargs) == 1:
                        p["pos"] = env.eval_vec3(cargs[0], p["pos"])
                    elif len(cargs) >= 3:
                        p["pos"] = (
                            env.eval_float(cargs[0], 0.0),
                            env.eval_float(cargs[1], 0.0),
                            env.eval_float(cargs[2], 0.0),
                        )
                ang_args_str = _extract_balanced_call(rhs, "CFrame.Angles") or _extract_balanced_call(rhs, "CFrame.fromEulerAnglesXYZ")
                if ang_args_str is not None:
                    aargs = [env.eval_float(a, 0.0) for a in split_top_level_args(ang_args_str)]
                    if len(aargs) >= 3:
                        p["rot"] = (aargs[0], aargs[1], aargs[2])

    prims: list[Primitive3D] = []
    for vname, p in parts.items():
        rx, ry, rz = p["rot"]
        prims.append(
            Primitive3D(
                name=p["name"],
                kind=p["kind"],
                center=p["pos"],
                local_extents=p["size"],
                rotation_mat=euler_matrix(rx, ry, rz, order="XYZ_INTRINSIC"),
                euler_rad=p["rot"],
                meta={"roblox_shape": p["roblox_shape"]},
            )
        )
    return prims


# ==============================================================================
# 7. Dialect 5: Wavefront OBJ Mesh Topology & Winding-Order Normal Verifier
# ==============================================================================

def audit_obj_mesh(raw_code: str) -> tuple[list[Primitive3D], list[GeometryIssue]]:
    code = strip_markdown_code(raw_code)
    verts: list[Vec3] = []
    faces: list[list[int]] = []
    for line in code.splitlines():
        s = line.strip()
        if s.startswith("v "):
            toks = s.split()
            if len(toks) >= 4:
                verts.append((float(toks[1]), float(toks[2]), float(toks[3])))
        elif s.startswith("f "):
            toks = s.split()[1:]
            idxs = []
            for t in toks:
                vi = int(t.split("/")[0])
                idxs.append(vi - 1 if vi > 0 else len(verts) + vi)
            if len(idxs) >= 3:
                faces.append(idxs)

    issues: list[GeometryIssue] = []
    if not verts or not faces:
        return [], issues

    # Triangulate polygons via fan & check winding, signed volume, degenerate faces, boundary edges
    directed_edges: dict[tuple[int, int], int] = {}
    undirected_adj: dict[int, set[int]] = {i: set() for i in range(len(verts))}
    signed_vol_6 = 0.0
    degen_count = 0

    cx = sum(v[0] for v in verts) / len(verts)
    cy = sum(v[1] for v in verts) / len(verts)
    cz = sum(v[2] for v in verts) / len(verts)
    centroid: Vec3 = (cx, cy, cz)
    outward_dots = 0
    inward_dots = 0

    for f in faces:
        n_f = len(f)
        for k in range(n_f):
            u, v = f[k], f[(k + 1) % n_f]
            directed_edges[(u, v)] = directed_edges.get((u, v), 0) + 1
            undirected_adj[u].add(v)
            undirected_adj[v].add(u)
        for k in range(1, n_f - 1):
            i0, i1, i2 = f[0], f[k], f[k + 1]
            v0, v1, v2 = verts[i0], verts[i1], verts[i2]
            e1 = vec_sub(v1, v0)
            e2 = vec_sub(v2, v0)
            n_vec = vec_cross(e1, e2)
            area2 = vec_norm(n_vec)
            if area2 < 1e-9:
                degen_count += 1
                continue
            # Signed tetrahedron volume 6*V = v0 . (v1 x v2)
            signed_vol_6 += vec_dot(v0, vec_cross(v1, v2))
            tri_c = ((v0[0] + v1[0] + v2[0]) / 3.0, (v0[1] + v1[1] + v2[1]) / 3.0, (v0[2] + v1[2] + v2[2]) / 3.0)
            if vec_dot(n_vec, vec_sub(tri_c, centroid)) >= 0:
                outward_dots += 1
            else:
                inward_dots += 1

    open_edges = 0
    winding_conflicts = 0
    for (u, v), cnt in directed_edges.items():
        if cnt > 1:
            winding_conflicts += cnt - 1
        if directed_edges.get((v, u), 0) == 0:
            open_edges += 1

    if degen_count > 0:
        issues.append(
            GeometryIssue(
                severity="WARNING",
                code="DEGENERATE_TRIANGLES",
                parts=["obj_mesh"],
                message=f"Mesh contains {degen_count} zero-area degenerate triangle(s).",
                repair_hint="Deduplicate coincident vertices and ensure every face has 3 non-collinear vertices.",
            )
        )
    if open_edges == 0 and signed_vol_6 < -1e-6:
        issues.append(
            GeometryIssue(
                severity="CRITICAL",
                code="INVERTED_NORMALS",
                parts=["obj_mesh"],
                message=f"Closed mesh has NEGATIVE signed volume ({signed_vol_6 / 6.0:.4f}); face normals point INWARD (clockwise winding)!",
                repair_hint="Reverse vertex winding order on inverted faces (e.g. `f v1 v3 v2` instead of `f v1 v2 v3`) so counter-clockwise normals face outward.",
            )
        )
    elif winding_conflicts > 0:
        issues.append(
            GeometryIssue(
                severity="CRITICAL",
                code="INCONSISTENT_WINDING",
                parts=["obj_mesh"],
                message=f"Detected {winding_conflicts} shared directed half-edge(s) with conflicting face winding (mixed inside/outside normals)!",
                repair_hint="Ensure adjacent triangles traverse their shared edge in opposite directions (`u->v` vs `v->u`) for consistent outward CCW normals.",
            )
        )
    if open_edges > 0:
        issues.append(
            GeometryIssue(
                severity="WARNING",
                code="NON_MANIFOLD",
                parts=["obj_mesh"],
                message=f"Mesh is non-watertight ({open_edges} unmatched open boundary half-edges).",
                repair_hint="Close missing cap/side faces if this asset is intended to be a watertight solid.",
            )
        )

    # Extract connected vertex islands into Primitive3D AABBs
    seen: set[int] = set()
    prims: list[Primitive3D] = []
    for start in range(len(verts)):
        if start in seen or not undirected_adj[start]:
            continue
        comp = []
        stack = [start]
        seen.add(start)
        while stack:
            cur = stack.pop()
            comp.append(verts[cur])
            for nb in undirected_adj[cur]:
                if nb not in seen:
                    seen.add(nb)
                    stack.append(nb)
        xs = [p[0] for p in comp]
        ys = [p[1] for p in comp]
        zs = [p[2] for p in comp]
        min_p = (min(xs), min(ys), min(zs))
        max_p = (max(xs), max(ys), max(zs))
        box = AABB3D(min_p, max_p)
        prims.append(Primitive3D(name=f"mesh_island_{len(prims) + 1}", kind="mesh", center=box.center, local_extents=box.size))

    return prims, issues


# ==============================================================================
# 8. Multi-View Orthographic Blueprint Renderers (ASCII for LLM + Vector SVG)
# ==============================================================================

def render_multiview_ascii(solids: list[tuple[Primitive3D, AABB3D]], scene_box: AABB3D, up_axis: str) -> str:
    """Render compact 3-view orthographic blueprint (Front, Side, Top) with part symbol legend."""
    if not solids:
        return "(empty 3D scene)"
    symbols = "123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
    w_cols, h_rows = 28, 13

    if up_axis == "Y":
        views = [
            ("FRONT (X right, Y up)", 0, 1),
            ("SIDE  (Z right, Y up)", 2, 1),
            ("TOP   (X right, Z down)", 0, 2),
        ]
    else:
        views = [
            ("FRONT (X right, Z up)", 0, 2),
            ("SIDE  (Y right, Z up)", 1, 2),
            ("TOP   (X right, Y up)", 0, 1),
        ]

    b_min = scene_box.min_pt
    b_max = scene_box.max_pt

    rendered_panels: list[list[str]] = []
    for title, ax_h, ax_v in views:
        grid = [["·" for _ in range(w_cols)] for _ in range(h_rows)]
        min_h, max_h = b_min[ax_h], b_max[ax_h]
        min_v, max_v = b_min[ax_v], b_max[ax_v]
        # Include ground 0 in vertical view so floating above y=0 / z=0 is visually obvious!
        if (up_axis == "Y" and ax_v == 1) or (up_axis == "Z" and ax_v == 2):
            min_v = min(min_v, 0.0)
            max_v = max(max_v, 0.1)
        span_h = max(max_h - min_h, 1e-3)
        span_v = max(max_v - min_v, 1e-3)

        # Draw ground line if vertical axis is up_axis
        if (up_axis == "Y" and ax_v == 1) or (up_axis == "Z" and ax_v == 2):
            gy = int(round((0.0 - min_v) / span_v * (h_rows - 1)))
            gy_row = (h_rows - 1) - gy
            if 0 <= gy_row < h_rows:
                for c in range(w_cols):
                    grid[gy_row][c] = "_"

        for idx, (_, box) in enumerate(solids):
            sym = symbols[idx % len(symbols)]
            c0 = max(0, min(w_cols - 1, int(math.floor((box.min_pt[ax_h] - min_h) / span_h * (w_cols - 1)))))
            c1 = max(0, min(w_cols - 1, int(math.ceil((box.max_pt[ax_h] - min_h) / span_h * (w_cols - 1)))))
            r0_v = max(0, min(h_rows - 1, int(math.floor((box.min_pt[ax_v] - min_v) / span_v * (h_rows - 1)))))
            r1_v = max(0, min(h_rows - 1, int(math.ceil((box.max_pt[ax_v] - min_v) / span_v * (h_rows - 1)))))
            r_top = (h_rows - 1) - r1_v
            r_bot = (h_rows - 1) - r0_v
            for r in range(r_top, r_bot + 1):
                for c in range(c0, c1 + 1):
                    grid[r][c] = sym if grid[r][c] in ("·", "_", sym) else "#"

        panel = [f"{title:<{w_cols}}"]
        panel.append("+" + "-" * w_cols + "+")
        for row in grid:
            panel.append("|" + "".join(row) + "|")
        panel.append("+" + "-" * w_cols + "+")
        rendered_panels.append(panel)

    lines = []
    for row_i in range(len(rendered_panels[0])):
        lines.append("  ".join(p[row_i] for p in rendered_panels))

    legend = ["Legend (`_` = ground 0, `#` = multi-part overlap in projection):"]
    for idx, (prim, box) in enumerate(solids[:24]):
        sym = symbols[idx % len(symbols)]
        legend.append(
            f"  [{sym}] {prim.name:<18} ({prim.kind:<8}) "
            f"X=[{box.min_pt[0]:+6.2f},{box.max_pt[0]:+6.2f}] "
            f"Y=[{box.min_pt[1]:+6.2f},{box.max_pt[1]:+6.2f}] "
            f"Z=[{box.min_pt[2]:+6.2f},{box.max_pt[2]:+6.2f}]"
        )
    return "\n".join(lines + [""] + legend)


def render_multiview_svg(solids: list[tuple[Primitive3D, AABB3D]], scene_box: AABB3D, up_axis: str) -> str:
    """Render clean zero-dependency 3-panel vector SVG orthographic blueprint."""
    if not solids:
        return '<svg xmlns="http://www.w3.org/2000/svg" width="900" height="320"></svg>'
    palette = ["#38bdf8", "#f97316", "#22c55e", "#a855f7", "#eab308", "#ec4899", "#14b8a6", "#f43f5e"]
    views = (
        [("Front (X-Y)", 0, 1), ("Side (Z-Y)", 2, 1), ("Top (X-Z)", 0, 2)]
        if up_axis == "Y"
        else [("Front (X-Z)", 0, 2), ("Side (Y-Z)", 1, 2), ("Top (X-Y)", 0, 1)]
    )
    pw, ph, pad = 280, 260, 24
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{3 * pw + 40}" height="{ph + 50}" '
        'viewBox="0 0 880 310" style="background:#0f172a;font-family:monospace">',
    ]
    b_min, b_max = scene_box.min_pt, scene_box.max_pt
    for v_idx, (title, ax_h, ax_v) in enumerate(views):
        ox = 15 + v_idx * (pw + 10)
        oy = 32
        svg.append(f'<rect x="{ox}" y="{oy}" width="{pw}" height="{ph}" rx="6" fill="#1e293b" stroke="#334155"/>')
        svg.append(f'<text x="{ox + 10}" y="{oy - 8}" fill="#e2e8f0" font-size="13" font-weight="bold">{title}</text>')

        min_h, max_h = b_min[ax_h], b_max[ax_h]
        min_v, max_v = b_min[ax_v], b_max[ax_v]
        if (up_axis == "Y" and ax_v == 1) or (up_axis == "Z" and ax_v == 2):
            min_v = min(min_v, 0.0)
            max_v = max(max_v, 0.1)
        span = max(max_h - min_h, max_v - min_v, 1e-3)
        scale = (min(pw, ph) - 2 * pad) / span

        if (up_axis == "Y" and ax_v == 1) or (up_axis == "Z" and ax_v == 2):
            gy = oy + ph - pad - (0.0 - min_v) * scale
            svg.append(f'<line x1="{ox + 8}" y1="{gy:.1f}" x2="{ox + pw - 8}" y2="{gy:.1f}" stroke="#64748b" stroke-dasharray="4,3"/>')

        for idx, (prim, box) in enumerate(solids):
            col = palette[idx % len(palette)]
            x0 = ox + pad + (box.min_pt[ax_h] - min_h) * scale
            w = max(2.0, (box.max_pt[ax_h] - box.min_pt[ax_h]) * scale)
            y0 = oy + ph - pad - (box.max_pt[ax_v] - min_v) * scale
            h = max(2.0, (box.max_pt[ax_v] - box.min_pt[ax_v]) * scale)
            svg.append(
                f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{w:.1f}" height="{h:.1f}" '
                f'fill="{col}" fill-opacity="0.28" stroke="{col}" stroke-width="1.5">'
                f"<title>{prim.name}</title></rect>"
            )
    svg.append("</svg>")
    return "\n".join(svg)


# ==============================================================================
# 9. Master 7-Check Geometric Physics & Topology Critic + Self-Repair Builder
# ==============================================================================

def audit_3d_scene(raw_code: str, dialect: str | None = None, contact_tol_ratio: float = 0.015) -> GeometryAuditReport:
    dialect = dialect or detect_3d_dialect(raw_code)
    up_axis = "Z" if dialect in ("openscad", "blender_bpy") else "Y"
    up_idx = 2 if up_axis == "Z" else 1
    horiz_axes = (0, 1) if up_axis == "Z" else (0, 2)

    issues: list[GeometryIssue] = []
    if dialect == "threejs":
        prims = parse_threejs_scene(raw_code)
    elif dialect == "openscad":
        prims = parse_openscad_scene(raw_code)
    elif dialect == "blender_bpy":
        prims = parse_blender_bpy_scene(raw_code)
    elif dialect == "roblox_luau":
        prims = parse_roblox_luau_scene(raw_code)
    elif dialect == "obj_mesh":
        prims, obj_issues = audit_obj_mesh(raw_code)
        issues.extend(obj_issues)
    else:
        prims = []

    solids = [(p, p.world_aabb()) for p in prims if not p.is_cutter]
    if not solids:
        return GeometryAuditReport(
            dialect=dialect,
            up_axis=up_axis,
            part_count=0,
            connected_components=0,
            scene_aabb=None,
            center_of_mass=None,
            score=0.0,
            passed=False,
            issues=issues + [
                GeometryIssue(
                    severity="CRITICAL",
                    code="NO_GEOMETRY_EXTRACTED",
                    parts=[],
                    message="No 3D primitives or mesh faces could be extracted from the generated code.",
                    repair_hint="Emit explicit, deterministic 3D primitive constructors (e.g. THREE.Mesh, cube/cylinder, primitive_*_add, Instance.new('Part'), or OBJ v/f).",
                )
            ],
            parts_summary=[],
            ascii_multiview="(no geometry extracted)",
            svg_multiview="",
        )

    scene_min = (
        min(b.min_pt[0] for _, b in solids),
        min(b.min_pt[1] for _, b in solids),
        min(b.min_pt[2] for _, b in solids),
    )
    scene_max = (
        max(b.max_pt[0] for _, b in solids),
        max(b.max_pt[1] for _, b in solids),
        max(b.max_pt[2] for _, b in solids),
    )
    scene_box = AABB3D(scene_min, scene_max)
    diag = max(vec_norm(scene_box.size), 1e-3)
    contact_tol = max(0.02, contact_tol_ratio * diag)

    # Filter out environment backdrop planes ("ground", "floor", "baseplate", "road") for intrinsic object checks
    is_floor = [
        bool(re.search(r"(ground|floor|plane|terrain|baseplate|road)", p.name, re.I))
        or (p.kind == "plane")
        or (b.size[up_idx] < 0.04 * diag and min(b.size[horiz_axes[0]], b.size[horiz_axes[1]]) > 0.65 * diag and len(solids) > 3)
        for p, b in solids
    ]
    obj_indices = [idx for idx in range(len(solids)) if not is_floor[idx]] or list(range(len(solids)))

    # --- CHECK 1: Union-Find Contact Graph Connectivity (Floating / Detached Parts) ---
    n_s = len(solids)
    parent = list(range(n_s))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(n_s):
        for j in range(i + 1, n_s):
            dist = solids[i][1].surface_distance(solids[j][1])
            if dist <= contact_tol:
                union(i, j)

    comp_groups: dict[int, list[int]] = {}
    for i in range(n_s):
        comp_groups.setdefault(find(i), []).append(i)

    # Anchor component = lowest vertical min_pt (or largest volume on tie)
    anchor_root = min(
        comp_groups.keys(),
        key=lambda r: (min(solids[idx][1].min_pt[up_idx] for idx in comp_groups[r]), -sum(solids[idx][1].volume for idx in comp_groups[r])),
    )
    anchor_members = set(comp_groups[anchor_root])

    for root_id, members in comp_groups.items():
        if root_id == anchor_root:
            continue
        # Find minimum surface gap from any part in this floating island to any part in anchor_members
        best_pair = None
        best_dist = float("inf")
        best_delta: Vec3 = (0.0, 0.0, 0.0)
        for m_i in members:
            for a_i in anchor_members:
                d = solids[m_i][1].surface_distance(solids[a_i][1])
                if d < best_dist:
                    best_dist = d
                    best_pair = (solids[m_i][0].name, solids[a_i][0].name)
                    best_delta = solids[m_i][1].gap_vector_to(solids[a_i][1])
        part_names = [solids[m_i][0].name for m_i in members]
        assert best_pair is not None
        issues.append(
            GeometryIssue(
                severity="CRITICAL",
                code="FLOATING_PART",
                parts=part_names,
                message=(
                    f"Disconnected/floating island {part_names} has a {best_dist:.3f}-unit air gap "
                    f"from `{best_pair[1]}` (tolerance {contact_tol:.3f})."
                ),
                repair_hint=(
                    f"Translate `{best_pair[0]}` (and attached island parts) by exact delta "
                    f"(Δx={best_delta[0]:+.3f}, Δy={best_delta[1]:+.3f}, Δz={best_delta[2]:+.3f}) "
                    f"or anchor parametrically (`child_min = parent_max`)."
                ),
            )
        )

    # --- CHECK 2: Solid-Body Volumetric Clipping & Duplicate-at-Origin Mesh Trap ---
    for i in range(n_s):
        if is_floor[i]:
            continue
        p_i, b_i = solids[i]
        v_i = b_i.volume
        if v_i <= 1e-9:
            continue
        for j in range(i + 1, n_s):
            if is_floor[j]:
                continue
            p_j, b_j = solids[j]
            v_j = b_j.volume
            if v_j <= 1e-9:
                continue
            v_int = b_i.intersection_volume(b_j)
            if v_int <= 0.0:
                continue
            overlap_smaller = v_int / min(v_i, v_j)
            overlap_larger = v_int / max(v_i, v_j)
            center_dist = vec_norm(vec_sub(b_i.center, b_j.center))
            if overlap_smaller > 0.85 and overlap_larger > 0.85 and center_dist < 0.02 * diag:
                issues.append(
                    GeometryIssue(
                        severity="CRITICAL",
                        code="DUPLICATE_OR_UNPOSITIONED_MESH",
                        parts=[p_i.name, p_j.name],
                        message=(
                            f"`{p_i.name}` and `{p_j.name}` occupy nearly identical 3D space at "
                            f"({b_i.center[0]:.2f}, {b_i.center[1]:.2f}, {b_i.center[2]:.2f}) ({100*overlap_smaller:.0f}% overlap)!"
                        ),
                        repair_hint=f"Forgot `.position.set(...)` / `translate(...)` on `{p_j.name}` or duplicated mesh at origin.",
                    )
                )
            elif overlap_smaller > 0.55 and overlap_larger > 0.18:
                # Severe unintended interpenetration of comparable-volume parts (allows thin pins/axles where overlap_larger <= 0.18)
                issues.append(
                    GeometryIssue(
                        severity="WARNING",
                        code="SOLID_CLIPPING",
                        parts=[p_i.name, p_j.name],
                        message=(
                            f"Solid clipping: `{p_i.name}` and `{p_j.name}` interpenetrate by "
                            f"{100*overlap_smaller:.1f}% of `{p_i.name if v_i < v_j else p_j.name}`'s volume."
                        ),
                        repair_hint=(
                            f"Offset `{p_i.name}` and `{p_j.name}` so surfaces mate (`center_offset = 0.5*size_A + 0.5*size_B`) "
                            f"instead of placing one center inside the other."
                        ),
                    )
                )

    # --- CHECK 3: Ground-Plane Alignment (Floating Whole Model or Buried Parts) ---
    obj_min_up = min(solids[idx][1].min_pt[up_idx] for idx in obj_indices)
    obj_height = max(solids[idx][1].max_pt[up_idx] for idx in obj_indices) - obj_min_up
    if abs(obj_min_up) > max(0.05, 0.12 * max(obj_height, 1e-3)):
        # Note: centered symmetric objects around origin (min_up == -max_up) get a softer warning unless floor exists
        has_explicit_floor = any(is_floor)
        obj_max_up = max(solids[idx][1].max_pt[up_idx] for idx in obj_indices)
        is_origin_centered = abs(obj_min_up + obj_max_up) < 0.05 * max(obj_height, 1e-3) and not has_explicit_floor
        if not is_origin_centered:
            issues.append(
                GeometryIssue(
                    severity="CRITICAL" if has_explicit_floor or obj_min_up < -0.15 * max(obj_height, 1.0) else "WARNING",
                    code="GROUND_PLANE_OFFSET",
                    parts=[solids[min(obj_indices, key=lambda k: solids[k][1].min_pt[up_idx])][0].name],
                    message=(
                        f"Assembly lowest {up_axis}-bound is {obj_min_up:+.3f} instead of resting on ground `{up_axis} = 0.000`."
                    ),
                    repair_hint=f"Shift root assembly {up_axis} by {-obj_min_up:+.3f} (remember centered box bottom is `pos_{up_axis.lower()} - height/2 = 0`).",
                )
            )

    # --- CHECK 4: Center-of-Mass (CoM) Gravity Support Footprint Check ---
    total_vol = sum(max(solids[idx][1].volume, 1e-6) for idx in obj_indices)
    com: Vec3 = (
        sum(solids[idx][1].center[0] * max(solids[idx][1].volume, 1e-6) for idx in obj_indices) / total_vol,
        sum(solids[idx][1].center[1] * max(solids[idx][1].volume, 1e-6) for idx in obj_indices) / total_vol,
        sum(solids[idx][1].center[2] * max(solids[idx][1].volume, 1e-6) for idx in obj_indices) / total_vol,
    )
    ground_touchers = [
        solids[idx][1]
        for idx in obj_indices
        if solids[idx][1].min_pt[up_idx] <= obj_min_up + max(contact_tol, 0.05 * max(obj_height, 1e-3))
    ]
    if ground_touchers and len(obj_indices) >= 2:
        h0, h1 = horiz_axes
        sup_min0 = min(b.min_pt[h0] for b in ground_touchers)
        sup_max0 = max(b.max_pt[h0] for b in ground_touchers)
        sup_min1 = min(b.min_pt[h1] for b in ground_touchers)
        sup_max1 = max(b.max_pt[h1] for b in ground_touchers)
        if not (sup_min0 - contact_tol <= com[h0] <= sup_max0 + contact_tol and sup_min1 - contact_tol <= com[h1] <= sup_max1 + contact_tol):
            ax_names = ("X", "Y", "Z")
            issues.append(
                GeometryIssue(
                    severity="WARNING",
                    code="COM_TIPPING_INSTABILITY",
                    parts=[],
                    message=(
                        f"Volumetric Center-of-Mass ({ax_names[h0]}={com[h0]:.2f}, {ax_names[h1]}={com[h1]:.2f}) "
                        f"falls OUTSIDE ground support base ({ax_names[h0]} in [{sup_min0:.2f},{sup_max0:.2f}], "
                        f"{ax_names[h1]} in [{sup_min1:.2f},{sup_max1:.2f}]) — model would tip over!"
                    ),
                    repair_hint="Center upper mass over the ground-contact base/legs/wheels.",
                )
            )

    # --- CHECK 5: Coordinate-Frame Confusion (Y-up vs Z-up) & Roblox Cylinder X-Axis Quirk ---
    if dialect in ("threejs", "roblox_luau"):
        # Check if parts named roof/head/top/chimney/spire have higher Z than Y while Y~0 (classic Z-up hallucination in Y-up engine!)
        top_parts = [(p, b) for p, b in solids if re.search(r"(roof|head|top|spire|turret|canopy|antenna)", p.name, re.I)]
        low_parts = [(p, b) for p, b in solids if re.search(r"(wheel|leg|foot|base|foundation|tire)", p.name, re.I)]
        if top_parts and low_parts:
            mean_top_y = sum(b.center[1] for _, b in top_parts) / len(top_parts)
            mean_low_y = sum(b.center[1] for _, b in low_parts) / len(low_parts)
            mean_top_z = sum(b.center[2] for _, b in top_parts) / len(top_parts)
            mean_low_z = sum(b.center[2] for _, b in low_parts) / len(low_parts)
            if (mean_top_y <= mean_low_y + 1e-3) and (mean_top_z > mean_low_z + 0.2 * diag):
                issues.append(
                    GeometryIssue(
                        severity="CRITICAL",
                        code="COORDINATE_FRAME_AXIS_CONFUSION",
                        parts=[p.name for p, _ in top_parts],
                        message=(
                            f"{dialect} uses **Y-up**, but upper part(s) {[p.name for p, _ in top_parts]} were stacked along **+Z** "
                            f"(mean Y={mean_top_y:.2f} <= base Y={mean_low_y:.2f}, while Z={mean_top_z:.2f} > base Z={mean_low_z:.2f})!"
                        ),
                        repair_hint=f"Swap Z-up coordinates to Y-up (`+Y` = vertical height, `XZ` = horizontal ground plane in {dialect}).",
                    )
                )

    if dialect == "roblox_luau":
        for p, _ in solids:
            if p.meta.get("roblox_shape") == "Cylinder":
                sx, sy, sz = p.local_extents
                # In Roblox Enum.PartType.Cylinder, local X is cylinder length/height, and min(Y, Z) is diameter!
                if sy > 1.5 * sx and abs(sy - sz) > 0.25 * sy and abs(p.euler_rad[2]) < 0.1:
                    issues.append(
                        GeometryIssue(
                            severity="CRITICAL",
                            code="ROBLOX_CYLINDER_X_AXIS_TRAP",
                            parts=[p.name],
                            message=(
                                f"Roblox `Enum.PartType.Cylinder` `{p.name}` has `Size=({sx:.2f}, {sy:.2f}, {sz:.2f})` with zero Z-rotation! "
                                "In Roblox, Cylinder axis is along **local X** (not Y), so an upright pillar needs `Size.X = height` + `CFrame.Angles(0, 0, math.rad(90))`!"
                            ),
                            repair_hint=f"Set `{p.name}.Size = Vector3.new({sy:.2f}, {sx:.2f}, {sz:.2f})` and multiply `CFrame` by `CFrame.Angles(0, 0, math.rad(90))`.",
                        )
                    )

    # --- CHECK 6: Bilateral Symmetry Audit (Left/Right Paired Components) ---
    by_stem: dict[str, list[tuple[str, Primitive3D, AABB3D]]] = {}
    for p, b in solids:
        m_lr = re.match(r"^(.*?)(?:_|-)?(left|right|fl|fr|rl|rr|bl|br|l|r)(\d*)$", p.name, re.I)
        if m_lr and m_lr.group(1):
            stem = (m_lr.group(1).lower() + m_lr.group(3)).strip("_-")
            side = m_lr.group(2).lower()
            by_stem.setdefault(stem, []).append((side, p, b))

    mirror_pairs = [("left", "right"), ("l", "r"), ("fl", "fr"), ("rl", "rr"), ("bl", "br")]
    for stem, entries in by_stem.items():
        side_map = {s: (p, b) for s, p, b in entries}
        for s_a, s_b in mirror_pairs:
            if s_a in side_map and s_b in side_map:
                pa, ba = side_map[s_a]
                pb, bb = side_map[s_b]
                up_diff = abs(ba.center[up_idx] - bb.center[up_idx])
                sz_diff = vec_norm(vec_sub(ba.size, bb.size))
                if up_diff > 0.04 * diag or sz_diff > 0.05 * diag:
                    issues.append(
                        GeometryIssue(
                            severity="WARNING",
                            code="BILATERAL_ASYMMETRY",
                            parts=[pa.name, pb.name],
                            message=(
                                f"Paired parts `{pa.name}` and `{pb.name}` break symmetry "
                                f"(height mismatch Δ{up_axis}={up_diff:.3f}, size mismatch={sz_diff:.3f})."
                            ),
                            repair_hint=f"Derive `{pa.name}` and `{pb.name}` from identical shared dimension constants with mirrored sign `±X`.",
                        )
                    )

    # Compute deterministic geometric quality score in [0.0, 1.0]
    crit_cnt = sum(1 for x in issues if x.severity == "CRITICAL")
    warn_cnt = sum(1 for x in issues if x.severity == "WARNING")
    score = max(0.0, round(1.0 - 0.30 * crit_cnt - 0.10 * warn_cnt, 4))
    passed = crit_cnt == 0 and warn_cnt == 0

    ascii_bp = render_multiview_ascii(solids, scene_box, up_axis)
    svg_bp = render_multiview_svg(solids, scene_box, up_axis)

    parts_summary = [
        {
            "name": p.name,
            "kind": p.kind,
            "aabb_min": [round(v, 3) for v in b.min_pt],
            "aabb_max": [round(v, 3) for v in b.max_pt],
            "size": [round(v, 3) for v in b.size],
        }
        for p, b in solids
    ]

    return GeometryAuditReport(
        dialect=dialect,
        up_axis=up_axis,
        part_count=len(solids),
        connected_components=len(comp_groups),
        scene_aabb=scene_box,
        center_of_mass=com,
        score=score,
        passed=passed,
        issues=issues,
        parts_summary=parts_summary,
        ascii_multiview=ascii_bp,
        svg_multiview=svg_bp,
    )


def build_repair_feedback_prompt(report: GeometryAuditReport) -> str:
    """Build exact spatial delta + orthographic ASCII feedback prompt for 1-turn closed-loop repair."""
    lines = [
        f"[AUTOMATED 3D GEOMETRY CRITIC AUDIT — Dialect: {report.dialect} ({report.up_axis}-up) | Score: {report.score:.2f}/1.00]",
        f"Extracted {report.part_count} solid parts across {report.connected_components} connected component(s).",
        "",
        "### Detected Spatial & Structural Defects (MUST FIX ALL):",
    ]
    for idx, iss in enumerate(report.issues, 1):
        lines.append(f"{idx}. [{iss.severity} / {iss.code}] {iss.message}")
        lines.append(f"   -> Exact Fix: {iss.repair_hint}")
    lines.extend([
        "",
        "### Orthographic Multi-View ASCII Blueprint of Your Current Geometry:",
        "```text",
        report.ascii_multiview,
        "```",
        "",
        "### Self-Repair Instructions:",
        "1. In `<think>`, recompute the **Parametric Anchor Table** (`const` named dimensions + exact parent-child attachment formulas `child_center = parent_max + 0.5 * child_size`) fixing every defect listed above.",
        "2. Verify zero floating parts, zero solid clipping, exact ground contact (`min_" + report.up_axis.lower() + " = 0`), and correct `" + report.up_axis + "-up` orientation.",
        "3. Output the complete, self-contained, corrected code block.",
    ])
    return "\n".join(lines)


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        txt = open(sys.argv[1], encoding="utf-8").read()
        rep = audit_3d_scene(txt)
        print(f"Dialect={rep.dialect} ({rep.up_axis}-up) | Parts={rep.part_count} | Score={rep.score} | Passed={rep.passed}")
        print(rep.ascii_multiview)
        for issue in rep.issues:
            print(f" - [{issue.severity}] {issue.code}: {issue.message}\n     Hint: {issue.repair_hint}")
