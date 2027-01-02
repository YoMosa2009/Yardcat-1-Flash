#!/usr/bin/env python3
"""Comprehensive Automated Verification Suite for Track B (Zero-Retrain 3D & Intelligence Stack).

Tests all 5 procedural/mesh 3D dialects, all 7 geometric physics & topology checks, multi-view
ASCII + SVG blueprint generation, closed-loop 1-turn self-repair with `reasoning_content` prefix-cache
preservation, Best-of-N verifier selection, and QR-SVD layer-selective LoRA calibration on the actual
YardCat-1-Flash safetensors checkpoints!
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from typing import Any

_DEPLOY_DIR = str(Path(__file__).resolve().parent.parent / "deploy")
if _DEPLOY_DIR not in sys.path:
    sys.path.insert(0, _DEPLOY_DIR)

from layer_selective_lora_calibrator import qr_svd_merge_2d, verify_schedule_on_real_checkpoints
from spatial_3d_critic import audit_3d_scene, build_repair_feedback_prompt
from spatial_ttc_proxy_upgrade import (
    classify_prompt_intent,
    inject_proxy_3d_routing,
    run_verified_3d_ttc,
    select_best_of_n_3d,
    select_best_of_n_general,
)


class TestSpatial3DCriticAndClosedLoopTTC(unittest.TestCase):
    def test_threejs_detects_floating_axis_flip_and_duplicate_then_passes_repaired(self) -> None:
        # Broken Three.js rover:
        #  1. Wheels placed at y=0.4 (radius 0.4 -> resting on y=0), BUT chassis floating at y=2.2 (air gap!)
        #  2. Turret stacked along +Z (z=3.0, y=0.2) instead of +Y (classic Z-up confusion in Three.js!)
        #  3. Duplicate forgotten-position wheel mesh sitting at (0,0,0) twice!
        broken_threejs = """
```javascript
const WHEEL_R = 0.4;
const wheelGeo = new THREE.CylinderGeometry(WHEEL_R, WHEEL_R, 0.3, 16);
const wheel_fl = new THREE.Mesh(wheelGeo, mat);
wheel_fl.rotation.z = Math.PI / 2;
wheel_fl.position.set(-1.0, WHEEL_R, 1.2);
const wheel_fr = new THREE.Mesh(wheelGeo, mat);
wheel_fr.rotation.z = Math.PI / 2;
wheel_fr.position.set(1.0, WHEEL_R, 1.2);

const dupA = new THREE.Mesh(new THREE.BoxGeometry(0.5, 0.5, 0.5), mat);
const dupB = new THREE.Mesh(new THREE.BoxGeometry(0.5, 0.5, 0.5), mat);

const chassis = new THREE.Mesh(new THREE.BoxGeometry(2.0, 0.6, 3.0), mat);
chassis.position.set(0, 2.2, 0);

const turret_roof = new THREE.Mesh(new THREE.BoxGeometry(0.8, 0.4, 0.8), mat);
turret_roof.position.set(0, 0.2, 3.2);
```
"""
        rep_bad = audit_3d_scene(broken_threejs)
        self.assertEqual(rep_bad.dialect, "threejs")
        self.assertFalse(rep_bad.passed)
        codes = {i.code for i in rep_bad.issues}
        self.assertIn("FLOATING_PART", codes)
        self.assertIn("DUPLICATE_OR_UNPOSITIONED_MESH", codes)
        self.assertIn("COORDINATE_FRAME_AXIS_CONFUSION", codes)
        self.assertLess(rep_bad.score, 0.40)

        # Clean Parametric Anchor-Graph Three.js Rover (with loop-unrolled 4 wheels + Group hierarchy!)
        clean_threejs = """
```javascript
const WHEEL_R = 0.40;
const WHEEL_W = 0.30;
const CHASSIS_W = 1.80;
const CHASSIS_H = 0.50;
const CHASSIS_D = 3.00;
const CHASSIS_MIN_Y = WHEEL_R;
const CHASSIS_Y = CHASSIS_MIN_Y + CHASSIS_H / 2;
const CHASSIS_TOP_Y = CHASSIS_MIN_Y + CHASSIS_H;

const CABIN_H = 0.55;
const CABIN_Y = CHASSIS_TOP_Y + CABIN_H / 2;
const MAST_H = 0.70;
const MAST_Y = CHASSIS_TOP_Y + CABIN_H + MAST_H / 2;

const rover = new THREE.Group();
const chassis = new THREE.Mesh(new THREE.BoxGeometry(CHASSIS_W, CHASSIS_H, CHASSIS_D), bodyMat);
chassis.position.set(0, CHASSIS_Y, 0);
rover.add(chassis);

const cabin = new THREE.Mesh(new THREE.BoxGeometry(1.40, CABIN_H, 1.40), glassMat);
cabin.position.set(0, CABIN_Y, -0.20);
rover.add(cabin);

const mast_top = new THREE.Mesh(new THREE.CylinderGeometry(0.08, 0.08, MAST_H, 12), metalMat);
mast_top.position.set(0, MAST_Y, 0.25);
rover.add(mast_top);

const wheelGeo = new THREE.CylinderGeometry(WHEEL_R, WHEEL_R, WHEEL_W, 24);
for (const [sx, sz] of [[-1, -1], [1, -1], [-1, 1], [1, 1]]) {
    const wheel = new THREE.Mesh(wheelGeo, tireMat);
    wheel.rotation.z = Math.PI / 2;
    wheel.position.set(sx * (CHASSIS_W / 2 + WHEEL_W / 2 - 0.02), WHEEL_R, sz * 1.05);
    rover.add(wheel);
}
```
"""
        rep_good = audit_3d_scene(clean_threejs)
        self.assertEqual(rep_good.part_count, 7)  # chassis + cabin + mast + 4 loop-unrolled wheels!
        self.assertEqual(rep_good.connected_components, 1)
        self.assertTrue(rep_good.passed, msg=f"Unexpected issues: {rep_good.issues}")
        self.assertEqual(rep_good.score, 1.0)
        self.assertIn("FRONT (X right, Y up)", rep_good.ascii_multiview)
        self.assertIn("<svg", rep_good.svg_multiview)

    def test_openscad_csg_cutters_ignored_while_floating_boss_caught(self) -> None:
        # OpenSCAD mounting bracket with a through-hole cutter inside difference() + floating top boss
        scad_broken = """
base_w = 40;
base_d = 30;
base_h = 6;
boss_r = 8;
boss_h = 12;

difference() {
    cube([base_w, base_d, base_h], center=false);
    translate([20, 15, -1]) cylinder(h=base_h + 2, r=4, center=false);
}
// Bug: translated to z = 14 instead of z = base_h (6)!
translate([20, 15, 14]) cylinder(h=boss_h, r=boss_r, center=false);
"""
        rep_bad = audit_3d_scene(scad_broken)
        self.assertEqual(rep_bad.dialect, "openscad")
        self.assertEqual(rep_bad.up_axis, "Z")
        # Cutter cylinder must NOT be counted as a solid clipping defect!
        self.assertEqual(rep_bad.part_count, 2)
        codes = {i.code for i in rep_bad.issues}
        self.assertIn("FLOATING_PART", codes)
        self.assertNotIn("SOLID_CLIPPING", codes)

        scad_fixed = scad_broken.replace("translate([20, 15, 14])", "translate([20, 15, base_h])")
        rep_good = audit_3d_scene(scad_fixed)
        self.assertTrue(rep_good.passed, msg=f"Unexpected issues: {rep_good.issues}")
        self.assertEqual(rep_good.score, 1.0)

    def test_blender_bpy_symbolic_ast_catches_asymmetry_and_passes_clean_table(self) -> None:
        bpy_bad = """
import bpy
LEG_H = 0.75
TOP_T = 0.06
bpy.ops.mesh.primitive_cube_add(size=1.0, scale=(1.4, 0.8, TOP_T), location=(0, 0, LEG_H + TOP_T / 2))
top = bpy.context.active_object
top.name = "table_top"

bpy.ops.mesh.primitive_cube_add(size=1.0, scale=(0.08, 0.08, LEG_H), location=(-0.6, -0.3, LEG_H / 2))
l1 = bpy.context.active_object
l1.name = "leg_left"

# Bug: right leg scaled to height 0.45 and buried below z=0!
bpy.ops.mesh.primitive_cube_add(size=1.0, scale=(0.08, 0.08, 0.45), location=(0.6, -0.3, -0.10))
l2 = bpy.context.active_object
l2.name = "leg_right"
"""
        rep_bad = audit_3d_scene(bpy_bad)
        self.assertEqual(rep_bad.dialect, "blender_bpy")
        codes = {i.code for i in rep_bad.issues}
        self.assertIn("BILATERAL_ASYMMETRY", codes)
        self.assertIn("GROUND_PLANE_OFFSET", codes)

        bpy_clean = """
import bpy
LEG_H = 0.75
TOP_T = 0.06
bpy.ops.mesh.primitive_cube_add(size=1.0, scale=(1.4, 0.8, TOP_T), location=(0, 0, LEG_H + TOP_T / 2))
t = bpy.context.active_object
t.name = "table_top"

for sx in (-1, 1):
    for sy in (-1, 1):
        bpy.ops.mesh.primitive_cube_add(size=1.0, scale=(0.08, 0.08, LEG_H), location=(sx * 0.62, sy * 0.32, LEG_H / 2))
"""
        rep_good = audit_3d_scene(bpy_clean)
        self.assertEqual(rep_good.part_count, 5)
        self.assertTrue(rep_good.passed, msg=f"Unexpected issues: {rep_good.issues}")

    def test_roblox_luau_cylinder_x_axis_trap_detection_and_fix(self) -> None:
        luau_bad = """
local base = Instance.new("Part")
base.Name = "BasePedestal"
base.Size = Vector3.new(12, 1, 12)
base.Position = Vector3.new(0, 0.5, 0)

local pillar = Instance.new("Part")
pillar.Name = "TemplePillar"
pillar.Shape = Enum.PartType.Cylinder
-- Classic LLM Roblox bug: putting height 10 on Y without 90-deg Z rotation!
pillar.Size = Vector3.new(2, 10, 2)
pillar.Position = Vector3.new(0, 6.0, 0)
"""
        rep_bad = audit_3d_scene(luau_bad)
        self.assertEqual(rep_bad.dialect, "roblox_luau")
        codes = {i.code for i in rep_bad.issues}
        self.assertIn("ROBLOX_CYLINDER_X_AXIS_TRAP", codes)

        luau_fixed = """
local BASE_H = 1.0
local PILLAR_H = 10.0
local PILLAR_D = 2.0

local base = Instance.new("Part")
base.Name = "BasePedestal"
base.Size = Vector3.new(12, BASE_H, 12)
base.Position = Vector3.new(0, BASE_H / 2, 0)

local pillar = Instance.new("Part")
pillar.Name = "TemplePillar"
pillar.Shape = Enum.PartType.Cylinder
pillar.Size = Vector3.new(PILLAR_H, PILLAR_D, PILLAR_D)
pillar.CFrame = CFrame.new(0, BASE_H + PILLAR_H / 2, 0) * CFrame.Angles(0, 0, math.rad(90))
"""
        rep_good = audit_3d_scene(luau_fixed)
        self.assertTrue(rep_good.passed, msg=f"Unexpected issues: {rep_good.issues}")
        self.assertEqual(rep_good.score, 1.0)

    def test_obj_mesh_inverted_normals_detection(self) -> None:
        # Unit cube [0,1]^3 with outward CCW faces vs inward CW faces
        verts = """
v 0 0 0
v 1 0 0
v 1 1 0
v 0 1 0
v 0 0 1
v 1 0 1
v 1 1 1
v 0 1 1
"""
        ccw_faces = """
f 1 4 3 2
f 5 6 7 8
f 1 2 6 5
f 2 3 7 6
f 3 4 8 7
f 4 1 5 8
"""
        cw_inverted_faces = """
f 1 2 3 4
f 5 8 7 6
f 1 5 6 2
f 2 6 7 3
f 3 7 8 4
f 4 8 5 1
"""
        rep_ccw = audit_3d_scene(verts + ccw_faces)
        self.assertTrue(rep_ccw.passed, msg=f"CCW cube failed: {rep_ccw.issues}")

        rep_inv = audit_3d_scene(verts + cw_inverted_faces)
        self.assertFalse(rep_inv.passed)
        self.assertIn("INVERTED_NORMALS", {i.code for i in rep_inv.issues})

    def test_proxy_intent_router_and_closed_loop_repair_preserves_reasoning_cache(self) -> None:
        payload: dict[str, Any] = {
            "model": "yardcat-1-flash-low",
            "messages": [
                {"role": "system", "content": "You are a helpful coding assistant."},
                {"role": "user", "content": "Create a 3D modern watchtower in Three.js with base and roof."},
            ],
        }
        routed, decision = inject_proxy_3d_routing(payload)
        self.assertEqual(decision.category, "spatial_3d")
        self.assertEqual(decision.dialect, "threejs")
        self.assertEqual(decision.recommended_mode, "high")
        self.assertEqual(routed["chat_template_kwargs"]["reasoning_effort"], "high")
        self.assertGreaterEqual(routed["reasoning_budget_tokens"], 4096)
        # Verify leading system block was merged cleanly (still only 2 messages, preserving ns.last_user_index == 1!)
        self.assertEqual(len(routed["messages"]), 2)
        self.assertEqual(routed["messages"][0]["role"], "system")
        self.assertIn("PARAMETRIC ANCHOR-GRAPH", routed["messages"][0]["content"])

        # Mock upstream LLM: Turn 1 produces floating roof (y=5.5 instead of y=3.5), Turn 2 reads critic delta & fixes it!
        captured_calls: list[dict[str, Any]] = []

        def mock_llama_server(req: dict[str, Any]) -> dict[str, Any]:
            captured_calls.append(req)
            if len(captured_calls) == 1:
                return {
                    "choices": [{
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "reasoning_content": "Initial draft: tower height 3.0, placing roof around y=5.5.",
                            "content": (
                                "```javascript\n"
                                "const tower = new THREE.Mesh(new THREE.BoxGeometry(2, 3, 2), mat);\n"
                                "tower.position.set(0, 1.5, 0);\n"
                                "const roof = new THREE.Mesh(new THREE.ConeGeometry(1.6, 1.0, 4), mat);\n"
                                "roof.position.set(0, 5.5, 0);\n"
                                "```"
                            ),
                        },
                    }]
                }
            # Turn 2: verify Turn-1 reasoning_content was preserved and critic delta Δy=-2.000 was delivered!
            msgs = req["messages"]
            self.assertEqual(msgs[-2]["reasoning_content"], "Initial draft: tower height 3.0, placing roof around y=5.5.")
            self.assertIn("Δy=-2.000", msgs[-1]["content"])
            self.assertFalse(req["chat_template_kwargs"]["clear_thinking"])
            return {
                "choices": [{
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "reasoning_content": "Applying critic snap delta Δy = -2.000 -> roof_y = 3.0 + 0.5 = 3.5.",
                        "content": (
                            "```javascript\n"
                            "const TOWER_H = 3.0;\n"
                            "const ROOF_H = 1.0;\n"
                            "const tower = new THREE.Mesh(new THREE.BoxGeometry(2, TOWER_H, 2), mat);\n"
                            "tower.position.set(0, TOWER_H / 2, 0);\n"
                            "const roof = new THREE.Mesh(new THREE.ConeGeometry(1.6, ROOF_H, 4), mat);\n"
                            "roof.position.set(0, TOWER_H + ROOF_H / 2, 0);\n"
                            "```"
                        ),
                    },
                }]
            }

        ttc_res = run_verified_3d_ttc(payload, mock_llama_server, max_repair_turns=1)
        self.assertEqual(ttc_res.repairs_attempted, 1)
        self.assertFalse(ttc_res.initial_report.passed)
        self.assertTrue(ttc_res.final_report.passed)
        self.assertEqual(ttc_res.final_report.score, 1.0)
        self.assertTrue(ttc_res.final_response["x_yardcat_3d_verification"]["passed"])

    def test_best_of_n_3d_and_general_verifiers(self) -> None:
        # Best-of-N math majority vote + conciseness tie-break
        math_rolls = iter([
            {"choices": [{"message": {"reasoning_content": "err " * 50, "content": "\\boxed{41}"}}]},
            {"choices": [{"message": {"reasoning_content": "long valid " * 80, "content": "\\boxed{42}"}}]},
            {"choices": [{"message": {"reasoning_content": "crisp valid", "content": "\\boxed{42}"}}]},
        ])
        win_math = select_best_of_n_general(
            {"messages": [{"role": "user", "content": "Solve AIME problem"}]},
            lambda _: next(math_rolls),
            n_candidates=3,
        )
        self.assertEqual(win_math["choices"][0]["message"]["reasoning_content"], "crisp valid")

        # Best-of-N 3D early-exit once 1.00/1.00 multi-part model appears
        calls_3d = [0]

        def gen_3d(_: dict[str, Any]) -> dict[str, Any]:
            calls_3d[0] += 1
            if calls_3d[0] == 1:
                return {"choices": [{"message": {"content": "```javascript\nconst a = new THREE.Mesh(new THREE.BoxGeometry(1,1,1),m); a.position.set(0,5,0);\n```"}}]}
            return {
                "choices": [{
                    "message": {
                        "content": (
                            "```javascript\n"
                            "for (const sx of [-1, 1]) {\n"
                            "  const leg = new THREE.Mesh(new THREE.BoxGeometry(0.2, 1.0, 0.2), m);\n"
                            "  leg.position.set(sx * 0.5, 0.5, 0);\n"
                            "}\n"
                            "const beam = new THREE.Mesh(new THREE.BoxGeometry(1.4, 0.2, 0.4), m);\n"
                            "beam.position.set(0, 1.1, 0);\n"
                            "const cap = new THREE.Mesh(new THREE.SphereGeometry(0.25), m);\n"
                            "cap.position.set(0, 1.45, 0);\n"
                            "```"
                        )
                    }
                }]
            }

        res3d = select_best_of_n_3d(
            {"messages": [{"role": "user", "content": "Build a Three.js arch monument"}]},
            gen_3d,
            n_candidates=4,
        )
        self.assertEqual(calls_3d[0], 2)  # Early-exited on candidate 2 (score 1.00, 4 parts)!
        self.assertTrue(res3d.final_report.passed)

    def test_qr_svd_calibrator_on_real_yardcat_checkpoints(self) -> None:
        stats = verify_schedule_on_real_checkpoints(max_tensors=40)
        self.assertEqual(stats["audited_brainstem_projections"], 40)
        self.assertLess(stats["full_selective_svd32_mean_rel_err_pct"], 0.10)
        self.assertLess(stats["residual_delta_svd32_err_vs_shipped_pct"], 0.15)
        self.assertEqual(stats["residual_delta_svd64_exact_rel_err_pct"], 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
