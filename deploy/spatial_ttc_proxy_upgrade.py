#!/usr/bin/env python3
"""Zero-Retrain Adaptive Intelligence & Closed-Loop 3D Spatial TTC Upgrade for YardCat-1-Flash.

Drop-in companion module for `deploy/glm53_effort_proxy.py` implementing:
  1. Automatic 3D/Spatial & Hard-Reasoning Intent Router (`classify_prompt_intent`):
     Eliminates the "3D-is-Code Under-Thinking Trap" (where YardCat's low-effort default allocates
     only ~10-180 thinking tokens to 3D prompts instead of the 1,500-3,500 tokens required to solve
     a multi-part 3D constraint graph).
  2. Dual KDA + NoPE-DSA Canonical Parametric Anchor-Graph Scaffold (`build_3d_spatial_scaffold`):
     Injects dialect-exact coordinate frame axioms (Three.js Y-up, Roblox Y-up + Cylinder local-X rule,
     Blender Z-up, OpenSCAD Z-up, OBJ CCW outward winding) and enforces Named Parametric Constants +
     Parent-Child Mate Equations (`child_min = parent_max`) so KDA delta-rule state doesn't overwrite
     prior parts and NoPE-DSA has unique content-addressable lexical keys.
  3. Zero-Dependency Closed-Loop 3D Geometry Critic & 1-Turn Prefix-Cached Self-Repair (`run_verified_3d_ttc`):
     Audits generated 3D code in <10 ms via `spatial_3d_critic.audit_3d_scene`, preserves Turn-1
     `reasoning_content` for >95% hybrid KDA+KV prefix cache hits, feeds back exact 3D snap vectors
     + 3-view orthographic ASCII blueprints, and deterministically selects the highest-scoring asset.
  4. Cache-Safe Sequential Verifier-Guided Best-of-N (`select_best_of_n_3d` / `select_best_of_n_general`):
     Serializes candidate rollouts (`np=1`) on 16 GB RAM Direct-I/O systems so unique routed experts
     never exceed single-stream working sets.
"""

from __future__ import annotations

import ast
import json
import re
import time
from collections import Counter
from dataclasses import dataclass
from typing import Any, Callable

from spatial_3d_critic import (
    GeometryAuditReport,
    audit_3d_scene,
    build_repair_feedback_prompt,
    detect_3d_dialect,
    strip_markdown_code,
)


# ==============================================================================
# 1. Zero-Overhead Prompt Intent & Spatial Dialect Classifier
# ==============================================================================

_3D_STRONG_PATTERNS: dict[str, re.Pattern[str]] = {
    "threejs": re.compile(
        r"\b(three\.?js|webgl|r3f|react-three-fiber|boxgeometry|cylindergeometry|buffergeometry|meshstandardmaterial|orbitcontrols)\b",
        re.I,
    ),
    "blender_bpy": re.compile(
        r"\b(blender|bpy|bmesh|primitive_cube_add|geometry\s+nodes)\b",
        re.I,
    ),
    "openscad": re.compile(
        r"\b(openscad|\.scad\b|csg\s+model|3d[- ]printable\s+(?:bracket|enclosure|gear|mount|part))\b",
        re.I,
    ),
    "roblox_luau": re.compile(
        r"\b(roblox|luau|cframe|instance\.new\s*\(\s*['\"](?:part|model|wedgepart)|vector3\.new)\b",
        re.I,
    ),
    "obj_mesh": re.compile(
        r"\b(wavefront\s+obj|\.obj\s+file|\.stl\s+file|raw\s+vertices\s+and\s+faces|triangle\s+mesh\s+vertices)\b",
        re.I,
    ),
    "glsl_sdf": re.compile(
        r"\b(raymarching|signed\s+distance\s+field|\bsdf\b|shadertoy|glsl\s+3d)\b",
        re.I,
    ),
}

_3D_GENERIC_RE = re.compile(
    r"\b(3d\s+(?:model|scene|car|rover|house|building|spaceship|character|robot|chair|table|asset|mesh|render|geometry|environment)|"
    r"procedural\s+3d|cad\s+model|orthographic|isometric\s+3d)\b",
    re.I,
)

_HARD_MATH_STEM_RE = re.compile(
    r"\b(aime|imo|putnam|prove\s+that|find\s+all\s+(?:integers|real|functions|polynomials)|"
    r"eigenvalue|lagrangian|hamiltonian|partition\s+function|galois|cohomology|differential\s+equation)\b",
    re.I,
)

_HARD_ARCH_DEBUG_RE = re.compile(
    r"\b(race\s+condition|deadlock|memory\s+corruption|lock-free|consensus|raft|paxos|"
    r"compiler\s+pass|simd|cuda\s+kernel|architect(?:ure)?\s+a\s+distributed)\b",
    re.I,
)


@dataclass(frozen=True)
class IntentDecision:
    category: str          # "spatial_3d", "hard_math_stem", "hard_arch_debug", "standard", "trivial"
    dialect: str           # "threejs", "blender_bpy", "openscad", "roblox_luau", "obj_mesh", "glsl_sdf", "none"
    recommended_mode: str  # "instant", "low", "high", "max"
    min_thinking_budget: int
    recommended_temp: float
    top_n_sigma: float     # ACL 2025 temperature-invariant pre-softmax outlier filter (0.0 = off)
    dry_multiplier: float  # llama.cpp sequence-aware anti-loop guard
    inject_3d_scaffold: bool


def classify_prompt_intent(messages: list[dict[str, Any]], requested_mode: str = "low") -> IntentDecision:
    """Classify the latest user turn (plus system hints) to route effort, sampling & 3D scaffolding."""
    last_user = ""
    sys_text = ""
    for m in messages:
        if not isinstance(m, dict):
            continue
        role = m.get("role", "")
        txt = str(m.get("content") or "")
        if role == "system":
            sys_text += "\n" + txt
        elif role == "user":
            last_user = txt

    probe = f"{sys_text[-600:]}\n{last_user}"

    # 1. Explicit 3D dialect match
    for dialect, pat in _3D_STRONG_PATTERNS.items():
        if pat.search(probe):
            # Even if caller left default `low`, auto-elevate 3D spatial creation to `high` (>=4096 budget)!
            eff_mode = "max" if requested_mode == "max" else "high"
            return IntentDecision(
                category="spatial_3d",
                dialect=dialect,
                recommended_mode=eff_mode,
                min_thinking_budget=4096 if eff_mode == "high" else -1,
                recommended_temp=0.68,
                top_n_sigma=1.45,
                dry_multiplier=0.55,
                inject_3d_scaffold=True,
            )

    # 2. Generic 3D creation match (defaults to Three.js unless code context suggests another dialect)
    if _3D_GENERIC_RE.search(last_user):
        inferred = detect_3d_dialect(last_user)
        dialect = inferred if inferred != "unknown" else "threejs"
        eff_mode = "max" if requested_mode == "max" else "high"
        return IntentDecision(
            category="spatial_3d",
            dialect=dialect,
            recommended_mode=eff_mode,
            min_thinking_budget=4096 if eff_mode == "high" else -1,
            recommended_temp=0.68,
            top_n_sigma=1.45,
            dry_multiplier=0.55,
            inject_3d_scaffold=True,
        )

    # 3. Competition Math / Theoretical STEM
    if _HARD_MATH_STEM_RE.search(last_user):
        eff_mode = "max" if requested_mode in ("high", "max") else "high"
        return IntentDecision(
            category="hard_math_stem",
            dialect="none",
            recommended_mode=eff_mode,
            min_thinking_budget=4096 if eff_mode == "high" else -1,
            recommended_temp=0.80,
            top_n_sigma=1.50,
            dry_multiplier=0.50,
            inject_3d_scaffold=False,
        )

    # 4. Hard Systems / Concurrency / Kernel Architecture
    if _HARD_ARCH_DEBUG_RE.search(last_user):
        eff_mode = requested_mode if requested_mode in ("high", "max") else "high"
        return IntentDecision(
            category="hard_arch_debug",
            dialect="none",
            recommended_mode=eff_mode,
            min_thinking_budget=3072,
            recommended_temp=0.75,
            top_n_sigma=1.45,
            dry_multiplier=0.50,
            inject_3d_scaffold=False,
        )

    # 5. Standard Coding / General Agent
    return IntentDecision(
        category="standard",
        dialect="none",
        recommended_mode=requested_mode,
        min_thinking_budget=1536 if requested_mode == "low" else 4096,
        recommended_temp=0.70 if requested_mode == "low" else 0.80,
        top_n_sigma=0.0,
        dry_multiplier=0.0,
        inject_3d_scaffold=False,
    )


# ==============================================================================
# 2. Canonical Parametric Anchor-Graph & Dual KDA/NoPE-DSA State-Pinning Scaffold
# ==============================================================================

_DIALECT_AXIOMS: dict[str, str] = {
    "threejs": (
        "- **Coordinate Frame (Three.js Right-Handed Y-Up):** `+Y` = UP (vertical height), `Y = 0` = ground plane, "
        "`+X` = RIGHT, `+Z` = FORWARD/TOWARD VIEWER (`XZ` is horizontal ground!). Never stack vertical height along `+Z`!\n"
        "- **Primitive Origins:** `THREE.BoxGeometry(w, h, d)` and `CylinderGeometry(rt, rb, h)` are **centered at local `(0,0,0)`**, "
        "so a box resting on ground `Y = 0` MUST have `position.y = h / 2`, and a child of height `h_c` stacked on top of parent "
        "`(y_p, h_p)` MUST satisfy `y_c = y_p + h_p / 2 + h_c / 2`!\n"
        "- **Wheels / Horizontal Cylinders:** `CylinderGeometry` axis defaults to vertical `Y`; rotate `rotation.z = Math.PI / 2` "
        "(axle along X) or `rotation.x = Math.PI / 2` (axle along Z) for upright rolling wheels!"
    ),
    "blender_bpy": (
        "- **Coordinate Frame (Blender Right-Handed Z-Up):** `+Z` = UP (vertical height), `Z = 0` = ground plane, "
        "`+X` = RIGHT, `+Y` = BACK/NORTH (`XY` is horizontal ground!).\n"
        "- **Primitive Sizing Trap:** `bpy.ops.mesh.primitive_cube_add(size=2.0)` creates a `2×2×2` cube (`±1.0` from center)! "
        "Prefer `primitive_cube_add(size=1.0, scale=(W, D, H), location=(x, y, z))` where `z_on_ground = H / 2`!"
    ),
    "openscad": (
        "- **Coordinate Frame (OpenSCAD Right-Handed Z-Up, Millimeters & Degrees):** `+Z` = UP, `Z = 0` = build plate, `rotate([rx,ry,rz])` uses **DEGREES**!\n"
        "- **Centering Trap:** `cube([w, d, h], center=false)` spans `[0..w, 0..d, 0..h]`, whereas `center=true` spans `[-w/2..w/2, -d/2..d/2, -h/2..h/2]`. "
        "Never mix `center=true` and `center=false` offsets without explicit `±h/2` terms! Extend `difference()` cutters by `eps = 0.05` past faces to prevent Z-fighting."
    ),
    "roblox_luau": (
        "- **Coordinate Frame (Roblox Right-Handed Y-Up):** `+Y` = UP (studs), `Y = 0` = ground, `+X` = RIGHT, `-Z` = FORWARD.\n"
        "- **CRITICAL ROBLOX CYLINDER TRAP:** For `Part.Shape = Enum.PartType.Cylinder`, the cylinder's length/height axis is **LOCAL X** (NOT Y!), "
        "and its diameter is `min(Size.Y, Size.Z)`! Therefore, an upright vertical pillar of height `H` and radius `R` MUST use "
        "`Size = Vector3.new(H, 2*R, 2*R)` AND `CFrame = CFrame.new(x, y, z) * CFrame.Angles(0, 0, math.rad(90))`!\n"
        "- **Anchoring:** Always set `part.Anchored = true` on static procedural assemblies."
    ),
    "obj_mesh": (
        "- **Mesh Topology & Winding Rule (Wavefront OBJ):** Use consistent **Counter-Clockwise (CCW)** vertex order when viewed from outside "
        "so face normals `n = (v2 - v1) × (v3 - v1)` point **OUTWARD** (positive signed volume). Every shared edge between adjacent faces must be "
        "traversed in opposite directions (`u -> v` vs `v -> u`) for watertight manifold geometry."
    ),
    "glsl_sdf": (
        "- **SDF Scene Rules:** Declare exact primitive bounds (`sdBox(p - center, halfExtents)` uses **half-extents**!), verify surface contact "
        "`dist == 0` at every part junction, use `smin` only for organic blends, and keep Lipschitz step bound `<= 1.0`."
    ),
}

_ANCHOR_GRAPH_PROTOCOL_HEADER = "[YARDCAT 3D PARAMETRIC ANCHOR-GRAPH & SPATIAL VERIFICATION PROTOCOL]"


def build_3d_spatial_scaffold(dialect: str) -> str:
    axioms = _DIALECT_AXIOMS.get(dialect, _DIALECT_AXIOMS["threejs"])
    return (
        f"{_ANCHOR_GRAPH_PROTOCOL_HEADER}\n"
        "You are synthesizing a multi-part 3D spatial assembly. Follow these mandatory geometric invariants:\n"
        f"{axioms}\n"
        "- **Mandatory `<think>` Spatial Blueprint Before Writing Code:**\n"
        "  1. Declare coordinate axes (`UP`, `RIGHT`, `FORWARD`) and overall real-world bounding dimensions `(W, H, D)`.\n"
        "  2. Build a **Named Parametric Constant Table** (`const WHEEL_R = ...; const CHASSIS_BOTTOM_Y = ...; const CHASSIS_TOP_Y = CHASSIS_BOTTOM_Y + CHASSIS_H;`). "
        "**NEVER emit anonymous guessed magic-number coordinates** when placing parts!\n"
        "  3. Derive every child part's position algebraically from its parent's named surface boundary (`child_min = parent_max` for stacking, "
        "`±TRACK_HALF_X` for left/right symmetry) and reference those named constants directly at every part emission site.\n"
        "  4. Audit before `</think>`: (a) Ground contact `scene_min_up == 0`, (b) Zero floating air-gaps (`connected_components == 1`), "
        "(c) Zero solid-body clipping or duplicate `(0,0,0)` meshes, (d) Exact left/right & front/back mirror symmetry."
    )


def inject_proxy_3d_routing(payload: dict[str, Any]) -> tuple[dict[str, Any], IntentDecision]:
    """Upgrade an OpenAI chat completion payload in-place with zero-retrain 3D/Math routing & scaffolding.

    100% safe for `deploy/glm53_effort_proxy.py`: appends system scaffold to the leading `system`
    message (never creating a mid-thread `user` message, so `ns.last_user_index` & interleaved thinking
    stay completely intact!).
    """
    p = dict(payload)
    msgs = list(p.get("messages") or [])

    # Determine caller's baseline requested mode
    model_name = str(p.get("model") or "yardcat-1-flash-low").lower()
    req_mode = "low"
    for tag in ("instant", "high", "max", "low"):
        if model_name.endswith(f"-{tag}") or model_name.endswith(f":{tag}"):
            req_mode = tag
            break
    if isinstance(p.get("reasoning_effort"), str) and p["reasoning_effort"].lower() in ("low", "high", "max"):
        req_mode = p["reasoning_effort"].lower()

    decision = classify_prompt_intent(msgs, requested_mode=req_mode)
    if decision.category == "standard":
        return p, decision

    # Elevate effort & safety thinking budget floor so 3D/hard math never under-thinks!
    ctk = dict(p.get("chat_template_kwargs") or {})
    if decision.recommended_mode in ("high", "max"):
        ctk["reasoning_effort"] = decision.recommended_mode
    p["chat_template_kwargs"] = ctk

    if decision.min_thinking_budget == -1:
        p.pop("reasoning_budget_tokens", None)
    else:
        cur_b = p.get("reasoning_budget_tokens")
        if cur_b is None or (isinstance(cur_b, int) and 0 <= cur_b < decision.min_thinking_budget):
            p["reasoning_budget_tokens"] = decision.min_thinking_budget

    p["temperature"] = decision.recommended_temp
    if decision.top_n_sigma > 0.0:
        p.setdefault("top_n_sigma", decision.top_n_sigma)
    if decision.dry_multiplier > 0.0:
        p.setdefault("dry_multiplier", decision.dry_multiplier)
        p.setdefault("dry_base", 1.75)
        p.setdefault("dry_allowed_length", 4)
        p.setdefault("dry_sequence_breakers", ["\n", ";", "{", "}"])

    # Inject Canonical Parametric Anchor-Graph Scaffold cleanly into leading system block (idempotent!)
    if decision.inject_3d_scaffold:
        already_injected = any(
            isinstance(m, dict) and _ANCHOR_GRAPH_PROTOCOL_HEADER in str(m.get("content") or "")
            for m in msgs
        )
        if not already_injected:
            scaffold = build_3d_spatial_scaffold(decision.dialect)
            if msgs and isinstance(msgs[0], dict) and msgs[0].get("role") == "system":
                m0 = dict(msgs[0])
                m0["content"] = (str(m0.get("content") or "").rstrip() + "\n\n" + scaffold).strip()
                msgs[0] = m0
            else:
                msgs.insert(0, {"role": "system", "content": scaffold})
            p["messages"] = msgs

    return p, decision


# ==============================================================================
# 3. Closed-Loop Execution-Verified 3D Self-Repair & Sequential Best-of-N TTC
# ==============================================================================

CompletionFn = Callable[[dict[str, Any]], dict[str, Any]]


@dataclass
class Verified3DResult:
    final_response: dict[str, Any]
    final_report: GeometryAuditReport
    initial_report: GeometryAuditReport
    repairs_attempted: int
    elapsed_ms: float


def run_verified_3d_ttc(
    payload: dict[str, Any],
    complete_fn: CompletionFn,
    max_repair_turns: int = 1,
) -> Verified3DResult:
    """Execute Pass-1 3D generation + <10ms Geometric Critic + prefix-cached Self-Repair loop.

    Preserves `reasoning_content` in the assistant turn during repair so `llama-server`
    `--cache-reuse 256 --reasoning-preserve` reuses 95%+ of the KDA + DSA KV cache!
    """
    t0 = time.perf_counter()
    routed_payload, decision = inject_proxy_3d_routing(payload)
    dialect = decision.dialect if decision.dialect not in ("none", "glsl_sdf") else None

    resp1 = complete_fn(routed_payload)
    msg1 = ((resp1.get("choices") or [{}])[0].get("message") or {})
    code1 = str(msg1.get("content") or "")
    rc1 = str(msg1.get("reasoning_content") or "")

    rep1 = audit_3d_scene(code1, dialect=dialect)
    best_resp = resp1
    best_rep = rep1

    if rep1.passed or max_repair_turns <= 0 or rep1.dialect == "unknown":
        return Verified3DResult(
            final_response=best_resp,
            final_report=best_rep,
            initial_report=rep1,
            repairs_attempted=0,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    cur_msgs = list(routed_payload.get("messages") or [])
    cur_assistant = {"role": "assistant", "content": code1}
    if rc1:
        cur_assistant["reasoning_content"] = rc1
    cur_msgs.append(cur_assistant)
    cur_msgs.append({"role": "user", "content": build_repair_feedback_prompt(rep1)})

    repairs_done = 0
    for turn in range(max_repair_turns):
        repairs_done += 1
        repair_payload = dict(routed_payload)
        repair_payload["messages"] = list(cur_msgs)
        # Preserve Turn-1 reasoning trace across repair turn for hybrid KDA/KV cache hit!
        ctk = dict(repair_payload.get("chat_template_kwargs") or {})
        ctk["clear_thinking"] = False
        ctk["reasoning_effort"] = "high"
        repair_payload["chat_template_kwargs"] = ctk
        repair_payload["temperature"] = 0.65

        resp_next = complete_fn(repair_payload)
        msg_next = ((resp_next.get("choices") or [{}])[0].get("message") or {})
        code_next = str(msg_next.get("content") or "")
        rc_next = str(msg_next.get("reasoning_content") or "")

        rep_next = audit_3d_scene(code_next, dialect=rep1.dialect)
        if rep_next.score >= best_rep.score:
            best_resp = resp_next
            best_rep = rep_next
        if rep_next.passed:
            break

        next_asst = {"role": "assistant", "content": code_next}
        if rc_next:
            next_asst["reasoning_content"] = rc_next
        cur_msgs.append(next_asst)
        cur_msgs.append({"role": "user", "content": build_repair_feedback_prompt(rep_next)})

    # Attach transparent `x_yardcat_3d_verification` telemetry block to OpenAI JSON response
    best_resp = dict(best_resp)
    best_resp["x_yardcat_3d_verification"] = {
        "dialect": best_rep.dialect,
        "up_axis": best_rep.up_axis,
        "initial_score": rep1.score,
        "final_score": best_rep.score,
        "passed": best_rep.passed,
        "part_count": best_rep.part_count,
        "connected_components": best_rep.connected_components,
        "repairs_attempted": repairs_done,
        "remaining_issues": [
            {"severity": i.severity, "code": i.code, "message": i.message}
            for i in best_rep.issues
        ],
    }

    return Verified3DResult(
        final_response=best_resp,
        final_report=best_rep,
        initial_report=rep1,
        repairs_attempted=repairs_done,
        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
    )


def select_best_of_n_3d(
    payload: dict[str, Any],
    complete_fn: CompletionFn,
    n_candidates: int = 3,
    repair_winner: bool = True,
) -> Verified3DResult:
    """Sequential Cache-Friendly Verifier-Guided Best-of-N for 3D Model Creation.

    Runs `n_candidates` rollouts SEQUENTIALLY (preserving 16 GB RAM Direct-I/O MoE cache locality
    and 100% prompt-prefix cache reuse), scores every candidate deterministically with
    `audit_3d_scene()`, and runs at most 1 repair turn on the top candidate if needed.
    """
    t0 = time.perf_counter()
    routed_payload, decision = inject_proxy_3d_routing(payload)
    dialect = decision.dialect if decision.dialect not in ("none", "glsl_sdf") else None

    temps = [0.68, 0.78, 0.86, 0.74]
    candidates: list[tuple[float, int, dict[str, Any], GeometryAuditReport]] = []

    for i in range(max(1, n_candidates)):
        cand_p = dict(routed_payload)
        cand_p["temperature"] = temps[i % len(temps)]
        resp = complete_fn(cand_p)
        msg = ((resp.get("choices") or [{}])[0].get("message") or {})
        rep = audit_3d_scene(str(msg.get("content") or ""), dialect=dialect)
        # Tie-break equal geometric scores by richer part detail (`min(part_count, 32)`)
        rank_key = rep.score + 0.001 * min(rep.part_count, 32)
        candidates.append((rank_key, i, resp, rep))
        if rep.passed and rep.part_count >= 4:
            break  # Early-exit TTC: zero wasted compute once a multi-part 1.00/1.00 asset is verified!

    candidates.sort(key=lambda x: x[0], reverse=True)
    _, _, best_resp, best_rep = candidates[0]
    first_rep = candidates[0][3]

    if repair_winner and not best_rep.passed and best_rep.dialect != "unknown":
        msg = ((best_resp.get("choices") or [{}])[0].get("message") or {})
        cur_msgs = list(routed_payload.get("messages") or [])
        asst = {"role": "assistant", "content": str(msg.get("content") or "")}
        if msg.get("reasoning_content"):
            asst["reasoning_content"] = str(msg["reasoning_content"])
        cur_msgs.append(asst)
        cur_msgs.append({"role": "user", "content": build_repair_feedback_prompt(best_rep)})

        rep_p = dict(routed_payload)
        rep_p["messages"] = cur_msgs
        rep_p["temperature"] = 0.65
        ctk = dict(rep_p.get("chat_template_kwargs") or {})
        ctk["clear_thinking"] = False
        rep_p["chat_template_kwargs"] = ctk

        repaired_resp = complete_fn(rep_p)
        repaired_msg = ((repaired_resp.get("choices") or [{}])[0].get("message") or {})
        repaired_rep = audit_3d_scene(str(repaired_msg.get("content") or ""), dialect=best_rep.dialect)
        if repaired_rep.score >= best_rep.score:
            best_resp = repaired_resp
            best_rep = repaired_rep
        repairs = 1
    else:
        repairs = 0

    return Verified3DResult(
        final_response=best_resp,
        final_report=best_rep,
        initial_report=first_rep,
        repairs_attempted=repairs,
        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
    )


def select_best_of_n_general(
    payload: dict[str, Any],
    complete_fn: CompletionFn,
    n_candidates: int = 3,
    mode: str = "auto",  # "python_code", "boxed_math", "auto"
) -> dict[str, Any]:
    """Zero-Retrain Sequential Verifier-Guided Best-of-N for Python Code & Math Reasoning."""
    routed_payload, _ = inject_proxy_3d_routing(payload)
    temps = [0.70, 0.80, 0.88, 0.75]
    rollouts: list[dict[str, Any]] = []

    for i in range(max(1, n_candidates)):
        cp = dict(routed_payload)
        cp["temperature"] = temps[i % len(temps)]
        rollouts.append(complete_fn(cp))

    def extract_text(r: dict[str, Any]) -> tuple[str, str]:
        m = ((r.get("choices") or [{}])[0].get("message") or {})
        return str(m.get("content") or ""), str(m.get("reasoning_content") or "")

    # Auto-detect math `\boxed{}` vs Python code block
    first_content, _ = extract_text(rollouts[0])
    eff_mode = mode
    if eff_mode == "auto":
        if "\\boxed" in first_content:
            eff_mode = "boxed_math"
        elif "```python" in first_content or "def " in first_content:
            eff_mode = "python_code"

    if eff_mode == "boxed_math":
        answers: list[str | None] = []
        for r in rollouts:
            c, _ = extract_text(r)
            m = re.findall(r"\\boxed\{([^{}]+)\}", c)
            ans = m[-1].strip() if m else None
            answers.append(ans)
        valid = [a for a in answers if a is not None]
        if valid:
            winner_ans, _ = Counter(valid).most_common(1)[0]
            # Among candidates agreeing with majority answer, pick shortest clean reasoning trace!
            matching = [
                (len(extract_text(r)[1]), idx, r)
                for idx, (r, a) in enumerate(zip(rollouts, answers))
                if a == winner_ans
            ]
            matching.sort(key=lambda x: x[0])
            return matching[0][2]

    if eff_mode == "python_code":
        scored: list[tuple[float, int, dict[str, Any]]] = []
        for idx, r in enumerate(rollouts):
            c, rc = extract_text(r)
            code = strip_markdown_code(c)
            score = 0.0
            try:
                tree = ast.parse(code)
                score += 1.0  # Valid Python AST!
                # Bonus for clean docstrings/type-annotations/functions & zero placeholder `pass`/`TODO`
                has_fn = any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) for n in tree.body)
                if has_fn:
                    score += 0.3
                if "TODO" not in code and "..." not in code:
                    score += 0.2
            except SyntaxError:
                score -= 1.0
            # Mild anti-overthinking tie-breaker
            score -= min(0.15, len(rc) / 100000.0)
            scored.append((score, -idx, r))
        scored.sort(reverse=True)
        return scored[0][2]

    return rollouts[0]
