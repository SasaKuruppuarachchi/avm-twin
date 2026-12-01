"""Passive crossed-arm pin-in-slot landing clamp (geometry: avm/gripper_geom.py, from the original CAD).

Per clamp (all inside the vehicle articulation, attached to the airframe link `body`):
  slider_<n>     prismatic +Z (body -> slider), q = s in metres (0 released ... ~0.063 gripped), spring return
  arm_<n>_pos    revolute X at (+PIVOT_Y, 0), q = 0 in the gripped pose, >0 opening
  arm_<n>_neg    revolute X at (-PIVOT_Y, 0), q = 0 gripped, <0 opening
  pin_<n>_pos/neg  loop-closing D6 joints (excluded from the articulation tree): the arm's upper pin is
                 constrained to the slider's horizontal slot (free: translation along y and rotation about x).
Clamp frame C: origin on the slider axis at pivot height. The slider link frame equals C shifted by s.
"""
from __future__ import annotations

import math
import os
import numpy as np
from pxr import Gf, UsdGeom, UsdPhysics, PhysxSchema

from . import gripper_geom as GG
from . import usd_utils as U

DEG = 180.0 / math.pi
MM = 1e-3
CAD_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "assets", "cad"))


def arm_q(s_m: float) -> float:
    """Arm joint angle (rad, +y arm) for slider position s (m)."""
    return GG.arm_angle(GG.S_GRIP) - GG.arm_angle(s_m / MM)


def d6_pin_in_slot(stage, path, arm, slider, pin_arm_local, slot_slider_local, clearance=0.0, stiffness=0.0):
    """body0 = slider (slot frame: linear limits are expressed in it), body1 = arm (pin)."""
    j = UsdPhysics.Joint.Define(stage, path)
    j.CreateBody0Rel().SetTargets([slider])
    j.CreateBody1Rel().SetTargets([arm])
    j.CreateLocalPos0Attr(Gf.Vec3f(*map(float, slot_slider_local)))
    j.CreateLocalPos1Attr(Gf.Vec3f(*map(float, pin_arm_local)))
    j.CreateLocalRot0Attr(Gf.Quatf(1, 0, 0, 0))
    j.CreateLocalRot1Attr(Gf.Quatf(1, 0, 0, 0))
    j.CreateExcludeFromArticulationAttr(True)
    prim = j.GetPrim()
    for ax in ("transX", "rotY", "rotZ"):                    # locked DOFs
        lim = UsdPhysics.LimitAPI.Apply(prim, ax)
        lim.CreateLowAttr(1.0)
        lim.CreateHighAttr(-1.0)
    lim = UsdPhysics.LimitAPI.Apply(prim, "transZ")              # pin across the slot: clearance + compliant stop
    if clearance > 0 or stiffness > 0:
        lim.CreateLowAttr(-clearance)
        lim.CreateHighAttr(clearance)
        if stiffness > 0:
            pl = PhysxSchema.PhysxLimitAPI.Apply(prim, "transZ")
            pl.CreateStiffnessAttr(stiffness)
            pl.CreateDampingAttr(0.02 * stiffness ** 0.5 * 10)
    else:
        lim.CreateLowAttr(1.0)
        lim.CreateHighAttr(-1.0)
    lim = UsdPhysics.LimitAPI.Apply(prim, "transY")             # slot length
    lim.CreateLowAttr(-0.016)
    lim.CreateHighAttr(0.016)
    return prim


def _mesh_or_none(stage, path, name, mat, xform=None):
    f = os.path.join(CAD_DIR, name)
    if not os.path.exists(f):
        return None
    from .stl import stl_to_usd_mesh
    return stl_to_usd_mesh(stage, path, f, scale=MM, mat=mat, xform=xform)


def build_clamp(stage, root, body, name, C, p, M, rubber, plastic, s0=0.0, visuals=True):
    """Build one clamp whose frame C (metres, in `body` coordinates) is given. Returns dict of prim paths."""
    g = p.gripper
    C = np.asarray(C, float)
    pv, l1 = GG.PIVOT_Y * MM, GG.L1 * MM
    sg = GG.S_GRIP * MM
    out = dict(arms=[])
    # ------------------------------------------------------------------ slider
    sl = f"{root}/slider_{name}"
    U.rigid_link(stage, sl, C + (0, 0, s0), mass=g.slider_mass, inertia=(4e-4, 4e-4, 5e-5), com=(0, 0, -0.03))
    R, r = GG.PIPE_R * MM, 0.007
    zc_sl = -GG.SADDLE_BELOW_PIN * MM - R           # pipe centre in slider frame when seated
    for k, ang in enumerate((-24.0, 0.0, 24.0)):
        a = math.radians(ang)
        cy, cz = (R + r) * math.sin(a), zc_sl + (R + r) * math.cos(a)
        U.capsule(stage, f"{sl}/saddle{k}", (-0.020, cy, cz), (0.020, cy, cz), r, mat=M["rubber"],
                  collide=True, phys_mat=rubber, visible=(k == 1 and not visuals))
    if visuals:
        _slider_visuals(stage, sl, M)
    jp = U.joint(stage, f"{root}/joints/slider_{name}", "prismatic", body, sl, C, (0, 0, 0), axis="Z",
                 lower=0.0, upper=g.stroke_limit)
    U.drive(jp, "prismatic", g.spring_stiffness, 4.0, 1e3, target=-g.spring_preload / g.spring_stiffness)
    U.joint_state(jp, "prismatic", s0)
    out["slider"] = sl
    # ------------------------------------------------------------------ arms
    q0 = arm_q(s0)
    jaw = [np.array([0.0, y * MM, z * MM]) for (y, z) in GG.JAW_CLOSED]
    pin_rel = np.array([0.0, -(GG.pin_y(GG.S_GRIP) * MM + pv), sg])    # +y arm pin, gripped pose, rel. pivot
    for side, sgn in (("pos", 1.0), ("neg", -1.0)):
        al = f"{root}/arm_{name}_{side}"
        piv = C + (0, sgn * pv, 0)
        U.rigid_link(stage, al, piv, U.quat_axis_angle((1, 0, 0), sgn * q0), mass=g.jaw_mass,
                     inertia=(1.2e-4, 6e-5, 6e-5), com=(0, sgn * 0.0, -0.03))
        pts = [np.array([0, sgn * v[1], v[2]]) for v in jaw]
        for k in range(len(pts) - 1):
            U.capsule(stage, f"{al}/col{k}", pts[k], pts[k + 1], 0.004, collide=(k > 0), visible=False,
                      phys_mat=plastic)
        tip = pts[-1] + np.array([0, sgn * GG.JAW_PAD_INSET[0] * MM, GG.JAW_PAD_INSET[1] * MM])
        U.capsule(stage, f"{al}/pad", tip + (-0.011, 0, 0), tip + (0.011, 0, 0), 0.006, mat=M["rubber"],
                  collide=True, phys_mat=rubber, visible=not visuals)
        pin = np.array([0, sgn * pin_rel[1], pin_rel[2]])
        if visuals:
            _arm_visuals(stage, al, pts, pin, tip, sgn, M)
        jj = U.joint(stage, f"{root}/joints/arm_{name}_{side}", "revolute", body, al, piv, (0, 0, 0), axis="X",
                     lower=(-0.10 * DEG if sgn > 0 else -0.60 * DEG), upper=(0.60 * DEG if sgn > 0 else 0.10 * DEG))
        U.joint_state(jj, "revolute", sgn * q0 * DEG)
        if g.linkage_friction > 0:
            PhysxSchema.PhysxJointAPI.Apply(jj).CreateJointFrictionAttr(g.linkage_friction)
        # pin (arm frame) must lie on the slot line z = 0 of the slider frame, y free
        slot_pt = np.array([0, -sgn * (GG.pin_y(GG.S_GRIP) * MM), 0.0])
        d6_pin_in_slot(stage, f"{root}/joints/pin_{name}_{side}", al, sl, pin, slot_pt,
                       clearance=g.slot_clearance, stiffness=g.slot_stiffness)
        out["arms"].append(al)
    if visuals:
        _fixed_visuals(stage, f"{body}/clamp_{name}", C, M)
    return out


# ---------------------------------------------------------------------------------------- visuals
def _slider_visuals(stage, sl, M):
    if _mesh_or_none(stage, f"{sl}/cad", "grip_slider.stl", M["white"],
                     xform=("gripped_to_slider",)) is not None:
        _mesh_or_none(stage, f"{sl}/cad_pad", "grip_saddle_pad.stl", M["rubber"], xform=("gripped_to_slider",))
        return
    z_s = -GG.SADDLE_BELOW_PIN * MM
    hw = GG.SLIDER_BAR["half_w"] * MM
    U.box(stage, f"{sl}/bar", (0, 0, (z_s + 0.03) / 2), (0.016, 2 * hw, abs(z_s) + 0.03), mat=M["white"])
    U.box(stage, f"{sl}/wing", (0, 0, 0.0), (0.008, 2 * GG.WING["half_span"] * MM, 0.020), mat=M["white"])
    U.cylinder(stage, f"{sl}/stem", (0, 0, 0.02), (0, 0, 0.02 + GG.STEM16["length"] * MM), 0.008, mat=M["carbon"])
    R = GG.PIPE_R * MM
    zc = z_s - R
    for k in range(7):
        a0, a1 = math.radians(-24 + 8 * k), math.radians(-16 + 8 * k)
        U.bar(stage, f"{sl}/saddle_vis{k}", (0, (R + 0.003) * math.sin(a0), zc + (R + 0.003) * math.cos(a0)),
              (0, (R + 0.003) * math.sin(a1), zc + (R + 0.003) * math.cos(a1)), 0.018, 0.006, normal=(0, 0, 1),
              mat=M["rubber"])


def _arm_visuals(stage, al, pts, pin, tip, sgn, M):
    side = "pos" if sgn > 0 else "neg"
    if _mesh_or_none(stage, f"{al}/cad", f"grip_arm_{side}.stl", M["pink"], xform=("gripped_to_arm", sgn)) is not None:
        _mesh_or_none(stage, f"{al}/cad_pad", f"grip_pad_{side}.stl", M["rubber"], xform=("gripped_to_arm", sgn))
        return
    xo = 0.006 * sgn
    U.bar(stage, f"{al}/upper", (xo, 0, 0), pin + (xo, 0, 0), 0.014, 0.008, mat=M["pink"])
    for k in range(len(pts) - 1):
        U.bar(stage, f"{al}/jaw{k}", pts[k] + (xo, 0, 0), pts[k + 1] + (xo, 0, 0), 0.016, 0.008, mat=M["pink"])
    U.capsule(stage, f"{al}/pad_vis", tip + (-0.011, 0, 0), tip + (0.011, 0, 0), 0.006, mat=M["rubber"])
    U.cylinder(stage, f"{al}/pivot_pin", (-0.012, 0, 0), (0.012, 0, 0), 0.004, mat=M["alu"])
    U.cylinder(stage, f"{al}/slot_pin", pin + (-0.012, 0, 0), pin + (0.012, 0, 0), 0.003, mat=M["alu"])


def _fixed_visuals(stage, path, C, M):
    U.xform(stage, path)
    ok = _mesh_or_none(stage, f"{path}/bracket", "grip_bracket.stl", M["alu"], xform=("clamp", C))
    if ok is not None:
        _mesh_or_none(stage, f"{path}/mount", "grip_mount.stl", M["white"], xform=("clamp", C))
        _mesh_or_none(stage, f"{path}/tube", "grip_tube20.stl", M["carbon"], xform=("clamp", C))
        _mesh_or_none(stage, f"{path}/pins", "grip_pins.stl", M["alu"], xform=("clamp", C))
        _mesh_or_none(stage, f"{path}/collar", "grip_collar.stl", M["white"], xform=("clamp", C))
        return
    B, T, MO = GG.BRACKET, GG.TUBE20, GG.MOUNT
    poly = [(-B["bottom_half_w"], B["bottom_z"]), (B["bottom_half_w"], B["bottom_z"]),
            (B["top_half_w"], B["top_z"]), (-B["top_half_w"], B["top_z"])]
    poly = [(a * MM, b * MM) for a, b in poly]
    for xs in (-0.009, 0.009):
        m = U.mesh_extrude(stage, f"{path}/bracket_{'a' if xs < 0 else 'b'}", poly, 0.003, plane="yz", mat=M["alu"])
        U.set_xform(m, (C[0] + xs, C[1], C[2]))
    U.cylinder(stage, f"{path}/tube20", C + (0, 0, T["z0"] * MM), C + (0, 0, T["z1"] * MM), 0.010, mat=M["carbon"])
    U.box(stage, f"{path}/mount", C + (0, 0, (MO["z0"] + MO["z1"]) / 2 * MM),
          (MO["thickness"] * MM, 2 * MO["half_w"] * MM, (MO["z1"] - MO["z0"]) * MM), mat=M["white"])
