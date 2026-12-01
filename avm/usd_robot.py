"""Procedural USD model of the aerial valve manipulator (hexacopter + passive clamps + valve turner).

Kinematic tree (one PhysX articulation, floating base):

    body ─┬─ slider_{F,B}      prismatic  +Z   spring-return drive (passive)
          ├─ jaw_{F,B}_{L,R}   revolute   X    mimic-coupled to slider (pin-in-slot linkage)
          └─ hub               revolute   Z    valve-turning DOF (velocity drive)
               ├─ rack         prismatic  Z    engage DOF (position drive)
               └─ vjaw_{0,1,2} revolute        mimic-coupled to rack (three-jaw chuck)

F/B = front/back clamp (x = +-x_offset), L/R = jaw on +y / -y side.
The passive clamp has no actuator: the vehicle weight pushes the slider up relative to the
bracket and the mimic constraint converts slider travel into jaw closure, so clamp force
scales with the load transmitted through the slider.
"""
from __future__ import annotations

import math
import os
import numpy as np
from pxr import Gf, UsdGeom, UsdPhysics, PhysxSchema

from .params import Params
from . import usd_utils as U

DEG = 180.0 / math.pi

COL = dict(
    carbon=((0.035, 0.035, 0.04), 0.2, 0.35),
    pink=((0.90, 0.10, 0.45), 0.0, 0.45),
    white=((0.88, 0.88, 0.86), 0.0, 0.4),
    alu=((0.75, 0.76, 0.78), 0.9, 0.3),
    red_anod=((0.70, 0.06, 0.04), 0.8, 0.3),
    rubber=((0.03, 0.03, 0.03), 0.0, 0.8),
    prop=((0.06, 0.06, 0.06), 0.0, 0.4),
    battery=((0.12, 0.12, 0.13), 0.0, 0.5),
    green=((0.1, 0.7, 0.2), 0.0, 0.4),
    gps=((0.05, 0.05, 0.05), 0.1, 0.5),
)


CAD = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "assets", "cad"))
CAD_TURNER_HUB_Z = -0.075        # hub height the turner CAD was drawn at (body frame)


def _cad(stage, path, name, mat, offset=None):
    """Load assets/cad/<name> (mm, body/own frame) as a visual mesh; returns None if the file is missing."""
    f = os.path.join(CAD, name)
    if not os.path.exists(f):
        return None
    from .stl import stl_to_usd_mesh
    return stl_to_usd_mesh(stage, path, f, mat=mat, xform=None if offset is None else ("offset", offset))


def _mats(stage, root):
    return {k: U.preview_material(stage, f"{root}/Looks/{k}", c, m, r) for k, (c, m, r) in COL.items()}


def jaw_profile_closed(p: Params):
    """Jaw centre-line (y, z) for the +y jaw in the clamp frame (pipe centre = origin) when closed."""
    g = p.gripper
    R, r = g.pipe_radius, g.pad_radius
    a = math.radians(g.contact_angle_deg)
    tip = ((R + r) * math.sin(a), (R + r) * math.cos(a))
    piv = g.jaw_pivot
    return [piv, (0.086, 0.036), (0.080, -0.022), tip]


def build_robot(stage, root: str, p: Params, pos=(0, 0, 1.0), yaw=0.0, visual_detail=True):
    """Create the articulated vehicle at `root`. Returns dict of important prim paths."""
    af, g, t = p.airframe, p.gripper, p.turner
    M = _mats(stage, root)
    rubber = U.physics_material(stage, f"{root}/PhysMat/rubber", g.friction, g.friction * 0.9)
    plastic = U.physics_material(stage, f"{root}/PhysMat/plastic", 0.5, 0.4)

    U.xform(stage, root, pos, U.quat_axis_angle((0, 0, 1), yaw))
    art = stage.GetPrimAtPath(root)
    UsdPhysics.ArticulationRootAPI.Apply(art)
    pa = PhysxSchema.PhysxArticulationAPI.Apply(art)
    pa.CreateEnabledSelfCollisionsAttr(False)
    pa.CreateSolverPositionIterationCountAttr(32)
    pa.CreateSolverVelocityIterationCountAttr(4)
    pa.CreateSleepThresholdAttr(0.0)
    pa.CreateStabilizationThresholdAttr(0.0)

    # ---------------------------------------------------------------- body (floating base)
    body = f"{root}/body"
    U.rigid_link(stage, body, (0, 0, 0), mass=af.body_mass, inertia=af.body_inertia)
    PhysxSchema.PhysxRigidBodyAPI.Apply(stage.GetPrimAtPath(body)).CreateSleepThresholdAttr(0.0)
    # collision: central hull
    U.box(stage, f"{body}/col_hull", (0, 0, 0.0), (0.20, 0.16, 0.07), collide=True, phys_mat=plastic, visible=False)
    if visual_detail:
        _body_visuals(stage, body, p, M)
    # rotor sites (for force application / visuals)
    rotor_pos = []
    for i in range(af.n_rotors):
        a = math.radians(30 + 60 * i)
        rotor_pos.append((af.arm_length * math.cos(a), af.arm_length * math.sin(a), 0.045))

    # ---------------------------------------------------------------- passive clamps (crossed-arm pin-in-slot)
    from . import usd_clamp, gripper_geom as GG
    paths = dict(body=body, sliders=[], jaws=[], rotor_pos=rotor_pos)
    zC = -(GG.MOUNT["hole_z"] + GG.MOUNT_TO_CG) * 1e-3          # clamp frame below the CG
    for name, xg in (("F", g.x_offset), ("B", -g.x_offset)):
        cl = usd_clamp.build_clamp(stage, root, body, name, (xg, 0.0, zC), p, M, rubber, plastic,
                                   visuals=visual_detail)
        paths["sliders"].append(cl["slider"])
        paths["jaws"] += cl["arms"]
    if visual_detail:
        for yt in (-GG.MOUNT["hole_y"] * 1e-3, GG.MOUNT["hole_y"] * 1e-3):   # landing tubes through the mounts
            U.cylinder(stage, f"{body}/visual/ltube_{'n' if yt < 0 else 'p'}", (-0.17, yt, zC + GG.MOUNT["hole_z"] * 1e-3),
                       (0.17, yt, zC + GG.MOUNT["hole_z"] * 1e-3), 0.008, mat=M["carbon"])
            for xl in (-0.06, 0.06):
                U.cylinder(stage, f"{body}/visual/leg_{'n' if yt < 0 else 'p'}{'n' if xl < 0 else 'p'}",
                           (xl, yt, zC + GG.MOUNT["hole_z"] * 1e-3), (xl, yt * 0.6, -0.025), 0.007, mat=M["carbon"])

    # ---------------------------------------------------------------- valve turner (2 DOF)
    hub = f"{root}/hub"
    # optional compliant XY float between airframe and turner (two spring-centred prismatic joints)
    ft = t.float_travel
    fx, fy = f"{root}/float_x", f"{root}/float_y"
    U.rigid_link(stage, fx, (0, 0, t.hub_z + 0.02), mass=0.02, inertia=(1e-5, 1e-5, 1e-5))
    U.rigid_link(stage, fy, (0, 0, t.hub_z + 0.02), mass=0.02, inertia=(1e-5, 1e-5, 1e-5))
    U.box(stage, f"{fy}/carriage", (0, 0, 0.0), (0.05, 0.05, 0.012), mat=M["alu"])
    jfx = U.joint(stage, f"{root}/joints/float_x", "prismatic", body, fx, (0, 0, t.hub_z + 0.02), (0, 0, 0),
                  axis="X", lower=-ft, upper=ft)
    jfy = U.joint(stage, f"{root}/joints/float_y", "prismatic", fx, fy, (0, 0, 0), (0, 0, 0), axis="Y",
                  lower=-ft, upper=ft)
    for jf in (jfx, jfy):
        U.drive(jf, "prismatic", t.float_stiffness, 6.0, 1e3, target=0.0)
    U.rigid_link(stage, hub, (0, 0, t.hub_z), mass=t.hub_mass, inertia=(3e-4, 3e-4, 5e-4))
    jh = U.joint(stage, f"{root}/joints/turn", "revolute", fy, hub, (0, 0, -0.02), (0, 0, 0), axis="Z")
    U.drive(jh, "revolute", 0.0, 5.0, t.turn_torque_limit)      # velocity mode, damping per deg/s
    rack = f"{root}/rack"
    U.rigid_link(stage, rack, (0, 0, t.hub_z), mass=0.02, inertia=(1e-5, 1e-5, 1e-5))
    if _cad(stage, f"{rack}/cad", "turner_rack.stl", M["alu"], offset=(0, 0, -CAD_TURNER_HUB_Z)) is None:
        U.box(stage, f"{rack}/bar", (0, 0, 0.02), (0.012, 0.008, 0.06), mat=M["alu"])
    jr = U.joint(stage, f"{root}/joints/rack", "prismatic", hub, rack, (0, 0, 0), (0, 0, 0), axis="Z",
                 lower=-t.rack_travel, upper=0.0)
    U.drive(jr, "prismatic", 80000.0, 800.0, t.engage_force, target=0.0)   # stiff rack servo, force-capped
    if visual_detail:
        _hub_visuals(stage, hub, p, M)
    vth, vover = t.jaw_open_angle, math.radians(3.0)
    vgear = (vth + vover) / t.rack_travel
    rw = p.valve.handwheel_radius + 0.006 + 0.006     # rim tube + pad radius
    tip_drop = t.jaw_length
    paths["vjaws"] = []
    for k in range(3):
        az = math.radians(90 + 120 * k)
        rh = np.array([math.cos(az), math.sin(az), 0.0])
        u = np.cross(rh, [0, 0, 1])                    # rotation axis (local X), right-handed (u, r, z)
        Rm = np.stack([u, rh, [0, 0, 1]], axis=1)
        q = U.quat_from_matrix(Rm)
        piv = rh * t.jaw_pivot_radius
        vj = f"{root}/vjaw_{k}"
        q_open = q * U.quat_axis_angle((1, 0, 0), vth)
        U.rigid_link(stage, vj, piv + (0, 0, t.hub_z), q_open, mass=t.jaw_mass, inertia=(2e-5, 2e-5, 5e-6),
                     com=(0, -0.005, -0.04))
        # local frame: x = axis, y = radial out, z = up ; closed pose geometry
        tip = np.array([0, rw - t.jaw_pivot_radius, -tip_drop])
        mid = np.array([0, 0.004, -0.045])
        if _cad(stage, f"{vj}/cad", "turner_jaw.stl", M["white"]) is not None:
            _cad(stage, f"{vj}/cad_pad", "turner_jaw_pad.stl", M["rubber"])
        else:
            U.bar(stage, f"{vj}/plate0", (0, 0, 0), mid, 0.016, 0.004, normal=(0, 1, 0), mat=M["white"])
            U.bar(stage, f"{vj}/plate1", mid, tip, 0.016, 0.004, normal=(0, 1, 0), mat=M["white"])
        U.capsule(stage, f"{vj}/col0", (0, 0, -0.01), mid, 0.004, collide=True, visible=False, phys_mat=plastic)
        U.capsule(stage, f"{vj}/pad", tip + (-0.009, 0, 0), tip + (0.009, 0, 0), 0.006, mat=M["rubber"],
                  visible=not os.path.exists(os.path.join(CAD, "turner_jaw.stl")),
                  collide=True, phys_mat=rubber)
        jv = U.joint(stage, f"{root}/joints/vjaw_{k}", "revolute", hub, vj, piv, (0, 0, 0), axis="X",
                     rot0=q, rot1=Gf.Quatf(1, 0, 0, 0), lower=-(vover + 0.1) * DEG, upper=(vth + 0.1) * DEG)
        # rack q in [-travel, 0]; jaw = vth + vgear*q  ->  jaw - vgear*q - vth = 0
        U.mimic(jv, "rotX", stage.GetPrimAtPath(f"{root}/joints/rack"), "rotX",
                gearing=-vgear * DEG, offset=-vth * DEG)
        U.joint_state(jv, "revolute", vth * DEG)
        paths["vjaws"].append(vj)

    # downward camera (sensor prim; parented to body)
    cam = UsdGeom.Camera.Define(stage, f"{body}/cam_down")
    U.set_xform(cam.GetPrim(), p.camera.mount, U.quat_axis_angle((0, 0, 1), -math.pi / 2))
    hfov = math.radians(p.camera.hfov_deg)
    focal = 3.04e-3
    aperture_h = 2 * focal * math.tan(hfov / 2)
    cam.CreateFocalLengthAttr(focal * 1000)
    cam.CreateHorizontalApertureAttr(aperture_h * 1000)
    cam.CreateVerticalApertureAttr(aperture_h * 1000 * p.camera.height / p.camera.width)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.02, 200))
    paths["camera"] = f"{body}/cam_down"
    paths["hub"], paths["rack"] = hub, rack
    return paths


# -------------------------------------------------------------------------------------- visuals
def _body_visuals(stage, body, p, M):
    af = p.airframe
    v = f"{body}/visual"
    U.xform(stage, v)
    if _cad(stage, f"{v}/cad_plates", "frame_plates.stl", M["carbon"]) is not None:
        _cad(stage, f"{v}/cad_arms", "frame_arms.stl", M["carbon"])
        _cad(stage, f"{v}/cad_motors", "frame_motors.stl", M["red_anod"])
        _cad(stage, f"{v}/cad_props", "frame_props.stl", M["prop"])
        _cad(stage, f"{v}/cad_battery", "frame_battery.stl", M["battery"])
        _cad(stage, f"{v}/cad_ltubes", "frame_landing_tubes.stl", M["carbon"])
        _cad(stage, f"{v}/cad_legs", "frame_legs.stl", M["carbon"])
        U.cylinder(stage, f"{v}/gps_mast", (-0.06, 0, 0.03), (-0.06, 0, 0.17), 0.004, mat=M["carbon"])
        U.cylinder(stage, f"{v}/gps", (-0.06, 0, 0.17), (-0.06, 0, 0.185), 0.03, mat=M["gps"])
        U.box(stage, f"{v}/rpi", (0.0, 0.10, -0.03), (0.085, 0.056, 0.018), mat=M["green"])
        U.box(stage, f"{v}/led", (0.03, 0.0, 0.03), (0.012, 0.012, 0.004), mat=M["green"])
        for i in range(af.n_rotors):
            a = math.radians(30 + 60 * i)
            c, s_ = math.cos(a), math.sin(a)
            L = af.arm_length
            U.cylinder(stage, f"{v}/disc{i}", (L * c, L * s_, 0.066), (L * c, L * s_, 0.0675), af.prop_radius,
                       mat=_disc_material(stage, f"{body}/Looks/disc"))
        return
    # centre plates
    hexpts = [(0.11 * math.cos(math.radians(60 * i)), 0.11 * math.sin(math.radians(60 * i))) for i in range(6)]
    U.mesh_extrude(stage, f"{v}/plate_top", hexpts, 0.003, plane="xy", offset=0.02, mat=M["carbon"])
    U.mesh_extrude(stage, f"{v}/plate_bot", hexpts, 0.003, plane="xy", offset=-0.025, mat=M["carbon"])
    U.box(stage, f"{v}/battery", (0, 0, 0.06), (0.16, 0.06, 0.05), mat=M["battery"])
    U.box(stage, f"{v}/strap", (0, 0, 0.061), (0.02, 0.064, 0.052), mat=M["rubber"])
    U.box(stage, f"{v}/fc", (0.0, 0, -0.005), (0.08, 0.05, 0.02), mat=M["gps"])
    U.box(stage, f"{v}/led", (0.03, 0.0, 0.006), (0.012, 0.012, 0.004), mat=M["green"])
    U.cylinder(stage, f"{v}/gps_mast", (-0.06, 0, 0.02), (-0.06, 0, 0.16), 0.004, mat=M["carbon"])
    U.cylinder(stage, f"{v}/gps", (-0.06, 0, 0.16), (-0.06, 0, 0.175), 0.03, mat=M["gps"])
    U.box(stage, f"{v}/rpi", (0.06, 0.0, -0.035), (0.085, 0.056, 0.018), mat=M["green"])
    for i in range(af.n_rotors):
        a = math.radians(30 + 60 * i)
        c, s = math.cos(a), math.sin(a)
        L = af.arm_length
        U.bar(stage, f"{v}/arm{i}", (0.08 * c, 0.08 * s, 0.0), (L * c, L * s, 0.0), 0.022, 0.022, normal=(0, 0, 1),
              mat=M["carbon"])
        U.cylinder(stage, f"{v}/motor{i}", (L * c, L * s, 0.012), (L * c, L * s, 0.045), 0.020, mat=M["red_anod"])
        U.cylinder(stage, f"{v}/bell{i}", (L * c, L * s, 0.045), (L * c, L * s, 0.052), 0.008, mat=M["alu"])
        # blur disc + two blades
        disc = U.cylinder(stage, f"{v}/disc{i}", (L * c, L * s, 0.055), (L * c, L * s, 0.0565),
                          af.prop_radius, mat=_disc_material(stage, f"{body}/Looks/disc"))
        ang = 37.0 * i
        ca, sa = math.cos(math.radians(ang)), math.sin(math.radians(ang))
        r = af.prop_radius
        U.bar(stage, f"{v}/blade{i}", (L * c - r * ca, L * s - r * sa, 0.057), (L * c + r * ca, L * s + r * sa, 0.057),
              0.022, 0.003, normal=(0, 0, 1), mat=M["prop"])
        # ESC
        U.box(stage, f"{v}/esc{i}", (0.18 * c, 0.18 * s, -0.016), (0.05, 0.022, 0.008),
              U.quat_axis_angle((0, 0, 1), a), mat=M["red_anod"])


def _disc_material(stage, path):
    """Translucent rotor-blur disc (OmniPBR cutout opacity)."""
    from pxr import Sdf, UsdShade
    if stage.GetPrimAtPath(path):
        return UsdShade.Material(stage.GetPrimAtPath(path))
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, path + "/Shader")
    sh.SetSourceAsset("OmniPBR.mdl", "mdl")
    sh.SetSourceAssetSubIdentifier("OmniPBR", "mdl")
    sh.CreateInput("diffuse_color_constant", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.05, 0.05, 0.06))
    sh.CreateInput("enable_opacity", Sdf.ValueTypeNames.Bool).Set(True)
    sh.CreateInput("opacity_constant", Sdf.ValueTypeNames.Float).Set(0.12)
    sh.CreateInput("reflection_roughness_constant", Sdf.ValueTypeNames.Float).Set(0.6)
    mat.CreateSurfaceOutput("mdl").ConnectToSource(sh.ConnectableAPI(), "out")
    return mat


def _bracket_visuals(stage, path, G, p, M):
    """Fixed parts of the clamp attached to the airframe: CF outer tube, aluminium bracket, mount."""
    g = p.gripper
    U.xform(stage, path)
    top = np.array([G[0], 0, -0.025])
    U.cylinder(stage, f"{path}/tube", top, G + (0, 0, 0.12), 0.010, mat=M["carbon"])
    U.box(stage, f"{path}/mount", top + (0, 0, -0.012), (0.05, 0.05, 0.025), mat=M["white"])
    # aluminium bracket plates (two, either side of the jaws)
    piv = g.jaw_pivot
    poly = [(-piv[0] - 0.012, piv[1] - 0.010), (piv[0] + 0.012, piv[1] - 0.010), (0.030, piv[1] + 0.055),
            (-0.030, piv[1] + 0.055)]
    for xs in (-g.jaw_halfwidth_x - 0.006, g.jaw_halfwidth_x + 0.006):
        m = U.mesh_extrude(stage, f"{path}/plate_{'a' if xs < 0 else 'b'}", poly, 0.003, plane="yz", offset=0.0,
                           mat=M["alu"])
        U.set_xform(m, (G[0] + xs, 0, G[2]))
    for side in (1, -1):
        U.cylinder(stage, f"{path}/strut{'p' if side > 0 else 'n'}", (G[0], side * 0.012, -0.03), (G[0], side * piv[0], G[2] + piv[1]),
                   0.004, mat=M["carbon"])


def _hub_visuals(stage, hub, p, M):
    t = p.turner
    off = (0.0, 0.0, -CAD_TURNER_HUB_Z)
    if _cad(stage, f"{hub}/cad_hub", "turner_hub.stl", M["white"], offset=off) is not None:
        _cad(stage, f"{hub}/cad_motor", "turner_motor.stl", M["gps"], offset=off)
        if t.hub_z < CAD_TURNER_HUB_Z - 1e-3:       # mast extension down to the lowered hub
            U.cylinder(stage, f"{hub}/mast", (0, 0, 0.04), (0, 0, CAD_TURNER_HUB_Z - t.hub_z + 0.04), 0.009,
                       mat=M["carbon"])
        return
    U.cylinder(stage, f"{hub}/disc", (0, 0, -0.004), (0, 0, 0.006), t.jaw_pivot_radius + 0.012, mat=M["white"])
    U.cylinder(stage, f"{hub}/gearbox", (0, 0, 0.006), (0, 0, 0.040), 0.018, mat=M["alu"])
    U.box(stage, f"{hub}/motor", (0.0, 0.03, 0.03), (0.025, 0.035, 0.03), mat=M["gps"])
    for k in range(3):
        az = math.radians(90 + 120 * k)
        c = np.array([math.cos(az), math.sin(az), 0]) * t.jaw_pivot_radius
        U.box(stage, f"{hub}/lug{k}", c + (0, 0, -0.004), (0.018, 0.018, 0.012), mat=M["white"])


def build_clamp_rig(stage, root, p: Params, pos=(0, 0, 1.0), lever=0.377):
    """Bench flip-test rig (report Fig. 5.2): one clamp hanging from its mount, which carries the vertical
    load W (applied as a weight force by the experiment script) and a horizontal lever tube of length
    `lever` perpendicular to the pipe. Floating articulation; the mount link frame = clamp frame C."""
    from . import usd_clamp, gripper_geom as GG
    g = p.gripper
    M = _mats(stage, root)
    rubber = U.physics_material(stage, f"{root}/PhysMat/rubber", g.friction, g.friction * 0.9)
    plastic = U.physics_material(stage, f"{root}/PhysMat/plastic", 0.5, 0.4)
    U.xform(stage, root, pos)
    UsdPhysics.ArticulationRootAPI.Apply(stage.GetPrimAtPath(root))
    pa = PhysxSchema.PhysxArticulationAPI.Apply(stage.GetPrimAtPath(root))
    pa.CreateEnabledSelfCollisionsAttr(False)
    pa.CreateSolverPositionIterationCountAttr(32)
    pa.CreateSleepThresholdAttr(0.0)
    mount = f"{root}/mount"
    U.rigid_link(stage, mount, (0, 0, 0), mass=0.25, inertia=(4e-3, 4e-3, 1e-3), com=(0, 0, 0.15))
    PhysxSchema.PhysxRigidBodyAPI.Apply(stage.GetPrimAtPath(mount)).CreateSleepThresholdAttr(0.0)
    z_lever = GG.MOUNT["hole_z"] * 1e-3
    U.cylinder(stage, f"{mount}/lever", (0, 0, z_lever), (0, lever, z_lever), 0.008, mat=M["alu"])
    U.box(stage, f"{mount}/weights", (0, 0, GG.MOUNT["z1"] * 1e-3 + 0.03), (0.08, 0.08, 0.06), mat=M["gps"])
    usd_clamp.build_clamp(stage, root, mount, "F", (0, 0, 0), p, M, rubber, plastic)
    return dict(mount=mount, lever_tip=(0, lever, z_lever), h_load=GG.MOUNT["z1"] * 1e-3 + 0.03)
