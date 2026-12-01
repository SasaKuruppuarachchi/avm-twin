"""Valve station: horizontal 90 mm pipe with a gate valve and an AprilTag fiducial plate.

Station frame: origin on the deck directly below the valve stem, x along the pipe, z up.
The pipe centre is at height `pipe_height`. Physics: pipe = static capsules (exactly round),
valve handwheel = 1-DOF fixed-base articulation whose stem drive acts as saturated friction
(velocity target 0, maxForce = breakaway torque) plus viscous damping.
"""
from __future__ import annotations

import math
import os
import numpy as np
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade, PhysxSchema

from .params import Params
from . import usd_utils as U

DEG = 180.0 / math.pi


def aruco_png(out_dir, marker_id, dictionary="DICT_APRILTAG_36h11", px=600):
    import cv2
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary))
    img = cv2.aruco.generateImageMarker(d, marker_id, px)
    border = px // 6                       # white quiet zone
    img = cv2.copyMakeBorder(img, border, border, border, border, cv2.BORDER_CONSTANT, value=255)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"aruco_{dictionary}_{marker_id}.png")
    cv2.imwrite(path, img)
    return path, (px + 2 * border) / px


def textured_quad(stage, path, center, size, tex_path, normal_up=True):
    """Flat square with an unlit-ish diffuse texture (used for markers)."""
    h = size / 2
    m = UsdGeom.Mesh.Define(stage, path)
    m.CreatePointsAttr([Gf.Vec3f(-h, -h, 0), Gf.Vec3f(h, -h, 0), Gf.Vec3f(h, h, 0), Gf.Vec3f(-h, h, 0)])
    m.CreateFaceVertexCountsAttr([4])
    m.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    m.CreateNormalsAttr([Gf.Vec3f(0, 0, 1)] * 4)
    m.SetNormalsInterpolation("vertex")
    pv = UsdGeom.PrimvarsAPI(m).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.varying)
    pv.Set([Gf.Vec2f(0, 0), Gf.Vec2f(1, 0), Gf.Vec2f(1, 1), Gf.Vec2f(0, 1)])
    m.CreateSubdivisionSchemeAttr("none")
    U.set_xform(m.GetPrim(), center)
    mat = UsdShade.Material.Define(stage, path + "_mat")
    sh = UsdShade.Shader.Define(stage, path + "_mat/Shader")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.85)
    tx = UsdShade.Shader.Define(stage, path + "_mat/Tex")
    tx.CreateIdAttr("UsdUVTexture")
    tx.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(tex_path)
    tx.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    rd = UsdShade.Shader.Define(stage, path + "_mat/st")
    rd.CreateIdAttr("UsdPrimvarReader_float2")
    rd.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    tx.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(rd.ConnectableAPI(), "result")
    tx.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tx.ConnectableAPI(), "rgb")
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    U.bind(m.GetPrim(), mat)
    return m.GetPrim()


def build_station(stage, root, p: Params, pos=(0, 0, 0), pipe_height=0.55, pipe_length=4.0,
                  tex_dir=None, with_markers=True, supports=True, mats=None):
    g, v = p.gripper, p.valve
    R = g.pipe_radius
    U.xform(stage, root, pos)
    steel = U.physics_material(stage, f"{root}/PhysMat/steel", 0.7, 0.6)
    M = dict(
        pipe=U.preview_material(stage, f"{root}/Looks/pipe", (0.16, 0.30, 0.55), 0.35, 0.45),
        valve=U.preview_material(stage, f"{root}/Looks/valve", (0.55, 0.40, 0.18), 0.9, 0.35),  # bronze
        wheel=U.preview_material(stage, f"{root}/Looks/wheel", (0.70, 0.05, 0.04), 0.2, 0.35),
        steel=U.preview_material(stage, f"{root}/Looks/steel", (0.55, 0.56, 0.58), 0.9, 0.35),
        yellow=U.preview_material(stage, f"{root}/Looks/yellow", (0.90, 0.70, 0.05), 0.1, 0.5),
        plate=U.preview_material(stage, f"{root}/Looks/plate", (0.85, 0.85, 0.85), 0.0, 0.7),
    )
    if mats:
        M.update(mats)
    zc = pipe_height
    # ---- pipe (static, exact capsules) split around the valve so visuals can show flanges
    pipe = f"{root}/pipe"
    U.xform(stage, pipe)
    half = pipe_length / 2
    U.capsule(stage, f"{pipe}/col", (-half, 0, zc), (half, 0, zc), R, collide=True, phys_mat=steel, visible=False)
    for side, (a, b) in (("w", (-half, -0.085)), ("e", (0.085, half))):
        U.cylinder(stage, f"{pipe}/vis_{side}", (a, 0, zc), (b, 0, zc), R, mat=M["pipe"])
        for xf in ((b if side == "w" else a),):
            U.cylinder(stage, f"{pipe}/flange_{side}", (xf - 0.012, 0, zc), (xf + 0.012, 0, zc), R + 0.032,
                       mat=M["steel"])
            for k in range(8):
                ang = 2 * math.pi * k / 8
                y, z = (R + 0.022) * math.cos(ang), zc + (R + 0.022) * math.sin(ang)
                U.cylinder(stage, f"{pipe}/bolt_{side}{k}", (xf - 0.022, y, z), (xf + 0.022, y, z), 0.005,
                           mat=M["steel"])
    # ---- valve body (visual)
    vb = f"{root}/valve_body"
    U.xform(stage, vb)
    U.cylinder(stage, f"{vb}/body", (-0.073, 0, zc), (0.073, 0, zc), R + 0.018, mat=M["valve"])
    U.box(stage, f"{vb}/hex", (0, 0, zc + 0.045), (0.07, 0.07, 0.04), mat=M["valve"])
    U.cylinder(stage, f"{vb}/bonnet", (0, 0, zc + 0.06), (0, 0, zc + 0.095), 0.024, mat=M["valve"])
    U.cylinder(stage, f"{vb}/stem", (0, 0, zc + 0.09), (0, 0, zc + v.handwheel_height + 0.012), 0.006,
               mat=M["steel"])
    # ---- handwheel articulation (fixed base + revolute stem)
    va = f"{root}/valve"
    U.xform(stage, va)
    UsdPhysics.ArticulationRootAPI.Apply(stage.GetPrimAtPath(va))
    PhysxSchema.PhysxArticulationAPI.Apply(stage.GetPrimAtPath(va)).CreateSolverPositionIterationCountAttr(16)
    base = f"{va}/base"
    U.rigid_link(stage, base, (0, 0, zc + 0.09), mass=1.0, inertia=(1e-3, 1e-3, 1e-3))
    fj = U.joint(stage, f"{va}/fix", "fixed", None, base, (pos[0], pos[1], pos[2] + zc + 0.09), (0, 0, 0))
    wheel = f"{va}/wheel"
    zh = zc + v.handwheel_height
    U.rigid_link(stage, wheel, (0, 0, zh), mass=0.25, inertia=(2e-4, 2e-4, 4e-4))
    rr, tube = v.handwheel_radius, 0.006
    n = 16
    for k in range(n):
        a0, a1 = 2 * math.pi * k / n, 2 * math.pi * (k + 1) / n
        p0 = (rr * math.cos(a0), rr * math.sin(a0), 0)
        p1 = (rr * math.cos(a1), rr * math.sin(a1), 0)
        U.capsule(stage, f"{wheel}/rim{k}", p0, p1, tube, mat=M["wheel"], collide=True, phys_mat=steel)
    for k in range(4):
        a = math.pi / 4 + k * math.pi / 2
        U.capsule(stage, f"{wheel}/spoke{k}", (0, 0, 0), (rr * math.cos(a), rr * math.sin(a), 0), 0.0045,
                  mat=M["wheel"])
    U.cylinder(stage, f"{wheel}/boss", (0, 0, -0.012), (0, 0, 0.012), 0.012, mat=M["wheel"])
    U.box(stage, f"{wheel}/indicator", (rr * 0.55, 0, 0.008), (0.03, 0.006, 0.004), mat=M["yellow"])
    js = U.joint(stage, f"{va}/stem", "revolute", base, wheel, (0, 0, v.handwheel_height - 0.09), (0, 0, 0), axis="Z")
    # saturated friction: torque = clamp(-D*omega, +-breakaway); D in N m s / deg
    U.drive(js, "revolute", 0.0, 2.0, v.breakaway_torque)
    PhysxSchema.PhysxJointAPI.Apply(js).CreateJointFrictionAttr(0.0)
    # ---- supports
    if supports:
        for xs in (-1.1, 1.1):
            U.box(stage, f"{root}/support_{'w' if xs < 0 else 'e'}", (xs, 0, (zc - R) / 2), (0.08, 0.20, zc - R),
                  mat=M["yellow"], collide=True)
            U.cylinder(stage, f"{root}/clamp_{'w' if xs < 0 else 'e'}", (xs - 0.03, 0, zc), (xs + 0.03, 0, zc),
                       R + 0.006, mat=M["steel"])
    # ---- fiducial plate with AprilTag 36h11 markers on the deck under the valve
    paths = dict(pipe_center_z=zc, valve_root=va, wheel=wheel, markers=[])
    if with_markers:
        mk = p.marker
        tex_dir = tex_dir or os.path.join(os.path.dirname(__file__), "..", "assets", "textures")
        U.box(stage, f"{root}/fiducial_plate", (0, 0, 0.004), (0.70, 0.86, 0.008), mat=M["plate"])
        for (mx, my, mid) in mk.layout:
            tex, scale = aruco_png(tex_dir, mid, mk.dictionary)
            textured_quad(stage, f"{root}/marker_{mid}", (mx, my, 0.0085), mk.size * scale, os.path.abspath(tex))
            paths["markers"].append((mid, (pos[0] + mx, pos[1] + my, pos[2] + 0.0085)))
    return paths
