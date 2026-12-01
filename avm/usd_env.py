"""Procedural outdoor process-plant environment for the valve-intervention scenario.

Everything is built from primitives with OmniPBR materials and procedurally generated textures
(avm/textures.py), lit by a physical sun + the HDRI sky shipped with Isaac Sim assets, so the scene is
fully reproducible without proprietary downloads. Layout (metres, z up):
  target valve station at the origin (pipeline along x), home pipe-stand at (-5, 1.5),
  pipe rack along y = +6, storage tanks to the south-east, control shed to the south-west.
"""
from __future__ import annotations

import math
import os
import numpy as np
from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade, UsdPhysics

from .params import Params
from . import usd_utils as U
from . import textures as TX

TARGET = np.array([0.0, 0.0, 0.0])
HOME = np.array([-5.0, 1.5, 0.0])
# HDRI sky from the Isaac Sim assets pack; override with AVM_HDRI=/path/to/sky.hdr (plain sky if missing)
HDRI = os.path.expanduser(os.environ.get(
    "AVM_HDRI", "~/isaac_sim_assets/Assets/Isaac/6.0/NVIDIA/Assets/Skies/Clear/sunflowers_4k.hdr"))


def omnipbr(stage, path, color=(0.5, 0.5, 0.5), rough=0.5, metal=0.0, tex=None, scale=1.0, rough_tex=None,
            emissive=None):
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, path + "/Shader")
    sh.SetSourceAsset("OmniPBR.mdl", "mdl")
    sh.SetSourceAssetSubIdentifier("OmniPBR", "mdl")
    sh.CreateIdAttr("OmniPBR")
    sh.CreateInput("diffuse_color_constant", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    sh.CreateInput("reflection_roughness_constant", Sdf.ValueTypeNames.Float).Set(rough)
    sh.CreateInput("metallic_constant", Sdf.ValueTypeNames.Float).Set(metal)
    if tex:
        sh.CreateInput("diffuse_texture", Sdf.ValueTypeNames.Asset).Set(tex)
        sh.CreateInput("project_uvw", Sdf.ValueTypeNames.Bool).Set(True)
        sh.CreateInput("world_or_object", Sdf.ValueTypeNames.Bool).Set(True)
        sh.CreateInput("texture_scale", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(scale, scale))
    if rough_tex:
        sh.CreateInput("reflectionroughness_texture", Sdf.ValueTypeNames.Asset).Set(rough_tex)
        sh.CreateInput("reflection_roughness_texture_influence", Sdf.ValueTypeNames.Float).Set(1.0)
    if emissive:
        sh.CreateInput("enable_emission", Sdf.ValueTypeNames.Bool).Set(True)
        sh.CreateInput("emissive_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*emissive))
        sh.CreateInput("emissive_intensity", Sdf.ValueTypeNames.Float).Set(800.0)
    mat.CreateSurfaceOutput("mdl").ConnectToSource(sh.ConnectableAPI(), "out")
    return mat


def _ibeam(stage, path, p0, p1, h=0.20, w=0.12, mat=None):
    """I-beam between two points (web + two flanges), visual only."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    up = np.array([0, 0, 1.0]) if abs(d[2]) < 0.9 * np.linalg.norm(d) else np.array([1.0, 0, 0])
    side = np.cross(d / np.linalg.norm(d), up)
    side /= np.linalg.norm(side)
    nrm = np.cross(side, d / np.linalg.norm(d))
    U.xform(stage, path)
    U.bar(stage, f"{path}/web", p0, p1, h, 0.008, normal=side, mat=mat)
    U.bar(stage, f"{path}/fl0", p0 + nrm * h / 2, p1 + nrm * h / 2, w, 0.012, normal=nrm, mat=mat)
    U.bar(stage, f"{path}/fl1", p0 - nrm * h / 2, p1 - nrm * h / 2, w, 0.012, normal=nrm, mat=mat)


def _quad(stage, path, center, w, h, tex, normal_axis="y", flip=False):
    m = UsdGeom.Mesh.Define(stage, path)
    a, b = w / 2, h / 2
    if normal_axis == "y":
        pts = [(-a, 0, -b), (a, 0, -b), (a, 0, b), (-a, 0, b)]
    else:
        pts = [(0, -a, -b), (0, a, -b), (0, a, b), (0, -a, b)]
    if flip:
        pts = [(-x, -y, z) for x, y, z in pts]
    m.CreatePointsAttr([Gf.Vec3f(*p) for p in pts])
    m.CreateFaceVertexCountsAttr([4])
    m.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    m.CreateDoubleSidedAttr(True)
    pv = UsdGeom.PrimvarsAPI(m).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.varying)
    pv.Set([Gf.Vec2f(0, 0), Gf.Vec2f(1, 0), Gf.Vec2f(1, 1), Gf.Vec2f(0, 1)])
    U.set_xform(m.GetPrim(), center)
    mat = UsdShade.Material.Define(stage, path + "_mat")
    sh = UsdShade.Shader.Define(stage, path + "_mat/Shader")
    sh.SetSourceAsset("OmniPBR.mdl", "mdl")
    sh.SetSourceAssetSubIdentifier("OmniPBR", "mdl")
    sh.CreateInput("diffuse_texture", Sdf.ValueTypeNames.Asset).Set(tex)
    sh.CreateInput("reflection_roughness_constant", Sdf.ValueTypeNames.Float).Set(0.6)
    mat.CreateSurfaceOutput("mdl").ConnectToSource(sh.ConnectableAPI(), "out")
    U.bind(m.GetPrim(), mat)
    return m.GetPrim()


def build_industrial(stage, p: Params):
    T = TX.all_textures()
    E = "/World/env"
    U.xform(stage, E)
    L = f"{E}/Looks"
    M = dict(
        concrete=omnipbr(stage, f"{L}/concrete", (0.8, 0.8, 0.8), 0.8, 0.0, T["concrete"], 0.12, T["concrete_rough"]),
        asphalt=omnipbr(stage, f"{L}/asphalt", (1, 1, 1), 0.9, 0.0, T["asphalt"], 0.25),
        galv=omnipbr(stage, f"{L}/galv", (1, 1, 1), 0.35, 0.85, T["galvanized"], 1.0),
        yellow=omnipbr(stage, f"{L}/yellow", (1, 1, 1), 0.45, 0.1, T["pipe_yellow"], 0.6),
        green=omnipbr(stage, f"{L}/green", (1, 1, 1), 0.45, 0.1, T["pipe_green"], 0.6),
        grey=omnipbr(stage, f"{L}/grey", (1, 1, 1), 0.45, 0.2, T["pipe_grey"], 0.6),
        blue=omnipbr(stage, f"{L}/blue", (1, 1, 1), 0.45, 0.1, T["pipe_blue"], 0.6),
        tank=omnipbr(stage, f"{L}/tank", (1, 1, 1), 0.5, 0.05, T["tank_white"], 0.15),
        red=omnipbr(stage, f"{L}/red", (1, 1, 1), 0.45, 0.2, T["steel_red"], 0.6),
        grating=omnipbr(stage, f"{L}/grating", (1, 1, 1), 0.5, 0.6, T["grating"], 2.0),
        hazard=omnipbr(stage, f"{L}/hazard", (1, 1, 1), 0.5, 0.0, T["hazard"], 2.0),
        dark=omnipbr(stage, f"{L}/dark", (0.05, 0.05, 0.055), 0.6, 0.3),
        glass=omnipbr(stage, f"{L}/glass", (0.15, 0.2, 0.25), 0.05, 0.6),
        lamp=omnipbr(stage, f"{L}/lamp", (1, 0.6, 0.1), 0.3, 0.0, emissive=(1.0, 0.55, 0.1)),
    )
    # ------------------------------------------------------------------ lighting
    dome = UsdLux.DomeLight.Define(stage, "/World/sky")
    dome.CreateIntensityAttr(750.0)
    if os.path.exists(HDRI):
        dome.CreateTextureFileAttr(HDRI)
        dome.CreateTextureFormatAttr("latlong")
    U.set_xform(dome.GetPrim(), (0, 0, 0), U.quat_axis_angle((0, 0, 1), math.radians(-40)))
    sun = UsdLux.DistantLight.Define(stage, "/World/sun")
    sun.CreateIntensityAttr(2100.0)
    sun.CreateAngleAttr(0.8)
    sun.CreateColorAttr(Gf.Vec3f(1.0, 0.96, 0.9))
    q = U.quat_axis_angle((0, 0, 1), math.radians(35)) * U.quat_axis_angle((0, 1, 0), math.radians(-48))
    U.set_xform(sun.GetPrim(), (0, 0, 0), q)
    # ------------------------------------------------------------------ ground
    U.box(stage, f"{E}/pad", (0, 0, -0.05), (40, 30, 0.1), mat=M["concrete"], collide=True)
    U.box(stage, f"{E}/road", (0, -21, -0.06), (80, 12, 0.1), mat=M["asphalt"])
    U.box(stage, f"{E}/yard", (0, 0, -0.08), (200, 200, 0.1), mat=M["asphalt"], collide=True)
    # painted walkway lines
    paint = U.preview_material(stage, f"{L}/linepaint", (0.9, 0.75, 0.1), 0.0, 0.6)
    for y in (-2.2, 2.2):
        U.box(stage, f"{E}/walkline{'n' if y > 0 else 's'}", (0, y, 0.001), (16, 0.08, 0.002), mat=paint)
    # ------------------------------------------------------------------ pipeline through the valve station
    zc, R = 0.55, p.gripper.pipe_radius
    pl = f"{E}/pipeline"
    U.xform(stage, pl)
    for name, (a, b) in dict(w=(-8.0, -2.0), e=(2.0, 8.0)).items():
        U.cylinder(stage, f"{pl}/run_{name}", (a, 0, zc), (b, 0, zc), R, mat=M["blue"])
    for xs in (-7.5, -5.0, -3.0, -1.1, 1.1, 3.0, 5.0, 7.5):
        _pipe_support(stage, f"{pl}/sup{int(xs*10):+d}".replace("+", "p").replace("-", "m"), xs, zc, R, M)
    # elbows into the ground at both ends
    for name, x0, sgn in (("w", -8.0, -1), ("e", 8.0, 1)):
        for k in range(6):
            a0, a1 = math.radians(15 * k), math.radians(15 * (k + 1))
            r = 0.25
            p0 = (x0 + sgn * r * math.sin(a0), 0, zc - r + r * math.cos(a0))
            p1 = (x0 + sgn * r * math.sin(a1), 0, zc - r + r * math.cos(a1))
            U.cylinder(stage, f"{pl}/elbow_{name}{k}", p0, p1, R, mat=M["blue"])
        U.cylinder(stage, f"{pl}/riser_{name}", (x0 + sgn * 0.25, 0, zc - 0.25), (x0 + sgn * 0.25, 0, -0.05), R,
                   mat=M["blue"])
    # branch with a second (decoy) valve
    U.cylinder(stage, f"{pl}/branch", (4.0, 0, zc), (4.0, -2.5, zc), 0.035, mat=M["yellow"])
    U.cylinder(stage, f"{pl}/tee", (3.93, 0, zc), (4.07, 0, zc), R + 0.012, mat=M["blue"])
    # ------------------------------------------------------------------ pipe rack (background)
    rack = f"{E}/rack"
    U.xform(stage, rack)
    for i, x in enumerate(np.arange(-9, 10, 3.0)):
        for y in (5.4, 6.8):
            _ibeam(stage, f"{rack}/col{i}_{int(y*10)}", (x, y, 0), (x, y, 4.6), mat=M["red"])
        _ibeam(stage, f"{rack}/tie{i}a", (x, 5.4, 3.0), (x, 6.8, 3.0), mat=M["red"])
        _ibeam(stage, f"{rack}/tie{i}b", (x, 5.4, 4.5), (x, 6.8, 4.5), mat=M["red"])
    for y in (5.4, 6.8):
        for zz in (3.0, 4.5):
            _ibeam(stage, f"{rack}/long_{int(y*10)}_{int(zz*10)}", (-9.2, y, zz), (9.2, y, zz), mat=M["red"])
    pipes = [(5.6, 3.22, 0.11, "green"), (5.95, 3.20, 0.09, "grey"), (6.3, 3.24, 0.13, "yellow"),
             (6.6, 3.18, 0.07, "blue"), (5.7, 4.70, 0.08, "grey"), (6.1, 4.72, 0.10, "green"), (6.55, 4.66, 0.05, "red")]
    for k, (y, z, r, c) in enumerate(pipes):
        U.cylinder(stage, f"{rack}/pipe{k}", (-10, y, z), (10, y, z), r, mat=M[c])
    U.box(stage, f"{rack}/cabletray", (0, 6.1, 4.95), (20, 0.5, 0.08), mat=M["galv"])
    # ------------------------------------------------------------------ storage tanks
    for k, (x, y, r, h) in enumerate(((10.5, -6.5, 2.6, 7.5), (15.5, -4.0, 2.2, 6.5))):
        t = f"{E}/tank{k}"
        U.xform(stage, t)
        U.cylinder(stage, f"{t}/shell", (x, y, 0), (x, y, h), r, mat=M["tank"])
        U.sphere(stage, f"{t}/roof", (x, y, h - r * 0.75), r * 1.03, mat=M["tank"])
        UsdGeom.Xformable(stage.GetPrimAtPath(f"{t}/roof")).AddScaleOp().Set(Gf.Vec3f(1, 1, 0.42))
        for j in range(8):  # stiffener rings
            U.cylinder(stage, f"{t}/ring{j}", (x, y, 0.8 + j * 0.85), (x, y, 0.86 + j * 0.85), r + 0.03, mat=M["grey"])
        # caged ladder
        lx, ly = x - r - 0.05, y
        for side in (-0.22, 0.22):
            U.cylinder(stage, f"{t}/rail{'a' if side < 0 else 'b'}", (lx, ly + side, 0), (lx, ly + side, h + 0.6),
                       0.02, mat=M["yellow"])
        for j in range(int(h / 0.3)):
            U.cylinder(stage, f"{t}/rung{j}", (lx, ly - 0.22, 0.3 + 0.3 * j), (lx, ly + 0.22, 0.3 + 0.3 * j), 0.012,
                       mat=M["yellow"])
        U.cylinder(stage, f"{t}/bund", (x, y, 0), (x, y, 0.4), r + 1.2, mat=M["concrete"])
    # ------------------------------------------------------------------ control shed
    sh = f"{E}/shed"
    U.box(stage, f"{sh}/walls", (-12, -8, 1.5), (6, 4, 3), mat=M["grey"])
    U.box(stage, f"{sh}/roof", (-12, -8, 3.08), (6.4, 4.4, 0.16), mat=M["dark"])
    U.box(stage, f"{sh}/door", (-10.2, -5.99, 1.05), (1.0, 0.04, 2.1), mat=M["dark"])
    U.box(stage, f"{sh}/window", (-13.2, -5.99, 1.7), (1.6, 0.04, 0.9), mat=M["glass"])
    U.sphere(stage, f"{sh}/beacon", (-9.3, -6.0, 3.3), 0.09, mat=M["lamp"])
    # ------------------------------------------------------------------ signage, barriers, platform
    _quad(stage, f"{E}/sign_danger", (-1.6, -2.6, 1.25), 0.9, 0.63, T["sign_danger"], "y")
    U.cylinder(stage, f"{E}/signpost", (-1.6, -2.62, 0), (-1.6, -2.62, 1.0), 0.03, mat=M["galv"])
    _quad(stage, f"{E}/sign_valve", (0.95, -0.75, 0.95), 0.36, 0.25, T["sign_valve"], "y")
    U.cylinder(stage, f"{E}/tagpost", (0.95, -0.77, 0), (0.95, -0.77, 0.82), 0.015, mat=M["galv"])
    for k, x in enumerate(np.arange(-3.0, 3.01, 1.5)):
        for y in (-2.0, 2.0):
            U.cylinder(stage, f"{E}/bollard{k}_{'n' if y > 0 else 's'}", (x, y, 0), (x, y, 0.9), 0.05, mat=M["hazard"])
    U.box(stage, f"{E}/catwalk", (0, 3.6, 1.8), (10, 1.2, 0.05), mat=M["grating"])
    for x in (-5, 0, 5):
        for y in (3.05, 4.15):
            U.cylinder(stage, f"{E}/cw_leg{x+5}_{int(y*10)}", (x, y, 0), (x, y, 1.8), 0.04, mat=M["yellow"])
    for y in (3.05, 4.15):
        U.cylinder(stage, f"{E}/cw_rail{int(y*10)}", (-5, y, 2.85), (5, y, 2.85), 0.025, mat=M["yellow"])
        U.cylinder(stage, f"{E}/cw_mid{int(y*10)}", (-5, y, 2.35), (5, y, 2.35), 0.02, mat=M["yellow"])
    # ------------------------------------------------------------------ perimeter fence
    for k, (a, b) in enumerate((((-20, -15), (20, -15)), ((20, -15), (20, 15)), ((20, 15), (-20, 15)),
                                ((-20, 15), (-20, -15)))):
        a, b = np.array(a, float), np.array(b, float)
        n = int(np.linalg.norm(b - a) / 2.5)
        for j in range(n + 1):
            q = a + (b - a) * j / n
            U.cylinder(stage, f"{E}/fence{k}_{j}", (q[0], q[1], 0), (q[0], q[1], 2.2), 0.03, mat=M["galv"])
        U.cylinder(stage, f"{E}/fencetop{k}", (a[0], a[1], 2.2), (b[0], b[1], 2.2), 0.025, mat=M["galv"])
    return dict(target=TARGET, home=HOME, materials=M)


def _pipe_support(stage, path, x, zc, R, M):
    U.xform(stage, path)
    U.box(stage, f"{path}/plinth", (x, 0, 0.08), (0.45, 0.45, 0.16), mat=M["concrete"])
    _ibeam(stage, f"{path}/post", (x, 0, 0.16), (x, 0, zc - R - 0.11), h=0.12, w=0.10, mat=M["yellow"])
    U.box(stage, f"{path}/saddle", (x, 0, zc - R - 0.05), (0.10, 0.16, 0.10), mat=M["yellow"])
    U.cylinder(stage, f"{path}/ubolt", (x - 0.02, 0, zc), (x + 0.02, 0, zc), R + 0.008, mat=M["galv"])
