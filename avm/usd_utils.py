"""Small pxr helpers used by the robot and scene builders (no Isaac Sim runtime needed)."""
from __future__ import annotations

import math
import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, PhysxSchema


def _q_from_two_vectors(a, b) -> Gf.Quatf:
    a = np.asarray(a, float) / np.linalg.norm(a)
    b = np.asarray(b, float) / np.linalg.norm(b)
    c = np.cross(a, b)
    d = float(np.dot(a, b))
    if d < -0.999999:
        axis = np.cross(a, [1, 0, 0])
        if np.linalg.norm(axis) < 1e-6:
            axis = np.cross(a, [0, 1, 0])
        axis /= np.linalg.norm(axis)
        return Gf.Quatf(0.0, Gf.Vec3f(*axis))
    s = math.sqrt((1 + d) * 2)
    return Gf.Quatf(s / 2, Gf.Vec3f(*(c / s)))


def quat_from_matrix(R) -> Gf.Quatf:
    """Quaternion from a 3x3 rotation matrix whose columns are the rotated basis vectors."""
    R = np.asarray(R, float)
    tr = np.trace(R)
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        w, x, y, z = 0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w, x, y, z = (R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w, x, y, z = (R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w, x, y, z = (R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s
    return Gf.Quatf(float(w), Gf.Vec3f(float(x), float(y), float(z)))


def quat_axis_angle(axis, ang) -> Gf.Quatf:
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    s = math.sin(ang / 2)
    return Gf.Quatf(math.cos(ang / 2), Gf.Vec3f(*(axis * s)))


def set_xform(prim, pos=(0, 0, 0), quat: Gf.Quatf | None = None, scale=None):
    xf = UsdGeom.Xformable(prim)
    xf.ClearXformOpOrder()
    xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*map(float, pos)))
    xf.AddOrientOp(UsdGeom.XformOp.PrecisionFloat).Set(quat if quat is not None else Gf.Quatf(1, 0, 0, 0))
    if scale is not None:
        xf.AddScaleOp(UsdGeom.XformOp.PrecisionFloat).Set(Gf.Vec3f(*map(float, scale)))


def xform(stage, path, pos=(0, 0, 0), quat=None, scale=None):
    p = UsdGeom.Xform.Define(stage, path).GetPrim()
    set_xform(p, pos, quat, scale)
    return p


_MATERIALS: dict = {}


def preview_material(stage, path, color, metallic=0.0, roughness=0.5, opacity=1.0, emissive=None):
    key = (stage.GetRootLayer().identifier, path)
    if key in _MATERIALS and stage.GetPrimAtPath(path):
        return _MATERIALS[key]
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, path + "/Shader")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    if opacity < 1.0:
        sh.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(opacity)
    if emissive is not None:
        sh.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*emissive))
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    _MATERIALS[key] = mat
    return mat


def bind(prim, mat):
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat, UsdShade.Tokens.strongerThanDescendants)


def physics_material(stage, path, static_f, dynamic_f, restitution=0.0):
    UsdShade.Material.Define(stage, path)
    pm = UsdPhysics.MaterialAPI.Apply(stage.GetPrimAtPath(path))
    pm.CreateStaticFrictionAttr(static_f)
    pm.CreateDynamicFrictionAttr(dynamic_f)
    pm.CreateRestitutionAttr(restitution)
    px = PhysxSchema.PhysxMaterialAPI.Apply(stage.GetPrimAtPath(path))
    px.CreateFrictionCombineModeAttr("max")
    return UsdShade.Material(stage.GetPrimAtPath(path))


def make_collider(prim, phys_mat=None, contact_offset=0.003):
    UsdPhysics.CollisionAPI.Apply(prim)
    pc = PhysxSchema.PhysxCollisionAPI.Apply(prim)
    pc.CreateContactOffsetAttr(contact_offset)
    pc.CreateRestOffsetAttr(0.0)
    if phys_mat is not None:
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(phys_mat, UsdShade.Tokens.weakerThanDescendants, "physics")


def capsule(stage, path, p0, p1, r, mat=None, collide=False, phys_mat=None, visible=True):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    L = float(np.linalg.norm(p1 - p0))
    g = UsdGeom.Capsule.Define(stage, path)
    g.CreateRadiusAttr(r)
    g.CreateHeightAttr(max(L, 1e-4))
    g.CreateAxisAttr("Z")
    q = _q_from_two_vectors([0, 0, 1], p1 - p0) if L > 1e-9 else Gf.Quatf(1, 0, 0, 0)
    set_xform(g.GetPrim(), (p0 + p1) / 2, q)
    if mat is not None:
        bind(g.GetPrim(), mat)
    if collide:
        make_collider(g.GetPrim(), phys_mat)
    if not visible:
        UsdGeom.Imageable(g).MakeInvisible()
    return g.GetPrim()


def cylinder(stage, path, p0, p1, r, mat=None, collide=False, phys_mat=None, visible=True):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    L = float(np.linalg.norm(p1 - p0))
    g = UsdGeom.Cylinder.Define(stage, path)
    g.CreateRadiusAttr(r)
    g.CreateHeightAttr(L)
    g.CreateAxisAttr("Z")
    set_xform(g.GetPrim(), (p0 + p1) / 2, _q_from_two_vectors([0, 0, 1], p1 - p0))
    if mat is not None:
        bind(g.GetPrim(), mat)
    if collide:
        make_collider(g.GetPrim(), phys_mat)
    if not visible:
        UsdGeom.Imageable(g).MakeInvisible()
    return g.GetPrim()


def box(stage, path, center, size, quat=None, mat=None, collide=False, phys_mat=None, visible=True):
    g = UsdGeom.Cube.Define(stage, path)
    g.CreateSizeAttr(1.0)
    set_xform(g.GetPrim(), center, quat, size)
    if mat is not None:
        bind(g.GetPrim(), mat)
    if collide:
        make_collider(g.GetPrim(), phys_mat)
    if not visible:
        UsdGeom.Imageable(g).MakeInvisible()
    return g.GetPrim()


def sphere(stage, path, center, r, mat=None, collide=False):
    g = UsdGeom.Sphere.Define(stage, path)
    g.CreateRadiusAttr(r)
    set_xform(g.GetPrim(), center)
    if mat is not None:
        bind(g.GetPrim(), mat)
    if collide:
        make_collider(g.GetPrim())
    return g.GetPrim()


def bar(stage, path, p0, p1, width, thick, normal=(1, 0, 0), mat=None):
    """Flat rectangular bar between two points (visual), thickness along `normal`."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    L = np.linalg.norm(d)
    ez = d / L
    ex = np.asarray(normal, float)
    ex = ex - ez * np.dot(ex, ez)
    ex /= np.linalg.norm(ex)
    ey = np.cross(ez, ex)
    R = np.stack([ex, ey, ez], axis=1)
    return box(stage, path, (p0 + p1) / 2, (thick, width, L + width * 0.5), quat_from_matrix(R), mat)


def mesh_extrude(stage, path, poly2d, thickness, plane="yz", offset=0.0, mat=None):
    """Extrude a simple (possibly concave) 2D polygon into a prism mesh (visual only).

    poly2d is a list of (u, v) in the plane given by `plane`; extrusion along the remaining axis.
    Faces: two caps (fan triangulated using ear clipping) + side quads.
    """
    pts = [tuple(map(float, p)) for p in poly2d]
    n = len(pts)
    tris = _earclip(pts)
    def to3(u, v, w):
        if plane == "yz":
            return Gf.Vec3f(w, u, v)
        if plane == "xz":
            return Gf.Vec3f(u, w, v)
        return Gf.Vec3f(u, v, w)
    h = thickness / 2
    verts = [to3(u, v, offset - h) for u, v in pts] + [to3(u, v, offset + h) for u, v in pts]
    counts, idx = [], []
    for a, b, c in tris:
        counts.append(3); idx += [a, c, b]
        counts.append(3); idx += [a + n, b + n, c + n]
    for i in range(n):
        j = (i + 1) % n
        counts.append(4); idx += [i, j, j + n, i + n]
    m = UsdGeom.Mesh.Define(stage, path)
    m.CreatePointsAttr(verts)
    m.CreateFaceVertexCountsAttr(counts)
    m.CreateFaceVertexIndicesAttr(idx)
    m.CreateSubdivisionSchemeAttr("none")
    m.CreateDoubleSidedAttr(True)
    if mat is not None:
        bind(m.GetPrim(), mat)
    return m.GetPrim()


def _earclip(pts):
    def area(poly):
        return 0.5 * sum(poly[i][0] * poly[(i + 1) % len(poly)][1] - poly[(i + 1) % len(poly)][0] * poly[i][1]
                         for i in range(len(poly)))
    idx = list(range(len(pts)))
    if area(pts) < 0:
        idx.reverse()
    tris = []
    def inside(p, a, b, c):
        def s(p1, p2, p3):
            return (p1[0] - p3[0]) * (p2[1] - p3[1]) - (p2[0] - p3[0]) * (p1[1] - p3[1])
        d1, d2, d3 = s(p, a, b), s(p, b, c), s(p, c, a)
        return not ((d1 < 0 or d2 < 0 or d3 < 0) and (d1 > 0 or d2 > 0 or d3 > 0))
    guard = 0
    while len(idx) > 3 and guard < 10000:
        guard += 1
        for k in range(len(idx)):
            i0, i1, i2 = idx[k - 1], idx[k], idx[(k + 1) % len(idx)]
            a, b, c = pts[i0], pts[i1], pts[i2]
            cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
            if cross <= 0:
                continue
            if any(inside(pts[j], a, b, c) for j in idx if j not in (i0, i1, i2)):
                continue
            tris.append((i0, i1, i2))
            idx.pop(k)
            break
        else:
            break
    if len(idx) == 3:
        tris.append(tuple(idx))
    return tris


def rigid_link(stage, path, pos, quat=None, mass=0.1, inertia=(1e-4, 1e-4, 1e-4), com=(0, 0, 0)):
    p = xform(stage, path, pos, quat)
    UsdPhysics.RigidBodyAPI.Apply(p)
    m = UsdPhysics.MassAPI.Apply(p)
    m.CreateMassAttr(mass)
    m.CreateDiagonalInertiaAttr(Gf.Vec3f(*inertia))
    m.CreateCenterOfMassAttr(Gf.Vec3f(*com))
    return p


def joint(stage, path, kind, body0, body1, pos0, pos1, axis="Z", rot0=None, rot1=None,
          lower=None, upper=None):
    if kind == "revolute":
        j = UsdPhysics.RevoluteJoint.Define(stage, path)
        j.CreateAxisAttr(axis)
    elif kind == "prismatic":
        j = UsdPhysics.PrismaticJoint.Define(stage, path)
        j.CreateAxisAttr(axis)
    else:
        j = UsdPhysics.FixedJoint.Define(stage, path)
    if body0:
        j.CreateBody0Rel().SetTargets([body0])
    if body1:
        j.CreateBody1Rel().SetTargets([body1])
    j.CreateLocalPos0Attr(Gf.Vec3f(*map(float, pos0)))
    j.CreateLocalPos1Attr(Gf.Vec3f(*map(float, pos1)))
    j.CreateLocalRot0Attr(rot0 if rot0 is not None else Gf.Quatf(1, 0, 0, 0))
    j.CreateLocalRot1Attr(rot1 if rot1 is not None else Gf.Quatf(1, 0, 0, 0))
    if lower is not None and kind != "fixed":
        j.CreateLowerLimitAttr(lower)
        j.CreateUpperLimitAttr(upper)
    return j.GetPrim()


def drive(joint_prim, kind, stiffness, damping, max_force, target=0.0, target_vel=0.0):
    name = "angular" if kind == "revolute" else "linear"
    d = UsdPhysics.DriveAPI.Apply(joint_prim, name)
    d.CreateTypeAttr("force")
    d.CreateStiffnessAttr(stiffness)
    d.CreateDampingAttr(damping)
    d.CreateMaxForceAttr(max_force)
    d.CreateTargetPositionAttr(target)
    d.CreateTargetVelocityAttr(target_vel)
    return d


def mimic(joint_prim, own_axis, ref_joint_prim, ref_axis, gearing, offset):
    """PhysX mimic constraint:  q_own + gearing * q_ref + offset = 0  (units: rad or m)."""
    api = PhysxSchema.PhysxMimicJointAPI.Apply(joint_prim, own_axis)
    api.CreateReferenceJointRel().SetTargets([ref_joint_prim.GetPath()])
    api.CreateReferenceJointAxisAttr(ref_axis)
    api.CreateGearingAttr(gearing)
    api.CreateOffsetAttr(offset)
    return api


def joint_state(joint_prim, kind, position, velocity=0.0):
    """Initial joint state (degrees for revolute joints, metres for prismatic)."""
    name = "angular" if kind == "revolute" else "linear"
    js = PhysxSchema.JointStateAPI.Apply(joint_prim, name)
    js.CreatePositionAttr(position)
    js.CreateVelocityAttr(velocity)
    return js
