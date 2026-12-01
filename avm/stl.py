"""Minimal binary/ASCII STL reader -> UsdGeom.Mesh (visual only), with the frame conventions of assets/cad."""
from __future__ import annotations

import struct
import numpy as np
from pxr import Gf, UsdGeom, Vt

from . import gripper_geom as GG
from . import usd_utils as U

MM = 1e-3


def read_stl(path):
    with open(path, "rb") as f:
        data = f.read()
    if data[:5] == b"solid" and b"facet" in data[:400]:
        v = [list(map(float, ln.split()[1:4])) for ln in data.decode(errors="ignore").splitlines()
             if ln.strip().startswith("vertex")]
        return np.asarray(v, np.float32).reshape(-1, 3, 3)
    n = struct.unpack("<I", data[80:84])[0]
    arr = np.frombuffer(data, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]),
                        count=n, offset=84)
    return arr["v"].copy()


def stl_to_usd_mesh(stage, path, file, scale=MM, mat=None, xform=None):
    tri = read_stl(file).reshape(-1, 3).astype(np.float64) * scale
    # frame conventions (see assets/cad/README.md): CAD parts are in clamp frame C at the gripped pose
    if xform is not None:
        kind = xform[0]
        if kind == "gripped_to_slider":
            tri -= np.array([0, 0, GG.S_GRIP * MM])
        elif kind == "gripped_to_arm":
            tri -= np.array([0, xform[1] * GG.PIVOT_Y * MM, 0])
        elif kind in ("clamp", "offset"):
            tri += np.asarray(xform[1], float)
    # weld duplicate vertices for smooth-ish shading and smaller files
    q = np.round(tri / 1e-6).astype(np.int64)
    _, idx, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    pts = tri[idx]
    m = UsdGeom.Mesh.Define(stage, path)
    m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pts.astype(np.float32)))
    m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(inv) // 3, 3, np.int32)))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(inv.reshape(-1).astype(np.int32)))
    m.CreateSubdivisionSchemeAttr("none")
    U.set_xform(m.GetPrim())
    if mat is not None:
        U.bind(m.GetPrim(), mat)
    return m.GetPrim()
