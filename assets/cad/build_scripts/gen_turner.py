"""Valve-turner end effector (body frame B, mm).  Hub centre (0,0,-75); jaw pivots r=75 at z=-75;
three jaws at THETA = 30,150,270 deg.  Jaw part built in its own frame (origin pivot, x = pivot axis,
y = radial outward, z up), closed pose."""
import json, math
import os, sys
# Output folder for the SolidCraft batch files: argv[1], $SOLIDCRAFT_BATCH_DIR, or build_scripts/out/
OUT = (sys.argv[1] if len(sys.argv) > 1 else
       os.environ.get("SOLIDCRAFT_BATCH_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")))
os.makedirs(OUT, exist_ok=True)
B = os.path.join(OUT, "")
R = lambda v: round(v, 4)
P = lambda p: [R(p[0]), R(p[1])]
TH = [30.0, 150.0, 270.0]
HUB_Z = -75.0; PIV_R = 75.0

def gear_pts(n, m, cx=0.0, cy=0.0, phase=0.0):
    rp = n * m / 2; ra = rp + m; rf = rp - 1.25 * m
    pts = []
    for k in range(n):
        a = phase + 360.0 * k / n; h = 360.0 / n
        for da, r in ((-0.5 * h + 0.06 * h, rf), (-0.17 * h, ra), (0.17 * h, ra), (0.5 * h - 0.06 * h, rf)):
            t = math.radians(a + da); pts.append((cx + r * math.cos(t), cy + r * math.sin(t)))
    return pts

c = []
sk = lambda name, plane, off=None: {"command": "sketch.create", "params": dict({"plane": plane, "name": name}, **({"offset": off} if off is not None else {}))}
FIN = {"command": "sketch.finish", "params": {}}
def ext(name, dist, body=None, op="new", direction="positive", targets=None, start=None):
    p = {"distance": dist, "name": name, "operation": op, "direction": direction}
    if body: p["body_name"] = body
    if targets: p["targets"] = targets
    if start is not None: p["start_offset"] = start
    return {"command": "solid.extrude", "params": p}
def cyl(name, base, d, h, axis, op, targets=None, body=None):
    p = {"name": name, "base": [R(v) for v in base], "diameter": d, "height": h, "axis": axis, "operation": op}
    if targets: p["targets"] = targets
    if body: p["body_name"] = body
    return {"command": "solid.cylinder", "params": p}
def line(pts, closed=True): return {"command": "sketch.line", "params": {"points": [P(q) for q in pts], "closed": closed}}
def arc3(a, t, b): return {"command": "sketch.arc.three_point", "params": {"start": P(a), "through": P(t), "end": P(b)}}
def circ(cn, d): return {"command": "sketch.circle.center", "params": {"center": P(cn), "radius": R(d / 2)}}

# ------------------------------------------------------------ jaw (jaw frame), 12 mm thick along x
d = (-13.2 / 86.02, -85.0 / 86.02); w = 6.0
n_out = (-d[1], d[0]) if -d[1] > 0 else (d[1], -d[0])          # +y-ish
n_in = (-n_out[0], -n_out[1])
o_top = (n_out[0] * w, n_out[1] * w); i_top = (n_in[0] * w, n_in[1] * w)
up = (-d[0] * w, -d[1] * w)
def on_line(p0, z):
    t = (z - p0[1]) / d[1]; return (p0[0] + d[0] * t, z)
o_bot = on_line(o_top, -86.0)
i_lip = on_line(i_top, -86.0)
jaw_open = [o_top, o_bot, (o_bot[0], -95.5), (-26.5, -95.5), (-29.0, -93.0), (-28.0, -87.5), (-25.5, -86.0), i_lip,
            on_line(i_top, -37.0), (-18.0, -35.5), (-19.5, -31.0), (-18.0, -26.5), on_line(i_top, -25.0), i_top]
c += [sk("JawSk", "YZ"), line(jaw_open, closed=False), arc3(i_top, up, o_top), circ((0, 0), 4.0),
      circ((-15.0, -31.0), 3.0), FIN, ext("Jaw", 12, "turner_jaw", direction="symmetric")]
pz0, pz1 = -64.0, -84.5
pa, pb = on_line(i_top, pz0), on_line(i_top, pz1)
pad = [pa, pb, (pb[0] + n_in[0] * 3, pb[1] + n_in[1] * 3), (pa[0] + n_in[0] * 3, pa[1] + n_in[1] * 3)]
c += [sk("JawPadSk", "YZ"), line(pad), FIN, ext("JawPad", 12, "turner_jaw_pad", direction="symmetric")]
pad_surface_r = PIV_R + (on_line(i_top, -80)[0] + n_in[0] * 3)

# ------------------------------------------------------------ hub (B frame): spider, clevis lugs, gear, sleeve
SP0, SP1 = -68.0, -60.0
c += [cyl("HubDisk", [0, 0, SP0], 50, SP1 - SP0, "Z", "new", body="turner_hub")]
for i, th in enumerate(TH):
    t = math.radians(th); e = (78 * math.cos(t), 78 * math.sin(t))
    c += [sk(f"SpiderArm{i}Sk", "XY", SP0), {"command": "sketch.slot.center_to_center", "params": {"p0": [0, 0], "p1": P(e), "width": 18}},
          FIN, ext(f"SpiderArm{i}", SP1 - SP0, op="join", targets=["turner_hub"])]
    u = (math.cos(t), math.sin(t), 0.0)
    plane = {"origin": [0, 0, 0], "x_dir": [R(u[0]), R(u[1]), 0], "y_dir": [0, 0, 1]}
    lug = [(81.5, SP0 + 0.5), (68.5, SP0 + 0.5), (68.5, HUB_Z)]
    for side, so in (("A", 6.5), ("B", -10.0)):
        c += [{"command": "sketch.create", "params": {"plane": plane, "name": f"Lug{i}{side}Sk"}},
              line(lug, closed=False), arc3((68.5, HUB_Z), (75.0, HUB_Z - 6.5), (81.5, HUB_Z)),
              line([(81.5, HUB_Z), (81.5, SP0 + 0.5)], closed=False), circ((75.0, HUB_Z), 4.0), FIN,
              ext(f"Lug{i}{side}", 3.5, op="join", targets=["turner_hub"], start=so)]
GZ0, GZ1 = -60.0, -52.0
c += [sk("HubGearSk", "XY", GZ0), line(gear_pts(36, 3.0)), FIN, ext("HubGear", GZ1 - GZ0, op="join", targets=["turner_hub"]),
      cyl("HubSleeve", [0, 0, -74], 22, 21, "Z", "join", ["turner_hub"]),
      cyl("HubBore", [0, 0, -80], 9, 40, "Z", "cut", ["turner_hub"])]

# ------------------------------------------------------------ rack plunger + links (closed pose)
c += [cyl("Plunger", [0, 0, -101], 8, 101 - 24, "Z", "new", body="turner_rack"),
      cyl("PlungerSpider", [0, 0, -101], 26, 6, "Z", "join", ["turner_rack"])]
for i, th in enumerate(TH):
    t = math.radians(th); u = (math.cos(t), math.sin(t), 0.0)
    plane = {"origin": [0, 0, 0], "x_dir": [R(u[0]), R(u[1]), 0], "y_dir": [0, 0, 1]}
    a = (10.0, -98.0); b = (PIV_R - 15.0, HUB_Z - 31.0)
    c += [{"command": "sketch.create", "params": {"plane": plane, "name": f"Link{i}Sk"}},
          {"command": "sketch.slot.center_to_center", "params": {"p0": P(a), "p1": P(b), "width": 8}},
          circ(b, 3.0), FIN, ext(f"Link{i}", 4, op="join", targets=["turner_rack"], start=6.5)]

# ------------------------------------------------------------ motor unit (fixed to frame)
c += [{"command": "solid.box", "params": {"name": "Housing", "length": 60, "width": 44, "height": 29, "center": [0, 0, -35.5], "body_name": "turner_motor"}},
      {"command": "solid.box", "params": {"name": "MountPlate", "length": 80, "width": 120, "height": 3, "center": [0, 25, -22.5], "operation": "join", "targets": ["turner_motor"]}},
      cyl("HousingBore", [0, 0, -55], 10, 20, "Z", "cut", ["turner_motor"]),
      cyl("RotMotor", [0, 72.5, -51], 28, 27, "Z", "join", ["turner_motor"]),
      cyl("RotShaft", [0, 72.5, -60], 6, 10, "Z", "join", ["turner_motor"]),
      sk("PinionSk", "XY", GZ0), line(gear_pts(8, 3.0, 0.0, 72.5, phase=22.5)), FIN,
      ext("Pinion", GZ1 - GZ0, op="join", targets=["turner_motor"]),
      {"command": "solid.box", "params": {"name": "RackServo", "length": 20, "width": 40, "height": 27, "center": [-40, 0, -35.5], "operation": "join", "targets": ["turner_motor"]}}]

# ------------------------------------------------------------ assembled jaw copies in B (for visuals / STEP)
for i, th in enumerate(TH):
    t = math.radians(th); s_, c_ = math.sin(t), math.cos(t)
    M = [[s_, c_, 0, PIV_R * c_], [-c_, s_, 0, PIV_R * s_], [0, 0, 1, HUB_Z]]
    M = [[R(v) for v in row] for row in M]
    c += [{"command": "solid.move", "params": {"bodies": ["turner_jaw", "turner_jaw_pad"], "matrix": M, "copy": True,
                                                 "name": f"JawCopy{i}", "body_names": [f"turner_jaw_B{i}", f"turner_jaw_pad_B{i}"]}}]
json.dump({"commands": c}, open(B + "turner.json", "w"))
print(len(c), "steps; pad surface radius at z_local -80:", round(pad_surface_r, 2))
