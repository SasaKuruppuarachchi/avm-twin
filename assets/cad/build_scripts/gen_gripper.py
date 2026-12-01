"""Generate SolidCraft batch files for the passive landing gripper (clamp frame C, gripped pose s=63).
Sketches on the YZ plane: sketch x = world Y, sketch y = world Z, normal +X."""
import json, math, os, sys
# Output folder for the SolidCraft batch files: argv[1], $SOLIDCRAFT_BATCH_DIR, or build_scripts/out/
OUT = (sys.argv[1] if len(sys.argv) > 1 else
       os.environ.get("SOLIDCRAFT_BATCH_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")))
os.makedirs(OUT, exist_ok=True)

S = 63.0            # slider stroke, gripped
PIV = 46.0
PIN = (-79.0, 63.0)  # arm_pos slot pin (gripped)
# x layers
BAR_T = 16.0; WING_T = 8.0
ARM_X0, ARM_T = 8.1, 6.0
PL_X0, PL_T = 14.2, 3.0
COL_HX = 14.1
MOUNT_T = 28.0

R = lambda v: round(v, 4)
def P(p): return [R(p[0]), R(p[1])]

def chaikin(pts, it=2, closed=True, keep=()):
    for _ in range(it):
        out = []
        n = len(pts)
        rng = range(n) if closed else range(n - 1)
        for i in rng:
            a, b = pts[i], pts[(i + 1) % n]
            if i in keep:
                out.append(a)
            out.append((0.75 * a[0] + 0.25 * b[0], 0.75 * a[1] + 0.25 * b[1]))
            out.append((0.25 * a[0] + 0.75 * b[0], 0.25 * a[1] + 0.75 * b[1]))
        if not closed:
            out = [pts[0]] + out + [pts[-1]]
        pts = out; keep = ()
    return pts

def arcpts(c, r, a0, a1, n):
    return [(c[0] + r * math.cos(math.radians(a0 + (a1 - a0) * k / n)),
             c[1] + r * math.sin(math.radians(a0 + (a1 - a0) * k / n))) for k in range(n + 1)]

def dedup(pts, tol=0.05):
    out = []
    for p in pts:
        if not out or math.dist(p, out[-1]) > tol:
            out.append(p)
    if math.dist(out[0], out[-1]) <= tol:
        out.pop()
    return out

def sk(name, offset): return {"command": "sketch.create", "params": {"plane": "YZ", "offset": R(offset), "name": name}}
def poly(pts, closed=True): return {"command": "sketch.line", "params": {"points": [P(p) for p in pts], "closed": closed}}
def circ(c, d): return {"command": "sketch.circle.center", "params": {"center": P(c), "radius": R(d / 2)}}
def arc3(a, t, b): return {"command": "sketch.arc.three_point", "params": {"start": P(a), "through": P(t), "end": P(b)}}
def slot(p0, p1, w): return {"command": "sketch.slot.center_to_center", "params": {"p0": P(p0), "p1": P(p1), "width": w}}
FIN = {"command": "sketch.finish", "params": {}}
def ext(name, dist, body=None, op="new", direction="positive", targets=None, sketch=None):
    p = {"distance": dist, "name": name, "operation": op, "direction": direction}
    if body: p["body_name"] = body
    if targets: p["targets"] = targets
    if sketch: p["sketch"] = sketch
    return {"command": "solid.extrude", "params": p}
def cyl(name, base, d, h, axis, op, targets=None, body=None):
    p = {"name": name, "base": [R(v) for v in base], "diameter": d, "height": h, "axis": axis, "operation": op}
    if targets: p["targets"] = targets
    if body: p["body_name"] = body
    return {"command": "solid.cylinder", "params": p}

def mirror_y(pts): return [(-y, z) for (y, z) in pts]

def inset_convex(poly_, d):
    """Inset a convex polygon (CCW or CW) by d: offset each edge inward and intersect neighbours."""
    n = len(poly_)
    area = sum(poly_[i][0] * poly_[(i + 1) % n][1] - poly_[(i + 1) % n][0] * poly_[i][1] for i in range(n)) / 2
    sgn = 1 if area > 0 else -1
    lines = []
    for i in range(n):
        a, b = poly_[i], poly_[(i + 1) % n]
        dx, dy = b[0] - a[0], b[1] - a[1]; L = math.hypot(dx, dy)
        nx, ny = -dy / L * sgn, dx / L * sgn  # inward normal
        lines.append(((a[0] + nx * d, a[1] + ny * d), (dx, dy)))
    out = []
    for i in range(n):
        (p1, d1), (p2, d2) = lines[i - 1], lines[i]
        den = d1[0] * d2[1] - d1[1] * d2[0]
        t = ((p2[0] - p1[0]) * d2[1] - (p2[1] - p1[1]) * d2[0]) / den
        out.append((p1[0] + d1[0] * t, p1[1] + d1[1] * t))
    return out

files = {}

# ---------------------------------------------------------------- arms (gripped pose, digitised from Gripper.jpg)
raw = [(-15, 71.8), (-6, 71.6), (0, 70.2), (4, 67.5), (8.1, 62.6), (14.1, 54.6), (20.2, 47.7), (27.2, 39.6),
       (34.2, 31.7), (39.3, 23.6), (45.3, 15.6), (50.3, 10.6), (53.5, 5.5), (55, 0), (56.5, -5), (58.5, -10.8),
       (63.5, -30.9), (67.5, -50), (71.5, -66), (75.5, -77), (75, -80.5), (71.4, -86), (65.4, -91.2), (59.4, -97.3),
       (51.4, -105.3), (45.4, -111.4), (41.3, -115.4), (38.5, -116.6), (36, -115.3), (35.7, -112.8), (38.3, -110.1),
       (43.3, -104.3), (48.3, -96.3), (53.4, -87.2), (56.4, -80.2), (56.6, -76.2), (55.4, -66), (53.4, -56.9),
       (50.3, -46), (46.8, -33.9), (43.3, -21.8), (39.3, -10.8), (35.5, -4), (32.5, 2), (29, 9), (26.3, 14.4),
       (22.2, 21.9), (17.1, 29.5), (10.2, 37.5), (3, 44.5), (-5, 51.5), (-16, 55)]
DY, DZ = 0.7, -0.3   # drawing pivot (45.3, 0.3) -> spec (46, 0)
body_pts = [(y + DY, z + DZ) for (y, z) in raw]
smooth = chaikin(body_pts, 2, closed=False)
RP = 8.3
end_arc = arcpts(PIN, RP, 270, 90, 1)  # placeholder, real arc drawn exactly
# link straight part from the smoothed end (-16,55)->pin bottom, pin top -> (-15,71.8)
a_bot = (PIN[0], PIN[1] - RP); a_top = (PIN[0], PIN[1] + RP)
arm_open = [a_top] + smooth + [a_bot]
arm_open = dedup(arm_open)
def arm_cmds(side):
    sg = 1 if side > 0 else -1
    pts = arm_open if side > 0 else mirror_y(arm_open)
    pin = (sg * PIN[0], PIN[1]); piv = (sg * PIV, 0.0)
    off = ARM_X0 if side > 0 else -(ARM_X0 + ARM_T)
    nm = "ArmPos" if side > 0 else "ArmNeg"
    body = "grip_arm_pos" if side > 0 else "grip_arm_neg"
    left = (pin[0] - sg * RP, pin[1])
    return [sk(nm + "Sk", off), poly(pts, closed=False),
            arc3(pts[-1], left, pts[0]),
            circ(piv, 5.0), circ(pin, 5.0), FIN, ext(nm, ARM_T, body)]
files["arms"] = arm_cmds(+1) + arm_cmds(-1)

# ---------------------------------------------------------------- jaw pads (rubber, inner face of the jaw tip)
inner = [(57.3, -76.5), (57.1, -80.5), (54.1, -87.5), (49.0, -96.6), (44.0, -104.6), (39.0, -110.4), (36.4, -113.1)]
PAD_T = 6.0
def normals(pl):
    ns = []
    for i in range(len(pl)):
        a = pl[max(i - 1, 0)]; b = pl[min(i + 1, len(pl) - 1)]
        dx, dy = b[0] - a[0], b[1] - a[1]; L = math.hypot(dx, dy)
        n = (dy / L, -dx / L)   # right normal of a downward-going polyline = towards -y (pipe side)
        if n[0] > 0: n = (-n[0], -n[1])
        ns.append(n)
    return ns
ns = normals(inner)
outer_pad = [(p[0] + n[0] * PAD_T, p[1] + n[1] * PAD_T) for p, n in zip(inner, ns)]
pad_poly = inner + outer_pad[::-1]
def pad_cmds(side):
    sg = 1 if side > 0 else -1
    pts = pad_poly if side > 0 else mirror_y(pad_poly)
    off = ARM_X0 if side > 0 else -(ARM_X0 + ARM_T)
    nm = "PadPos" if side > 0 else "PadNeg"
    body = "grip_pad_pos" if side > 0 else "grip_pad_neg"
    return [sk(nm + "Sk", off), poly(pts), FIN, ext(nm, ARM_T, body),
            cyl(nm + "PipeTrim", [-60, 0, -79], 90, 120, "X", "cut", [body])]
files["pads"] = pad_cmds(+1) + pad_cmds(-1)

# ---------------------------------------------------------------- slider (gripped: slider-frame z + S)
HB = 22.5
PIPE_ZC = -79.0
R_SAD = 48.0          # slider saddle arc (rubber pad 3 mm inside it, pad surface R45)
zc = PIPE_ZC
z_sad_edge = zc + math.sqrt(R_SAD**2 - HB**2)
z_top = 46 + S
bar_outline_open = [(HB, z_sad_edge), (HB, z_top), (-HB, z_top), (-HB, z_sad_edge)]
cmds = [sk("SliderBarSk", -BAR_T / 2), poly(bar_outline_open, closed=False),
        arc3((-HB, z_sad_edge), (0, zc + R_SAD), (HB, z_sad_edge))]
# X lattice: cells between rel -80 and +40 (pitch 30), border 3, web 3.5
a = HB - 3.0; p = 30.0; w = 3.5
z0r, ncell = -80.0, 4
cut = []
for k in range(ncell):
    zb = z0r + k * p + S
    cut.append([(-a, zb), (-a, zb + p), (0, zb + p / 2)])        # left triangle
    cut.append([(a, zb), (0, zb + p / 2), (a, zb + p)])          # right triangle
for k in range(1, ncell):
    c = z0r + k * p + S
    cut.append([(0, c - p / 2), (a, c), (0, c + p / 2), (-a, c)])  # diamond at cell boundary
cut.append([(-a, z0r + S), (a, z0r + S), (0, z0r + S + p / 2)])   # bottom end triangle
cut.append([(-a, z0r + ncell * p + S), (0, z0r + ncell * p + S - p / 2), (a, z0r + ncell * p + S)])  # top end
for c_ in cut:
    cmds.append(poly(inset_convex(c_, w / 2)))
cmds += [circ((13, -89 + S), 4.0), circ((-13, -89 + S), 4.0)]
cmds += [FIN, ext("SliderBar", BAR_T, "grip_slider")]
# wing (centre layer), two halves overlapping the bar's solid border
def wing_half(sg):
    top = [(20, 46), (36, 46), (100, 9)]
    bot = [(100, -9), (64, -9), (52, 6), (20, 20)]
    lob_mid = (109, 0)
    T = [(sg * y, z + S) for y, z in top]; B = [(sg * y, z + S) for y, z in bot]
    return T, B, (sg * lob_mid[0], lob_mid[1] + S)
wc = [sk("WingSk", -WING_T / 2)]
for sg in (1, -1):
    T, B, mid = wing_half(sg)
    wc += [poly(T, closed=False), arc3(T[-1], mid, B[0]), poly(B, closed=False), poly([B[-1], T[0]], closed=False)]
    tri = [(-66, 20), (-38, 20), (-38, 38)]
    wc.append(poly([(sg * -y, z + S) for y, z in tri]))
    wc.append(slot((sg * 70, S), (sg * 102, S), 5.5))
wc += [FIN, ext("Wing", WING_T, op="join", targets=["grip_slider"])]
wc += [cyl("Stem16", [0, 0, z_top - 0.5], 16, 150 + S - (z_top - 0.5), "Z", "join", ["grip_slider"])]
files["slider"] = cmds + wc

# ---------------------------------------------------------------- saddle pad (rubber), between R45 and R48 about the pipe axis
R_PAD = 45.0
z45 = zc + math.sqrt(R_PAD**2 - HB**2)
files["saddlepad"] = [sk("SaddlePadSk", -BAR_T / 2),
                      poly([(-HB, z45), (-HB, z_sad_edge)], closed=False),
                      arc3((-HB, z_sad_edge), (0, zc + R_SAD), (HB, z_sad_edge)),
                      poly([(HB, z_sad_edge), (HB, z45)], closed=False),
                      arc3((HB, z45), (0, zc + R_PAD), (-HB, z45)),
                      FIN, ext("SaddlePad", BAR_T, "grip_saddle_pad")]

# ---------------------------------------------------------------- bracket plates (aluminium 3 mm, front + rear)
TOPZ, TOPH, BOTZ, BOTH = 120.0, 30.0, -6.0, 56.0
dx, dz = BOTH - TOPH, BOTZ - TOPZ
L = math.hypot(dx, dz); nrm = (-dz / L, dx / L)   # outward normal (pointing +y)
dist = ((PIV - TOPH) * nrm[0] + (0 - TOPZ) * nrm[1])
r_lobe = -dist
tang = (PIV + nrm[0] * r_lobe, 0 + nrm[1] * r_lobe)
ang0 = math.degrees(math.atan2(tang[1], tang[0] - PIV))
lobe = arcpts((PIV, 0.0), r_lobe, ang0, -105, 10)
bottom_r = lobe + [(36, -6.5)]
bot_arc_pts = arcpts((0, 150), 152.6, -76.2, -103.8, 16)   # concave bottom edge through (0,-2.6)
right = [(TOPH, TOPZ)] + bottom_r
outline = right + bot_arc_pts[1:-1] + mirror_y(bottom_r)[::-1] + [(-TOPH, TOPZ)]
outline = dedup(outline)
plate_cut = []
for dzc in (0, -44):
    plate_cut += [[(-13, 112 + dzc), (13, 112 + dzc), (0, 95 + dzc)],
                  [(-13, 72 + dzc), (0, 89 + dzc), (13, 72 + dzc)],
                  [(-15, 76 + dzc), (-15, 108 + dzc), (-3, 92 + dzc)],
                  [(15, 76 + dzc), (3, 92 + dzc), (15, 108 + dzc)]]
plate_cut += [[(-27, 90), (-27, 22), (-44, 22)], [(27, 90), (44, 22), (27, 22)],
              [(0, 20), (8, 12), (0, 4), (-8, 12)]]
def plate(nm, off):
    c = [sk(nm + "Sk", off), poly(outline)]
    c += [poly(t) for t in plate_cut]
    c += [slot((22.5, 24), (22.5, 98), 3.0), slot((-22.5, 24), (-22.5, 98), 3.0)]
    c += [circ((PIV, 0), 5.0), circ((-PIV, 0), 5.0), circ((12, 116), 3.0), circ((-12, 116), 3.0)]
    c += [FIN, ext(nm, PL_T, "grip_bracket" if nm == "PlateFront" else "grip_bracket_rear")]
    return c
files["bracket"] = plate("PlateFront", PL_X0) + plate("PlateRear", -(PL_X0 + PL_T))

# ---------------------------------------------------------------- collar (white PLA) + 20 mm tube
col = [(-34, 110), (34, 110), (34, 119), (31, 122), (-31, 122), (-34, 119)]
files["collar"] = [sk("CollarSk", -COL_HX), poly(col), FIN, ext("Collar", 2 * COL_HX, "grip_collar"),
                   cyl("CollarBore", [0, 0, 105], 16.6, 20, "Z", "cut", ["grip_collar"]),
                   cyl("CollarSocket", [0, 0, 112], 20, 15, "Z", "cut", ["grip_collar"]),
                   {"command": "sketch.create", "params": {"plane": "XY", "offset": 112, "name": "TubeSk"}},
                   circ((0, 0), 20.0), circ((0, 0), 17.0), FIN, ext("Tube20", 235 - 112, "grip_tube20")]

# ---------------------------------------------------------------- mount (butterfly, white PLA)
mr = [(0, 250), (5, 250.5), (8, 254), (9, 261), (16, 263.5), (26, 266), (36, 270.6), (43, 273.7), (51, 274.3),
      (58, 272), (64, 268), (67, 261.8), (66, 253.5), (63, 248.4), (58, 245.2), (50, 240), (42, 232.8),
      (36, 224.5), (30, 216.2), (24, 210), (18, 205.8), (17, 198.6), (14.6, 195.9), (0, 195.9)]
mr = [(y * 1.04, z) for (y, z) in mr]
mount = mr[:-1] + mirror_y(mr[::-1])[1:-1]
mount = chaikin(dedup(mount), 2, closed=True)
files["mount"] = [sk("MountSk", -MOUNT_T / 2), poly(dedup(mount)), circ((50, 257), 16), circ((-50, 257), 16), FIN,
                  ext("Mount", MOUNT_T, "grip_mount"),
                  cyl("MountSocket", [0, 0, 190], 20, 235 - 190, "Z", "cut", ["grip_mount"])]

# ---------------------------------------------------------------- pins / bolts / spacers
pc = []
for sg in (1, -1):
    pc.append(cyl(f"PivotBolt{'P' if sg>0 else 'N'}", [-(PL_X0 + PL_T), sg * PIV, 0], 5, 2 * (PL_X0 + PL_T), "X",
                  "new", body="grip_pins" if sg > 0 else None))
pins_body = "grip_pins"
files["pins"] = pc
json_out = {}
for k, v in files.items():
    json.dump({"commands": v}, open(os.path.join(OUT, k + ".json"), "w"))
    print(k, len(v), "steps")
print("arm pts", len(arm_open), "mount pts", len(mount), "r_lobe", r_lobe, "tang", tang)
