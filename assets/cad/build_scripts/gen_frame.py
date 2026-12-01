"""Hexacopter airframe visual parts in body frame B (origin at CG, x along pipe, z up), mm."""
import json, math
import os, sys
# Output folder for the SolidCraft batch files: argv[1], $SOLIDCRAFT_BATCH_DIR, or build_scripts/out/
OUT = (sys.argv[1] if len(sys.argv) > 1 else
       os.environ.get("SOLIDCRAFT_BATCH_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")))
os.makedirs(OUT, exist_ok=True)
B = os.path.join(OUT, "")
R = lambda v: round(v, 4)
c = []
def cyl(name, base, d, h, axis="Z", op="new", targets=None, body=None):
    p = {"name": name, "base": [R(v) for v in base], "diameter": d, "height": h, "axis": axis, "operation": op}
    if targets: p["targets"] = targets
    if body: p["body_name"] = body
    return {"command": "solid.cylinder", "params": p}
def box(name, L, W, H, ctr, op="new", targets=None, body=None):
    p = {"name": name, "length": L, "width": W, "height": H, "center": [R(v) for v in ctr], "operation": op}
    if targets: p["targets"] = targets
    if body: p["body_name"] = body
    return {"command": "solid.box", "params": p}
FIN = {"command": "sketch.finish", "params": {}}

RC = 145.0  # hex plate circumradius, vertices toward the arms (30 + 60k deg)
hexp = [[R(RC * math.cos(math.radians(30 + 60 * k))), R(RC * math.sin(math.radians(30 + 60 * k)))] for k in range(6)]
def plate(name, z0, body, op="new", targets=None):
    s = [{"command": "sketch.create", "params": {"plane": "XY", "offset": z0, "name": name + "Sk"}},
         {"command": "sketch.line", "params": {"points": hexp, "closed": True}},
         {"command": "sketch.circle.center", "params": {"center": [0, 0], "radius": 20}}]
    for k in range(6):
        a = math.radians(60 * k)
        s.append({"command": "sketch.circle.center", "params": {"center": [R(78 * math.cos(a)), R(78 * math.sin(a))], "radius": 16}})
    s += [FIN]
    p = {"distance": 2.5, "name": name, "operation": op}
    if body: p["body_name"] = body
    if targets: p["targets"] = targets
    s.append({"command": "solid.extrude", "params": p})
    return s
c += plate("TopPlate", 18.0, "frame_plates")
c += plate("BottomPlate", -20.5, None, op="join", targets=["frame_plates"])
for k in range(6):
    a = math.radians(60 * k)
    c.append(cyl(f"Standoff{k}", [118 * math.cos(a), 118 * math.sin(a), -18.5], 6, 37, op="join", targets=["frame_plates"]))
for i, (x, y) in enumerate([(70, 25), (70, -25), (-70, 25), (-70, -25)]):
    c.append(cyl(f"BattPost{i}", [x, y, 20], 6, 25.5, op="join", targets=["frame_plates"]))
c.append(box("BattTray", 180, 80, 2, [0, 0, 46], op="join", targets=["frame_plates"]))

# one arm along +x, then turned to 30 deg and patterned x6
c += [cyl("ArmTube", [95, 0, 0], 20, 257, axis="X", body="frame_arms"),
      box("ArmClamp", 40, 30, 36, [118, 0, 0], op="join", targets=["frame_arms"]),
      box("MotorMount", 46, 46, 4, [340, 0, 11], op="join", targets=["frame_arms"]),
      cyl("MotorStator", [340, 0, 13], 46, 28, body="frame_motors"),
      cyl("MotorCap", [340, 0, 41], 22, 3, op="join", targets=["frame_motors"]),
      cyl("PropHub", [340, 0, 44], 18, 8, body="frame_props"),
      box("PropBlades", 26, 305, 3, [340, 0, 48.5], op="join", targets=["frame_props"])]
c.append({"command": "solid.move", "params": {"bodies": ["frame_arms", "frame_motors", "frame_props"], "axis": [0, 0, 1], "origin": [0, 0, 0], "angle": "30 deg", "name": "ArmTo30"}})
c.append({"command": "solid.pattern.circular", "params": {"bodies": ["frame_arms", "frame_motors", "frame_props"], "axis": "Z", "count": 6, "name": "ArmPattern"}})
c.append(box("Battery", 170, 70, 50, [0, 0, 72], body="frame_battery"))
# landing tube stubs (y=+-50, z=-70) through the gripper mount holes, and legs
c += [cyl("TubeXpYp", [85, 50, -70], 16, 75, axis="X", body="frame_landing_tubes")]
for nm, base in (("TubeXpYn", [85, -50, -70]), ("TubeXnYp", [-160, 50, -70]), ("TubeXnYn", [-160, -50, -70])):
    c.append(cyl(nm, base, 16, 75, axis="X", op="join", targets=["frame_landing_tubes"]))
c.append(cyl("LegXpYp", [95, 50, -70], 16, 49.5, body="frame_legs"))
for nm, base in (("LegXpYn", [95, -50, -70]), ("LegXnYp", [-95, 50, -70]), ("LegXnYn", [-95, -50, -70])):
    c.append(cyl(nm, base, 16, 49.5, op="join", targets=["frame_legs"]))
json.dump({"commands": c}, open(B + "frame.json", "w"))
print(len(c))
