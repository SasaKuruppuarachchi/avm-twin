"""Passive landing-gripper geometry, digitised from the original CAD drawing (Images/Gripper.jpg, 1:1,
checked against the 20 mm CF tube and the saddle curvature on the 90 mm pipe) and the bench photo
(Images/Gripper_real.jpg).

Clamp frame C (millimetres here, metres in `spec()`): origin on the slider axis at the height of the two
arm pivots; y lateral (jaw closing direction), z up, x along the pipe.

Mechanism (crossed-arm, pin-in-slot):
  * mount + 20 mm CF tube + aluminium bracket = one rigid body fixed to the airframe;
  * two arm pivots on the bracket's lower corners at (+-PIVOT_Y, 0);
  * slider (16 mm CF stem + lattice bar + concave saddle + slotted wing piece) translates along z by s
    (s = 0 released, s ~= 63 mm gripped); its wing carries two horizontal slots at height z = s;
  * each arm pivots at (+-PIVOT_Y, 0); its upper end pin (length L1 from the pivot) runs in the slot on the
    OPPOSITE side (arms cross); its lower part is the curved jaw on its own side.
  Constraint:  sin(phi) = s / L1, phi = elevation of the pivot->pin segment. Jaw rotation = phi.
"""
from __future__ import annotations

import json
import math
import os

PIVOT_Y = 46.0          # arm pivots on bracket corners
L1 = 140.0              # pivot -> slot pin
S_GRIP = 63.0           # slider stroke at nominal grip (drawing, gripped view)
S_MAX = 66.0            # mechanical stroke limit (stem bottoms out just past nominal grip, drawing)
SLOT_Y = (70.0, 102.0)  # slot extent |y| on the slider wing
PIN_D = 5.0
SADDLE_BELOW_PIN = 97.0  # saddle apex is 97 mm below the slot-pin line (slider frame)
SADDLE_R = 45.0          # concave saddle radius (fits 90 mm pipe)
SADDLE_CHORD = 46.0
PIPE_R = 45.0
# right-arm jaw centre-line in the GRIPPED pose, relative to its pivot (y, z); left arm is mirrored
JAW_CLOSED = [(0.0, 0.0), (13.0, -45.0), (20.0, -80.0), (-7.0, -116.6)]   # CAD (assets/cad), traced from the drawing
JAW_PAD_INSET = (3.7, 9.8)   # pad centre offset from the tip point; pad touches the pipe at (+-37.7, -103.5) [CAD]
# fixed structure (bracket/mount), clamp frame
BRACKET = dict(top_z=120.0, top_half_w=30.0, bottom_z=-6.0, bottom_half_w=56.0, thickness=3.0)
TUBE20 = dict(z0=120.0, z1=235.0, d=20.0)
STEM16 = dict(d=16.0, length=200.0)          # slider stem above the wing piece
MOUNT = dict(z0=195.0, z1=280.0, half_w=72.0, hole_z=257.0, hole_y=50.0, hole_d=16.0, thickness=30.0)
WING = dict(half_span=104.0, z_bottom=-10.0, z_top=40.0, thickness=8.0)   # slider wing piece (relative to pin line)
SLIDER_BAR = dict(half_w=21.0, thickness=16.0)
ARM_T = 8.0              # arm (PLA) thickness along x
ARM_W = 14.0             # arm web width
CLAMP_SPACING = 242.0    # distance between the two clamps along the pipe (assembly photo)
MOUNT_TO_CG = 70.0       # airframe CG above the mount tube axis (assembly photo estimate)


def arm_angle(s_mm: float) -> float:
    return math.asin(max(-1.0, min(1.0, s_mm / L1)))


def pin_y(s_mm: float) -> float:
    """|y| of the slot pin (on the opposite side of its pivot)."""
    return L1 * math.cos(arm_angle(s_mm)) - PIVOT_Y


def pipe_centre_z_gripped() -> float:
    """Pipe centre in clamp frame when the saddle sits on the pipe at nominal grip."""
    return S_GRIP - SADDLE_BELOW_PIN - PIPE_R


def jaw_points(s_mm: float, side: int = +1):
    """Jaw centre-line in clamp frame for slider position s (side +1: arm pivoted at +y)."""
    d = arm_angle(s_mm) - arm_angle(S_GRIP)      # rotation relative to gripped pose
    # right arm (pivot +y): increasing s (closing) rotates it clockwise when viewed from +x
    c, sn = math.cos(-d), math.sin(-d)
    out = []
    for (y, z) in JAW_CLOSED:
        yr, zr = c * y - sn * z, sn * y + c * z
        out.append((side * (PIVOT_Y + yr), zr))
    return out


def spec(units="m"):
    k = 1e-3 if units == "m" else 1.0
    d = {k_: v for k_, v in globals().items() if k_.isupper()}
    out = {}
    for key, val in d.items():
        if isinstance(val, (int, float)):
            out[key] = val * k if key not in ("S_GRIP",) or True else val
        elif isinstance(val, dict):
            out[key] = {a: b * k for a, b in val.items()}
        elif isinstance(val, (list, tuple)):
            out[key] = [[c * k for c in p] if isinstance(p, (list, tuple)) else p * k for p in val]
    out["units"] = units
    out["pipe_centre_z_gripped"] = pipe_centre_z_gripped() * k
    out["mount_hole_above_pipe"] = (MOUNT["hole_z"] - pipe_centre_z_gripped()) * k
    out["dock_height_cg"] = (MOUNT["hole_z"] + MOUNT_TO_CG - pipe_centre_z_gripped()) * k
    return out


if __name__ == "__main__":
    p = os.path.join(os.path.dirname(__file__), "..", "assets", "cad", "gripper_spec.json")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump(dict(spec_mm=spec("mm"), notes=__doc__), open(p, "w"), indent=1)
    print("pipe centre (gripped) z =", pipe_centre_z_gripped(), "mm; dock height H =",
          spec("mm")["dock_height_cg"], "mm")
    for s in (0, 30, S_GRIP):
        print(f"s={s:5.1f}  phi={math.degrees(arm_angle(s)):5.1f} deg  pin|y|={pin_y(s):5.1f}  jaw tip={jaw_points(s)[-1]}")
