# CAD of the aerial manipulator (passive landing gripper, valve turner, airframe)

Built in SolidCraft from the original 1:1 CAD drawing of the gripper ("the drawing" below; not included),
photos and renders of the hardware gripper, valve turner and full assembly, and the geometry spec
`avm/gripper_geom.py` / `gripper_spec.json`. All STL files are **binary, millimetres**.

## Frames

| Frame | Origin | Axes | Used by |
|---|---|---|---|
| **C** (clamp) | on the slider axis at the arm-pivot height | y = jaw-closing direction, z up, x along the pipe | every `grip_*` file |
| **B** (body) | vehicle CG | x along the pipe, z up | `turner_hub/rack/motor`, `turner_jaws_assembled`, `valve_handwheel_ref`, every `frame_*` file |
| **J** (jaw) | jaw pivot | x = pivot axis, y = radial outward, z up | `turner_jaw.stl`, `turner_jaw_pad.stl` |

* C to B: clamp at +x is `p_B = p_C + (121, 0, -327)`. Clamp at -x is `p_C + (-121, 0, -327)`. This follows from mount hole C (±50, 257) = landing tube B (±50, -70). Pipe centre: C (0, -79) = B z -406.
* J to B for jaw i at θ = 30°, 150°, 270°: `p_B = R p_J + (75 cosθ, 75 sinθ, -75)`, with R = [[sinθ, cosθ, 0], [-cosθ, sinθ, 0], [0, 0, 1]]. The columns of R are J's x (tangent), y (radial) and z axes.

## Passive landing gripper: pose GRIPPED (s = 63 mm), frame C

| File | Part | Moves with | Colour / material |
|---|---|---|---|
| `grip_mount.stl` | Butterfly mount, 28 mm thick (x). Holes Ø16 along x at (y ±50, z 257). Blind Ø20 socket for the tube, z 195.9 to 235. | fixed | white PLA/ABS |
| `grip_tube20.stl` | CF tube Ø20/Ø17, z 112 to 235 | fixed | carbon (black) |
| `grip_collar.stl` | Printed collar that clamps the tube to the plates, z 110 to 122, x ±14.1, Ø20 socket, Ø16.6 bore for the stem. Extra part: the white block in the photo. | fixed | white PLA |
| `grip_bracket.stl` | Two 3 mm lattice trapezoid plates, front x 14.2..17.2 and rear -17.2..-14.2. Top ±30 at z 120, sides through (±56, -6). Corner lobes R8.6 around pivot holes Ø5 at (±46, 0). | fixed | aluminium |
| `grip_slider.stl` | Ø16 stem (z 108.5 to 213) + 16 mm lattice bar (\|y\| ≤ 22.5) with X cut-outs + saddle block (R48 concave) + 8 mm wing (x ±4) with slots \|y\| 70..102 (Ø5.5) at z = 63 | slider, +z by (s - 63) | white PLA (stem: carbon in reality) |
| `grip_saddle_pad.stl` | Rubber saddle, between R48 and R45 about the pipe axis; apex z -34 = pin line - 97 | slider | black rubber |
| `grip_arm_pos.stl` | Arm pivoted at (+46, 0), slot pin at (-79, 63), jaw on +y. x 8.1..14.1. | rotates about x through (46, 0) | pink PLA |
| `grip_arm_neg.stl` | Mirror (180° about z): pivot (-46, 0), pin (+79, 63). x -14.1..-8.1. | rotates about x through (-46, 0) | pink PLA |
| `grip_pad_pos.stl` / `grip_pad_neg.stl` | Rubber pads on the inner face of each jaw tip, trimmed to the Ø90 pipe | with own arm | black rubber |
| `grip_pins.stl` | 2 pivot bolts Ø5 through both plates (heads Ø8.5), spacer sleeves Ø8 at the free corners, 2 slot pins Ø5 with Ø8 heads | bolts fixed; slot pin at (∓79, 63) moves with the arm | steel |
| `gripper_assembly_gripped.step` / `.glb` | Whole gripper. The GLB is in metres, Y up. | | |
| `passive_gripper.sc` | SolidCraft design (named features, colours) | | |

Kinematics for other strokes (as `gripper_geom.py`): φ(s) = asin(s/140) and d = φ(s) - φ(63).
Rotate `grip_arm_pos` and its pad by -d about +x through (46, 0). Rotate `grip_arm_neg` and its pad by +d about +x through (-46, 0).
Translate `grip_slider` and `grip_saddle_pad` by (0, 0, s - 63). Opening is s < 63.

## Valve turner (closed pose; frame B, jaws also in frame J)

| File | Part | Colour |
|---|---|---|
| `turner_hub.stl` | Rotating hub. Spider z -68..-60 with three arms to r = 87 at 30/150/270°, clevis lugs with pivot holes Ø4 at r = 75, z = -75. Spur gear 36T m3 (Ø114 tip), z -60..-52. Sleeve Ø22 with Ø9 bore. Rotates about the B z axis. | white PLA |
| `turner_jaw.stl` | ONE jaw in frame J, closed. 12 mm thick, 86 mm pivot to tip, link lug Ø3 at (y -15, z -31), lip under the rim. | white PLA |
| `turner_jaw_pad.stl` | Its rubber pad, frame J | black rubber |
| `turner_jaws_assembled.stl` | The 3 jaws + pads placed in B (closed) | white + black |
| `turner_rack.stl` | Rack plunger Ø8 (z -101..-24) + spider + 3 links to the jaw lugs (closed pose). Translates along z. | white PLA |
| `turner_motor.stl` | Fixed unit: mounting plate under the bottom frame plate, servo/rack housing, rotation motor Ø28 at (0, 72.5), and an 8T m3 pinion meshing with the hub gear | dark grey / black |
| `valve_handwheel_ref.stl` | Reference handwheel rim, torus R49.5 (tube Ø8, OD 107), centre (0, 0, -155) | red |
| `turner_assembly_closed.step`, `valve_turner.sc` | STEP of the turner and the SolidCraft design | |

## Airframe (visual only, frame B)

| File | Part | Colour |
|---|---|---|
| `frame_plates.stl` | Two hexagonal CF centre plates (circumradius 145, corners toward the arms), z 18..20.5 and -20.5..-18, with lightening holes, 6 standoffs, 4 battery posts and the battery tray (z 45..47) | carbon |
| `frame_arms.stl` | 6 Ø20 CF arm tubes (r 95..352) at 30° + 60°k, arm clamps and motor plates | carbon |
| `frame_motors.stl` | 6 motors Ø46 × 28 (+ cap) at r 340, z 13..44 | red anodised |
| `frame_props.stl` | 6 two-blade 12" (305 mm) props, z 44..52, blades tangential | black |
| `frame_battery.stl` | Battery 170 × 70 × 50, z 47..97 | silver |
| `frame_landing_tubes.stl` | Four Ø16 CF tube stubs at y ±50, z -70, x ∈ ±[85, 160], through the mount holes | carbon |
| `frame_legs.stl` | Four Ø16 vertical CF legs at (±95, ±50), z -70..-20.5 | carbon |
| `full_vehicle_assembly.step` / `.sc`, `airframe.sc` | Airframe + both clamps (gripped) + turner + a Ø90 reference pipe at z -406 | |

## Verification (SolidCraft measure, body_topology, clearance)

| Item | Spec | Measured |
|---|---|---|
| Arm pivot holes (arms + both plates) | (±46, 0), Ø5 | cylinders at (±46.0, 0.0), r 2.5 |
| Arm slot-pin holes | (∓79, 63) | (-79.0, 63.0) and (79.0, 63.0), r 2.5 |
| Pivot to pin distance | 140 | 140.0 (=√(125² + 63²)) |
| Wing slots | \|y\| 70..102 at z = s | slot arc centres at y ±70 and ±102, z 63.0, r 2.75 |
| Saddle | R45, apex 97 below pin line | rubber inner face r 45.0 about (0, -79); apex z -34 = 63 - 97 |
| Mount holes | Ø16 at (±50, 257) | r 8.0 at (±50, 257) |
| Ø90 pipe at (0, -79) | | Saddle pad and both jaw pads touch it: distance 0, overlap ≤ 0.01 mm³. Arms are 4.9 mm from the pipe, the slider 3.0 mm. |
| Interference between gripper parts | | none (`inspect.interference`, 12 bodies) |
| Full vehicle (frame + 2 clamps + turner + pipe) | | no overlaps; landing tubes are a line fit in the mount holes |
| Handwheel | 100 mm rim | jaw pads at r 53.5 touch the R49.5/Ø8 rim (0.28 mm³ contact); lip 2 mm under it |
| Front silhouette vs the drawing (gripped) | | overlap 0.879 (`compare_gripper_front.png`). Edges are within ±4 mm except the mount (-8 mm, shifted on purpose, see below) and the jaw tips (±6 mm). |

Images: `compare_gripper_front.png` (red: model, blue: drawing), `gripper_front_with_pipe.png`, `gripper_iso.png`,
`turner_iso.png`, `full_assembly_front.png`, `full_assembly_iso.png`.

## Deviations from the spec and assumptions

1. **Drawing scale.** The gripped front view of the drawing was read at 6.457 px/mm (original pixels). At that scale the pivots are 92 mm apart, L1 = 140 and s = 63, which matches the spec. The released view is drawn about 5 % smaller and its fixed parts do not line up with the gripped view, so only the gripped view was digitised.
2. **Mount.** At that scale the drawing has the holes at ±52, z ≈ 252. They were modelled at ±50, z 257 per the spec. The outline was moved up 5 mm and widened 4 % in y, giving top z 274 (spec 280) and half width 69.3 (spec 72). Thickness is 28 mm from the side view (spec ~30).
3. **Jaw centre line.** The arms were digitised from the drawing outline. The drawing centre line is at y ≈ 59 at z -45 (spec 52) and y ≈ 66 at z -80 (spec 62), and the tip ends at (39, -116.6) (spec (43, -112)). Contact with the pipe is through the rubber pads at about (±37.7, -103.5).
4. **Arm size.** The side view gives arms 5.3–6.2 mm thick, so 6 mm was used (spec 8). The link web is ≈ 16 mm wide (ARM_W 14).
5. **x stack from the side view (35 mm total).** Bar ±8, arms ±(8.1..14.1), plates ±(14.2..17.2), wing ±4. Both a front and a rear plate are modelled because the side view shows two 3 mm plates.
6. **Bracket plate.** It follows the spec trapezoid; the corner lobes reach z -8.6 and |y| 54.6. The lattice pattern is a simplified version of the photo.
7. **Stroke stop.** The drawing's white collar (z 110..122) sits directly on the wing top (slider frame +46) in the gripped view. The model therefore stops at s ≈ 64, not S_MAX = 72.
8. **Wing.** Half span 109 (drawing ≈ 107, spec 104), needed to enclose the slot ends at 102 + 2.75.
9. **Slider bar.** Half width 22.5 (drawing 22.8, spec 21). The saddle chord is 45 (spec 46).
10. **Stem.** The Ø16 stem ends at slider-frame +150 (z 213 gripped, top of the white plug in the drawing). The spec says 200 mm above the wing, which would leave the Ø20 tube (top z 235).
11. **Tube.** The Ø20 tube is Ø17 inside (assumed) and starts at z 112 inside the collar socket; it is visible from z 122.
12. **Turner.** These are assumed: jaw angles 30/150/270°, pivot height -75, gear 36T m3 with an 8T pinion on a motor at (0, 72.5), and link geometry. Jaw length is 86 mm, hub radius 87 and jaw-pivot radius 75 per the spec. The closed jaws hold a Ø99 rim centre line (Ø8 rim) at z -155.
13. **Landing tubes.** These are 4 stubs instead of 2 continuous tubes over x = ±160. A continuous tube at y ±50, z -70 would pass through the turner hub (r 87 at z -68..-60) for any jaw orientation. The legs were moved inboard to x ±95 so they miss the clamp mounts (x 107..135). In the full-assembly photo the black legs above the clamps look longer than the 50 mm modelled here; MOUNT_TO_CG = 70 sets that length.
14. **Airframe.** These dimensions are assumed from the photo: plate circumradius 145, plate spacing ±18, motors Ø46 × 28, battery on a tray at z 47. Only the motor radius 340, the arm angles and the prop size come from the hardware specification.
15. **Sketches.** The sketches are digitised geometry (polylines and arcs), not dimension-driven, so the sketches keep free degrees of freedom. Re-running the scripts in `build_scripts/` rebuilds everything. Batch files go to `build_scripts/out/` (or the folder given as the first argument / `$SOLIDCRAFT_BATCH_DIR`); run `gen_gripper.py` before `gen_pins.py`, which writes the pins and the full gripper batch.
