# AVM-Twin: Isaac Sim digital twin of a passive pipe-docking aerial valve manipulator

Open, reproducible NVIDIA **Isaac Sim 6.0.1** reproduction of the aerial manipulator in

> S. Kuruppu Arachchige, W. W. Niyagama, A. K. K. Maleesha, T. D. Lalitharathne,
> *Dock, Lock, and Turn: A Passive Pipe-Docking Aerial Manipulator for Valve Operation and Its Open Isaac Sim Digital Twin* (arXiv, 2026).

A 3.3 kg hexacopter lands on a 90 mm pipe, where two **passive, load-actuated crossed-arm clamps**
lock it to the pipe without any clamping actuator. It then turns a valve handwheel with a
**2-DOF three-jaw end effector** and releases by simply spooling up. This repository contains the
complete simulation used in the paper: CAD-accurate articulated model, calibrated contact model,
rendered-camera AprilTag perception, PX4-style flight control, mission/guidance logic, every experiment,
and the scripts that produce the figures and the video clips.

<p align="center"><img src="results/renders/close_docked.png" width="80%"></p>

## What is modelled

| Component | Model |
|---|---|
| Passive clamp | Crossed-arm **pin-in-slot** linkage digitised 1:1 from the original CAD drawing (`avm/gripper_geom.py`, `assets/cad/`). Slider = prismatic joint with spring return and 66 mm end stop; arms = revolute joints; each pin-in-slot is an exact **D6 loop-closing joint** (free along the slot + rotation) with 0.5 mm clearance and a compliant stop. Kinematics: `sin(phi) = s / L1`. |
| Contact calibration | Pad friction and slot-stop stiffness identified against the hardware **bench flip test** (`scripts/exp1_flip_test.py`, `scripts/calibrate_clamp.sh`). |
| Valve turner | Hub (revolute, velocity-controlled geared motor, 60 rpm) + rack (prismatic, force-capped) + three jaws mimic-coupled to the rack; optional ±15 mm compliant XY float. |
| Valve | Fixed-base articulation; stem drive = saturated (Coulomb-like) friction with configurable breakaway torque (0.052 N m lab valve … 10 N m). |
| Airframe | Rigid body, 6 rotors with first-order motor lag and thrust/torque allocation (roll/pitch priority), linear drag, Gauss–Markov wind gusts. |
| Navigation | GNSS/INS position error: Gauss–Markov bias (σ = 0.25 m, τ = 60 s) + white noise; heading bias. |
| Perception | RTX-rendered downward camera (Raspberry Pi camera v2 intrinsics, 640×480) → four 180 mm AprilTag 36h11 markers (OpenCV detector, 8 px reprojection gate) → IMU-aided PnP (yaw from markers, translation by linear LS). |
| Control | PX4-style cascade (position P → velocity PI → thrust vector → SO(3) attitude P → rate PI) and a **pinned-mode** attitude controller used while the vehicle pivots on the pipe (inverted pendulum, inertia J + mH²). |
| Mission | TAKEOFF → TRANSIT → ACQUIRE → DESCEND → TOUCHDOWN → DOCKED → ENGAGE → TURN → DISENGAGE → RELEASE → CLIMB → RETURN, with go-around. Terminal guidance strategies: `gnss`, `baseline` (hardware algorithm A), `funnel` (hardware algorithm B), `proposed` = **TACG**, time-aligned, capture-gated guidance (fixes fused with the INS estimate at their capture time, outlier gates, a descent funnel ending inside the clamp's capture window, lock-verified go-around). Ablation switches: `Mission(..., ablate=("noalign"/"nogate"/"nofunnel"), goaround=True/False)`. |
| Environment | Procedural outdoor process-plant yard (pipe rack, tanks, signage, fiducial placard) with procedural textures and the HDRI shipped with Isaac Sim assets — no proprietary downloads. |

## Key results (from `scripts/run_all.sh`)

| Experiment | Result |
|---|---|
| Bench flip-test replica (1.0/1.5/2.0 kg) | sim 991 / 1064 / 1162 N mm vs hardware 851 / 1146 / 1405 N mm (mean abs. error 13.7 %) |
| Capture envelope | lock within ±22.5 mm across the pipe at ≤ 5° heading error; none beyond 15–20° |
| Landing guidance vs the clamp's capture requirement, 20 rendered-vision runs each: lock / valve-ready / median touchdown error | GNSS only 0 % / 0 % / 33.9 cm · HW algorithm A 55 % / 55 % / 3.8 cm · HW algorithm B 55 % / 55 % / 2.7 cm · TACG (`proposed`) 100 % / 100 % / 2.1 cm · same at RPi latency 85 % / 75 % / 4.3 cm. Hardware: 2 of 25 autonomous landings locked under GNSS position hold |
| Guidance ablation at the RPi pipeline (4 Hz, 0.45 s), 40 runs each: lock / first-touchdown lock | TACG 88 % / 62 % · − time alignment 90 / 55 · − gates 88 / 50 · − funnel 80 / 45 · A 48 / 48 · A + go-around 62 / 35 · B 55 / 55 · B + go-around 90 / 50. The lock-verified go-around gives most of the gain |
| Hover vs docked valve turning | hover yaw authority 0.49 N m vs docked anchoring ≥ 40 N m (≥ 81×); 289 W vs 6.6 W (44×) |
| End-to-end mission (rendered vision) | take-off from a perch → dock (one go-around) → 2 valve turns → release → return |

## Requirements

* Ubuntu 22.04/24.04, NVIDIA RTX GPU (tested: RTX PRO 6000 Blackwell, driver 580)
* **Isaac Sim 6.0.1** standalone (default location `~/isaacsim`). Its bundled Python (`python.sh`) already provides
  every dependency (numpy, matplotlib, OpenCV 4.13 headless incl. the `aruco`/AprilTag detector), so nothing needs
  to be `pip install`ed. The scripts use `$ISAAC_PY` (default `~/isaacsim/python.sh`).
* Optional: Isaac Sim assets pack for the HDRI sky (`NVIDIA/Assets/Skies/Clear/sunflowers_4k.hdr`, expected under
  `~/isaac_sim_assets/Assets/Isaac/6.0/`, or point `AVM_HDRI` at any `.hdr`); the scene falls back to a plain sky if missing
* Optional: `ffmpeg` for the video clips (on `PATH`, or set `FFMPEG=/path/to/ffmpeg`)

Procedural textures and AprilTag images are generated into `assets/textures/` on first use.

```bash
git clone https://github.com/SasaKuruppuarachchi/avm-twin.git && cd avm-twin
export ISAAC_PY=~/isaacsim/python.sh
$ISAAC_PY scripts/smoke_drop.py          # vehicle dropped on the pipe: clamps must close (slider ~0.065 m)
```

## Quick start

```bash
# one full dock-and-manipulate mission with rendered-camera AprilTag guidance in the plant scene
$ISAAC_PY scripts/run_mission.py --strategy proposed --vision render --env industrial --seed 3
# hardware terminal-guidance algorithm A (goto + 10 cm steps + LAND) for comparison
$ISAAC_PY scripts/run_mission.py --strategy baseline --vision render --start hover
# still renders of the scene
$ISAAC_PY scripts/render_preview.py --views wide,valve,close,side
```

All scripts run headless and write JSON logs to `results/`.

## Reproducing the paper

```bash
bash scripts/run_all.sh        # ~3 h: Exp. 1-4, end-to-end mission, figures, LaTeX macros
$ISAAC_PY scripts/render_clips.py && $ISAAC_PY scripts/render_clips.py --flip   # video clips (needs ffmpeg)
```

The figures and LaTeX macros can be regenerated from the shipped JSON results without Isaac Sim:

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/make_figures.py --no-video
```

`make_figures.py` and `render_clips.py` write only inside `results/` by default. To also copy the outputs into a
paper / project-page / video checkout, set `AVM_PAPER_DIR`, `AVM_WEB_DIR` and `AVM_MEDIA_DIR` (copies to a target
that is not set and does not exist next to this repository are skipped).

| Paper item | Script | Output |
|---|---|---|
| Exp. 1 – bench flip-test replica & calibration | `exp1_flip_test.py`, `calibrate_clamp.sh` | `results/exp1_flip.json`, `results/calib/` |
| Exp. 2 – clamp capture envelope | `exp2_capture_envelope.py` | `results/exp2_capture.json` |
| Exp. 3 – terminal-guidance Monte Carlo (4 strategies × 20 seeds, rendered vision) | `exp3_landing_mc.py` | `results/exp3_landing_render.json` |
| Exp. 3b – TACG ablation (8 configurations × 40 seeds at 4 Hz / 0.45 s) | `exp3_landing_mc.py --n 40 --strategies proposed_rpi,rpi_noalign,rpi_nogate,rpi_nofunnel,baseline,funnel,baseline_ga,funnel_ga --out results/exp3_ablation_render.json` | `results/exp3_ablation_render.json` |
| Exp. 4 – hover vs docked valve turning, anchoring capacity | `exp4_hover_vs_docked.py`, `exp4b_anchor_capacity.py` | `results/exp4_*.json` |
| End-to-end mission | `run_mission.py` | `results/mission_full.json` |
| Figures + `results.tex` macros | `make_figures.py` | `results/figures/`, `results/results.tex` |
| TACG pipeline figure | `make_method_figure.py` | `results/figures/method_pipeline.pdf` |
| Video clips | `render_clips.py` | `results/clips/*.mp4` (or `$AVM_MEDIA_DIR`) |

Random seeds are fixed, so results are repeatable on the same software stack. PhysX contact
resolution is not bit-exact across GPUs or driver versions, so expect small statistical differences.

## Repository layout

```
avm/
  params.py          all physical/algorithmic parameters, tagged [HW] hardware, [CAD], [EST], [SIM], calibrated
  gripper_geom.py    clamp geometry/kinematics digitised from the original drawing (single source of truth)
  usd_clamp.py       crossed-arm pin-in-slot clamp (articulation + D6 loop closures)
  usd_robot.py       hexacopter + clamps + valve turner articulation; bench flip-test rig
  usd_station.py     pipe, valve articulation, AprilTag fiducial placard
  usd_env.py         procedural process-plant environment;  textures.py: procedural textures
  stl.py             STL -> USD mesh loader for the CAD visuals in assets/cad/
  sim.py             Isaac Sim app/stage/PhysX tensor-view runtime, manual stepping
  flight.py          rotor model, mixer, PX4-style controller (+ pinned mode), nav errors, wind
  vehicle.py         couples physics, rotors, controller, estimator
  perception.py      rendered camera, AprilTag detection, IMU-aided PnP, synthetic sensor
  mission.py         mission state machine + terminal-guidance strategies
  slot_friction.py   (optional) load-dependent slider binding friction model (not used by default)
assets/cad/          SolidCraft CAD of the gripper, valve turner and airframe (STL/STEP + build scripts)
scripts/             experiments, rendering, figures, diagnostics
results/             JSON results, calibration sweeps, renders, figures, results.tex
requirements.txt     only for make_figures.py outside Isaac Sim
CITATION.cff         citation metadata
```

## Calibration and validity — please read

* **Bench flip test.** With pad friction 0.65, slot-stop stiffness 30 kN/m and the 66 mm end stop, the
  simulated flip torques at W = 1.0/1.5/2.0 kg are within ~15 % RMSE of the hardware measurements
  (850.6/1146.5/1405.4 N mm). The sim reproduces the mean but under-predicts the load sensitivity, which
  we attribute to unmodelled compliance of the 3D-printed linkage. See the paper, Sec. V-A.
* **Docked CG height.** The CAD gives H ≈ 406 mm (pipe centre → CG); the original report used 280 mm.
* **Not modelled:** rotor downwash/ground effect near the pipe, flexible airframe, motor thermal limits,
  battery dynamics, camera motion blur/rolling shutter, AprilTag detection latency on the original
  Raspberry Pi (latency is a parameter: 0.45 s for the hardware algorithms, 0.05 s for `proposed`).
* **TACG is verified in simulation only**; hardware flight experiments with it are future work.
* On **hardware**, pipe landings were flown both by a safety pilot and fully autonomously; the autonomous landings relied
  on ArduPilot's GNSS position hold and locked in only 2 of 25 attempts. Reliable autonomous docking with vision
  guidance is a simulation result.

## Citation

```bibtex
@article{kuruppu2026docklockturn,
  title   = {Dock, Lock, and Turn: A Passive Pipe-Docking Aerial Manipulator for Valve Operation and Its Open Isaac Sim Digital Twin},
  author  = {Kuruppu Arachchige, Sasanka and Niyagama, Wudith W. and Maleesha, A. K. K. and Lalitharathne, Thilina Dulantha},
  journal = {arXiv preprint arXiv:XXXX.XXXXX},
  year    = {2026}
}
```

## License

Copyright (C) 2026 Sasanka Kuruppu Arachchige, Wudith W. Niyagama, A. K. K. Maleesha, Thilina Dulantha Lalitharathne.
Code, CAD models in `assets/cad/`, results and figures are released under the GNU General Public License v3.0
(GPL-3.0-only, see `LICENSE`).
NVIDIA Isaac Sim is subject to its own license and is not redistributed here.
