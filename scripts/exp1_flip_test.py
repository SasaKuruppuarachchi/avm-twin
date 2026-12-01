"""Experiment 1 - bench flip test replica (validation of the passive clamp against hardware data).

Hardware protocol (project report, Sec. 5.1): a single clamp on a 90 mm tube carries a vertical load W;
mass is added at the end of a 377 mm horizontal lever until the clamp flips. Measured flipping
torques: 850.6 / 1146.5 / 1405.4 N mm for W = 1.0 / 1.5 / 2.0 kg.

Here N rigs (one per load) are simulated simultaneously; a vertical force at the lever tip is ramped
quasi-statically and the critical torque at which the clamp rotates about the pipe (roll > 6 deg) is
recorded.
  ~/isaacsim/python.sh scripts/exp1_flip_test.py [--friction 0.9] [--out results/exp1_flip.json]
"""
import argparse, json, os, sys, math
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
ap = argparse.ArgumentParser()
ap.add_argument("--friction", type=float, default=None)
ap.add_argument("--open-angle", type=float, default=None)
ap.add_argument("--preload", type=float, default=None)
ap.add_argument("--linkage-friction", type=float, default=None)
ap.add_argument("--travel", type=float, default=None)
ap.add_argument("--slot", type=float, default=None, help="slider binding friction coefficient")
ap.add_argument("--kslot", type=float, default=None, help="compliant slot stop stiffness N/m")
ap.add_argument("--clear", type=float, default=None, help="slot clearance m")
ap.add_argument("--stop", type=float, default=None, help="slider stroke limit m")
ap.add_argument("--loads", type=str, default="0.5,0.75,1.0,1.25,1.5,1.75,2.0,2.25,2.5")
ap.add_argument("--rate", type=float, default=0.6, help="force ramp N/s")
ap.add_argument("--out", default=None)
args = ap.parse_args()

from avm import sim
app = sim.launch(headless=True)
import numpy as np
import omni.physics.tensors as tensors
import isaacsim.core.experimental.utils.stage as stage_utils
from isaacsim.core.simulation_manager import SimulationManager
from avm.params import Params
from avm import usd_robot, usd_utils as U
from avm.flight import quat_to_R

p = Params()
if args.friction is not None:
    p.gripper.friction = args.friction
if args.open_angle is not None:
    p.gripper.jaw_open_angle = args.open_angle
if args.stop is not None:
    p.gripper.stroke_limit = args.stop
if args.kslot is not None:
    p.gripper.slot_stiffness = args.kslot
if args.clear is not None:
    p.gripper.slot_clearance = args.clear
if args.slot is not None:
    p.gripper.slot_friction = args.slot
if args.travel is not None:
    p.gripper.slider_travel = args.travel
if args.linkage_friction is not None:
    p.gripper.linkage_friction = args.linkage_friction
if args.preload is not None:
    p.gripper.spring_preload = args.preload
loads = [float(x) for x in args.loads.split(",")]
stage = sim.new_stage(p.physics_dt)
sim.ground(stage, z=-1.0)
steel = U.physics_material(stage, "/World/PhysMat/pvc", 0.2, 0.2)   # PVC test pipe (bench rig); pad friction governs ("max" combine)
zc = 0.6
from avm import gripper_geom as GG
rigs = []
for i, W in enumerate(loads):
    x = 1.2 * i
    U.capsule(stage, f"/World/pipe{i}", (x - 0.4, 0, zc), (x + 0.4, 0, zc), p.gripper.pipe_radius, collide=True,
              phys_mat=steel)
    z_rig = zc + p.gripper.pipe_radius + GG.SADDLE_BELOW_PIN * 1e-3 + 0.003     # saddle 3 mm above the pipe
    rigs.append(usd_robot.build_clamp_rig(stage, f"/World/rig{i}", p, pos=(x, 0, z_rig)))

SimulationManager.set_physics_sim_device("cpu")
SimulationManager.set_physics_dt(p.physics_dt)
SimulationManager.initialize_physics()
sid = stage_utils.get_stage_id(stage_utils.get_current_stage(backend="usd"))
view = tensors.create_simulation_view("numpy", stage_id=sid, backend="physx")
view.set_subspace_roots("/")
mounts = view.create_rigid_body_view([f"/World/rig{i}/mount" for i in range(len(loads))])
arts = [view.create_articulation_view(f"/World/rig{i}") for i in range(len(loads))]
n = len(loads)
idx = np.arange(n, dtype=np.int32)
from avm.slot_friction import SlotFriction
g = p.gripper
slots = [SlotFriction(a, ["slider_F"], g.slot_friction, g.guide_length, g.spring_stiffness,
                      -g.spring_preload / g.spring_stiffness) for a in arts]
lever = np.array(rigs[0]["lever_tip"])
F = np.zeros(n)
crit = [None] * n
settle = 2.5            # 0-0.8 s: bare clamp settles; 0.8-1.8 s: W stacked on (ramped); then lever load
h_load = rigs[0]["h_load"]
trace = {i: [] for i in range(n)}
t = 0.0
dt = p.physics_dt
while t < settle + 40.0 and any(c is None for c in crit):
    tf = mounts.get_transforms()
    forces = np.zeros((n, 3), np.float32)
    torques = np.zeros((n, 3), np.float32)
    pos = np.zeros((n, 3), np.float32)
    wl = np.clip((t - 0.8) / 1.0, 0.0, 1.0)
    for i in range(n):
        R = quat_to_R(tf[i, 3:7])
        roll = math.degrees(math.atan2(R[2, 1], R[2, 2]))
        if t > settle and crit[i] is None:
            F[i] += args.rate * dt
            if abs(roll) > 6.0:
                crit[i] = dict(W=loads[i], F_N=float(F[i]), F_g=float(F[i] / 9.81 * 1000),
                               torque_Nmm=float(F[i] * 0.377 * 1000), t=t)
        if crit[i] is None:
            # weight of the stacked load at h_load + lever force, combined into one force + couple at the load point
            p_load = tf[i, :3] + R @ np.array([0, 0, h_load])     # load stacked on the mount
            p_lev = tf[i, :3] + R @ lever
            f_l = np.array([0, 0, -F[i]])
            forces[i] = (0, 0, -wl * loads[i] * 9.81 - F[i])
            pos[i] = p_load
            torques[i] = np.cross(p_lev - p_load, f_l)
        if int(t / dt) % 40 == 0:
            dp = arts[i].get_dof_positions()[0]
            trace[i].append((round(t, 3), round(roll, 3), round(float(F[i]), 3), *[round(float(x), 4) for x in dp]))
    for sf in slots:
        sf.update()
    mounts.apply_forces_and_torques_at_position(forces, torques, pos, idx, True)
    SimulationManager.step(steps=1)
    t += dt

hw = {1.0: 850.625, 1.5: 1146.49, 2.0: 1405.38}
print("W(kg)  F_crit(g)  torque_sim(Nmm)  torque_hw(Nmm)")
for c in crit:
    if c:
        print(f"{c['W']:5.2f}  {c['F_g']:8.1f}  {c['torque_Nmm']:12.1f}  {hw.get(c['W'], float('nan')):10.1f}")
out = args.out or os.path.join(os.path.dirname(__file__), "..", "results", "exp1_flip.json")
os.makedirs(os.path.dirname(out), exist_ok=True)
json.dump(dict(params=dict(friction=p.gripper.friction,
                           preload=p.gripper.spring_preload, k=p.gripper.spring_stiffness,
                           linkage_friction=p.gripper.linkage_friction,
                           travel=p.gripper.slider_travel, slot=p.gripper.slot_friction, kslot=p.gripper.slot_stiffness,
                           clear=p.gripper.slot_clearance, stop=p.gripper.stroke_limit),
               crit=crit, hw=hw, trace=trace), open(out, "w"))
app.close()
