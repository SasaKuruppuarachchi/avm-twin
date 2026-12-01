"""Experiment 4b - anchoring capacity of the docked vehicle vs. hover yaw authority (simulation only).

Docked (clamps locked, rotors off): an external torque about the vertical axis (yaw, i.e. the valve
reaction axis) or about the pipe axis (roll) is ramped at 0.5 N m/s on the airframe until it rotates by
more than 2 deg. Hover: the maximum yaw torque the rotor allocation can produce at hover thrust is
computed from the same rotor model (yaw allocation with roll/pitch priority).
  ~/isaacsim/python.sh scripts/exp4b_anchor_capacity.py
"""
import json, os, sys, math
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from avm import sim
app = sim.launch(headless=True)
import numpy as np
from avm.params import Params
from avm import world
from avm.vehicle import AVM
from avm.mission import _rpy
from avm.flight import RotorSet, wrap

p = Params()
W = world.build(p, start="pos", start_pos=(0, 0, 3.0))
rt = sim.Runtime("/World/avm", "/World/station/valve", p.physics_dt, p)
dock, dt = W["dock"], p.physics_dt


def dock_vehicle():
    rt.reset_robot(dock + np.array([0, 0, 0.30 + p.gripper.slider_travel]), 0.0)
    v = AVM(rt, p, rng=np.random.default_rng(1), nav_errors=False, wind_scale=0.0)
    ph, tp, tl = "descend", 0.0, None
    while tp < 8.0:
        tp += dt
        if ph == "descend":
            v.step(p_sp=None, v_sp=np.array([*(1.2 * (dock[:2] - v.p_true[:2])), -0.3]), yaw_sp=0.0)
            if np.any(v.clamp_state()[0] > 0.25):
                ph, tp = "td", 0.0
        else:
            v.ctrl.pinned = True
            if not v.locked():
                v.ctrl.thrust_scale, tl = max(0.35, 1 - tp / 0.8), None
            else:
                tl = tp if tl is None else tl
                v.ctrl.thrust_scale = max(0.0, 0.35 - (tp - tl) / 0.6)
            v.step(p_sp=None, v_sp=np.zeros(3), yaw_sp=0.0, att_only=True)
            if v.locked() and v.ctrl.thrust_scale <= 0.01:
                break
    v.ctrl.pinned = False
    for _ in range(int(0.5 / dt)):
        v.step(motors=False)
    return v


out = dict()
for axis, idx in (("yaw", 2), ("roll", 0)):
    v = dock_vehicle()
    r0 = np.array(_rpy(v.R))
    T, trace = 0.0, []
    while T < 40.0:
        T += 0.5 * dt
        tq = np.zeros(3)
        tq[idx] = T
        v.ext_torque_body = v.R.T @ tq
        v.step(motors=False)
        d = abs(wrap(math.radians(_rpy(v.R)[idx] - r0[idx])))
        if int(T / (0.5 * dt)) % 200 == 0:
            trace.append((round(T, 3), round(math.degrees(d), 3)))
        if math.degrees(d) > 2.0:
            break
    v.ext_torque_body = np.zeros(3)
    out[f"docked_{axis}_capacity_Nm"] = T
    out[f"docked_{axis}_trace"] = trace
    print(f"docked {axis} capacity: {T:.2f} N m", flush=True)
# hover yaw authority from the rotor model at hover thrust (no roll/pitch demand)
rs = RotorSet(p)
mg = p.total_mass_nominal() * 9.81
lo, hi = 0.0, 20.0
for _ in range(40):
    mid = (lo + hi) / 2
    f = rs.mix(mg, np.array([0, 0, mid]))
    w = rs.A @ f
    lo, hi = (mid, hi) if abs(w[3] - mid) < 1e-3 and rs.yaw_saturation < 1e-6 else (lo, mid)
out["hover_yaw_authority_Nm"] = lo
print(f"hover yaw authority at hover thrust: {lo:.3f} N m", flush=True)
json.dump(out, open(os.path.join(os.path.dirname(__file__), "..", "results", "exp4b_capacity.json"), "w"), indent=1)
app.close()
