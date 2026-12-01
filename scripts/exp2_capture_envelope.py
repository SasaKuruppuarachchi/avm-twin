"""Experiment 2 - passive-clamp capture envelope (simulation only).

Controlled touchdowns on the pipe from a set of lateral offsets (perpendicular to the pipe) and heading
errors, with true state feedback, the pinned-mode touchdown controller and 0.3 m/s descent. A trial
succeeds when both clamps lock and the vehicle stays upright (|roll|, |pitch| < 5 deg) 1 s after motor cut.
  ~/isaacsim/python.sh scripts/exp2_capture_envelope.py [--dy -0.08:0.08:0.01] [--yaw 0,5,10,15,20]
"""
import argparse, json, os, sys, math, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
ap = argparse.ArgumentParser()
ap.add_argument("--dy", default="-0.09:0.09:0.015")
ap.add_argument("--yaw", default="0,5,10,15,20,25")
ap.add_argument("--vz", type=float, default=0.3)
ap.add_argument("--out", default=None)
args = ap.parse_args()
from avm import sim
app = sim.launch(headless=True)
import numpy as np
from avm.params import Params
from avm import world
from avm.vehicle import AVM
from avm.mission import _rpy

p = Params()
W = world.build(p, start="pos", start_pos=(0, 0, 3.0))
rt = sim.Runtime("/World/avm", "/World/station/valve", p.physics_dt, p)
a, b, c = map(float, args.dy.split(":"))
dys = np.round(np.arange(a, b + 1e-9, c), 4)
yaws = [float(v) for v in args.yaw.split(",")]
dock = W["dock"]
res = []
t0 = time.time()
for yd in yaws:
    for dy in dys:
        yaw = math.radians(yd)
        start = dock + np.array([0.0, dy, 0.35 + p.gripper.slider_travel])
        rt.reset_robot(start, yaw)
        v = AVM(rt, p, rng=np.random.default_rng(0), nav_errors=False, wind_scale=0.0)
        tgt = dock + np.array([0.0, dy, 0.0])
        phase, tp, ok, t_lock = "hover", 0.0, False, None
        for k in range(int(9.0 / p.physics_dt)):
            tp += p.physics_dt
            s, arms = v.clamp_state()
            if phase == "hover":
                v.step(p_sp=start, yaw_sp=yaw)
                if tp > 1.0:
                    phase, tp = "descend", 0.0
            elif phase == "descend":
                v.step(p_sp=None, v_sp=np.array([*(1.2 * (tgt[:2] - v.p_true[:2])), -args.vz]), yaw_sp=yaw)
                if np.any(s > 0.25) or tp > 4.0:
                    phase, tp = "touchdown", 0.0
            elif phase == "touchdown":
                v.ctrl.pinned = True
                if not v.locked():
                    v.ctrl.thrust_scale = max(0.35, 1.0 - tp / 0.8)
                    t_lock = None
                else:
                    t_lock = tp if t_lock is None else t_lock
                    v.ctrl.thrust_scale = max(0.0, 0.35 - (tp - t_lock) / 0.6)
                v.step(p_sp=None, v_sp=np.zeros(3), yaw_sp=yaw, att_only=True)
                if (v.locked() and v.ctrl.thrust_scale <= 0.01) or tp > 3.5:
                    phase, tp = "off", 0.0
            else:
                v.ctrl.pinned = False
                v.step(motors=False)
                if tp > 1.0:
                    break
        r, pch, _ = _rpy(v.R)
        s, arms = v.clamp_state()
        ok = bool(v.locked() and abs(r) < 5 and abs(pch) < 5)
        res.append(dict(dy=float(dy), yaw=yd, success=ok, roll=r, pitch=pch, s=s.tolist(), arms=arms.tolist(),
                        y_final=float(v.p_true[1] - dock[1]), z_final=float(v.p_true[2] - dock[2])))
        print(f"yaw={yd:4.1f} dy={dy:+.3f} -> {'LOCK' if ok else 'fail'} roll={r:+.1f} s={np.round(s,2)}", flush=True)
out = args.out or os.path.join(os.path.dirname(__file__), "..", "results", "exp2_capture.json")
json.dump(dict(params=dict(vz=args.vz, mu=p.gripper.friction, kslot=p.gripper.slot_stiffness), trials=res,
               wall=time.time() - t0), open(out, "w"), indent=1)
app.close()
