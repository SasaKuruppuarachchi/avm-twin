"""Experiment 4 - valve turning while hovering vs. while docked (simulation only).

For each valve breakaway torque tau_v the vehicle engages the handwheel and commands one revolution.
  docked: passive clamps locked on the pipe, rotors off; the reaction torque goes into the clamps.
  hover : clamps open, vehicle holds position with true-state feedback (wind gusts 0.3 m/s), the turner
          mast is lengthened by `--mast` so the jaws reach the handwheel while the saddles clear the pipe;
          the reaction torque must be countered by rotor yaw authority.
Recorded: valve rotation achieved, completion time, attitude/position excursions, yaw-allocation
saturation, rotor energy (momentum theory / FM) and turner energy.
  ~/isaacsim/python.sh scripts/exp4_hover_vs_docked.py --mode docked
  ~/isaacsim/python.sh scripts/exp4_hover_vs_docked.py --mode hover
"""
import argparse, json, os, sys, math, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
ap = argparse.ArgumentParser()
ap.add_argument("--mode", default="docked", choices=["docked", "hover"])
ap.add_argument("--torques", default="0.052,0.25,0.5,1.0,2.0,3.5,5.0,7.5,10.0")
ap.add_argument("--mast", type=float, default=0.075)
ap.add_argument("--wind", type=float, default=0.3)
ap.add_argument("--xoff", type=float, default=0.0, help="docked: along-pipe docking offset (m)")
ap.add_argument("--out", default=None)
args = ap.parse_args()
from avm import sim
app = sim.launch(headless=True)
import numpy as np
from avm.params import Params
from avm import world
from avm.vehicle import AVM
from avm.mission import _rpy
from avm.flight import wrap

p = Params()
if args.mode == "hover":
    p.turner.hub_z -= args.mast
W = world.build(p, start="pos", start_pos=(0, 0, 3.0))
rt = sim.Runtime("/World/avm", "/World/station/valve", p.physics_dt, p)
dock = W["dock"]
dt = p.physics_dt
ETA_TURNER = 0.5                       # geared DC motor + driver efficiency [EST]
P_AVIONICS = 6.0                       # W, flight controller + companion computer [EST]
res = []
for tau in [float(x) for x in args.torques.split(",")]:
    rt.set_valve_friction(tau)
    v = None
    if args.mode == "docked":
        dk = dock + np.array([args.xoff, 0, 0])
        rt.reset_robot(dk + np.array([0, 0, 0.30 + p.gripper.slider_travel]), 0.0)
        v = AVM(rt, p, rng=np.random.default_rng(1), nav_errors=False, wind_scale=0.0)
        ph, tp, tl = "descend", 0.0, None
        while tp < 8.0:
            tp += dt
            if ph == "descend":
                v.step(p_sp=None, v_sp=np.array([*(1.2 * (dk[:2] - v.p_true[:2])), -0.3]), yaw_sp=0.0)
                if np.any(v.clamp_state()[0] > 0.25):
                    ph, tp = "td", 0.0
            elif ph == "td":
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
        hold = lambda: v.step(motors=False)
    else:
        hp = dock + np.array([0, 0, args.mast])
        rt.reset_robot(hp, 0.0)
        v = AVM(rt, p, rng=np.random.default_rng(1), nav_errors=False, wind_scale=args.wind)
        hold = lambda: v.step(p_sp=hp, yaw_sp=0.0)
        for _ in range(int(2.5 / dt)):
            hold()
        # best case for hover: engage only inside a tight station-keeping window (|dz|<4 mm, |dxy|<8 mm)
        t_wait = 0.0
        while t_wait < 8.0:
            hold()
            t_wait += dt
            e = v.p_true - hp
            if abs(e[2]) < 0.003 and np.linalg.norm(e[:2]) < 0.006:
                break
    t_window = t_wait if args.mode == "hover" else 0.0
    base_pos = v.p_true.copy()
    print(f"  pre-engage position error vs target: {np.round(v.p_true - (dock + np.array([0, 0, args.mast if args.mode == 'hover' else 0.0])), 4)}", flush=True)
    # engage
    rt.set_pos_target("rack", -p.turner.rack_travel)
    for _ in range(int(0.8 / dt)):
        hold()
    e0, a0, t0 = v.energy, rt.valve_angle(), v.t
    turner_E, max_tilt, max_dyaw, max_dpos, sat, max_sat = 0.0, 0.0, 0.0, 0.0, [], 0.0
    yaw0 = v.yaw
    done = False
    vj = [rt.q(f"vjaw_{k}") for k in range(3)]
    print(f"  after engage: rack={rt.q('rack'):.4f} vjaw={np.round(vj, 3)} float=({rt.q('float_x'):.4f},{rt.q('float_y'):.4f})", flush=True)
    rt.set_vel_target("turn", p.turner.turn_speed)
    while v.t - t0 < 10.0:
        hold()
        r_, p_, _ = _rpy(v.R)
        max_tilt = max(max_tilt, abs(r_), abs(p_))
        max_dyaw = max(max_dyaw, abs(math.degrees(wrap(v.yaw - yaw0))))
        max_dpos = max(max_dpos, float(np.linalg.norm(v.p_true - base_pos)))
        if args.mode == "hover":
            s_ = getattr(v.rotors, "yaw_saturation", 0.0)
            sat.append(s_)
            max_sat = max(max_sat, s_)
        omega = abs(rt.valve_rate())
        turner_E += (tau * omega / ETA_TURNER) * dt
        if abs(rt.valve_angle() - a0) >= 2 * math.pi:
            done = True
            break
        if max_tilt > 45 or v.p_true[2] < dock[2] - 0.2:
            break
    rt.set_vel_target("turn", 0.0)
    rt.set_pos_target("rack", 0.0)
    T = v.t - t0
    rotor_E = v.energy - e0
    total_E = rotor_E + turner_E + P_AVIONICS * T
    r = dict(mode=args.mode, tau=tau, success=done, turned_rad=abs(rt.valve_angle() - a0), time=T,
             max_tilt_deg=max_tilt, max_dyaw_deg=max_dyaw, max_dpos_m=max_dpos,
             yaw_sat_mean=float(np.mean(sat)) if sat else 0.0, yaw_sat_max=max_sat,
             rotor_energy_J=rotor_E, turner_energy_J=turner_E, total_energy_J=total_E,
             mean_power_W=total_E / max(T, 1e-6), t_engage_window=t_window)
    res.append(r)
    print(f"{args.mode:6s} tau={tau:5.2f} ok={done} turned={r['turned_rad']:.2f} rad t={T:4.1f}s tilt={max_tilt:4.1f} "
          f"dyaw={max_dyaw:5.1f} dpos={max_dpos:.3f} sat={max_sat:.2f} E={total_E:7.1f} J P={r['mean_power_W']:6.1f} W",
          flush=True)
out = args.out or os.path.join(os.path.dirname(__file__), "..", "results", f"exp4_{args.mode}.json")
json.dump(dict(args=vars(args), trials=res), open(out, "w"), indent=1, default=float)
app.close()
