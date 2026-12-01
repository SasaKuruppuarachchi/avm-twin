"""Diagnostic: dock by drop, then engage + turn; print clamp loading and vertical position."""
import os, sys, math
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from avm import sim
app = sim.launch(headless=True)
import numpy as np
from avm.params import Params
from avm import world
from avm.vehicle import AVM

p = Params()
W = world.build(p, start="hover", start_pos=W_ if (W_ := None) else (0, 0, world.PIPE_H + p.gripper.dock_height + p.gripper.slider_travel + 0.004))
rt = sim.Runtime("/World/avm", "/World/station/valve", p.physics_dt, p)
avm = AVM(rt, p, nav_errors=False)
mode = sys.argv[1] if len(sys.argv) > 1 else "engage"
for k in range(int(6.0 / p.physics_dt)):
    t = k * p.physics_dt
    if t > 1.0:
        rt.set_pos_target("rack", -p.turner.rack_travel)
    if t > 2.0 and mode == "turn":
        rt.set_vel_target("turn", p.turner.turn_speed)
    avm.step(motors=False)
    if k % 80 == 0:
        s, j = avm.clamp_state()
        d = rt.dof_pos()
        print(f"t={t:4.2f} z={avm.p_true[2]:.4f} s={s.round(2)} jaw={j.round(2)} rack={d[rt.idx['rack']]:.4f} "
              f"vj={[round(float(d[rt.idx[f'vjaw_{i}']]),3) for i in range(3)]} valve={rt.valve_angle():.2f}")
app.close()
