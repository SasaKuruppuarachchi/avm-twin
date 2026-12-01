"""Smoke test: drop the unpowered vehicle onto the pipe and check that the clamps close."""
import os, sys, math
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from avm import sim
app = sim.launch(headless=True)
import numpy as np
from avm.params import Params
from avm import usd_robot, usd_station

p = Params()
stage = sim.new_stage(p.physics_dt)
sim.ground(stage)
st = usd_station.build_station(stage, "/World/station", p, with_markers=False)
zc = st["pipe_center_z"]
# saddle bottom (open) sits travel below the docked position; start 2 cm above contact
z0 = zc + p.gripper.dock_height + p.gripper.slider_travel + 0.02
usd_robot.build_robot(stage, "/World/avm", p, pos=(0.0, float(sys.argv[1]) if len(sys.argv) > 1 else 0.0, z0))
rt = sim.Runtime("/World/avm", "/World/station/valve", p.physics_dt, p)
print("DOFs:", rt.dof_names)
print("valve DOFs:", rt.valve_dofs)
for k in range(int(3.0 / p.physics_dt)):
    rt.step()
    if k % 100 == 0:
        pos, q, v, w = rt.body_state()
        d = rt.dof_pos()
        print(f"t={rt.t:5.2f} z={pos[2]:.3f} y={pos[1]:+.3f} " +
              " ".join(f"{n.split('/')[-1]}={d[i]:+.3f}" for i, n in enumerate(rt.dof_names)))
app.close()
