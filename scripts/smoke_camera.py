"""Smoke test: render the downward camera above the valve station and localise from AprilTag markers."""
import os, sys, time, math
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from avm import sim
app = sim.launch(headless=True)
import numpy as np, cv2
from pxr import UsdLux
from avm.params import Params
from avm import usd_robot, usd_station
from avm.perception import MarkerLocalizer, RenderedCamera
from avm.flight import quat_to_R

p = Params()
stage = sim.new_stage(p.physics_dt)
sim.ground(stage)
UsdLux.DistantLight.Define(stage, "/World/sun").CreateIntensityAttr(3000)
UsdLux.DomeLight.Define(stage, "/World/dome").CreateIntensityAttr(600)
st = usd_station.build_station(stage, "/World/station", p)
zc = st["pipe_center_z"]
truth = np.array([0.05, -0.08, zc + 1.2])
usd_robot.build_robot(stage, "/World/avm", p, pos=tuple(truth))
cam = RenderedCamera("/World/avm/body/cam_down", p.camera.width, p.camera.height)
rt = sim.Runtime("/World/avm", "/World/station/valve", p.physics_dt, p)
loc = MarkerLocalizer(p, st["markers"])
out = os.path.join(os.path.dirname(__file__), "..", "results", "smoke")
os.makedirs(out, exist_ok=True)
for k in range(12):
    t0 = time.time()
    rt.apply_world_force((0, 0, 3.4 * 9.81))
    rt.step()
    dt = time.time() - t0
    img = cam.read()
    if img is None:
        print("no image"); continue
    pos, q, v, w = rt.body_state()
    est = loc.estimate(img, quat_to_R(q))
    print(f"frame {k} render {dt*1000:.0f} ms  true {pos.round(3)}  est {None if est is None else est['p'].round(3)}"
          f"  n={None if est is None else est['n']} reproj={None if est is None else round(est['reproj'],2)}")
cv2.imwrite(os.path.join(out, "cam_down_raw.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
cv2.imwrite(os.path.join(out, "cam_down.png"), cv2.cvtColor(loc.draw(img), cv2.COLOR_RGB2BGR))
app.close()
