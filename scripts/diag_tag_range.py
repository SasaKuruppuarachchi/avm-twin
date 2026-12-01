"""Diagnostic: marker detection rate vs camera height above the dock (industrial scene, rendered camera).
  ~/isaacsim/python.sh scripts/diag_tag_range.py [--size 0.12] [--dict DICT_APRILTAG_36h11]"""
import os, sys, argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
ap = argparse.ArgumentParser()
ap.add_argument("--size", type=float, default=None)
ap.add_argument("--dict", default=None)
ap.add_argument("--env", default="industrial")
ap.add_argument("--ecr", type=float, default=None)
ap.add_argument("--verbose", action="store_true")
ap.add_argument("--heights", default="0.3,1.0,1.5,2.0,2.5")
args, _ = ap.parse_known_args()
from avm import sim
app = sim.launch(headless=True)
import numpy as np
from avm.params import Params
from avm import world
from avm.perception import MarkerLocalizer, RenderedCamera
from avm.flight import quat_to_R
p = Params()
if args.size: p.marker.size = args.size
if args.dict: p.marker.dictionary = args.dict
if args.ecr is not None: p.marker.error_correction = args.ecr
W = world.build(p, env=args.env, start="pos", start_pos=(0, 0, 5))
cam = RenderedCamera(W["robot"]["camera"], p.camera.width, p.camera.height)
rt = sim.Runtime("/World/avm", "/World/station/valve", p.physics_dt, p)
loc = MarkerLocalizer(p, W["station"]["markers"])
dock = W["dock"]
print(f"dict={p.marker.dictionary} size={p.marker.size} ecr={p.marker.error_correction}")
for h in [float(x) for x in args.heights.split(',')]:
    for off in (0.0, 0.25):
        nfix, nt, errs = 0, 0, []
        for k in range(8):
            pos = dock + np.array([off * np.cos(k), off * np.sin(k), h])
            rt.reset_robot(pos, yaw=0.05 * k)
            for _ in range(3):
                rt.apply_world_force((0, 0, 3.3 * 9.81)); rt.step()
            img = cam.read()
            if img is None: continue
            P, q, v, w = rt.body_state()
            est = loc.estimate(img, quat_to_R(q))
            nt += 1
            if est is not None:
                nfix += 1; errs.append(np.linalg.norm(est["p"][:2] - P[:2]) * 1000)
                if errs[-1] > 50 and args.verbose:
                    print("   bad", np.round(errs[-1]), "n", est["n"], "ids", loc.last_ids.flatten().tolist(), "reproj", round(est["reproj"], 2),
                          "est", np.round(est["p"] - P, 3))
        print(f"h={h:.1f} off={off:.2f} fix {nfix}/{nt}  med_err_xy={np.median(errs) if errs else float('nan'):.1f} mm")
app.close()
