"""Render still previews of the industrial scene (used for paper figures).

  ~/isaacsim/python.sh scripts/render_preview.py --views wide,valve --spp 64
"""
import argparse, os, sys, math
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
ap = argparse.ArgumentParser()
ap.add_argument("--views", default="wide,valve,close")
ap.add_argument("--pathtrace", action="store_true")
ap.add_argument("--spp", type=int, default=64)
ap.add_argument("--res", default="1600x900")
ap.add_argument("--robot", default="docked", choices=["docked", "home", "hover"])
ap.add_argument("--out", default=None)
args = ap.parse_args()
from avm import sim
app = sim.launch(headless=True)
import numpy as np, cv2
import carb
from pxr import UsdGeom, Gf
from avm.params import Params
from avm import world
from avm import usd_utils as U

p = Params()
W, H = map(int, args.res.split("x"))
if args.robot == "docked":
    start = np.array([0, 0, world.PIPE_H + p.gripper.dock_height + p.gripper.slider_travel + 0.004])
    Wd = world.build(p, env="industrial", start="pos", start_pos=start)
elif args.robot == "hover":
    Wd = world.build(p, env="industrial", start="pos", start_pos=np.array([0.0, 0.0, 2.2]))
else:
    Wd = world.build(p, env="industrial", start="home")
stage = Wd["stage"]
VIEWS = {
    "wide": ((-7.5, -9.0, 4.2), (0.5, 1.0, 0.8), 24.0),
    "valve": ((1.3, -1.25, 1.35), (0.0, 0.0, 0.75), 30.0),
    "close": ((0.75, -0.62, 0.95), (0.0, 0.0, 0.66), 35.0),
    "side": ((0.0, -1.9, 0.9), (0.0, 0.0, 0.8), 32.0),
    "top": ((0.01, 0.0, 6.0), (0.0, 0.0, 0.0), 24.0),
}


def look_at(path, eye, target, focal):
    cam = UsdGeom.Camera.Define(stage, path)
    eye, target = np.array(eye, float), np.array(target, float)
    f = target - eye
    f /= np.linalg.norm(f)
    r = np.cross(f, [0, 0, 1.0]); r /= np.linalg.norm(r)
    u = np.cross(r, f)
    Rm = np.stack([r, u, -f], axis=1)
    U.set_xform(cam.GetPrim(), eye, U.quat_from_matrix(Rm))
    cam.CreateFocalLengthAttr(focal)
    cam.CreateHorizontalApertureAttr(36.0)
    cam.CreateVerticalApertureAttr(36.0 * H / W)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.05, 1000))
    return path


rt = sim.Runtime("/World/avm", "/World/station/valve", p.physics_dt, p)
for _ in range(int(0.8 / p.physics_dt)):
    rt.step()
import omni.replicator.core as rep
rep.orchestrator.set_capture_on_play(False)
s = carb.settings.get_settings()
if args.pathtrace:
    s.set("/rtx/rendermode", "PathTracing")
    s.set("/rtx/pathtracing/spp", args.spp)
    s.set("/rtx/pathtracing/totalSpp", args.spp)
    s.set("/rtx/pathtracing/optixDenoiser/enabled", True)
out = args.out or os.path.join(os.path.dirname(__file__), "..", "results", "renders")
os.makedirs(out, exist_ok=True)
for v in args.views.split(","):
    eye, tgt, focal = VIEWS[v]
    cp = look_at(f"/World/cam_{v}", eye, tgt, focal)
    rp = rep.create.render_product(cp, (W, H))
    an = rep.AnnotatorRegistry.get_annotator("rgb")
    an.attach([rp])
    for _ in range(3):
        rep.orchestrator.step(rt_subframes=args.spp if args.pathtrace else 8, delta_time=0.0, pause_timeline=False)
    img = an.get_data()[..., :3]
    cv2.imwrite(os.path.join(out, f"{v}_{args.robot}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    print("saved", v)
    an.detach()
    rp.destroy()
app.close()
