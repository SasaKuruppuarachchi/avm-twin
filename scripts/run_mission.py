"""Run one dock-and-manipulate mission.

Example:
  ~/isaacsim/python.sh scripts/run_mission.py --strategy proposed --vision render --wind 1.0 --seed 3
"""
import argparse, json, os, sys, time, math
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
ap = argparse.ArgumentParser()
ap.add_argument("--strategy", default="proposed", choices=["gnss", "baseline", "funnel", "proposed"])
ap.add_argument("--vision", default="render", choices=["render", "synthetic"])
ap.add_argument("--start", default="home", choices=["home", "hover"])
ap.add_argument("--env", default="basic", choices=["basic", "industrial"])
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--wind", type=float, default=0.5)
ap.add_argument("--turns", type=float, default=2.0)
ap.add_argument("--valve-torque", type=float, default=None)
ap.add_argument("--tmax", type=float, default=90.0)
ap.add_argument("--stop-after", default="done", choices=["lock", "turn", "done"])
ap.add_argument("--mu", type=float, default=None, help="override pad friction")
ap.add_argument("--kslot", type=float, default=None, help="override slot stop stiffness")
ap.add_argument("--out", default=None)
args = ap.parse_args()

from avm import sim
app = sim.launch(headless=True)
import numpy as np
from avm.params import Params
from avm import world
from avm.vehicle import AVM
from avm.mission import Mission
from avm.perception import MarkerLocalizer, RenderedCamera, SyntheticMarkerSensor

p = Params()
if args.mu is not None:
    p.gripper.friction = args.mu
if args.kslot is not None:
    p.gripper.slot_stiffness = args.kslot
if args.valve_torque is not None:
    p.valve.breakaway_torque = args.valve_torque
rng = np.random.default_rng(args.seed)
start_pos = None
if args.start == "hover":
    off = rng.uniform(-0.6, 0.6, 2)
    start_pos = world.TARGET + np.array([off[0], off[1], world.PIPE_H + p.gripper.dock_height + 2.0])
W = world.build(p, env=args.env, start=args.start, start_pos=start_pos)
cam = RenderedCamera(W["robot"]["camera"], p.camera.width, p.camera.height) if args.vision == "render" else None
rt = sim.Runtime("/World/avm", "/World/station/valve", p.physics_dt, p)
avm = AVM(rt, p, rng=rng, nav_errors=True, wind_scale=args.wind)
if args.start == "home":   # settle on the home pipe with motors off
    for _ in range(int(0.6 / p.physics_dt)):
        avm.step(motors=False)

loc = MarkerLocalizer(p, W["station"]["markers"])
synth = SyntheticMarkerSensor(p, W["target"] + np.array([0, 0, 0.0085]), rng)
stats = dict(frames=0, fixes=0)


def vision(t):
    if args.vision == "render":
        img = cam.read()
        stats["frames"] += 1
        if img is None:
            return None
        m = loc.estimate(img, avm.R)
    else:
        m = synth.estimate(avm.p_true, avm.R)
    if m is not None:
        stats["fixes"] += 1
    return m


m = Mission(avm, W["dock"], 0.0, args.strategy, vision_fn=vision,
            home=W["home_dock"] if args.start == "home" else None, n_turns=args.turns, stop_after=args.stop_after)
t0 = time.time()
while avm.t < args.tmax and m.phase not in ("DONE", "FAILED"):
    m.tick()
wall = time.time() - t0
res = dict(args=vars(args), result=m.result, events=m.events, sim_time=avm.t, wall=wall, energy_J=avm.energy, **stats)
print(json.dumps({k: res[k] for k in ("result", "events", "sim_time", "wall", "frames", "fixes")}, default=float))
out = args.out or os.path.join(os.path.dirname(__file__), "..", "results", "missions",
                               f"{args.strategy}_{args.vision}_s{args.seed}.json")
os.makedirs(os.path.dirname(out), exist_ok=True)
json.dump(dict(**res, log=m.log), open(out, "w"), default=float)
app.close()
