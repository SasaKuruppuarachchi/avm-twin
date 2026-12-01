"""Experiment 3 - terminal-guidance Monte Carlo (simulation; rendered camera + OpenCV AprilTag 36h11).

For every strategy (gnss / baseline / funnel / proposed) and seed: the vehicle starts hovering 2 m above
the docking pose with a random horizontal offset (+-0.6 m), a random GNSS/INS bias (sigma 0.25 m, as
reported for the prototype's navigation), and wind gusts. The mission runs until lock or failure.
Recorded: touchdown position error (first contact), lock success, go-arounds, time to lock, vision stats.
  ~/isaacsim/python.sh scripts/exp3_landing_mc.py --n 20 [--strategies gnss,baseline,funnel,proposed]
"""
import argparse, json, os, sys, time, math
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=20)
ap.add_argument("--strategies", default="gnss,baseline,funnel,proposed,proposed_rpi")
ap.add_argument("--vision", default="render", choices=["render", "synthetic"])
ap.add_argument("--env", default="industrial", choices=["basic", "industrial"])
ap.add_argument("--wind", type=float, default=0.6)
ap.add_argument("--seed0", type=int, default=100)
ap.add_argument("--seeds", default=None, help="explicit comma-separated seeds (overrides --n/--seed0)")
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
W = world.build(p, env=args.env, start="pos", start_pos=(0, 0, 3.0))
cam = RenderedCamera(W["robot"]["camera"], p.camera.width, p.camera.height) if args.vision == "render" else None
rt = sim.Runtime("/World/avm", "/World/station/valve", p.physics_dt, p)
loc = MarkerLocalizer(p, W["station"]["markers"])
dock = W["dock"]
for _ in range(5):            # renderer warm-up
    if cam is not None:
        cam.read()
# ablation configurations. "proposed_rpi" = the time-aligned capture-gated guidance with the prototype's
# RPi vision pipeline (4 Hz, 0.45 s latency); the rpi_no* variants remove one component each; *_ga give the
# hardware algorithms the same lock-verified go-around.
RPI = dict(rate=4.0, latency=0.45)
CONFIGS = {
    "proposed_rpi": ("proposed", dict(RPI)),
    "rpi_noalign": ("proposed", dict(RPI, ablate=("noalign",))),
    "rpi_nogate": ("proposed", dict(RPI, ablate=("nogate",))),
    "rpi_nofunnel": ("proposed", dict(RPI, ablate=("nofunnel",))),
    "rpi_nogoaround": ("proposed", dict(RPI, goaround=False)),
    "baseline_ga": ("baseline", dict(goaround=True)),
    "funnel_ga": ("funnel", dict(goaround=True)),
}
results = []
t_all = time.time()
for strat in args.strategies.split(","):
    seeds = [int(x) for x in args.seeds.split(",")] if args.seeds else [args.seed0 + i for i in range(args.n)]
    for seed in seeds:                            # same seeds (initial conditions, bias, wind) for every strategy
        rng = np.random.default_rng(seed)
        off = rng.uniform(-0.6, 0.6, 2)
        start = dock + np.array([off[0], off[1], 2.0 + p.gripper.slider_travel])
        rt.reset_robot(start, 0.0)
        avm = AVM(rt, p, rng=rng, nav_errors=True, wind_scale=args.wind)
        synth = SyntheticMarkerSensor(p, W["target"] + np.array([0, 0, 0.0085]), np.random.default_rng(seed + 7))
        st = dict(frames=0, fixes=0)

        def vision(t, avm=avm, st=st, synth=synth):
            st["frames"] += 1
            if cam is not None:
                img = cam.read()
                m = None if img is None else loc.estimate(img, avm.R)
            else:
                m = synth.estimate(avm.p_true, avm.R)
            st["fixes"] += m is not None
            return m

        base, kw = CONFIGS.get(strat, (strat, {}))
        m = Mission(avm, dock, 0.0, base, vision_fn=vision, home=None, stop_after="lock", **kw)
        # hover-start: hold the start pose briefly (nav estimate) before the terminal phase begins
        t0 = time.time()
        while avm.t < 45.0 and m.phase not in ("DONE", "FAILED"):
            m.tick()
        r = dict(strategy=strat, seed=seed, start_offset=off.tolist(), **m.result, events=m.events,
                 t_end=avm.t, wall=time.time() - t0, **st, nav_bias=avm.nav.bias.tolist())
        r.setdefault("locked", False)
        results.append(r)
        print(f"{strat:9s} seed={seed} locked={r['locked']} td=({r.get('td_err_x', float('nan'))*1000:+.0f},"
              f"{r.get('td_err_y', float('nan'))*1000:+.0f}) mm  attempts={1 + r.get('failed_attempts', 0) if r['locked'] else r.get('failed_attempts', 0)}"
              f"  t={avm.t:.1f}s fixes={st['fixes']}/{st['frames']} wall={r['wall']:.1f}s", flush=True)
out = args.out or os.path.join(os.path.dirname(__file__), "..", "results", f"exp3_landing_{args.vision}.json")
json.dump(dict(args=vars(args), trials=results, wall=time.time() - t_all), open(out, "w"), indent=1, default=float)
app.close()
