"""Render the simulation clips used in the paper video / project page.

Pass 1 simulates one complete mission (proposed strategy, rendered AprilTag vision) in the industrial
scene and records the full articulation state at 30 Hz (plus the onboard camera stream).
Pass 2 replays the recorded states through cinematic 1080p cameras (RTX real-time renderer) and pipes
frames straight into ffmpeg.  Output: $AVM_MEDIA_DIR, else ../media/sim_clips if ../media exists,
else results/clips (override with --out).  ffmpeg: $FFMPEG, ../tools/ffmpeg, or ffmpeg on PATH.
  ~/isaacsim/python.sh scripts/render_clips.py [--clips all|wide,chase,...] [--flip]
"""
import argparse, json, os, sys, math, shutil, subprocess, time
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(HERE)
ROOT = os.path.dirname(SRC)
sys.path.insert(0, SRC)
DEFAULT_OUT = os.environ.get("AVM_MEDIA_DIR") or (os.path.join(ROOT, "media", "sim_clips")
                                                  if os.path.isdir(os.path.join(ROOT, "media"))
                                                  else os.path.join(SRC, "results", "clips"))


def find_ffmpeg():
    for c in (os.environ.get("FFMPEG"), os.path.join(ROOT, "tools", "ffmpeg"), shutil.which("ffmpeg")):
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    sys.exit("render_clips: ffmpeg not found (set FFMPEG=/path/to/ffmpeg or put ffmpeg on PATH)")


FFMPEG = find_ffmpeg()
ap = argparse.ArgumentParser()
ap.add_argument("--clips", default="all")
ap.add_argument("--seed", type=int, default=3)
ap.add_argument("--res", default="1920x1080")
ap.add_argument("--subframes", type=int, default=6)
ap.add_argument("--flip", action="store_true", help="render the bench flip-test clip instead")
ap.add_argument("--out", default=DEFAULT_OUT)
args = ap.parse_args()
from avm import sim
app = sim.launch(headless=True)
import numpy as np, cv2
import omni.replicator.core as rep
from pxr import UsdGeom, Gf
from avm.params import Params
from avm import world, usd_utils as U
from avm.vehicle import AVM
from avm.mission import Mission
from avm.perception import MarkerLocalizer, RenderedCamera

W_, H_ = map(int, args.res.split("x"))
FPS = 30
os.makedirs(args.out, exist_ok=True)
p = Params()


def writer(name):
    path = os.path.join(args.out, name)
    cmd = [FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W_}x{H_}", "-r", str(FPS),
           "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", path]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE), path


def look(cam, eye, target, focal=24.0):
    eye, target = np.array(eye, float), np.array(target, float)
    f = target - eye
    f /= np.linalg.norm(f)
    r = np.cross(f, [0, 0, 1.0])
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    U.set_xform(cam.GetPrim(), eye, U.quat_from_matrix(np.stack([r, u, -f], axis=1)))
    cam.GetFocalLengthAttr().Set(focal)


def make_cam(stage, path):
    cam = UsdGeom.Camera.Define(stage, path)
    cam.CreateFocalLengthAttr(24.0)
    cam.CreateHorizontalApertureAttr(36.0)
    cam.CreateVerticalApertureAttr(36.0 * H_ / W_)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.03, 1000))
    cam.CreateFStopAttr(0.0)
    return cam


def hud(img, lines, org=None, scale=0.85):
    """Small right-aligned status text (top-right), leaving the top-left tag and lower third to the editor."""
    for i, t in enumerate(lines):
        (tw, th), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_DUPLEX, scale, 2)
        x = img.shape[1] - 40 - tw if org is None else org[0]
        y = (56 if org is None else org[1]) + i * int(th * 1.9)
        cv2.putText(img, t, (x, y), cv2.FONT_HERSHEY_DUPLEX, scale, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(img, t, (x, y), cv2.FONT_HERSHEY_DUPLEX, scale, (255, 255, 255), 2, cv2.LINE_AA)
    return img


# =====================================================================================================
if args.flip:
    import omni.physics.tensors as tensors
    import isaacsim.core.experimental.utils.stage as stage_utils
    from isaacsim.core.simulation_manager import SimulationManager
    from pxr import UsdLux
    from avm import usd_robot, gripper_geom as GG
    from avm.flight import quat_to_R
    stage = sim.new_stage(p.physics_dt)
    from avm.usd_env import build_industrial
    build_industrial(stage, p)
    pvc = U.physics_material(stage, "/World/PhysMat/pvc", 0.2, 0.2)
    zc = 0.75
    grey = U.preview_material(stage, "/World/Looks/pvc", (0.25, 0.27, 0.30), 0.0, 0.5)
    U.capsule(stage, "/World/benchpipe", (-0.5, 0, zc), (0.5, 0, zc), p.gripper.pipe_radius, mat=grey, collide=True,
              phys_mat=pvc)
    wood = U.preview_material(stage, "/World/Looks/wood", (0.55, 0.38, 0.22), 0.0, 0.7)
    for xs in (-0.45, 0.45):
        U.box(stage, f"/World/bench_{'w' if xs < 0 else 'e'}", (xs, 0, (zc - 0.045) / 2), (0.08, 0.3, zc - 0.045),
              mat=wood, collide=True)
    rig = usd_robot.build_clamp_rig(stage, "/World/rig", p, pos=(0, 0, zc + 0.045 + GG.SADDLE_BELOW_PIN * 1e-3 + 0.003))
    SimulationManager.set_physics_sim_device("cpu")
    SimulationManager.set_physics_dt(p.physics_dt)
    SimulationManager.initialize_physics()
    view = tensors.create_simulation_view("numpy", stage_id=stage_utils.get_stage_id(stage), backend="physx")
    view.set_subspace_roots("/")
    mount = view.create_rigid_body_view(["/World/rig/mount"])
    cam = make_cam(stage, "/World/cam_flip")
    look(cam, (0.62, -0.78, 1.12), (0.0, 0.06, 0.98), 30.0)
    rp = rep.create.render_product(cam.GetPath().pathString, (W_, H_))
    an = rep.AnnotatorRegistry.get_annotator("rgb")
    an.attach([rp])
    rep.orchestrator.set_capture_on_play(False)
    proc, path = writer("sim_flip_test.mp4")
    lever, h_load, W = np.array(rig["lever_tip"]), rig["h_load"], 1.5
    t, F, flipped, frames, t_flip = 0.0, 0.0, False, 0, None
    steps_per_frame = int(round(1 / FPS / p.physics_dt))           # real time
    while frames < 7 * FPS:
        for _ in range(steps_per_frame):
            tf = mount.get_transforms()
            R = quat_to_R(tf[0, 3:7])
            wl = float(np.clip((t - 0.5) / 1.0, 0, 1))
            if t > 2.0 and not flipped:
                F += 1.2 * p.physics_dt
                if abs(math.degrees(math.atan2(R[2, 1], R[2, 2]))) > 6:
                    flipped, t_flip = True, t
            pl, pv = tf[0, :3] + R @ np.array([0, 0, h_load]), tf[0, :3] + R @ lever
            f_lev = np.array([0, 0, -F if not flipped else 0.0])
            mount.apply_forces_and_torques_at_position(
                np.array([[0, 0, -wl * W * 9.81 + f_lev[2]]], np.float32),
                np.array([np.cross(pv - pl, f_lev)], np.float32), np.array([pl], np.float32),
                np.array([0], np.int32), True)
            SimulationManager.step(steps=1)
            t += p.physics_dt
        rep.orchestrator.step(rt_subframes=args.subframes, delta_time=0.0, pause_timeline=False)
        img = np.ascontiguousarray(an.get_data()[..., :3])
        img = hud(img, ["BENCH FLIP TEST (replica of the hardware test)", f"W = {W:.1f} kg   lever force = {F:5.2f} N",
                        f"torque = {F * 0.377 * 1000:6.0f} N mm" + ("   -> FLIP" if flipped else "")])
        proc.stdin.write(img.tobytes())
        frames += 1
    proc.stdin.close(); proc.wait()
    print("wrote", path, "flip at", t_flip)
    app.close()
    sys.exit(0)

# =====================================================================================================
# Pass 1: simulate + record
Wd = world.build(p, env="industrial", start="home")
stage = Wd["stage"]
onboard = RenderedCamera(Wd["robot"]["camera"], p.camera.width, p.camera.height)
rt = sim.Runtime("/World/avm", "/World/station/valve", p.physics_dt, p)
rng = np.random.default_rng(args.seed)
avm = AVM(rt, p, rng=rng, nav_errors=True, wind_scale=0.3)
for _ in range(int(0.6 / p.physics_dt)):
    avm.step(motors=False)
loc = MarkerLocalizer(p, Wd["station"]["markers"])
last = {"img": None, "est": None}


def vision(t):
    img = onboard.read()
    m = None if img is None else loc.estimate(img, avm.R)
    last["img"], last["est"] = img, m
    return m


mis = Mission(avm, Wd["dock"], 0.0, "proposed", vision_fn=vision, home=Wd["home_dock"], n_turns=2.0)
rec, onboard_frames = [], []
next_rec, t0 = 0.0, time.time()
while avm.t < 60 and mis.phase not in ("DONE", "FAILED"):
    mis.tick()
    if avm.t >= next_rec:
        next_rec += 1.0 / FPS
        tf = rt.robot.get_root_transforms()[0].copy()
        rec.append(dict(t=avm.t, phase=mis.phase, root=tf, dof=rt.dof_pos().copy(),
                        valve=float(rt.valve.get_dof_positions()[0][0]), p=avm.p_true.copy()))
        if mis.phase in ("ACQUIRE", "DESCEND", "TOUCHDOWN"):
            img = onboard.read()
            if img is not None:
                loc.detect(img)
                v = loc.draw(img)
                est = loc.estimate(img, avm.R)
                onboard_frames.append((avm.t, v, est, mis.phase, avm.p_true.copy()))
print("mission", mis.result, "events", mis.events, f"wall {time.time() - t0:.0f}s", flush=True)
ev = {ph: t for t, ph in mis.events}
T_END = rec[-1]["t"]
json.dump(dict(result=mis.result, events=mis.events), open(os.path.join(args.out, "render_mission_events.json"), "w"),
          default=float)

# onboard clip (from recorded frames)
want = args.clips.split(",") if args.clips != "all" else ["wide", "chase", "onboard", "touchdown", "valve", "release"]
if "onboard" in want and onboard_frames:
    proc, path = writer("sim_onboard_aruco.mp4")
    sel = [f for f in onboard_frames if f[0] >= ev.get("DESCEND", 0) - 1.0][: 7 * FPS]
    for (t, img, est, ph, ptrue) in sel:
        canvas = np.full((H_, W_, 3), 12, np.uint8)
        big = cv2.resize(img, (1440, 1080), interpolation=cv2.INTER_LINEAR)
        canvas[:, 240:1680] = big
        lines = ["ONBOARD DOWNWARD CAMERA (RTX) + AprilTag 36h11", f"phase: {ph}"]
        if est is not None and est["n"] >= 2 and est["reproj"] <= 2.5:
            e = (est["p"] - ptrue) * 1000
            lines.append(f"markers: {est['n']}   fix error: {np.linalg.norm(e[:2]):4.1f} mm")
        elif est is not None:
            lines.append(f"markers: {est['n']}   weak fix -> gated by the fusion")
        else:
            lines.append("no marker fix")
        hud(canvas, lines, org=(260, 120))
        proc.stdin.write(canvas.tobytes())
    proc.stdin.close(); proc.wait()
    print("wrote", path, flush=True)

# Pass 2: replay through cinematic cameras
cam = make_cam(stage, "/World/cam_cine")
rp = rep.create.render_product(cam.GetPath().pathString, (W_, H_))
an = rep.AnnotatorRegistry.get_annotator("rgb")
an.attach([rp])
idx = np.arange(1, dtype=np.int32)
dock = Wd["dock"]
times = np.array([r["t"] for r in rec])


def state_at(t):
    return rec[int(np.clip(np.searchsorted(times, t), 0, len(rec) - 1))]


def apply(r):
    rt.robot.set_root_transforms(r["root"][None, :].astype(np.float32), idx)
    rt.robot.set_root_velocities(np.zeros((1, 6), np.float32), idx)
    rt.robot.set_dof_positions(r["dof"][None, :].astype(np.float32), idx)
    rt.robot.set_dof_velocities(np.zeros((1, len(r["dof"])), np.float32), idx)
    rt.robot.set_dof_position_targets(r["dof"][None, :].astype(np.float32), idx)
    rt.valve.set_dof_positions(np.array([[r["valve"]]], np.float32), idx)
    rt.valve.set_dof_velocities(np.zeros((1, 1), np.float32), idx)
    rt.SM.step(steps=1)


def render_clip(name, t_start, duration, cam_fn, speed=1.0, label=None):
    proc, path = writer(name)
    n = int(duration * FPS)
    for k in range(n):
        t = t_start + k / FPS * speed
        r = state_at(t)
        apply(r)
        eye, tgt, focal = cam_fn(t, r, k / max(n - 1, 1))
        look(cam, eye, tgt, focal)
        rep.orchestrator.step(rt_subframes=args.subframes, delta_time=0.0, pause_timeline=False)
        img = np.ascontiguousarray(an.get_data()[..., :3])
        if label:
            hud(img, [label(t, r)])
        proc.stdin.write(img.tobytes())
    proc.stdin.close(); proc.wait()
    print("wrote", path, flush=True)


lab = lambda t, r: f"t = {t:5.1f} s   {r['phase']}"
if "wide" in want:
    sp = T_END / 8.0
    render_clip("sim_wide_mission.mp4", 0.0, 8.0,
                lambda t, r, a: ((-6.0 + 2.5 * a, -5.2 + 0.6 * a, 3.0 - 0.6 * a), (-2.2 + 2.2 * a, 0.7, 1.0), 26.0),
                speed=sp, label=lambda t, r: f"{sp:.1f}x   {r['phase']}")
if "chase" in want:
    ts = ev.get("TRANSIT", 2.0)
    render_clip("sim_approach_chase.mp4", ts, 6.5,
                lambda t, r, a: (r["p"] + np.array([-2.4, -1.4, 0.9]), r["p"] + np.array([0.6, 0.3, -0.2]), 22.0),
                label=lab)
if "touchdown" in want:
    td = ev.get("TOUCHDOWN", 10.0)
    render_clip("sim_touchdown_lock_closeup.mp4", td - 2.0, 7.0,
                lambda t, r, a: ((1.55, -0.30, 0.86), (0.0, 0.0, 0.80), 26.0), label=lab)
if "valve" in want:
    te = ev.get("ENGAGE", 12.0)
    render_clip("sim_valve_turn_closeup.mp4", te - 0.8, 8.0,
                lambda t, r, a: ((0.62 - 0.1 * a, -0.55, 0.98), (0.0, 0.0, 0.70), 32.0), speed=0.5,
                label=lambda t, r: f"0.5x   {r['phase']}   valve {abs(r['valve']) / (2 * math.pi):4.2f} turns")
if "release" in want:
    tr = ev.get("RELEASE", 20.0)
    lift = next((x["t"] for x in rec if x["t"] > tr and x["p"][2] > dock[2] + 0.01), tr + 1.5)
    render_clip("sim_release_takeoff.mp4", lift - 4.0, 10.0,
                lambda t, r, a: ((1.9, -3.2, 1.25), (0.0, 0.0, 1.15), 28.0), label=lab)
app.close()
