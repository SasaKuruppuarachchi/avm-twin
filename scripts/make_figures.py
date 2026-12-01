#!/usr/bin/env python3
"""Paper figures + LaTeX macros from the simulation result JSONs (no Isaac Sim needed).

Reads   results/exp1_flip.json, exp2_capture.json, exp3_landing_render.json, exp4_docked.json,
        exp4_hover.json, exp4b_capacity.json, mission_full.json (fallback: missions/proposed_*.json)
Writes  results/figures/{flip_validation,capture_envelope,landing_mc,hover_vs_docked,mission_timeline}.{pdf,png}
        results/figures/fig_{landing_mc,capture_envelope,hover_vs_docked}.png      (video pipeline)
        results/results.tex                                                          (LaTeX macros)
Optional external targets (skipped when unavailable; env var overrides the sibling-dir default):
        $AVM_WEB_DIR   (../project-page/assets/img)   results_{landing_mc,capture_envelope,hover_vs_docked}.png
        $AVM_PAPER_DIR (../ol-paper-aerial-valve-manipulator/figures/sim)   *.pdf + results.tex
        $AVM_MEDIA_DIR (../media/sim_clips, else results/clips)   sim_landing_mc_overlay.mp4
                       (needs ffmpeg: $FFMPEG, ../tools/ffmpeg or ffmpeg on PATH)

Only matplotlib + numpy + json. Runs with Isaac Sim's python.sh or any venv:
  ~/isaacsim/python.sh scripts/make_figures.py [--no-video] [--no-copy]
A missing input file skips the figure that needs it (with a warning); its macros stay \\tbd{...}.
"""
from __future__ import annotations

import argparse
import glob
import io
import json
import math
import os
import shutil
import subprocess
import sys
import warnings

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Circle, Patch, Rectangle  # noqa: E402

# ---------------------------------------------------------------------------------------------
# paths
SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(SRC)
RES = os.path.join(SRC, "results")
FIG = os.path.join(RES, "figures")
# Optional external targets (paper sources, project web page, video media). Each can be set with an
# environment variable; otherwise the sibling directory next to this repo is used when it exists.
# When a target is unavailable the copy is skipped, so a fresh clone only writes inside results/.
PAPER = os.environ.get("AVM_PAPER_DIR") or os.path.join(ROOT, "ol-paper-aerial-valve-manipulator", "figures", "sim")
WEB = os.environ.get("AVM_WEB_DIR") or os.path.join(ROOT, "project-page", "assets", "img")
MEDIA = os.environ.get("AVM_MEDIA_DIR") or (os.path.join(ROOT, "media", "sim_clips")
                                            if os.path.isdir(os.path.join(ROOT, "media"))
                                            else os.path.join(RES, "clips"))


def _find_ffmpeg():
    cand = [os.environ.get("FFMPEG"), os.path.join(ROOT, "tools", "ffmpeg"), shutil.which("ffmpeg")]
    for c in cand:
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    return os.environ.get("FFMPEG") or "ffmpeg"


FFMPEG = _find_ffmpeg()

# ---------------------------------------------------------------------------------------------
# style: validated categorical slots 1-3 (blue, orange, aqua; all-pairs CVD dE >= 12.6) + a neutral
# grey for the "no vision" reference. Every series also has its own marker shape, so identity
# survives greyscale printing and colour-vision deficiency (secondary encoding).
INK, INK2 = "#191919", "#666666"
GRIDC, AXISC = "#e7e7e7", "#9a9a9a"
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#8c8c8c"
NAVY = "#0f4a96"  # darker step of the same blue ramp: "proposed @ RPi latency" ablation (own marker shape)
FAILC = "#ececec"
SURF = "#ffffff"

# entity -> colour is fixed across all figures: blue = proposed / docked / simulation,
# orange = conventional alternative (baseline guidance, hover), aqua = funnel, grey = GNSS only,
# navy (darker blue + plus marker) = proposed guidance with the prototype's RPi vision latency.
# Labels match the paper; A and B are the two hardware (HW) landing algorithms.
STRAT = {  # name: (label, colour, marker)
    "gnss": ("GNSS/INS only", GREY, "D"),
    "baseline": ("A: goto + steps (HW)", ORANGE, "^"),
    "funnel": ("B: error funnel (HW)", AQUA, "s"),
    "proposed": ("TACG (ours)", BLUE, "o"),
    "proposed_rpi": ("TACG @ RPi latency", NAVY, "P"),
}
STRAT_ORDER = ["gnss", "baseline", "funnel", "proposed", "proposed_rpi"]
STRAT_TICK = {  # two-line tick labels for the bar panel
    "gnss": "GNSS/INS\nonly", "baseline": "A: goto\n+ steps\n(HW)", "funnel": "B: error\nfunnel\n(HW)",
    "proposed": "TACG\n(ours)", "proposed_rpi": "TACG\n@ RPi\nlatency",
}
MODE = {"hover": ("Hover (free flight)", ORANGE, "s"), "docked": ("Docked (rotors off)", BLUE, "o")}

COL1, COL2 = 3.5, 7.16  # IEEE single / double column width (in)
HW_ARUCO_D = 0.23        # m, prototype AprilTag landing circle (algorithm A)
HW_ARUCO_D0 = 0.43       # m, before tuning
HW_AUTO_PIPE_N = 25      # fully autonomous hardware pipe-landing attempts (ArduPilot GNSS position hold)
HW_AUTO_PIPE_LOCK = 2    # of which landed and locked (authors' flight log / video)


def set_style():
    fams = ["Liberation Sans", "Nimbus Sans", "Arial", "Helvetica", "DejaVu Sans"]
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": fams, "font.size": 8,
        "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 7, "legend.frameon": False, "legend.handlelength": 1.6,
        "axes.edgecolor": AXISC, "axes.linewidth": 0.6, "axes.labelcolor": INK,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRIDC, "grid.linewidth": 0.5, "grid.linestyle": "-",
        "axes.axisbelow": True, "xtick.color": INK2, "ytick.color": INK2,
        "xtick.labelcolor": INK, "ytick.labelcolor": INK,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
        "ytick.major.size": 2.5, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
        "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
        "lines.linewidth": 1.1, "lines.markersize": 4, "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round", "text.color": INK,
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 200, "figure.dpi": 100,
        "figure.constrained_layout.h_pad": 0.02, "figure.constrained_layout.w_pad": 0.02,
    })


def warn(msg):
    print(f"[make_figures] WARNING: {msg}", file=sys.stderr, flush=True)


def info(msg):
    print(f"[make_figures] {msg}", flush=True)


def load(name, fallbacks=()):
    for n in (name, *fallbacks):
        p = os.path.join(RES, n)
        hits = sorted(glob.glob(p)) if any(c in n for c in "*?") else ([p] if os.path.exists(p) else [])
        for h in hits:
            try:
                with open(h) as f:
                    d = json.load(f)
                if n != name:
                    warn(f"{name} missing, using {os.path.relpath(h, RES)}")
                return d, h
            except (OSError, ValueError) as e:
                warn(f"cannot read {h}: {e}")
    warn(f"{name} not found, skipping what depends on it")
    return None, None


def plain_log(ax, axis="y"):
    """Log axis with plain decimal tick labels (0.01, 1, 100) instead of 10^n mathtext."""
    fmt = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def panel_label(ax, s, title="", **_):
    ax.set_title(f"{s} {title}".strip(), loc="left", fontsize=8, color=INK, pad=3)


SAVED = []


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    pdf, png = os.path.join(FIG, name + ".pdf"), os.path.join(FIG, name + ".png")
    fig.savefig(pdf)
    fig.savefig(png, dpi=200, facecolor=SURF)
    SAVED.append((name, fig))
    info(f"wrote {os.path.relpath(pdf, SRC)} (+png)")


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0, 0.0
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, max(0.0, c - h), min(1.0, c + h)


# ---------------------------------------------------------------------------------------------
# model parameters (pure-python dataclasses; never touches Isaac Sim)
def model_params():
    try:
        sys.path.insert(0, SRC)
        from avm.params import Params  # noqa: WPS433
        return Params()
    except Exception as e:  # pragma: no cover
        warn(f"cannot import avm.params ({e}); using built-in defaults")
        return None


# =============================================================================================
# Exp. 1 - flip test
def analyse_flip(d):
    crit = [c for c in d.get("crit", []) if c]
    W = np.array([c["W"] for c in crit], float)
    T = np.array([c["torque_Nmm"] for c in crit], float)
    o = np.argsort(W)
    W, T = W[o], T[o]
    hw = {float(k): float(v) for k, v in d.get("hw", {}).items()}
    hwW = np.array(sorted(hw))
    hwT = np.array([hw[w] for w in hwW])
    simAt = np.interp(hwW, W, T) if len(W) else np.full(len(hwW), np.nan)
    err = simAt - hwT
    return dict(W=W, T=T, hwW=hwW, hwT=hwT, simAt=simAt, err=err,
                rmse=float(np.sqrt(np.mean(err ** 2))), relerr=err / hwT * 100,
                params=d.get("params", {}))


def fig_flip(F):
    fig, ax = plt.subplots(figsize=(COL1, 2.35), layout="constrained")
    w0, w1 = F["hwW"].min(), F["hwW"].max()
    wb = np.linspace(w0, w1, 50)
    tb = np.interp(wb, F["hwW"], F["hwT"])
    ax.fill_between(wb, 0.85 * tb, 1.15 * tb, color="#dcdcdc", lw=0, zorder=1)
    ax.plot(F["W"], F["T"], "-o", color=BLUE, ms=4, mec=SURF, mew=0.6, zorder=3)
    ax.plot(F["hwW"], F["hwT"], "D", color=INK, ms=4.5, mec=SURF, mew=0.6, zorder=4, ls="none")
    for w, t in zip(F["hwW"], F["hwT"]):
        ax.annotate(f"{t:.0f}", (w, t), xytext=(-4, 4), textcoords="offset points", ha="right",
                    fontsize=6.5, color=INK)
    ax.set_xlabel("Vertical load W (kg)")
    ax.set_ylabel("Flip torque (N mm)")
    ax.set_xlim(F["W"].min() - 0.1 if len(F["W"]) else 0.4, (F["W"].max() if len(F["W"]) else 2.5) + 0.1)
    lo = min(F["T"].min() if len(F["T"]) else 1e9, 0.85 * F["hwT"].min())
    hi = max(F["T"].max() if len(F["T"]) else 0, 1.15 * F["hwT"].max())
    ax.set_ylim(100 * math.floor(lo / 100 - 0.5), 100 * math.ceil(hi / 100 + 0.3))
    handles = [Line2D([], [], color=BLUE, marker="o", mec=SURF, mew=0.6, ms=4, label="Simulation"),
               Line2D([], [], color=INK, marker="D", ls="none", mec=SURF, mew=0.6, ms=4.5,
                      label="Hardware bench test"),
               Patch(color="#dcdcdc", label="Hardware ±15 %")]
    ax.legend(handles=handles, loc="upper left", borderaxespad=0.2)
    k = int(np.argmax(np.abs(F["relerr"])))
    ax.text(0.98, 0.04, f"RMSE {F['rmse']:.0f} N mm\nmax. error {abs(F['relerr'][k]):.0f} % "
            f"(W = {F['hwW'][k]:.1f} kg)", transform=ax.transAxes, ha="right", va="bottom",
            fontsize=7, color=INK, bbox=dict(boxstyle="round,pad=0.3", fc=SURF, ec=AXISC, lw=0.5))
    save(fig, "flip_validation")


# =============================================================================================
# Exp. 2 - capture envelope
def analyse_capture(d, thresh=0.9):
    tr = d.get("trials", [])
    dys = sorted({round(t["dy"], 6) for t in tr})
    yaws = sorted({round(t["yaw"], 6) for t in tr})
    R = np.full((len(yaws), len(dys)), np.nan)
    for j, yw in enumerate(yaws):
        for i, dy in enumerate(dys):
            s = [bool(t["success"]) for t in tr if round(t["dy"], 6) == dy and round(t["yaw"], 6) == yw]
            if s:
                R[j, i] = np.mean(s)
    ok = np.nan_to_num(R) >= thresh
    dys_a = np.array(dys)
    i0 = int(np.argmin(np.abs(dys_a)))
    half = []  # symmetric contiguous half-width around dy = 0, per yaw (NaN if dy=0 fails)
    for j in range(len(yaws)):
        if not ok[j, i0]:
            half.append(np.nan)
            continue
        a = i0
        while a - 1 >= 0 and ok[j, a - 1]:
            a -= 1
        b = i0
        while b + 1 < len(dys) and ok[j, b + 1]:
            b += 1
        half.append(min(-dys_a[a], dys_a[b]))
    half = np.array(half)
    yaw_ok = [yaws[j] for j in range(len(yaws)) if np.isfinite(half[j])]
    cap_yaw = 0.0
    for j in range(len(yaws)):  # contiguous from yaw 0
        if np.isfinite(half[j]):
            cap_yaw = yaws[j]
        else:
            break
    # islands: successes outside the central window of their row
    islands = []
    for j in range(len(yaws)):
        h = half[j] if np.isfinite(half[j]) else -1
        for i in range(len(dys)):
            if ok[j, i] and abs(dys_a[i]) > h + 1e-9:
                islands.append((dys_a[i], yaws[j]))
    step = float(np.median(np.diff(dys_a))) if len(dys) > 1 else 0.0075
    ystep = float(np.median(np.diff(yaws))) if len(yaws) > 1 else 5.0
    return dict(dys=dys_a, yaws=np.array(yaws), R=R, ok=ok, half=half, cap_lat=half[0] if len(half) else np.nan,
                cap_yaw=cap_yaw, islands=islands, n=len(tr), step=step, ystep=ystep,
                vz=d.get("params", {}).get("vz"), yaw_ok=yaw_ok)


def fig_capture(C):
    fig, ax = plt.subplots(figsize=(COL1, 2.55), layout="constrained")
    dy_mm, yaws = C["dys"] * 1000, C["yaws"]
    sx, sy = C["step"] * 1000, C["ystep"]
    for j, yw in enumerate(yaws):
        for i, x in enumerate(dy_mm):
            r = C["R"][j, i]
            if not np.isfinite(r):
                continue
            col = matplotlib.colors.to_rgb(FAILC) if r < 0.5 else matplotlib.colors.to_rgb(BLUE)
            if 0 < r < 1:  # partial success: blend (only if several trials per cell)
                col = tuple(np.array(matplotlib.colors.to_rgb(FAILC)) * (1 - r) +
                            np.array(matplotlib.colors.to_rgb(BLUE)) * r)
            ax.add_patch(Rectangle((x - sx / 2, yw - sy / 2), sx, sy, fc=col, ec=SURF, lw=0.7, zorder=2))
    # central capture window outline (contiguous around dy = 0)
    for j, yw in enumerate(yaws):
        h = C["half"][j]
        if np.isfinite(h):
            ax.add_patch(Rectangle((-h * 1000 - sx / 2, yw - sy / 2), 2 * h * 1000 + sx, sy, fc="none",
                                   ec=INK, lw=0.9, zorder=3))
    gx0, gx1 = dy_mm.min() - sx / 2, dy_mm.max() + sx / 2
    top = yaws.max() + sy / 2
    r_hw = HW_ARUCO_D / 2 * 1000
    xl = max(r_hw + 20, gx1 + 10)
    ax.set_xlim(-xl, xl)
    y_win, y_hw = top + 2.6, top + 7.4
    ax.set_ylim(yaws.min() - sy / 2, top + 10.5)
    # pipe width reference (90 mm) as short ticks below the grid is implicit; brackets above:
    def bracket(x0, x1, y, txt, col):
        ax.annotate("", (x0, y), (x1, y), arrowprops=dict(arrowstyle="|-|,widthA=0.25,widthB=0.25",
                                                          lw=0.7, color=col, shrinkA=0, shrinkB=0))
        ax.text(0, y + 0.6, txt, ha="center", va="bottom", fontsize=6.5, color=INK)
    h0 = C["cap_lat"] * 1000 if np.isfinite(C["cap_lat"]) else 0
    bracket(-h0, h0, y_win, f"capture window ±{h0:.1f} mm", INK)
    bracket(-r_hw, r_hw, y_hw, f"hardware AprilTag landing precision Ø{HW_ARUCO_D * 100:.0f} cm (±{r_hw:.0f} mm)", INK2)
    for s in (-1, 1):
        ax.plot([s * r_hw] * 2, [yaws.min() - sy / 2, y_hw], color=INK2, lw=0.6, ls=(0, (3, 2)), zorder=1)
    ax.set_yticks(yaws)
    ax.set_xticks(np.arange(-100, 101, 50) if xl < 150 else np.arange(-150, 151, 50))
    ax.set_xlabel("Lateral touchdown offset across the pipe dy (mm)")
    ax.set_ylabel("Yaw misalignment (deg)")
    ax.grid(False)
    ax.spines["left"].set_bounds(yaws.min() - sy / 2, top)
    handles = [Patch(fc=BLUE, ec="none", label="locked"), Patch(fc=FAILC, ec="none", label="not locked"),
               Patch(fc="none", ec=INK, lw=0.9, label="central window")]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, handlelength=1.2, columnspacing=1.2)
    save(fig, "capture_envelope")


# =============================================================================================
# Exp. 3 - landing Monte Carlo
def analyse_landing(d, strats=None):
    out = {}
    for s in (strats or STRAT_ORDER):
        tr = [t for t in d.get("trials", []) if t.get("strategy") == s]
        if not tr:
            continue
        ex = np.array([t.get("td_err_x") if t.get("td_err_x") is not None else np.nan for t in tr], float)
        ey = np.array([t.get("td_err_y") if t.get("td_err_y") is not None else np.nan for t in tr], float)
        lk = np.array([bool(t.get("locked")) for t in tr])
        e = np.hypot(ex, ey)
        tl = np.array([t["t_lock"] for t in tr if t.get("locked") and t.get("t_lock") is not None], float)
        ga = np.array([sum(1 for ev in t.get("events", []) if ev[1] == "GOAROUND") for t in tr])
        frames = np.array([t.get("frames", 0) for t in tr], float)
        fixes = np.array([t.get("fixes", 0) for t in tr], float)
        p, lo, hi = wilson(int(lk.sum()), len(tr))
        # valve-ready docking: locked AND final along-pipe offset within the measured turner engagement
        # tolerance (exp4 --xoff sweep: engagement + full turn succeeds up to 45 mm, fails at 55 mm; 40 mm used)
        fx = np.array([abs(t["final_err"][0]) if t.get("final_err") else np.inf for t in tr], float)
        ready = lk & (fx <= 0.040)
        first = lk & np.array([not t.get("failed_attempts") for t in tr])   # locked on the first touchdown
        fin = np.isfinite(e)
        out[s] = dict(n=len(tr), ex=ex, ey=ey, e=e, locked=lk, k=int(lk.sum()), p=p, lo=lo, hi=hi,
                      ready=float(ready.mean()), k_ready=int(ready.sum()), ready_v=ready, first_v=first,
                      first=float(first.mean()), k_first=int(first.sum()),
                      seeds=[t.get("seed") for t in tr],
                      ready_lo=wilson(int(ready.sum()), len(tr))[1], ready_hi=wilson(int(ready.sum()), len(tr))[2],
                      med=float(np.median(e[fin])) if fin.any() else np.nan,
                      mean=float(np.mean(e[fin])) if fin.any() else np.nan,
                      p95=float(np.percentile(e[fin], 95)) if fin.any() else np.nan,
                      across_med=float(np.median(np.abs(ey[fin]))) if fin.any() else np.nan,
                      tlock=float(np.median(tl)) if len(tl) else np.nan,
                      goaround=float(np.mean(ga > 0) * 100),
                      fixrate=float(fixes.sum() / frames.sum() * 100) if frames.sum() > 0 else np.nan)
    return out


# guidance ablation (exp3_ablation_render.json): all at the prototype's RPi vision pipeline (4 Hz, 0.45 s)
ABL_KEYS = {"proposed_rpi": "Full", "rpi_noalign": "NoAlign", "rpi_nogate": "NoGate", "rpi_nofunnel": "NoFunnel",
            "baseline": "A", "funnel": "B", "baseline_ga": "AGa", "funnel_ga": "BGa"}


def mcnemar_p(a, b):
    """Exact two-sided McNemar test for paired binary outcomes a, b (same seeds)."""
    n01 = int(np.sum(a & ~b))
    n10 = int(np.sum(~a & b))
    n = n01 + n10
    if n == 0:
        return 1.0
    k = min(n01, n10)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / 2.0 ** n)


def analyse_ablation(d):
    A = analyse_landing(d, list(ABL_KEYS))
    full = A.get("proposed_rpi")
    for s, D in A.items():
        if full is not None and D["seeds"] == full["seeds"]:
            D["p_lock"] = mcnemar_p(full["locked"], D["locked"])
            D["p_first"] = mcnemar_p(full["first_v"], D["first_v"])
            D["p_ready"] = mcnemar_p(full["ready_v"], D["ready_v"])
    return A


def _scatter_strats(ax, L, scale=1000.0, ms=4.0, clip=None):
    for s in STRAT_ORDER:
        if s not in L:
            continue
        lab, col, mk = STRAT[s]
        D = L[s]
        x, y = D["ex"] * scale, D["ey"] * scale
        for locked in (False, True):
            m = (D["locked"] == locked) & np.isfinite(x)
            if not m.any():
                continue
            ax.plot(x[m], y[m], ls="none", marker=mk, ms=ms, mfc=col if locked else SURF,
                    mec=SURF if locked else col, mew=0.5 if locked else 0.9, zorder=4 if locked else 3)


def _pipe_scene(ax, cap_half, scale=1000.0, extent=1000.0, circles=True, label=True):
    rp = 0.045 * scale
    ax.axhspan(-rp, rp, color="#efefef", lw=0, zorder=0)
    for s in (-1, 1):
        ax.axhline(s * rp, color=AXISC, lw=0.6, zorder=1)
    if np.isfinite(cap_half):
        ax.axhspan(-cap_half * scale, cap_half * scale, color="#cfe2f8", lw=0, zorder=0.5)
    if circles:
        ax.add_patch(Circle((0, 0), HW_ARUCO_D / 2 * scale, fc="none", ec=INK, lw=0.8, ls=(0, (4, 2)), zorder=2))
        ax.add_patch(Circle((0, 0), HW_ARUCO_D0 / 2 * scale, fc="none", ec=INK2, lw=0.6, ls=(0, (1.5, 1.5)), zorder=2))


def fig_landing(L, cap_half):
    fig = plt.figure(figsize=(COL2, 2.95), layout="constrained")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.2, 0.95, 1.45])
    ax1, ax2, ax3 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])
    allx = np.concatenate([np.abs(L[s]["ex"]) for s in L] + [np.abs(L[s]["ey"]) for s in L])
    allx = allx[np.isfinite(allx)]
    lim = max(0.25, math.ceil((allx.max() if len(allx) else 0.3) * 1000 / 50 + 0.3) * 50 / 1000)
    lim = max(lim, HW_ARUCO_D0 / 2 + 0.02)
    # (a) full view
    _pipe_scene(ax1, cap_half)
    _scatter_strats(ax1, L, ms=3.6)
    ax1.set_xlim(-lim * 1000, lim * 1000)
    ax1.set_ylim(-lim * 1000, lim * 1000)
    ax1.set_aspect("equal")
    ax1.set_xlabel("Error along the pipe (mm)")
    ax1.set_ylabel("Error across the pipe (mm)")
    z = 70.0
    ax1.add_patch(Rectangle((-z, -z), 2 * z, 2 * z, fc="none", ec=INK, lw=0.6, zorder=5))
    panel_label(ax1, "(a)", "Touchdown error, all runs")
    # (b) zoom
    _pipe_scene(ax2, cap_half, circles=False)
    _scatter_strats(ax2, L, ms=4.2)
    ax2.set_xlim(-z, z)
    ax2.set_ylim(-z, z)
    ax2.set_aspect("equal")
    ax2.set_xlabel("Error along the pipe (mm)")
    panel_label(ax2, "(b)", f"Zoom (box in a), ±{z:.0f} mm")
    # (c) lock rate (solid) and valve-ready rate (hatched), 95 % Wilson CIs
    names = [s for s in STRAT_ORDER if s in L]
    w = 0.38

    def whisker(x, lo, hi):
        ax3.plot([x, x], [lo, hi], color=INK, lw=0.6, zorder=3)
        for yy in (lo, hi):
            ax3.plot([x - 0.06, x + 0.06], [yy, yy], color=INK, lw=0.6, zorder=3)
    with plt.rc_context({"hatch.linewidth": 0.6, "hatch.color": SURF}):
        for i, s in enumerate(names):
            D, col = L[s], STRAT[s][1]
            x1, x2 = i - w / 2 - 0.01, i + w / 2 + 0.01
            ax3.bar(x1, D["p"] * 100, width=w, color=col, lw=0, zorder=2)
            ax3.bar(x2, D["ready"] * 100, width=w, color=col, lw=0, hatch="////", alpha=0.55, zorder=2)
            whisker(x1, D["lo"] * 100, D["hi"] * 100)
            whisker(x2, D["ready_lo"] * 100, D["ready_hi"] * 100)
            for x, v, top in ((x1, D["p"], D["hi"]), (x2, D["ready"], D["ready_hi"])):
                ax3.text(x, top * 100 + 1.5, f"{v * 100:.0f}", ha="center", va="bottom", fontsize=5.5, color=INK)
    # hardware reference: autonomous pipe landings under ArduPilot GNSS position hold (lock only)
    xh = len(names) + 0.15
    ph, loh, hih = wilson(HW_AUTO_PIPE_LOCK, HW_AUTO_PIPE_N)
    ax3.axvline(len(names) - 0.42, color=AXISC, lw=0.6, ls=(0, (2, 2)), zorder=1)
    ax3.bar(xh, ph * 100, width=w, color=SURF, ec=INK, lw=0.8, zorder=2)
    whisker(xh, loh * 100, hih * 100)
    ax3.text(xh, hih * 100 + 1.5, f"{ph * 100:.0f}", ha="center", va="bottom", fontsize=6, color=INK)
    ax3.set_xticks(list(np.arange(len(names))) + [xh])
    ax3.set_xticklabels([STRAT_TICK.get(s, STRAT[s][0]) for s in names] + ["Real HW\n(GNSS\nhold)"], fontsize=6.5)
    ax3.set_xlim(-0.6, xh + 0.55)
    ax3.set_ylim(0, 138)
    ax3.set_yticks([0, 25, 50, 75, 100])
    ax3.set_ylabel("Rate (%)")
    ax3.grid(axis="x", visible=False)
    ax3.tick_params(axis="x", length=0)
    n = max(D["n"] for D in L.values())
    panel_label(ax3, "(c)", f"Docking outcome, n = {n} each (HW: {HW_AUTO_PIPE_N})")
    with plt.rc_context({"hatch.linewidth": 0.6, "hatch.color": SURF}):
        bh = [Patch(fc=INK2, lw=0, label="locked"),
              Patch(fc=INK2, lw=0, hatch="////", alpha=0.55, label="valve-ready (|Δx| ≤ 40 mm)")]
        ax3.legend(handles=bh, loc="upper left", fontsize=6.5, borderaxespad=0.2, handlelength=1.2,
                   title="whiskers: 95 % Wilson CI", title_fontsize=6, alignment="left")
    # legend
    hs = [Line2D([], [], ls="none", marker=STRAT[s][2], color=STRAT[s][1], mec=SURF, mew=0.5, ms=4.5,
                 label=STRAT[s][0]) for s in names]
    hs += [Line2D([], [], ls="none", marker="o", mfc=INK2, mec=INK2, ms=4, label="locked"),
           Line2D([], [], ls="none", marker="o", mfc=SURF, mec=INK2, mew=0.9, ms=4, label="not locked"),
           Patch(fc="#efefef", ec=AXISC, lw=0.5, label="pipe (Ø90 mm)"),
           *([Patch(fc="#cfe2f8", ec="none", label=f"capture window (±{cap_half * 1000:.1f} mm)")]
             if np.isfinite(cap_half) else []),
           Line2D([], [], color=INK, lw=0.8, ls=(0, (4, 2)), label=f"HW AprilTag landing Ø{HW_ARUCO_D * 100:.0f} cm"),
           Line2D([], [], color=INK2, lw=0.6, ls=(0, (1.5, 1.5)),
                  label=f"HW Ø{HW_ARUCO_D0 * 100:.0f} cm, untuned")]
    fig.legend(handles=hs, loc="outside lower center", ncol=5, columnspacing=1.2, handletextpad=0.3)
    save(fig, "landing_mc")


# =============================================================================================
# Exp. 4 - hover vs docked
def analyse_turn(dd, dh, cap, p):
    out = {}
    for m, d in (("docked", dd), ("hover", dh)):
        if d is None:
            continue
        tr = sorted(d.get("trials", []), key=lambda t: t["tau"])
        out[m] = dict(
            tau=np.array([t["tau"] for t in tr]), ok=np.array([bool(t["success"]) for t in tr]),
            rev=np.array([t["turned_rad"] / (2 * math.pi) for t in tr]),
            P=np.array([t["mean_power_W"] for t in tr]), dyaw=np.array([t["max_dyaw_deg"] for t in tr]),
            tilt=np.array([t["max_tilt_deg"] for t in tr]), dpos=np.array([t["max_dpos_m"] for t in tr]),
            E=np.array([t["total_energy_J"] for t in tr]), turned=np.array([t["turned_rad"] for t in tr]),
            time=np.array([t["time"] for t in tr]), ysat=np.array([t.get("yaw_sat_mean", 0) for t in tr]),
            twin=np.array([t.get("t_engage_window", np.nan) for t in tr], float))
    out["cap"] = cap or {}
    out["tau_hw"] = p.valve.breakaway_torque if p else 0.052
    return out


def fig_turn(T):
    fig, axs = plt.subplots(1, 3, figsize=(COL2, 2.3), layout="constrained", sharex=True)
    cap = T["cap"]
    yaw_auth = cap.get("hover_yaw_authority_Nm")
    dock_cap = cap.get("docked_yaw_capacity_Nm")
    taus = np.concatenate([T[m]["tau"] for m in ("hover", "docked") if m in T])
    xmax = 70.0 if dock_cap else taus.max() * 1.5
    for ax in axs:
        ax.set_xscale("log")
        ax.set_xlim(taus.min() / 1.5, xmax)
        if yaw_auth:
            ax.axvline(yaw_auth, color=ORANGE, lw=0.8, ls=(0, (4, 2)), zorder=1)
        if dock_cap:
            ax.axvline(dock_cap, color=BLUE, lw=0.8, ls=(0, (4, 2)), zorder=1)
        ax.set_xlabel("Valve breakaway torque τ (N m)")
        plain_log(ax, "x")
    for m in ("hover", "docked"):
        if m not in T:
            continue
        D, (lab, col, mk) = T[m], MODE[m]
        floor = 1e-3
        for ax, y in ((axs[0], D["rev"]), (axs[1], D["P"]), (axs[2], np.maximum(D["dyaw"], floor))):
            ax.plot(D["tau"], y, "-", color=col, lw=1.0, zorder=2)
            ax.plot(D["tau"][D["ok"]], y[D["ok"]], ls="none", marker=mk, ms=4.2, color=col, mec=SURF,
                    mew=0.5, zorder=3)
            ax.plot(D["tau"][~D["ok"]], y[~D["ok"]], ls="none", marker=mk, ms=4.0, mfc=SURF, mec=col,
                    mew=0.9, zorder=3)
    a, b, c = axs
    a.set_ylabel("Valve revolution completed")
    a.set_ylim(-0.04, 1.12)
    a.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    a.set_yticklabels(["0", "¼", "½", "¾", "1"])
    b.set_yscale("log")
    b.set_ylabel("Mean power (W)")
    plain_log(b)
    allP = np.concatenate([T[m]["P"] for m in ("hover", "docked") if m in T])
    b.set_ylim(10 ** math.floor(math.log10(allP.min()) - 0.1), 10 ** math.ceil(math.log10(allP.max()) + 0.25))
    c.set_yscale("log")
    c.set_ylabel("Max. yaw excursion (deg)")
    plain_log(c)
    c.set_ylim(5e-4, 300)
    c.set_ylim(2e-4, 300)
    c.text(taus.min() / 1.3, 6.5e-4, "floor 0.001", fontsize=6, color=INK2, va="top")
    tr = matplotlib.transforms.blended_transform_factory
    ymid = math.sqrt(b.get_ylim()[0] * b.get_ylim()[1]) * 2.2
    if yaw_auth:
        b.text(yaw_auth / 1.12, ymid, f"hover yaw\nauthority\n{yaw_auth:.2f} N m", fontsize=6.5, color=INK,
               va="center", ha="right", linespacing=1.05)
    if dock_cap:
        b.text(dock_cap / 1.12, ymid, f"docked yaw\ncapacity\n≥ {dock_cap:.0f} N m", fontsize=6.5,
               color=INK, va="center", ha="right", linespacing=1.05)
        b.annotate("", xy=(xmax, ymid), xytext=(dock_cap, ymid),
                   arrowprops=dict(arrowstyle="-|>", lw=0.7, color=BLUE, mutation_scale=6))
    for ax, l, ti in zip(axs, "abc", ("Valve operation", "Power while turning", "Vehicle yaw disturbance")):
        panel_label(ax, f"({l})", ti)
    hs = [Line2D([], [], color=MODE[m][1], marker=MODE[m][2], mec=SURF, mew=0.5, ms=4.2, label=MODE[m][0])
          for m in ("hover", "docked") if m in T]
    hs += [Line2D([], [], ls="none", marker="o", mfc=INK2, mec=INK2, ms=4, label="full revolution"),
           Line2D([], [], ls="none", marker="o", mfc=SURF, mec=INK2, mew=0.9, ms=4, label="stalled / incomplete")]
    if yaw_auth:
        hs.append(Line2D([], [], color=ORANGE, lw=0.8, ls=(0, (4, 2)), label="hover yaw authority"))
    if dock_cap:
        hs.append(Line2D([], [], color=BLUE, lw=0.8, ls=(0, (4, 2)), label="docked yaw capacity (lower bound)"))
    fig.legend(handles=hs, loc="outside lower center", ncol=6, columnspacing=1.2, handletextpad=0.4)
    save(fig, "hover_vs_docked")


# =============================================================================================
# Exp. 5 - mission


def analyse_mission(d):
    L = d.get("log", [])
    col = lambda k: np.array([r.get(k, np.nan) for r in L], float)  # noqa: E731
    t = col("t")
    ph = [r.get("phase", "") for r in L]
    ev = {}
    for tt, p in d.get("events", []):
        ev.setdefault(p, tt)
    segs = []
    for i, p in enumerate(ph):
        if not segs or segs[-1][0] != p:
            segs.append([p, t[i], t[i]])
        segs[-1][2] = t[i + 1] if i + 1 < len(t) else t[i]
    res = d.get("result", {})
    t0 = t[0] if len(t) else 0.0
    sF, sB = col("sF"), col("sB")
    thrust = col("thrust")
    rel_g_thrust = np.nan
    if "RELEASE" in ev:
        lvl = np.maximum(sF, sB)
        i0 = int(np.searchsorted(t, ev["RELEASE"]))
        if i0 < len(t):
            m0 = np.nonzero(lvl[i0:] < 0.98 * lvl[i0])[0]
            if len(m0):
                rel_g_thrust = thrust[i0 + m0[0]]
    rel = np.nan
    if "RELEASE" in ev:
        m = (t >= ev["RELEASE"]) & (np.maximum(sF, sB) < 0.05)
        if m.any():
            rel = t[m][0] - ev["RELEASE"]
    # first failed touchdown (if a go-around happened): across-pipe offset at first contact and peak slider stroke
    first_off, first_stroke = np.nan, np.nan
    tds = [tt for tt, p in d.get("events", []) if p == "TOUCHDOWN"]
    gas = [tt for tt, p in d.get("events", []) if p == "GOAROUND"]
    if gas:
        t_desc = max([tt for tt, p in d.get("events", []) if p == "DESCEND" and tt < gas[0]] or [t0])
        w = (t > t_desc) & (t < gas[0])
        lvl = np.maximum(sF, sB)
        c = np.nonzero(w & (lvl > 0.03))[0]
        if len(c):
            first_off = abs(col("y")[c[0]])
            first_stroke = float(np.nanmax(lvl[w]))
    out = dict(t=t, phase=ph, segs=segs, ev=ev, x=col("x"), y=col("y"), z=col("z"), xh=col("xh"), yh=col("yh"),
               first_off=first_off, first_stroke=first_stroke,
               sF=sF, sB=sB, jaw=col("jaw"), P=col("power"), valve=col("valve"), res=res, t0=t0,
               t_total=(ev.get("DONE", t[-1] if len(t) else np.nan) - t0),
               lock=ev.get("DOCKED", np.nan) - max([tt for tt, p in d.get("events", []) if p == "TOUCHDOWN"
                                                   and tt <= ev.get("DOCKED", np.inf)] or [np.nan]), release=rel,
               turns=res.get("valve_turned_rad", np.nan) / (2 * math.pi),
               turns_cmd=d.get("args", {}).get("turns", 2.0), energy=d.get("energy_J", np.nan),
               turn_time=res.get("turn_time", np.nan), td=math.hypot(res.get("td_err_x", np.nan),
                                                                     res.get("td_err_y", np.nan)),
               args=d.get("args", {}), release_thrust=rel_g_thrust,
               events=[(float(tt), p) for tt, p in d.get("events", [])])
    return out


# mission phases grouped into stages short enough to label in a single column
STAGES = [  # (label, phases, strip colour)
    ("T/O", ("TAKEOFF",), "#d9d9d9"),
    ("transit", ("TRANSIT", "ACQUIRE"), "#bdbdbd"),
    ("descent", ("DESCEND", "TOUCHDOWN", "GOAROUND"), "#d9d9d9"),
    ("docked", ("DOCKED", "ENGAGE", "TURN", "DISENGAGE"), "#9cc3ee"),
    ("rel.", ("RELEASE",), "#d9d9d9"),
    ("return", ("CLIMB", "RETURN", "LAND", "DONE"), "#bdbdbd"),
]
DOCKED_PHASES = {"DOCKED", "ENGAGE", "TURN", "DISENGAGE"}


def _stage_spans(segs):
    """Merge consecutive phase segments into labelled stages (unknown phases get their own label)."""
    out = []
    for p, a, b in segs:
        st = next(((lab, col) for lab, ps, col in STAGES if p in ps), (p.lower()[:6], "#d9d9d9"))
        if out and out[-1][0] == st[0]:
            out[-1][2] = b
        else:
            out.append([st[0], a, b, st[1]])
    return out


def fig_mission(M):
    """Single-column mission timeline, 3.5 x 3.0 in; 9 pt text so it stays >= 7 pt at 0.8x column width."""
    t = M["t"]
    FS = 9
    rc = {"font.size": FS, "axes.labelsize": FS, "xtick.labelsize": FS, "ytick.labelsize": FS,
          "legend.fontsize": FS, "legend.handlelength": 1.3, "axes.titlesize": FS}
    with plt.rc_context(rc):
        fig = plt.figure(figsize=(COL1, 3.0), layout="constrained")
        fig.get_layout_engine().set(h_pad=0.01, hspace=0.0)
        gs = fig.add_gridspec(4, 1, height_ratios=[0.52, 1.2, 0.78, 0.88])
        axp = fig.add_subplot(gs[0])
        axs = [fig.add_subplot(gs[i], sharex=axp) for i in range(1, 4)]
        a1, a2, a3 = axs
        tmin, tmax = t[0], t[-1]
        spans = _stage_spans(M["segs"])
        # thin stage strip; labels alternate between two rows so short stages can overflow their span
        for k, (lab, a, b, col) in enumerate(spans):
            axp.add_patch(Rectangle((a, 0), b - a, 0.20, fc=col, ec=SURF, lw=0.8))
            x, ha = ((a + b) / 2, "center") if k else (a, "left")
            axp.text(x, 0.24 + 0.40 * (k % 2), lab, ha=ha, va="bottom", fontsize=FS - 1, color=INK)
        axp.set_xlim(tmin, tmax)
        axp.set_ylim(0, 1)
        axp.axis("off")
        docked = [(a, b) for lab, a, b, _ in spans if lab == "docked"]
        for ax in axs:
            for a, b in docked:
                ax.axvspan(a, b, color="#e3eefb", lw=0, zorder=0)
            for lab, a, b, _ in spans[1:]:
                ax.axvline(a, color=GRIDC, lw=0.5, zorder=0)
            ax.set_xlim(tmin, tmax)
            ax.grid(axis="x", visible=False)
            ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3))
        # (a) altitude and horizontal distance to the docking pose (both metres, one axis)
        eh = np.hypot(M["x"], M["y"])
        a1.plot(t, M["z"], color=BLUE, label="altitude")
        a1.plot(t, eh, color=ORANGE, lw=0.9, ls=(0, (3, 1.5)), label="dist. to dock")
        a1.set_ylabel("m")
        top = max(np.nanmax(M["z"]), np.nanmax(eh))
        a1.set_ylim(0, top * 1.62)
        a1.legend(loc="upper left", ncol=2, borderaxespad=0.0, columnspacing=0.8, handletextpad=0.4)
        # failed touchdown(s) and go-around(s)
        evs = M.get("events", [])
        ga = [tt for tt, p in evs if p == "GOAROUND"]
        tds = [tt for tt, p in evs if p == "TOUCHDOWN"]
        failed = [max([x for x in tds if x < g], default=np.nan) for g in ga]
        for k, (tf, g) in enumerate(zip(failed, ga)):
            if not np.isfinite(tf):
                continue
            zf = float(np.interp(tf, t, M["z"]))
            a1.plot([tf], [zf], ls="none", marker="x", ms=5, mew=1.2, color=INK, zorder=5)
            if k == 0:  # one annotation is enough
                a1.annotate("failed touchdown,\ngo-around", xy=(tf, zf), xytext=(tf, top * 0.62),
                            fontsize=FS, color=INK, ha="center", va="bottom", linespacing=1.0,
                            arrowprops=dict(arrowstyle="-|>", lw=0.6, color=INK, mutation_scale=6, shrinkA=1,
                                            shrinkB=3))
        panel_label(a1, "(a)", "position")
        # (b) clamp state, direct labels instead of a legend
        jmax = np.nanmax(M["jaw"])
        jmax = jmax if np.isfinite(jmax) and jmax > 0 else 1.0
        s = np.nanmean(np.vstack([M["sF"], M["sB"]]), axis=0)
        a2.plot(t, s, color=BLUE)
        a2.plot(t, np.clip(M["jaw"], 0, None) / jmax, color=ORANGE, lw=0.9, ls=(0, (1, 1)))
        a2.set_ylim(-0.12, 1.5)
        a2.set_yticks([0, 1])
        a2.set_ylabel("fraction")
        dsc = [sp for sp in spans if sp[0] == "descent"]
        if dsc:  # middle of the first descent, before any (failed) touchdown
            td0 = min([tt for tt, p in M.get("events", []) if p == "TOUCHDOWN"] or [dsc[0][2]])
            xl = (dsc[0][1] + min(td0, dsc[0][2])) / 2
        else:
            xl = tmin + 0.3 * (tmax - tmin)
        a2.text(xl, 1.06, "arms open", fontsize=FS, color=INK, ha="center", va="bottom")
        a2.text(xl, 0.08, "slider", fontsize=FS, color=INK, ha="center", va="bottom")
        turns = M["turns"] if np.isfinite(M["turns"]) else np.nan
        panel_label(a2, "(b)", "clamp" + (f" (valve: {turns:.0f} turns while docked)" if np.isfinite(turns) else ""))
        # (c) rotor power; valve turns annotated in the docked band
        a3.plot(t, M["P"], color=BLUE)
        a3.set_ylabel("W")
        pmax = np.nanmax(M["P"])
        a3.set_ylim(0, max(50, pmax * 1.1))
        panel_label(a3, "(c)", "rotor power" + (" (0 W while docked)" if docked else ""))
        a3.set_xlabel("Time (s)")
        for ax in axs[:-1]:
            plt.setp(ax.get_xticklabels(), visible=False)
        fig.align_ylabels(axs)
        save(fig, "mission_timeline")
    a = M["args"]
    info(f"mission_timeline source: {os.path.relpath(M['src'], RES) if M.get('src') else '?'} "
         f"(vision={a.get('vision', '?')}, env={a.get('env', '?')}, seed={a.get('seed', '?')})")


# =============================================================================================
# video: landing Monte Carlo overlay (dark, 1920x1080, 30 fps, 8 s)
def _video_scene(ax, lim, cap_half, BG, INKD, INK2D, GRIDD, labels=True, grid_step=100):
    ax.set_facecolor(BG)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])
    for g in np.arange(-math.floor(lim / grid_step) * grid_step, lim + 1e-6, grid_step):
        ax.axvline(g, color=GRIDD, lw=0.8, zorder=0)
        ax.axhline(g, color=GRIDD, lw=0.8, zorder=0)
    ax.axhspan(-45, 45, color="#3a3a3a", lw=0, zorder=1)
    for s in (-1, 1):
        ax.axhline(s * 45, color="#5a5a5a", lw=1.5, zorder=1)
    if np.isfinite(cap_half):
        ax.axhspan(-cap_half * 1000, cap_half * 1000, color="#1f4f86", alpha=0.85, lw=0, zorder=1.5)
    ax.add_patch(Circle((0, 0), HW_ARUCO_D / 2 * 1000, fc="none", ec=INKD, lw=1.6, ls=(0, (6, 4)), zorder=2))
    ax.add_patch(Circle((0, 0), HW_ARUCO_D0 / 2 * 1000, fc="none", ec=INK2D, lw=1.2, ls=(0, (2, 3)), zorder=2))


def make_video(L, cap_half, out):
    """8 s 1920x1080 30 fps overlay: touchdown points pop in over a top-down pipe sketch (frames streamed)."""
    if not (os.path.isfile(FFMPEG) and os.access(FFMPEG, os.X_OK)):
        warn(f"ffmpeg not found ({FFMPEG}; set FFMPEG or put ffmpeg on PATH); skipping video")
        return None
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    W, H, FPS, DUR = 1920, 1080, 30, 8.0
    BG, INKD, INK2D, GRIDD = "#191919", "#efefef", "#9c9c9c", "#2c2c2c"
    DCOL = {"gnss": "#9a9a9a", "baseline": "#e76624", "funnel": "#00a888", "proposed": "#338ced",
            "proposed_rpi": "#9dc8f7"}  # dark-mode steps; the RPi ablation is the light step of the blue ramp
    names = [s for s in STRAT_ORDER if s in L]
    with plt.rc_context({"axes.grid": False}):
        fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor=BG)
        canvas = FigureCanvasAgg(fig)
        ax = fig.add_axes([0.03, 0.03, 0.82 * H / W, 0.82])
        lim = 560.0
        _video_scene(ax, lim, cap_half, BG, INKD, INK2D, GRIDD)
        ax.add_patch(Circle((0, 0), 50, fc="none", ec="#bdbdbd", lw=2.0, zorder=2))  # handwheel
        ax.text(-lim + 12, 52, "pipe Ø90 mm", color=INK2D, fontsize=15, va="bottom")
        if np.isfinite(cap_half):
            ax.text(-lim + 12, 0, f"capture window ±{cap_half * 1000:.1f} mm", color=INKD, fontsize=15,
                    va="center")
        r1, r0 = HW_ARUCO_D / 2 * 1000, HW_ARUCO_D0 / 2 * 1000
        ax.text(r1 * 0.72 + 4, r1 * 0.72 + 4, f"hardware Ø{HW_ARUCO_D * 100:.0f} cm", color=INKD, fontsize=15,
                ha="left", va="bottom")
        ax.text(r0 * 0.72 + 4, r0 * 0.72 + 4, f"hardware, untuned Ø{HW_ARUCO_D0 * 100:.0f} cm", color=INK2D,
                fontsize=15, ha="left", va="bottom")
        zl = 60.0
        ax.add_patch(Rectangle((-zl, -zl), 2 * zl, 2 * zl, fc="none", ec=INKD, lw=1.2, zorder=7))
        ax.annotate("", (lim - 20, -lim + 30), (lim - 220, -lim + 30),
                    arrowprops=dict(arrowstyle="-|>", color=INK2D, lw=1.5))
        ax.text(lim - 120, -lim + 42, "along pipe", color=INK2D, fontsize=14, ha="center", va="bottom")
        ax.plot([-lim + 20, -lim + 120], [-lim + 30] * 2, color=INKD, lw=2.5, solid_capstyle="butt")
        ax.text(-lim + 70, -lim + 42, "100 mm", color=INKD, fontsize=14, ha="center", va="bottom")
        fig.text(0.04, 0.955, "Touchdown error at first contact, top view", color=INKD, fontsize=30,
                 va="center", fontweight="bold")
        n = max(D["n"] for D in L.values())
        fig.text(0.04, 0.912, f"Monte Carlo landing, {n} seeds per strategy, rendered camera, wind gusts",
                 color=INK2D, fontsize=18, va="center")
        # right column: counters
        x0 = 0.535
        fig.text(x0, 0.80, "Locked on the pipe", color=INKD, fontsize=22, fontweight="bold", va="center")
        fig.text(x0, 0.76, "filled = locked, hollow = not locked", color=INK2D, fontsize=15, va="center")
        bax = fig.add_axes([x0 + 0.165, 0.50, 0.19, 0.22])
        bax.set_xlim(0, 1)
        bax.set_ylim(len(names) - 0.5, -0.5)
        bax.axis("off")
        bars, cnts = {}, {}
        for i, s in enumerate(names):
            yf = 0.72 - (i + 0.5) * 0.22 / len(names)
            fig.lines.append(Line2D([x0 + 0.008], [yf], transform=fig.transFigure, marker=STRAT[s][2], ms=15,
                                    ls="none", color=DCOL[s], mec=BG, mew=1.5))
            fig.text(x0 + 0.022, yf, STRAT[s][0], color=INKD, fontsize=17, va="center")
            bax.barh(i, 1.0, height=0.42, color="#2a2a2a", lw=0)
            bars[s] = bax.barh(i, 0.0, height=0.42, color=DCOL[s], lw=0)[0]
            cnts[s] = fig.text(x0 + 0.365, yf, "", color=INKD, fontsize=17, va="center", ha="left")
        # right column: zoom inset
        zax = fig.add_axes([x0, 0.05, 0.38 * H / W, 0.38])
        _video_scene(zax, zl, cap_half, BG, INKD, INK2D, GRIDD, grid_step=20)
        for sp in zax.spines.values():
            sp.set_visible(True)
            sp.set_color(INKD)
            sp.set_linewidth(1.2)
        zax.text(-zl + 3, zl - 3, f"zoom ±{zl:.0f} mm", color=INKD, fontsize=14, ha="left", va="top", zorder=8)
        note = fig.text(x0 + 0.38 * H / W + 0.02, 0.24, "", color=INKD, fontsize=17, va="center",
                        linespacing=1.6)
        # dots, interleaved by seed so the strategies grow together
        order = [(s, k) for k in range(n) for s in names if k < L[s]["n"] and np.isfinite(L[s]["ex"][k])]
        t_start, t_end, pop = 0.7, 6.0, 0.35
        appear = {o: t_start + i * (t_end - t_start) / max(1, len(order)) for i, o in enumerate(order)}
        sc = {(s, a): a.scatter([], [], s=[], marker=STRAT[s][2], zorder=6, linewidths=2.0)
              for s in names for a in (ax, zax)}
        size = {ax: 110.0, zax: 150.0}
        rgba = {s: np.array(matplotlib.colors.to_rgba(DCOL[s])) for s in names}
        bgc = np.array(matplotlib.colors.to_rgba(BG))
        os.makedirs(os.path.dirname(out), exist_ok=True)

        def ffmpeg_cmd(codec):
            return [FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{W}x{H}",
                    "-r", str(FPS), "-i", "-", *codec, "-pix_fmt", "yuv420p", "-movflags", "+faststart", out]
        enc = subprocess.run([FFMPEG, "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
        codec = ["-c:v", "libx264", "-crf", "18", "-preset", "medium"] if "libx264" in enc else \
            ["-c:v", "mpeg4", "-q:v", "2"]
        proc = subprocess.Popen(ffmpeg_cmd(codec), stdin=subprocess.PIPE)
        try:
            for f in range(int(round(DUR * FPS))):
                tt = f / FPS
                for s in names:
                    pts, grow, fcs, ecs = [], [], [], []
                    cnt = lk = 0
                    for k in range(L[s]["n"]):
                        o = (s, k)
                        if o not in appear or tt < appear[o]:
                            continue
                        u = min(1.0, (tt - appear[o]) / pop)
                        e = 1 - (1 - u) ** 3
                        locked = bool(L[s]["locked"][k])
                        c = rgba[s].copy()
                        c[3] = 0.25 + 0.75 * e
                        pts.append((L[s]["ex"][k] * 1000, L[s]["ey"][k] * 1000))
                        grow.append(2.8 - 1.8 * e)
                        fcs.append(c if locked else bgc)
                        ecs.append(c)
                        cnt += 1
                        lk += locked
                    for a in (ax, zax):
                        h = sc[(s, a)]
                        h.set_offsets(np.array(pts) if pts else np.empty((0, 2)))
                        h.set_sizes([g * size[a] for g in grow])
                        h.set_facecolors(fcs if fcs else "none")
                        h.set_edgecolors(ecs if ecs else "none")
                    bars[s].set_width(lk / L[s]["n"])
                    cnts[s].set_text(f"{lk}/{L[s]['n']}" if cnt else "")
                if tt > t_end + 0.3 and "proposed" in L:
                    P = L["proposed"]
                    note.set_text(f"TACG: {P['k']}/{P['n']} locked\nmedian error {P['med'] * 1000:.0f} mm\n"
                                  f"hardware prototype:\nØ{HW_ARUCO_D * 100:.0f} cm landing circle")
                canvas.draw()
                proc.stdin.write(bytes(canvas.buffer_rgba()))
            proc.stdin.close()
            rc = proc.wait()
        except Exception:
            proc.kill()
            raise
        finally:
            plt.close(fig)
    if rc != 0:
        warn(f"ffmpeg exited with {rc}")
        return None
    info(f"wrote {out}")
    return out


# =============================================================================================
# copies (paper PDFs, video-pipeline PNGs, web PNGs)
def web_png(fig, path, width_px=1400, max_bytes=300_000):
    w_in = fig.get_size_inches()[0]
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=width_px / w_in, facecolor=SURF)
    data = buf.getvalue()
    if len(data) > max_bytes:
        try:
            from PIL import Image
            im = Image.open(io.BytesIO(data)).convert("RGB").quantize(colors=128, method=Image.Quantize.MEDIANCUT)
            b2 = io.BytesIO()
            im.save(b2, format="PNG", optimize=True)
            data = b2.getvalue()
        except Exception as e:
            warn(f"cannot shrink {path}: {e}")
    with open(path, "wb") as f:
        f.write(data)
    if len(data) > max_bytes:
        warn(f"{path} is {len(data) / 1e3:.0f} kB (> {max_bytes / 1e3:.0f} kB)")
    info(f"wrote {path} ({len(data) / 1e3:.0f} kB)")


def _target_ok(path, env):
    """An external copy target is used if its env var is set, or if its parent directory already exists."""
    return bool(os.environ.get(env)) or os.path.isdir(os.path.dirname(path))


def copy_outputs():
    figs = dict(SAVED)
    for n in ("landing_mc", "capture_envelope", "hover_vs_docked"):
        if n in figs:
            shutil.copyfile(os.path.join(FIG, n + ".png"), os.path.join(FIG, f"fig_{n}.png"))
            if _target_ok(WEB, "AVM_WEB_DIR"):
                os.makedirs(WEB, exist_ok=True)
                web_png(figs[n], os.path.join(WEB, f"results_{n}.png"))
    if _target_ok(PAPER, "AVM_PAPER_DIR"):
        os.makedirs(PAPER, exist_ok=True)
        for n in ("flip_validation", "capture_envelope", "landing_mc", "hover_vs_docked", "mission_timeline"):
            if n in figs:
                shutil.copyfile(os.path.join(FIG, n + ".pdf"), os.path.join(PAPER, n + ".pdf"))
        info(f"copied PDFs to {PAPER}")


# =============================================================================================
# LaTeX macros
def fnum(x, nd=0):
    if x is None or not np.isfinite(x):
        return None
    s = f"{x:.{nd}f}"
    return s[1:] if s.startswith("-") and float(s) == 0 else s


def sig(x, n=2):
    """n significant figures, plain decimal notation."""
    if x is None or not np.isfinite(x):
        return None
    if x == 0:
        return "0"
    nd = max(0, n - 1 - int(math.floor(math.log10(abs(x)))))
    return f"{round(x, nd):.{nd}f}"


class Macros:
    def __init__(self):
        self.items = []  # (section or None, name, value, comment)

    def sec(self, title):
        self.items.append((title, None, None, None))

    def add(self, name, value, comment, placeholder="--"):
        if value is None:
            value = f"\\tbd{{{placeholder}}}"
        self.items.append((None, name, value, comment))

    def render(self, header):
        lines = list(header)
        for sec, name, val, com in self.items:
            if sec is not None:
                lines.append("")
                lines.append(f"% ---- {sec} " + "-" * max(4, 66 - len(sec)))
                continue
            s = f"\\newcommand{{\\{name}}}{{{val}}}"
            lines.append(f"{s:<44s} % {com}")
        return "\n".join(lines) + "\n"


def isaac_version():
    for p in (os.path.join(os.path.expanduser(os.environ.get("ISAACSIM_PATH", "~/isaacsim")), "VERSION"),):
        try:
            v = open(p).read().strip().split("-")[0].split("+")[0]
            if v:
                return v
        except OSError:
            pass
    return None


def hover_window():
    """(|dz|, |dxy|) engage window in m, parsed from the hover experiment's source (fallback 3 / 6 mm)."""
    import re
    try:
        src = open(os.path.join(SRC, "scripts", "exp4_hover_vs_docked.py")).read()
        mm = re.search(r"abs\(e\[2\]\)\s*<\s*([0-9.eE+-]+)\s*and\s*np\.linalg\.norm\(e\[:2\]\)\s*<\s*([0-9.eE+-]+)",
                       src)
        if mm:
            return float(mm.group(1)), float(mm.group(2))
        warn("hover window not found in exp4_hover_vs_docked.py; using 3 / 6 mm")
    except OSError as e:
        warn(f"cannot read exp4_hover_vs_docked.py ({e}); using 3 / 6 mm")
    return 0.003, 0.006


def write_macros(p, F, C, L, T, M, srcs, A=None):
    m = Macros()
    m.sec("Simulator set-up")
    m.add("SimVersion", isaac_version() or "6.0.1", "Isaac Sim version")
    m.add("SimRate", fnum(1.0 / p.physics_dt) if p else "400", "physics rate (Hz)")
    m.add("CamRateSim", fnum(p.camera.rate_hz) if p else "15", "rendered camera rate (Hz)")

    m.sec("Exp. A: bench flip test, contact calibration")
    m.add("MuSlot", "0 (superseded)", "slider binding friction: no longer used (exact linkage model)")
    fr = (F or {}).get("params", {}).get("friction", p.gripper.friction if p else None)
    m.add("MuPad", sig(fr, 2) if fr is not None else None, "calibrated rubber-pad friction coefficient")
    m.add("SlotStiff", fnum((F or {}).get("params", {}).get("kslot", p.gripper.slot_stiffness if p else np.nan) / 1000),
          "kN/m, calibrated compliant slot-stop stiffness")
    m.add("SlotClear", sig((F or {}).get("params", {}).get("clear", p.gripper.slot_clearance if p else np.nan) * 1000, 1),
          "mm, slot pin clearance")
    m.add("StrokeLimit", fnum((F or {}).get("params", {}).get("stop", p.gripper.stroke_limit if p else np.nan) * 1000),
          "mm, slider stroke limit (end stop)")
    for tag, w in (("A", 1.0), ("B", 1.5), ("C", 2.0)):
        v = None
        if F is not None and len(F["W"]):
            v = fnum(float(np.interp(w, F["W"], F["T"])), 0)
        m.add(f"SimFlip{tag}", v, f"N mm, simulated flip torque, W = {w:.1f} kg")
    for tag, w in (("A", 1.0), ("B", 1.5), ("C", 2.0)):
        v = F["hwT"][list(F["hwW"]).index(w)] if F is not None and w in list(F["hwW"]) else None
        m.add(f"HwFlip{tag}", fnum(v, 0) if v is not None else None, f"N mm, hardware flip torque, W = {w:.1f} kg")
    m.add("FlipRMSE", fnum(F["rmse"], 0) if F else None, "N mm, RMSE sim vs hardware (3 loads)")
    if F:
        k = int(np.argmax(np.abs(F["relerr"])))
        m.add("FlipMaxErr", fnum(abs(F["relerr"][k]), 1), "% (largest relative error)")
        m.add("FlipMaxErrW", fnum(F["hwW"][k], 1), "kg, load at which the largest error occurs")
        m.add("FlipMeanAbsErr", fnum(float(np.mean(np.abs(F["relerr"]))), 1), "% mean absolute relative error")
        sl_sim = np.polyfit(F["W"], F["T"], 1)[0] if len(F["W"]) > 1 else np.nan
        sl_hw = np.polyfit(F["hwW"], F["hwT"], 1)[0] if len(F["hwW"]) > 1 else np.nan
        m.add("FlipSlopeSim", fnum(sl_sim, 0), "N mm/kg, d(torque)/dW, simulation (linear fit)")
        m.add("FlipSlopeHw", fnum(sl_hw, 0), "N mm/kg, d(torque)/dW, hardware (linear fit)")
    else:
        for n in ("FlipMaxErr", "FlipMaxErrW", "FlipMeanAbsErr", "FlipSlopeSim", "FlipSlopeHw"):
            m.add(n, None, "")
    grid = [f for f in glob.glob(os.path.join(RES, "calib", "grid[0-9]*_*.json"))]
    m.add("CalibGridN", str(len(grid)) if grid else None,
          "number of (k_slot, mu_pad[, stop]) contact-model pairs evaluated (results/calib/grid[2-4]_*)")

    m.sec("Perception (not regenerated by this script)")
    m.add("PnPErr", "2--4", "mm, median horizontal IMU-aided PnP error (rendered, industrial scene); hard-coded, from "
          "scripts/diag_tag_range.py (180 mm AprilTag 36h11)")
    m.add("PnPRange", "2", "m above the docking pose: detection is reliable up to this height (diag_tag_range.py)")
    m.add("DetectMaxH", None, "m, max height with reliable marker detection", placeholder="3.5")

    m.sec("Exp. B: clamp capture envelope")
    if C:
        m.add("CaptureLat", fnum(C["cap_lat"] * 1000, 1), "mm, half-width of the contiguous lock window across the "
              "pipe at zero yaw (one drop per cell)")
        m.add("CaptureYaw", fnum(C["cap_yaw"], 0), "deg, max yaw with lock at dy = 0 (contiguous from 0)")
        for j, yw in enumerate(C["yaws"]):
            h = C["half"][j]
            name = "CaptureLatYaw" + ["Zero", "Five", "Ten", "Fifteen", "Twenty", "TwentyFive", "Thirty"][j] \
                if j < 7 else None
            if name:
                m.add(name, fnum(h * 1000, 1) if np.isfinite(h) else "0",
                      f"mm, window half-width at yaw = {yw:g} deg (0 = no lock at dy = 0)")
        m.add("CaptureStep", fnum(C["step"] * 1000, 1), "mm, dy grid step")
        m.add("CaptureN", str(C["n"]), "number of drop trials in the sweep")
        m.add("CaptureVzTested", sig(C["vz"], 1) if C["vz"] else None, "m/s, touchdown speed used in the sweep")
        m.add("CaptureIslands", str(len(C["islands"])), "cells that lock outside the central window (non-monotonic)")
    else:
        for n in ("CaptureLat", "CaptureYaw", "CaptureN"):
            m.add(n, None, "")
    m.add("CaptureVz", None, "m/s, max touchdown speed with >=90% lock (not swept)", placeholder="0.6")
    m.add("CaptureTilt", None, "deg, max touchdown roll with >=90% lock (not swept)", placeholder="8")
    m.add("HwArucoCircle", fnum(HW_ARUCO_D * 100, 0), "cm, hardware AprilTag landing circle (algorithm A)")
    m.add("HwArucoCircleUntuned", fnum(HW_ARUCO_D0 * 100, 0), "cm, before tuning")
    _ph, _plo, _phi = wilson(HW_AUTO_PIPE_LOCK, HW_AUTO_PIPE_N)
    m.add("HwAutoPipeN", str(HW_AUTO_PIPE_N), "fully autonomous hardware pipe-landing attempts (GNSS position hold)")
    m.add("HwAutoPipeLock", str(HW_AUTO_PIPE_LOCK), "of which landed and locked")
    m.add("HwAutoPipeRate", fnum(_ph * 100, 0), "%, hardware autonomous pipe-landing lock rate")
    m.add("HwAutoPipeLo", fnum(_plo * 100, 0), "%, 95% Wilson CI lower bound")
    m.add("HwAutoPipeHi", fnum(_phi * 100, 0), "%, 95% Wilson CI upper bound")

    m.sec("Exp. C: terminal guidance Monte Carlo")
    big = {"gnss": "GNSS", "baseline": "Baseline", "funnel": "Funnel", "proposed": "Proposed",
           "proposed_rpi": "ProposedRPi"}
    n = max(D["n"] for D in L.values()) if L else None
    m.add("LandN", str(n) if n else None, "runs per strategy")
    m.add("WindSigma", fnum(srcs.get("wind", np.nan), 1) if srcs.get("wind") is not None else "0.6",
          "m/s gust std (nominal)")
    m.add("LandTdDef", "3", "%, touchdown = first physical contact: slider compression above this fraction of the "
          "stroke; all touchdown errors below are taken at that instant")
    for key, desc, f in (("LandErr", "median horizontal touchdown error at first contact (cm)",
                          lambda D: fnum(D["med"] * 100, 1)),
                         ("LandPNineFive", "95th-percentile horizontal touchdown error at first contact (cm)",
                          lambda D: fnum(D["p95"] * 100, 1)),
                         ("LandMeanErr", "mean horizontal touchdown error at first contact (cm)",
                          lambda D: fnum(D["mean"] * 100, 1)),
                         ("LandAcrossErr", "median |touchdown error across the pipe| at first contact (mm)",
                          lambda D: fnum(D["across_med"] * 1000, 0)),
                         ("LandSucc", "lock success rate (%)", lambda D: fnum(D["p"] * 100, 0)),
                         ("LandReady", "valve-ready docking rate: locked and |final along-pipe offset| <= 40 mm (%)",
                          lambda D: fnum(D["ready"] * 100, 0)),
                         ("LandTime", "median time to lock, from the start of the descent run (s); "
                                      "-- = no lock", lambda D: fnum(D["tlock"], 1)),
                         ("LandGoAround", "% of runs with >= 1 go-around", lambda D: fnum(D["goaround"], 0)),
                         ("LandFirst", "% of runs locked on the first touchdown (no go-around)",
                          lambda D: fnum(D["first"] * 100, 0)),
                         ("LandFixRate", "% of rendered frames with a pose fix", lambda D: fnum(D["fixrate"], 0))):
        for s in STRAT_ORDER:
            D = (L or {}).get(s)
            m.add(f"{key}{big[s]}", f(D) if D else None, f"{desc}, {STRAT[s][0]}")
    P = (L or {}).get("proposed")
    m.add("TurnerTolX", "45", "mm, along-pipe docking offset up to which engage + turn succeeds (exp4 --xoff sweep; fails at 55 mm on the valve flange)")
    m.add("GoAroundRate", fnum(P["goaround"], 0) if P else None, "% of proposed runs that needed >=1 go-around")
    m.add("FixRateProposed", fnum(P["fixrate"], 0) if P else None, "% of rendered frames with a pose fix (proposed)")
    Q = (L or {}).get("proposed_rpi")
    m.add("FixRateProposedRPi", fnum(Q["fixrate"], 0) if Q else None,
          "% of rendered frames with a pose fix (proposed @ RPi latency, 4 Hz / 0.45 s)")

    m.sec("Exp. C2: guidance ablation at the prototype's vision pipeline (4 Hz, 0.45 s), paired seeds")
    nA = max(D["n"] for D in A.values()) if A else None
    m.add("AblN", str(nA) if nA else None, "paired runs per ablation configuration")
    for s, K in ABL_KEYS.items():
        D = (A or {}).get(s)
        m.add(f"AblLock{K}", fnum(D["p"] * 100, 0) if D else None, f"lock rate (%), {s}")
        m.add(f"AblFirst{K}", fnum(D["first"] * 100, 0) if D else None, f"first-touchdown lock rate (%), {s}")
        m.add(f"AblReady{K}", fnum(D["ready"] * 100, 0) if D else None, f"valve-ready rate (%), {s}")
        m.add(f"AblPNineFive{K}", fnum(D["p95"] * 100, 1) if D else None, f"95th-pct touchdown error (cm), {s}")
        m.add(f"AblAcross{K}", fnum(D["across_med"] * 1000, 0) if D else None, f"median across-pipe error (mm), {s}")
        m.add(f"AblGoAround{K}", fnum(D["goaround"], 0) if D else None, f"% runs with >= 1 go-around, {s}")
        for q in ("lock", "first", "ready"):
            v = D.get(f"p_{q}") if D else None
            m.add(f"AblP{q.capitalize()}{K}", (f"{v:.2f}" if v >= 0.01 else "<0.01") if v is not None else None,
                  f"exact McNemar p vs full TACG ({q}), {s}")

    m.sec("Exp. D: hover vs docked valve turning")
    cap = (T or {}).get("cap", {})

    def pick(mode, tau):
        D = (T or {}).get(mode)
        if D is None:
            return None
        return int(np.argmin(np.abs(D["tau"] - tau)))
    tau_hw = (T or {}).get("tau_hw", 0.052)
    ih, idk = pick("hover", tau_hw), pick("docked", tau_hw)
    Ph = T["hover"]["P"][ih] if ih is not None else None
    Pd = T["docked"]["P"][idk] if idk is not None else None
    m.add("PowerHover", fnum(Ph, 0) if Ph else None, f"W, mean power while turning in hover (tau = {tau_hw:g} N m)")
    m.add("PowerDocked", sig(Pd, 2) if Pd else None, f"W, mean power while turning docked, rotors off (tau = {tau_hw:g} N m)")
    m.add("HoverPower", fnum(Ph, 0) if Ph else None, "W, alias of PowerHover")
    m.add("DockedPower", sig(Pd, 2) if Pd else None, "W, alias of PowerDocked")
    m.add("PowerRatio", fnum(Ph / Pd, 0) if Ph and Pd else None, "hover / docked mean power")
    hz, hxy = hover_window()
    Hh = (T or {}).get("hover")
    never = Hh is not None and len(Hh["twin"]) and np.all(Hh["twin"] >= 8.0 - 1e-6)
    note = ("; the gate NEVER triggered in these runs (engage window timed out at 8 s in every hover trial, "
            "the turner engaged anyway)") if never else ""
    m.add("HoverWinZ", fnum(hz * 1000, 0), "mm, hover station-keeping gate |dz| for rim engagement "
          "(from scripts/exp4_hover_vs_docked.py)" + note)
    m.add("HoverWinXY", fnum(hxy * 1000, 0), "mm, hover station-keeping gate |dxy|" + note)
    m.add("YawAuthHover", sig(cap.get("hover_yaw_authority_Nm"), 2) if cap.get("hover_yaw_authority_Nm") else None,
          "N m, max yaw reaction torque available in hover")
    dyc, drc = cap.get("docked_yaw_capacity_Nm"), cap.get("docked_roll_capacity_Nm")
    m.add("TorqueDocked", fnum(dyc, 0) if dyc else None, "N m, docked yaw (valve-axis) capacity: LOWER BOUND, "
          "no slip at the largest applied torque (write as $\\geq$)")
    m.add("DockYawCap", fnum(dyc, 0) if dyc else None, "N m, docked yaw capacity (lower bound, >=)")
    m.add("DockRollCap", sig(drc, 2) if drc else None, "N m, docked roll capacity about the pipe axis (2 deg rotation)")
    if dyc and cap.get("hover_yaw_authority_Nm"):
        m.add("AnchorRatio", fnum(dyc / cap["hover_yaw_authority_Nm"], 0),
              "docked yaw capacity / hover yaw authority (lower bound)")
    D = (T or {}).get("docked")
    if D is not None and D["ok"].any() and (~D["ok"]).any():
        last_ok = D["tau"][D["ok"]].max()
        first_fail = D["tau"][(~D["ok"]) & (D["tau"] > last_ok)]
        m.add("TurnFricLimit", f"{sig(last_ok, 2)}--{sig(first_fail.min(), 2)}" if len(first_fail) else None,
              "N m, docked turning limit (last completed -- first stalled tau; vehicle does not move)")
    else:
        m.add("TurnFricLimit", None, "N m, docked turning limit")
    for mode, nm in (("hover", "Hover"), ("docked", "Docked")):
        D = (T or {}).get(mode)
        if D is None:
            m.add(f"MaxTau{nm}", None, "")
            m.add(f"MaxTauReliable{nm}", None, "")
            continue
        okt = D["tau"][D["ok"]]
        m.add(f"MaxTau{nm}", sig(okt.max(), 2) if len(okt) else "0", f"N m, largest tau completed ({mode})")
        rel = 0.0
        for tau, ok in zip(D["tau"], D["ok"]):
            if ok:
                rel = tau
            else:
                break
        m.add(f"MaxTauReliable{nm}", sig(rel, 2), f"N m, largest tau with all smaller tau completed ({mode})")
        m.add(f"MaxYaw{nm}", sig(D["dyaw"].max(), 2), f"deg, largest yaw excursion over the sweep ({mode})")
    turns = (M or {}).get("turns_cmd", 2.0) or 2.0

    def energy(mode, i):
        D = T[mode]
        if D["turned"][i] < 0.5:
            return None
        return D["E"][i] * (turns * 2 * math.pi / D["turned"][i]) / 1000.0
    Eh = energy("hover", ih) if ih is not None else None
    Ed = energy("docked", idk) if idk is not None else None
    m.add("EnergyHover", sig(Eh, 2) if Eh else None,
          f"kJ, energy for a {turns:g}-turn operation in hover (tau = {tau_hw:g} N m, scaled from 1 rev)")
    m.add("EnergyDocked", sig(Ed, 2) if Ed else None, f"kJ, same operation docked (rotors off, turner + avionics)")
    m.add("EnergyRatio", fnum(Eh / Ed, 0) if Eh and Ed else None, "hover / docked energy ratio")

    m.sec("Exp. E: full mission (" + (os.path.relpath(srcs.get("mission"), RES) if srcs.get("mission") else "missing") + ")")
    if M:
        m.add("MissionTime", fnum(M["t_total"], 1), "s, take-off to end of return leg (DONE)")
        m.add("MissionTurns", fnum(M["turns"], 1) if np.isfinite(M["turns"]) else fnum(M["turns_cmd"], 0),
              "valve turns completed")
        m.add("MissionLockTime", fnum(M["lock"], 2), "s, touchdown to lock (last TOUCHDOWN before DOCKED)")
        m.add("MissionReleaseTime", fnum(M["release"], 1), "s, RELEASE (spool-up) to clamps open (sliders < 5 %)")
        m.add("MissionTurnTime", fnum(M["turn_time"], 1), "s, duration of the TURN phase")
        m.add("MissionEnergy", fnum(M["energy"] / 1000, 1), "kJ, rotor energy for the whole mission")
        m.add("MissionTdErr", fnum(M["td"] * 1000, 0), "mm, horizontal touchdown error")
        m.add("MissionFirstTdOff", fnum(M["first_off"] * 1000, 0) if np.isfinite(M["first_off"]) else None,
              "mm, across-pipe offset of the first (failed) touchdown at first contact (dock at y = 0)")
        m.add("MissionFirstStroke", fnum(M["first_stroke"] * 100, 0) if np.isfinite(M["first_stroke"]) else None,
              "%, peak slider stroke during the first (failed) touchdown")
        mg = p.total_mass_nominal() * 9.81 if p else np.nan
        m.add("ReleaseG", fnum(M["release_thrust"] / mg, 2) if np.isfinite(M["release_thrust"] / mg) else None,
              "thrust/weight when the sliders start to open during RELEASE (nominal mass)")
    else:
        for n in ("MissionTime", "MissionLockTime", "MissionReleaseTime"):
            m.add(n, None, "")
        m.add("MissionTurns", "2", "valve turns commanded")

    header = ["% " + "=" * 69,
              "% figures/sim/results.tex -- simulation numbers used in root.tex.",
              "% AUTO-GENERATED by src/scripts/make_figures.py from src/results/*.json -- DO NOT EDIT BY HAND;",
              "% re-run the script instead. Values wrapped in \\tbd{...} could not be computed from the",
              "% available data (printed in red by root.tex). Units are given in the comments.",
              "% Sources: " + ", ".join(os.path.relpath(v, RES) for k, v in srcs.items()
                                         if k != "wind" and v) ,
              "% " + "=" * 69]
    txt = m.render(header)
    out = os.path.join(RES, "results.tex")
    with open(out, "w") as f:
        f.write(txt)
    info(f"wrote {os.path.relpath(out, SRC)}")
    return txt


# =============================================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--no-copy", action="store_true", help="do not copy into the paper / project page")
    args = ap.parse_args()
    set_style()
    warnings.filterwarnings("ignore", message=".*constrained_layout not applied.*")
    p = model_params()
    srcs = {}

    F = C = L = T = M = None
    d, src = load("exp1_flip.json")
    if d:
        srcs["exp1"] = src
        F = analyse_flip(d)
        fig_flip(F)
    d, src = load("exp2_capture.json")
    if d:
        srcs["exp2"] = src
        C = analyse_capture(d)
        fig_capture(C)
    cap_half = C["cap_lat"] if C else np.nan
    d, src = load("exp3_landing_render.json", ("exp3_landing.json",))
    if d:
        srcs["exp3"] = src
        srcs["wind"] = d.get("args", {}).get("wind")
        L = analyse_landing(d)
        if L:
            fig_landing(L, cap_half)
    A = None
    d, src = load("exp3_ablation_render.json")
    if d:
        srcs["exp3_ablation"] = src
        A = analyse_ablation(d)
    dd, sd = load("exp4_docked.json")
    dh, sh = load("exp4_hover.json")
    cap, sc = load("exp4b_capacity.json")
    for k, v in (("exp4_docked", sd), ("exp4_hover", sh), ("exp4b", sc)):
        if v:
            srcs[k] = v
    if dd or dh:
        T = analyse_turn(dd, dh, cap, p)
        fig_turn(T)
    d, src = load("mission_full.json", ("missions/proposed_render*.json", "missions/proposed_*.json"))
    if d:
        srcs["mission"] = src
        M = analyse_mission(d)
        M["src"] = src
        fig_mission(M)

    if not args.no_copy:
        copy_outputs()
    txt = write_macros(p, F, C, L, T, M, srcs, A)
    if not args.no_copy and os.path.isdir(PAPER):
        shutil.copyfile(os.path.join(RES, "results.tex"), os.path.join(PAPER, "results.tex"))
        info(f"copied results.tex to {PAPER}")
    if L and not args.no_video:
        try:
            make_video(L, cap_half, os.path.join(MEDIA, "sim_landing_mc_overlay.mp4"))
        except Exception as e:  # never let the video break the paper outputs
            warn(f"video failed: {e}")
    for _, fig in SAVED:
        plt.close(fig)
    print(txt)


if __name__ == "__main__":
    main()
