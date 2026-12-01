#!/usr/bin/env python3
"""Method figure: time-aligned, capture-gated (TACG) terminal landing guidance (no Isaac Sim needed).

Top row:    onboard RTX camera frame -> AprilTag + IMU-aided PnP -> (1) time-aligned bias fusion
            -> (2) outlier gates -> (3) capture funnel -> (4) lock-verified go-around -> clamp lock.
Bottom row: (a) why time alignment matters (illustrative 1-D, 10 cm/s drift, 0.45 s latency),
            (b) the capture funnel with the two real descents of results/mission_full.json,
            (c) the lock-verified go-around in the same mission (height and slider stroke).

Reads   results/mission_full.json, results/renders/onboard_apriltag.jpg
        (fallback: results/smoke/cam_down.png)
Writes  results/figures/method_pipeline.{pdf,png}
        ../ol-paper-aerial-valve-manipulator/figures/sim/method_pipeline.pdf  (if that dir exists)
        ../project-page/assets/img/method_pipeline.png                       (if that dir exists)

The guidance constants below mirror avm/mission.py (_vision_update, _descend); keep them in sync.
The drawing helpers (icons, funnel background, mission traces) are reused by
media/pipeline/make_method_explainer.py.

  tools/venv/bin/python src/scripts/make_method_figure.py [--no-copy]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import (Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle,  # noqa: E402
                                Wedge, Arc)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_figures as mf  # noqa: E402  (palette, rcParams, output targets)

SRC, ROOT, RES, FIG = mf.SRC, mf.ROOT, mf.RES, mf.FIG
INK, INK2, GRIDC, AXISC = mf.INK, mf.INK2, mf.GRIDC, mf.AXISC
BLUE, ORANGE, AQUA, GREY, NAVY = mf.BLUE, mf.ORANGE, mf.AQUA, mf.GREY, mf.NAVY
SURF = mf.SURF
LIGHTBLUE = "#e8f1fc"     # component box fill (blue = proposed guidance, as in all paper figures)
LIGHTGREY = "#f3f3f3"     # sensing box fill
CAMERA_IMG = [os.path.join(RES, "renders", "onboard_apriltag.jpg"),
              os.path.join(ROOT, "project-page", "assets", "img", "sim_onboard_aruco.jpg"),
              os.path.join(RES, "smoke", "cam_down.png")]

# --------------------------------------------------------------------------------------------- method constants
CAPTURE_HALF_MM = 22.5    # clamp capture tolerance across the pipe (Exp. 2)
RF0, RF1 = 0.02, 0.10     # funnel radius r_f(h) = RF0 + RF1 * h  [m]
HOVER_K = 1.5             # descent rate reaches zero at HOVER_K * r_f
H_FINAL = 0.12            # below this height: constant 0.22 m/s
LOCK_TIMEOUT = 3.5        # s after touchdown
GA_CLIMB = 0.7            # m above the dock
REPROJ_PX, INIT_AGREE, INNOV_GATE, K_LP = 2.5, 0.10, 0.35, 0.35
# illustrative 1-D time-alignment example (panel a)
DRIFT, TAU, BIAS = 0.10, 0.45, 0.12   # m/s, s, m


def r_f(h):
    return RF0 + RF1 * np.maximum(h, 0.0)


# --------------------------------------------------------------------------------------------- mission data
def load_mission(path=None):
    """Two terminal descents (true horizontal error vs height above the dock), touchdowns and the go-around."""
    path = path or os.path.join(RES, "mission_full.json")
    with open(path) as f:
        d = json.load(f)
    L = d["log"]
    col = lambda k: np.array([r.get(k, np.nan) for r in L], float)  # noqa: E731
    t, x, y, z = col("t"), col("x"), col("y"), col("z")
    stroke = np.maximum(col("sF"), col("sB"))
    res = d["result"]
    # dock pose: final_err = p_true - dock, recorded at the lock instant
    i = int(np.argmin(np.abs(t - res["t_lock"])))
    dock = np.array([x[i], y[i], z[i]]) - np.array(res["final_err"])
    ev = [(float(tt), p) for tt, p in d["events"]]
    desc = [tt for tt, p in ev if p == "DESCEND"]
    tds = [tt for tt, p in ev if p == "TOUCHDOWN"]
    gas = [tt for tt, p in ev if p == "GOAROUND"]
    t_dock = next(tt for tt, p in ev if p == "DOCKED")
    ex, ey, h = (x - dock[0]) * 1e3, (y - dock[1]) * 1e3, z - dock[2]
    exy = np.hypot(ex, ey)
    out = dict(t=t, h=h, exy=exy, ey=ey, stroke=stroke, dock=dock, events=ev, tds=tds, gas=gas, t_dock=t_dock,
               descents=[], contacts=[])
    for k, td in enumerate(tds[:2]):
        t0 = desc[k]
        t1 = gas[0] if k == 0 and gas else t_dock
        w = (t >= t0) & (t <= t1)
        c = np.nonzero(w & (stroke > 0.03))[0]
        ic = c[0] if len(c) else np.nonzero(w)[0][-1]
        m = (t >= t0) & (t <= t[ic])
        out["descents"].append(dict(t=t[m], exy=exy[m], h=h[m]))
        out["contacts"].append(dict(t=t[ic], exy=exy[ic], ey=abs(ey[ic]), h=h[ic],
                                    stroke=float(np.nanmax(stroke[(t >= td) & (t <= t1)])) * 100,
                                    locked=(k == len(tds[:2]) - 1 and res.get("locked", False))))
    if gas:  # go-around climb: from leaving the pipe to the start of the next descent
        m = (t >= gas[0]) & (t <= desc[1])
        out["goaround"] = dict(t=t[m], exy=exy[m], h=h[m])
    out["t_lock_after_td"] = t_dock - tds[-1]
    return out


# --------------------------------------------------------------------------------------------- icons
# Every icon is drawn in data coordinates of an axes with equal x/y scaling, centred on (cx, cy), size s.
def icon_tag(ax, cx, cy, s, lw=0.6, z=5):
    """AprilTag-like 6x6 code with a black border, plus a green detection outline."""
    bits = ["111111", "100101", "110011", "101001", "100111", "111111"]
    n = 6
    c = s / n
    x0, y0 = cx - s / 2, cy - s / 2
    ax.add_patch(Rectangle((x0, y0), s, s, fc="white", ec="none", zorder=z))
    for r, row in enumerate(bits):
        for k, b in enumerate(row):
            if b == "1":
                ax.add_patch(Rectangle((x0 + k * c, y0 + (n - 1 - r) * c), c, c, fc="#151515", ec="none", zorder=z))
    ax.add_patch(Rectangle((x0 - 0.06 * s, y0 - 0.06 * s), 1.12 * s, 1.12 * s, fc="none", ec=AQUA, lw=lw * 1.6,
                           zorder=z + 1))


def icon_ring(ax, cx, cy, s, hi=3, n=12, color=BLUE, z=5):
    """Ring buffer: n slots, the capture-time slot highlighted."""
    r = s / 2
    for k in range(n):
        a0 = 90 - (k + 1) * 360 / n
        fc = color if k == hi else ("#bcd4f2" if k < hi else "#e3e3e3")
        ax.add_patch(Wedge((cx, cy), r, a0 + 2, a0 + 360 / n - 2, width=0.42 * r, fc=fc, ec="white", lw=0.3,
                           zorder=z))
    ax.add_patch(FancyArrowPatch((cx, cy), (cx + 0.45 * r * math.cos(math.radians(90 - (hi + .5) * 360 / n)),
                                            cy + 0.45 * r * math.sin(math.radians(90 - (hi + .5) * 360 / n))),
                                 arrowstyle="-|>,head_length=2,head_width=1.4", lw=0.7, color=INK, zorder=z + 1,
                                 mutation_scale=1, shrinkA=0, shrinkB=0))


def icon_gate(ax, cx, cy, s, z=5, lw=0.9):
    """Gate: three fixes arrive, two pass (check), one is rejected (cross)."""
    w, hh = s, s * 0.8
    ax.add_patch(Rectangle((cx - 0.06 * w, cy - hh / 2), 0.12 * w, hh, fc=INK2, ec="none", zorder=z))
    ax.add_patch(Rectangle((cx - 0.06 * w, cy - 0.12 * hh), 0.12 * w, 0.24 * hh, fc="white", ec="none", zorder=z + 1))
    for dy, ok in ((0.0, True), (0.34, False), (-0.34, False)):
        yy = cy + dy * hh
        if ok:
            ax.add_patch(FancyArrowPatch((cx - 0.5 * w, yy), (cx + 0.5 * w, yy), arrowstyle="-|>", color=BLUE,
                                         lw=lw, mutation_scale=4 * s / 0.2, shrinkA=0, shrinkB=0, zorder=z + 2))
        else:
            ax.add_patch(FancyArrowPatch((cx - 0.5 * w, yy), (cx - 0.1 * w, yy), arrowstyle="-", color=ORANGE,
                                         lw=lw, shrinkA=0, shrinkB=0, zorder=z + 2))
            q = 0.07 * w
            ax.plot([cx - 0.1 * w - q, cx - 0.1 * w + q], [yy - q, yy + q], color=ORANGE, lw=lw, zorder=z + 2,
                    solid_capstyle="butt")
            ax.plot([cx - 0.1 * w - q, cx - 0.1 * w + q], [yy + q, yy - q], color=ORANGE, lw=lw, zorder=z + 2,
                    solid_capstyle="butt")


def icon_funnel(ax, cx, cy, s, z=5, color=AQUA):
    """Funnel narrowing to the capture window, with a descent arrow."""
    w, hh = s, s * 0.85
    top, bot = cy + hh / 2, cy - hh / 2
    ax.add_patch(Polygon([(cx - 0.75 * w, top), (cx + 0.75 * w, top), (cx + 0.1 * w, bot), (cx - 0.1 * w, bot)],
                         closed=True, fc=color, alpha=0.30, ec="none", zorder=z))
    ax.add_patch(Polygon([(cx - 0.5 * w, top), (cx + 0.5 * w, top), (cx + 0.07 * w, bot), (cx - 0.07 * w, bot)],
                         closed=True, fc=color, alpha=0.55, ec=color, lw=0.6, zorder=z + 1))
    ax.add_patch(FancyArrowPatch((cx, top + 0.05 * hh), (cx, bot - 0.12 * hh), arrowstyle="-|>", color=INK,
                                 lw=0.8, mutation_scale=4 * s / 0.2, shrinkA=0, shrinkB=0, zorder=z + 2))
    ax.plot([cx - 0.22 * w, cx + 0.22 * w], [bot - 0.16 * hh] * 2, color=BLUE, lw=1.6, zorder=z + 2,
            solid_capstyle="butt")


def icon_goaround(ax, cx, cy, s, z=5, color=NAVY, lw=1.0):
    """Circular arrow (go-around loop) over a pipe section."""
    r = 0.36 * s
    ax.add_patch(Arc((cx, cy + 0.08 * s), 2 * r, 2 * r, theta1=-60, theta2=220, color=color, lw=lw, zorder=z))
    a = math.radians(-60)
    p1 = (cx + r * math.cos(a), cy + 0.08 * s + r * math.sin(a))
    p0 = (p1[0] - 0.12 * s * math.cos(math.radians(30)), p1[1] - 0.12 * s * math.sin(math.radians(30)))
    ax.add_patch(FancyArrowPatch(p0, (p1[0] + 0.02 * s, p1[1] + 0.012 * s), arrowstyle="<|-", color=color, lw=lw,
                                 mutation_scale=4 * s / 0.2, shrinkA=0, shrinkB=0, zorder=z))
    ax.add_patch(Circle((cx, cy - 0.38 * s), 0.11 * s, fc="#4a90d9", ec=INK2, lw=0.4, zorder=z))


def icon_lock(ax, cx, cy, s, z=5, color=NAVY, closed=True):
    """Padlock."""
    bw, bh = 0.62 * s, 0.48 * s
    ax.add_patch(FancyBboxPatch((cx - bw / 2, cy - 0.5 * s), bw, bh, boxstyle=f"round,pad=0,rounding_size={0.08 * s}",
                                fc=color, ec="none", zorder=z))
    r = 0.2 * s
    sh = 0.12 * s if closed else 0.24 * s
    ax.add_patch(Arc((cx, cy - 0.02 * s + sh), 2 * r, 2 * r, theta1=0, theta2=180, color=color, lw=1.6 * s / 0.22,
                     zorder=z))
    ax.plot([cx - r, cx - r], [cy - 0.05 * s, cy - 0.02 * s + sh], color=color, lw=1.6 * s / 0.22, zorder=z,
            solid_capstyle="butt")
    ax.plot([cx + r, cx + r], [cy - 0.05 * s if closed else cy + 0.1 * s, cy - 0.02 * s + sh], color=color,
            lw=1.6 * s / 0.22, zorder=z, solid_capstyle="butt")
    ax.add_patch(Circle((cx, cy - 0.27 * s), 0.06 * s, fc="white", ec="none", zorder=z + 1))


def badge(ax, cx, cy, r, num, color=BLUE, fs=6.5, z=8):
    ax.add_patch(Circle((cx, cy), r, fc=color, ec="white", lw=0.6, zorder=z))
    ax.text(cx, cy - 0.004, str(num), color="white", ha="center", va="center", fontsize=fs, fontweight="bold",
            zorder=z + 1)


def load_camera():
    for p in CAMERA_IMG:
        if os.path.isfile(p):
            img = plt.imread(p)
            if "sim_onboard_aruco" in p:      # 1920x1080 letterboxed frame: keep tags and pipe, drop the HUD text
                img = img[215:935, 650:1590]
            return img
    mf.warn("no onboard camera image found")
    return np.full((300, 400, 3), 0.85)


# --------------------------------------------------------------------------------------------- shared panel drawing
def funnel_background(ax, hmax, xmin, xmax, alpha=1.0, labels=True, fs=6.5, capture=True):
    """Funnel regions in (|e_xy| [mm], h [m]) coordinates on a log-x axes."""
    hh = np.linspace(0, hmax, 200)
    f = r_f(hh) * 1e3
    ax.fill_betweenx(hh, xmin, f, color=AQUA, alpha=0.20 * alpha, lw=0, zorder=0)
    ax.fill_betweenx(hh, f, HOVER_K * f, color=AQUA, alpha=0.08 * alpha, lw=0, zorder=0)
    ax.plot(f, hh, color=AQUA, lw=1.0, zorder=2)
    ax.plot(HOVER_K * f, hh, color=AQUA, lw=0.8, ls=(0, (3, 2)), zorder=2)
    ax.axhspan(0, H_FINAL, color="#000000", alpha=0.045 * alpha, lw=0, zorder=0)
    if capture:
        ax.plot([xmin, CAPTURE_HALF_MM], [0, 0], color=BLUE, lw=2.6, solid_capstyle="butt", zorder=3, clip_on=False)


def time_alignment_series(t):
    """Illustrative 1-D example (cm): true position, INS estimate, fix captured at t_c = 0."""
    p = DRIFT * t * 100
    return p, p + BIAS * 100


# --------------------------------------------------------------------------------------------- figure
def draw_box(ax, x, y, w, h, fc, ec, title, lines, num=None, numc=BLUE, fs_t=7, fs=6.5, icon=None, icon_h=0.26):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.06", fc=fc, ec=ec, lw=0.7,
                                zorder=2))
    top = y + h - 0.06
    if num is not None:
        badge(ax, x + 0.02, y + h - 0.02, 0.085, num, numc)
    ax.text(x + w / 2, top, title, ha="center", va="top", fontsize=fs_t, fontweight="bold", color=INK, zorder=4,
            linespacing=1.05)
    nt = title.count("\n") + 1
    yi = top - nt * fs_t * 1.18 / 72 - 0.03 - icon_h / 2
    if icon:
        icon(x + w / 2, yi, icon_h)
    yt = yi - icon_h / 2 - 0.04
    ax.text(x + w / 2, yt, "\n".join(lines), ha="center", va="top", fontsize=fs, color=INK, zorder=4,
            linespacing=1.36)


def arrow(ax, x0, y0, x1, y1, color=INK2, lw=0.9, ms=6, z=3, **kw):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", color=color, lw=lw, mutation_scale=ms,
                                 shrinkA=0, shrinkB=0, zorder=z, **kw))


def make_figure(M):
    mf.set_style()
    FW, FH = mf.COL2, 3.2
    fig = plt.figure(figsize=(FW, FH))
    ax0 = fig.add_axes([0, 0, 1, 1])
    ax0.axis("off")
    ax0.set_zorder(-1)

    # ---------------- top row: pipeline
    bh = 1.13
    y0 = FH - 0.11 - bh
    yc = y0 + bh / 2
    xs = [0.0, 1.02, 2.10, 3.18, 4.26, 5.34, 6.42]
    ws = [0.92, 0.98, 0.98, 0.98, 0.98, 0.98, 0.74]
    # (0) camera thumbnail
    img = load_camera()
    ih, iw = img.shape[:2]
    tw = ws[0]
    th = tw * ih / iw
    ty = y0 + bh - th
    ax0.imshow(img, extent=(xs[0], xs[0] + tw, ty, ty + th), zorder=2, interpolation="lanczos")
    ax0.add_patch(Rectangle((xs[0], ty), tw, th, fc="none", ec=AXISC, lw=0.6, zorder=3))
    ax0.text(xs[0] + tw / 2, ty - 0.05, "Onboard camera\n(RTX render,\ntags detected)", ha="center", va="top",
             fontsize=6.5, color=INK, linespacing=1.1)
    ax0.set_aspect("auto")
    ax0.set_xlim(0, FW)
    ax0.set_ylim(0, FH)
    hat_p, hat_b, bb = r"\hat{\mathbf{p}}", r"\hat{\mathbf{b}}", r"\mathbf{b}"
    pcam = r"\mathbf{p}_\mathrm{cam}"
    # (P) PnP
    draw_box(ax0, xs[1], y0, ws[1], bh, LIGHTGREY, AXISC, "AprilTag +\nIMU-aided PnP",
             [f"fix ${pcam}$ at $t_c$", r"arrives at $t_c+\tau$", "(RPi: 4 Hz, 0.45 s)"],
             icon=lambda cx, cy, s: icon_tag(ax0, cx, cy, s * 0.85))
    # (1) time alignment
    draw_box(ax0, xs[2], y0, ws[2], bh, LIGHTBLUE, BLUE, "Time-aligned\nbias fusion",
             [f"INS ${hat_p}(t)$, 8 s buffer", f"${bb}={hat_p}(t_c)-{pcam}$", f"guide on ${hat_p}-{hat_b}$"],
             num=1, icon=lambda cx, cy, s: icon_ring(ax0, cx, cy, s))
    # (2) gates
    draw_box(ax0, xs[3], y0, ws[3], bh, LIGHTBLUE, BLUE, "Outlier\ngates",
             [r"reproj. error $\leq$ 2.5 px", r"init.: 2 fixes $\leq$ 10 cm",
              f"$|{bb}-{hat_b}|\\leq$ 0.35 m", r"low-pass, $k$ = 0.35"],
             num=2, icon=lambda cx, cy, s: icon_gate(ax0, cx, cy, s))
    # (3) funnel
    draw_box(ax0, xs[4], y0, ws[4], bh, LIGHTBLUE, BLUE, "Capture\nfunnel",
             [r"$r_f$ = 2 cm + 0.10 $h$", r"hover at 1.5 $r_f$", "ends at 20 mm", "(capture: 22.5 mm)"],
             num=3, icon=lambda cx, cy, s: icon_funnel(ax0, cx, cy, s * 0.8))
    # (4) go-around
    draw_box(ax0, xs[5], y0, ws[5], bh, LIGHTBLUE, BLUE, "Lock-verified\ngo-around",
             ["lock sensed (slider)", "none 3.5 s after", "touchdown: climb", r"0.7 m, retry ($\leq$2)"],
             num=4, icon=lambda cx, cy, s: icon_goaround(ax0, cx, cy, s))
    # output: locked
    xl, wl = xs[6], ws[6]
    ax0.add_patch(FancyBboxPatch((xl, y0 + 0.22), wl, bh - 0.44, boxstyle="round,pad=0,rounding_size=0.06",
                                 fc=NAVY, ec=NAVY, lw=0.7, zorder=2))
    icon_lock(ax0, xl + wl / 2, yc + 0.1, 0.26, color="white", z=4)
    ax0.text(xl + wl / 2, yc - 0.14, "Clamps\nlocked", ha="center", va="top", fontsize=7, fontweight="bold",
             color="white", zorder=4, linespacing=1.05)
    for k in range(6):
        xa = xs[k] + ws[k]
        arrow(ax0, xa + 0.015, yc, xs[k + 1] - 0.015, yc, ms=6)
    # retry loop (4) -> (3) under the boxes
    ax0.add_patch(FancyArrowPatch((xs[5] + ws[5] * 0.5, y0 - 0.01), (xs[4] + ws[4] * 0.5, y0 - 0.01),
                                  connectionstyle="arc3,rad=-0.25", arrowstyle="-|>", color=NAVY, lw=0.8,
                                  mutation_scale=6, ls=(0, (3, 1.5)), zorder=3, shrinkA=0, shrinkB=0))
    ax0.text((xs[4] + ws[4] * 0.5 + xs[5] + ws[5] * 0.5) / 2, y0 - 0.215, "retry", ha="center", va="center",
             fontsize=6.5, color=NAVY, zorder=4)

    # ---------------- bottom row
    yb, hb = 0.33, 1.13
    axa = fig.add_axes([0.35 / FW, yb / FH, 1.80 / FW, hb / FH])
    axb = fig.add_axes([2.80 / FW, yb / FH, 1.90 / FW, hb / FH])
    axc = fig.add_axes([5.30 / FW, yb / FH, 1.46 / FW, hb / FH])
    for ax in (axa, axb, axc):
        ax.tick_params(labelsize=6.5)
    title_y = yb + hb + 0.13

    def ptitle(x, label, txt, num):
        ax0.text(x, title_y, label, ha="left", va="center", fontsize=7.5, fontweight="bold", color=INK)
        badge(ax0, x + 0.23, title_y, 0.075, num, fs=6)
        ax0.text(x + 0.34, title_y, txt, ha="left", va="center", fontsize=7.5, color=INK)

    ptitle(0.02, "(a)", "Time alignment (illustrative, 1-D)", 1)
    ptitle(2.50, "(b)", "Capture funnel, real mission descents", 3)
    ptitle(5.00, "(c)", "Lock check and go-around", 4)

    # (a) time alignment ------------------------------------------------------------------
    tt = np.linspace(-0.85, 0.75, 100)
    p, ph = time_alignment_series(tt)
    tc, ta = 0.0, TAU
    pa, pha = time_alignment_series(np.array([ta]))
    pa, pha = float(pa[0]), float(pha[0])
    axa.plot(tt, p, color=INK, lw=1.1, zorder=3)
    axa.plot(tt, ph, color=GREY, lw=1.0, ls=(0, (3, 1.6)), zorder=3)
    tb = np.arange(-0.8, ta + 1e-6, 0.1)  # ring-buffer samples
    axa.plot(tb, time_alignment_series(tb)[1], "o", ms=2.2, color=GREY, zorder=4)
    axa.plot([tc], [BIAS * 100], "o", ms=4.4, mfc="white", mec=BLUE, mew=1.1, zorder=5)
    axa.plot([tc], [0], "D", ms=4.2, color=INK, zorder=5)
    axa.add_patch(Rectangle((ta - 0.06, pa - CAPTURE_HALF_MM / 10), 0.08, 2 * CAPTURE_HALF_MM / 10, fc=BLUE,
                            alpha=0.18, ec="none", zorder=1))
    arrow(axa, tc, BIAS * 100, tc, 0.45, color=BLUE, lw=0.9, ms=5, z=4)
    axa.text(tc - 0.035, BIAS * 55, r"$b$", color=BLUE, fontsize=7.5, ha="right", va="center")
    arrow(axa, ta - 0.02, pha, ta - 0.02, pa + 0.45, color=BLUE, lw=0.9, ms=5, z=4)
    arrow(axa, ta + 0.07, pha, ta + 0.07, 0.45, color=ORANGE, lw=0.9, ms=5, z=4)
    axa.plot([ta - 0.02], [pa], "o", ms=4.2, color=BLUE, zorder=6)
    axa.plot([ta + 0.07], [0], "s", ms=3.8, color=ORANGE, zorder=6)
    axa.plot([ta + 0.07, ta + 0.2], [0, 0], color=ORANGE, lw=0.6, zorder=4)
    axa.plot([ta + 0.07, ta + 0.2], [pa, pa], color=INK2, lw=0.5, ls=":", zorder=4)
    axa.annotate("", xy=(ta + 0.17, 0), xytext=(ta + 0.17, pa),
                 arrowprops=dict(arrowstyle="<|-|>,head_length=0.25,head_width=0.12", color=ORANGE, lw=0.7,
                                 shrinkA=0, shrinkB=0))
    axa.text(ta + 0.21, pa / 2, "4.5\ncm", color=ORANGE, fontsize=6.5, ha="left", va="center",
             fontweight="bold", linespacing=1.0)
    axa.text(ta - 0.06, pa + 2.5, "aligned", color=BLUE, fontsize=6.5, ha="right", va="center",
             fontweight="bold")
    axa.text(ta + 0.1, -2.3, "naive", color=ORANGE, fontsize=6.5, ha="left", va="center", fontweight="bold")
    yl = -6.4
    axa.annotate("", xy=(ta, yl), xytext=(tc, yl),
                 arrowprops=dict(arrowstyle="<|-|>,head_length=0.3,head_width=0.13", color=INK, lw=0.7,
                                 shrinkA=0, shrinkB=0))
    axa.text((tc + ta) / 2, yl - 0.7, r"$\tau$ = 0.45 s", fontsize=6.5, ha="center", va="top", color=INK)
    axa.plot([tc, tc], [yl, 0], color=INK2, lw=0.4, ls=":", zorder=1)
    axa.plot([ta, ta], [yl, pa], color=INK2, lw=0.4, ls=":", zorder=1)
    axa.text(-0.80, -8.0 - 1.4, "true path, 10 cm/s", color=INK, fontsize=6.5, ha="left", va="top",
             rotation=math.degrees(math.atan2(10, 1)), transform_rotates_text=True, rotation_mode="anchor")
    axa.text(-0.80, 4.0 + 3.3, "INS estimate (buffered)", color=INK2, fontsize=6.5, ha="left", va="bottom",
             rotation=math.degrees(math.atan2(10, 1)), transform_rotates_text=True, rotation_mode="anchor")
    axa.text(-0.43, 0.9, r"fix $p_\mathrm{cam}(t_c)$", color=INK, fontsize=6.5, ha="center", va="bottom")
    axa.set_xlim(-0.85, 0.85)
    axa.set_ylim(-13, 23)
    axa.set_xticks([tc, ta])
    axa.set_xticklabels([r"$t_c$", r"$t_c+\tau$"])
    axa.set_ylabel("Across-pipe position (cm)", fontsize=6.5, labelpad=1)
    axa.set_yticks([0, 10, 20])
    axa.grid(axis="x", visible=False)

    # (b) funnel ---------------------------------------------------------------------------
    hmax = 2.25
    xmin, xmax = 5, 800
    funnel_background(axb, hmax, xmin, xmax)
    D1, D2 = M["descents"][:2]
    C1, C2 = M["contacts"][:2]
    L1C = "#7fb2ea"
    axb.plot(D1["exy"], D1["h"], color=L1C, lw=1.0, zorder=4)
    if "goaround" in M:
        G = M["goaround"]
        axb.plot(G["exy"], G["h"], color=INK2, lw=0.9, ls=(0, (1, 1.3)), zorder=4)
    axb.plot(D2["exy"], D2["h"], color=NAVY, lw=1.1, zorder=5)
    mk1 = dict(marker="o", ms=4.5, mfc="white", mec=ORANGE, mew=1.2, ls="none")
    mk2 = dict(marker="o", ms=4.5, color=NAVY, mec="white", mew=0.5, ls="none")
    axb.plot([C1["exy"]], [C1["h"]], zorder=7, **mk1)
    axb.plot([C2["exy"]], [C2["h"]], zorder=7, **mk2)
    axb.set_xscale("log")
    axb.set_xlim(xmin, xmax)
    axb.set_ylim(-0.04, hmax)
    mf.plain_log(axb, "x")
    axb.set_xticks([10, 22.5, 100, 500])
    axb.set_xticklabels(["10", "22.5", "100", "500"])
    axb.get_xticklabels()[1].set_color(BLUE)
    axb.get_xticklabels()[1].set_fontweight("bold")
    axb.set_yticks([0, 0.5, 1.0, 1.5, 2.0])
    axb.set_xlabel("True horizontal error (mm)", fontsize=6.5, labelpad=1)
    axb.set_ylabel("Height above dock (m)", fontsize=6.5, labelpad=1)
    axb.grid(which="minor", visible=False)
    G7 = "#007a62"
    axb.text(8.0, 1.95, "full\nrate", color=G7, fontsize=6.5, ha="center", va="center", linespacing=1.0)
    axb.text(r_f(1.25) * 1e3 * 0.93, 1.25, r"$r_f$", color=G7, fontsize=7, ha="right", va="center")
    axb.text(HOVER_K * r_f(0.5) * 1e3 * 1.08, 0.5, r"1.5 $r_f$", color=G7, fontsize=6.5, ha="left", va="center")
    axb.text(560, 1.72, "1st\ndescent", color="#3f86d8", fontsize=6.5, ha="center", va="center", linespacing=1.0)
    axb.text(215, 0.80, "2nd descent", color=NAVY, fontsize=6.5, ha="left", va="bottom")
    axb.text(560, 0.22, "go-\naround", color=INK2, fontsize=6.5, ha="center", va="center", linespacing=1.0)
    for yy, mk, txt, c in ((1.42, mk1, "no lock", "#c0501c"), (1.22, mk2, "locked", NAVY)):
        axb.plot([300], [yy], **mk)
        axb.text(340, yy, txt, color=c, fontsize=6.5, ha="left", va="center")

    # (c) go-around timeline ---------------------------------------------------------------
    t, h, s = M["t"], M["h"], np.clip(M["stroke"] * 100, 0, 100)
    td1, td2, ga, tdk = M["tds"][0], M["tds"][1], M["gas"][0], M["t_dock"]
    tlo, thi = td1 - 0.9, tdk + 2.2
    w = (t >= tlo) & (t <= thi)
    axc.axvspan(td1, ga, color=ORANGE, alpha=0.10, lw=0, zorder=0)
    axc.axvspan(ga, ga + 2.5, color=GREY, alpha=0.13, lw=0, zorder=0)
    axc.axvspan(tdk, thi, color=BLUE, alpha=0.12, lw=0, zorder=0)
    SC = 0.8   # stroke 100 % drawn at 0.8 m
    axc.plot(t[w], s[w] / 100 * SC, color=AQUA, lw=1.1, zorder=3)
    axc.plot(t[w], h[w], color=NAVY, lw=1.1, zorder=4)
    axc.set_xlim(tlo, thi)
    axc.set_ylim(-0.05, 1.08)
    axc.set_ylabel("Height above dock (m)", fontsize=6.5, labelpad=1, color=NAVY)
    axc.set_xlabel("Mission time (s)", fontsize=6.5, labelpad=1)
    axc.set_yticks([0, 0.4, 0.8])
    sec = axc.secondary_yaxis("right", functions=(lambda v: v / SC * 100, lambda v: v / 100 * SC))
    sec.set_yticks([0, 50, 100])
    sec.tick_params(labelsize=6.5, colors=AXISC, labelcolor=G7)
    sec.set_ylabel("Slider stroke (%)", fontsize=6.5, color=G7, labelpad=1)
    sec.spines["right"].set_visible(True)
    sec.spines["right"].set_color(AXISC)
    axc.text((td1 + ga) / 2, 1.03, "no lock\nin 3.5 s", ha="center", va="top", fontsize=6.5, color="#c0501c",
             linespacing=1.0)
    axc.text(ga + 0.75, 1.03, "go-around", ha="center", va="top", fontsize=6.5, color=INK2, rotation=90)
    axc.text((tdk + thi) / 2, 1.03, "locked", ha="center", va="top", fontsize=6.5, color=NAVY,
             fontweight="bold")
    c1s = M["contacts"][0]["stroke"]
    axc.annotate(f"{c1s:.0f} %", xy=(td1 + 1.75, c1s / 100 * SC + 0.01), xytext=(td1 + 1.75, 0.55),
                 fontsize=6.5, color=G7, ha="center", va="bottom",
                 arrowprops=dict(arrowstyle="-", color=G7, lw=0.5, shrinkA=0, shrinkB=0))
    k1 = np.argmin(np.abs(t - td1))
    axc.plot([td1], [h[k1]], zorder=6, **dict(mk1, ms=4.2))
    k2 = np.argmin(np.abs(t - td2))
    axc.plot([td2], [h[k2]], zorder=6, **dict(mk2, ms=4.2))
    axc.grid(axis="x", visible=False)
    return fig


def save(fig, name, copy=True):
    os.makedirs(FIG, exist_ok=True)
    pdf, png = os.path.join(FIG, name + ".pdf"), os.path.join(FIG, name + ".png")
    fig.savefig(pdf)
    fig.savefig(png, dpi=330, facecolor=SURF)
    mf.info(f"wrote {os.path.relpath(pdf, SRC)} (+png)")
    if not copy:
        return
    if mf._target_ok(mf.PAPER, "AVM_PAPER_DIR") and os.path.isdir(mf.PAPER):
        shutil.copyfile(pdf, os.path.join(mf.PAPER, name + ".pdf"))
        mf.info(f"copied {name}.pdf to {mf.PAPER}")
    if mf._target_ok(mf.WEB, "AVM_WEB_DIR") and os.path.isdir(mf.WEB):
        mf.web_png(fig, os.path.join(mf.WEB, name + ".png"), width_px=1800, max_bytes=450_000)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-copy", action="store_true", help="only write results/figures/")
    args = ap.parse_args()
    M = load_mission()
    c1, c2 = M["contacts"][:2]
    mf.info(f"dock {np.round(M['dock'], 4)}; 1st contact |e_xy| {c1['exy']:.1f} mm (across {c1['ey']:.1f} mm, "
            f"stroke {c1['stroke']:.0f} %); 2nd {c2['exy']:.1f} mm (across {c2['ey']:.1f} mm), "
            f"locked {M['t_lock_after_td']:.2f} s after touchdown")
    fig = make_figure(M)
    save(fig, "method_pipeline", copy=not args.no_copy)
    plt.close(fig)


if __name__ == "__main__":
    main()
