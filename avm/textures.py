"""Deterministic procedural textures (no external downloads) for the industrial environment."""
from __future__ import annotations

import os
import numpy as np
import cv2

TEX_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "assets", "textures"))


def _fbm(h, w, rng, octaves=6, base=4):
    out = np.zeros((h, w), np.float32)
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        n = base * 2 ** o
        g = rng.random((n + 1, n + 1)).astype(np.float32)
        out += amp * cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC)
        tot += amp
        amp *= 0.5
    out /= tot
    return (out - out.min()) / (out.max() - out.min() + 1e-9)


def _save(name, img):
    os.makedirs(TEX_DIR, exist_ok=True)
    path = os.path.join(TEX_DIR, name)
    if not os.path.exists(path):
        cv2.imwrite(path, img)
    return path


def concrete(size=1024, seed=1):
    rng = np.random.default_rng(seed)
    n = _fbm(size, size, rng)
    fine = rng.normal(0, 1, (size, size)).astype(np.float32)
    fine = cv2.GaussianBlur(fine, (0, 0), 0.8)
    stains = _fbm(size, size, rng, octaves=4, base=2)
    base = 0.56 + 0.10 * (n - 0.5) + 0.025 * fine - 0.12 * np.clip(stains - 0.6, 0, 1)
    img = np.stack([base * 0.98, base * 0.97, base * 0.93], -1)
    # expansion joints every half texture
    for k in (0, size // 2):
        img[max(k - 2, 0):k + 2, :] *= 0.55
        img[:, max(k - 2, 0):k + 2] *= 0.55
    rough = np.clip(0.75 + 0.15 * (n - 0.5) + 0.1 * stains, 0, 1)
    return (_save("concrete_albedo.png", np.clip(img[..., ::-1] * 255, 0, 255).astype(np.uint8)),
            _save("concrete_rough.png", (rough * 255).astype(np.uint8)))


def asphalt(size=1024, seed=2):
    rng = np.random.default_rng(seed)
    n = _fbm(size, size, rng)
    grain = (rng.random((size, size)) ** 6).astype(np.float32)
    base = 0.13 + 0.05 * n + 0.15 * grain
    img = np.stack([base, base, base * 1.02], -1)
    return _save("asphalt_albedo.png", np.clip(img[..., ::-1] * 255, 0, 255).astype(np.uint8))


def galvanized(size=512, seed=3):
    rng = np.random.default_rng(seed)
    n = _fbm(size, size, rng, octaves=5, base=8)
    spangle = cv2.GaussianBlur((rng.random((size // 8, size // 8)) > 0.5).astype(np.float32), (0, 0), 0.6)
    spangle = cv2.resize(spangle, (size, size), interpolation=cv2.INTER_NEAREST)
    base = 0.62 + 0.08 * (n - 0.5) + 0.04 * spangle
    img = np.stack([base, base * 1.01, base * 1.03], -1)
    return _save("galvanized_albedo.png", np.clip(img[..., ::-1] * 255, 0, 255).astype(np.uint8))


def painted_weathered(color, name, size=512, seed=4):
    """Painted steel with dirt/rust streaks running downward (v axis)."""
    rng = np.random.default_rng(seed)
    n = _fbm(size, size, rng, octaves=5, base=4)
    streak = rng.random((1, size)).astype(np.float32)
    streak = cv2.GaussianBlur(np.repeat(streak, size, 0), (0, 0), 2.0)
    fade = np.linspace(0.2, 1.0, size)[:, None]
    dirt = np.clip((streak - 0.75) * 4, 0, 1) * fade + 0.5 * np.clip(n - 0.7, 0, 1)
    c = np.array(color, np.float32)[None, None, :]
    rust = np.array([0.35, 0.18, 0.08], np.float32)[None, None, :]
    img = c * (0.92 + 0.12 * (n[..., None] - 0.5)) * (1 - dirt[..., None]) + rust * dirt[..., None]
    return _save(f"{name}_albedo.png", np.clip(img[..., ::-1] * 255, 0, 255).astype(np.uint8))


def grating(size=512):
    img = np.full((size, size, 3), 40, np.uint8)
    step = size // 16
    for i in range(0, size, step):
        img[:, i:i + 5] = (150, 150, 145)
    for i in range(0, size, step * 3):
        img[i:i + 4, :] = (150, 150, 145)
    return _save("grating_albedo.png", img)


def hazard_stripes(size=256):
    img = np.zeros((size, size, 3), np.uint8)
    for i in range(size):
        for j in range(size):
            img[i, j] = (10, 190, 240) if ((i + j) // 32) % 2 == 0 else (20, 20, 20)
    return _save("hazard_albedo.png", img)


def sign(name, lines, bg=(20, 200, 255), fg=(0, 0, 0), size=(512, 360)):
    w, h = size
    img = np.full((h, w, 3), bg, np.uint8)
    cv2.rectangle(img, (8, 8), (w - 9, h - 9), fg, 6)
    y = 70
    for text, scale in lines:
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, scale, 3)
        cv2.putText(img, text, ((w - tw) // 2, y + th // 2), cv2.FONT_HERSHEY_DUPLEX, scale, fg, 3, cv2.LINE_AA)
        y += int(th * 2.2)
    return _save(f"sign_{name}.png", img)


def all_textures():
    t = {}
    t["concrete"], t["concrete_rough"] = concrete()
    t["asphalt"] = asphalt()
    t["galvanized"] = galvanized()
    t["pipe_blue"] = painted_weathered((0.12, 0.28, 0.52), "pipe_blue", seed=5)
    t["pipe_yellow"] = painted_weathered((0.85, 0.65, 0.08), "pipe_yellow", seed=6)
    t["pipe_green"] = painted_weathered((0.15, 0.42, 0.22), "pipe_green", seed=7)
    t["pipe_grey"] = painted_weathered((0.55, 0.56, 0.57), "pipe_grey", seed=8)
    t["tank_white"] = painted_weathered((0.86, 0.86, 0.84), "tank_white", seed=9)
    t["steel_red"] = painted_weathered((0.55, 0.10, 0.08), "steel_red", seed=10)
    t["grating"] = grating()
    t["hazard"] = hazard_stripes()
    t["sign_danger"] = sign("danger", [("DANGER", 2.6), ("TOXIC GAS AREA", 1.2), ("NO UNPROTECTED", 1.0),
                                       ("PERSONNEL", 1.0)], bg=(255, 255, 255), fg=(0, 0, 200))
    t["sign_valve"] = sign("valve", [("ESV-104", 2.2), ("EMERGENCY", 1.2), ("ISOLATION VALVE", 1.1)],
                           bg=(30, 200, 255))
    return t
