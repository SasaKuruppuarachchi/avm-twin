"""Dock-and-manipulate mission state machine with interchangeable terminal-guidance strategies.

Phases:  TAKEOFF -> TRANSIT -> ACQUIRE -> ALIGN/DESCEND -> TOUCHDOWN (spool-down, passive lock)
         -> DOCKED -> ENGAGE -> TURN -> DISENGAGE -> RELEASE (spool-up, passive unlock) -> CLIMB -> DONE
Go-around: if the clamps are not locked within `lock_timeout` after touchdown, spool up and retry.

Terminal guidance strategies (see paper, Sec. "Terminal guidance"):
  gnss      no vision; fly to the surveyed valve coordinates (GNSS/INS error ~0.25 m)
  baseline  hardware algorithm A (report Sec. 4.6.1): goto marker fix, 10 cm step descents gated by the
            error angle, final LAND below 0.5 m with frozen setpoint; RPi-class rate/latency
  funnel    hardware algorithm B (report Sec. 4.6.2): PID on XY velocity from marker error, descend only
            inside an error funnel, land at fixed speed; RPi-class rate/latency
  proposed  low-latency, time-aligned fusion of marker fixes with the INS (bias observer), funnel-gated
            continuous descent, yaw alignment to the pipe, touchdown/lock check with go-around
"""
from __future__ import annotations

import math
from collections import deque
import numpy as np

from .flight import wrap

STRATEGIES = {
    "gnss": dict(vision=False, rate=0.0, latency=0.0),
    "baseline": dict(vision=True, rate=4.0, latency=0.45),
    "funnel": dict(vision=True, rate=4.0, latency=0.45),
    "proposed": dict(vision=True, rate=15.0, latency=0.05),
}


class Mission:
    def __init__(self, avm, dock_pos, dock_yaw=0.0, strategy="proposed", vision_fn=None, approach_alt=2.0,
                 home=None, n_turns=2.0, turn_dir=1.0, max_retries=2, stop_after="done", log_rate=50.0,
                 rate=None, latency=None, ablate=(), goaround=None):
        self.v = avm
        # ablation switches for the time-aligned capture-gated guidance ("proposed"):
        #   noalign  - compare a delayed fix with the CURRENT INS estimate (no time alignment)
        #   nogate   - no outlier gates (2.5 px reprojection, two-fix initialisation, 0.35 m innovation)
        #   nofunnel - descend at the nominal rate regardless of the horizontal error (no capture funnel)
        # goaround: allow lock-verified go-arounds (default: only for "proposed")
        self.ablate = set(ablate)
        self.goaround = (strategy == "proposed") if goaround is None else bool(goaround)
        self.dock = np.asarray(dock_pos, float)
        self.dock_yaw = dock_yaw
        self.strategy = strategy
        cfg = dict(STRATEGIES[strategy])
        if rate is not None:
            cfg["rate"] = rate
        if latency is not None:
            cfg["latency"] = latency
        self.cfg = cfg
        self.vision_fn = vision_fn          # callable(t) -> estimate dict (body pose in world) or None
        self.h0 = approach_alt
        self.home = None if home is None else np.asarray(home, float)
        self.n_turns, self.turn_dir = n_turns, turn_dir
        self.max_retries = max_retries
        self.stop_after = stop_after
        self.phase = "TAKEOFF" if home is not None else "ACQUIRE"
        self.t_phase = 0.0
        self.bias_hat = np.zeros(3)
        self.have_fix = False
        self.fix_count = 0
        self.hist = deque(maxlen=400)       # (t, p_est) for latency compensation
        self.pending = deque()              # (t_available, t_capture, measurement)
        self.next_cam = 0.0
        self.sp = None
        self.retries = 0
        self.events = []
        self.log = []
        self.log_dt = 1.0 / log_rate
        self.next_log = 0.0
        self.valve0 = None
        self.touchdown = None
        self.result = {}
        self.thrust_scale = 1.0
        self._baseline_sp = None
        self._step_target_h = None

    # ------------------------------------------------------------------ helpers
    def p_hat(self):
        return self.v.p_est - self.bias_hat

    def height(self):
        """Height of the fused body estimate above the docking height."""
        return float(self.p_hat()[2] - self.dock[2])

    def set_phase(self, ph):
        self.events.append((round(self.v.t, 3), ph))
        self.phase = ph
        self.t_phase = 0.0

    def _vision_update(self):
        t = self.v.t
        self.hist.append((t, self.v.p_est.copy()))
        if not self.cfg["vision"] or self.vision_fn is None:
            return
        if t >= self.next_cam:
            self.next_cam = t + 1.0 / self.cfg["rate"]
            m = self.vision_fn(t)
            if m is not None:
                self.pending.append((t + self.cfg["latency"], t, m))
        while self.pending and self.pending[0][0] <= t:
            _, tc, m = self.pending.popleft()
            if self.strategy == "proposed":
                # time-aligned: compare against the INS estimate at capture time; robust gating
                pe = (self.v.p_est if "noalign" in self.ablate
                      else min(self.hist, key=lambda h: abs(h[0] - tc))[1])
                b = pe - m["p"]
                if "nogate" in self.ablate:
                    self.bias_hat = b if not self.have_fix else 0.65 * self.bias_hat + 0.35 * b
                elif m.get("reproj", 0.0) > 2.5:
                    self.rejected = getattr(self, "rejected", 0) + 1
                    continue
                elif not self.have_fix:
                    prev = getattr(self, "_cand", None)
                    self._cand = b
                    if prev is None or np.linalg.norm(prev - b) > 0.10:      # need two agreeing fixes
                        continue
                    self.bias_hat = 0.5 * (prev + b)
                elif np.linalg.norm(b - self.bias_hat) > 0.35:               # innovation gate
                    self.rejected = getattr(self, "rejected", 0) + 1
                    continue
                else:
                    self.bias_hat = 0.65 * self.bias_hat + 0.35 * b
            else:
                # RPi pipeline: delayed fix applied as if current (no latency compensation)
                self.bias_hat = self.v.p_est - m["p"]
            self.have_fix = True
            self.fix_count += 1

    def _log(self, extra=None):
        if self.v.t + 1e-9 < self.next_log:
            return
        self.next_log += self.log_dt
        s, jaws = self.v.clamp_state()
        rpy = _rpy(self.v.R)
        row = dict(t=self.v.t, phase=self.phase, x=self.v.p_true[0], y=self.v.p_true[1], z=self.v.p_true[2],
                   xh=self.p_hat()[0], yh=self.p_hat()[1], zh=self.p_hat()[2],
                   vx=self.v.v_true[0], vy=self.v.v_true[1], vz=self.v.v_true[2],
                   roll=rpy[0], pitch=rpy[1], yaw=rpy[2], sF=s[0], sB=s[1],
                   jaw=float(np.mean(jaws)), power=self.v.rotors.power(), thrust=float(self.v.rotors.T.sum()),
                   valve=self.v.rt.valve_angle() if self.v.rt.valve is not None else 0.0,
                   turn=self.v.rt.q("turn"), rack=self.v.rt.q("rack"), energy=self.v.energy,
                   yaw_sat=getattr(self.v.rotors, "yaw_saturation", 0.0),
                   slotF=float(np.mean(self.v.rt.slot.last_ff)) if self.v.rt.slot is not None else 0.0)
        if extra:
            row.update(extra)
        self.log.append(row)

    # ------------------------------------------------------------------ main tick
    def tick(self):
        v = self.v
        dt = v.rt.dt
        self.t_phase += dt
        # first physical contact with the pipe (slider starts to compress) -> touchdown error metric
        if self.phase in ("DESCEND", "TOUCHDOWN") and getattr(self, "_contact_xy", None) is None:
            if np.any(v.clamp_state()[0] > 0.03):
                self._contact_xy = v.p_true[:2].copy()
        self._vision_update()
        ph = self.phase
        ph_hat = self.p_hat()
        yaw_sp = self.dock_yaw
        above = self.dock + np.array([0, 0, self.h0])

        if ph == "TAKEOFF":
            # spool-up on the home pipe: passive release as thrust takes the weight
            self.v.ctrl.thrust_scale = min(1.0, self.t_phase / 1.2)
            v.ctrl.pinned = v.p_true[2] < self.home[2] + 0.06
            if v.p_true[2] < self.home[2] + 0.06:
                v.step(p_sp=None, v_sp=np.zeros(3), yaw_sp=yaw_sp, att_only=True, a_ff=np.array([0, 0, 4.0]))
            else:
                v.step(p_sp=None, v_sp=np.array([0, 0, 0.5]), yaw_sp=yaw_sp)
            if v.p_true[2] > self.home[2] + 0.6:
                self.v.ctrl.thrust_scale = 1.0
                self.set_phase("TRANSIT")
        elif ph == "TRANSIT":
            tgt = above
            d = tgt - ph_hat
            dist = np.linalg.norm(d)
            vff = d / max(dist, 1e-6) * min(1.5, 0.8 * dist)
            v.step(p_sp=tgt, v_ff=vff * 0.6, yaw_sp=yaw_sp)
            if dist < 0.35:
                self.set_phase("ACQUIRE")
        elif ph == "ACQUIRE":
            v.step(p_sp=above, yaw_sp=yaw_sp)
            if (self.have_fix and self.t_phase > 0.8) or (not self.cfg["vision"] and self.t_phase > 2.0) \
                    or self.t_phase > 6.0:
                self._baseline_sp = None
                self.set_phase("DESCEND")
        elif ph == "DESCEND":
            self._descend(ph_hat, yaw_sp)
        elif ph == "TOUCHDOWN":
            # spool down while holding attitude; weight progressively transfers to the clamps
            # pinned-mode attitude hold; unload to ~35 % thrust so the weight closes the clamps,
            # then cut the motors only once both clamps report lock
            v.ctrl.pinned = True
            if not v.locked():
                self.thrust_scale = max(0.35, 1.0 - self.t_phase / 0.8)
                self._t_locked = None
            else:
                self._t_locked = self._t_locked if getattr(self, "_t_locked", None) is not None else self.t_phase
                self.thrust_scale = max(0.0, 0.35 - (self.t_phase - self._t_locked) / 0.6)
            v.ctrl.thrust_scale = self.thrust_scale
            v.step(p_sp=None, v_sp=np.zeros(3), yaw_sp=yaw_sp, att_only=True)
            if v.locked() and self.thrust_scale <= 0.01:
                v.ctrl.pinned = False
                self.result["locked"] = True
                self.result["t_lock"] = v.t
                self._record_touchdown()
                self.set_phase("DOCKED")
            elif self.t_phase > 3.5 or self._fell():
                v.ctrl.pinned = False
                self._record_touchdown()
                self.result["failed_attempts"] = self.result.get("failed_attempts", 0) + 1
                if self._fell() or self.retries >= self.max_retries or not self.goaround:
                    self.result["locked"] = False
                    self.set_phase("FAILED")
                else:
                    self.retries += 1
                    self._contact_xy = None
                    self._baseline_sp = None          # hardware algorithm A restarts its goto/step sequence
                    self._step_target_h = None
                    v.ctrl.thrust_scale = 1.0
                    v.ctrl.reset_integrators()
                    self.set_phase("GOAROUND")
        elif ph == "GOAROUND":
            v.ctrl.thrust_scale = min(1.0, 0.3 + self.t_phase)
            v.step(p_sp=self.dock + np.array([0, 0, 0.7]), yaw_sp=yaw_sp)
            if self.t_phase > 2.5:
                self.set_phase("DESCEND")
        elif ph == "DOCKED":
            v.ctrl.thrust_scale = 0.0
            v.step(motors=False)
            if self.stop_after == "lock" and self.t_phase > 0.5:
                self.set_phase("DONE")
            elif self.t_phase > 0.8:
                self.valve0 = v.rt.valve_angle()
                self.set_phase("ENGAGE")
        elif ph == "ENGAGE":
            v.rt.set_pos_target("rack", -v.p.turner.rack_travel)
            v.step(motors=False)
            if self.t_phase > 0.8:
                self.set_phase("TURN")
        elif ph == "TURN":
            v.rt.set_vel_target("turn", self.turn_dir * v.p.turner.turn_speed)
            v.step(motors=False)
            turned = abs(v.rt.valve_angle() - self.valve0)
            if turned >= self.n_turns * 2 * math.pi or self.t_phase > self.n_turns * 6 + 4:
                v.rt.set_vel_target("turn", 0.0)
                self.result["valve_turned_rad"] = turned
                self.result["turn_time"] = self.t_phase
                self.set_phase("DISENGAGE")
        elif ph == "DISENGAGE":
            v.rt.set_pos_target("rack", 0.0)
            v.step(motors=False)
            if self.t_phase > 0.8:
                if self.stop_after == "turn":
                    self.set_phase("DONE")
                else:
                    v.ctrl.reset_integrators()
                    self.set_phase("RELEASE")
        elif ph == "RELEASE":
            # spool up in attitude-only mode to 1.15 g: the load leaves the sliders and the springs open the jaws
            v.ctrl.thrust_scale = min(1.0, self.t_phase / 1.2)
            v.ctrl.pinned = v.p_true[2] < self.dock[2] + 0.06
            if v.p_true[2] < self.dock[2] + 0.06:
                v.step(p_sp=None, v_sp=np.zeros(3), yaw_sp=yaw_sp, att_only=True, a_ff=np.array([0, 0, 4.0]))
            else:
                v.step(p_sp=None, v_sp=np.array([0, 0, 0.5]), yaw_sp=yaw_sp)
            if v.p_true[2] > self.dock[2] + 0.35:
                v.ctrl.thrust_scale = 1.0
                self.result["released"] = True
                self.set_phase("CLIMB")
            elif self.t_phase > 5.0:
                self.result["released"] = False
                self.set_phase("FAILED")
        elif ph == "CLIMB":
            tgt = self.dock + np.array([0, 0, 1.5])
            v.step(p_sp=tgt, yaw_sp=yaw_sp)
            if self.t_phase > 3.0:
                if self.home is not None and self.stop_after == "done":
                    self.set_phase("RETURN")
                else:
                    self.set_phase("DONE")
        elif ph == "RETURN":
            tgt = self.home + np.array([0, 0, 1.5])
            d = tgt - ph_hat
            dist = np.linalg.norm(d)
            v.step(p_sp=tgt, v_ff=d / max(dist, 1e-6) * min(1.2, 0.8 * dist) * 0.6, yaw_sp=yaw_sp)
            if dist < 0.3 or self.t_phase > 12:
                self.set_phase("DONE")
        else:  # DONE / FAILED: hold or stay idle
            if self.result.get("locked") and self.phase == "DONE" and self.stop_after in ("lock", "turn"):
                v.step(motors=False)
            else:
                v.step(p_sp=ph_hat, yaw_sp=yaw_sp) if self.phase != "FAILED" or not self._fell() else v.step(motors=False)
        self._log()
        return self.phase

    # ------------------------------------------------------------------ terminal guidance
    def _descend(self, ph_hat, yaw_sp):
        v = self.v
        h = self.height()
        e = self.dock - ph_hat
        exy = np.linalg.norm(e[:2])
        s = self.strategy
        if s in ("gnss", "proposed"):
            funnel = 0.02 + 0.10 * max(h, 0.0) if s == "proposed" else 1e9
            if h > 0.12:
                gate = 1.0 if "nofunnel" in self.ablate else float(np.clip(1.5 - exy / funnel, 0.0, 1.0))
                vz = -min(0.6, 0.22 + 0.25 * h) * gate
            else:
                vz = -0.22
            sp = np.array([self.dock[0], self.dock[1], ph_hat[2]])
            v.step(p_sp=sp, v_ff=np.array([0, 0, vz]), v_sp=np.array([*(v.ctrl.kp[:2] * e[:2]), vz]), yaw_sp=yaw_sp)
        elif s == "baseline":
            if self._baseline_sp is None or (self.t_phase % 0.25 < v.rt.dt and h > 0.5):
                # goto the latest marker-derived coordinates (held between fixes)
                self._baseline_sp = np.array([self.dock[0], self.dock[1], 0.0]) + self.bias_hat * np.array([1, 1, 0])
            if h > 0.5:
                ang = math.degrees(math.atan2(exy, max(h, 0.05)))
                if self._step_target_h is None:
                    self._step_target_h = h
                if ang < 6.0 and abs(h - self._step_target_h) < 0.03:
                    self._step_target_h = max(0.45, self._step_target_h - 0.10)
                z_sp = self.dock[2] + self._step_target_h + self.bias_hat[2]
                sp = np.array([self._baseline_sp[0], self._baseline_sp[1], z_sp])
                v.step(p_sp=sp, yaw_sp=yaw_sp)
            else:
                # LAND mode: hold horizontal setpoint, descend at fixed speed
                sp = np.array([self._baseline_sp[0], self._baseline_sp[1], v.p_est[2]])
                v.step(p_sp=sp, v_sp=np.array([*(v.ctrl.kp[:2] * (sp[:2] - v.p_est[:2])), -0.3]), yaw_sp=yaw_sp)
        elif s == "funnel":
            vxy = np.clip(0.9 * e[:2], -0.5, 0.5)
            funnel = 0.05 + 0.15 * max(h, 0.0)
            vz = -0.3 if (exy < funnel or h < 0.15) else 0.0
            v.step(p_sp=None, v_sp=np.array([vxy[0], vxy[1], vz]), yaw_sp=yaw_sp)
        # touchdown detection (PX4-style land detector: no vertical motion while descent is commanded,
        # or slider compression)
        s_, _ = v.clamp_state()
        if np.any(s_ > 0.25) or (h < 0.12 and abs(v.v_est[2]) < 0.04 and self.t_phase > 1.0):
            self._td_xy = v.p_true[:2].copy()
            self.set_phase("TOUCHDOWN")

    def _record_touchdown(self):
        if self.touchdown is None or self.result.get("locked"):
            c = getattr(self, "_contact_xy", None)
            err = (c if c is not None else getattr(self, "_td_xy", self.v.p_true[:2])) - self.dock[:2]
            self.touchdown = err
            self.result["td_err_x"] = float(err[0])
            self.result["td_err_y"] = float(err[1])
            self.result["td_yaw_err"] = float(math.degrees(wrap(self.v.yaw - self.dock_yaw)))
            self.result["final_err"] = (self.v.p_true - self.dock).tolist()

    def _fell(self):
        return bool(self.v.p_true[2] < self.dock[2] - 0.15 or abs(_rpy(self.v.R)[0]) > 50 or abs(_rpy(self.v.R)[1]) > 50)


def _rpy(R):
    roll = math.degrees(math.atan2(R[2, 1], R[2, 2]))
    pitch = math.degrees(-math.asin(max(-1.0, min(1.0, R[2, 0]))))
    yaw = math.degrees(math.atan2(R[1, 0], R[0, 0]))
    return roll, pitch, yaw
