"""Multirotor actuation model, PX4-style cascaded controller, navigation-error model and wind.

Rotor model:   T_i = first-order lag of commanded thrust (tau_m), saturated to [T_min, T_max]
               Q_i = +-c_q T_i (yaw reaction), body wrench = A @ T
Controller:    position P -> velocity PID -> thrust vector -> attitude P (SO(3)) -> rate PI -> mixer
               (same structure as the PX4 multicopter stack used on the prototype's Pixhawk 2.1)
"""
from __future__ import annotations

import math
import numpy as np

from .params import Params

G = 9.81


# ----------------------------------------------------------------------------- math helpers
def quat_to_R(q_xyzw):
    x, y, z, w = q_xyzw
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def R_to_quat_xyzw(R):
    tr = np.trace(R)
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        w, x, y, z = 0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w, x, y, z = (R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w, x, y, z = (R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w, x, y, z = (R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s
    return np.array([x, y, z, w])


def yaw_of(R):
    return math.atan2(R[1, 0], R[0, 0])


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def vee(M):
    return np.array([M[2, 1], M[0, 2], M[1, 0]])


# ----------------------------------------------------------------------------- rotors
class RotorSet:
    def __init__(self, p: Params):
        af = p.airframe
        self.n = af.n_rotors
        self.pos = np.array([[af.arm_length * math.cos(math.radians(30 + 60 * i)),
                              af.arm_length * math.sin(math.radians(30 + 60 * i)), 0.045] for i in range(self.n)])
        self.dir = np.array([1 if i % 2 == 0 else -1 for i in range(self.n)], float)  # +1 = CCW (reaction -z)
        self.cq = af.yaw_moment_coeff
        self.A = np.vstack([np.ones(self.n), self.pos[:, 1], -self.pos[:, 0], -self.dir * self.cq])
        self.Ainv = np.linalg.pinv(self.A)
        self.tmax, self.tmin = af.max_thrust_per_rotor, af.min_thrust_per_rotor
        self.tau = af.motor_time_constant
        self.T = np.zeros(self.n)
        self.armed = True
        self.rho, self.area, self.fm = af.air_density, math.pi * af.prop_radius ** 2, af.figure_of_merit

    def mix(self, thrust, torque):
        """Allocation with roll/pitch priority over yaw, then over collective thrust."""
        base = self.Ainv @ np.array([thrust, torque[0], torque[1], 0.0])
        yaw = self.Ainv @ np.array([0.0, 0.0, 0.0, torque[2]])
        # shift collective to keep roll/pitch inside limits
        lo, hi = base.min(), base.max()
        if hi > self.tmax:
            base -= hi - self.tmax
        if base.min() < self.tmin:
            base += min(self.tmin - base.min(), self.tmax - base.max())
        # yaw gets whatever headroom remains
        s = 1.0
        for i in range(self.n):
            if yaw[i] > 1e-9:
                s = min(s, max(0.0, (self.tmax - base[i]) / yaw[i]))
            elif yaw[i] < -1e-9:
                s = min(s, max(0.0, (self.tmin - base[i]) / yaw[i]))
        self.yaw_saturation = 1.0 - s
        return np.clip(base + s * yaw, self.tmin, self.tmax)

    def update(self, cmd, dt):
        if not self.armed:
            cmd = np.zeros(self.n)
        a = dt / (self.tau + dt)
        self.T += a * (cmd - self.T)
        self.T = np.clip(self.T, 0.0 if not self.armed else 0.0, self.tmax)
        w = self.A @ self.T
        return w[0], w[1:4]

    def power(self):
        """Ideal induced power from momentum theory divided by figure of merit (W)."""
        return float(np.sum(np.power(np.maximum(self.T, 0), 1.5)) / math.sqrt(2 * self.rho * self.area) / self.fm)


# ----------------------------------------------------------------------------- controller
class Controller:
    def __init__(self, p: Params, mass: float, inertia):
        c = p.ctrl
        self.p = p
        self.m = mass
        self.J = np.array(inertia)
        self.kp = np.array(c.kp_pos)
        self.kv = np.array(c.kp_vel)
        self.ki = np.array(c.ki_vel)
        self.vmax_xy, self.vmax_z = c.max_vel_xy, c.max_vel_z
        self.tilt = math.radians(c.max_tilt_deg)
        self.k_att = np.array([8.0, 8.0, 3.0])
        self.k_rate = np.array([28.0, 28.0, 12.0])
        self.ki_rate = np.array([8.0, 8.0, 3.0])
        self.i_vel = np.zeros(3)
        self.i_rate = np.zeros(3)
        self.thrust_scale = 1.0     # used for spool-down / spool-up on the pipe
        self.last = {}
        # pinned (on-pipe) mode: the vehicle pivots about the pipe, an inverted pendulum with inertia
        # J + m H^2 and destabilising gravity stiffness m g H. Attitude gains are scheduled accordingly.
        H = p.gripper.dock_height
        self.J_pinned = self.J + np.array([mass * H * H, mass * H * H, 0.0])
        self.pinned = False

    def reset_integrators(self):
        self.i_vel[:] = 0
        self.i_rate[:] = 0

    def __call__(self, dt, p_est, v_est, R, w, p_sp=None, v_ff=np.zeros(3), yaw_sp=0.0, v_sp_override=None,
                 a_ff=np.zeros(3), att_only=False):
        if v_sp_override is not None:
            v_sp = np.array(v_sp_override, float)
        else:
            v_sp = self.kp * (p_sp - p_est) + v_ff
        nxy = np.linalg.norm(v_sp[:2])
        if nxy > self.vmax_xy:
            v_sp[:2] *= self.vmax_xy / nxy
        v_sp[2] = np.clip(v_sp[2], -self.vmax_z, self.vmax_z)
        ev = v_sp - v_est
        self.i_vel = np.clip(self.i_vel + ev * dt, -2.0, 2.0)
        a_sp = self.kv * ev + self.ki * self.i_vel + a_ff
        if att_only:
            # landed / on-pipe mode: level attitude hold, collective from feed-forward only (PX4 land behaviour)
            a_sp = np.array(a_ff, float)
            self.i_vel[:] = 0.0
        F = self.m * (a_sp + np.array([0, 0, G]))
        # tilt limit
        Fz = max(F[2], 0.2 * self.m * G)
        Fxy = F[:2]
        maxxy = Fz * math.tan(self.tilt)
        if np.linalg.norm(Fxy) > maxxy:
            Fxy = Fxy * maxxy / np.linalg.norm(Fxy)
        F = np.array([Fxy[0], Fxy[1], Fz])
        zb = F / np.linalg.norm(F)
        xc = np.array([math.cos(yaw_sp), math.sin(yaw_sp), 0])
        yb = np.cross(zb, xc)
        yb /= np.linalg.norm(yb)
        xb = np.cross(yb, zb)
        Rd = np.stack([xb, yb, zb], axis=1)
        thrust = float(F @ R[:, 2]) * self.thrust_scale
        eR = 0.5 * vee(Rd.T @ R - R.T @ Rd)
        w_sp = -self.k_att * eR
        ew = w_sp - w
        self.i_rate = np.clip(self.i_rate + ew * dt, -0.5, 0.5)
        if self.pinned:
            Jp = self.J_pinned
            k_att, k_rate = np.array([14.0, 14.0, 3.0]), np.array([22.0, 22.0, 12.0])
            w_sp = -k_att * eR
            ew = w_sp - w
            tau = Jp * (k_rate * ew) + np.cross(w, self.J * w)
        else:
            tau = self.J * (self.k_rate * ew + self.ki_rate * self.i_rate) + np.cross(w, self.J * w)
        self.last = dict(v_sp=v_sp, a_sp=a_sp, thrust=thrust, eR=eR)
        return max(thrust, 0.0), tau


# ----------------------------------------------------------------------------- navigation errors / wind
class NavErrors:
    """GNSS/INS position-estimate error: first-order Gauss-Markov bias + white noise (per axis)."""

    def __init__(self, p: Params, rng: np.random.Generator, enabled=True):
        e = p.est
        self.rng, self.e, self.enabled = rng, e, enabled
        self.bias = rng.normal(0, e.gnss_bias_sigma, 3) * np.array([1, 1, 0.4]) if enabled else np.zeros(3)
        self.yaw_bias = math.radians(rng.normal(0, e.yaw_bias_sigma_deg)) if enabled else 0.0

    def step(self, dt):
        if not self.enabled:
            return
        a = math.exp(-dt / self.e.gnss_bias_tau)
        s = self.e.gnss_bias_sigma * math.sqrt(1 - a * a)
        self.bias = a * self.bias + self.rng.normal(0, s, 3) * np.array([1, 1, 0.4])

    def position(self, p_true):
        if not self.enabled:
            return p_true.copy()
        return p_true + self.bias + self.rng.normal(0, self.e.gnss_noise, 3) * np.array([1, 1, 0.5])


class Wind:
    def __init__(self, p: Params, rng, scale=1.0):
        self.w = p.wind
        self.rng = rng
        self.scale = scale
        self.gust = np.zeros(3)

    def step(self, dt):
        a = math.exp(-dt / self.w.gust_tau)
        s = self.w.gust_sigma * self.scale * math.sqrt(1 - a * a)
        self.gust = a * self.gust + self.rng.normal(0, s, 3) * np.array([1, 1, 0.3])
        return np.array(self.w.mean) * self.scale + self.gust
