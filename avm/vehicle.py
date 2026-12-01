"""Vehicle wrapper: couples PhysX state, rotor model, controller, navigation errors and wind."""
from __future__ import annotations

import math
import numpy as np

from .params import Params
from .flight import RotorSet, Controller, NavErrors, Wind, quat_to_R, yaw_of, G


class AVM:
    def __init__(self, rt, p: Params, rng=None, nav_errors=True, wind_scale=0.0):
        self.rt, self.p = rt, p
        self.rng = rng or np.random.default_rng(0)
        self.rotors = RotorSet(p)
        self.mass = p.total_mass_nominal()
        J = np.array(p.airframe.body_inertia) * 1.08
        self.ctrl = Controller(p, self.mass, J)
        self.nav = NavErrors(p, self.rng, enabled=nav_errors)
        self.wind = Wind(p, self.rng, scale=wind_scale)
        self.drag = np.array(p.airframe.linear_drag)
        self.ext_force_world = np.zeros(3)      # experiment-injected disturbance
        self.ext_torque_body = np.zeros(3)
        self.energy = 0.0
        self.t = 0.0
        self.update_state()

    # ------------------------------------------------------------------ state
    def update_state(self):
        p, q, v, w_world = self.rt.body_state()
        self.p_true, self.v_true = p, v
        self.R = quat_to_R(q)
        self.w_body = self.R.T @ w_world
        self.p_est = self.nav.position(p)
        self.v_est = v + self.rng.normal(0, 0.02, 3)
        self.yaw = yaw_of(self.R)

    def clamp_state(self):
        """Slider position as a fraction of the nominal grip stroke, and arm opening angles (rad, 0 = gripped)."""
        d = self.rt.dof_pos()
        ix = self.rt.idx
        trv = self.p.gripper.slider_travel
        s = np.array([d[ix["slider_F"]], d[ix["slider_B"]]]) / trv
        arms = np.array([d[ix["arm_F_pos"]], -d[ix["arm_F_neg"]], d[ix["arm_B_pos"]], -d[ix["arm_B_neg"]]])
        return s, arms

    def locked(self):
        s, arms = self.clamp_state()
        return bool(np.all(s > 0.85) and np.all(arms < 0.08))

    # ------------------------------------------------------------------ step
    def step(self, p_sp=None, yaw_sp=0.0, v_ff=np.zeros(3), v_sp=None, motors=True, att_only=False, a_ff=np.zeros(3)):
        dt = self.rt.dt
        if motors:
            self.rotors.armed = True
            T, tau = self.ctrl(dt, self.p_est, self.v_est, self.R, self.w_body, p_sp=p_sp, v_ff=v_ff, yaw_sp=yaw_sp,
                               v_sp_override=v_sp, att_only=att_only, a_ff=a_ff)
            cmd = self.rotors.mix(T, tau)
        else:
            self.rotors.armed = False
            cmd = np.zeros(self.rotors.n)
            self.ctrl.reset_integrators()
        thrust, torque = self.rotors.update(cmd, dt)
        wind = self.wind.step(dt)
        f_drag_world = -self.drag * (self.v_true - wind) if motors or np.linalg.norm(self.v_true) > 0.05 else 0 * wind
        f_body = np.array([0, 0, thrust]) + self.R.T @ (f_drag_world + self.ext_force_world)
        self.rt.apply_body_wrench(f_body, torque + self.ext_torque_body)
        self.rt.step()
        self.nav.step(dt)
        self.energy += self.rotors.power() * dt
        self.t += dt
        self.update_state()
        return thrust
