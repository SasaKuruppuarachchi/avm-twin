"""Load-dependent binding friction of the clamp slider in its guide tube (the 'self-lock').

A side force F_lat or bending moment M_lat on a slider of guide length L presses it against the bore
with normal force  N = |F_lat| + 2 |M_lat| / L , producing Coulomb friction  F_f = mu_slot * N  that opposes
slider motion. The hardware report documents this friction (bracket/slider jamming); it is what makes the
passive clamp non-back-drivable while loaded and is calibrated against the bench flip test (Exp. 1).

Implementation: implicit Coulomb friction through the PhysX joint drive of the slider. Each step the drive
damping is set to F_f / v_creep (so friction saturates above v_creep) and the drive force cap to
|spring| + F_f. Implicit drives keep this stable at the 400 Hz physics rate.
"""
from __future__ import annotations

import numpy as np


class SlotFriction:
    def __init__(self, art_view, slider_names, mu_slot, guide_length=0.04, k=220.0, target=-0.0136,
                 base_damping=4.0, v_creep=0.002):
        self.view = art_view
        meta = art_view.shared_metatype
        dofs = list(meta.dof_names)
        links = list(meta.link_names)
        self.dof_idx = np.array([dofs.index(n) for n in slider_names])
        self.link_idx = np.array([links.index(n) for n in slider_names])   # slider link name == joint name
        self.mu, self.L, self.k, self.target = mu_slot, guide_length, k, target
        self.base_d, self.v0 = base_damping, v_creep
        self.n = art_view.count
        self.ind = np.arange(self.n, dtype=np.int32)
        self.maxf = np.array(art_view.get_dof_max_forces(), dtype=np.float32).reshape(self.n, -1).copy()
        self.damp = np.array(art_view.get_dof_dampings(), dtype=np.float32).reshape(self.n, -1).copy()
        self.last_ff = np.zeros((self.n, len(self.dof_idx)))

    def update(self):
        if self.mu <= 0:
            return
        f = np.asarray(self.view.get_link_incoming_joint_force()).reshape(self.n, -1, 6)[:, self.link_idx, :]
        F_lat = np.linalg.norm(f[..., 0:2], axis=-1)
        M_lat = np.linalg.norm(f[..., 3:5], axis=-1)
        N = F_lat + 2.0 * M_lat / self.L
        ff = self.mu * N
        self.last_ff = ff
        q = np.asarray(self.view.get_dof_positions()).reshape(self.n, -1)[:, self.dof_idx]
        spring = np.abs(self.k * (self.target - q))
        self.maxf[:, self.dof_idx] = spring + ff + 1e-3
        self.damp[:, self.dof_idx] = self.base_d + ff / self.v0
        self.view.set_dof_max_forces(self.maxf, self.ind)
        self.view.set_dof_dampings(self.damp, self.ind)
