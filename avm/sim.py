"""Isaac Sim runtime helpers: app launch, stage/physics setup and PhysX tensor-view access.

Physics is stepped manually (SimulationManager.step) at `Params.physics_dt`; rendering is
triggered explicitly (`render()`) only when camera frames or video frames are needed, so
physics-only experiments run much faster than real time.
"""
from __future__ import annotations

import math
import numpy as np

_APP = None


def launch(headless=True, renderer="RealTimePathTracing", width=1280, height=720, extra=None):
    global _APP
    if _APP is not None:
        return _APP
    from isaacsim import SimulationApp
    cfg = {"headless": headless, "renderer": renderer, "width": width, "height": height,
           "anti_aliasing": 3, "multi_gpu": False}
    if extra:
        cfg.update(extra)
    _APP = SimulationApp(cfg)
    return _APP


def app():
    return _APP


def new_stage(dt=1 / 400.0, gravity=9.81):
    import omni.usd
    from pxr import UsdGeom, UsdPhysics, PhysxSchema, Gf
    omni.usd.get_context().new_stage()
    stage = omni.usd.get_context().get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    scene = UsdPhysics.Scene.Define(stage, "/World/physicsScene")
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    scene.CreateGravityMagnitudeAttr(gravity)
    ps = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
    ps.CreateTimeStepsPerSecondAttr(int(round(1 / dt)))
    ps.CreateEnableGPUDynamicsAttr(False)
    ps.CreateBroadphaseTypeAttr("MBP")
    ps.CreateSolverTypeAttr("TGS")
    ps.CreateEnableStabilizationAttr(False)
    ps.CreateEnableCCDAttr(False)
    return stage


def ground(stage, path="/World/ground", z=0.0, size=200.0, color=(0.35, 0.35, 0.36), visible=True):
    from pxr import UsdPhysics
    from . import usd_utils as U
    mat = U.preview_material(stage, path + "_mat", color, 0.0, 0.85)
    prim = U.box(stage, path, (0, 0, z - 0.05), (size, size, 0.1), mat=mat, collide=True, visible=visible)
    return prim


class Runtime:
    """Thin wrapper over omni.physics.tensors views for the vehicle and the valve."""

    def __init__(self, robot_root: str, valve_root: str | None, dt: float, p=None):
        import omni.physics.tensors as tensors
        import omni.timeline
        import isaacsim.core.experimental.utils.stage as stage_utils
        from isaacsim.core.simulation_manager import SimulationManager
        self.SM = SimulationManager
        self.dt = dt
        SimulationManager.set_physics_sim_device("cpu")
        SimulationManager.set_physics_dt(dt)
        omni.timeline.get_timeline_interface().stop()
        SimulationManager.initialize_physics()
        stage_id = stage_utils.get_stage_id(stage_utils.get_current_stage(backend="usd"))
        self.view = tensors.create_simulation_view("numpy", stage_id=stage_id, backend="physx")
        self.view.set_subspace_roots("/")
        self.robot = self.view.create_articulation_view(robot_root)
        self.body = self.view.create_rigid_body_view(robot_root + "/body")
        assert self.robot.count == 1 and self.body.count == 1, "robot views not found"
        self.dof_names = list(self.robot.shared_metatype.dof_names)
        self.valve = None
        if valve_root:
            self.valve = self.view.create_articulation_view(valve_root)
            self.valve_dofs = list(self.valve.shared_metatype.dof_names)
        self.idx = {n: i for i, n in enumerate(self.dof_names)}
        self.slot = None
        if p is not None and p.gripper.slot_friction > 0:
            from .slot_friction import SlotFriction
            g = p.gripper
            self.slot = SlotFriction(self.robot, ["slider_F", "slider_B"], g.slot_friction, g.guide_length,
                                     g.spring_stiffness, -g.spring_preload / g.spring_stiffness)
        self.t = 0.0
        self._unwrap = {}
        self._f = np.zeros((1, 3), np.float32)
        self._tq = np.zeros((1, 3), np.float32)
        self._pos = np.zeros((1, 3), np.float32)
        self._ind = np.array([0], np.int32)
        self._vel_t = np.zeros((1, len(self.dof_names)), np.float32)
        self._pos_t = np.zeros((1, len(self.dof_names)), np.float32)

    # ----------------------------------------------------------------- state
    def body_state(self):
        tf = self.body.get_transforms()[0]
        vel = self.body.get_velocities()[0]
        return tf[:3].astype(float), tf[3:7].astype(float), vel[:3].astype(float), vel[3:].astype(float)

    def dof_pos(self):
        return self.robot.get_dof_positions()[0].astype(float)

    def dof_vel(self):
        return self.robot.get_dof_velocities()[0].astype(float)

    def _unwrapped(self, key, raw):
        prev = self._unwrap.get(key)
        if prev is None:
            self._unwrap[key] = (raw, raw)
            return raw
        last_raw, acc = prev
        d = (raw - last_raw + math.pi) % (2 * math.pi) - math.pi
        acc += d
        self._unwrap[key] = (raw, acc)
        return acc

    def q(self, name):
        v = float(self.dof_pos()[self.idx[name]])
        return self._unwrapped(name, v) if name == "turn" else v

    def valve_angle(self):
        if self.valve is None:
            return 0.0
        return self._unwrapped("valve", float(self.valve.get_dof_positions()[0][0]))

    def valve_rate(self):
        return float(self.valve.get_dof_velocities()[0][0]) if self.valve is not None else 0.0

    def link_transforms(self):
        return self.robot.get_link_transforms()[0]

    # ----------------------------------------------------------------- actuation
    def apply_body_wrench(self, force_body, torque_body):
        """Force/torque expressed in the body frame, applied at the body origin (CG)."""
        self._f[0] = force_body
        self._tq[0] = torque_body
        self.body.apply_forces_and_torques_at_position(self._f, self._tq, self._pos, self._ind, False)

    def apply_world_force(self, force_world, torque_world=(0, 0, 0)):
        self._f[0] = force_world
        self._tq[0] = torque_world
        self.body.apply_forces_and_torques_at_position(self._f, self._tq, self._pos, self._ind, True)

    def set_vel_target(self, name, v):
        self._vel_t[0, self.idx[name]] = v
        self.robot.set_dof_velocity_targets(self._vel_t, self._ind)

    def set_pos_target(self, name, x):
        self._pos_t[0, self.idx[name]] = x
        self.robot.set_dof_position_targets(self._pos_t, self._ind)

    def set_valve_friction(self, max_torque):
        mf = self.valve.get_dof_max_forces().copy()
        mf[:] = max_torque
        self.valve.set_dof_max_forces(mf, self._ind)

    # ----------------------------------------------------------------- state reset
    def set_root_pose(self, pos, quat_xyzw, lin=(0, 0, 0), ang=(0, 0, 0)):
        tf = np.array([[*pos, *quat_xyzw]], np.float32)
        self.robot.set_root_transforms(tf, self._ind)
        v = np.array([[*lin, *ang]], np.float32)
        self.robot.set_root_velocities(v, self._ind)

    def reset_robot(self, pos, yaw=0.0, open_q=None):
        """Teleport the vehicle (released clamps, open turner) and zero all velocities and targets."""
        import math as _m
        from . import usd_clamp
        q = np.array([[0, 0, _m.sin(yaw / 2), _m.cos(yaw / 2)]], np.float32)
        tf = np.array([[*pos, *q[0]]], np.float32)
        self.robot.set_root_transforms(tf, self._ind)
        self.robot.set_root_velocities(np.zeros((1, 6), np.float32), self._ind)
        d = np.zeros((1, len(self.dof_names)), np.float32)
        qa = usd_clamp.arm_q(0.0)
        for n, i in self.idx.items():
            if n.startswith("arm_") and n.endswith("_pos"):
                d[0, i] = qa
            elif n.startswith("arm_") and n.endswith("_neg"):
                d[0, i] = -qa
            elif n.startswith("vjaw"):
                d[0, i] = open_q if open_q is not None else 0.45
        self.robot.set_dof_positions(d, self._ind)
        self.robot.set_dof_velocities(np.zeros_like(d), self._ind)
        self._vel_t[:] = 0
        self._pos_t[:] = 0
        self.robot.set_dof_velocity_targets(self._vel_t, self._ind)
        self.robot.set_dof_position_targets(self._pos_t, self._ind)
        self._unwrap = {}

    def step(self, n=1):
        for _ in range(n):
            if self.slot is not None:
                self.slot.update()
            self.SM.step(steps=1)
            self.t += self.dt
            if self.valve is not None:
                self.valve_angle()       # keep the unwrap tracker updated every step
            if "turn" in self.idx:
                self.q("turn")
