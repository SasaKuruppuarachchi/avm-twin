"""Physical and algorithmic parameters of the aerial valve manipulator (AVM) digital twin.

All values are SI. Values marked [HW] are taken from the hardware prototype / project report,
values marked [EST] are engineering estimates for components that were not measured, and
values marked [SIM] are simulation-only settings.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math


@dataclass
class Airframe:
    n_rotors: int = 6                    # [HW] hexacopter
    arm_length: float = 0.34             # [HW photo] ~680 mm wheelbase hex frame
    prop_radius: float = 0.152           # [HW photo] 12 in propellers
    body_mass: float = 2.59              # [HW/EST] frame+motors+battery+electronics+clamp brackets; vehicle total 3.30 kg [HW]
    body_inertia: tuple = (0.045, 0.045, 0.080)   # [EST] kg m^2
    max_thrust_per_rotor: float = 13.0   # [EST] N  -> T/W ~ 2.4
    min_thrust_per_rotor: float = 0.25   # [EST] N  idle
    yaw_moment_coeff: float = 0.016      # [EST] Q = c_q * T (m)
    motor_time_constant: float = 0.035   # [EST] s
    linear_drag: tuple = (0.35, 0.35, 0.50)  # [EST] N/(m/s)
    figure_of_merit: float = 0.65        # [EST] for momentum-theory power
    air_density: float = 1.2


@dataclass
class PassiveGripper:
    """Load-actuated landing clamp (one per side; two per vehicle)."""
    pipe_radius: float = 0.045           # [HW] 90 mm pipe
    x_offset: float = 0.121              # [HW photo] clamps straddle the valve, 242 mm apart along the pipe
    dock_height: float = 0.406           # [CAD] H: pipe centre -> vehicle CG when clamped (report quotes 0.28)
    slider_travel: float = 0.063         # [CAD] slider stroke released -> nominal grip (gripper_geom.S_GRIP)
    spring_stiffness: float = 80.0       # [EST] N/m return spring (compression spring in the mount)
    spring_preload: float = 3.0          # [EST] N
    jaw_open_angle: float = 0.70         # [EST] rad, jaw rotation between closed and released
    jaw_pivot: tuple = (0.060, 0.078)    # (y, z) of jaw pivot w.r.t. pipe centre when docked
    jaw_halfwidth_x: float = 0.018       # half thickness of jaw pair (two plates)
    pad_radius: float = 0.007            # rubber pad (capsule) radius
    saddle_half_angle_deg: float = 28.0  # V-saddle contact lines at +-angle from top
    contact_angle_deg: float = 120.0     # [HW] near-120 deg three-point contact
    slider_mass: float = 0.10
    jaw_mass: float = 0.06
    friction: float = 0.65               # rubber pads on pipe (calibrated, Exp. 1)
    linkage_friction: float = 0.0        # PhysX jointFriction coeff. (not used by default)
    slot_friction: float = 0.0           # optional slider binding friction (superseded by the exact linkage)
    guide_length: float = 0.040          # slider bushing length (16 mm CF tube in 20 mm tube)
    slot_clearance: float = 0.0005       # [EST] pin clearance in the printed slot (m)
    slot_stiffness: float = 30000.0      # compliant slot stop (N/m) (calibrated, Exp. 1)
    stroke_limit: float = 0.066          # [CAD] slider end stop (stem bottoms out)


@dataclass
class ValveTurner:
    """Two-DOF three-jaw valve turning end effector (engage + rotate)."""
    hub_z: float = -0.176                # hub height in body frame (jaws reach the handwheel when docked)
    rack_travel: float = 0.0275          # [HW] rack travel 27.5 mm
    jaw_pivot_radius: float = 0.075      # [EST]
    jaw_open_angle: float = 0.45         # rad
    jaw_length: float = 0.085
    turn_speed: float = 2 * math.pi * 60 / 60.0   # rad/s (60 rpm; HW motor 80 rpm no-load)
    turn_torque_limit: float = 12.0      # N m (geared motor stall torque, [EST])
    engage_force: float = 400.0          # N rack force (self-locking rack & pinion) [SIM: sized so jaw grip is not the limit]
    float_travel: float = 0.015          # [SIM design option] lateral compliance of the hub (0 = rigid, as built)
    float_stiffness: float = 350.0       # N/m centring spring of the compliant float
    hub_mass: float = 0.15
    jaw_mass: float = 0.02


@dataclass
class Valve:
    handwheel_radius: float = 0.050      # [HW] operating region 90-120 mm diameter
    handwheel_height: float = 0.145      # [HW photo] handwheel plane above pipe centre
    breakaway_torque: float = 0.052      # [HW] measured 130 g dead-weight test
    viscous: float = 0.02                # N m s/rad


@dataclass
class Camera:
    width: int = 640
    height: int = 480
    hfov_deg: float = 62.2               # [HW] Raspberry Pi camera v2
    rate_hz: float = 15.0
    mount: tuple = (0.0, 0.135, -0.035)  # body frame (beside the valve-turner hub)
    latency_s: float = 0.05              # pipeline latency (varied in experiments)


@dataclass
class Marker:
    dictionary: str = "DICT_APRILTAG_36h11"  # [HW] AprilTag 36h11 family (OpenCV AprilTag dictionary)
    size: float = 0.18                   # m (black border edge) [EST]; 36h11 needs ~180 mm to decode from 2 m
    max_reproj_px: float = 8.0           # sanity gate on every fix (wrong corners on occluded/distant tags)
    error_correction: float = 0.6        # OpenCV errorCorrectionRate (lower = fewer wrong-ID decodes at long range)
    # Marker centres in the valve frame (x along pipe, y across, on the deck)
    layout: tuple = ((-0.20, 0.26, 0), (0.20, 0.26, 1), (-0.20, -0.26, 2), (0.20, -0.26, 3))


@dataclass
class Controller:
    rate_hz: float = 400.0
    kp_pos: tuple = (1.1, 1.1, 1.4)
    kp_vel: tuple = (2.4, 2.4, 4.0)
    ki_vel: tuple = (0.4, 0.4, 1.0)
    kd_vel: tuple = (0.05, 0.05, 0.0)
    max_vel_xy: float = 2.0
    max_vel_z: float = 1.0
    max_tilt_deg: float = 30.0
    kp_att: tuple = (7.0, 7.0, 3.0)
    kp_rate: tuple = (0.18, 0.18, 0.25)
    ki_rate: tuple = (0.08, 0.08, 0.05)
    kd_rate: tuple = (0.004, 0.004, 0.0)


@dataclass
class Estimator:
    """GNSS/INS position error model (coarse navigation)."""
    gnss_bias_sigma: float = 0.25        # m, slowly varying bias (report: ~20 cm accuracy)
    gnss_bias_tau: float = 60.0          # s
    gnss_noise: float = 0.03             # m white noise
    yaw_bias_sigma_deg: float = 3.0
    baro_bias_sigma: float = 0.10


@dataclass
class Wind:
    mean: tuple = (0.0, 0.0, 0.0)
    gust_sigma: float = 0.6              # m/s
    gust_tau: float = 2.0                # s


@dataclass
class Params:
    airframe: Airframe = field(default_factory=Airframe)
    gripper: PassiveGripper = field(default_factory=PassiveGripper)
    turner: ValveTurner = field(default_factory=ValveTurner)
    valve: Valve = field(default_factory=Valve)
    camera: Camera = field(default_factory=Camera)
    marker: Marker = field(default_factory=Marker)
    ctrl: Controller = field(default_factory=Controller)
    est: Estimator = field(default_factory=Estimator)
    wind: Wind = field(default_factory=Wind)
    physics_dt: float = 1.0 / 400.0

    def total_mass_nominal(self) -> float:
        g, t = self.gripper, self.turner
        return (self.airframe.body_mass + 2 * (g.slider_mass + 2 * g.jaw_mass)
                + t.hub_mass + 0.02 + 3 * t.jaw_mass + 0.04)     # 0.04: compliant-float carriages
