"""World assembly shared by all experiments: lights, ground, target valve station, home pipe-stand, vehicle."""
from __future__ import annotations

import math
import numpy as np

from .params import Params
from . import sim, usd_robot, usd_station

TARGET = np.array([0.0, 0.0, 0.0])        # station origin (deck under valve)
HOME = np.array([-5.0, 1.5, 0.0])          # home pipe-stand origin
PIPE_H = 0.55                              # pipe centre above the deck


def build(p: Params, env="basic", start="home", start_pos=None, start_yaw=0.0, markers=True):
    stage = sim.new_stage(p.physics_dt)
    if env == "industrial":
        from .usd_env import build_industrial
        envinfo = build_industrial(stage, p)
        target, home = envinfo["target"], envinfo["home"]
        smats = dict(pipe=envinfo["materials"]["blue"], steel=envinfo["materials"]["galv"])
        supports = False
    else:
        from pxr import UsdLux
        sim.ground(stage)
        sun = UsdLux.DistantLight.Define(stage, "/World/sun")
        sun.CreateIntensityAttr(3000)
        UsdLux.DomeLight.Define(stage, "/World/dome").CreateIntensityAttr(700)
        target, home = TARGET, HOME
        smats, supports = None, True
    st = usd_station.build_station(stage, "/World/station", p, pos=tuple(target), pipe_height=PIPE_H,
                                   with_markers=markers, mats=smats, supports=supports)
    hm = usd_station.build_station(stage, "/World/home", p, pos=tuple(home), pipe_height=PIPE_H,
                                   with_markers=False, pipe_length=2.6, mats=smats, supports=True)
    zc = PIPE_H
    dock = np.array([target[0], target[1], target[2] + zc + p.gripper.dock_height])
    home_dock = np.array([home[0], home[1], home[2] + zc + p.gripper.dock_height])
    if start == "home":
        pos = home_dock + np.array([0, 0, p.gripper.slider_travel + 0.004])
    else:
        pos = np.asarray(start_pos, float)
    paths = usd_robot.build_robot(stage, "/World/avm", p, pos=tuple(pos), yaw=start_yaw)
    return dict(stage=stage, station=st, home_station=hm, dock=dock, home_dock=home_dock, robot=paths,
                target=np.asarray(target), home=np.asarray(home))
