# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import euler_xyz_from_quat

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def rally_resolved(env: ManagerBasedRLEnv) -> torch.Tensor:
    """End a two-player rally after its result reward has been determined."""
    return env.rally_resolved


def robot_fell(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    minimum_height: float = 0.4,
    max_tilt_deg: float = 60.0,
) -> torch.Tensor:
    """End a training episode when a robot is down.

    Only active when ``cfg.fall_termination`` is set (the stand warm-up stage).
    The evaluation environment never terminates on posture, so the drill and
    self-play stages keep the rally alive instead.
    """
    if not bool(getattr(env.cfg, "fall_termination", False)):
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    robot = env.scene[asset_cfg.name]
    height = robot.data.root_pos_w[:, 2] - env.scene.env_origins[:, 2]
    roll, pitch, _ = euler_xyz_from_quat(robot.data.root_quat_w)
    tilt = torch.maximum(roll.abs(), pitch.abs())
    limit = torch.deg2rad(torch.tensor(max_tilt_deg, device=tilt.device, dtype=tilt.dtype))
    fell = (height < minimum_height) | (tilt > limit)
    if getattr(env.cfg, "planned_outcome_rewards", False) and env.cfg.stage == "planned_receive":
        side = 0 if asset_cfg.name == "robot_0" else 1
        return fell & (env.initial_hitter == side)
    if bool(getattr(env.cfg, "single_side", False)):
        # In a single-robot drill the passive robot is held at the default
        # pose; with no balance policy it slowly collapses.  That posture is
        # irrelevant to the rally (it is parked behind the back line), so do
        # not let it terminate the active robot's episode.
        active = getattr(env, "active_side", None)
        if active is not None:
            side = 0 if asset_cfg.name == "robot_0" else 1
            fell = fell & (active == side)
    return fell



def opening_practice_done(env: ManagerBasedRLEnv) -> torch.Tensor:
    """End the exercise after a verified opening, with normal rally scores intact."""
    completed = env.opening_return | env.verified_serve
    if env.cfg.planned_outcome_rewards and env.cfg.stage == "planned_receive":
        return completed
    return (env._shuttle_level < 0) & completed
