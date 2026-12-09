# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor
from isaaclab.utils.math import euler_xyz_from_quat, quat_apply, wrap_to_pi

from .shuttle import recovery_position
from .terminations import robot_fell

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def foot_slip_penalty(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    foot_height_threshold: float = 0.08,
) -> torch.Tensor:
    """Penalize horizontal foot motion while the feet are close to the ground."""
    robot: Articulation = env.scene[asset_cfg.name]
    foot_pos_w = robot.data.body_pos_w[:, asset_cfg.body_ids, :]
    foot_vel_w = robot.data.body_lin_vel_w[:, asset_cfg.body_ids, :]

    foot_height = foot_pos_w[..., 2]
    foot_speed_xy = torch.linalg.norm(foot_vel_w[..., :2], dim=-1)
    foot_speed_xy = torch.clamp(foot_speed_xy, min=0.0, max=5.0)
    near_ground = (foot_height < foot_height_threshold).float()

    return torch.sum(foot_speed_xy * near_ground, dim=1)


def racket_ground_support_penalty(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    force_threshold: float = 3.0,
    force_scale: float = 10.0,
    max_penalty: float = 1.0,
) -> torch.Tensor:
    """Penalize sustained, high-force racket contact with the ground.

    This reads the contact sensor's filtered force matrix, so contacts with
    the shuttlecock or other robot bodies are excluded. The contact must stay
    above ``force_threshold`` throughout the configured sensor history before
    the penalty is activated.
    """
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    force_history = sensor.data.force_matrix_w_history[:, :, sensor_cfg.body_ids]
    force_history = torch.linalg.norm(force_history, dim=-1).amax(dim=-1)

    sustained_contact = torch.all(force_history > max(force_threshold, 0.0), dim=1).any(dim=-1)
    current_force = force_history[:, 0].amax(dim=-1)
    penalty = torch.clamp(current_force / max(force_scale, 1e-6), min=0.0, max=max_penalty)
    return sustained_contact.float() * penalty


def _event_scale(env: ManagerBasedRLEnv) -> float:
    """Cancel RewardManager's dt scaling for one-step events."""
    return 1.0 / max(float(env.step_dt), 1e-6)


def _not_serve(env: ManagerBasedRLEnv) -> torch.Tensor | None:
    """Zero for episodes that start with the assignment's drop serve.

    The frozen landing/intercept targets are meaningless before the server has
    hit the drop, so movement shaping toward them must not run on serve rows.
    """
    mask = getattr(env, "serve_active", None)
    return None if mask is None else (~mask).float()


def _receiver_mask(env: ManagerBasedRLEnv, side: int) -> torch.Tensor:
    """Which side is currently responsible for covering the court.

    The footwork terms used to gate on ``initial_hitter``, i.e. the receiver of
    the ball-machine opening.  In a real rally that is only the first exchange:
    after the opening return the *other* player has to run to the shuttle, and
    with the gate on ``initial_hitter`` it earned no locomotion shaping at all.
    With ``rally_targets`` the environment refreshes the frozen landing /
    interception point after every hit and publishes the side on turn as
    ``receive_side``, so the same shaping stays valid for the whole rally.
    Stages without the flag keep the original opening-only behaviour.
    """
    receive = getattr(env, "receive_side", None)
    if receive is None:
        return env.initial_hitter == side
    return receive == side


def _net_task(env: ManagerBasedRLEnv) -> torch.Tensor | None:
    """1.0 on net-feed episodes, 0 on back-court episodes (None outside p1_all)."""
    mask = getattr(env, "net_task_mask", None)
    return None if mask is None else mask.float()


def _back_task(env: ManagerBasedRLEnv) -> torch.Tensor | None:
    """Complement of ``_net_task``: the L (slow_high) objective."""
    mask = getattr(env, "net_task_mask", None)
    return None if mask is None else (~mask).float()


def _rally_targets(env: ManagerBasedRLEnv) -> bool:
    return bool(getattr(env.cfg, "rally_targets", False))


def _hit_budget_mask(env: ManagerBasedRLEnv, side: int, hit_cap: int) -> torch.Tensor:
    """Per-rally hit-budget mask: zero once this player's hit count exceeds the cap."""
    if hit_cap <= 0:
        hit_cap = int(getattr(env.cfg, "process_reward_cap", 0) or 0)
    if hit_cap <= 0:
        return torch.ones(env.num_envs, device=env.device)
    return (env.hit_count[:, side] <= hit_cap).float()


def _anti_farm_hit_scale(env: ManagerBasedRLEnv, side: int) -> torch.Tensor:
    """Damp per-hit shaping once a rally turns into net-to-net tapping.

    The 2026-11 self-play run collapsed into two robots trading soft taps at
    the net: every tap was a fresh ``just_hit`` frame, so ``hit``/``contact``/
    ``swing``/``outgoing``/``net_clear``/``return_net`` paid forever and no
    rally ever resolved.  The outcome terms (``win_loss``, ``landing``) were
    never reached.  Rally length alone, and the specific signature of both
    players inside 2.5 m of the net with a slow shuttle, are what the exploit
    looks like, so the per-hit shaping is damped on exactly those courts.

    The damping is intentional not to touch terminal outcomes: winning a long
    rally still pays in full, it just no longer pays per exchange.
    """
    scale = _hit_budget_mask(env, side, 0)
    if bool(getattr(env.cfg, "single_side", False)) or bool(getattr(env.cfg, "coop", False)):
        # Single-side drills and the cooperative drill have no second policy
        # that could keep a tap rally alive, so length damping is unnecessary
        # there (``process_reward_cap`` still applies).
        return scale

    total_hits = env.hit_count.sum(dim=1)
    # Soft decay keeps a real 5-6 exchange rally trainable; the hard zero is
    # reserved for the net-tapping geometry.
    decay = torch.where(
        total_hits <= 3,
        torch.ones_like(scale),
        torch.where(
            total_hits <= 6,
            torch.full_like(scale, 0.35),
            torch.full_like(scale, 0.10),
        ),
    )
    origins = env.scene.env_origins
    robot_x = torch.stack(
        [
            (robot.data.root_pos_w[:, 0] - origins[:, 0]).abs()
            for robot in env._robots
        ],
        dim=1,
    )
    both_at_net = robot_x.amax(dim=1) < 2.5
    local = env._shuttle.data.root_pos_w - origins
    sign = 1.0 if side == 0 else -1.0
    net_side = (sign * local[:, 0]) > -1.8
    slow = (sign * env._shuttle.data.root_lin_vel_w[:, 0]) < 5.0
    tap = both_at_net & net_side & slow & (total_hits >= 3)
    return torch.where(tap, torch.zeros_like(scale), scale * decay)


def agent_serve_track_cost(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    side: int,
    contact_height: float = 0.95,
    height_weight: float = 1.0,
) -> torch.Tensor:
    """Per-step penalty for the racket not being at the opening intercept.

    ``serve_move`` is a potential: it telescopes, so it pays a one-off difference
    and then stops pushing.  That is enough to reward a sidestep but it cannot
    hold the racket in place against the policy's own drift -- measured
    2026-11-20, the ready pose starts at 0.94 m under the drop and the policy
    walks the racket to 1.25 m within half a second, so no contact is ever made.

    This term pays a continuous cost for the sweet spot being away from the drop
    in the horizontal plane and away from ``contact_height`` vertically, so the
    only way to stop losing reward is to keep the racket on the shuttle.
    """
    if not bool(getattr(env.cfg, "shuttle_active", False)):
        return torch.zeros(env.num_envs, device=env.device)
    serve = getattr(env, "serve_active", torch.zeros_like(env.rally_resolved)) & getattr(
        env, "serve_pending", torch.zeros_like(env.rally_resolved)
    )
    if not bool(serve.any()):
        return torch.zeros(env.num_envs, device=env.device)
    robot: Articulation = env.scene[asset_cfg.name]
    index = env._sweet_spot_ids[side]
    sweet = robot.data.body_pos_w[:, index] - env.scene.env_origins
    target = env._landing_target
    horizontal = torch.linalg.norm(sweet[:, :2] - target, dim=-1)
    vertical = (sweet[:, 2] - contact_height).abs() * float(height_weight)
    active = (
        (~env.rally_resolved)
        & serve
        & (getattr(env, "serve_server", torch.full_like(env.rally_resolved.long(), -1)) == side)
    )
    cost = (horizontal + 0.5 * vertical).clamp(max=3.0)
    return torch.where(active, cost, torch.zeros_like(cost))


def agent_serve_stall_penalty(
    env: ManagerBasedRLEnv,
    side: int,
    grace: float = 2.0,
) -> torch.Tensor:
    """Per-step penalty once the opening hit is overdue.

    Dense serve shaping (``serve_move``/``serve_windup``/``serve_swing``/
    ``serve_face``) is paid every step the shuttle is near the racket, so a
    policy that hovers under the fixed drop without touching it accumulates
    more pose reward than a policy that serves and ends the episode in ~1 s.
    A 2 s grace window is far longer than the ~0.7 s the drop needs to fall,
    so only genuine stalling is charged.
    """
    pending = getattr(env, "serve_pending", None)
    if pending is None:
        return torch.zeros(env.num_envs, device=env.device)
    wait = getattr(env, "serve_wait_time", torch.zeros_like(env.rally_resolved))
    server = getattr(env, "serve_server", torch.full_like(env.rally_resolved.long(), -1))
    stalled = pending & (server == side) & (wait > grace)
    return stalled.float()


def agent_root_height_violation_cost(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    minimum_height: float = 0.55,
    height_sigma: float = 10.0,
) -> torch.Tensor:
    """Zero-at-valid, bounded cost for dropping the robot root too low."""
    robot: Articulation = env.scene[asset_cfg.name]
    deficit = torch.clamp(minimum_height - robot.data.root_pos_w[:, 2], min=0.0)
    return 1.0 - torch.exp(-deficit * height_sigma)


def agent_root_orientation_violation_cost(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    side: int,
    max_rp_angle_deg: float = 45.0,
    max_yaw_angle_deg: float = 90.0,
    rad_sigma: float = 10.0,
) -> torch.Tensor:
    """Zero-at-valid, bounded canonical-frame orientation violation cost."""
    robot: Articulation = env.scene[asset_cfg.name]
    roll, pitch, yaw = euler_xyz_from_quat(robot.data.root_quat_w)
    yaw = wrap_to_pi(yaw - side * torch.pi)
    rp_limit = torch.deg2rad(torch.tensor(max_rp_angle_deg, device=roll.device, dtype=roll.dtype))
    yaw_limit = torch.deg2rad(torch.tensor(max_yaw_angle_deg, device=yaw.device, dtype=yaw.dtype))
    excess = (
        torch.clamp(roll.abs() - rp_limit, min=0.0)
        + torch.clamp(pitch.abs() - rp_limit, min=0.0)
        + torch.clamp(yaw.abs() - yaw_limit, min=0.0)
    )
    return 1.0 - torch.exp(-excess * rad_sigma)


def agent_action_rate_l2(env: ManagerBasedRLEnv, action_name: str) -> torch.Tensor:
    """Action-rate penalty for one action term instead of the full joint action."""
    action_term = env.action_manager.get_term(action_name)
    offset = 0
    for name in env.action_manager.active_terms:
        term = env.action_manager.get_term(name)
        if name == action_name:
            previous = env.action_manager.prev_action[:, offset : offset + term.action_dim]
            return torch.sum(torch.square(action_term.raw_actions - previous), dim=-1)
        offset += term.action_dim
    raise ValueError(f"Unknown action term: {action_name}")


def agent_interval_approach_cost(
    env: ManagerBasedRLEnv,
    side: int,
    min_height: float = 0.5,
    max_height: float = 2.0,
    full_reward_radius: float = 0.1,
    distance_sigma: float = 0.45,
    hit_cap: int = 0,
) -> torch.Tensor:
    """One-shot receive-position error cost, zero for an ideal approach.

    The environment emits the event both when the player hits and when the
    incoming shuttle leaves the receive interval as a miss.  A policy therefore
    cannot avoid this cost merely by refusing to swing.
    """
    del min_height, max_height
    distance = env.approach_event_distance[:, side]
    valid = env.approach_reward_event[:, side]
    outside = torch.clamp(distance - max(full_reward_radius, 0.0), min=0.0)
    proximity = torch.exp(-(outside / max(distance_sigma, 1e-6)))
    return valid.float() * (1.0 - proximity) * _hit_budget_mask(env, side, hit_cap) * _event_scale(env)


def agent_outgoing_shot_quality_cost(
    env: ManagerBasedRLEnv,
    shuttle_cfg: SceneEntityCfg,
    side: int,
    target_speed: float = 10.0,
    minimum_net_clearance_height: float = 1.55,
    direction_sigma: float = 0.15,
    eps: float = 1e-6,
    hit_cap: int = 0,
) -> torch.Tensor:
    """One-shot outgoing speed/direction error cost, zero for a quality shot."""
    shuttle: RigidObject = env.scene[shuttle_cfg.name]
    sign = 1.0 if side == 0 else -1.0
    velocity = shuttle.data.root_lin_vel_w.clone()
    velocity[:, :2] *= sign
    speed = torch.linalg.norm(velocity, dim=-1)
    speed_quality = torch.clamp(speed / max(target_speed, eps), 0.0, 1.0)

    shuttle_pos = shuttle.data.root_pos_w - env.scene.env_origins
    shuttle_pos = shuttle_pos.clone()
    shuttle_pos[:, :2] *= sign
    direction = velocity / torch.clamp(speed.unsqueeze(-1), min=eps)
    court = env.cfg.court
    net_distance = torch.clamp(court.net_x - shuttle_pos[:, 0], min=eps)
    half_width = court.singles_half_width if court.use_singles_bounds else court.doubles_half_width
    zeros = torch.zeros_like(net_distance)
    normals = torch.stack(
        (
            torch.stack((-torch.ones_like(net_distance), zeros, zeros), dim=-1),
            torch.stack((shuttle_pos[:, 1] - half_width, net_distance, zeros), dim=-1),
            torch.stack((-shuttle_pos[:, 1] - half_width, -net_distance, zeros), dim=-1),
            torch.stack((minimum_net_clearance_height - shuttle_pos[:, 2], zeros, -net_distance), dim=-1),
        ),
        dim=1,
    )
    signed_violations = torch.sum(normals * direction.unsqueeze(1), dim=-1)
    normalized_violations = torch.relu(signed_violations) / torch.clamp(torch.linalg.norm(normals, dim=-1), min=eps)
    direction_error = torch.linalg.norm(normalized_violations, dim=-1)
    direction_quality = torch.exp(-(direction_error / max(direction_sigma, eps)))
    event = env.outgoing_eval_step[:, side] == env.episode_length_buf
    return (
        event.float()
        * (1.0 - speed_quality * direction_quality)
        * _hit_budget_mask(env, side, hit_cap)
        * _event_scale(env)
    )


def agent_rally_result_reward(env: ManagerBasedRLEnv, side: int) -> torch.Tensor:
    """Reward the actual rally outcome, including points won from opponent faults."""
    won = env.rally_just_resolved & (env.rally_loser == 1 - side)
    lost = env.rally_just_resolved & (env.rally_loser == side)
    return (won.float() - lost.float()) * _event_scale(env)


def agent_alive(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Constant survival reward (the reward manager multiplies by dt)."""
    return torch.ones(env.num_envs, device=env.device)


def agent_upright_cost(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Squared roll/pitch, zero for an upright torso."""
    robot: Articulation = env.scene[asset_cfg.name]
    roll, pitch, _ = euler_xyz_from_quat(robot.data.root_quat_w)
    return roll.square() + pitch.square()


def agent_base_ang_vel_xy_penalty(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Squared roll/pitch angular velocity of the base.

    A static tilt penalty is silent until the torso has already rotated.  The
    body-frame angular velocity gives the policy a gradient while it is still
    tipping, which is the standard base-stability term in locomotion reward
    sets (see Hwangbo et al. 2019; Rudin et al. 2021 reward tables).
    """
    robot: Articulation = env.scene[asset_cfg.name]
    return torch.sum(torch.square(robot.data.root_ang_vel_b[:, :2]), dim=-1)


def agent_root_height_cost(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, minimum_height: float = 0.55
) -> torch.Tensor:
    """Positive when the root drops below the standing height."""
    robot: Articulation = env.scene[asset_cfg.name]
    height = robot.data.root_pos_w[:, 2] - env.scene.env_origins[:, 2]
    return torch.clamp(minimum_height - height, min=0.0)


def agent_intercept_arrival(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    side: int,
    radius: float = 0.8,
) -> torch.Tensor:
    """One-shot reward for being at the interception point when the shuttle
    crosses racket height (1.6 m), not when it lands."""
    robot: Articulation = env.scene[asset_cfg.name]
    root = robot.data.root_pos_w - env.scene.env_origins
    roll, pitch, _ = euler_xyz_from_quat(robot.data.root_quat_w)
    upright = (root[:, 2] > 0.45) & (roll.abs() < 0.8) & (pitch.abs() < 0.8)
    distance = torch.linalg.norm(root[:, :2] - env._intercept_target, dim=-1)
    eligible = env.intercept_event & (_receiver_mask(env, side)) & upright
    bonus = (1.0 - distance / max(radius, 1e-6)).clamp(min=0.0, max=1.0)
    reward = torch.where(eligible, bonus, torch.zeros_like(bonus)) * _event_scale(env)
    mask = _not_serve(env)
    return reward if mask is None else reward * mask


def agent_racket_intercept(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    side: int,
    radius: float = 1.5,
) -> torch.Tensor:
    """One-shot reward for having the racket near the shuttle at the crossing.

    The body intercept reward only asks the robot to be at the interception
    point; the racket can stay at hip height.  This term pays the actual
    racket-to-shuttle distance on the frame the shuttle crosses 1.6 m.
    """
    if not bool(env.cfg.shuttle_active):
        return torch.zeros(env.num_envs, device=env.device)
    robot: Articulation = env.scene[asset_cfg.name]
    index = env._sweet_spot_ids[side]
    sweet_pos = robot.data.body_pos_w[:, index]
    distance = torch.linalg.norm(env._shuttle.data.root_pos_w - sweet_pos, dim=-1)
    bonus = (1.0 - distance / max(radius, 1e-6)).clamp(min=0.0, max=1.0)
    eligible = env.intercept_event & (_receiver_mask(env, side))
    reward = torch.where(eligible, bonus, torch.zeros_like(bonus)) * _event_scale(env)
    mask = _not_serve(env)
    if mask is not None:
        reward = reward * mask
    # High-racket interception is the L objective; F3 contacts low instead.
    task = _back_task(env)
    return reward if task is None else reward * task


def agent_approach_potential(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    side: int,
    gamma: float = 0.995,
    min_height: float = 0.3,
    max_height: float = 2.2,
) -> torch.Tensor:
    """Potential-based racket-to-shuttle shaping while the player is receiving.

    ``r = gamma * phi' - phi`` with ``phi = -distance`` keeps the optimal policy
    unchanged, unlike a raw distance penalty.
    """
    robot: Articulation = env.scene[asset_cfg.name]
    local = env._shuttle.data.root_pos_w - env.scene.env_origins
    sign = 1.0 if side == 0 else -1.0
    canonical_x = sign * local[:, 0]
    tracking = (
        (env.agent_state[:, side] == env.READY)
        & env.approach_reward_pending[:, side]
        & (local[:, 2] >= min_height)
        & (local[:, 2] <= max_height)
        & (canonical_x < 0.0)
        & bool(env.cfg.shuttle_active)
    )
    sweet_pos = robot.data.body_pos_w[:, env._sweet_spot_ids[side]]
    distance = torch.linalg.norm(env._shuttle.data.root_pos_w - sweet_pos, dim=-1)
    phi = torch.where(tracking, -distance, torch.zeros_like(distance))
    previous = env._approach_phi[:, side]
    env._approach_phi[:, side] = phi
    reward = (gamma * phi - previous) * _event_scale(env)
    # A serve's drop falls toward the racket, so this 3D potential pays for
    # standing still; the serve has ``agent_serve_approach`` instead.  Without
    # this mask a mixed serve/feed stage would resurrect the standing exploit.
    mask = _not_serve(env)
    return reward if mask is None else reward * mask


def agent_hit_reward(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    side: int,
    sweet_spot_sigma: float = 0.25,
) -> torch.Tensor:
    """One-shot reward for a valid hit, larger when the sweet spot meets the shuttle."""
    if not bool(env.cfg.shuttle_active):
        return torch.zeros(env.num_envs, device=env.device)
    robot: Articulation = env.scene[asset_cfg.name]
    sweet_pos = robot.data.body_pos_w[:, env._sweet_spot_ids[side]]
    distance = torch.linalg.norm(env._shuttle.data.root_pos_w - sweet_pos, dim=-1)
    quality = torch.exp(-distance / max(sweet_spot_sigma, 1e-6))
    return env.just_hit[:, side].float() * quality * _anti_farm_hit_scale(env, side) * _event_scale(env)


def agent_racket_contact_bonus(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    side: int,
    radius: float = 0.35,
) -> torch.Tensor:
    """One-shot bonus for a *real* racket contact, weighted by contact height.

    Paying for the minimum racket-to-shuttle distance let the policy hover
    0.3 m away at 1.3 m height and collect the bonus without touching the
    shuttle.  The bonus is now paid only on the contact frame (``just_hit``),
    using the closest-approach distance/height latched by the contact window,
    so the last few centimetres must actually be closed.
    """
    if not bool(env.cfg.shuttle_active):
        return torch.zeros(env.num_envs, device=env.device)
    robot: Articulation = env.scene[asset_cfg.name]
    index = env._sweet_spot_ids[side]
    sweet_pos = robot.data.body_pos_w[:, index]
    to_ball = env._shuttle.data.root_pos_w - sweet_pos
    live_distance = torch.linalg.norm(to_ball, dim=-1)
    live_height = env._shuttle.data.root_pos_w[:, 2] - env.scene.env_origins[:, 2]
    latched_distance = env.approach_event_distance[:, side]
    latched_height = env.approach_event_height[:, side]
    distance = torch.where(latched_distance > 0.0, latched_distance, live_distance)
    height = torch.where(latched_height > 0.0, latched_height, live_height)
    # Height gate: a racket parked at its rest height catches the shuttle at
    # ~0.5 m, which can never clear the 1.52 m net.
    # The serve must be contacted below 1.15 m, so the useful window is
    # ~0.5-1.1 m.  The old 0.8-1.6 ramp left a 0.57 m block at 0.08, which
    # let the 2026-11-01 serve policy block the drop at 0.57 m and never
    # swing.  Score the legal serve window fully and give a low block little.
    height_weight = ((height - 0.5) / 0.55).clamp(min=0.0, max=1.0)
    bonus = (1.0 - distance / max(radius, 1e-6)).clamp(min=0.0, max=1.0) * height_weight
    eligible = env.just_hit[:, side]
    return torch.where(eligible, bonus, torch.zeros_like(bonus)) * _anti_farm_hit_scale(env, side) * _event_scale(env)


def agent_swing_speed(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    side: int,
    v_target: float = 4.0,
) -> torch.Tensor:
    """Reward a racket that is swinging *through* the shuttle toward the opponent.

    Rewarding motion "toward the shuttle" is wrong when the shuttle is flying at
    the player: that direction is backwards.  The sweet-spot velocity is
    projected on the court-forward axis (+x for player 0), so only a forward
    swing scores.
    """
    if not bool(env.cfg.shuttle_active):
        return torch.zeros(env.num_envs, device=env.device)
    robot: Articulation = env.scene[asset_cfg.name]
    index = env._sweet_spot_ids[side]
    sweet_vel = robot.data.body_lin_vel_w[:, index]
    sign = 1.0 if side == 0 else -1.0
    speed = (sign * sweet_vel[:, 0]).clamp(min=0.0)
    quality = (speed / max(v_target, 1e-6)).clamp(max=1.0)
    return env.just_hit[:, side].float() * quality * _anti_farm_hit_scale(env, side) * _event_scale(env)


def agent_hit_outgoing(
    env: ManagerBasedRLEnv,
    side: int,
    v_target: float = 8.0,
    min_speed: float = 2.0,
) -> torch.Tensor:
    """One-shot reward for sending the shuttle toward the opponent's court.

    Contact alone can be earned by parking the racket under a falling shuttle;
    this term pays the post-contact velocity component that actually carries
    the shuttle across the net.  The 2026-11-01 serve block (~1.5 m/s) still
    collected ~20% of this reward, which kept the block competitive after the
    serve fault was fixed; ``min_speed`` is a baseline so a block scores zero
    and the gradient only starts once the shot is actually moving.
    """
    if not bool(env.cfg.shuttle_active):
        return torch.zeros(env.num_envs, device=env.device)
    sign = 1.0 if side == 0 else -1.0
    velocity = env._shuttle.data.root_lin_vel_w
    forward = (sign * velocity[:, 0]).clamp(min=0.0)
    quality = ((forward - min_speed) / max(v_target - min_speed, 1e-6)).clamp(min=0.0, max=1.0)
    return env.just_hit[:, side].float() * quality * _anti_farm_hit_scale(env, side) * _event_scale(env)


def agent_hit_height_bonus(
    env: ManagerBasedRLEnv,
    side: int,
    min_height: float = 1.0,
    max_height: float = 2.2,
) -> torch.Tensor:
    """Extra reward for meeting the shuttle high instead of at the floor.

    A shuttle contacted at 0.3 m cannot clear a 1.55 m net; paying for contact
    height pushes the policy to raise the racket and swing overhead.
    """
    if not bool(env.cfg.shuttle_active):
        return torch.zeros(env.num_envs, device=env.device)
    height = env._shuttle.data.root_pos_w[:, 2] - env.scene.env_origins[:, 2]
    quality = ((height - min_height) / max(max_height - min_height, 1e-6)).clamp(min=0.0, max=1.0)
    reward = env.just_hit[:, side].float() * quality * _anti_farm_hit_scale(env, side) * _event_scale(env)
    mask = _not_serve(env)
    if mask is not None:
        reward = reward * mask
    task = _back_task(env)
    return reward if task is None else reward * task


def agent_swing_diagonal(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    side: int,
    angle_deg: float = 50.0,
    v_target: float = 5.0,
) -> torch.Tensor:
    """One-shot reward for a forward-and-upward swing at contact.

    Rewarding only +x (swing) or only +z (lift) leaves a flat swing as the
    cheap optimum.  This projects the sweet-spot velocity on the diagonal the
    shuttle actually needs to clear the net from mid-court.
    """
    if not bool(env.cfg.shuttle_active):
        return torch.zeros(env.num_envs, device=env.device)
    robot: Articulation = env.scene[asset_cfg.name]
    index = env._sweet_spot_ids[side]
    velocity = robot.data.body_lin_vel_w[:, index]
    theta = math.radians(angle_deg)
    sign = 1.0 if side == 0 else -1.0
    speed = sign * velocity[:, 0] * math.cos(theta) + velocity[:, 2] * math.sin(theta)
    quality = (speed / max(v_target, 1e-6)).clamp(min=0.0, max=1.0)
    return env.just_hit[:, side].float() * quality * _anti_farm_hit_scale(env, side) * _event_scale(env)


def agent_racket_raise(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    side: int,
    v_target: float = 2.0,
    radius: float = 1.5,
    min_ball_height: float = 1.2,
) -> torch.Tensor:
    """Dense reward for lifting the racket while a high shuttle approaches.

    Contact-only "upward swing" rewards are zero-gradient while the policy
    still chops downward.  This term pays every step the racket moves up with
    the shuttle nearby, so the upward motion can be discovered before contact.
    """
    if not bool(env.cfg.shuttle_active):
        return torch.zeros(env.num_envs, device=env.device)
    robot: Articulation = env.scene[asset_cfg.name]
    index = env._sweet_spot_ids[side]
    sweet_pos = robot.data.body_pos_w[:, index] - env.scene.env_origins
    sweet_vel = robot.data.body_lin_vel_w[:, index]
    ball = env._shuttle.data.root_pos_w - env.scene.env_origins
    horizontal = torch.linalg.norm(ball[:, :2] - sweet_pos[:, :2], dim=-1)
    tracking = (
        (env.agent_state[:, side] == env.READY)
        & env.approach_reward_pending[:, side]
        & (ball[:, 2] >= min_ball_height)
        & (horizontal <= radius)
    )
    quality = (sweet_vel[:, 2] / max(v_target, 1e-6)).clamp(min=0.0, max=1.0)
    reward = torch.where(tracking, quality, torch.zeros_like(quality))
    # Serve episodes have their own racket-height shaping; paying the upward
    # velocity here as well would let a serve farm a jiggle-up bonus.
    mask = _not_serve(env)
    if mask is not None:
        reward = reward * mask
    task = _back_task(env)
    return reward if task is None else reward * task


def agent_hit_net_clearance(
    env: ManagerBasedRLEnv,
    side: int,
    net_height: float = 1.55,
    target_height: float = 1.9,
    reward_floor: float = 0.5,
) -> torch.Tensor:
    """One-shot reward for a shot whose trajectory clears the net.

    ``return_net`` only fires after the shuttle has actually crossed, which is
    too sparse to shape the swing.  Right after contact the post-impact
    velocity predicts the shuttle's height at the net plane; paying for that
    predicted height gives an immediate gradient toward lifting the shot.
    ``target_height`` sits above the net so drag losses do not turn a
    rewardable shot into a net fault.
    """
    if not bool(env.cfg.shuttle_active):
        return torch.zeros(env.num_envs, device=env.device)
    sign = 1.0 if side == 0 else -1.0
    local = env._shuttle.data.root_pos_w - env.scene.env_origins
    velocity = env._shuttle.data.root_lin_vel_w
    distance = (-sign * local[:, 0]).clamp(min=0.0)
    v_out = (sign * velocity[:, 0]).clamp(min=1.0)
    time_to_net = (distance / v_out).clamp(max=2.0)
    z_net = local[:, 2] + velocity[:, 2] * time_to_net - 4.905 * time_to_net * time_to_net
    # Ramp from below the net so a shot that merely stops falling still gets a
    # gradient; full score once the predicted height is above the net.
    quality = ((z_net - reward_floor) / max(target_height - reward_floor, 1e-6)).clamp(min=0.0, max=1.0)
    return env.just_hit[:, side].float() * quality * _anti_farm_hit_scale(env, side) * _event_scale(env)


def agent_hit_lift(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    side: int,
    v_target: float = 3.0,
) -> torch.Tensor:
    """One-shot reward for a racket that is swinging upward at contact.

    The shuttle arrives falling (vz < 0), so the ball's own vertical velocity
    is a zero-gradient signal until the swing already lifts it.  The sweet
    spot's upward velocity is the action the policy can change immediately.
    """
    if not bool(env.cfg.shuttle_active):
        return torch.zeros(env.num_envs, device=env.device)
    robot: Articulation = env.scene[asset_cfg.name]
    index = env._sweet_spot_ids[side]
    vz = robot.data.body_lin_vel_w[:, index, 2]
    # The policy currently meets the falling shuttle with a downward chop
    # (sweet-spot vz ~ -2 m/s at contact).  Baseline at -4 m/s so any reduction
    # of that downward motion scores, instead of a zero-gradient clamp.
    quality = ((vz + 4.0) / 6.0).clamp(min=0.0, max=1.0)
    return env.just_hit[:, side].float() * quality * _anti_farm_hit_scale(env, side) * _event_scale(env)


def agent_return_reward(env: ManagerBasedRLEnv, side: int) -> torch.Tensor:
    """One-shot reward when this player's shot crosses the net into the opponent half.

    Phase 1.5 (``footwork_return_gate``): the return is discounted when the
    receiver was late to the interception point or still far from it at the
    1.6 m crossing.  Additive footwork bonuses were too small to compete with
    this 25-point term (the measured bonus income is 2-6 per opportunity), so
    the body-position quality also prices the return itself.  The floor is
    0.60, i.e. an arm-only late return still earns 60%, which keeps the
    receiving skill alive while making an early, well-positioned return worth
    ~1.7x as much.
    """
    event = env.return_success_event[:, side].float()
    if bool(getattr(env.cfg, "footwork_return_gate", False)):
        gap = env.intercept_distance
        lead = env.intercept_lead
        gap_quality = ((1.10 - gap) / 0.50).clamp(min=0.0, max=1.0)
        lead_quality = (lead / 0.20).clamp(min=0.0, max=1.0)
        event = event * (0.60 + 0.20 * gap_quality + 0.20 * lead_quality)
    return event * _anti_farm_hit_scale(env, side) * _event_scale(env)


def agent_landing_reward(
    env: ManagerBasedRLEnv, side: int, deep_x: float = 4.0, wide_y: float = 1.5
) -> torch.Tensor:
    """Reward a winning landing, with bonuses for depth and width."""
    sign = 1.0 if side == 0 else -1.0
    # `hit_count` excludes the virtual ball-machine launcher, which never
    # touches the shuttle but can still be credited with the landing by the
    # rules.
    event = env.landing_event & env.rally_just_resolved & (env.rally_winner == side) & (env.hit_count[:, side] > 0)
    depth = (sign * env.landing_local[:, 0] > deep_x).float()
    width = (env.landing_local[:, 1].abs() > wide_y).float()
    return event.float() * (1.0 + depth + 0.5 * width) * _event_scale(env)


def agent_coop_depth_reward(env: ManagerBasedRLEnv, side: int, deep_x: float = 4.0) -> torch.Tensor:
    """Depth proxy used in cooperative rallies where the shuttle never lands."""
    return (
        (env.coop_depth_event[:, side] & (env.coop_depth_x[:, side] > deep_x) & (env.hit_count[:, side] > 0)).float()
        * _event_scale(env)
    )


def agent_serve_fault_penalty(env: ManagerBasedRLEnv, side: int) -> torch.Tensor:
    """Penalty for any opening that does not legally cross the net.

    The original term only punished an *untouched* drop.  That left a hole the
    2026-11-01 serve policy exploited: touching the drop (a 0.67 m block) and
    landing it on its own side cost nothing, so blocking cancelled the miss
    penalty for free (hit 55%, serve success 0, falls 22%).  A serve that is
    hit but never crosses is the same failed serve, so ``serve_pending`` still
    being set at resolution now counts as a fault too.
    """
    serve = getattr(env, "serve_active", torch.zeros_like(env.serve_height_fault))
    pending = getattr(env, "serve_pending", torch.zeros_like(env.serve_height_fault))
    miss = serve & pending & (env.hit_count[:, side] == 0)
    hit_without_cross = serve & pending & (env.hit_count[:, side] > 0)
    fault = (
        env.serve_height_fault | miss | hit_without_cross
    ) & env.rally_just_resolved & (env.rally_loser == side)
    return fault.float() * _event_scale(env)


def agent_serve_height_penalty(
    env: ManagerBasedRLEnv,
    side: int,
    max_height: float = 1.15,
) -> torch.Tensor:
    """Large one-shot penalty when the serve contact is above the rule limit.

    The assignment caps the opening contact at 1.15 m.  ``serve_fault`` only
    charged -15 (shared with a plain miss), which was not enough to stop the
    2026-11-01 policy from meeting the drop at 1.23 m after the lateral gates
    made the racket actually reach the ball.  This term pays a dedicated
    weight (e.g. -60) on the contact frame when the shuttle is above 1.15 m.
    """
    if not bool(env.cfg.shuttle_active):
        return torch.zeros(env.num_envs, device=env.device)
    height = env._shuttle.data.root_pos_w[:, 2] - env.scene.env_origins[:, 2]
    serve = getattr(env, "serve_active", torch.zeros_like(env.serve_height_fault))
    rule_fault = getattr(env, "serve_height_fault", torch.zeros_like(env.serve_height_fault))
    over = env.just_hit[:, side] & serve & (env.serve_server == side) & (
        rule_fault | (height > max_height)
    )
    return over.float() * _event_scale(env)


def agent_serve_racket_speed(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    side: int,
    v_target: float = 4.0,
) -> torch.Tensor:
    """One-shot reward for the racket's sweet-spot *linear speed* at contact.

    ``serve_contact_power`` already pays a speed proxy but gates it on contact
    height and face alignment; the 2026-11-06 runs ended in a 95%-hit block
    with ``swing`` 0.58 and a 2.8 m shuttle travel.  This term is the raw
    quantity the user asked for: at the serve contact frame, pay
    ``|v_sweet| / v_target`` (clamped).  Direction is handled by
    ``serve_ball_velocity``; here the only way to score is to move the racket
    fast through the shuttle.
    """
    if not bool(env.cfg.shuttle_active):
        return torch.zeros(env.num_envs, device=env.device)
    robot: Articulation = env.scene[asset_cfg.name]
    index = env._sweet_spot_ids[side]
    speed = torch.linalg.norm(robot.data.body_lin_vel_w[:, index], dim=-1)
    quality = (speed / max(v_target, 1e-6)).clamp(min=0.0, max=1.0)
    serve = getattr(env, "serve_active", torch.zeros_like(env.rally_resolved)) & (
        getattr(env, "serve_server", torch.full_like(env.rally_resolved.long(), -1)) == side
    )
    hit = env.just_hit[:, side] & serve
    return torch.where(hit, quality, torch.zeros_like(quality))


def agent_serve_contact_center(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    side: int,
    sigma: float = 0.12,
) -> torch.Tensor:
    """One-shot reward for meeting the shuttle at the racket's sweet spot.

    The collision box is 14 cm wide and the serve contact is 8-9 cm from its
    centre, so the shuttle lands on the 1 cm thin edge and loses almost all of
    its energy (landing_forward stayed at 0.76 m even with a 600-weight ball
    speed reward).  This term pays only when the contact is within ~5 cm (a
    Gaussian), so the shuttle hits the broad face and the fall energy turns
    into outgoing speed.
    """
    if not bool(env.cfg.shuttle_active):
        return torch.zeros(env.num_envs, device=env.device)
    robot: Articulation = env.scene[asset_cfg.name]
    index = env._sweet_spot_ids[side]
    sweet = robot.data.body_pos_w[:, index] - env.scene.env_origins
    ball = env._shuttle.data.root_pos_w - env.scene.env_origins
    live = torch.linalg.norm(ball - sweet, dim=-1)
    latched = env.approach_event_distance[:, side]
    distance = torch.where(latched > 0.0, latched, live)
    # Linear kernel: at a 9 cm offset the Gaussian was already 0.05 (no
    # gradient), while this still pays 1 - 0.09/0.12 = 0.25.
    center = (1.0 - distance / max(sigma, 1e-6)).clamp(min=0.0, max=1.0)
    serve = getattr(env, "serve_active", torch.zeros_like(env.rally_resolved)) & (
        getattr(env, "serve_server", torch.full_like(env.rally_resolved.long(), -1)) == side
    )
    hit = env.just_hit[:, side] & serve
    return torch.where(hit, center, torch.zeros_like(center))


def agent_serve_ball_velocity(
    env: ManagerBasedRLEnv,
    side: int,
    v_target: float = 6.0,
    up: float = 0.6,
    window: int = 10,
) -> torch.Tensor:
    """Dense reward on the outgoing *shuttle* velocity after the serve contact.

    Every previous serve term shaped the racket (position, face, speed).  The
    landing data (2026-11-06) showed why that is not enough: the racket reached
    the shuttle at 1.04 m with an 8 cm error, but its up-facing side pointed
    backward, so the shuttle left backward/sideways and landed on the server's
    own half.  This term is the outcome itself: for ``window`` control steps
    after the serve hit, pay the alignment of the shuttle velocity with the
    forward (+x for server 0) and upward direction, scaled by the speed.  A
    backward or sideways deflection scores zero, so the policy must find a
    contact that sends the shuttle toward the net regardless of which part of
    the racket it uses.
    """
    if not bool(env.cfg.shuttle_active):
        return torch.zeros(env.num_envs, device=env.device)
    serve = getattr(env, "serve_active", torch.zeros_like(env.rally_resolved)) & (
        getattr(env, "serve_server", torch.full_like(env.rally_resolved.long(), -1)) == side
    )
    hit = env.hit_count[:, side] > 0
    if env.cfg.planned_interception:
        hit &= env.hit_count[:, side] == 1
    since = env.episode_length_buf - env.outgoing_eval_step[:, side]
    active = (
        (~env.rally_resolved)
        & serve
        & hit
        & (env.last_hitter == side)
        & (since >= 0)
        & (since <= window)
    )
    velocity = env._shuttle.data.root_lin_vel_w
    sign = 1.0 if side == 0 else -1.0
    target = torch.zeros_like(velocity)
    target[:, 0] = sign
    target[:, 2] = up
    target = target / torch.linalg.norm(target, dim=-1, keepdim=True).clamp(min=1e-6)
    speed = torch.linalg.norm(velocity, dim=-1)
    align = (velocity * target).sum(dim=-1) / speed.clamp(min=1e-6)
    # Signed: a backward/sideways deflection is actively costly, not merely
    # unrewarded.  The positive-only version was ignored (the policy kept its
    # 90% backward block); the negative side makes that behaviour expensive.
    quality = align * (speed / v_target).clamp(min=0.0, max=1.0)
    return torch.where(active, quality, torch.zeros_like(quality))


def agent_serve_contact_swing(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    side: int,
    v_target: float = 6.0,
    angle_deg: float = 45.0,
) -> torch.Tensor:
    """Dense guidance: racket forward-up speed ON the opening contact frame.

    The block attractor persists because per-step swing shaping pays racket
    motion while the ball is high, but nothing rewards moving the racket AT the
    contact frame -- the policy waves early then holds static when the ball
    arrives (ball_velocity ~0 through 3200 iterations).  This pays the
    sweet-spot velocity projected on the serve diagonal on the exact frame of
    the opening hit, every serve contact, so swinging THROUGH the ball is
    directly reinforced.  Gated to the server's first hit (once per rally,
    anti-farm safe).
    """
    if not bool(env.cfg.shuttle_active):
        return torch.zeros(env.num_envs, device=env.device)
    robot: Articulation = env.scene[asset_cfg.name]
    index = env._sweet_spot_ids[side]
    velocity = robot.data.body_lin_vel_w[:, index]
    theta = math.radians(angle_deg)
    sign = 1.0 if side == 0 else -1.0
    speed = sign * velocity[:, 0] * math.cos(theta) + velocity[:, 2] * math.sin(theta)
    quality = (speed / max(v_target, 1e-6)).clamp(min=0.0, max=1.0)
    serve = getattr(env, "serve_active", torch.zeros_like(env.rally_resolved)) & (
        getattr(env, "serve_server", torch.full_like(env.rally_resolved.long(), -1)) == side
    )
    opening = env.just_hit[:, side] & serve & (env.hit_count[:, side] <= 1)
    return torch.where(opening, quality, torch.zeros_like(quality))


def agent_serve_level(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    side: int,
    sigma: float = 0.25,
    min_height: float = 0.90,
    max_height: float = 1.15,
) -> torch.Tensor:
    """Dense vertical alignment of the racket with the falling shuttle.

    Diag probe 2026-11-22: the policy swings ~0.15 s early -- the sweet spot
    peaks at 1.36 m while the ball is at 1.7 m, then meets the ball at 0.73 m
    on the descent.  This kernel pays exp(-((ball_z - sweet_z)/sigma)^2) while
    the serve is pending so the racket waits at the ball's height and the
    intercept happens at a useful altitude.
    """
    if not bool(env.cfg.shuttle_active):
        return torch.zeros(env.num_envs, device=env.device)
    robot: Articulation = env.scene[asset_cfg.name]
    index = env._sweet_spot_ids[side]
    sweet = robot.data.body_pos_w[:, index] - env.scene.env_origins
    ball = env._shuttle.data.root_pos_w - env.scene.env_origins
    serve = getattr(env, "serve_active", torch.zeros_like(env.rally_resolved)) & getattr(
        env, "serve_pending", torch.zeros_like(env.rally_resolved)
    ) & (getattr(env, "serve_server", torch.full_like(env.rally_resolved.long(), -1)) == side)
    q = torch.exp(-(((ball[:, 2] - sweet[:, 2]) / max(sigma, 1e-6)) ** 2))
    # Only in the useful band: without it the policy met the ball at 0.68 m
    # (the lossless-height match), which cannot clear the net easily.
    band = (ball[:, 2] >= min_height) & (ball[:, 2] <= max_height)
    return torch.where(serve & band, q, torch.zeros_like(q))


def agent_serve_windup(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    side: int,
    v_target: float = 4.0,
    angle_deg: float = 50.0,
    radius: float = 0.45,
    min_height: float = 1.15,
    max_height: float = 1.95,
) -> torch.Tensor:
    """Dense wind-up reward *before* the serve contact window.

    ``serve_swing`` only pays while the shuttle is in the 0.75-1.15 m legal
    window, i.e. the last ~0.1 s.  That is too late to accelerate a 0.5 m arm
    from rest, so PPO settles for a static block.  This term pays the same
    forward/up racket speed while the shuttle is still 1.15-1.95 m high, so a
    longer swing can start ~0.2 s early and arrive at the contact with speed.
    The ball is still above the racket, so this cannot be farmed by blocking.
    """
    if not bool(env.cfg.shuttle_active):
        return torch.zeros(env.num_envs, device=env.device)
    robot: Articulation = env.scene[asset_cfg.name]
    index = env._sweet_spot_ids[side]
    sweet = robot.data.body_pos_w[:, index] - env.scene.env_origins
    velocity = robot.data.body_lin_vel_w[:, index]
    ball = env._shuttle.data.root_pos_w - env.scene.env_origins
    horizontal = torch.linalg.norm(ball[:, :2] - sweet[:, :2], dim=-1)
    theta = math.radians(angle_deg)
    sign = 1.0 if side == 0 else -1.0
    speed = sign * velocity[:, 0] * math.cos(theta) + velocity[:, 2] * math.sin(theta)
    quality = (speed / max(v_target, 1e-6)).clamp(min=0.0, max=1.0)
    serve = getattr(env, "serve_active", torch.zeros_like(env.rally_resolved)) & getattr(
        env, "serve_pending", torch.zeros_like(env.rally_resolved)
    )
    active = (
        (~env.rally_resolved)
        & serve
        & (env.serve_server == side)
        & (env.last_hitter < 0)
        & (ball[:, 2] >= min_height)
        & (ball[:, 2] <= max_height)
        & (horizontal <= radius)
    )
    return torch.where(active, quality, torch.zeros_like(quality))


def agent_serve_contact_power(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    side: int,
    min_height: float = 0.65,
    max_height: float = 1.15,
    v_target: float = 4.0,
    angle_deg: float = 45.0,
) -> torch.Tensor:
    """High contact reward gated by the racket's 45 degree swing speed.

    ``serve_contact_high`` alone paid 100 for a *static* block at 0.86 m (the
    2026-11-06 15:57 checkpoint: 56% hits, serve_swing 0.04, outgoing ~2 m/s),
    which is exactly the local optimum that keeps success at zero.  This term
    pays the high contact multiplied by the sweet-spot speed along the serve
    diagonal, so a parked racket earns nothing and the policy must actually
    accelerate through the shuttle.
    """
    if not bool(env.cfg.shuttle_active):
        return torch.zeros(env.num_envs, device=env.device)
    robot: Articulation = env.scene[asset_cfg.name]
    index = env._sweet_spot_ids[side]
    velocity = robot.data.body_lin_vel_w[:, index]
    quat = robot.data.body_quat_w[:, index]
    local_x = torch.zeros_like(velocity)
    local_x[:, 0] = 1.0
    normal = quat_apply(quat, local_x)
    normal = normal * torch.where(normal[:, 2] < 0.0, -1.0, 1.0).unsqueeze(-1)
    height = env._shuttle.data.root_pos_w[:, 2] - env.scene.env_origins[:, 2]
    theta = math.radians(angle_deg)
    sign = 1.0 if side == 0 else -1.0
    speed = sign * velocity[:, 0] * math.cos(theta) + velocity[:, 2] * math.sin(theta)
    quality = (speed / max(v_target, 1e-6)).clamp(min=0.0, max=1.0)
    # A fast swing with a sideways face sends the shuttle sideways, which is
    # just as useless as a block.  Pay the swing only in proportion to the
    # up-facing normal pointing forward/up (the collision box is thin along
    # local x, so local x is the face normal).
    target = torch.zeros_like(normal)
    target[:, 0] = 1.0
    target[:, 2] = 0.6
    target = target / torch.linalg.norm(target, dim=-1, keepdim=True)
    align = (normal * target).sum(dim=-1).clamp(min=0.0, max=1.0)
    quality = quality * (0.25 + 0.75 * align)
    serve = getattr(env, "serve_active", torch.zeros_like(env.serve_height_fault))
    good = (
        env.just_hit[:, side]
        & serve
        & (env.serve_server == side)
        & (height >= min_height)
        & (height <= max_height)
    )
    return good.float() * quality * _event_scale(env)


def agent_serve_contact_high(
    env: ManagerBasedRLEnv,
    side: int,
    min_height: float = 0.65,
    max_height: float = 1.15,
) -> torch.Tensor:
    """One-shot contact reward paid only in the useful serve height band.

    The generic ``contact`` term paid 50 for a 0.35 m block, which the first
    serve_block smoke learned (92% hits, 0.35 m, zero success).  The rule only
    caps the height at 1.15 m, but a contact below ~0.65 m cannot clear the
    net.  Gate the contact reward instead of paying it at any height.
    """
    if not bool(env.cfg.shuttle_active):
        return torch.zeros(env.num_envs, device=env.device)
    height = env._shuttle.data.root_pos_w[:, 2] - env.scene.env_origins[:, 2]
    serve = getattr(env, "serve_active", torch.zeros_like(env.serve_height_fault))
    good = (
        env.just_hit[:, side]
        & serve
        & (env.serve_server == side)
        & (height >= min_height)
        & (height <= max_height)
    )
    return good.float() * _event_scale(env)


def agent_serve_floor_penalty(
    env: ManagerBasedRLEnv,
    side: int,
    min_height: float = 0.70,
) -> torch.Tensor:
    """One-shot penalty for a serve contact that is legal but too low to cross.

    The rule only caps contact at 1.15 m, but a block at 0.3-0.4 m (the first
    serve_block smoke found an 83% hit rate at 0.35 m) leaves the shuttle on
    the floor and never crosses the net.  The +contact reward alone pays that
    local optimum, so this term makes a low contact a net loss.
    """
    if not bool(env.cfg.shuttle_active):
        return torch.zeros(env.num_envs, device=env.device)
    height = env._shuttle.data.root_pos_w[:, 2] - env.scene.env_origins[:, 2]
    serve = getattr(env, "serve_active", torch.zeros_like(env.serve_height_fault))
    low = env.just_hit[:, side] & serve & (env.serve_server == side) & (height < min_height)
    return low.float() * _event_scale(env)


def agent_serve_high_racket(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    side: int,
    target: float = 1.02,
    sigma: float = 0.16,
    radius: float = 0.55,
    ball_min: float = 1.20,
) -> torch.Tensor:
    """Dense reward for keeping the racket at the legal serve height.

    The 2.20 m drop gives ~0.46 s of flight.  The block pose starts at ~1.1 m,
    but PD sag plus the contact reward pulled the racket to 0.35 m in the
    first smoke.  While the shuttle is still high, pay a Gaussian around the
    ideal contact height so the policy waits with the racket up instead of
    dropping it to the floor.
    """
    if not bool(env.cfg.shuttle_active):
        return torch.zeros(env.num_envs, device=env.device)
    robot: Articulation = env.scene[asset_cfg.name]
    index = env._sweet_spot_ids[side]
    sweet = robot.data.body_pos_w[:, index] - env.scene.env_origins
    ball = env._shuttle.data.root_pos_w - env.scene.env_origins
    horizontal = torch.linalg.norm(ball[:, :2] - sweet[:, :2], dim=-1)
    serve = getattr(env, "serve_active", torch.zeros_like(env.rally_resolved)) & getattr(
        env, "serve_pending", torch.zeros_like(env.rally_resolved)
    )
    active = (
        (~env.rally_resolved)
        & serve
        & (env.serve_server == side)
        & (env.last_hitter < 0)
        & (ball[:, 2] > ball_min)
        & (horizontal <= radius)
    )
    gauss = torch.exp(-((sweet[:, 2] - target) / sigma) ** 2)
    return torch.where(active, gauss, torch.zeros_like(gauss))


def agent_serve_success(env: ManagerBasedRLEnv, side: int) -> torch.Tensor:
    """One-shot reward for a legal opening hit that crosses the net.

    The assignment's serve rule is: the shuttle is dropped above the server's
    half, the robot hits it, and the contact height must be at most 1.15 m.
    The environment latches the event when the first legal serve crosses the
    net plane; netting/out or letting the drop land is not a success.
    """
    if not bool(getattr(env.cfg, "shuttle_active", False)):
        return torch.zeros(env.num_envs, device=env.device)
    return env.serve_success_event[:, side].float() * _event_scale(env)


def agent_double_hit_penalty(env: ManagerBasedRLEnv, side: int) -> torch.Tensor:
    """Penalty for touching the shuttle out of turn."""
    fault = env.double_hit_fault & env.rally_just_resolved & (env.rally_loser == side)
    return fault.float() * _event_scale(env)


def agent_shot_fault_penalty(env: ManagerBasedRLEnv, side: int) -> torch.Tensor:
    """Penalty for a shot into the net or out of bounds."""
    fault = (env.net_fault | env.out_fault) & env.rally_just_resolved & (env.rally_loser == side)
    return fault.float() * _event_scale(env)


def agent_win_loss(env: ManagerBasedRLEnv, side: int) -> torch.Tensor:
    """Terminal rally outcome."""
    won = env.rally_just_resolved & (env.rally_winner == side)
    lost = env.rally_just_resolved & (env.rally_winner == 1 - side)
    return (won.float() - lost.float()) * _event_scale(env)


def agent_fall_penalty(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    minimum_height: float = 0.4,
    max_tilt_deg: float = 60.0,
) -> torch.Tensor:
    """Per-step penalty while the robot is on the ground or badly tilted."""
    robot: Articulation = env.scene[asset_cfg.name]
    height = robot.data.root_pos_w[:, 2] - env.scene.env_origins[:, 2]
    roll, pitch, _ = euler_xyz_from_quat(robot.data.root_quat_w)
    tilt = torch.maximum(roll.abs(), pitch.abs())
    limit = torch.deg2rad(torch.tensor(max_tilt_deg, device=tilt.device, dtype=tilt.dtype))
    return ((height < minimum_height) | (tilt > limit)).float()


def agent_coop_miss_penalty(env: ManagerBasedRLEnv, side: int) -> torch.Tensor:
    """Penalty when the cooperative rally has to be kept alive by the virtual opponent."""
    return env.coop_miss_event[:, side].float() * _event_scale(env)


def agent_landing_potential(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    side: int,
    gamma: float = 0.995,
    max_distance: float = 8.0,
    stop_after_first_hit: bool = False,
) -> torch.Tensor:
    """Pay for moving toward the predicted landing spot.

    The target does not drift on its own (unlike the shuttle's current
    position), so standing still earns zero.  ``r = weight * (gamma * phi' - phi)``
    with ``phi = -distance`` keeps the optimum unchanged.
    """
    robot: Articulation = env.scene[asset_cfg.name]
    root = robot.data.root_pos_w - env.scene.env_origins
    # `_landing_target` is frozen at reset, so the target cannot drift and earn
    # shaping on its own (an online prediction does exactly that).
    distance = torch.linalg.norm(root[:, :2] - env._intercept_target, dim=-1)
    # Only the receiving player, and only progress made while standing: a dive
    # towards the target would otherwise be rewarded more than walking.
    active = (~env.rally_resolved) & (root[:, 2] > 0.45) & (_receiver_mask(env, side))
    if stop_after_first_hit:
        active = active & (env.hit_count[:, side] == 0)
    phi = -torch.clamp(distance, max=max_distance)
    previous = env._landing_phi[:, side]
    was_active = env._landing_active[:, side]
    reward = torch.where(active & was_active, gamma * phi - previous, torch.zeros_like(distance))
    env._landing_phi[:, side] = torch.where(active, phi, torch.zeros_like(phi))
    env._landing_active[:, side] = active
    reward = reward * _event_scale(env)
    mask = _not_serve(env)
    return reward if mask is None else reward * mask


def agent_arrival_reward(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    side: int,
    radius: float = 0.9,
) -> torch.Tensor:
    """Bonus for being at the landing spot when the shuttle touches the floor."""
    robot: Articulation = env.scene[asset_cfg.name]
    root_local = robot.data.root_pos_w - env.scene.env_origins
    roll, pitch, _ = euler_xyz_from_quat(robot.data.root_quat_w)
    upright = (root_local[:, 2] > 0.5) & (roll.abs() < 0.8) & (pitch.abs() < 0.8)
    distance = torch.linalg.norm(root_local[:, :2] - env.landing_local[:, :2], dim=-1)
    arrived = env.landing_event & (distance <= radius) & upright & (_receiver_mask(env, side))
    reward = arrived.float() * _event_scale(env)
    mask = _not_serve(env)
    return reward if mask is None else reward * mask


def agent_move_to_target(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    side: int,
    v_max: float = 1.2,
    stop_after_first_hit: bool = False,
) -> torch.Tensor:
    """Reward root velocity directed at the frozen landing spot.

    A per-step, action-dependent signal: every step in the right direction
    scores, so walking is discovered without having to complete the approach.
    Only counted while upright, which keeps "fall forward" from paying.
    """
    robot: Articulation = env.scene[asset_cfg.name]
    root = robot.data.root_pos_w - env.scene.env_origins
    to_target = env._intercept_target - root[:, :2]
    distance = torch.linalg.norm(to_target, dim=-1, keepdim=True)
    direction = to_target / distance.clamp(min=1e-6)
    speed = (robot.data.root_lin_vel_w[:, :2] * direction).sum(dim=-1)
    speed = speed.clamp(min=0.0, max=v_max)
    roll, pitch, _ = euler_xyz_from_quat(robot.data.root_quat_w)
    upright = (root[:, 2] > 0.45) & (roll.abs() < 0.8) & (pitch.abs() < 0.8)
    active = (
        (~env.rally_resolved)
        & upright
        & (_receiver_mask(env, side))
        & (distance.squeeze(-1) > 0.25)
    )
    if stop_after_first_hit:
        active = active & (env.hit_count[:, side] == 0)
    reward = torch.where(active, speed / max(v_max, 1e-6), torch.zeros_like(speed))
    mask = _not_serve(env)
    return reward if mask is None else reward * mask


def agent_sprint_to_target(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    side: int,
    v_max: float = 1.3,
    threshold: float = 0.5,
    stop_after_first_hit: bool = False,
) -> torch.Tensor:
    """Pay only for the speed *above* the current walking gait.

    ``agent_move_to_target`` is linear in speed and a 0.6 m/s walker already
    collects half its score, which lets the policy settle into a slow gait.
    This term keeps paying from ``threshold`` to ``v_max`` so approaching
    faster is strictly better than walking.
    """
    robot: Articulation = env.scene[asset_cfg.name]
    root = robot.data.root_pos_w - env.scene.env_origins
    to_target = env._intercept_target - root[:, :2]
    distance = torch.linalg.norm(to_target, dim=-1, keepdim=True)
    direction = to_target / distance.clamp(min=1e-6)
    speed = (robot.data.root_lin_vel_w[:, :2] * direction).sum(dim=-1)
    span = max(v_max - threshold, 1e-6)
    excess = ((speed - threshold).clamp(min=0.0) / span).clamp(max=1.0)
    roll, pitch, _ = euler_xyz_from_quat(robot.data.root_quat_w)
    upright = (root[:, 2] > 0.45) & (roll.abs() < 0.8) & (pitch.abs() < 0.8)
    active = (
        (~env.rally_resolved)
        & upright
        & (_receiver_mask(env, side))
        & (distance.squeeze(-1) > 0.25)
    )
    if stop_after_first_hit:
        active = active & (env.hit_count[:, side] == 0)
    reward = torch.where(active, excess, torch.zeros_like(excess))
    mask = _not_serve(env)
    return reward if mask is None else reward * mask


def agent_run_speed(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    side: int,
    target_speed: float | None = None,
) -> torch.Tensor:
    """Dense reward for approaching the interception point at a target speed.

    ``agent_move_to_target`` is capped at 1.2 m/s and ``sprint`` at 1.3 m/s,
    which lets a 0.6 m/s walker collect most of the score and never asks for
    more.  This term reads ``cfg.run_speed_target`` (raised by the widen
    curriculum from 0.9 to 1.7 m/s) and pays the projected root speed up to
    that target.  It only runs while the receiver is on its way to the frozen
    interception point and has not hit yet, and it is masked on serve rows.
    """
    if not bool(getattr(env.cfg, "shuttle_active", False)):
        return torch.zeros(env.num_envs, device=env.device)
    robot: Articulation = env.scene[asset_cfg.name]
    target = float(
        env.cfg.run_speed_target if target_speed is None else target_speed
    )
    root = robot.data.root_pos_w - env.scene.env_origins
    to_target = env._intercept_target - root[:, :2]
    distance = torch.linalg.norm(to_target, dim=-1, keepdim=True)
    direction = to_target / distance.clamp(min=1e-6)
    speed = (robot.data.root_lin_vel_w[:, :2] * direction).sum(dim=-1)
    speed = speed.clamp(min=0.0)
    quality = (speed / max(target, 1e-6)).clamp(max=1.0)
    roll, pitch, _ = euler_xyz_from_quat(robot.data.root_quat_w)
    upright = (root[:, 2] > 0.45) & (roll.abs() < 0.8) & (pitch.abs() < 0.8)
    active = (
        (~env.rally_resolved)
        & upright
        & (_receiver_mask(env, side))
        & (distance.squeeze(-1) > 0.25)
    )
    if not _rally_targets(env):
        # Opening-only drill: a player that has already hit has nothing left to
        # run for, and paying it again rewards standing on the old target.
        active = active & (env.hit_count[:, side] == 0)
    reward = torch.where(active, quality, torch.zeros_like(quality))
    mask = _not_serve(env)
    return reward if mask is None else reward * mask


def agent_shot_pressure(
    env: ManagerBasedRLEnv,
    side: int,
    max_reach: float = 3.0,
) -> torch.Tensor:
    """Pay for hitting *away from* the opponent, on the contact frame.

    ``win_loss`` alone tells the policy that it lost, not what to do about it,
    and a per-return reward produces the cooperative "feed each other good
    balls" equilibrium measured on 2026-11-01 (55% of rallies ran to the 10 s
    timeout, landings ~0).  This term is the adversarial counterpart: at the
    moment of contact the refreshed interception point of the outgoing shuttle
    is compared with where the opponent actually stands, so a shot that makes
    the opponent cover ground scores and a shot straight at the opponent does
    not.  It is bounded and self-limiting -- pushing the target too far lands
    the shuttle out, which costs ``shot_fault`` plus the rally.
    """
    if not bool(getattr(env.cfg, "shuttle_active", False)):
        return torch.zeros(env.num_envs, device=env.device)
    opponent = env._robots[1 - side]
    opponent_xy = opponent.data.root_pos_w[:, :2] - env.scene.env_origins[:, :2]
    reach = torch.linalg.norm(env._intercept_target - opponent_xy, dim=-1)
    quality = (reach / max(max_reach, 1e-6)).clamp(min=0.0, max=1.0)
    return env.just_hit[:, side].float() * quality * _event_scale(env)


def _legal_feed_event(env: ManagerBasedRLEnv, side: int) -> torch.Tensor:
    """True when this receiver's return landed inside the opponent court."""
    landed_in = (
        env.landing_event
        & env.rally_just_resolved
        & (env.rally_winner == side)
        & (env.initial_hitter == side)
        & (env.hit_count[:, side] > 0)
    )
    serve = getattr(env, "serve_active", torch.zeros_like(env.landing_event))
    return landed_in & ~serve


def agent_legal_return(env: ManagerBasedRLEnv, side: int) -> torch.Tensor:
    """One-shot reward for a compliant return: crossed the net AND landed in."""
    return _legal_feed_event(env, side).float() * _event_scale(env)


def agent_wide_return_bonus(
    env: ManagerBasedRLEnv,
    side: int,
    max_reach: float = 2.5,
) -> torch.Tensor:
    """Extra reward when a legal return required covering distance.

    The landing itself is already rewarded; this term pays for *where* the
    receiver had to go.  Reach is the distance from the receiver's starting
    position to the frozen interception point, so it cannot be farmed by
    shuffling in place and it grows as the ball machine widens the box.
    """
    event = _legal_feed_event(env, side)
    start = env._episode_start_xy[:, side]
    reach = torch.linalg.norm(env._intercept_target - start, dim=-1)
    quality = (reach / max(max_reach, 1e-6)).clamp(min=0.0, max=1.0)
    return event.float() * quality * _event_scale(env)


def agent_serve_legal(env: ManagerBasedRLEnv, side: int) -> torch.Tensor:
    """One-shot reward for a serve that is legal *and* lands in the opponent court.

    ``agent_serve_success`` fires as soon as the serve crosses the net.  The
    rules also require the shuttle to land inside, so the widen ladder pays the
    full opening reward only on the landing frame.
    """
    if not bool(getattr(env.cfg, "shuttle_active", False)):
        return torch.zeros(env.num_envs, device=env.device)
    verified = getattr(env, "verified_serve_event", None)
    if verified is not None:
        return verified[:, side] * _event_scale(env)
    serve = getattr(env, "serve_active", torch.zeros_like(env.landing_event))
    server = getattr(env, "serve_server", torch.full_like(env.initial_hitter, -1))
    success = getattr(env, "serve_success", torch.zeros_like(serve))
    event = (
        env.landing_event
        & env.rally_just_resolved
        & serve
        & success
        & (server == side)
        & (env.rally_winner == side)
    )
    return event.float() * _event_scale(env)


def agent_serve_approach(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    side: int,
    contact_height: float = 0.82,
    gamma: float = 0.99,
) -> torch.Tensor:
    """Potential-based shaping of the racket sweet spot toward the serve point.

    Two earlier attempts failed for opposite reasons.  A 3D racket-to-*ball*
    potential pays for standing still, because the drop falls toward the
    racket (2026-11-01 serve smoke froze at 0.94 m with zero velocity).  A
    root-velocity reward toward the drop's x/y then pulls the root 0.8 m
    forward although the sweet spot already sits under the drop (root at
    -6.7 m, racket at -5.94 m, shuttle at -5.90 m), i.e. it walks *past* the
    shuttle.  This term instead tracks a fixed intercept point -- the frozen
    drop x/y plus the contact height -- with the end effector, so standing
    still earns exactly zero while a sidestep or a raised arm pays.

    ``r = gamma * phi' - phi`` with ``phi = -distance``; the first step after
    a reset only initialises the potential (returns zero) so a fresh episode
    is not charged the full initial distance.
    """
    robot: Articulation = env.scene[asset_cfg.name]
    device = robot.data.body_pos_w.device
    dtype = robot.data.body_pos_w.dtype
    num_envs = env.num_envs
    index = env._sweet_spot_ids[side]
    sweet = robot.data.body_pos_w[:, index] - env.scene.env_origins
    target = torch.cat(
        (
            env._landing_target.to(device=device, dtype=dtype),
            torch.full((num_envs, 1), contact_height, device=device, dtype=dtype),
        ),
        dim=-1,
    )
    phi = -torch.linalg.norm(sweet - target, dim=-1)
    previous = env._serve_phi[:, side]
    fresh = ~env._serve_phi_valid[:, side]
    delta = torch.where(fresh, torch.zeros_like(phi), gamma * phi - previous)
    env._serve_phi[:, side] = phi
    env._serve_phi_valid[:, side] = True

    serve = getattr(env, "serve_active", torch.zeros_like(env.rally_resolved)) & getattr(
        env, "serve_pending", torch.zeros_like(env.rally_resolved)
    )
    # Do not pay a falling/diving robot: the 2026-11-01 5600 checkpoint reached
    # 22% falls while chasing the raised-racket potential, and a dive moves the
    # sweet spot toward the target without learning a serve.
    root = robot.data.root_pos_w - env.scene.env_origins
    roll, pitch, _ = euler_xyz_from_quat(robot.data.root_quat_w)
    upright = (root[:, 2] > 0.45) & (roll.abs() < 0.8) & (pitch.abs() < 0.8)
    active = (
        (~env.rally_resolved)
        & serve
        & upright
        & (env.serve_server == side)
        & (env.last_hitter < 0)
    )
    # Dense height kernel: with only the potential, the policy raised the
    # racket 0.27 m and met the drop at 0.57 m, where the ball arrives first
    # and the potential stops paying.  Paying the *height itself* every step
    # makes an early raise (several steps high) worth more than a late lift.
    # Only pay the height once the sweet spot is also laterally under the
    # drop: without this gate the 2026-11-01 serve_b1 policy farmed the height
    # kernel by holding the racket at 1.06 m while standing 0.42 m off the
    # ball (hit rate fell to 0.3%).
    ball = env._shuttle.data.root_pos_w - env.scene.env_origins
    horizontal = torch.linalg.norm(ball[:, :2] - sweet[:, :2], dim=-1)
    # Tent centred on the contact height: a one-sided ramp saturated at 0.82
    # and let the policy raise the sweet spot to 1.24 m for full pay, where the
    # -60 rule penalty then made it prefer missing.  Above the target must be
    # worth less, not the same.
    #
    # The lateral gate used to be 0.12 m, which is narrower than the reset's own
    # lateral spread (|dy| up to 0.26 m at the aligned serve stance), so the rows
    # that most needed the hold signal scored exactly zero and the policy dropped
    # the arm within 50 ms of the reset.  0.30 m covers the whole reset spread.
    # The gain is capped below one ``serve_success`` so holding the racket under
    # the drop can never out-earn actually serving it.
    height_q = (1.0 - (sweet[:, 2] - contact_height).abs() / 0.30).clamp(0.0, 1.0)
    height_q = height_q * (horizontal <= 0.30).to(height_q.dtype)
    reward = delta * _event_scale(env) + 1.5 * height_q
    return torch.where(active, reward, torch.zeros_like(reward))


def agent_serve_swing(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    side: int,
    v_target: float = 5.0,
    radius: float = 0.35,
    min_height: float = 0.75,
    max_height: float = 1.15,
    angle_deg: float = 45.0,
) -> torch.Tensor:
    """Dense forward-and-up racket speed while the serve drop is within reach.

    One-shot outcome terms only pay on the contact frame; a block that happens
    to touch the shuttle gets the reward without ever accelerating the racket.
    This term pays the sweet-spot velocity projected on the 45 degree serve
    diagonal every step the drop is close and in the hitting window, so the
    swing has to be built *before* contact (same idea as ``raise_r`` for the
    upright lift).
    """
    if not bool(env.cfg.shuttle_active):
        return torch.zeros(env.num_envs, device=env.device)
    robot: Articulation = env.scene[asset_cfg.name]
    index = env._sweet_spot_ids[side]
    sweet = robot.data.body_pos_w[:, index] - env.scene.env_origins
    velocity = robot.data.body_lin_vel_w[:, index]
    ball = env._shuttle.data.root_pos_w - env.scene.env_origins
    # Lateral-only gate: the racket must actually be under the drop and the
    # shuttle in the legal contact window, otherwise a swing parked 0.4 m away
    # farms this term (the 2026-11-01 serve plateau).
    horizontal = torch.linalg.norm(ball[:, :2] - sweet[:, :2], dim=-1)
    serve = getattr(env, "serve_active", torch.zeros_like(env.rally_resolved)) & getattr(
        env, "serve_pending", torch.zeros_like(env.rally_resolved)
    )
    window = (
        (horizontal <= radius)
        & (ball[:, 2] >= min_height)
        & (ball[:, 2] <= max_height)
    )
    theta = math.radians(angle_deg)
    sign = 1.0 if side == 0 else -1.0
    speed = sign * velocity[:, 0] * math.cos(theta) + velocity[:, 2] * math.sin(theta)
    quality = (speed / max(v_target, 1e-6)).clamp(min=0.0, max=1.0)
    active = (
        (~env.rally_resolved)
        & serve
        & (env.serve_server == side)
        & (env.last_hitter < 0)
        & window
    )
    return torch.where(active, quality, torch.zeros_like(quality))


def agent_serve_face(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    side: int,
    radius: float = 1.4,
    tilt: float = 0.6,
) -> torch.Tensor:
    """Dense reward for the racket face pointing forward-and-up during the serve.

    The URDF collision box is ``0.01 x 0.14 x 0.2``: it is thin along the
    sweet-spot body's local **x**, so local x is the face normal (local z is
    the shaft).  The 2026-11-01 search used local z and therefore rewarded an
    edge-on racket; this version rewards local x.  A racket has two faces, so
    the sign is chosen to point the up-facing side forward/up: without that a
    backhand block that hits with the other face would score zero.
    """
    if not bool(env.cfg.shuttle_active):
        return torch.zeros(env.num_envs, device=env.device)
    robot: Articulation = env.scene[asset_cfg.name]
    index = env._sweet_spot_ids[side]
    sweet = robot.data.body_pos_w[:, index] - env.scene.env_origins
    quat = robot.data.body_quat_w[:, index]
    local_x = torch.zeros_like(sweet)
    local_x[:, 0] = 1.0
    normal = quat_apply(quat, local_x)
    # Pick the face whose normal points up (the shuttle is above the racket).
    side_sign = torch.where(normal[:, 2] < 0.0, -1.0, 1.0).unsqueeze(-1)
    normal = normal * side_sign
    ball = env._shuttle.data.root_pos_w - env.scene.env_origins
    distance = torch.linalg.norm(ball - sweet, dim=-1)
    target = torch.zeros_like(sweet)
    target[:, 0] = 1.0
    target[:, 2] = tilt
    target = target / torch.linalg.norm(target, dim=-1, keepdim=True)
    align = (normal * target).sum(dim=-1).clamp(min=0.0, max=1.0)
    serve = getattr(env, "serve_active", torch.zeros_like(env.rally_resolved)) & getattr(
        env, "serve_pending", torch.zeros_like(env.rally_resolved)
    )
    horizontal = torch.linalg.norm(ball[:, :2] - sweet[:, :2], dim=-1)
    active = (
        (~env.rally_resolved)
        & serve
        & (env.serve_server == side)
        & (env.last_hitter < 0)
        & (distance <= radius)
        & (horizontal <= 0.35)
    )
    return torch.where(active, align, torch.zeros_like(align))


def agent_forward_speed(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    side: int,
    target_speed: float = 0.6,
    std: float = 0.5,
) -> torch.Tensor:
    """Exponential velocity-tracking reward along the robot's own heading.

    Follows the standard locomotion formulation ``exp(-(v - v_cmd)^2 / std^2)``:
    standing still already scores ``exp(-(0.6/0.5)^2) ~ 0.24``, so the gradient
    never has to fight a flat region, and the peak is at the commanded speed.
    """
    robot: Articulation = env.scene[asset_cfg.name]
    forward_b = torch.tensor((1.0, 0.0, 0.0), device=robot.data.root_quat_w.device, dtype=robot.data.root_quat_w.dtype)
    forward_b = forward_b.expand(robot.data.root_quat_w.shape[0], 3)
    heading = quat_apply(robot.data.root_quat_w, forward_b)[:, :2]
    heading = heading / torch.linalg.norm(heading, dim=-1, keepdim=True).clamp(min=1e-6)
    speed = (robot.data.root_lin_vel_w[:, :2] * heading).sum(dim=-1)
    error = (speed - target_speed).square()
    return torch.exp(-error / max(std * std, 1e-6))


def agent_feet_air_time(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, threshold: float = 0.4) -> torch.Tensor:
    """Reward steps taken by the feet (biped variant).

    Same shape as ``isaaclab_tasks``' ``feet_air_time_positive_biped``: only the
    time spent in single stance counts, so shuffling on both feet earns nothing.
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    air_time = contact_sensor.data.current_air_time[:, sensor_cfg.body_ids]
    contact_time = contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids]
    in_contact = contact_time > 0.0
    in_mode_time = torch.where(in_contact, contact_time, air_time)
    single_stance = torch.sum(in_contact.int(), dim=1) == 1
    reward = torch.min(torch.where(single_stance.unsqueeze(-1), in_mode_time, 0.0), dim=1)[0]
    return torch.clamp(reward, max=threshold)


def agent_feet_slide(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
    """Penalize foot translation while the foot is in contact with the ground."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contacts = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :].norm(dim=-1).max(dim=1)[0] > 1.0
    asset: Articulation = env.scene[asset_cfg.name]
    body_vel = asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2]
    return torch.sum(body_vel.norm(dim=-1) * contacts, dim=1)


def agent_termination_penalty(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Penalize only the robot that fell, once per terminal event."""
    fell = robot_fell(env, asset_cfg)
    return (env.reset_terminated & fell).float() * _event_scale(env)


def agent_body_at_contact(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    side: int,
    full_distance: float = 0.65,
    zero_distance: float = 1.15,
) -> torch.Tensor:
    """Pay for contacting the shuttle with the body under it.

    The Phase-1 receive drill measured the failure mode directly: at L7 the
    body is ~1.1 m from the interception point when the shuttle crosses 1.6 m,
    yet the racket gets within 0.18 m.  The policy hits late and low with an
    arm lunge because every hitting reward is paid on contact regardless of
    where the body is.  This term prices the missing half metre: it is paid
    only on a real contact frame and uses the root-to-shuttle distance latched
    at the last pre-contact physics substep, so hovering or standing still
    cannot collect it.

    ``full_distance`` and ``zero_distance`` are calibrated from the fixed
    evaluation (root-to-shuttle distance at contact for successful returns);
    the defaults are a conservative mid-court starting point.
    """
    if not bool(env.cfg.shuttle_active):
        return torch.zeros(env.num_envs, device=env.device)
    distance = env.body_gap_at_hit[:, side]
    known = distance < 9.0
    span = max(float(zero_distance) - float(full_distance), 1e-6)
    quality = ((float(zero_distance) - distance) / span).clamp(min=0.0, max=1.0)
    eligible = env.just_hit[:, side] & known
    reward = torch.where(eligible, quality, torch.zeros_like(quality)) * _anti_farm_hit_scale(env, side) * _event_scale(env)
    mask = _not_serve(env)
    return reward if mask is None else reward * mask


def agent_early_arrival(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    side: int,
    min_lead: float = 0.05,
    full_lead: float = 0.25,
    radius: float = 0.9,
    min_travel: float = 0.4,
) -> torch.Tensor:
    """Pay for being at the interception point *before* the shuttle arrives.

    The existing ``intercept`` bonus is paid on the crossing frame and only
    asks for the body to be within a radius.  That lets the policy arrive on
    the last step and lunge.  This term also requires the receiver to have
    entered the radius early (``intercept_lead`` is measured from the first
    step inside ``radius``) and to have actually travelled to get there
    (``min_travel`` stops a spawn that already sits on the interception point
    from collecting the maximum for free -- the historical "standing still
    farms the potential" trap).
    """
    if not bool(env.cfg.shuttle_active):
        return torch.zeros(env.num_envs, device=env.device)
    robot: Articulation = env.scene[asset_cfg.name]
    root = robot.data.root_pos_w - env.scene.env_origins
    start = env._episode_start_xy[:, side]
    net_travel = torch.linalg.norm(root[:, :2] - start, dim=-1)
    lead = env.intercept_lead
    gap = env.intercept_distance
    lead_quality = ((lead - float(min_lead)) / max(float(full_lead) - float(min_lead), 1e-6)).clamp(
        min=0.0, max=1.0
    )
    gap_quality = (1.0 - gap / max(float(radius), 1e-6)).clamp(min=0.0, max=1.0)
    eligible = (
        env.intercept_event
        & _receiver_mask(env, side)
        & (net_travel >= float(min_travel))
    )
    quality = lead_quality * gap_quality
    reward = torch.where(eligible, quality, torch.zeros_like(quality)) * _event_scale(env)
    mask = _not_serve(env)
    return reward if mask is None else reward * mask


def agent_net_racket_track(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    side: int,
    gamma: float = 0.995,
    target_height: float = 1.0,
    height_weight: float = 0.5,
    max_distance: float = 2.5,
) -> torch.Tensor:
    """Potential shaping of the racket toward a low front-court shuttle.

    The F3 evaluation showed the body reaches the net (intercept gap 0.37 m)
    but the racket stays ~0.44 m from the shuttle, so the player never contacts
    a net shot.  The mid-court ``track`` potential only moves the root; this
    one pays the sweet spot for closing horizontally *and* for dropping to the
    ~1.0 m contact height a net shot requires.  It is a potential
    (``r = gamma*phi' - phi``), so hovering near the net earns nothing.

    Active only while the shuttle is on the receiver's own front court,
    descending below racket height, and before the first hit.
    """
    if not bool(env.cfg.shuttle_active):
        return torch.zeros(env.num_envs, device=env.device)
    robot: Articulation = env.scene[asset_cfg.name]
    index = env._sweet_spot_ids[side]
    sweet = robot.data.body_pos_w[:, index] - env.scene.env_origins
    ball = env._shuttle.data.root_pos_w - env.scene.env_origins
    velocity = env._shuttle.data.root_lin_vel_w
    sign = 1.0 if side == 0 else -1.0
    canonical_x = sign * ball[:, 0]
    front = (
        (canonical_x > -1.6)
        & (canonical_x < 0.0)
        & (ball[:, 2] < 1.6)
        & (ball[:, 2] > 0.4)
        & (velocity[:, 2] < 0.0)
    )
    horizontal = torch.linalg.norm(sweet[:, :2] - ball[:, :2], dim=-1)
    height_error = (sweet[:, 2] - float(target_height)).abs()
    distance = horizontal + float(height_weight) * height_error
    active = (
        (~env.rally_resolved)
        & (_receiver_mask(env, side))
        & (env.hit_count[:, side] == 0)
        & front
    )
    phi = -torch.clamp(distance, max=float(max_distance))
    previous = env._net_phi[:, side]
    was_active = env._net_phi_active[:, side]
    reward = torch.where(active & was_active, gamma * phi - previous, torch.zeros_like(phi))
    env._net_phi[:, side] = torch.where(active, phi, torch.zeros_like(phi))
    env._net_phi_active[:, side] = active
    reward = reward * _event_scale(env)
    mask = _not_serve(env)
    if mask is not None:
        reward = reward * mask
    task = _net_task(env)
    return reward if task is None else reward * task


def agent_net_low_contact(
    env: ManagerBasedRLEnv,
    side: int,
    target_height: float = 1.0,
    width: float = 0.25,
) -> torch.Tensor:
    """One-shot reward for contacting a net shot in the low window.

    The generic ``hit_height`` term rewards 1.0-2.2 m contact, which is correct
    for clears but wrong for a shuttle dying at the net.  This Gaussian window
    peaks at 1.0 m and falls to zero by 0.5/1.5 m, so the same policy can keep
    high contact for L and low contact for F3 without a second network.
    """
    if not bool(env.cfg.shuttle_active):
        return torch.zeros(env.num_envs, device=env.device)
    live_height = env._shuttle.data.root_pos_w[:, 2] - env.scene.env_origins[:, 2]
    latched = env.approach_event_height[:, side]
    height = torch.where(latched > 0.0, latched, live_height)
    quality = torch.exp(-((height - float(target_height)) / max(float(width), 1e-6)).square())
    reward = env.just_hit[:, side].float() * quality * _event_scale(env)
    task = _net_task(env)
    return reward if task is None else reward * task


def agent_net_soft_lift(
    env: ManagerBasedRLEnv,
    side: int,
    min_forward: float = 1.0,
    max_forward: float = 4.0,
    min_up: float = 1.0,
    max_up: float = 4.0,
) -> torch.Tensor:
    """One-shot reward for a soft, steeply upward outgoing shuttle.

    A net shot must be lifted over a 1.52 m net from a contact at ~1.0 m and
    only ~0.5 m from the net.  ``outgoing`` rewards +x speed and ``diag`` uses
    a 50 degree diagonal, both of which favour a flat block into the net.  This
    term multiplies the forward component by the upward component of the
    post-contact shuttle velocity, so a flat or downward shot scores zero.
    """
    if not bool(env.cfg.shuttle_active):
        return torch.zeros(env.num_envs, device=env.device)
    sign = 1.0 if side == 0 else -1.0
    velocity = env._shuttle.data.root_lin_vel_w
    forward = (sign * velocity[:, 0]).clamp(min=0.0)
    up = velocity[:, 2].clamp(min=0.0)
    forward_quality = (
        (forward - float(min_forward)) / max(float(max_forward) - float(min_forward), 1e-6)
    ).clamp(min=0.0, max=1.0)
    up_quality = ((up - float(min_up)) / max(float(max_up) - float(min_up), 1e-6)).clamp(
        min=0.0, max=1.0
    )
    quality = forward_quality * up_quality
    reward = env.just_hit[:, side].float() * quality * _event_scale(env)
    task = _net_task(env)
    return reward if task is None else reward * task


def agent_net_no_cross(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    side: int,
    root_margin: float = 0.20,
    racket_margin: float = 0.05,
) -> torch.Tensor:
    """Per-step penalty for lunging into/past the net before contact.

    The net is non-colliding in this simulation, so a policy can dive through
    it.  F3's 12.5% fall rate is exactly that failure.  Penalise the root
    getting within ``root_margin`` of the net plane or the racket crossing it,
    but only before the first contact (a follow-through may legally cross).
    """
    if not bool(env.cfg.shuttle_active):
        return torch.zeros(env.num_envs, device=env.device)
    robot: Articulation = env.scene[asset_cfg.name]
    index = env._sweet_spot_ids[side]
    sign = 1.0 if side == 0 else -1.0
    root = robot.data.root_pos_w - env.scene.env_origins
    sweet = robot.data.body_pos_w[:, index] - env.scene.env_origins
    over_root = (sign * root[:, 0]) > -float(root_margin)
    over_racket = (sign * sweet[:, 0]) > float(racket_margin)
    active = (
        (~env.rally_resolved)
        & (_receiver_mask(env, side))
        & (env.hit_count[:, side] == 0)
    )
    penalty = (over_root | over_racket).float()
    reward = torch.where(active, penalty, torch.zeros_like(penalty))
    mask = _not_serve(env)
    if mask is not None:
        reward = reward * mask
    task = _net_task(env)
    return reward if task is None else reward * task


def agent_serve_center(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    side: int,
    radius: float = 0.60,
) -> torch.Tensor:
    """Dense lateral alignment of the sweet spot under the serve drop.

    ``serve_move`` is a potential to a fixed intercept and therefore gives no
    gradient once the racket is already ~0.1 m from the drop's x/y (the
    2026-11-01 serve plateau: height 1.02 m, lateral 0.32-0.37 m, hit 2-4%).
    This kernel pays ``1 - horizontal/radius`` while the serve is pending, so
    the last 10-20 cm of sidestep is worth something.  It is gated to the
    server and to the un-hit opening, and the contact/outcome terms still
    require a real hit, so standing under the drop alone cannot score.
    """
    if not bool(env.cfg.shuttle_active):
        return torch.zeros(env.num_envs, device=env.device)
    robot: Articulation = env.scene[asset_cfg.name]
    index = env._sweet_spot_ids[side]
    sweet = robot.data.body_pos_w[:, index] - env.scene.env_origins
    ball = env._shuttle.data.root_pos_w - env.scene.env_origins
    horizontal = torch.linalg.norm(ball[:, :2] - sweet[:, :2], dim=-1)
    serve = getattr(env, "serve_active", torch.zeros_like(env.rally_resolved)) & getattr(
        env, "serve_pending", torch.zeros_like(env.rally_resolved)
    )
    active = (
        (~env.rally_resolved)
        & serve
        & (env.serve_server == side)
        & (env.last_hitter < 0)
    )
    quality = (1.0 - horizontal / max(float(radius), 1e-6)).clamp(min=0.0, max=1.0)
    return torch.where(active, quality, torch.zeros_like(quality))



def agent_interception_footwork(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, side: int) -> torch.Tensor:
    """Track arrival velocity, braking into the stance as the racket prepares."""
    robot = env.scene[asset_cfg.name]
    delta = env.plan_stance - (robot.data.root_pos_w - env.scene.env_origins)[:, :2]
    scale = env.interception_time_left().clamp_min(0.15).unsqueeze(-1)
    desired = delta / scale
    speed = torch.linalg.vector_norm(desired, dim=-1, keepdim=True)
    desired *= env.cfg.interception_speed / speed.clamp_min(env.cfg.interception_speed)
    error = (robot.data.root_lin_vel_w[:, :2] - desired).square().sum(dim=-1)
    receive = (env.next_hitter == side) & env.plan_valid & ~env.rally_resolved
    return torch.exp(-1.5 * error) * receive


def agent_interception_swing(env: ManagerBasedRLEnv, side: int) -> torch.Tensor:
    """Bring the sweet spot through the planned contact near its deadline."""
    robot = env._robots[side]
    racket = env._sweet_spot_ids[side]
    pos = robot.data.body_pos_w[:, racket] - env.scene.env_origins
    time = env.interception_time_left()
    error = (pos - env.plan_contact).square().sum(dim=-1)
    forward_speed = (1 - 2 * side) * robot.data.body_lin_vel_w[:, racket, 0]
    receive = (env.next_hitter == side) & env.plan_valid & ~env.rally_resolved
    position_quality = torch.exp(-error / 0.14)
    timing = torch.exp(-time.square() / 0.035)
    swing = (forward_speed / 2.0).clamp(0.0, 1.0)
    return receive * timing * position_quality * (0.65 + 0.35 * swing)


def agent_interception_recovery(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, side: int) -> torch.Tensor:
    """Recover court coverage while the opponent is on turn."""
    robot = env.scene[asset_cfg.name]
    recovery_plan = env.plan_valid
    if env.cfg.opponent_invariant_actor:
        recovery_plan = torch.zeros_like(recovery_plan)
    goal = recovery_position(env.plan_contact, recovery_plan, side)
    delta = goal - (robot.data.root_pos_w - env.scene.env_origins)[:, :2]
    desired = delta / 0.6
    speed = torch.linalg.vector_norm(desired, dim=-1, keepdim=True)
    desired /= speed.clamp_min(1.0)
    error = (robot.data.root_lin_vel_w[:, :2] - desired).square().sum(dim=-1)
    recover = (env.next_hitter != side) & ~env.rally_resolved
    return torch.exp(-2.0 * error) * recover


def agent_verified_return(env: ManagerBasedRLEnv, side: int, placement_weight: float = 0.0) -> torch.Tensor:
    """Credit a completed return and price placement by the opponent's reach margin."""
    quality = 1.0 + placement_weight * env.verified_pressure[:, side]
    return quality * env.verified_return[:, side] * _hit_budget_mask(env, side, 0) * _event_scale(env)
