"""Outcome-first rewards for planned receive and match training."""

from __future__ import annotations

from math import exp
from typing import TYPE_CHECKING

import torch

from .shuttle import recovery_position

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def potential_transition(
    previous: torch.Tensor,
    candidate: torch.Tensor,
    done: torch.Tensor,
    gamma: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Discounted potential difference with a zero terminal potential."""
    following = candidate.masked_fill(done, 0.0)
    return gamma * following - previous, following


def planned_drill_mask(stage: str, level: torch.Tensor) -> torch.Tensor:
    """Receive training and supplementary opening drills use skill outcomes."""
    if stage == "planned_receive":
        return torch.ones_like(level, dtype=torch.bool)
    return level < 0


def interception_potential(
    root: torch.Tensor,
    root_velocity: torch.Tensor,
    racket: torch.Tensor,
    racket_velocity: torch.Tensor,
    stance: torch.Tensor,
    contact: torch.Tensor,
    recover: torch.Tensor,
    seconds: torch.Tensor,
    slack: torch.Tensor,
    valid: torch.Tensor,
    on_turn: torch.Tensor,
    serving: torch.Tensor,
    fallen: torch.Tensor,
    side: int,
) -> torch.Tensor:
    """Bounded whole-body readiness, matched to reach, deadline and shot height."""
    to_stance = stance - root[:, :2]
    stance_error = torch.linalg.vector_norm(to_stance, dim=-1)
    desired = to_stance / seconds.clamp_min(0.2)[:, None]
    desired_speed = torch.linalg.vector_norm(desired, dim=-1, keepdim=True)
    desired = desired * (1.6 / desired_speed.clamp_min(1.6))
    speed_error = (root_velocity[:, :2] - desired).square().sum(dim=-1)
    footwork = torch.exp(-stance_error / 0.85) * (0.7 + 0.3 * torch.exp(-speed_error))

    # Lift low balls and develop a forward-up serve. High contacts can use a
    # flatter or downward swing. Velocity only helps close to contact time.
    up = ((1.25 - contact[:, 2]) * 1.8).clamp(-0.65, 1.0)
    up = torch.where(serving, 1.25, up)
    directed_swing = (1 - 2 * side) * racket_velocity[:, 0] + up * racket_velocity[:, 2]
    swing_speed = (directed_swing / 3.0).clamp(0.0, 1.0)
    racket_error = (racket - contact).square().sum(dim=-1)
    proximity = torch.exp(-racket_error / 0.16)
    timing = torch.exp(-seconds.square() / 0.09)
    swing = timing * proximity * (0.55 + 0.45 * swing_speed)

    # Allow a soft band outside the nominal gait envelope so the policy can
    # learn to beat the planner's estimated reach instead of adopting a hard cutoff.
    reachable = ((slack + 0.70) / 0.60).clamp(0.0, 1.0) * valid
    approach = reachable * (0.65 * footwork + 0.35 * swing)
    cover_error = torch.linalg.vector_norm(recover - root[:, :2], dim=-1)
    recovery = 0.45 * torch.exp(-cover_error / 0.95)
    return torch.where(on_turn, approach, recovery).masked_fill(fallen, 0.0)


def outgoing_potential(
    readiness: torch.Tensor,
    previous: torch.Tensor,
    handoff: torch.Tensor,
    own_flight: torch.Tensor,
    just_hit: torch.Tensor,
    quality: torch.Tensor,
    drill: torch.Tensor,
    dt: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fade the hit-to-recovery transition while the outgoing ball is in flight."""
    readiness_limit = torch.where(drill, 8.0, 3.0)
    pre_hit = torch.minimum(previous.clamp_min(0.0), readiness_limit)
    carried = torch.where(just_hit, pre_hit, handoff * exp(-dt / 0.20))
    carried = carried.masked_fill(~own_flight, 0.0)
    quality_term = torch.where(drill, 3.0, 1.5) * quality
    candidate = torch.maximum(readiness, carried) + torch.where(own_flight, quality_term, 0.0)
    return candidate, carried


def agent_planned_progress(env: ManagerBasedRLEnv, side: int) -> torch.Tensor:
    """Emit a discounted progress difference, including at falls and resets."""
    robot = env._robots[side]
    sweet_spot = env._sweet_spot_ids[side]
    origins = env.scene.env_origins
    on_turn = env.next_hitter == side
    recovery_plan = env.plan_valid
    if env.cfg.opponent_invariant_actor:
        recovery_plan = torch.zeros_like(recovery_plan)
    candidate = interception_potential(
        robot.data.root_pos_w - origins,
        robot.data.root_lin_vel_w,
        robot.data.body_pos_w[:, sweet_spot] - origins,
        robot.data.body_lin_vel_w[:, sweet_spot],
        env.plan_stance,
        env.plan_contact,
        recovery_position(env.plan_contact, recovery_plan, side),
        env.interception_time_left(),
        env.plan_best_slack,
        env.plan_valid,
        on_turn,
        env.serve_pending & (env.last_hitter < 0),
        env._currently_fallen[:, side],
        side,
    )
    drill = planned_drill_mask(env.cfg.stage, env._shuttle_level)
    # Larger guidance in opening drills. The mode is fixed for a whole rally.
    candidate = candidate * torch.where(drill, 8.0, 3.0)
    previous = env._planned_potential[:, side]
    if getattr(env.cfg, "planned_dense_rewards", False):
        own_flight = (env.last_hitter == side) & ~on_turn
        handoff = env._strike_handoff[:, side]
        candidate, carried = outgoing_potential(
            candidate, previous, handoff, own_flight, env.just_hit[:, side],
            env.outgoing_prediction, drill, env.step_dt,
        )
        handoff.copy_(carried.masked_fill(env.reset_buf, 0.0))
    reward, following = potential_transition(previous, candidate, env.reset_buf, env.cfg.planned_reward_gamma)
    previous.copy_(following)
    return reward / env.step_dt


def agent_planned_point(env: ManagerBasedRLEnv, side: int) -> torch.Tensor:
    """A full match earns one zero-sum outcome, whatever the official point cause."""
    match = ~planned_drill_mask(env.cfg.stage, env._shuttle_level)
    won = env.rally_winner == side
    lost = env.rally_winner == 1 - side
    return (won.float() - lost.float()) * (match & env.rally_just_resolved) / env.step_dt


def agent_planned_opening(env: ManagerBasedRLEnv, side: int) -> torch.Tensor:
    """A drill rewards exactly its verified opening objective."""
    drill = planned_drill_mask(env.cfg.stage, env._shuttle_level)
    completed = torch.where(env.serve_active, env.verified_serve_event[:, side], env.opening_return_event[:, side])
    verified = torch.where(env.serve_active, env.verified_serve, env.opening_return)
    owner = torch.where(env.serve_active, env.serve_server, env.initial_hitter)
    reachable = env.serve_active | env.opening_reachable
    missed = env.reset_buf & reachable & ~verified & (owner == side)
    return (completed.float() - 0.15 * missed.float()) * drill / env.step_dt


def agent_planned_first_fall(env: ManagerBasedRLEnv, side: int) -> torch.Tensor:
    """Penalize the first loss of balance in a rally without changing its result."""
    return env._first_fall[:, side].float() / env.step_dt
