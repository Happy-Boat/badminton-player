"""Shuttlecock launch sampling for the training ball machine.

The evaluation environment only ever drops the shuttle from a fixed point, so a
policy trained on that alone never sees a real incoming shot.  This module
samples plausible incoming trajectories (position + velocity) whose simulated
flight clears the net and lands inside the receiver's singles court.

Everything is sampled in the *canonical* frame of player 0 (receiver on the
negative x half, net at x=0) and then mirrored for a player-1 receiver.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import NamedTuple

import torch

NOMINAL_DRAG_K = 0.00110
NOMINAL_MASS = 0.00519
GRAVITY = (0.0, 0.0, -9.81)
LANDING_HEIGHT = 0.03
NET_CLEARANCE = 1.55
SINGLES_HALF_WIDTH = 0.5 * 5.18
HALF_LENGTH = 0.5 * 13.40

# The launcher sits behind the serving side, as a ball machine at the back of
# the court would.  Everything is sampled in player 0's canonical frame: the
# receiver holds the negative x half, the net is at x = 0.
LAUNCH_X_RANGE = (4.4, 6.0)
LAUNCH_Y_RANGE = (-1.6, 1.6)
LAUNCH_Z_RANGE = (1.8, 2.6)
# The shot must land in front of the receiver's mid-court stance rather than
# dying at the service line: a mid-court player is then 0.5-2 m away.
TARGET_X_RANGE = (-3.6, -2.0)
TARGET_Y_LIMIT = 2.0
# Time between crossing the net and landing.  Below this the receiver cannot
# cover even a short distance before the rally is over.
MIN_CROSS_TO_LAND = 0.9
# The racket-height contact point the policy's observation and shaping use.
INTERCEPT_HEIGHT = 1.6
POLICY_INTERCEPTION_SPEED = 1.55
SERVE_SPAWN_X = (3.13, 3.43)
SERVE_SPAWN_Y = (0.11, 0.33)
LAUNCH_POOL_SIZE = 4096
# Physics substep used by the scene; pools are sampled under the coarser
# validation step and re-checked here before they enter the reset event.
SIM_DT = 0.005


@dataclass(frozen=True)
class ShotType:
    """One incoming-shot archetype for the ball machine.

    All ranges are in the canonical frame of player 0 (receiver on the negative
    x half, net at x = 0).  ``target_x`` is where the shot must land and
    ``y_limit`` caps ``|y|`` there.  ``min/max_cross_to_land`` bound the time the
    receiver has after the shuttle crosses the net; ``min_arrival_speed``
    rejects soft shots that were meant to be fast, so a smash cannot silently
    become a lob.
    """

    name: str
    speed: tuple[float, float]
    elevation: tuple[float, float]
    launch_x: tuple[float, float]
    target_x: tuple[float, float]
    y_limit: float
    min_cross_to_land: float = MIN_CROSS_TO_LAND
    max_cross_to_land: float = 1.0e9
    net_clearance: float = NET_CLEARANCE
    max_cross_height: float = 1.0e9
    launch_y: tuple[float, float] = LAUNCH_Y_RANGE
    launch_z: tuple[float, float] = LAUNCH_Z_RANGE
    yaw_limit_deg: float = 20.6
    min_arrival_speed: float = 0.0
    max_arrival_speed: float = 1.0e9


def _legacy_shot(
    speed: tuple[float, float],
    elevation: tuple[float, float],
    launch_x: tuple[float, float],
    target_x: tuple[float, float],
    y_limit: float,
) -> ShotType:
    return ShotType(
        name="legacy",
        speed=tuple(speed),
        elevation=tuple(elevation),
        launch_x=tuple(launch_x),
        target_x=tuple(target_x),
        y_limit=float(y_limit),
    )


# Shot archetypes used by the staged receive curriculum.  The numbers come from
# the drag model in this module: each type is a launch window whose shots clear
# the net, land inside the receiver's singles court and give the receiver a
# reaction time consistent with the shot's tactical role.
SHOT_CATALOG: dict[str, ShotType] = {
    # Slow high feed landing just in front of a mid-court stance.  This is the
    # distribution the current policy was trained on (widened for stage 1).
    "slow_high": ShotType(
        name="slow_high",
        speed=(12.0, 18.0),
        elevation=(33.0, 43.0),
        launch_x=(3.8, 5.2),
        target_x=(-3.4, -2.2),
        y_limit=0.9,
    ),
    # Soft drop landing in the front mid-court: the receiver must move forward.
    "drop": ShotType(
        name="drop",
        speed=(9.5, 12.5),
        elevation=(40.0, 55.0),
        launch_x=(4.2, 5.4),
        target_x=(-2.1, -0.9),
        y_limit=1.2,
        min_cross_to_land=0.35,
        max_cross_to_land=2.0,
    ),
    # Deep high clear landing near the back boundary: the receiver must run back.
    # Quadratic drag caps ordinary launches at about -4.7 m, so reaching the
    # back service court needs a fast, flatter trajectory (36-48 m/s at 28-38 deg).
    "deep_clear": ShotType(
        name="deep_clear",
        speed=(36.0, 48.0),
        elevation=(28.0, 38.0),
        launch_x=(5.2, 6.0),
        target_x=(-6.4, -5.2),
        y_limit=1.4,
        min_cross_to_land=0.45,
        max_cross_to_land=2.4,
    ),
    # Soft shot dying close to the net.
    "net": ShotType(
        name="net",
        speed=(8.5, 12.5),
        elevation=(46.0, 62.0),
        launch_x=(4.0, 5.0),
        target_x=(-1.3, -0.3),
        y_limit=1.0,
        min_cross_to_land=0.30,
        max_cross_to_land=1.5,
    ),
    # Flat drive: low net clearance, short reaction time, fast arrival.  Drag
    # caps arrival speed near 6-7 m/s, so the minimum is set just below that.
    "drive": ShotType(
        name="drive",
        speed=(20.0, 27.0),
        elevation=(5.0, 16.0),
        launch_x=(4.6, 6.0),
        target_x=(-3.8, -2.1),
        y_limit=1.3,
        min_cross_to_land=0.45,
        max_cross_to_land=0.9,
        min_arrival_speed=6.2,
    ),
    # Fast descending shot.  The launcher sits behind the opponent's back line,
    # so a steep mid-court smash is geometrically impossible while clearing the
    # net; the type is launched from mid-air over the opponent's mid-court and
    # reproduces what the receiver actually faces: a fast, steeply descending
    # shuttle with a short reaction window.
    "smash": ShotType(
        name="smash",
        speed=(18.0, 26.0),
        elevation=(-14.0, -4.0),
        launch_x=(2.2, 3.2),
        launch_z=(2.8, 3.2),
        target_x=(-4.9, -3.2),
        y_limit=1.2,
        min_cross_to_land=0.25,
        max_cross_to_land=0.7,
        min_arrival_speed=7.0,
    ),
}

SHOT_INDEX: dict[str, int] = {name: index for index, name in enumerate(SHOT_CATALOG)}


def shot_name(index: int) -> str:
    names = list(SHOT_CATALOG)
    return names[int(index)] if 0 <= int(index) < len(names) else "unknown"


def resolve_shot(name: str, overrides: dict | None = None) -> ShotType:
    """Build a shot spec from the catalog plus optional curriculum overrides."""
    shot = SHOT_CATALOG[name]
    if not overrides:
        return shot
    clean: dict = {}
    for key, value in overrides.items():
        if key in ("speed", "elevation", "launch_x", "target_x", "launch_y", "launch_z"):
            clean[key] = tuple(float(item) for item in value)
        elif key in (
            "y_limit",
            "min_cross_to_land",
            "max_cross_to_land",
            "net_clearance",
            "max_cross_height",
            "yaw_limit_deg",
            "min_arrival_speed",
            "max_arrival_speed",
        ):
            clean[key] = float(value)
        else:
            raise KeyError(f"unknown shot override {key!r}")
    return replace(shot, **clean)


def integrate(pos: torch.Tensor, vel: torch.Tensor, drag_k: torch.Tensor, mass: torch.Tensor, dt: float, steps: int):
    """Batched Euler integration of the quadratic-drag shuttle model.

    Args:
        pos, vel: ``(N, 3)`` position and velocity.
        drag_k, mass: ``(N, 1)`` aerodynamic coefficient and mass.
        dt: scalar time step.
        steps: number of steps.

    Returns:
        ``(steps + 1, N, 3)`` trajectory.
    """
    g = torch.tensor(GRAVITY, device=pos.device, dtype=pos.dtype)
    trajectory = [pos]
    p, v = pos, vel
    for _ in range(steps):
        speed = torch.linalg.norm(v, dim=-1, keepdim=True)
        v = v + dt * (-(drag_k / mass) * speed * v + g)
        p = p + dt * v
        trajectory.append(p)
    return torch.stack(trajectory, dim=0)


class InterceptionPlan(NamedTuple):
    contact: torch.Tensor
    stance: torch.Tensor
    time: torch.Tensor
    travel: torch.Tensor
    budget: torch.Tensor
    best_slack: torch.Tensor
    valid: torch.Tensor

    @property
    def reachable(self) -> torch.Tensor:
        return self.valid & (self.travel <= self.budget)


def predict_flight(
    pos: torch.Tensor, vel: torch.Tensor, drag_k: torch.Tensor, mass: float, dt: float, steps: int
) -> torch.Tensor:
    """Roll out gravity and quadratic drag using symmetric split steps.

    The drag-only velocity update is exact. High initial speeds therefore do
    not incur the large distance loss of the old coarse explicit Euler step.
    """
    gravity_half_step = pos.new_tensor(GRAVITY) * (0.5 * dt)
    drag_step = (drag_k / mass) * dt
    trajectory = [pos]
    for _ in range(steps):
        before = vel + gravity_half_step
        decay = drag_step * torch.linalg.vector_norm(before, dim=-1, keepdim=True)
        # Analytic displacement during the drag substep, with its zero-drag limit.
        factor = torch.where(decay > 1e-5, torch.log1p(decay) / decay.clamp_min(1e-5), 1.0 - decay / 2)
        pos = pos + dt * before * factor
        vel = before / (1.0 + decay) + gravity_half_step
        trajectory.append(pos)
    return torch.stack(trajectory)


def plan_intercept(
    pos: torch.Tensor,
    vel: torch.Tensor,
    root_xy: torch.Tensor,
    root_velocity: torch.Tensor,
    drag_k: torch.Tensor,
    mass: float = NOMINAL_MASS,
    *,
    serving: torch.Tensor,
    speed_limit: float,
    dt: float = 0.04,
    steps: int = 75,
    acceleration: float = 3.0,
    trajectory: torch.Tensor | None = None,
) -> InterceptionPlan:
    """Choose a contact, strike stance and deadline on the receiver's half.

    All positions are court-local, with the receiver at negative x. The travel
    envelope is a gait model with finite acceleration and a swing preparation
    allowance. Its slack ranks contacts and estimates curriculum difficulty.
    """
    if trajectory is None:
        trajectory = predict_flight(pos, vel, drag_k, mass, dt, steps)
    samples = trajectory[1:]
    rows = torch.arange(pos.shape[0], device=pos.device)
    crossings = (trajectory[:-1, :, 0] > 0.0) & (samples[..., 0] <= 0.0)
    first_cross = crossings.to(torch.int32).argmax(dim=0)
    before, after = trajectory[first_cross, rows], samples[first_cross, rows]
    fraction = (before[:, 0] / (before[:, 0] - after[:, 0]).clamp_min(1e-6)).clamp(0.0, 1.0)
    crossing = before + fraction[:, None] * (after - before)
    net_height = 1.524 + 0.026 * (crossing[:, 1].abs() / 3.05).clamp(max=1.0)
    net_ok = (pos[:, 0] <= 0.0) | (crossings.any(dim=0) & (crossing[:, 2] >= net_height))
    above_floor = (trajectory[..., 2] > LANDING_HEIGHT).cummin(dim=0).values[1:]

    # Front-facing swing and side-on overhead preparation are different
    # contact geometries. The second lets the torso remain farther forward
    # when retreating for a high clear; it needs additional preparation time.
    height = samples[..., 2]
    forward = (0.45 - 0.20 * (height - 1.0)).clamp(0.25, 0.55)
    forward = torch.where(serving, 0.73, forward)
    lateral = torch.where(serving, -0.22, torch.full_like(height, -0.20))
    stance_front = samples[..., :2] - torch.stack((forward, lateral), dim=-1)
    stance_overhead = samples[..., :2] - pos.new_tensor((-0.10, -0.24))
    stance = torch.cat((stance_front, stance_overhead), dim=0)
    stance = torch.stack(
        (stance[..., 0].clamp(-HALF_LENGTH + 0.20, -0.30), stance[..., 1].clamp(-2.70, 2.70)), dim=-1
    )
    points = samples.repeat(2, 1, 1)
    times = torch.arange(1, steps + 1, device=pos.device, dtype=pos.dtype)[:, None] * dt
    times = times.repeat(2, 1)
    overhead = torch.arange(2 * steps, device=pos.device)[:, None] >= steps
    x, y, z = points.unbind(dim=-1)
    displacement = stance - root_xy
    travel = torch.linalg.vector_norm(displacement, dim=-1)
    direction = displacement / travel.clamp_min(1e-6).unsqueeze(-1)
    along = (direction * root_velocity).sum(dim=-1).clamp(-speed_limit, speed_limit)
    available = (times - 0.10 - 0.05 * overhead).clamp_min(0.0)
    accelerating = torch.minimum(available, (speed_limit - along) / acceleration)
    budget = (
        (along + 0.5 * acceleration * accelerating) * accelerating
        + speed_limit * (available - accelerating)
    ).clamp_min(0.0) + 0.12
    max_height = torch.where(serving, 1.13, 1.82)
    desired_height = torch.where(serving, 0.85, 1.35)
    physical = (
        net_ok
        & above_floor.repeat(2, 1)
        & (x <= -0.10)
        & (x >= -HALF_LENGTH - 0.10)
        & (y.abs() <= SINGLES_HALF_WIDTH + 0.15)
        & (z >= 0.40)
        & (z <= max_height)
        & (~overhead | ((z >= 1.42) & ~serving))
    )
    score = (
        6.0 * (travel - budget).clamp_min(0.0)
        + 0.40 * travel
        + 0.30 * (z - desired_height).abs()
        + 0.20 * times
        + 0.08 * overhead
    )
    feasible = physical & (travel <= budget)
    candidates = torch.where(feasible.any(dim=0), feasible, physical)
    idx = score.masked_fill(~candidates, torch.inf).argmin(dim=0)
    valid = physical[idx, rows]
    contact = torch.where(valid[:, None], points[idx, rows], pos)
    goal = torch.where(valid[:, None], stance[idx, rows], root_xy)
    zero = torch.zeros_like(travel[0])
    return InterceptionPlan(
        contact,
        goal,
        torch.where(valid, times[idx, 0], zero),
        torch.where(valid, travel[idx, rows], zero),
        torch.where(valid, budget[idx, rows], zero),
        torch.where(valid, (budget - travel).masked_fill(~physical, -torch.inf).amax(dim=0), zero),
        valid,
    )



def plan_intercept_world(pos, vel, root, root_vel, receiver, last_hitter, drag_k, trajectory=None) -> InterceptionPlan:
    """Select the receiver and mirror the calculation back to court coordinates."""
    rows = torch.arange(pos.shape[0], device=pos.device)
    sign = (1 - 2 * receiver)[:, None]
    mirror = torch.cat((sign, sign, torch.ones_like(sign)), dim=-1)
    plan = plan_intercept(
        pos * mirror, vel * mirror, root[rows, receiver] * sign, root_vel[rows, receiver] * sign,
        drag_k, serving=last_hitter < 0, speed_limit=POLICY_INTERCEPTION_SPEED,
        trajectory=None if trajectory is None else trajectory * mirror,
    )
    return InterceptionPlan(
        plan.contact * mirror, plan.stance * sign, plan.time, plan.travel, plan.budget, plan.best_slack, plan.valid
    )


def recovery_position(contact, valid, side: int) -> torch.Tensor:
    """Cover the center, with a small bias toward the opponent's contact."""
    sign = 1 - 2 * side
    opponent_depth = (sign * contact[:, 0] - 3.35).clamp(-1.5, 1.5)
    depth = 3.35 + 0.25 * torch.where(valid, opponent_depth, 0.0)
    y = torch.where(valid, 0.35 * contact[:, 1], 0.0).clamp(-0.75, 0.75)
    return torch.stack((-depth * sign, y), dim=-1)


def interception_features(root, side, receiver, contact, stance, time, slack, valid) -> torch.Tensor:
    """The eight added actor features in both training and submission."""
    sign = 1 - 2 * side
    active = (receiver == side) & valid
    goal = torch.where(active[:, None], stance, recovery_position(contact, valid, side))
    stance_delta = (sign * (goal - root[:, :2])).clamp(-7.0, 7.0)
    relative = contact - root
    delta = torch.cat((sign * relative[:, :2], relative[:, 2:]), dim=-1)
    delta = torch.where(active[:, None], delta, 0.0)
    timing = torch.where(active[:, None], torch.stack((time, slack.clamp(-2.0, 2.0)), dim=-1), 0.0)
    return torch.cat((stance_delta, delta, timing, active[:, None].float()), dim=-1)


def _flight_summary(trajectory: torch.Tensor, dt: float):
    """Net crossing, landing and flight timing of a canonical-frame flight."""
    steps = trajectory.shape[0]
    x = trajectory[:, :, 0]
    z = trajectory[:, :, 2]
    rows = torch.arange(trajectory.shape[1], device=trajectory.device)

    crossing = (x[:-1] > 0.0) & (x[1:] <= 0.0)
    crossed = crossing.any(dim=0)
    first_cross = torch.where(crossing.any(dim=0), crossing.float().argmax(dim=0), torch.zeros_like(rows))
    z_cross = z[first_cross, rows]

    landed = z <= LANDING_HEIGHT
    has_landed = landed.any(dim=0)
    first_land = torch.where(landed.any(dim=0), landed.float().argmax(dim=0), torch.full_like(rows, steps - 1))
    landing = trajectory[first_land, rows]
    cross_to_land = (first_land.float() - first_cross.float()) * dt
    return crossed, has_landed, z_cross, landing, cross_to_land


def _in_court(landing: torch.Tensor) -> torch.Tensor:
    """Whether the landing point is inside the receiver's singles court."""
    return (
        (landing[:, 0] < -0.5)
        & (landing[:, 0] > -HALF_LENGTH)
        & (landing[:, 1].abs() < SINGLES_HALF_WIDTH - 0.05)
    )


def _arrival_summary(trajectory: torch.Tensor, dt: float, height: float = INTERCEPT_HEIGHT):
    """First descending crossing of ``height`` and the shuttle speed there.

    Returns ``(found, point, speed)`` where ``point`` is the interpolated 3-D
    position and ``speed`` the finite-difference speed at that crossing.
    """
    steps = trajectory.shape[0]
    rows = torch.arange(trajectory.shape[1], device=trajectory.device)
    z = trajectory[:, :, 2]
    x = trajectory[:, :, 0]
    below = (z <= height) & (x < 0.0)
    below[0] = False
    found = below.any(dim=0)
    first = torch.where(found, below.float().argmax(dim=0), torch.full_like(rows, steps - 1))
    prev = (first - 1).clamp(min=0)
    p0 = trajectory[prev, rows]
    p1 = trajectory[first, rows]
    denom = (p0[:, 2] - p1[:, 2]).clamp(min=1e-6)
    alpha = ((p0[:, 2] - height) / denom).clamp(0.0, 1.0)
    point = p0 + alpha.unsqueeze(-1) * (p1 - p0)
    delta = p1 - p0
    speed = torch.linalg.norm(delta, dim=-1) / dt
    return found, point, speed, (first.float() * dt)


def _classify_launch(
    start: torch.Tensor,
    vel: torch.Tensor,
    drag_k: torch.Tensor,
    mass: torch.Tensor,
    dt: float,
    steps: int,
    target_x: tuple[float, float] = TARGET_X_RANGE,
    y_limit: float = TARGET_Y_LIMIT,
    shot: ShotType | None = None,
    rollout=None,
):
    """Return ``(playable, valid, landing)`` for canonical-frame launches."""
    if shot is None:
        shot = _legacy_shot((0.0, 0.0), (0.0, 0.0), LAUNCH_X_RANGE, target_x, y_limit)
    if rollout is None:
        trajectory = integrate(start, vel, drag_k, mass, dt, steps)
    else:
        trajectory = rollout(start, vel, drag_k, mass, dt, steps, split=False)
    crossed, landed, z_cross, landing, cross_to_land = _flight_summary(trajectory, dt)
    playable = (
        crossed
        & landed
        & (z_cross > shot.net_clearance)
        & (z_cross < shot.max_cross_height)
        & _in_court(landing)
    )
    valid = (
        playable
        & (landing[:, 0] >= shot.target_x[0])
        & (landing[:, 0] <= shot.target_x[1])
        & (landing[:, 1].abs() <= shot.y_limit)
        & (cross_to_land >= shot.min_cross_to_land)
        & (cross_to_land <= shot.max_cross_to_land)
    )
    if shot.min_arrival_speed > 0.0 or shot.max_arrival_speed < 1.0e9:
        _, _, arrival_speed, _ = _arrival_summary(trajectory, dt, INTERCEPT_HEIGHT)
        valid = (
            valid
            & (arrival_speed >= shot.min_arrival_speed)
            & (arrival_speed <= shot.max_arrival_speed)
        )
    return playable, valid, landing


def predict_targets(
    start: torch.Tensor,
    vel: torch.Tensor,
    drag_k: torch.Tensor,
    mass: torch.Tensor | float,
    dt: float = 0.05,
    steps: int = 60,
    rollout=None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Predicted landing and racket-height interception for free flight.

    Used to freeze per-environment landing/interception targets with the same
    drag estimate the policy observes, so reward shaping aims where the shuttle
    will actually go instead of where a nominal-drag model would put it.
    """
    trajectory = (integrate(start, vel, drag_k, mass, dt, steps) if rollout is None
                  else rollout(start, vel, drag_k, mass, dt, steps, split=False))
    rows = torch.arange(start.shape[0], device=start.device)
    z = trajectory[:, :, 2]

    landed = z <= LANDING_HEIGHT
    has_landed = landed.any(dim=0)
    first_land = landed.float().argmax(dim=0)
    landing = trajectory[first_land, rows]
    landing = torch.where(has_landed.unsqueeze(-1), landing, trajectory[-1])

    above = z >= INTERCEPT_HEIGHT
    has_above = above.any(dim=0)
    last_above = (above.shape[0] - 1) - above.flip(0).to(torch.int64).argmax(dim=0)
    i0 = last_above.clamp(max=steps - 1)
    i1 = (i0 + 1).clamp(max=steps)
    p0 = trajectory[i0, rows]
    p1 = trajectory[i1, rows]
    alpha = ((p0[:, 2] - INTERCEPT_HEIGHT) / (p0[:, 2] - p1[:, 2]).clamp(min=1e-6)).clamp(0.0, 1.0)
    point = p0 + alpha.unsqueeze(-1) * (p1 - p0)
    intercept = torch.where(has_above.unsqueeze(-1), point[:, :2], landing[:, :2])
    return landing[:, :2], intercept


def estimate_drag_k(
    prev_vel: torch.Tensor,
    curr_vel: torch.Tensor,
    dt: float,
    mass: float,
    nominal_k: float,
    min_speed: float = 2.0,
    min_scale: float = 0.5,
    max_scale: float = 2.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Infer the quadratic drag coefficient from one free-flight velocity step.

    With ``a = g - (k/m)|v|v`` measured at the previous velocity, projecting
    ``g - a`` on ``v`` gives ``k = m * (g - a)·v / |v|^3``.  Slow (noise
    dominated) and out-of-envelope measurements are flagged invalid.
    """
    speed = torch.linalg.norm(prev_vel, dim=-1, keepdim=True)
    accel = (curr_vel - prev_vel) / dt
    gravity = torch.tensor(GRAVITY, device=prev_vel.device, dtype=prev_vel.dtype)
    numerator = ((gravity - accel) * prev_vel).sum(dim=-1, keepdim=True)
    k_meas = mass * numerator / speed.clamp(min=1e-6).pow(3)
    valid = (
        (speed > min_speed)
        & torch.isfinite(k_meas)
        & (k_meas > nominal_k * min_scale)
        & (k_meas < nominal_k * max_scale)
    )
    return k_meas, valid


def _draw_launch_candidates(n: int, shot: ShotType, device) -> tuple[torch.Tensor, torch.Tensor]:
    yaw_limit = math.radians(shot.yaw_limit_deg)
    start = torch.stack(
        (
            torch.empty(n, device=device).uniform_(*shot.launch_x),
            torch.empty(n, device=device).uniform_(*shot.launch_y),
            torch.empty(n, device=device).uniform_(*shot.launch_z),
        ),
        dim=-1,
    )
    speed = torch.empty(n, device=device).uniform_(*shot.speed)
    elevation = torch.empty(n, device=device).uniform_(*shot.elevation) * math.pi / 180.0
    yaw = torch.empty(n, device=device).uniform_(-yaw_limit, yaw_limit)
    horizontal = speed * torch.cos(elevation)
    vel = torch.stack(
        (-horizontal * torch.cos(yaw), horizontal * torch.sin(yaw), speed * torch.sin(elevation)),
        dim=-1,
    )
    return start, vel


def _collect_launch_pool(
    n: int, shot: ShotType, device, dt: float, steps: int, attempts: int = 64, rollout=None
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Collect valid launches into a shared pool instead of filling fixed slots."""
    starts, velocities = [], []
    drag = torch.full((n, 1), NOMINAL_DRAG_K, device=device)
    accepted = 0
    proposed = 0
    for _ in range(attempts):
        # Contract the last batch using the observed acceptance rate. Keep the
        # sample cap identical to the legacy rejection sampler for rare shots.
        rate = (accepted + 1) / (proposed + 1)
        batch = min(n, max(32, math.ceil(1.25 * (n - accepted) / rate)))
        start, vel = _draw_launch_candidates(batch, shot, device)
        _, valid, _ = _classify_launch(start, vel, drag[:batch], NOMINAL_MASS, dt, steps, shot=shot, rollout=rollout)
        ids = valid.nonzero(as_tuple=True)[0][: n - accepted]
        starts.append(start[ids])
        velocities.append(vel[ids])
        accepted += ids.numel()
        proposed += batch
        if accepted == n:
            break

    if accepted == 0:
        raise RuntimeError(f"shot {shot.name!r} found no strictly valid launch; widen the launch/target ranges")
    start = torch.cat(starts)
    vel = torch.cat(velocities)
    missing = n - accepted
    if missing:
        pick = torch.randint(accepted, (missing,), device=device)
        start = torch.cat((start, start[pick]))
        vel = torch.cat((vel, vel[pick]))
    return start, vel, missing


def _sample_shot_canonical(
    n: int,
    shot: ShotType,
    device,
    attempts: int = 64,
    dt: float = 0.01,
    steps: int = 300,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Rejection-sample ``n`` strictly valid launches of one shot type.

    Every returned shot clears the net, lands inside the receiver's court *and*
    inside the configured landing box with enough time after the net crossing.
    Slots the attempts cannot fill are filled by reusing already-valid shots
    (duplicates), never by a degraded out-of-box launch.  Returns ``(start,
    velocity, landing, intercept, duplicate_fills)``.
    """
    dtype = torch.float32
    drag_k = torch.full((n, 1), NOMINAL_DRAG_K, device=device, dtype=dtype)
    mass = torch.full((n, 1), NOMINAL_MASS, device=device, dtype=dtype)

    best_start = torch.zeros((n, 3), device=device, dtype=dtype)
    best_vel = torch.zeros((n, 3), device=device, dtype=dtype)
    best_landing = torch.zeros((n, 2), device=device, dtype=dtype)
    chosen = torch.zeros(n, dtype=torch.bool, device=device)

    for _ in range(attempts):
        start, vel = _draw_launch_candidates(n, shot, device)
        _, valid, landing = _classify_launch(
            start, vel, drag_k, mass, dt, steps, shot=shot
        )
        take = valid & ~chosen
        best_start[take] = start[take]
        best_vel[take] = vel[take]
        best_landing[take] = landing[take][:, :2]
        chosen |= take
        if bool(chosen.all()):
            break

    duplicate_fills = int((~chosen).sum())
    if duplicate_fills:
        valid_index = chosen.nonzero(as_tuple=False).flatten()
        if valid_index.numel() == 0:
            raise RuntimeError(
                f"shot {shot.name!r} found no strictly valid launch; "
                "widen the launch/target ranges"
            )
        missing = (~chosen).nonzero(as_tuple=False).flatten()
        pick = valid_index[torch.randint(0, valid_index.numel(), (missing.numel(),), device=device)]
        best_start[missing] = best_start[pick]
        best_vel[missing] = best_vel[pick]
        best_landing[missing] = best_landing[pick]

    # Safety net: the pool must be strict, even after duplicate fills.
    _, valid_all, _ = _classify_launch(
        best_start, best_vel, drag_k, mass, dt, steps, shot=shot
    )
    invalid = int((~valid_all).sum())
    if invalid:
        raise RuntimeError(f"shot {shot.name!r} pool still contains {invalid} invalid launches")

    _, intercept_xy = predict_targets(best_start, best_vel, drag_k, mass, dt=dt, steps=steps)
    return best_start, best_vel, best_landing, intercept_xy, duplicate_fills


def _sample_canonical(
    n: int,
    speed_range: tuple[float, float],
    elevation_range: tuple[float, float],
    device,
    target_x: tuple[float, float] = TARGET_X_RANGE,
    y_limit: float = TARGET_Y_LIMIT,
    launch_x_range: tuple[float, float] = LAUNCH_X_RANGE,
    attempts: int = 64,
    dt: float = 0.01,
    steps: int = 300,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Legacy range-based wrapper around :func:`_sample_shot_canonical`."""
    shot = _legacy_shot(speed_range, elevation_range, launch_x_range, target_x, y_limit)
    return _sample_shot_canonical(n, shot, device, attempts=attempts, dt=dt, steps=steps)


def summarize_shots(
    start: torch.Tensor,
    vel: torch.Tensor,
    drag_k: torch.Tensor,
    mass: torch.Tensor,
    dt: float = 0.01,
    steps: int = 300,
    height: float = INTERCEPT_HEIGHT,
) -> dict[str, torch.Tensor]:
    """Flight statistics of canonical-frame launches (validation/reporting)."""
    trajectory = integrate(start, vel, drag_k, mass, dt, steps)
    crossed, landed, z_cross, landing, cross_to_land = _flight_summary(trajectory, dt)
    has_contact, contact, arrival_speed, t_contact = _arrival_summary(trajectory, dt, height)
    landed_idx = (trajectory[:, :, 2] <= LANDING_HEIGHT).float().argmax(dim=0)
    return {
        "crossed": crossed,
        "landed": landed,
        "net_clearance": z_cross,
        "landing": landing,
        "cross_to_land": cross_to_land,
        "has_contact": has_contact,
        "contact": contact,
        "arrival_speed": arrival_speed,
        "contact_time": t_contact,
        "flight_time": landed_idx.float() * dt,
    }


def contact_practice_starts(start, vel, dt: float = SIM_DT, rollout=None):
    """Sample later states of existing launches at three leads to racket height.

    Derive restart velocity from the semi-implicit integration's position
    increment, which is the velocity of the same simulated flight at that step.
    """
    count = start.shape[0]
    steps = round(4.0 / dt)
    drag = start.new_full((count, 1), NOMINAL_DRAG_K)
    if rollout is None:
        flight = integrate(start, vel, drag, NOMINAL_MASS, dt, steps)
    else:
        flight = rollout(start, vel, drag, NOMINAL_MASS, dt, steps, split=False)
    x, y, z = flight.unbind(dim=-1)
    # A descending sample on the receiver half near a usable racket height.
    eligible = (
        (x[1:] < -0.10) & (x[1:] > -HALF_LENGTH) & (y[1:].abs() < SINGLES_HALF_WIDTH)
        & (z[1:] > 0.50) & (z[1:] < 1.75) & (z[1:] < z[:-1])
    )
    arrival = (z[1:] - 1.25).abs().masked_fill(~eligible, torch.inf).argmin(dim=0) + 1
    leads = torch.tensor([round(t / dt) for t in (0.25, 0.40, 0.55)], device=start.device)
    restart = arrival[None] - leads[:, None]
    shortened = eligible.any(dim=0) & (restart >= round(0.18 / dt))
    restart = torch.where(shortened, restart, 0)
    rows = torch.arange(count, device=start.device)
    positions = flight[restart, rows]
    velocities = (positions - flight[(restart - 1).clamp_min(0), rows]) / dt
    velocities = torch.where(shortened[..., None], velocities, vel)
    return positions, velocities, shortened


def _sample_pool(
    env, env_ids: torch.Tensor, receiver_side: torch.Tensor, shot: ShotType, practice_fraction: float = 0.0
):
    rollout = getattr(env, "_training_flight", None)
    n = env_ids.numel()
    device = env_ids.device
    dtype = torch.float32
    caches = getattr(env, "_launch_pool_caches", None)
    if caches is None:
        caches = {}
        setattr(env, "_launch_pool_caches", caches)
    cache = caches.get(shot)
    if cache is None:
        nominal = getattr(env, "_track_drag", True) is False
        if getattr(getattr(env, "cfg", None), "planned_interception", False):
            start_pool, vel_pool, duplicate_fills = _collect_launch_pool(
                LAUNCH_POOL_SIZE, shot, device, SIM_DT, int(4.0 / SIM_DT), rollout=rollout
            )
        else:
            start_pool, vel_pool, _, _, duplicate_fills = _sample_shot_canonical(
                LAUNCH_POOL_SIZE, shot, device, dt=SIM_DT, steps=int(4.0 / SIM_DT)
            )
        if duplicate_fills:
            print(
                f"[LAUNCH] {shot.name}: strict pool reused {duplicate_fills}/{LAUNCH_POOL_SIZE} "
                "valid shots to avoid degraded fallbacks",
                flush=True,
            )
        cache = {"start": start_pool, "vel": vel_pool}
        if nominal:
            drag_k = getattr(env, "_nominal_drag_k", NOMINAL_DRAG_K)
            drag = start_pool.new_full((len(start_pool), 1), drag_k)
            cache["landing"], cache["intercept"] = predict_targets(
                start_pool, vel_pool, drag, NOMINAL_MASS, rollout=rollout
            )
        caches[shot] = cache

    index = torch.randint(0, cache["start"].shape[0], (n,), device=device)
    start = cache["start"][index]
    vel = cache["vel"][index]
    if practice_fraction > 0.0:
        if "practice" not in cache:
            cache["practice"] = contact_practice_starts(cache["start"], cache["vel"], rollout=rollout)
        positions, velocities, valid = cache["practice"]
        lead = torch.randint(valid.shape[0], (n,), device=device)
        shortened = valid[lead, index] & (torch.rand(n, device=device) < practice_fraction)
        start = torch.where(shortened[:, None], positions[lead, index], start)
        vel = torch.where(shortened[:, None], velocities[lead, index], vel)
        env.contact_practice[env_ids] = shortened
    sign = torch.where(
        receiver_side == 0,
        torch.ones_like(receiver_side, dtype=dtype),
        -torch.ones_like(receiver_side, dtype=dtype),
    )
    origins = env.scene.env_origins[env_ids]
    # Re-predict the frozen landing/interception targets under this court's
    # online drag estimate so the shaping target matches the shuttle it is
    # actually chasing (the pool itself is sampled under nominal drag).
    if "landing" in cache:
        landing, intercept = cache["landing"][index], cache["intercept"][index]
    else:
        drag_estimate = getattr(env, "shuttle_drag_estimate", None)
        if drag_estimate is None:
            drag_k = torch.full((n, 1), NOMINAL_DRAG_K, device=device, dtype=dtype)
        else:
            drag_k = drag_estimate[env_ids].reshape(-1, 1).to(device=device, dtype=dtype)
        landing, intercept = predict_targets(start, vel, drag_k, NOMINAL_MASS, rollout=rollout)
    start_world = torch.stack((sign * start[:, 0], sign * start[:, 1], start[:, 2]), dim=-1) + origins
    velocity_world = torch.stack((sign * vel[:, 0], sign * vel[:, 1], vel[:, 2]), dim=-1)
    # Court-local landing/interception points (no env origin), already mirrored
    # to the receiver's side so they can be compared with player-local positions.
    landing_local = torch.stack((sign * landing[:, 0], sign * landing[:, 1]), dim=-1)
    intercept_local = torch.stack((sign * intercept[:, 0], sign * intercept[:, 1]), dim=-1)
    return start_world, velocity_world, landing_local, intercept_local


def sample_launch(
    env,
    env_ids: torch.Tensor,
    receiver_side: torch.Tensor,
    speed_range: tuple[float, float],
    elevation_range: tuple[float, float],
    target_x: tuple[float, float] = TARGET_X_RANGE,
    y_limit: float = TARGET_Y_LIMIT,
    launch_x_range: tuple[float, float] = LAUNCH_X_RANGE,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Draw legacy range-based launches for the given environments."""
    shot = _legacy_shot(speed_range, elevation_range, launch_x_range, target_x, y_limit)
    return _sample_pool(env, env_ids, receiver_side, shot)


def sample_shot(
    env,
    env_ids: torch.Tensor,
    receiver_side: torch.Tensor,
    shot: ShotType,
    *,
    practice_fraction: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Draw launches of one catalog shot type for the given environments.

    A pool of physically valid shots is generated once per shot spec and cached
    on the environment: resets then only index the pool, which keeps the reset
    event cheap even with thousands of courts.
    """
    return _sample_pool(env, env_ids, receiver_side, shot, practice_fraction)
