"""Training-only estimates of outgoing flight legality."""

from __future__ import annotations

import torch

from .shuttle import LANDING_HEIGHT


def outgoing_quality(
    trajectory: torch.Tensor,
    crossed_already: torch.Tensor,
    *,
    half_length: float,
    half_width: float,
    net_center: float,
    net_edge: float,
    net_half_width: float,
) -> torch.Tensor:
    """Signed quality in receiver coordinates, with playable shots above zero.

    Track bounds until the floor is reached because the course judge calls out
    in flight. Blend line and net margins continuously for near misses.
    """
    x, y, z = trajectory.unbind(dim=-1)
    rows = torch.arange(x.shape[1], device=x.device)
    on_floor = z <= LANDING_HEIGHT
    floor_seen = on_floor.any(dim=0)
    floor_step = on_floor.to(torch.int32).argmax(dim=0)
    floor_step = torch.where(floor_seen, floor_step, x.shape[0] - 1)
    crossing = (x[:-1] > 0) & (x[1:] <= 0)
    cross_step = crossing.to(torch.int32).argmax(dim=0)
    p0 = trajectory[cross_step, rows]
    p1 = trajectory[cross_step + 1, rows]
    scale = (p0[:, 0] / (p0[:, 0] - p1[:, 0]).clamp_min(1e-6)).clamp(0.0, 1.0)
    at_net = p0 + scale[:, None] * (p1 - p0)
    goes_over = crossing.any(dim=0) & (cross_step < floor_step) & (at_net[:, 2] > LANDING_HEIGHT)
    net_height = net_center + (net_edge - net_center) * (at_net[:, 1].abs() / net_half_width).clamp(max=1.0)
    clearance = (at_net[:, 2] - net_height) / 0.25
    last_sample = trajectory[floor_step, rows]
    before_floor = trajectory[(floor_step - 1).clamp_min(0), rows]
    fall = (before_floor[:, 2] - last_sample[:, 2]).clamp_min(1e-6)
    fraction = ((before_floor[:, 2] - LANDING_HEIGHT) / fall).clamp(0.0, 1.0)
    landing = before_floor + fraction[:, None] * (last_sample - before_floor)
    ground = torch.where(floor_seen[:, None], landing, last_sample)
    gets_stuck = -(0.10 + ground[:, 0].clamp_min(0.0)) / 0.55
    net_margin = torch.where(crossed_already, 2.0, torch.where(goes_over, clearance, gets_stuck))

    boundary = torch.minimum(half_length - x.abs(), half_width - y.abs())
    in_flight = torch.arange(x.shape[0], device=x.device)[:, None] < floor_step
    sampled_margin = boundary.masked_fill(~in_flight, torch.inf).amin(dim=0)
    landing_margin = torch.minimum(half_length - ground[:, 0].abs(), half_width - ground[:, 1].abs())
    boundary_margin = torch.minimum(sampled_margin, landing_margin) / 0.40
    opponent_half = -ground[:, 0] / 0.45
    quality = torch.tanh(torch.minimum(torch.minimum(net_margin, boundary_margin), opponent_half))
    return torch.where(floor_seen | (boundary_margin < 0.0), quality, quality.clamp_max(0.0))
