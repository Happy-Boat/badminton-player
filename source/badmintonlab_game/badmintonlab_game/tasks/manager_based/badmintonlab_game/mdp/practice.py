"""Statistics and sampling weights for supplementary opening practice."""

import torch


def promotion_window_ready(
    episodes: int,
    window: int,
    shot_counts: torch.Tensor,
    serve_attempts: int,
    check_serves: bool,
) -> bool:
    """Wait for enough evidence from each required opening skill."""
    minimum = 128
    return episodes >= window and (not check_serves or serve_attempts >= minimum) and bool(
        (shot_counts >= minimum).all()
    )


def update_practice_counts(counts: torch.Tensor, shot: torch.Tensor, valid: torch.Tensor, returned: torch.Tensor) -> None:
    """Track recent per-shot attempts and completed returns without host reads."""
    batch = torch.zeros_like(counts)
    values = torch.stack((valid, valid & returned)).to(counts.dtype)
    batch.scatter_add_(1, shot.clamp_min(0)[None].expand_as(values), values)
    # Decay each skill by its own exposure; rare skills keep their evidence.
    counts.mul_(torch.exp(-batch[0] / 512.0)).add_(batch)


def practice_success(counts: torch.Tensor) -> torch.Tensor:
    """Smoothed estimated competence. An unseen shot starts at the neutral prior."""
    return (counts[1] + 4.0) / (counts[0] + 8.0)


def practice_weights(base: torch.Tensor, success: torch.Tensor) -> torch.Tensor:
    """Prefer intermediate difficulty, with a uniform rehearsal share."""
    priority = base * (0.65 + 3.0 * success * (1.0 - success) + 0.35 * (1.0 - success))
    return 0.75 * priority / priority.sum() + 0.25 / len(base)


def practice_assistance(success: torch.Tensor) -> torch.Tensor:
    """Reduce access to closer starting positions as return reliability improves."""
    return (0.95 - 0.75 * success).clamp(0.25, 0.90)
