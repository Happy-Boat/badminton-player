"""Opponent-independent actor inputs for the 124- and 132-feature layouts."""

import torch
from torch import nn


class OpponentInvariantObservation(nn.Module):
    """Keep the observation wire format while removing opponent shortcuts."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("neutral_opponent", torch.tensor([-1.0, 0.0, 3.35, 0.0, 0.70]))

    def forward(self, raw: torch.Tensor) -> torch.Tensor:
        width = raw.shape[-1]
        if width != 124 and width != 132:
            raise ValueError("Expected 124 base features or 132 planned features.")
        actor = raw.clone()
        # Two opponent heading coordinates and three opponent root coordinates.
        actor[..., 11:16] = self.neutral_opponent
        if width == 132:
            # A valid contact belongs to the actor. Otherwise replace the
            # recovery target, which used to depend on the opponent's plan.
            active = raw[..., 131:132] > 0.5
            recovery = torch.stack((-3.35 - raw[..., 2], -raw[..., 3]), dim=-1).clamp(-7.0, 7.0)
            actor[..., 124:126] = torch.where(active, raw[..., 124:126], recovery)
            actor[..., 126:132] = torch.where(active, raw[..., 126:132], 0.0)
        return actor
