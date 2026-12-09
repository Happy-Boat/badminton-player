# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Export the deterministic actor of an RSL-RL checkpoint as TorchScript.

The evaluation harness calls the submitted model as ``forward(observations)``
on raw (un-normalized) observations, so the exported module is
``Sequential(actor observation normalizer, actor MLP, action clamp)`` with the
running statistics frozen and the same action post-processing as training.

Usage:
    python scripts/rsl_rl/export_torchscript.py \
        --checkpoint logs/rsl_rl/badmintonlab_game/<run>/model_5000.pt \
        --output logs/rsl_rl/badmintonlab_game/<run>/player_policy.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from tensordict import TensorDict
from torch import nn

from rsl_rl.modules import ActorCritic


def _linear_indices(state_dict: dict, prefix: str) -> list[int]:
    return sorted(
        int(key.split(".")[1])
        for key in state_dict
        if key.startswith(prefix) and key.endswith(".weight") and key.count(".") == 2
    )


def _mlp_dims(state_dict: dict, prefix: str) -> tuple[int, int, list[int]]:
    indices = _linear_indices(state_dict, prefix)
    if not indices:
        raise ValueError(f"No {prefix}* layers in checkpoint")
    weights = [state_dict[f"{prefix}.{index}.weight"] for index in indices]
    input_dim = weights[0].shape[1]
    output_dim = weights[-1].shape[0]
    hidden_dims = [weight.shape[0] for weight in weights[:-1]]
    return input_dim, output_dim, hidden_dims


def build_policy(state_dict: dict, activation: str) -> ActorCritic:
    actor_obs_dim, action_dim, actor_hidden = _mlp_dims(state_dict, "actor")
    critic_obs_dim, _, critic_hidden = _mlp_dims(state_dict, "critic")
    # Different observation groups may have different widths; use one dummy per group.
    dummy = TensorDict(
        {"policy": torch.zeros(1, actor_obs_dim), "critic": torch.zeros(1, critic_obs_dim)}, batch_size=[1]
    )
    policy = ActorCritic(
        obs=dummy,
        obs_groups={"policy": ["policy"], "critic": ["critic"]},
        num_actions=action_dim,
        actor_obs_normalization="actor_obs_normalizer._mean" in state_dict,
        critic_obs_normalization="critic_obs_normalizer._mean" in state_dict,
        actor_hidden_dims=actor_hidden,
        critic_hidden_dims=critic_hidden,
        activation=activation,
        init_noise_std=1.0,
        noise_std_type="log" if "log_std" in state_dict else "scalar",
    )
    policy.load_state_dict(state_dict, strict=True)
    policy.eval()
    return policy


class ActionClamp(nn.Module):
    def __init__(self, limit: float):
        super().__init__()
        self.limit = limit

    def forward(self, actions: torch.Tensor) -> torch.Tensor:
        return actions.clamp(-self.limit, self.limit)


def export(checkpoint: Path, output: Path, activation: str, clip_actions: float) -> None:
    checkpoint_data = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state_dict = checkpoint_data.get("model_state_dict", checkpoint_data)
    policy = build_policy(state_dict, activation)
    module = nn.Sequential(
        policy.actor_obs_normalizer, policy.actor, ActionClamp(clip_actions)
    ).eval()
    scripted = torch.jit.script(module)

    obs_dim = policy.actor[0].in_features
    with torch.inference_mode():
        for batch in (1, 7, 64):
            observations = torch.randn(batch, obs_dim) * 3.0
            reference = module(observations)
            compiled = scripted(observations)
            max_diff = (reference - compiled).abs().max().item()
            if not torch.isfinite(compiled).all():
                raise RuntimeError(f"Non-finite output for batch {batch}")
            if max_diff > 1e-6:
                raise RuntimeError(f"TorchScript mismatch {max_diff:.3e} for batch {batch}")
    output.parent.mkdir(parents=True, exist_ok=True)
    scripted.save(str(output))

    reloaded = torch.jit.load(str(output))
    with torch.inference_mode():
        sample = reloaded(torch.zeros(3, obs_dim))
    print(f"[INFO] actor obs dim: {obs_dim}")
    print(f"[INFO] action dim: {policy.actor[-1].out_features}")
    print(f"[INFO] action clamp: +/-{clip_actions}")
    print(f"[INFO] saved: {output}")
    print(f"[INFO] reloaded output shape: {tuple(sample.shape)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="RSL-RL checkpoint to export.")
    parser.add_argument("--output", type=Path, default=None, help="Destination .pt (default: next to checkpoint).")
    parser.add_argument("--activation", type=str, default="elu", help="Actor activation used during training.")
    parser.add_argument("--clip-actions", type=float, default=2.0, help="Action clamp used during training.")
    args = parser.parse_args()
    output = args.output or args.checkpoint.with_name("player_policy.pt")
    export(args.checkpoint.resolve(), output.resolve(), args.activation, args.clip_actions)


if __name__ == "__main__":
    main()
