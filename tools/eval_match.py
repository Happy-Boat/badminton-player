"""Head-to-head evaluation in the official `play` environment.

Run it through ``run_play.bat`` so the play package shadows the training one:

    D:\\badminton\\run_play.bat D:\\badminton\\BadmintonLab-Game\\tools\\eval_match.py \
        --player0 D:\\badminton\\artifacts\\zero_policy.pt \
        --player1 D:\\badminton\\artifacts\\zero_policy.pt \
        --num_envs 4 --num_rallies 50

Both arguments may point at the same TorchScript file (shared policy).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--player0", required=True, help="TorchScript policy for player 0.")
parser.add_argument("--player1", required=True, help="TorchScript policy for player 1.")
parser.add_argument("--task", default="BadmintonLab-Game-Play", help="Registered evaluation task.")
parser.add_argument("--num_envs", type=int, default=4, help="Parallel courts.")
parser.add_argument("--num_rallies", type=int, default=100, help="Rallies per court.")
parser.add_argument("--seed", type=int, default=42, help="Random seed (-1 samples one).")
parser.add_argument("--max_steps", type=int, default=500_000, help="Safety cap on control steps.")
parser.add_argument("--output", type=Path, default=None, help="Optional JSON result path.")
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(headless=True)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch

from isaaclab.envs import ManagerBasedEnvCfg
from isaaclab_tasks.utils.hydra import hydra_task_config

import badmintonlab_game.tasks  # noqa: F401


def _load_policy(path: str, device: torch.device):
    policy = torch.jit.load(path, map_location=device)
    policy.eval()
    return policy


@hydra_task_config(args_cli.task, "")
def main(env_cfg: ManagerBasedEnvCfg, _agent_cfg):
    import random

    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = random.randint(0, 10000) if args_cli.seed == -1 else args_cli.seed
    if args_cli.device is not None:
        env_cfg.sim.device = args_cli.device

    env = gym.make(args_cli.task, cfg=env_cfg)
    raw = env.unwrapped
    device = raw.device
    n = raw.num_envs

    # Snapshot the terminated rally's last hitter before the environment resets it.
    snapshots: dict[str, torch.Tensor] = {}
    original_reset = raw._reset_idx

    def reset_with_snapshot(env_ids):
        snapshots["last_hitter"] = raw.last_hitter[env_ids].clone()
        snapshots["shuttle_local"] = (
            raw._shuttle.data.root_pos_w[env_ids] - raw.scene.env_origins[env_ids]
        ).clone()
        original_reset(env_ids)

    raw._reset_idx = reset_with_snapshot

    policy0 = _load_policy(args_cli.player0, device)
    policy1 = _load_policy(args_cli.player1, device)

    obs, _ = env.reset()
    rallies = torch.zeros(n, dtype=torch.long, device=device)
    score = torch.zeros((n, 2), dtype=torch.long, device=device)
    opener = raw.next_hitter.clone()
    rally_age = torch.zeros(n, dtype=torch.long, device=device)

    stats = Counter()
    rally_lengths: list[int] = []

    try:
        steps = 0
        start = time.perf_counter()
        while simulation_app.is_running() and steps < args_cli.max_steps:
            with torch.inference_mode():
                action0 = policy0(obs["player_0"]).to(device=device, dtype=torch.float32)
                action1 = policy1(obs["player_1"]).to(device=device, dtype=torch.float32)
                obs, extras = env.step(torch.cat((action0, action1), dim=-1))
            steps += 1
            rally_age += 1

            resolved = extras["rally_resolved"] & (rallies < args_cli.num_rallies)
            ids = resolved.nonzero(as_tuple=False).flatten()
            if ids.numel() > 0:
                winners = extras["rally_winner"][ids]
                openers = opener[ids]
                serve_faults = extras["serve_height_fault"][ids]
                double_hits = extras["double_hit_fault"][ids]
                last_hitters = snapshots.get("last_hitter")
                last_hitters = last_hitters.to(device) if last_hitters is not None else torch.full_like(winners, -2)
                lengths = rally_age[ids]

                for winner, open_hitter, serve_fault, double_hit, last_hitter, length in zip(
                    winners.tolist(),
                    openers.tolist(),
                    serve_faults.tolist(),
                    double_hits.tolist(),
                    last_hitters.tolist(),
                    lengths.tolist(),
                ):
                    stats["rallies"] += 1
                    stats["opener_wins"] += int(winner == open_hitter)
                    stats["opener_hits"] += int(last_hitter == open_hitter)
                    stats["opener_is_player0"] += int(open_hitter == 0)
                    stats["opener_is_player1"] += int(open_hitter == 1)
                    stats["serve_height_faults"] += int(serve_fault)
                    stats["double_hit_faults"] += int(double_hit)
                    stats["opener_faults"] += int((serve_fault or double_hit) and winner != open_hitter)
                    stats["no_hit_rallies"] += int(last_hitter < 0)
                    stats["hitter_lost_after_hit"] += int(last_hitter >= 0 and winner == 1 - last_hitter)
                    stats["rally_steps"] += length
                    rally_lengths.append(length)

                valid = winners >= 0
                score[ids[valid], winners[valid]] += 1
                rallies[ids] += 1
                rally_age[ids] = 0
                opener[ids] = raw.next_hitter[ids]

            if bool((rallies >= args_cli.num_rallies).all()):
                break
    finally:
        env.close()

    elapsed = time.perf_counter() - start
    total = int(score.sum().item())
    summary = {
        "rallies": int(stats["rallies"]),
        "score_player0": int(score[:, 0].sum().item()),
        "score_player1": int(score[:, 1].sum().item()),
        "player0_point_rate": float(score[:, 0].sum().item() / max(total, 1)),
        "opener_point_rate": float(stats["opener_wins"] / max(stats["rallies"], 1)),
        "opener_hit_rate": float(stats["opener_hits"] / max(stats["rallies"], 1)),
        "opener_fault_rate": float(stats["opener_faults"] / max(stats["rallies"], 1)),
        "opener_player0_fraction": float(stats["opener_is_player0"] / max(stats["rallies"], 1)),
        "serve_height_fault_rate": float(stats["serve_height_faults"] / max(stats["rallies"], 1)),
        "double_hit_rate": float(stats["double_hit_faults"] / max(stats["rallies"], 1)),
        "no_hit_rally_rate": float(stats["no_hit_rallies"] / max(stats["rallies"], 1)),
        "hitter_lost_after_hit_rate": float(stats["hitter_lost_after_hit"] / max(stats["rallies"], 1)),
        "mean_rally_steps": float(stats["rally_steps"] / max(stats["rallies"], 1)),
        "mean_rally_seconds": float(stats["rally_steps"] / max(stats["rallies"], 1) * raw.step_dt),
        "control_steps": steps,
        "wall_seconds": elapsed,
        "steps_per_second": float(steps / max(elapsed, 1e-9)),
        "seed": env_cfg.seed,
        "num_envs": n,
        "num_rallies": args_cli.num_rallies,
    }
    print(json.dumps(summary, indent=2))
    if args_cli.output is not None:
        args_cli.output.parent.mkdir(parents=True, exist_ok=True)
        args_cli.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"[INFO] wrote {args_cli.output}")


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
