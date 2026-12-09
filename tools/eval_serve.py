"""Deterministic evaluation of the opening serve in the eval-aligned geometry.

Runs only the assignment's opening (a stationary drop at (-2.55, 0, 2.20) above
the server's half, server reset in the evaluator's mid-court box |x| in
[3.00, 3.70], |y| <= 0.3885 by default) with the submitted TorchScript actor,
and reports the numbers the report needs:

    contact      fraction of openings where the racket touched the shuttle
    legal        fraction where the contact height was <= 1.15 m
    crossed      fraction where the shuttle crossed the net plane
    success      fraction that crossed *and* landed inside the opponent court
    height       mean contact height (m)
    landing_x    mean landing x in the receiver's half (positive = deep)

The environment is ``serve_rally`` with the curriculum plan replaced by the
single official serve level, so this measures exactly the opening the play
harness resets to.

Usage:
    python tools/eval_serve.py --policy artifacts/player_policy_XXXX.pt \
        --num_envs 32 --episodes 512 --output artifacts/eval_serve.json
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(r"D:/badminton/BadmintonLab-Game")
sys.path.insert(0, str(ROOT / "scripts" / "rsl_rl"))

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--policy", type=Path, required=True, help="TorchScript actor.")
parser.add_argument("--num_envs", type=int, default=32)
parser.add_argument("--episodes", type=int, default=512, help="Serve openings to average.")
parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / "eval_serve.json")
parser.add_argument("--stage", default="serve_rally")
# Server spawn envelope, as distance from the net (``serve_spawn_x``) and
# lateral offset (``serve_spawn_y``).  The defaults are the evaluator's
# mid-court box; pass the training band of a checkpoint to see how much of its
# contact rate was geometry rather than skill.
parser.add_argument("--serve_spawn_x", type=float, nargs=2, default=(3.00, 3.70))
parser.add_argument("--serve_spawn_y", type=float, nargs=2, default=(-0.3885, 0.3885))
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch
from isaaclab_tasks.utils.hydra import hydra_task_config

import badmintonlab_game.tasks  # noqa: F401
from badmintonlab_game.tasks.manager_based.badmintonlab_game.dual_agent_env_cfg import apply_stage


@hydra_task_config("BadmintonLab-Game", "rsl_rl_cfg_entry_point")
def main(env_cfg, _agent_cfg):
    apply_stage(env_cfg, args_cli.stage)
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = 42
    # Only the official serve level: no ball-machine levels in the batch.
    env_cfg.curriculum_unlock_all = False
    env_cfg.serve_spawn_x = tuple(args_cli.serve_spawn_x)
    env_cfg.serve_spawn_y = tuple(args_cli.serve_spawn_y)
    env_cfg.curriculum_plan = [
        {
            "name": "eval_serve",
            "serve": True,
            "serve_absolute": True,
            "serve_drop_x": -2.55,
            "serve_drop_z": 2.20,
            "serve_spawn_x": tuple(args_cli.serve_spawn_x),
            "shots": [],
            "gate_return": 0.0,
            "gate_fall": 1.0,
            "gate_serve": 0.0,
        }
    ]
    env_cfg.curriculum_enabled = True
    env_cfg.curriculum_return_targets = (0.0,)
    env_cfg.curriculum_fall_targets = (1.0,)
    env_cfg.curriculum_state_path = None
    env = gym.make("BadmintonLab-Game", cfg=env_cfg)
    raw = env.unwrapped

    policy = torch.jit.load(str(args_cli.policy), map_location=raw.device).eval()

    totals = {
        "openings": 0,
        "contact": 0,
        "legal": 0,
        "crossed": 0,
        "success": 0,
        "height_sum": 0.0,
        "height_n": 0,
        "landing_x_sum": 0.0,
        "landing_n": 0,
        "net_fault": 0,
        "out_fault": 0,
        "short": 0,
    }
    episodes = 0
    obs, _ = env.reset()
    while episodes < args_cli.episodes:
        with torch.no_grad():
            flat = policy(
                torch.cat((raw.obs_buf["player_0"], raw.obs_buf["player_1"]), dim=0)
            )
        court = raw.num_envs
        action = torch.cat((flat[:court], flat[court:]), dim=-1)
        obs, _, terminated, truncated, info = env.step(action)
        done = (terminated | truncated).nonzero(as_tuple=False).flatten()
        if done.numel() == 0:
            continue
        final = info["serve_final"]
        episodes += int(done.numel())
        valid = final["active"] & (final["server"] >= 0)
        if not bool(valid.any()):
            continue
        server = final["server"][valid]
        hit_count = final["hit_count"][valid]
        n = int(server.numel())
        totals["openings"] += n
        hits = hit_count.gather(1, server.view(-1, 1)).squeeze(1) > 0
        totals["contact"] += int(hits.sum())
        legal = final["hit_legal"][valid].gather(1, server.view(-1, 1)).squeeze(1)
        totals["legal"] += int(legal.sum())
        crossed = final["success"][valid]
        totals["crossed"] += int(crossed.sum())
        winner = final["winner"][valid]
        won_as_server = winner == server
        landed = final["landed"][valid]
        totals["success"] += int((crossed & won_as_server & landed).sum())
        height = final["height"][valid].gather(1, server.view(-1, 1)).squeeze(1)
        known = hits & (height > 0.0)
        totals["height_sum"] += float(height[known].sum())
        totals["height_n"] += int(known.sum())
        local = final["landing_local"][valid]
        sign = torch.where(server == 0, 1.0, -1.0)
        landing_x = sign * local[:, 0]
        totals["landing_x_sum"] += float(landing_x[landed].sum())
        totals["landing_n"] += int(landed.sum())
        totals["net_fault"] += int((final["net_fault"][valid] & hits).sum())
        totals["out_fault"] += int((final["out_fault"][valid] & hits).sum())
        totals["short"] += int((landed & ~won_as_server).sum())

    n = max(totals["openings"], 1)
    summary = {
        "at": datetime.now().isoformat(timespec="seconds"),
        "policy": str(args_cli.policy),
        "num_envs": args_cli.num_envs,
        "serve_spawn_x": list(args_cli.serve_spawn_x),
        "serve_spawn_y": list(args_cli.serve_spawn_y),
        "openings": totals["openings"],
        "contact_rate": totals["contact"] / n,
        "legal_rate": totals["legal"] / n,
        "crossed_rate": totals["crossed"] / n,
        "success_rate": totals["success"] / n,
        "contact_height_mean": (
            totals["height_sum"] / totals["height_n"] if totals["height_n"] else None
        ),
        "landing_x_mean": (
            totals["landing_x_sum"] / totals["landing_n"] if totals["landing_n"] else None
        ),
        "net_fault_rate": totals["net_fault"] / n,
        "out_fault_rate": totals["out_fault"] / n,
        "server_lost_landing_rate": totals["short"] / n,
    }
    args_cli.output.parent.mkdir(parents=True, exist_ok=True)
    args_cli.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
    import os
    os._exit(0)
