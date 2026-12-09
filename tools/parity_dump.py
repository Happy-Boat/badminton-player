"""Dump a deterministic zero-action rollout for training/evaluation parity checks.

Run once with each package, then compare the two JSON files:

    D:\\badminton\\run_train.bat D:\\badminton\\BadmintonLab-Game\\tools\\parity_dump.py \
        --package train --output D:\\badminton\\artifacts\\parity_train.json
    D:\\badminton\\run_play.bat D:\\badminton\\BadmintonLab-Game\\tools\\parity_dump.py \
        --package play --output D:\\badminton\\artifacts\\parity_play.json
    python tools/parity_compare.py D:\\badminton\\artifacts\\parity_train.json \
        D:\\badminton\\artifacts\\parity_play.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--package", choices=("train", "play"), required=True)
parser.add_argument("--steps", type=int, default=300)
parser.add_argument("--seed", type=int, default=7)
parser.add_argument("--stage", type=str, default="selfplay")
parser.add_argument("--no-dr", action="store_true", help="Disable drag randomization for an exact comparison.")
parser.add_argument("--output", type=Path, default=None)
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(headless=True)
args_cli, _ = parser.parse_known_args()
sys.argv = [sys.argv[0]]
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch

import badmintonlab_game.tasks  # noqa: F401


def main() -> None:
    from isaaclab_tasks.utils.hydra import hydra_task_config

    task = "BadmintonLab-Game" if args_cli.package == "train" else "BadmintonLab-Game-Play"

    @hydra_task_config(task, "")
    def run(env_cfg, _agent_cfg):
        if args_cli.package == "train":
            from badmintonlab_game.tasks.manager_based.badmintonlab_game.dual_agent_env_cfg import apply_stage

            apply_stage(env_cfg, args_cli.stage)
            if args_cli.no_dr:
                env_cfg.drag_randomization_scale = 0.0
        env_cfg.scene.num_envs = 1
        env_cfg.seed = args_cli.seed
        env = gym.make(task, cfg=env_cfg)
        raw = env.unwrapped
        obs, _ = env.reset()
        action_dim = raw.action_manager.get_term("player_0").action_dim
        action = torch.zeros((1, 2 * action_dim), device=raw.device)
        records = []
        for step in range(args_cli.steps):
            out = env.step(action)
            if len(out) == 5:
                obs, _, terminated, truncated, extras = out
            else:
                obs, extras = out
                terminated = truncated = None
            shuttle = raw._shuttle.data.root_pos_w[0] - raw.scene.env_origins[0]
            records.append(
                {
                    "step": step,
                    "shuttle": [round(float(v), 6) for v in shuttle.tolist()],
                    "last_hitter": int(raw.last_hitter[0]),
                    "next_hitter": int(raw.next_hitter[0]),
                    "resolved": bool(extras.get("rally_resolved", torch.zeros(1, dtype=torch.bool))[0]),
                    "winner": int(extras.get("rally_winner", torch.full((1,), -1))[0]),
                    "serve_fault": bool(extras.get("serve_height_fault", torch.zeros(1, dtype=torch.bool))[0]),
                    "double_hit": bool(extras.get("double_hit_fault", torch.zeros(1, dtype=torch.bool))[0]),
                    "obs_shape": list(obs["player_0"].shape),
                    "episode_length": int(raw.episode_length_buf[0]) if hasattr(raw, "episode_length_buf") else -1,
                }
            )
        env.close()
        payload = {
            "package": args_cli.package,
            "task": task,
            "seed": args_cli.seed,
            "obs_dim": int(obs["player_0"].shape[-1]),
            "action_dim": int(action_dim),
            "records": records,
        }
        output = args_cli.output or Path(f"parity_{args_cli.package}.json")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(payload), encoding="utf-8")
        print(f"[INFO] wrote {output}: obs_dim={payload['obs_dim']} action_dim={payload['action_dim']}")

    run()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
