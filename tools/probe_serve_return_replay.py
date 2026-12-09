"""Step-by-step probe of the post-serve replay receiver environment."""

import argparse
import sys
from pathlib import Path

ROOT = Path(r"D:/badminton/BadmintonLab-Game")
sys.path.insert(0, str(ROOT / "scripts" / "rsl_rl"))

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--policy", type=Path, required=True)
parser.add_argument("--data", type=Path, required=True)
parser.add_argument("--steps", type=int, default=120)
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
    apply_stage(env_cfg, "serve_return")
    env_cfg.scene.num_envs = 1
    env_cfg.seed = 0
    env_cfg.serve_return_replay_path = str(args_cli.data)
    env = gym.make("BadmintonLab-Game", cfg=env_cfg)
    raw = env.unwrapped
    policy = torch.jit.load(str(args_cli.policy), map_location=raw.device).eval()
    obs, _ = env.reset()
    for step in range(args_cli.steps):
        with torch.inference_mode():
            flat = policy(torch.cat((raw.obs_buf["player_0"], raw.obs_buf["player_1"]), dim=0))
            action = torch.cat((flat[:1], flat[1:]), dim=-1)
            obs, _, term, trunc, _ = env.step(action)
        side = int(raw.active_side[0])
        robot = raw._robots[max(side, 0)]
        sweet = robot.data.body_pos_w[0, raw._sweet_spot_ids[max(side, 0)]] - raw.scene.env_origins[0]
        ball = raw._shuttle.data.root_pos_w[0] - raw.scene.env_origins[0]
        vel = raw._shuttle.data.root_lin_vel_w[0]
        print(
            f"{step:03d} side={side} ball=({ball[0]:+.2f},{ball[1]:+.2f},{ball[2]:+.2f}) "
            f"v=({vel[0]:+.2f},{vel[1]:+.2f},{vel[2]:+.2f}) "
            f"sweet=({sweet[0]:+.2f},{sweet[1]:+.2f},{sweet[2]:+.2f}) "
            f"dist={(ball-sweet).norm().item():.3f} hit={raw.just_hit.tolist()} "
            f"last={raw.last_hitter.tolist()} next={raw.next_hitter.tolist()} "
            f"resolved={bool((term|trunc)[0])}",
            flush=True,
        )
        if bool((term | trunc)[0]):
            break
    print(f"[SUMMARY] hits={raw.hit_count.tolist()} resolved={bool(raw.rally_resolved[0])}", flush=True)


if __name__ == "__main__":
    main()
    import os
    os._exit(0)
