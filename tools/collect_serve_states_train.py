"""Collect post-contact serve states in the training environment."""

import argparse
import sys
from pathlib import Path

ROOT = Path(r"D:/badminton/BadmintonLab-Game")
sys.path.insert(0, str(ROOT / "scripts" / "rsl_rl"))

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--max_steps", type=int, default=4000)
parser.add_argument("--max_samples", type=int, default=512)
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
    apply_stage(env_cfg, "serve_bridge")
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = 42
    env_cfg.freeze_passive = True
    env_cfg.single_side = True
    env_cfg.passive_action_scale = 0.0
    env_cfg.episode_length_s = 4.0
    env_cfg.curriculum_unlock_all = False
    env_cfg.curriculum_plan = [
        {
            "name": "official_serve",
            "serve": True,
            "serve_absolute": True,
            "serve_drop_x": -2.55,
            "serve_drop_z": 2.20,
            "serve_spawn_x": (3.0, 3.7),
            "shots": [],
            "gate_return": 0.0,
            "gate_fall": 1.0,
            "gate_serve": 0.0,
        }
    ]
    env = gym.make("BadmintonLab-Game", cfg=env_cfg)
    raw = env.unwrapped
    policy = torch.jit.load(str(args_cli.checkpoint), map_location=raw.device).eval()
    obs, _ = env.reset()
    samples = []
    for _ in range(args_cli.max_steps):
        with torch.inference_mode():
            flat = policy(torch.cat((raw.obs_buf["player_0"], raw.obs_buf["player_1"]), dim=0))
            court = raw.num_envs
            actions = torch.cat((flat[:court], flat[court:]), dim=-1)
            prev_last = raw.last_hitter.clone()
            obs, _, _, _, _ = env.step(actions)
        first = raw.just_hit.any(dim=1) & (prev_last < 0)
        rows = first.nonzero(as_tuple=False).flatten()
        if rows.numel() == 0:
            continue
        side = raw.just_hit[rows].float().argmax(dim=1)
        origin = raw.scene.env_origins[rows]
        local = raw._shuttle.data.root_pos_w[rows] - origin
        quat = raw._shuttle.data.root_quat_w[rows]
        lin = raw._shuttle.data.root_lin_vel_w[rows]
        ang = raw._shuttle.data.root_ang_vel_w[rows]
        mirror = torch.where(side == 0, torch.ones_like(local[:, 0]), -torch.ones_like(local[:, 0]))
        local[:, 0] *= mirror
        local[:, 1] *= mirror
        lin[:, 0] *= mirror
        lin[:, 1] *= mirror
        ang[:, 0] *= mirror
        ang[:, 1] *= mirror
        legal = local[:, 2] <= raw.cfg.max_serve_height
        for i in range(rows.numel()):
            if bool(legal[i]):
                samples.append(torch.cat((local[i], quat[i], lin[i], ang[i])).cpu())
        if len(samples) >= args_cli.max_samples:
            break
    states = torch.stack(samples[: args_cli.max_samples])
    args_cli.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": states}, args_cli.output)
    print(f"[INFO] collected {states.shape[0]} serve states -> {args_cli.output}", flush=True)


if __name__ == "__main__":
    main()
    import os
    os._exit(0)
