"""Temporary diagnostic: inspect one reset of hit_move_widen."""

from __future__ import annotations

import argparse
import os
import sys

import h5py  # noqa: F401

from isaaclab.app import AppLauncher

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "rsl_rl"))

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="BadmintonLab-Game")
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(headless=True)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch
from isaaclab_tasks.utils.hydra import hydra_task_config

import badmintonlab_game.tasks  # noqa: F401
from badmintonlab_game.tasks.manager_based.badmintonlab_game.dual_agent_env_cfg import apply_stage


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg, _agent_cfg):
    apply_stage(env_cfg, "hit_move_widen")
    env_cfg.scene.num_envs = 8
    env_cfg.seed = 0
    env = gym.make(args_cli.task, cfg=env_cfg)
    raw = env.unwrapped
    env.reset()
    print("active_side", raw.active_side.tolist())
    print("initial_hitter", raw.initial_hitter.tolist())
    print("drag_est", raw.shuttle_drag_estimate.flatten().tolist())
    print("drag_true", raw._drag_k.flatten().tolist())
    print("serve_active", raw.serve_active.tolist())
    print("landing_target", raw._landing_target.tolist())
    print("intercept_target", raw._intercept_target.tolist())
    print("episode_start_xy", raw._episode_start_xy.tolist())
    for key, cache in getattr(raw, "_launch_pool_caches", {}).items():
        print(
            "pool",
            key.name,
            "target_x",
            key.target_x,
            "land_x",
            float(cache["landing"][:, 0].min()),
            float(cache["landing"][:, 0].max()),
            "intercept_x",
            float(cache["intercept"][:, 0].min()),
            float(cache["intercept"][:, 0].max()),
        )
    origins = raw.scene.env_origins[:, :2].unsqueeze(1)
    roots = torch.stack(
        [r.data.root_pos_w[:, :2] - origins[:, 0] for r in raw._robots], dim=1
    )
    print("roots", roots.tolist())
    print("joints0", raw._robots[0].data.joint_pos[:2, :8].tolist())
    print("joints1", raw._robots[1].data.joint_pos[:2, :8].tolist())
    actions = torch.zeros((raw.num_envs, 2 * raw.single_agent_action_dim), device=raw.device)
    for step in range(200):
        obs, rew, term, trunc, _ = env.step(actions)
        if step % 25 == 0:
            z = torch.stack([r.data.root_pos_w[:, 2] for r in raw._robots], dim=1)
            print("step", step, "z", z.tolist())
        if bool(term.any() or trunc.any()):
            print("reset at step", step, "term", term.tolist(), "trunc", trunc.tolist())
    origins = raw.scene.env_origins[:, :2].unsqueeze(1)
    roots = torch.stack(
        [r.data.root_pos_w[:, :2] - origins[:, 0] for r in raw._robots], dim=1
    )
    z = torch.stack([r.data.root_pos_w[:, 2] for r in raw._robots], dim=1)
    print("roots_after", roots.tolist())
    print("z_after", z.tolist())
    env.close()


main()
simulation_app.close()
