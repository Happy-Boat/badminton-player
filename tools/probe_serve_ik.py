"""Probe: in-sim random search for a serve pose (sweet spot on the drop line +
forward-up face normal), then verify the bounce.

16 envs hold different poses in parallel (all serve rows, official 2.20 m
drop).  Each round: sample poses around READY (5 arm/waist joints, bounded by
joint limits), drive the PD loop for ``settle`` steps, measure
  err_pos  = |sweet - (-2.55, 0, clamp(z, 0.75, 1.10))|        (canonical)
  err_norm = angle between face normal and (0.7, 0, 0.7)
and keep the best.  At the end the best pose is re-applied and the shuttle
result (hit, contact height, ball velocity, landing) is printed.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

ROOT = Path(r"D:/badminton/BadmintonLab-Game")
sys.path.insert(0, str(ROOT / "scripts" / "rsl_rl"))

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--stage", default="serve_rally")
parser.add_argument("--rounds", type=int, default=40)
parser.add_argument("--settle", type=int, default=9)
parser.add_argument("--sigma", type=float, default=0.5)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch
from isaaclab.utils.math import quat_apply
from isaaclab_tasks.utils.hydra import hydra_task_config

import badmintonlab_game.tasks  # noqa: F401
from badmintonlab_game.tasks.manager_based.badmintonlab_game.dual_agent_env_cfg import apply_stage
from badmintonlab_game.tasks.manager_based.badmintonlab_game.mdp.events import _SERVE_READY_ARM

JOINTS = ["Waist", "Right_Shoulder_Pitch", "Right_Shoulder_Roll", "Right_Elbow_Pitch", "Right_Elbow_Yaw"]
TARGET_NORMAL = torch.tensor([0.7, 0.0, 0.7])
DROP = torch.tensor([-2.55, 0.0])


@hydra_task_config("BadmintonLab-Game", "rsl_rl_cfg_entry_point")
def main(env_cfg, _agent_cfg):
    apply_stage(env_cfg, args_cli.stage)
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = 0
    env_cfg.shuttle_mode_probs = (0.0, 0.0, 1.0)
    env_cfg.episode_length_s = 1000.0
    env = gym.make("BadmintonLab-Game", cfg=env_cfg)
    raw = env.unwrapped
    env.reset()
    dim = raw.single_agent_action_dim
    n = raw.num_envs
    names = list(raw._robots[0].joint_names)
    origins = raw.scene.env_origins
    default = raw._robots[0].data.default_joint_pos[0]
    term = raw.action_manager.get_term("player_0")
    scale = term._scale
    if not torch.is_tensor(scale):
        scale = torch.full((dim,), float(scale), device=raw.device)
    scale = scale.to(raw.device).reshape(-1)
    if scale.numel() == 1:
        scale = scale.expand(dim)

    limits = raw._robots[0].data.soft_joint_pos_limits[0]
    idx = [names.index(j) for j in JOINTS]
    lo = limits[idx, 0]
    hi = limits[idx, 1]
    base = torch.tensor([float(_SERVE_READY_ARM[j]) for j in JOINTS], device=raw.device)

    def bias_from_pose(pose: torch.Tensor) -> torch.Tensor:
        b = torch.zeros(dim, device=raw.device)
        for k, j in enumerate(idx):
            b[j] = (pose[k] - default[j]) / max(scale[j].item(), 1e-6)
        return b

    best = {"score": 1e9, "pose": None, "pos": None, "normal": None}
    normal_t = (TARGET_NORMAL / TARGET_NORMAL.norm()).to(raw.device)
    drop_t = DROP.to(raw.device)
    for rnd in range(args_cli.rounds):
        if best["pose"] is None:
            poses = base.unsqueeze(0).repeat(n, 1)
            poses += torch.randn((n, len(JOINTS)), device=raw.device) * args_cli.sigma
        else:
            poses = best["pose"].unsqueeze(0).repeat(n, 1)
            poses += torch.randn((n, len(JOINTS)), device=raw.device) * args_cli.sigma * (0.9 ** rnd)
        poses = torch.max(torch.min(poses, hi), lo)
        for _ in range(args_cli.settle):
            act = torch.zeros((n, 2, dim), device=raw.device)
            for i in range(n):
                act[i, int(raw.serve_server[i])] = bias_from_pose(poses[i])
            env.step(act.view(n, -1))
        for side in (0, 1):
            robot = raw._robots[side]
            sign = 1.0 if side == 0 else -1.0
            sweet = robot.data.body_pos_w[:, raw._sweet_spot_ids[side]] - origins
            quat = robot.data.body_quat_w[:, raw._sweet_spot_ids[side]]
            axis = torch.zeros((n, 3), device=raw.device)
            axis[:, 0] = 1.0
            normal = quat_apply(quat, axis)
            normal[:, 0] *= sign
            normal[:, 1] *= sign
            sweet_c = sweet.clone()
            sweet_c[:, 0] *= sign
            sweet_c[:, 1] *= sign
            zc = sweet_c[:, 2].clamp(0.75, 1.10)
            err_pos = torch.linalg.norm(sweet_c[:, :2] - drop_t, dim=-1) + (sweet_c[:, 2] - zc).abs()
            err_norm = (normal - normal_t).norm(dim=-1)
            score = err_pos + 1.5 * err_norm
            j = int(score.argmin())
            if float(score[j]) < best["score"]:
                best.update(
                    score=float(score[j]),
                    pose=poses[j].clone(),
                    pos=sweet_c[j].clone(),
                    normal=normal[j].clone(),
                )
        if rnd % 10 == 9:
            b = best
            print(
                f"[round {rnd+1}] best score={b['score']:.3f} pos=({b['pos'][0]:+.2f},{b['pos'][1]:+.2f},{b['pos'][2]:.2f})"
                f" normal=({b['normal'][0]:+.2f},{b['normal'][1]:+.2f},{b['normal'][2]:+.2f})",
                flush=True,
            )

    b = best
    print(
        f"\n[BEST] score={b['score']:.3f} pos=({b['pos'][0]:+.2f},{b['pos'][1]:+.2f},{b['pos'][2]:.2f})"
        f" normal=({b['normal'][0]:+.2f},{b['normal'][1]:+.2f},{b['normal'][2]:+.2f})"
    )
    print("[BEST POSE] " + ", ".join(f"{j}={float(v):+.3f}" for j, v in zip(JOINTS, b["pose"])))

    # Verify bounce: hold the best pose through a fresh fall, report shuttle outcome
    env.reset()
    hit_any = torch.zeros(n, dtype=torch.bool, device=raw.device)
    hit_h = torch.zeros(n, device=raw.device)
    bv_after = torch.zeros((n, 3), device=raw.device)
    prev = torch.zeros(n, dtype=torch.bool, device=raw.device)
    for step in range(70):
        act = torch.zeros((n, 2, dim), device=raw.device)
        for i in range(n):
            act[i, int(raw.serve_server[i])] = bias_from_pose(b["pose"])
        env.step(act.view(n, -1))
        for side in (0, 1):
            hit = raw.just_hit[:, side]
            new = hit & ~prev
            if bool(new.any()):
                bv = raw._shuttle.data.root_lin_vel_w
                bv_after[new] = bv[new]
                hit_h[new] = (raw._shuttle.data.root_pos_w - origins)[new, 2]
                hit_any |= new
            prev = hit
    for side in (0, 1):
        rows = (raw.serve_server == side) & raw.serve_active
        if bool(rows.any()):
            sign = 1.0 if side == 0 else -1.0
            ball = raw._shuttle.data.root_pos_w - origins
            print(
                f"[VERIFY side{side}] hit={hit_any[rows].float().mean():.2f}"
                f" hitH={hit_h[rows].mean():.2f}"
                f" ballVx={sign*bv_after[rows,0].mean():+.2f} ballVz={bv_after[rows,2].mean():+.2f}"
                f" landX={sign*ball[rows,0].mean():+.2f}"
            )


if __name__ == "__main__":
    main()
    # Isaac Sim's Kit shutdown hangs (Recursive unloadAllPlugins) -- hard-exit
    # so probes always terminate and release the GPU immediately.
    import os
    os._exit(0)