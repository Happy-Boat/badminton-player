"""Probe: coordinated multi-joint swing on the official serve drop.

8 variants = joint combo x swing-start step (50 Hz).  Each row applies a
constant action (amp 1.0) on the listed joints from ``start`` onward; the arm
sweeps through the contact zone and settles.  Reports per variant: closest
ball-racket distance, canonical forward racket speed while the ball crosses
0.9-1.1 m, legal-hit rate, post-hit shuttle velocity, landing x, crossed-net.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(r"D:/badminton/BadmintonLab-Game")
sys.path.insert(0, str(ROOT / "scripts" / "rsl_rl"))

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--stage", default="serve_rally")
parser.add_argument("--steps", type=int, default=80)
parser.add_argument("--amp", type=float, default=1.0)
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

# (label, start_step, {joint: sign})
VARIANTS = [
    ("RSP+ REP+ t10", 10, {"Right_Shoulder_Pitch": 1.0, "Right_Elbow_Pitch": 1.0}),
    ("RSP+ REP+ t14", 14, {"Right_Shoulder_Pitch": 1.0, "Right_Elbow_Pitch": 1.0}),
    ("RSP+ REP+ t18", 18, {"Right_Shoulder_Pitch": 1.0, "Right_Elbow_Pitch": 1.0}),
    ("RSP+ REP+ t22", 22, {"Right_Shoulder_Pitch": 1.0, "Right_Elbow_Pitch": 1.0}),
    ("RSP+ REP- t14", 14, {"Right_Shoulder_Pitch": 1.0, "Right_Elbow_Pitch": -1.0}),
    ("RSP+ REP+ REY+ t14", 14, {"Right_Shoulder_Pitch": 1.0, "Right_Elbow_Pitch": 1.0, "Right_Elbow_Yaw": 1.0}),
    ("RSP+ REP+ Waist+ t14", 14, {"Right_Shoulder_Pitch": 1.0, "Right_Elbow_Pitch": 1.0, "Waist": 1.0}),
    ("RSP+ REP+ Waist+ t18", 18, {"Right_Shoulder_Pitch": 1.0, "Right_Elbow_Pitch": 1.0, "Waist": 1.0}),
]


@hydra_task_config("BadmintonLab-Game", "rsl_rl_cfg_entry_point")
def main(env_cfg, _agent_cfg):
    apply_stage(env_cfg, args_cli.stage)
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = 0
    env_cfg.shuttle_mode_probs = (0.0, 0.0, 1.0)
    env = gym.make("BadmintonLab-Game", cfg=env_cfg)
    raw = env.unwrapped
    env.reset()
    dim = raw.single_agent_action_dim
    n = raw.num_envs
    names = list(raw._robots[0].joint_names)
    origins = raw.scene.env_origins
    serve = raw.serve_active.bool()
    server = raw.serve_server

    rows = serve.nonzero(as_tuple=False).flatten()
    assign = {r: k for k, r in enumerate(rows.tolist())}
    print(f"[SERVE ROWS] {len(assign)}/{n}; variants={len(VARIANTS)}")

    max_fwd = torch.zeros(n, device=raw.device)
    win_fwd = torch.zeros(n, device=raw.device)
    min_dist = torch.full((n,), 9.9, device=raw.device)
    hit_any = torch.zeros(n, dtype=torch.bool, device=raw.device)
    hit_h = torch.zeros(n, device=raw.device)
    ball_v_after = torch.zeros((n, 3), device=raw.device)
    prev_hit = torch.zeros(n, dtype=torch.bool, device=raw.device)

    for step in range(args_cli.steps):
        act = torch.zeros((n, 2, dim), device=raw.device)
        for r, v in assign.items():
            if v >= len(VARIANTS):
                continue
            label, start, joints = VARIANTS[v]
            if step >= start:
                side = int(server[r])
                for jn, sgn in joints.items():
                    act[r, side, names.index(jn)] = args_cli.amp * sgn
        env.step(act.view(n, -1))

        for side in (0, 1):
            robot = raw._robots[side]
            sign = 1.0 if side == 0 else -1.0
            sweet = robot.data.body_pos_w[:, raw._sweet_spot_ids[side]] - origins
            vel = robot.data.body_lin_vel_w[:, raw._sweet_spot_ids[side]]
            ball = raw._shuttle.data.root_pos_w - origins
            is_row = torch.tensor(
                [r in assign and int(server[r]) == side for r in range(n)], device=raw.device
            )
            d = torch.linalg.norm(ball - sweet, dim=-1)
            min_dist = torch.where(is_row & (d < min_dist), d, min_dist)
            fwd = sign * vel[:, 0]
            max_fwd = torch.where(is_row & (fwd > max_fwd), fwd, max_fwd)
            near = is_row & (ball[:, 2] > 0.9) & (ball[:, 2] < 1.1)
            win_fwd = torch.where(near & (fwd > win_fwd), fwd, win_fwd)
            hit = raw.just_hit[:, side] & is_row
            new = hit & ~prev_hit
            if bool(new.any()):
                bv = raw._shuttle.data.root_lin_vel_w
                ball_v_after[new] = bv[new]
                hit_h[new] = (raw._shuttle.data.root_pos_w - origins)[new, 2]
                hit_any |= new
            prev_hit = hit

    ball = raw._shuttle.data.root_pos_w - origins
    print(f"\n{'variant':26s} {'minD':>5s} {'maxFwd':>7s} {'winFwd':>7s} {'hit':>4s} {'hitH':>5s} {'ballVx':>7s} {'ballVz':>7s} {'landX':>7s}")
    for v, (label, start, joints) in enumerate(VARIANTS):
        rr = [r for r, vv in assign.items() if vv == v]
        if not rr:
            continue
        side = int(server[rr[0]])
        sign = 1.0 if side == 0 else -1.0
        t = torch.tensor(rr, device=raw.device)
        print(
            f"{label:26s} {min_dist[t].mean().item():5.2f}"
            f" {max_fwd[t].mean().item():7.2f} {win_fwd[t].mean().item():7.2f}"
            f" {hit_any[t].float().mean().item():4.1f} {hit_h[t].mean().item():5.2f}"
            f" {sign*ball_v_after[t,0].mean().item():7.2f} {ball_v_after[t,2].mean().item():7.2f}"
            f" {sign*ball[t,0].mean().item():7.2f}"
        )


if __name__ == "__main__":
    main()
    # Isaac Sim's Kit shutdown hangs (Recursive unloadAllPlugins) -- hard-exit
    # so probes always terminate and release the GPU immediately.
    import os
    os._exit(0)