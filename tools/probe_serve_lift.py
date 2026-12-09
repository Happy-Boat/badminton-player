"""Probe: big-amplitude lift swing (挑球) on the serve drop.

Two-stage: while the ball is above ``z_start`` the arm is blended toward a low
wind-up pose (arm down/back, elbow flexed); below it toward a high extended
pose -- a low-to-high lift through the drop point.  Weight 1.0.  Reports
min distance, legal hit, contact height, post-hit shuttle velocity, landing,
and the peak UPWARD racket speed while the ball is in 0.9-1.1 m.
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
parser.add_argument("--steps", type=int, default=70)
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
from badmintonlab_game.tasks.manager_based.badmintonlab_game.mdp.events import _SERVE_READY_ARM

# (label, windup offsets, sweep offsets, trigger z)
VARIANTS = [
    ("liftA z1.7", {"Right_Shoulder_Pitch": -0.6, "Right_Elbow_Pitch": -0.9, "Waist": -0.3},
     {"Right_Shoulder_Pitch": 0.5, "Right_Elbow_Pitch": 0.1, "Waist": 0.1}, 1.7),
    ("liftA z1.5", {"Right_Shoulder_Pitch": -0.6, "Right_Elbow_Pitch": -0.9, "Waist": -0.3},
     {"Right_Shoulder_Pitch": 0.5, "Right_Elbow_Pitch": 0.1, "Waist": 0.1}, 1.5),
    ("liftB z1.7", {"Right_Shoulder_Pitch": -0.8, "Right_Elbow_Pitch": -1.2, "Waist": -0.4},
     {"Right_Shoulder_Pitch": 0.6, "Right_Elbow_Pitch": 0.2, "Waist": 0.2}, 1.7),
    ("liftB z1.5", {"Right_Shoulder_Pitch": -0.8, "Right_Elbow_Pitch": -1.2, "Waist": -0.4},
     {"Right_Shoulder_Pitch": 0.6, "Right_Elbow_Pitch": 0.2, "Waist": 0.2}, 1.5),
    ("liftC z1.9", {"Right_Shoulder_Pitch": -0.6, "Right_Elbow_Pitch": -0.9},
     {"Right_Shoulder_Pitch": 0.5, "Right_Elbow_Pitch": 0.0}, 1.9),
    ("liftC z1.3", {"Right_Shoulder_Pitch": -0.6, "Right_Elbow_Pitch": -0.9},
     {"Right_Shoulder_Pitch": 0.5, "Right_Elbow_Pitch": 0.0}, 1.3),
    ("liftD z1.5", {"Right_Elbow_Pitch": -1.4, "Right_Shoulder_Pitch": -0.4},
     {"Right_Elbow_Pitch": 0.2, "Right_Shoulder_Pitch": 0.4}, 1.5),
    ("liftD z1.3", {"Right_Elbow_Pitch": -1.4, "Right_Shoulder_Pitch": -0.4},
     {"Right_Elbow_Pitch": 0.2, "Right_Shoulder_Pitch": 0.4}, 1.3),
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
    default = raw._robots[0].data.default_joint_pos[0]
    term = raw.action_manager.get_term("player_0")
    scale = term._scale
    if not torch.is_tensor(scale):
        scale = torch.full((dim,), float(scale), device=raw.device)
    scale = scale.to(raw.device).reshape(-1)
    if scale.numel() == 1:
        scale = scale.expand(dim)

    def bias_for(offsets: dict) -> torch.Tensor:
        tgt = dict(_SERVE_READY_ARM)
        for jn, dv in offsets.items():
            tgt[jn] = tgt.get(jn, 0.0) + dv
        b = torch.zeros(dim, device=raw.device)
        for jn, val in tgt.items():
            j = names.index(jn)
            b[j] = (float(val) - default[j].item()) / max(scale[j].item(), 1e-6)
        return b

    conds = [(bias_for(w), bias_for(s), z) for _, w, s, z in VARIANTS]
    rows = serve.nonzero(as_tuple=False).flatten()
    assign = {r: k for k, r in enumerate(rows.tolist())}
    print(f"[SERVE ROWS] {len(assign)}/{n}")

    hit_any = torch.zeros(n, dtype=torch.bool, device=raw.device)
    hit_h = torch.zeros(n, device=raw.device)
    bv_after = torch.zeros((n, 3), device=raw.device)
    min_dist = torch.full((n,), 9.9, device=raw.device)
    win_up = torch.zeros(n, device=raw.device)
    prev = torch.zeros(n, dtype=torch.bool, device=raw.device)

    for step in range(args_cli.steps):
        ball = raw._shuttle.data.root_pos_w - origins
        act = torch.zeros((n, 2, dim), device=raw.device)
        for r, v in assign.items():
            if v < len(conds):
                b_w, b_s, zs = conds[v]
                bias = b_w if float(ball[r, 2]) > zs else b_s
                act[r, int(server[r])] = bias
        env.step(act.view(n, -1))
        for side in (0, 1):
            robot = raw._robots[side]
            sign = 1.0 if side == 0 else -1.0
            sweet = robot.data.body_pos_w[:, raw._sweet_spot_ids[side]] - origins
            b = raw._shuttle.data.root_pos_w - origins
            is_row = torch.tensor(
                [r in assign and int(server[r]) == side for r in range(n)], device=raw.device
            )
            d = torch.linalg.norm(b - sweet, dim=-1)
            min_dist = torch.where(is_row & (d < min_dist), d, min_dist)
            velz = robot.data.body_lin_vel_w[:, raw._sweet_spot_ids[side], 2]
            near = is_row & (b[:, 2] > 0.9) & (b[:, 2] < 1.1)
            win_up = torch.where(near & (velz > win_up), velz, win_up)
            hit = raw.just_hit[:, side] & is_row
            new = hit & ~prev
            if bool(new.any()):
                bv = raw._shuttle.data.root_lin_vel_w
                bv_after[new] = bv[new]
                hit_h[new] = b[new, 2]
                hit_any |= new
            prev = hit

    ball = raw._shuttle.data.root_pos_w - origins
    print(f"\n{'variant':16s} {'minD':>5s} {'winUp':>6s} {'hit':>4s} {'hitH':>5s} {'ballVx':>7s} {'ballVz':>7s} {'landX':>7s}")
    for v, (label, w, s, z) in enumerate(VARIANTS):
        rr = [r for r, vv in assign.items() if vv == v]
        if not rr:
            continue
        side = int(server[rr[0]])
        sign = 1.0 if side == 0 else -1.0
        t = torch.tensor(rr, device=raw.device)
        print(
            f"{label:16s} {min_dist[t].mean().item():5.2f} {win_up[t].mean().item():6.2f}"
            f" {hit_any[t].float().mean().item():4.1f} {hit_h[t].mean().item():5.2f}"
            f" {sign*bv_after[t,0].mean().item():7.2f} {bv_after[t,2].mean().item():7.2f}"
            f" {sign*ball[t,0].mean().item():7.2f}"
        )


if __name__ == "__main__":
    main()
    # Isaac Sim's Kit shutdown hangs (Recursive unloadAllPlugins) -- hard-exit
    # so probes always terminate and release the GPU immediately.
    import os
    os._exit(0)