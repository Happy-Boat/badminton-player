"""Probe the two-stage serve prior: wind-up pose -> sweep through the drop.

For each variant, during stepping every serve row gets an action blended toward
  windup pose  = READY + W        while ball z > z_start
  contact pose = READY           while 0.95 < ball z <= z_start  (the sweep)
  READY (weak)                   below 0.95
Bias is (target-default)/scale in action space, exactly like
dual_agent_env._apply_serve_hold_bias.  Reports legal hit, contact height,
post-hit shuttle velocity and landing.  This decides the parameters baked into
the env prior.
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
parser.add_argument("--weight", type=float, default=0.85)
parser.add_argument("--low", type=float, default=0.95)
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

# (label, windup joint deltas, sweep trigger ball height)
_W = {"Waist": -0.20, "Right_Shoulder_Pitch": -0.20}
VARIANTS = [
    ("z1.30 w0.85", _W, 1.30),
    ("z1.45 w0.85", _W, 1.45),
    ("z1.60 w0.85", _W, 1.60),
    ("z1.90 w0.85", _W, 1.90),
    ("z1.30 w1.00", _W, 1.30),
    ("z1.45 w1.00", _W, 1.45),
    ("z1.60 w1.00", _W, 1.60),
    ("z1.90 w1.00", _W, 1.90),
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

    def bias_for(target: dict) -> torch.Tensor:
        b = torch.zeros(dim, device=raw.device)
        for jn, val in target.items():
            j = names.index(jn)
            b[j] = (float(val) - default[j].item()) / max(scale[j].item(), 1e-6)
        return b

    windups = []
    for label, dW, z in VARIANTS:
        tgt = dict(_SERVE_READY_ARM)
        for jn, dv in dW.items():
            tgt[jn] = tgt.get(jn, 0.0) + dv
        sweep = dict(_SERVE_READY_ARM)
        for jn, dv in {"Waist": 0.15, "Right_Shoulder_Pitch": 0.30}.items():
            sweep[jn] = sweep.get(jn, 0.0) + dv
        row_w = 1.0 if "w1.00" in label else 0.85
        windups.append((label, bias_for(tgt), bias_for(sweep), z, row_w))

    rows = serve.nonzero(as_tuple=False).flatten()
    assign = {r: k for k, r in enumerate(rows.tolist())}
    print(f"[SERVE ROWS] {len(assign)}/{n}")

    hit_any = torch.zeros(n, dtype=torch.bool, device=raw.device)
    hit_h = torch.zeros(n, device=raw.device)
    ball_v_after = torch.zeros((n, 3), device=raw.device)
    min_dist = torch.full((n,), 9.9, device=raw.device)
    win_fwd = torch.zeros(n, device=raw.device)
    max_fwd = torch.zeros(n, device=raw.device)
    prev_hit = torch.zeros(n, dtype=torch.bool, device=raw.device)

    for step in range(args_cli.steps):
        act = torch.zeros((n, 2, dim), device=raw.device)
        ball = raw._shuttle.data.root_pos_w - origins
        for r, v in assign.items():
            if v >= len(windups):
                continue
            label, b_wind, b_ready_sweep, z_start, row_w = windups[v]
            side = int(server[r])
            bz = float(ball[r, 2])
            w = row_w
            bias = b_wind if bz > z_start else b_ready_sweep
            if bz < args_cli.low:
                w = 0.3
            act[r, side] = (1.0 - w) * act[r, side] + w * bias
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
            velj = robot.data.body_lin_vel_w[:, raw._sweet_spot_ids[side]]
            fwd = sign * velj[:, 0]
            max_fwd = torch.where(is_row & (fwd > max_fwd), fwd, max_fwd)
            near = is_row & (b[:, 2] > 0.9) & (b[:, 2] < 1.1)
            win_fwd = torch.where(near & (fwd > win_fwd), fwd, win_fwd)
            hit = raw.just_hit[:, side] & is_row
            new = hit & ~prev_hit
            if bool(new.any()):
                bv = raw._shuttle.data.root_lin_vel_w
                ball_v_after[new] = bv[new]
                hit_h[new] = b[new, 2]
                hit_any |= new
            prev_hit = hit

    ball = raw._shuttle.data.root_pos_w - origins
    print(f"\n{'variant':28s} {'minD':>5s} {'hit':>4s} {'hitH':>5s} {'ballVx':>7s} {'ballVz':>7s} {'landX':>7s}")
    for v, (label, b_wind, b_ready_sweep, z, row_w) in enumerate(windups):
        rr = [r for r, vv in assign.items() if vv == v]
        if not rr:
            continue
        side = int(server[rr[0]])
        sign = 1.0 if side == 0 else -1.0
        t = torch.tensor(rr, device=raw.device)
        print(
            f"{label:28s} {min_dist[t].mean().item():5.2f}"
            f" {max_fwd[t].mean().item():7.2f} {win_fwd[t].mean().item():7.2f}"
            f" {hit_any[t].float().mean().item():4.1f} {hit_h[t].mean().item():5.2f}"
            f" {sign*ball_v_after[t,0].mean().item():7.2f}"
            f" {sign*ball[t,0].mean().item():7.2f}"
        )


if __name__ == "__main__":
    main()
    # Isaac Sim's Kit shutdown hangs (Recursive unloadAllPlugins) -- hard-exit
    # so probes always terminate and release the GPU immediately.
    import os
    os._exit(0)