"""Probe: step-forward push + lift swing on the serve drop.

Conditions combine a leg push (constant hip-pitch lean during the fall; two
strengths) with lift variants that previously contacted the ball.  Reports the
root displacement during the fall (did the robot actually step?), plus hit,
contact height, shuttle velocity and landing.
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

LIFT_D_W = {"Right_Elbow_Pitch": -1.4, "Right_Shoulder_Pitch": -0.4}
LIFT_D_S = {"Right_Elbow_Pitch": 0.2, "Right_Shoulder_Pitch": 0.4}
LIFT_A_W = {"Right_Shoulder_Pitch": -0.6, "Right_Elbow_Pitch": -0.9, "Waist": -0.3}
LIFT_A_S = {"Right_Shoulder_Pitch": 0.5, "Right_Elbow_Pitch": 0.1, "Waist": 0.1}

# (label, windup, sweep, z, push)
VARIANTS = [
    ("liftD push0.0", LIFT_D_W, LIFT_D_S, 1.5, 0.0),
    ("liftD push0.2", LIFT_D_W, LIFT_D_S, 1.5, 0.2),
    ("liftD push0.4", LIFT_D_W, LIFT_D_S, 1.5, 0.4),
    ("liftA push0.2", LIFT_A_W, LIFT_A_S, 1.7, 0.2),
    ("liftA push0.4", LIFT_A_W, LIFT_A_S, 1.7, 0.4),
    ("liftA push0.4 z1.5", LIFT_A_W, LIFT_A_S, 1.5, 0.4),
    ("liftD push0.4 z1.7", LIFT_D_W, LIFT_D_S, 1.7, 0.4),
    ("liftA push0.6 z1.7", LIFT_A_W, LIFT_A_S, 1.7, 0.6),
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
    hip_ids = [names.index(j) for j in names if "Hip_Pitch" in j]

    def bias_for(offsets: dict) -> torch.Tensor:
        tgt = dict(_SERVE_READY_ARM)
        for jn, dv in offsets.items():
            tgt[jn] = tgt.get(jn, 0.0) + dv
        b = torch.zeros(dim, device=raw.device)
        for jn, val in tgt.items():
            j = names.index(jn)
            b[j] = (float(val) - default[j].item()) / max(scale[j].item(), 1e-6)
        return b

    conds = [(bias_for(w), bias_for(s), z, push) for _, w, s, z, push in VARIANTS]
    rows = serve.nonzero(as_tuple=False).flatten()
    assign = {r: k for k, r in enumerate(rows.tolist())}
    print(f"[SERVE ROWS] {len(assign)}/{n}")
    start_x = (raw._robots[0].data.root_pos_w - origins)[:, 0].clone()

    hit_any = torch.zeros(n, dtype=torch.bool, device=raw.device)
    hit_h = torch.zeros(n, device=raw.device)
    bv_after = torch.zeros((n, 3), device=raw.device)
    min_dist = torch.full((n,), 9.9, device=raw.device)
    prev = torch.zeros(n, dtype=torch.bool, device=raw.device)

    for step in range(args_cli.steps):
        ball = raw._shuttle.data.root_pos_w - origins
        act = torch.zeros((n, 2, dim), device=raw.device)
        for r, v in assign.items():
            if v < len(conds):
                b_w, b_s, zs, push = conds[v]
                bias = b_w if float(ball[r, 2]) > zs else b_s
                act[r, int(server[r])] = bias
                if push > 0.0 and float(ball[r, 2]) > 0.95:
                    # forward lean: negative hip pitch on both legs
                    for hip in hip_ids:
                        act[r, int(server[r]), hip] += -push / max(scale[hip].item(), 1e-6)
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
            hit = raw.just_hit[:, side] & is_row
            new = hit & ~prev
            if bool(new.any()):
                bv = raw._shuttle.data.root_lin_vel_w
                bv_after[new] = bv[new]
                hit_h[new] = b[new, 2]
                hit_any |= new
            prev = hit

    end_x = (raw._robots[0].data.root_pos_w - origins)[:, 0]
    dx = end_x - start_x
    ball = raw._shuttle.data.root_pos_w - origins
    print(f"\n{'variant':18s} {'dx':>6s} {'minD':>5s} {'hit':>4s} {'hitH':>5s} {'ballVx':>7s} {'ballVz':>7s} {'landX':>7s}")
    for v, (label, w, s, z, push) in enumerate(VARIANTS):
        rr = [r for r, vv in assign.items() if vv == v]
        if not rr:
            continue
        side = int(server[rr[0]])
        sign = 1.0 if side == 0 else -1.0
        t = torch.tensor(rr, device=raw.device)
        print(
            f"{label:18s} {dx[t].mean().item():+6.2f} {min_dist[t].mean().item():5.2f}"
            f" {hit_any[t].float().mean().item():4.1f} {hit_h[t].mean().item():5.2f}"
            f" {sign*bv_after[t,0].mean().item():7.2f} {bv_after[t,2].mean().item():7.2f}"
            f" {sign*ball[t,0].mean().item():7.2f}"
        )


if __name__ == "__main__":
    main()
    import os
    os._exit(0)