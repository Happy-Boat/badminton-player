"""Probe: wide pose search on the serve drop (tilted-face / drop-serve family).

Applies each variant pose constantly (full weight), all rows serve, official
2.20 m drop.  Prints the sweet-spot offset from the root and the racket face
normal (variant rows), plus hit / height / ball velocity / landing per variant.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(r"D:/badminton/BadmintonLab-Game")
sys.path.insert(0, str(ROOT / "scripts" / "rsl_rl"))

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=24)
parser.add_argument("--stage", default="serve_rally")
parser.add_argument("--steps", type=int, default=60)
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

_UP = {"Waist": -0.20, "Right_Shoulder_Pitch": -0.17, "Right_Shoulder_Roll": -0.59,
       "Right_Elbow_Pitch": -0.39, "Right_Elbow_Yaw": -1.08}
VARIANTS = [
    ("UP verified", dict(_UP)),
    ("UP RSP+0.1", {**_UP, "Right_Shoulder_Pitch": -0.07}),
    ("UP RSP+0.2", {**_UP, "Right_Shoulder_Pitch": 0.03}),
    ("UP Waist-0.4", {**_UP, "Waist": -0.40}),
    ("UP RSR-0.8", {**_UP, "Right_Shoulder_Roll": -0.80}),
    ("UP REP-0.6", {**_UP, "Right_Elbow_Pitch": -0.60}),
    ("UP REY-1.4", {**_UP, "Right_Elbow_Yaw": -1.40}),
    ("UP Waist-0.3 RSP+0.15", {**_UP, "Waist": -0.30, "Right_Shoulder_Pitch": -0.02}),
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

    biases = [bias_for(o) for _, o in VARIANTS]
    rows = serve.nonzero(as_tuple=False).flatten()
    assign = {r: k for k, r in enumerate(rows.tolist())}
    print(f"[SERVE ROWS] {len(assign)}/{n}")

    # Pose diagnostics (reset pose before stepping) for one row per side
    for side in (0, 1):
        robot = raw._robots[side]
        sign = 1.0 if side == 0 else -1.0
        root = robot.data.root_pos_w - origins
        sweet = robot.data.body_pos_w[:, raw._sweet_spot_ids[side]] - origins
        quat = robot.data.body_quat_w[:, raw._sweet_spot_ids[side]]
        axis = torch.zeros((raw.num_envs, 3), device=raw.device)
        axis[:, 0] = 1.0
        normal = quat_apply(quat, axis)
        for r, v in assign.items():
            if int(server[r]) == side:
                print(
                    f"[POSE side{side}] sweet_root=({sign*(sweet[r,0]-root[r,0]):+.3f},"
                    f"{sign*(sweet[r,1]-root[r,1]):+.3f},{sweet[r,2]-root[r,2]:+.3f})"
                    f" normal=({sign*normal[r,0]:+.2f},{sign*normal[r,1]:+.2f},{normal[r,2]:+.2f})"
                )
                break

    hit_any = torch.zeros(n, dtype=torch.bool, device=raw.device)
    hit_h = torch.zeros(n, device=raw.device)
    ball_v_after = torch.zeros((n, 3), device=raw.device)
    min_dist = torch.full((n,), 9.9, device=raw.device)
    prev_hit = torch.zeros(n, dtype=torch.bool, device=raw.device)

    for step in range(args_cli.steps):
        act = torch.zeros((n, 2, dim), device=raw.device)
        for r, v in assign.items():
            if v < len(biases):
                act[r, int(server[r])] = biases[v]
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
            new = hit & ~prev_hit
            if bool(new.any()):
                bv = raw._shuttle.data.root_lin_vel_w
                ball_v_after[new] = bv[new]
                hit_h[new] = b[new, 2]
                hit_any |= new
            prev_hit = hit

    ball = raw._shuttle.data.root_pos_w - origins
    print(f"\n{'variant':24s} {'minD':>5s} {'hit':>4s} {'hitH':>5s} {'ballVx':>7s} {'ballVz':>7s} {'landX':>7s}")
    for v, (label, offs) in enumerate(VARIANTS):
        rr = [r for r, vv in assign.items() if vv == v]
        if not rr:
            continue
        side = int(server[rr[0]])
        sign = 1.0 if side == 0 else -1.0
        t = torch.tensor(rr, device=raw.device)
        print(
            f"{label:24s} {min_dist[t].mean().item():5.2f}"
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