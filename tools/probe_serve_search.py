"""Probe: geometry search + dynamic bounce verification for the serve pose.

Stage A (fast): random poses over the 5 arm/waist joints within posture-bounded
joint limits, settle the PD loop, score = sweet-to-drop distance + face-normal
error to (0.7, 0, 0.7).  Keep the top-8.

Stage B (decisive): for each top pose (4 envs each), settle the arm FIRST, then
teleport the shuttle back to the official 2.20 m drop and let it fall onto the
settled racket -- no timing noise.  Two modes: static hold, and a small upward
sweep (RSP +0.15) while the ball is in 0.95-1.9 m.  Reports hit / height /
ball velocity / landing per (pose, mode).  Pick whatever actually serves.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(r"D:/badminton/BadmintonLab-Game")
sys.path.insert(0, str(ROOT / "scripts" / "rsl_rl"))

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=32)
parser.add_argument("--stage", default="serve_rally")
parser.add_argument("--rounds", type=int, default=50)
parser.add_argument("--settle", type=int, default=8)
parser.add_argument("--sigma", type=float, default=0.45)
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
    env_cfg.episode_length_s = 10000.0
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
    # posture bounds: no deep crouch
    lo = torch.max(lo, torch.tensor([-0.6, -1.2, -1.0, -1.8, -0.5], device=raw.device))
    hi = torch.min(hi, torch.tensor([0.9, 1.2, 1.4, 0.5, 1.7], device=raw.device))
    base = torch.tensor([float(_SERVE_READY_ARM[j]) for j in JOINTS], device=raw.device)
    normal_t = (TARGET_NORMAL / TARGET_NORMAL.norm()).to(raw.device)
    drop_t = DROP.to(raw.device)

    def bias_from_pose(pose: torch.Tensor) -> torch.Tensor:
        b = torch.zeros(dim, device=raw.device)
        for k, j in enumerate(idx):
            b[j] = (pose[k] - default[j]) / max(scale[j].item(), 1e-6)
        return b

    def step_pose(poses: torch.Tensor, lift: float = 0.0, ball_z: torch.Tensor | None = None) -> None:
        act = torch.zeros((n, 2, dim), device=raw.device)
        for i in range(n):
            p = poses[i]
            if lift > 0.0 and ball_z is not None and 0.95 <= float(ball_z[i]) <= 1.9:
                p = p.clone()
                p[1] = min(float(p[1]) + lift, float(hi[1]))
            act[i, int(raw.serve_server[i])] = bias_from_pose(p)
        env.step(act.view(n, -1))

    cand: list[tuple[float, torch.Tensor]] = []
    for rnd in range(args_cli.rounds):
        poses = base.unsqueeze(0).repeat(n, 1) + torch.randn((n, len(JOINTS)), device=raw.device) * args_cli.sigma
        poses = torch.max(torch.min(poses, hi), lo)
        for _ in range(args_cli.settle):
            step_pose(poses)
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
            for i in range(n):
                if int(raw.serve_server[i]) == side:
                    cand.append((float(score[i]), poses[i].clone()))
        if rnd % 10 == 9:
            cand.sort(key=lambda x: x[0])
            del cand[64:]
            print(f"[round {rnd+1}] top score {cand[0][0]:.3f}", flush=True)

    cand.sort(key=lambda x: x[0])
    top = cand[:8]
    print("\n[STAGE B] top poses")
    for k, (sc, p) in enumerate(top):
        print(f"  #{k} score={sc:.3f} " + ", ".join(f"{j}={float(v):+.3f}" for j, v in zip(JOINTS, p)))

    # Stage B: evaluate each (pose, mode) on 4 envs. 32 envs = 8 conds x 4, run twice.
    results = {}
    conds = [(k, mode) for k in range(min(8, len(top))) for mode in (0.0, 0.15)]
    for batch in (conds[:8], conds[8:]):
        env.reset()
        # settle arms first with each cond's pose
        poses = torch.zeros((n, len(JOINTS)), device=raw.device)
        lifts = torch.zeros(n, device=raw.device)
        for i in range(n):
            k, lift = batch[i // 4]
            poses[i] = top[k][1]
            lifts[i] = lift
        for _ in range(12):
            step_pose(poses)
        # re-drop the shuttle cleanly above the settled poses
        state = torch.zeros((n, 13), device=raw.device)
        state[:, :3] = torch.tensor([-2.55, 0.0, 2.20], device=raw.device) + origins
        state[:, 3] = 1.0
        raw._shuttle.write_root_state_to_sim(state)
        hit_any = torch.zeros(n, dtype=torch.bool, device=raw.device)
        hit_h = torch.zeros(n, device=raw.device)
        bv_after = torch.zeros((n, 3), device=raw.device)
        prev = torch.zeros(n, dtype=torch.bool, device=raw.device)
        for step in range(60):
            ball_z = (raw._shuttle.data.root_pos_w - origins)[:, 2]
            act = torch.zeros((n, 2, dim), device=raw.device)
            for i in range(n):
                p = poses[i]
                if lifts[i] > 0 and 0.95 <= float(ball_z[i]) <= 1.9:
                    p = p.clone()
                    p[1] = min(float(p[1]) + float(lifts[i]), float(hi[1]))
                act[i, int(raw.serve_server[i])] = bias_from_pose(p)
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
        ball = raw._shuttle.data.root_pos_w - origins
        for i in range(n):
            k, lift = batch[i // 4]
            sign = 1.0 if int(raw.serve_server[i]) == 0 else -1.0
            key = (k, lift)
            results.setdefault(key, []).append(
                (
                    float(hit_any[i]),
                    float(hit_h[i]),
                    sign * float(bv_after[i, 0]),
                    float(bv_after[i, 2]),
                    sign * float(ball[i, 0]),
                )
            )

    print("\n[STAGE B RESULT] pose# mode hit hitH ballVx ballVz landX")
    for (k, lift), rows in sorted(results.items()):
        t = torch.tensor(rows)
        print(
            f"#{k} {'lift' if lift > 0 else 'static':6s} "
            f"hit={t[:,0].mean():.2f} hitH={t[:,1].mean():.2f} "
            f"Vx={t[:,2].mean():+.2f} Vz={t[:,3].mean():+.2f} landX={t[:,4].mean():+.2f}"
        )


if __name__ == "__main__":
    main()
    # Isaac Sim's Kit shutdown hangs (Recursive unloadAllPlugins) -- hard-exit
    # so probes always terminate and release the GPU immediately.
    import os
    os._exit(0)