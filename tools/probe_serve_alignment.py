"""Check that the training serve reset matches the play/eval harness geometry.

Prints, for serve rows only, the server root pose, the racket sweet spot and the
opening drop, then the same quantities for the receiver, so the serve-ready
stance can be verified against ``BadmintonLab-Game-Play``:

    drop          (-2.55, 0.00, 2.20) in the server's canonical half
    server root   x in [-3.70, -3.00], |y| <= 0.3885, yaw in [-0.12, 0.12]
    receiver root own mid-court box, i.e. |x| in [3.00, 3.70]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(r"D:/badminton/BadmintonLab-Game")
sys.path.insert(0, str(ROOT / "scripts" / "rsl_rl"))

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=8)
parser.add_argument("--stage", default="serve_rally")
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch
from isaaclab.utils.math import euler_xyz_from_quat
from isaaclab_tasks.utils.hydra import hydra_task_config

import badmintonlab_game.tasks  # noqa: F401
from badmintonlab_game.tasks.manager_based.badmintonlab_game.dual_agent_env_cfg import apply_stage


@hydra_task_config("BadmintonLab-Game", "rsl_rl_cfg_entry_point")
def main(env_cfg, _agent_cfg):
    apply_stage(env_cfg, args_cli.stage)
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = 0
    env = gym.make("BadmintonLab-Game", cfg=env_cfg)
    env.reset()
    raw = env.unwrapped
    origins = raw.scene.env_origins

    serve = raw.serve_active.bool()
    server = raw.serve_server
    print(f"[SERVE ROWS] {int(serve.sum())}/{raw.num_envs}")
    for i in range(raw.num_envs):
        x0 = (raw._robots[0].data.root_pos_w[i, 0] - origins[i, 0]).item()
        x1 = (raw._robots[1].data.root_pos_w[i, 0] - origins[i, 0]).item()
        print(
            f"  env {i}: serve={bool(serve[i])} server={int(server[i])}"
            f" x0={x0:+.3f} x1={x1:+.3f}"
        )

    shuttle = raw._shuttle.data.root_pos_w - origins
    for side in (0, 1):
        rows = (serve & (server == side)).nonzero(as_tuple=False).flatten()
        if rows.numel() == 0:
            continue
        robot = raw._robots[side]
        sweet_idx = raw._sweet_spot_ids[side]
        sign = 1.0 if side == 0 else -1.0
        root = robot.data.root_pos_w[rows] - origins[rows]
        sweet = robot.data.body_pos_w[rows, sweet_idx] - origins[rows]
        ball = shuttle[rows]
        roll, pitch, yaw = euler_xyz_from_quat(robot.data.root_quat_w[rows])
        print(f"\n--- server side {side} ({rows.numel()} rows) ---")
        for i in range(min(4, rows.numel())):
            print(
                f"  root   ({sign * root[i, 0]:+.3f}, {sign * root[i, 1]:+.3f}, {root[i, 2]:.3f})"
                f"  rpy ({roll[i]:+.3f}, {pitch[i]:+.3f}, {yaw[i]:+.3f})"
            )
            print(
                f"  sweet  ({sign * sweet[i, 0]:+.3f}, {sign * sweet[i, 1]:+.3f}, {sweet[i, 2]:.3f})"
                f"  dx {sign * (ball[i, 0] - sweet[i, 0]):+.3f}"
                f" dy {sign * (ball[i, 1] - sweet[i, 1]):+.3f}"
                f" dz {ball[i, 2] - sweet[i, 2]:+.3f}"
            )
            print(
                f"  drop   ({sign * ball[i, 0]:+.3f}, {sign * ball[i, 1]:+.3f}, {ball[i, 2]:.3f})"
            )
        dist = torch.linalg.norm(ball - sweet, dim=-1)
        print(f"  |drop - sweet| mean {dist.mean():.3f} max {dist.max():.3f}")

        receiver = 1 - side
        rec_rows = rows
        r_robot = raw._robots[receiver]
        r_sign = 1.0 if receiver == 0 else -1.0
        r_root = r_robot.data.root_pos_w[rec_rows] - origins[rec_rows]
        print(
            f"  receiver {receiver} root |x| mean {r_root[:, 0].abs().mean():.3f}"
            f" (official eval mid-court box is 3.00-3.70), |y| max {r_root[:, 1].abs().max():.3f}"
        )
        canonical_root_x = sign * root[:, 0]
        canonical_drop = torch.stack((sign * ball[:, 0], sign * ball[:, 1], ball[:, 2]), dim=-1)
        expected_drop = torch.tensor((-2.55, 0.0, 2.20), device=ball.device)
        assert bool(((canonical_root_x >= -3.70) & (canonical_root_x <= -3.00)).all())
        assert bool((root[:, 1].abs() <= 0.3885 + 1e-5).all())
        assert bool(((root[:, 2] >= 0.69) & (root[:, 2] <= 0.71)).all())
        assert bool((roll.abs() <= 0.03 + 1e-5).all())
        assert bool((pitch.abs() <= 0.03 + 1e-5).all())
        assert bool((canonical_drop - expected_drop).abs().max() < 1e-5)
        assert bool(((r_root[:, 0].abs() >= 3.00) & (r_root[:, 0].abs() <= 3.70)).all())
        assert bool((r_root[:, 1].abs() <= 0.3885 + 1e-5).all())
        assert bool(((r_root[:, 2] >= 0.69) & (r_root[:, 2] <= 0.71)).all())
    assert raw.cfg.decimation == 20 and raw.cfg.sim.dt == 0.001
    assert raw.cfg.drag_randomization_scale == 0.0
    assert raw.cfg.scene.racket_contact_0.history_length == 4
    assert raw.cfg.scene.racket_contact_1.history_length == 4
    assert raw.cfg.scene.racket_ground_contact_0.history_length == 20
    assert raw.cfg.scene.racket_ground_contact_1.history_length == 20
    print("[ALIGNMENT OK] physics, drag, sensors, serve/drop and both root reset envelopes")


if __name__ == "__main__":
    main()
    # Isaac Sim's Kit shutdown hangs (Recursive unloadAllPlugins) -- hard-exit
    # so probes always terminate and release the GPU immediately.
    import os
    os._exit(0)
