"""Map the serve-ready arm pose to the racket sweet spot at the eval stance.

For each candidate Waist bend, writes the pose, lets the PD loop settle, and
prints the sweet-spot position in court coordinates plus the lateral offset from
the opening drop at (-2.55, 0, 2.20).  Used to pick a serve-ready pose that is
(a) under the drop and (b) has a torso the leg controller can hold.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(r"D:/badminton/BadmintonLab-Game")
sys.path.insert(0, str(ROOT / "scripts" / "rsl_rl"))

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--stage", default="serve_rally")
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

CANDIDATES = [
    # (waist, shoulder_pitch, shoulder_roll, elbow_pitch, elbow_yaw)
    (0.20, 0.17, 0.79, -0.01, 1.58),
    (0.35, 0.17, 0.79, -0.01, 1.58),
    (0.50, 0.17, 0.79, -0.01, 1.58),
    (0.20, -0.20, 0.60, 0.60, 1.20),
    (0.20, 0.30, 0.90, 0.40, 1.40),
    (0.10, 0.10, 0.70, 0.50, 1.50),
]


@hydra_task_config("BadmintonLab-Game", "rsl_rl_cfg_entry_point")
def main(env_cfg, _agent_cfg):
    apply_stage(env_cfg, args_cli.stage)
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = 0
    env = gym.make("BadmintonLab-Game", cfg=env_cfg)
    raw = env.unwrapped
    env.reset()
    robot = raw._robots[0]
    sweet_idx = raw._sweet_spot_ids[0]
    origins = raw.scene.env_origins
    names = robot.joint_names
    joints = [
        "Waist",
        "Right_Shoulder_Pitch",
        "Right_Shoulder_Roll",
        "Right_Elbow_Pitch",
        "Right_Elbow_Yaw",
    ]
    ids = [names.index(n) for n in joints]
    default = robot.data.default_joint_pos[0]

    for pose in CANDIDATES:
        values = torch.tensor(pose, device=raw.device)
        rows = torch.arange(raw.num_envs, device=raw.device)
        pos = values.unsqueeze(0).expand(raw.num_envs, -1)
        robot.write_joint_state_to_sim(
            pos, torch.zeros_like(pos), env_ids=rows, joint_ids=ids
        )
        # Hold the pose with zero action for a few control steps so the PD loop
        # (not just the instantaneous write) determines where the racket sits.
        zero = torch.zeros((raw.num_envs, 2 * raw.single_agent_action_dim), device=raw.device)
        for _ in range(3):
            env.step(zero)
        origins = raw.scene.env_origins
        root = robot.data.root_pos_w - origins
        sweet = robot.data.body_pos_w[:, sweet_idx] - origins
        print(
            f"pose waist={pose[0]:.2f} rsp={pose[1]:+.2f} rsr={pose[2]:.2f}"
            f" rep={pose[3]:+.2f} rey={pose[4]:.2f}"
            f" -> sweet ({sweet[:, 0].mean():+.2f},{sweet[:, 1].mean():+.2f},{sweet[:, 2].mean():.2f})"
            f" root ({root[:, 0].mean():+.2f},{root[:, 1].mean():+.2f},{root[:, 2].mean():.2f})"
        )
        # Restore the reset pose for the next candidate.
        env.reset()


if __name__ == "__main__":
    main()
    # Isaac Sim's Kit shutdown hangs (Recursive unloadAllPlugins) -- hard-exit
    # so probes always terminate and release the GPU immediately.
    import os
    os._exit(0)
