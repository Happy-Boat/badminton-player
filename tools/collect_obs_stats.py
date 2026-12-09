"""Collect per-dimension statistics of the actor observation for one stage.

Used to re-seed the empirical normalizer after the ball-observation
distribution changes (walk sentinel -> move launches).  Run with the
run_train.bat environment variables so Isaac Sim can start headless.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

# Load h5py before the Isaac app: the camera pipeline pulls in DLLs that
# otherwise shadow h5py's own and break the later isaaclab_tasks import.
import h5py  # noqa: F401

from isaaclab.app import AppLauncher

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "rsl_rl"))

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", default="BadmintonLab-Game")
parser.add_argument("--stage", default="move", choices=(
    "stand", "walk", "move", "hit", "hit_feed", "hit_move", "hit_move_p1", "p1_footwork", "p1_footwork_speed", "p1_front", "p1_front_net", "p1_front_net_l75", "p1_all", "p1_all_l90", "p1_l0_rehearsal", "hit_move_widen", "match", "serve_rally", "receive", "coop", "selfplay"
))
parser.add_argument("--num_envs", type=int, default=256)
parser.add_argument("--steps", type=int, default=200)
parser.add_argument(
    "--curriculum-state",
    type=str,
    default=None,
    help="Sidecar to load before sampling (the env copies it; the original is not modified). "
    "Use for a mixed/replay stage whose reset distribution is not level 0.",
)
parser.add_argument("--output", type=str, default="logs/obs_stats.json")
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
from badmintonlab_game.tasks.manager_based.badmintonlab_game.shared_policy_wrapper import SharedPolicyVecEnvWrapper


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg, agent_cfg) -> None:
    apply_stage(env_cfg, args_cli.stage)
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = 0
    if args_cli.curriculum_state:
        import shutil
        import tempfile

        source = args_cli.curriculum_state
        handle = tempfile.NamedTemporaryFile(suffix=".json", delete=False)
        handle.close()
        shutil.copyfile(source, handle.name)
        env_cfg.curriculum_state_path = handle.name
        print(f"[INFO] sampling from curriculum state {source}", flush=True)

    env = SharedPolicyVecEnvWrapper(gym.make(args_cli.task, cfg=env_cfg), clip_actions=2.0)
    obs = env.get_observations()["policy"]
    dim = obs.shape[-1]
    total = torch.zeros(dim, dtype=torch.float64, device=obs.device)
    total_sq = torch.zeros(dim, dtype=torch.float64, device=obs.device)
    count = 0
    actions = torch.zeros((env.num_envs, env.num_actions), device=env.device)

    single_side = bool(getattr(env.unwrapped.cfg, "single_side", False))
    for _ in range(args_cli.steps):
        x = obs.double()
        if single_side:
            # In a single-robot drill the passive side's samples carry zero
            # advantage and its action is overwritten; including its benched
            # position in the shared normalizer would shift the active robot's
            # own-position mean metres away and make every real sample OOD.
            active = env.unwrapped.active_side
            keep = torch.cat((active == 0, active == 1))
            x = x[keep]
        total += x.sum(dim=0)
        total_sq += (x * x).sum(dim=0)
        count += x.shape[0]
        obs_dict, _, dones, _ = env.step(actions)
        obs = obs_dict["policy"]
        if bool(dones.any()):
            actions = actions.clone()
            actions[dones.bool()] = 0.0

    mean = (total / count).cpu()
    var = torch.clamp(total_sq.cpu() / count - mean * mean, min=1e-6)
    std = var.sqrt()
    stats = {"dim": dim, "stage": args_cli.stage, "count": count,
             "mean": mean.tolist(), "std": std.tolist()}
    os.makedirs(os.path.dirname(args_cli.output) or ".", exist_ok=True)
    with open(args_cli.output, "w", encoding="utf-8") as handle:
        json.dump(stats, handle, indent=1)
    print(f"[INFO] {args_cli.stage}: {count} samples, dim {dim} -> {args_cli.output}")
    for name, idx in (("shuttle_pos_b", range(5, 8)), ("shuttle_vel_b", range(8, 11)),
                      ("shuttle_state_court", range(95, 101)), ("shuttle_prediction", range(107, 120))):
        print(f"  {name}: mean={[round(mean[i].item(), 3) for i in idx]} "
              f"std={[round(std[i].item(), 3) for i in idx]}")
    env.close()


main()
simulation_app.close()
