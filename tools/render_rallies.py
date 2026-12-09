"""Play N rallies with a checkpoint and write one MP4.

Usage (via the same environment as training):
    python tools/render_rallies.py --checkpoint <model_XXXX.pt> --stage hit_move \
        --rallies 20 --output artifacts/hit_move_20_rallies.mp4

Rendering runs headless with cameras enabled; frames are streamed to imageio
(libx264) so memory stays flat for long clips.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

# Load h5py before the Isaac app: the camera pipeline pulls in DLLs that
# otherwise shadow h5py's own and break the later isaaclab_tasks import.
import h5py  # noqa: F401

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "rsl_rl"))

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", default="BadmintonLab-Game")
parser.add_argument("--stage", default="hit_move")
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--rallies", type=int, default=20)
parser.add_argument("--fps", type=int, default=50)
parser.add_argument("--output", default="artifacts/hit_move_20_rallies.mp4")
parser.add_argument("--label", default="")
import cli_args  # noqa: E402

cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
args_cli.enable_cameras = True
sys.argv = [sys.argv[0]] + hydra_args
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import imageio.v2 as imageio
import gymnasium as gym
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from rsl_rl.runners import OnPolicyRunner

from isaaclab.utils.assets import retrieve_file_path
from isaaclab_tasks.utils.hydra import hydra_task_config

import badmintonlab_game.tasks  # noqa: F401
from badmintonlab_game.tasks.manager_based.badmintonlab_game.dual_agent_env_cfg import apply_stage
from badmintonlab_game.tasks.manager_based.badmintonlab_game.shared_policy_wrapper import SharedPolicyVecEnvWrapper

from common import load_weights, prepare_agent_cfg


def _font(size: int) -> ImageFont.ImageFont:
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg, agent_cfg) -> None:
    apply_stage(env_cfg, args_cli.stage)
    agent_cfg = prepare_agent_cfg(cli_args.update_rsl_rl_cfg(agent_cfg, args_cli))
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = 0
    if args_cli.device is not None:
        env_cfg.sim.device = args_cli.device
        agent_cfg.device = args_cli.device
    checkpoint = retrieve_file_path(args_cli.checkpoint)
    print(f"[RENDER] checkpoint {checkpoint}", flush=True)

    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array")
    env = SharedPolicyVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    load_weights(runner, checkpoint)
    policy = runner.get_inference_policy(device=env.device)
    obs = env.get_observations()

    out = Path(args_cli.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(str(out), fps=args_cli.fps, codec="libx264", quality=8, macro_block_size=1)
    font = _font(26)
    rally = 0
    hits = 0
    frames = 0
    try:
        while simulation_app.is_running() and rally < args_cli.rallies:
            hits_before = int(env.unwrapped.hit_count[0].sum().item())
            with torch.inference_mode():
                obs, _, dones, _ = env.step(policy(obs))
            frame = env.unwrapped.render()
            if frame is None:
                continue
            image = Image.fromarray(np.asarray(frame))
            draw = ImageDraw.Draw(image)
            title = f"{args_cli.label or args_cli.stage}  |  rally {min(rally + 1, args_cli.rallies)}/{args_cli.rallies}  hits {hits_before}"
            draw.rectangle((0, 0, image.width, 40), fill=(0, 0, 0))
            draw.text((12, 6), title, font=font, fill=(255, 220, 60))
            writer.append_data(np.asarray(image))
            frames += 1
            if bool(dones.any()):
                rally += 1
                hits = hits_before
                print(f"[RENDER] rally {rally}/{args_cli.rallies} hits={hits} frames={frames}", flush=True)
    finally:
        writer.close()
        env.close()
    print(f"[RENDER] wrote {frames} frames to {out}", flush=True)


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
