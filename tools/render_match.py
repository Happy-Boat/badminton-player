"""Render adversarial match rallies to MP4, optionally with two checkpoints.

Difference from ``render_rallies.py``: that one loads a single shared policy
through the rsl-rl runner, so it can only show self-play.  Here each side gets
its own checkpoint (with its own empirical normalizer, which matters because the
two runs' statistics drifted apart) and the curriculum level can be frozen, so
the clip shows the distribution actually being trained.

Usage (train must be stopped -- 8 GB cannot hold both):
    python tools/render_match.py --checkpoint logs/.../model_7200.pt \
        --player1_checkpoint logs/.../model_5100.pt \
        --level 6 --rallies 8 --output artifacts/match_7200_vs_5100_l6.mp4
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
parser.add_argument("--stage", default="match")
parser.add_argument("--checkpoint", required=True, help="Player 0 checkpoint.")
parser.add_argument("--player1_checkpoint", default=None, help="Player 1 checkpoint (default: same as player 0).")
parser.add_argument("--level", type=int, default=6, help="Frozen curriculum level.")
parser.add_argument("--curriculum_state", default="logs/patched/curriculum_state_level6.json")
parser.add_argument("--rallies", type=int, default=8)
parser.add_argument("--fps", type=int, default=50)
parser.add_argument("--max_steps", type=int, default=20000)
parser.add_argument("--output", default="artifacts/match_rallies.mp4")
parser.add_argument("--label", default="")
AppLauncher.add_app_launcher_args(parser)
# Headless is mandatory here: the machine cannot open a GUI viewport, and
# ``env.render()`` captures that viewport.  Frames come from an offscreen
# TiledCamera added to the scene instead.
parser.set_defaults(headless=True)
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
from isaaclab_tasks.utils.hydra import hydra_task_config

import badmintonlab_game.tasks  # noqa: F401
from isaaclab.sensors import TiledCameraCfg
from isaaclab.sim.spawners.sensors import PinholeCameraCfg
from isaaclab.utils.math import quat_from_matrix

from badmintonlab_game.tasks.manager_based.badmintonlab_game.dual_agent_env_cfg import apply_stage


def _look_at_quat(eye, target):
    """Quaternion for the ``world`` camera convention (forward +X, up +Z)."""
    import math
    e = torch.tensor(eye, dtype=torch.float32)
    tgt = torch.tensor(target, dtype=torch.float32)
    x = (tgt - e)
    x = x / x.norm()
    up = torch.tensor([0.0, 0.0, 1.0])
    y = torch.cross(up, x, dim=0)
    y = y / y.norm()
    z = torch.cross(x, y, dim=0)
    rot = torch.stack((x, y, z), dim=1)
    q = quat_from_matrix(rot.unsqueeze(0))[0]
    return tuple(float(v) for v in q)


class FrozenPolicy:
    """PPO actor + its own empirical normalizer (eval mode, deterministic)."""

    def __init__(self, path: str, device: torch.device):
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        state = ckpt["model_state_dict"]
        self.mean = state["actor_obs_normalizer._mean"].to(device)
        self.denom = state["actor_obs_normalizer._std"].to(device) + 1e-2
        self.layers = [
            (state[f"actor.{i}.weight"].to(device), state[f"actor.{i}.bias"].to(device))
            for i in (0, 2, 4, 6)
        ]
        self.device = device
        self.iter = ckpt.get("iter")

    @torch.inference_mode()
    def __call__(self, obs: torch.Tensor) -> torch.Tensor:
        x = (obs.to(self.device) - self.mean) / self.denom
        for index, (w, b) in enumerate(self.layers):
            x = x @ w.t() + b
            if index < len(self.layers) - 1:
                x = torch.nn.functional.elu(x)
        return x


def _font(size: int) -> ImageFont.ImageFont:
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg, _agent_cfg) -> None:
    apply_stage(env_cfg, args_cli.stage)
    env_cfg.scene.num_envs = 1
    env_cfg.seed = 7
    if args_cli.device is not None:
        env_cfg.sim.device = args_cli.device
    state_path = Path(args_cli.curriculum_state)
    env_cfg.curriculum_state_path = str(state_path) if state_path.is_file() else None
    env_cfg.curriculum_replay_previous = 0.0
    env_cfg.curriculum_replay_older = 0.0
    env_cfg.curriculum_replay_current = 1.0

    eye = (8.6, -10.6, 5.4)
    target = (0.0, 0.0, 1.3)
    env_cfg.scene.render_camera = TiledCameraCfg(
        prim_path="/World/envs/env_0/RenderCamera",
        update_period=0.0,
        offset=TiledCameraCfg.OffsetCfg(
            pos=eye, rot=_look_at_quat(eye, target), convention="world"
        ),
        data_types=["rgb"],
        spawn=PinholeCameraCfg(
            focal_length=11.0, horizontal_aperture=20.955, clipping_range=(0.1, 1.0e5)
        ),
        width=1280,
        height=720,
    )

    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array")
    raw = env.unwrapped
    device = raw.device
    if args_cli.level >= 0:
        while len(raw._curriculum_levels) - 1 < args_cli.level and len(raw._curriculum_levels) < len(
            env_cfg.curriculum_plan
        ):
            raw._promote_curriculum()
    level = len(raw._curriculum_levels) - 1
    print(f"[RENDER] level {level} ({raw._curriculum_levels[-1]['name']}) "
          f"spawn_x={env_cfg.spawn_x_range} spawn_y={env_cfg.spawn_y_range} "
          f"run_target={env_cfg.run_speed_target}", flush=True)

    policy0 = FrozenPolicy(args_cli.checkpoint, device)
    policy1 = FrozenPolicy(args_cli.player1_checkpoint or args_cli.checkpoint, device)
    print(f"[RENDER] p0={args_cli.checkpoint} (iter {policy0.iter})", flush=True)
    print(f"[RENDER] p1={args_cli.player1_checkpoint or args_cli.checkpoint} (iter {policy1.iter})", flush=True)

    obs, _ = env.reset()
    out = Path(args_cli.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(str(out), fps=args_cli.fps, codec="libx264", quality=8, macro_block_size=1)
    font = _font(24)
    small = _font(19)
    score = [0, 0]
    rally = 0
    frames = 0
    steps = 0
    try:
        while simulation_app.is_running() and rally < args_cli.rallies and steps < args_cli.max_steps:
            hits_before = int(raw.hit_count.sum().item())
            with torch.inference_mode():
                a0 = policy0(obs["player_0"]).clamp(-2.0, 2.0)
                a1 = policy1(obs["player_1"]).clamp(-2.0, 2.0)
                obs, _rew, terminated, truncated, extras = env.step(torch.cat((a0, a1), dim=-1))
            steps += 1
            hits = hits_before
            shuttle_z = float(raw._shuttle.data.root_pos_w[0, 2] - raw.scene.env_origins[0, 2])
            frame = None
            try:
                camera = raw.scene["render_camera"]
            except KeyError:
                camera = None
            if camera is not None:
                rgb = camera.data.output.get("rgb")
                if rgb is not None:
                    frame = rgb[0, ..., :3].detach().to("cpu").numpy().astype(np.uint8)
            if frame is None:
                if steps > 200 and frames == 0:
                    raise RuntimeError(
                        "render_camera produced no rgb frames -- check that "
                        "--enable_cameras was accepted and the sensor exists"
                    )
                continue
            image = Image.fromarray(np.asarray(frame))
            draw = ImageDraw.Draw(image)
            draw.rectangle((0, 0, image.width, 64), fill=(0, 0, 0))
            label = args_cli.label or "match"
            draw.text((12, 4), f"{label}  |  rally {min(rally + 1, args_cli.rallies)}/{args_cli.rallies}"
                      f"  hits {hits}", font=font, fill=(255, 220, 60))
            draw.text((12, 34), f"P0 {score[0]} : {score[1]} P1    shuttle z {shuttle_z:4.2f} m"
                      f"    level {level}   t={steps * raw.step_dt:5.2f}s",
                      font=small, fill=(210, 210, 210))
            writer.append_data(np.asarray(image))
            frames += 1

            if bool((terminated | truncated).any()):
                winner = int(extras["rally_winner"][0].item())
                resolved = bool(extras["rally_resolved"][0].item())
                fell = bool(extras.get("fell", torch.zeros(1, dtype=torch.bool))[0].item()) if "fell" in extras else None
                if resolved and winner >= 0:
                    score[winner] += 1
                rally += 1
                how = "timeout" if not resolved else f"winner={winner}"
                if bool(terminated.any()) and not resolved:
                    how = "fall_or_other_termination"
                print(f"[RENDER] rally {rally}/{args_cli.rallies}  {how}  hits={hits}"
                      f"  frames={frames}  t={steps * raw.step_dt:.2f}s", flush=True)
    finally:
        writer.close()
        env.close()
    print(f"[RENDER] score {score[0]}:{score[1]}  wrote {frames} frames ({frames / args_cli.fps:.1f}s) to {out}", flush=True)


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
