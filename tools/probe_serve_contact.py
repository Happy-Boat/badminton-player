"""Diagnose the opening serve: does the racket actually reach the drop?

Loads a checkpoint into the exact ``serve_rally`` environment and steps only the
serve rows, printing per-episode the minimum sweet-spot-to-shuttle distance,
the peak racket contact force, whether a hit was registered, the contact height
and the serve outcome.  Use it when ``Metrics/Serve/server_hit_rate`` stays at 0
to tell a geometric miss apart from a detection problem.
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
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument(
    "--policy",
    type=Path,
    default=None,
    help="TorchScript actor (normalizer+MLP) exported by export_torchscript.py.",
)
parser.add_argument("--steps", type=int, default=60)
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


@hydra_task_config("BadmintonLab-Game", "rsl_rl_cfg_entry_point")
def main(env_cfg, agent_cfg):
    apply_stage(env_cfg, args_cli.stage)
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = 0
    # Serve rows only: the feed levels would drown the diagnostic.
    env_cfg.shuttle_mode_probs = (0.0, 0.0, 1.0)
    env = gym.make("BadmintonLab-Game", cfg=env_cfg)
    raw = env.unwrapped

    actor = None
    if args_cli.policy is not None:
        actor = torch.jit.load(str(args_cli.policy), map_location="cuda:0").eval()
        print(f"[POLICY] {args_cli.policy}")

    env.reset()
    serve = raw.serve_active.bool()
    server = raw.serve_server
    print(f"[SERVE] {int(serve.sum())}/{raw.num_envs} rows")

    origins = raw.scene.env_origins
    sweet = torch.stack(
        [
            (raw._robots[s].data.body_pos_w[:, raw._sweet_spot_ids[s]] - origins)
            for s in (0, 1)
        ],
        dim=1,
    )
    shuttle = raw._shuttle.data.root_pos_w - origins
    for side in (0, 1):
        rows = (serve & (server == side)).nonzero(as_tuple=False).flatten()
        if rows.numel() == 0:
            continue
        sign = 1.0 if side == 0 else -1.0
        sw = sweet[rows, side]
        ball = shuttle[rows]
        print(f"\nside {side}: {rows.numel()} rows")
        print(
            f"  sweet {sign*sw[:,0].mean():+.3f},{sw[:,1].mean():+.3f},{sw[:,2].mean():.3f}"
            f"  ball {sign*ball[:,0].mean():+.3f},{ball[:,1].mean():+.3f},{ball[:,2].mean():.3f}"
            f"  lateral |dy| mean {sw[:,1].sub(ball[:,1]).abs().mean():.3f}"
        )

    TARGET_ROWS = {}
    for side in (0, 1):
        rr = (serve & (server == side)).nonzero(as_tuple=False).flatten()[:4]
        TARGET_ROWS[side] = rr
    # Roll the deterministic policy and track the closest approach per row.
    obs = raw.obs_buf if hasattr(raw, "obs_buf") else None
    if obs is None:
        obs, _ = env.reset()
    print("[NOTE] driving with the submitted policy")
    min_dist = torch.full((raw.num_envs,), 9.9, device=raw.device)
    min_dist_xy = torch.full((raw.num_envs,), 9.9, device=raw.device)
    peak_force = torch.zeros((raw.num_envs,), device=raw.device)
    for step in range(args_cli.steps):
        obs_dict = raw.observation_manager.compute()
        if step in (0, 5, 10, 15, 20, 25) and len(TARGET_ROWS):
            o = raw.scene.env_origins
            bt = raw._shuttle.data.root_pos_w - o
            sg = torch.where(raw.serve_server == 0, 1.0, -1.0)
            for side in (0, 1):
                rr = TARGET_ROWS[side]
                if not len(rr):
                    continue
                sw = raw._robots[side].data.body_pos_w[:, raw._sweet_spot_ids[side]] - o
                bx = float((sg[rr] * bt[rr, 0]).mean())
                by = float(bt[rr, 1].mean())
                bz = float(bt[rr, 2].mean())
                sx = float((sg[rr] * sw[rr, 0]).mean())
                sy = float(sw[rr, 1].mean())
                sz = float(sw[rr, 2].mean())
                dxy = float(torch.linalg.norm(bt[rr, :2] - sw[rr, :2], dim=-1).mean())
                rz = float((raw._robots[side].data.root_pos_w[rr, 2] - o[rr, 2]).mean())
                print(
                    f"    step {step:02d} side{side}"
                    f" ball ({bx:+.2f},{by:+.2f},{bz:+.2f})"
                    f" sweet ({sx:+.2f},{sy:+.2f},{sz:+.2f})"
                    f" dxy {dxy:.3f} rootz {rz:.2f}"
                )
        with torch.no_grad():
            flat = actor(
                torch.cat((obs_dict["player_0"], obs_dict["player_1"]), dim=0)
            )
        actions = torch.cat(
            (flat[: raw.num_envs], flat[raw.num_envs :]), dim=-1
        )
        _, _, _, _, _ = env.step(actions)
        origins = raw.scene.env_origins
        ball = raw._shuttle.data.root_pos_w - origins
        for side in (0, 1):
            sw = raw._robots[side].data.body_pos_w[:, raw._sweet_spot_ids[side]] - origins
            d = torch.linalg.norm(ball - sw, dim=-1)
            dxy = torch.linalg.norm(ball[:, :2] - sw[:, :2], dim=-1)
            min_dist = torch.where(raw.serve_active, torch.minimum(min_dist, d), min_dist)
            min_dist_xy = torch.where(raw.serve_active, torch.minimum(min_dist_xy, dxy), min_dist_xy)
            sensor = raw.scene.sensors[f"racket_contact_{side}"]
            f = torch.linalg.norm(sensor.data.force_matrix_w, dim=-1).flatten(1).amax(dim=1)
            peak_force = torch.maximum(peak_force, f)
    rows = raw.serve_active.nonzero(as_tuple=False).flatten()
    if rows.numel():
        print(
            f"\n[MIN DIST] mean {min_dist[rows].mean():.3f} min {min_dist[rows].min():.3f}"
            f"  (racket face half-size ~0.10 x 0.07, ball r 0.025)"
        )
        print(f"[MIN XY] mean {min_dist_xy[rows].mean():.3f} min {min_dist_xy[rows].min():.3f}")
        print(f"[PEAK FORCE] mean {peak_force[rows].mean():.3f} max {peak_force[rows].max():.3f}")
        print(f"[HIT COUNT] server hits>0 rate {(raw.hit_count[:, raw.serve_server.clamp(min=0)] > 0).float().mean():.3f}")


if __name__ == "__main__":
    main()
    # Isaac Sim's Kit shutdown hangs (Recursive unloadAllPlugins) -- hard-exit
    # so probes always terminate and release the GPU immediately.
    import os
    os._exit(0)
