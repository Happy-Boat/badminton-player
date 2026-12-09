"""Head-to-head between two training checkpoints on the adversarial court.

Mirror self-play cannot measure absolute strength: both sides are the same
network, so the win rate is 0.5 by construction and ``return_rate`` only says
the rally stayed alive.  This script freezes one policy as player 0 and puts
another as player 1 on the *training* court (ball machine opens, both players
live, level-N spawn and feed), so the score says which policy actually wins
points against the other.

It differs from ``eval_match.py`` in three ways that matter today:

* it runs the training env, not the ``play`` harness -- the play harness starts
  from the assignment's rule serve (drop + contact <= 1.15 m), which this run
  has never trained, so a play-env score would mostly measure "can it serve";
* each side uses its **own** observation normalizer, because the seed's was
  re-counted (count 5.2e6) and has been adapting during the run;
* it reports per-side rally wins plus the rally-length distribution, so a 50%
  score can be distinguished from "both sides just feed each other".

Usage (train must be stopped: 8 GB cannot hold both):
    python tools/eval_fixed_baseline.py \
        --player0 weights/model_5200.pt \
        --player1 logs/rsl_rl/match_a1/2026-11-02_08-29-46/model_7200.pt \
        --num_envs 32 --num_rallies 400 --seed 42 \
        --output artifacts/match_head2head_7200.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import h5py  # noqa: F401  (before Isaac Sim: see tools/render_rallies.py)
from isaaclab.app import AppLauncher

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "rsl_rl"))

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", default="BadmintonLab-Game")
parser.add_argument("--player0", required=True, help="Checkpoint for player 0 (the fixed baseline).")
parser.add_argument("--player1", required=True, help="Checkpoint for player 1 (the candidate).")
parser.add_argument("--num_envs", type=int, default=32)
parser.add_argument("--num_rallies", type=int, default=400, help="Rallies per court.")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--max_steps", type=int, default=400_000)
parser.add_argument("--stage", default="match")
parser.add_argument("--level", type=int, default=-1, help="Freeze the curriculum at this level (-1 = newest state).")
parser.add_argument("--curriculum_state", default="logs/rsl_rl/match_a1/curriculum_state.json")
parser.add_argument("--output", type=Path, default=None)
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(headless=True)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import badmintonlab_game.tasks  # noqa: E402, F401
import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from badmintonlab_game.tasks.manager_based.badmintonlab_game.dual_agent_env_cfg import apply_stage  # noqa: E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402


class FrozenPolicy:
    """The PPO actor plus its own empirical normalizer, in eval mode."""

    def __init__(self, path: str, device: torch.device):
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        state = ckpt["model_state_dict"]
        self.mean = state["actor_obs_normalizer._mean"].to(device)
        # rsl-rl's EmpiricalNormalization.forward is (x - mean) / (std + eps).
        self.denom = state["actor_obs_normalizer._std"].to(device) + 1e-2
        self.layers = []
        for i in (0, 2, 4, 6):
            w = state[f"actor.{i}.weight"].to(device)
            b = state[f"actor.{i}.bias"].to(device)
            self.layers.append((w, b))
        self.device = device
        self.iter = ckpt.get("iter")

    @torch.inference_mode()
    def __call__(self, obs: torch.Tensor) -> torch.Tensor:
        width = self.mean.shape[-1]
        if obs.shape[-1] == width + 8:
            obs = obs[:, :width]  # legacy actor on a planned court
        if obs.shape[-1] != width:
            raise ValueError(f"Checkpoint expects {width} observations, court supplies {obs.shape[-1]}.")
        x = (obs.to(self.device, non_blocking=True) - self.mean) / self.denom
        for index, (w, b) in enumerate(self.layers):
            x = x @ w.t() + b
            if index < len(self.layers) - 1:
                x = torch.nn.functional.elu(x)
        return x


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg, _agent_cfg) -> None:
    apply_stage(env_cfg, args_cli.stage)
    env_cfg.interception_spawn_assist = False
    env_cfg.curriculum_window = 10**15
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = args_cli.seed
    if args_cli.device is not None:
        env_cfg.sim.device = args_cli.device
    state_path = Path(args_cli.curriculum_state)
    if args_cli.level >= 0:
        if not env_cfg.curriculum_plan or args_cli.level >= len(env_cfg.curriculum_plan):
            raise ValueError(f"Invalid level {args_cli.level} for stage {args_cli.stage}.")
        env_cfg.curriculum_state_path = None
    else:
        env_cfg.curriculum_state_path = str(state_path) if state_path.is_file() else None
    # Play only the newest unlocked level: older-level replay would blur which
    # distribution the score refers to.
    env_cfg.curriculum_replay_previous = 0.0
    env_cfg.curriculum_replay_older = 0.0
    env_cfg.curriculum_replay_current = 1.0

    env = gym.make(args_cli.task, cfg=env_cfg)
    raw = env.unwrapped
    device = raw.device
    n = raw.num_envs
    if args_cli.level >= 0:
        while len(raw._curriculum_levels) - 1 < args_cli.level and len(raw._curriculum_levels) < len(
            env_cfg.curriculum_plan
        ):
            raw._promote_curriculum()
        print(f"[INFO] curriculum level {len(raw._curriculum_levels) - 1} "
              f"({raw._curriculum_levels[-1]['name']}) spawn_x={env_cfg.spawn_x_range} "
              f"spawn_y={env_cfg.spawn_y_range}")

    policy0 = FrozenPolicy(args_cli.player0, device)
    policy1 = FrozenPolicy(args_cli.player1, device)
    print(f"[INFO] player0={args_cli.player0} (iter {policy0.iter})")
    print(f"[INFO] player1={args_cli.player1} (iter {policy1.iter})")

    obs, _ = env.reset()
    rallies = torch.zeros(n, dtype=torch.long, device=device)
    score = torch.zeros((n, 2), dtype=torch.long, device=device)
    lengths: list[int] = []
    rally_age = torch.zeros(n, dtype=torch.long, device=device)
    decisive = 0
    draws = 0
    serves = torch.zeros((2, 4), dtype=torch.long, device=device)
    falls = torch.zeros(2, dtype=torch.long, device=device)
    opening_returns = torch.zeros(2, dtype=torch.long, device=device)

    steps = 0
    start = time.perf_counter()
    try:
        while simulation_app.is_running() and steps < args_cli.max_steps:
            with torch.inference_mode():
                a0 = policy0(obs["player_0"]).clamp(-2.0, 2.0)
                a1 = policy1(obs["player_1"]).clamp(-2.0, 2.0)
                obs, _rew, terminated, truncated, extras = env.step(torch.cat((a0, a1), dim=-1))
            steps += 1
            rally_age += 1

            # An episode also ends on the 15 s safety timeout, where
            # ``rally_resolved`` is never set (36% of anchor-level episodes).
            # Counting only rule resolutions silently drops those draws and
            # biased the first version's score.
            done = (terminated | truncated) & (rallies < args_cli.num_rallies)
            ids = done.nonzero(as_tuple=False).flatten()
            if ids.numel() > 0:
                if env_cfg.planned_interception:
                    terminal = extras["serve_final"]
                    selected = done[(terminated | truncated).nonzero(as_tuple=False).flatten()]
                    falls += terminal["falls"][selected].sum(dim=0)
                    opening = terminal["active"] & selected
                    for side in (0, 1):
                        server = opening & (terminal["server"] == side)
                        serves[side, 0] += server.sum()
                        serves[side, 1] += (server & terminal["hit_legal"][:, side]).sum()
                        serves[side, 2] += (server & terminal["success"]).sum()
                        serves[side, 3] += (server & terminal["verified"]).sum()
                        opening_returns[side] += (opening & ~server & terminal["opening_return"]).sum()
                winners = extras["rally_winner"][ids]
                resolved = extras["rally_resolved"][ids]
                for row in range(ids.numel()):
                    idx = int(ids[row])
                    winner = int(winners[row].item())
                    lengths.append(int(rally_age[idx].item()))
                    if bool(resolved[row]) and winner >= 0:
                        score[idx, winner] += 1
                        decisive += 1
                    else:
                        draws += 1
                rallies[ids] += 1
                rally_age[ids] = 0

            if steps % 200 == 0:
                print(
                    f"[progress] step {steps}  episodes min/mean/max "
                    f"{int(rallies.min())}/{rallies.float().mean():.1f}/{int(rallies.max())}  "
                    f"({time.perf_counter() - start:.0f}s)",
                    flush=True,
                )

            if bool((rallies >= args_cli.num_rallies).all()):
                break
    finally:
        level_played = len(raw._curriculum_levels) - 1
        env.close()

    elapsed = time.perf_counter() - start
    total = int(score.sum().item())
    p0 = int(score[:, 0].sum().item())
    p1 = int(score[:, 1].sum().item())
    summary = {
        "player0": str(args_cli.player0),
        "player1": str(args_cli.player1),
        "stage": args_cli.stage,
        "level": level_played,
        "spawn_x": list(env_cfg.spawn_x_range),
        "spawn_y": list(env_cfg.spawn_y_range),
        "num_envs": n,
        "rallies": total + draws,
        "complete": bool((rallies >= args_cli.num_rallies).all()),
        "score_player0": p0,
        "score_player1": p1,
        "player1_win_rate": p1 / max(total, 1),
        "player1_win_rate_incl_draws": p1 / max(total + draws, 1),
        "draw_rate": draws / max(total + draws, 1),
        "decisive_episodes": decisive,
        "draw_episodes": draws,
        "mean_rally_steps": sum(lengths) / max(len(lengths), 1),
        "mean_rally_seconds": sum(lengths) / max(len(lengths), 1) * float(raw.step_dt),
        "control_steps": steps,
        "wall_seconds": elapsed,
        "seed": args_cli.seed,
    }
    if env_cfg.planned_interception:
        summary["falls_by_side"] = falls.cpu().tolist()
        summary["return_of_serve_by_side"] = opening_returns.cpu().tolist()
        summary["serves_by_side"] = [
            dict(zip(("attempted", "height_legal_contact", "crossed_net", "verified"), row))
            for row in serves.cpu().tolist()
        ]
    print(json.dumps(summary, indent=2))
    if args_cli.output is not None:
        args_cli.output.parent.mkdir(parents=True, exist_ok=True)
        args_cli.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"[INFO] wrote {args_cli.output}")


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
