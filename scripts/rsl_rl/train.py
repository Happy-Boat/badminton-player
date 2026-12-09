# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Train one PPO policy controlling both players on each badminton court."""

import argparse
import math
import os
import shutil
import sys
import time
from datetime import datetime
from inspect import signature

from isaaclab.app import AppLauncher

import cli_args

started_at = time.monotonic()
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", default="BadmintonLab-Game", help="Registered badminton task.")
parser.add_argument("--num_envs", type=int, default=None, help="Number of two-player courts.")
parser.add_argument("--seed", type=int, default=None, help="Random seed (-1 samples a seed).")
parser.add_argument("--max_iterations", type=int, default=None, help="Number of PPO iterations.")
parser.add_argument("--time-budget-hours", type=float, default=None, help="Wall time per training invocation.")
parser.add_argument("--warm-start", help="Load a native MLP actor and compatible critic with a fresh optimizer.")
parser.add_argument("--serve-teacher", help="Native MLP checkpoint or TorchScript expert for opening serves.")
parser.add_argument("--receive-teacher", help="Native MLP checkpoint or TorchScript expert for ball-machine returns.")
parser.add_argument("--teacher-updates", type=int, default=300, help="PPO updates over which teacher guidance decays.")
parser.add_argument("--specialist", choices=("serve", "rally"), help="Fine-tune only one phase in full serve-start matches.")
parser.add_argument("--partner-policy", help="Frozen TorchScript policy that plays the learner's other phase.")
parser.add_argument(
    "--reset-noise",
    action="store_true",
    help="Reset the action-noise std after resuming (a new skill needs exploration).",
)
parser.add_argument(
    "--noise-std",
    type=float,
    default=0.3,
    help="Action-noise std used by --reset-noise.",
)
parser.add_argument(
    "--reset-optimizer",
    action="store_true",
    help="Resume policy weights but start a fresh optimizer (resets Adam moments and a collapsed learning rate).",
)
parser.add_argument(
    "--learning-rate",
    type=float,
    default=None,
    help="Override the PPO learning rate after resume and apply it to the optimizer.",
)
parser.add_argument(
    "--stage",
    type=str,
    default="planned_receive",
    choices=(
        "stand",
        "walk",
        "move",
        "hit",
        "hit_feed",
        "hit_move",
        "hit_move_p1",
        "p1_footwork",
        "p1_footwork_speed",
        "p1_front",
        "p1_front_net",
        "p1_front_net_l75",
        "p1_all",
        "p1_all_l90",
        "receive_wild",
        "serve_return",
        "p1_l0_rehearsal",
        "hit_move_widen",
        "match",
        "match_serve",
        "match_duel",
        "match_duel_mixed",
        "match_bridge",
        "serve_bridge",
        "serve_rally",
        "receive",
        "coop",
        "selfplay",
        "planned_receive",
        "planned_match",
    ),
    help="Curriculum stage preset.",
)
parser.add_argument(
    "--reward-variant",
    choices=("fixed", "phase"),
    default="fixed",
    help="hit_move reward ablation; phase stops stale target rewards after the first hit.",
)
parser.add_argument(
    "--accelerated", action="store_true",
    help="Mix short, adaptive opening drills with the planned curriculum and full rallies.",
)
parser.add_argument(
    "--planned-rewards", choices=("dense", "outcome", "legacy"), default="dense",
    help="Choose outgoing-flight shaping, the previous outcome rewards, or the original rewards.",
)
parser.add_argument(
    "--fast-training", action="store_true",
    help="Fuse flight integration when Triton is available and skip substep diagnostic synchronization.",
)
parser.add_argument(
    "--opponent-pool", nargs="+", metavar="POLICY",
    help="Train planned_match against one or more frozen TorchScript policies, sampled per rally.",
)
parser.add_argument("--freeze-curriculum", action="store_true", help="Disable curriculum promotion for controlled runs.")
parser.add_argument("--distributed", action="store_true", help="Train using multiple GPUs.")
parser.add_argument("--video", action="store_true", help="Record training videos.")
parser.add_argument("--video_length", type=int, default=200, help="Video length in control steps.")
parser.add_argument("--video_interval", type=int, default=2000, help="Control steps between videos.")
parser.add_argument(
    "--legacy-physics",
    action="store_true",
    help="Use the pre-alignment 200 Hz physics for faster training; re-align before evaluation.",
)
parser.add_argument(
    "--passive-action-scale",
    type=float,
    default=None,
    help="Scale the frozen opponent's actions for a controlled both-live bridge.",
)
parser.add_argument(
    "--physics-hz",
    type=int,
    choices=(1000, 500, 250, 200),
    default=None,
    help="Temporary physics rate; control stays at 50 Hz. Re-align at 1 kHz before delivery.",
)
parser.add_argument(
    "--episode-length",
    type=float,
    default=None,
    help="Override episode length in seconds for staged both-live training.",
)
parser.add_argument(
    "--frozen-opponent",
    type=str,
    default=None,
    help="Train only the receiver against this frozen TorchScript server policy.",
)
parser.add_argument(
    "--learner-leg-scale",
    type=float,
    default=1.0,
    help="Scale leg actions for the receiver during frozen-opponent training.",
)
parser.add_argument(
    "--unlock-curriculum",
    action="store_true",
    help="Enable every level in the stage curriculum from the first reset.",
)
parser.add_argument(
    "--serve-return-data",
    type=str,
    default=None,
    help="Post-contact official serve states used to reset receiver-only training.",
)
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
if args_cli.time_budget_hours is not None and (
    not math.isfinite(args_cli.time_budget_hours) or args_cli.time_budget_hours <= 0 or args_cli.distributed
):
    parser.error("--time-budget-hours requires a positive finite duration and a single training process")
if args_cli.warm_start and (
    args_cli.stage not in ("planned_receive", "planned_match") or args_cli.resume or args_cli.checkpoint
):
    parser.error("--warm-start requires a planned stage and cannot be combined with --resume or --checkpoint")
if args_cli.serve_teacher or args_cli.receive_teacher:
    if (args_cli.stage != "planned_match" or args_cli.distributed or args_cli.frozen_opponent
            or args_cli.serve_return_data or args_cli.teacher_updates < 1):
        parser.error("Opening teachers require single-process planned_match with built-in openings and positive updates.")
if args_cli.accelerated and (
    args_cli.stage not in ("planned_receive", "planned_match")
    or args_cli.serve_return_data or args_cli.frozen_opponent
):
    parser.error("--accelerated requires planned_receive or planned_match with the built-in openings")
if args_cli.fast_training and (
    args_cli.stage not in ("planned_receive", "planned_match") or args_cli.planned_rewards == "legacy"
):
    parser.error("--fast-training requires a planned stage with dense or outcome rewards")
if args_cli.opponent_pool and (
    args_cli.stage != "planned_match" or args_cli.frozen_opponent or args_cli.serve_return_data
):
    parser.error("--opponent-pool uses planned_match with normal serving and receiving roles")
if args_cli.specialist:
    if (args_cli.stage != "planned_match" or not args_cli.partner_policy or not args_cli.opponent_pool
            or args_cli.accelerated or args_cli.serve_teacher or args_cli.receive_teacher
            or args_cli.unlock_curriculum or args_cli.planned_rewards == "legacy"):
        parser.error("Specialists require planned_match, --partner-policy, an opponent pool, and dense or outcome rewards.")
elif args_cli.partner_policy:
    parser.error("--partner-policy requires --specialist")
if args_cli.video:
    args_cli.enable_cameras = True
sys.argv = [sys.argv[0]] + hydra_args
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch
from rsl_rl.runners import OnPolicyRunner

from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import TerminationTermCfg
from isaaclab.utils.assets import retrieve_file_path
from isaaclab.utils.io import dump_yaml
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

import badmintonlab_game.tasks  # noqa: F401
from badmintonlab_game.tasks.manager_based.badmintonlab_game.dual_agent_env_cfg import apply_stage
from badmintonlab_game.tasks.manager_based.badmintonlab_game.mdp.terminations import opening_practice_done
from badmintonlab_game.tasks.manager_based.badmintonlab_game.shared_policy_wrapper import (
    FrozenOpponentVecEnvWrapper,
    SharedPolicyVecEnvWrapper,
)

from common import load_interception_warmstart, prepare_agent_cfg
from skill_transfer import OpeningSkillTransfer
from specialist_training import mask_inactive_policy_actions

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


class TrainingBudgetReached(Exception):
    """Stop between policy updates when the wall-time budget expires."""


def learn_until(runner, max_iterations: int, deadline: float) -> None:
    update = runner.alg.update
    step = runner.env.step
    updates = 0

    def check_budget() -> None:
        if time.monotonic() >= deadline:
            raise TrainingBudgetReached

    def bounded_step(actions):
        check_budget()
        return step(actions)

    def bounded_update():
        nonlocal updates
        check_budget()
        losses = update()
        updates += 1
        return losses

    if time.monotonic() >= deadline:
        print("[INFO] Time budget expired before training began.", flush=True)
        return
    runner.alg.update = bounded_update
    runner.env.step = bounded_step
    try:
        runner.learn(num_learning_iterations=max_iterations, init_at_random_ep_len=True)
    except TrainingBudgetReached:
        if updates:
            path = os.path.join(runner.log_dir, f"model_{runner.current_learning_iteration}.pt")
            tmp = f"{path}.tmp"
            runner.save(tmp)
            os.replace(tmp, path)
            print(f"[INFO] Time budget exhausted after {updates} updates; saved {path}", flush=True)
        else:
            print("[INFO] Time budget expired before the first policy update.", flush=True)
    finally:
        runner.alg.update = update
        runner.env.step = step


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg: ManagerBasedRLEnvCfg, agent_cfg: RslRlOnPolicyRunnerCfg):
    """Collect both players' experience and update their shared policy."""
    apply_stage(env_cfg, args_cli.stage, planned_rewards=args_cli.planned_rewards)
    if args_cli.specialist:
        env_cfg.curriculum_plan = env_cfg.curriculum_plan[-1:]
        env_cfg.shuttle_mode_probs = (0.0, 0.0, 1.0)
        if args_cli.specialist == "serve":
            env_cfg.rewards.serve_legal.weight = 6.0
            env_cfg.player_1_rewards.serve_legal.weight = 6.0
    env_cfg.fast_training = args_cli.fast_training
    env_cfg.opponent_invariant_actor &= not args_cli.full_opponent_observations
    env_cfg.independent_feed_opponent = env_cfg.opponent_invariant_actor
    if env_cfg.planned_interception:
        print(f"[INFO] Planned rewards: {args_cli.planned_rewards}", flush=True)
        print(f"[INFO] Opponent-independent actor: {env_cfg.opponent_invariant_actor}", flush=True)
    if env_cfg.planned_outcome_rewards and args_cli.stage == "planned_receive":
        env_cfg.terminations.opening_practice = TerminationTermCfg(func=opening_practice_done)
    if args_cli.accelerated:
        env_cfg.opening_practice_fraction = 0.30
        if env_cfg.planned_dense_rewards:
            env_cfg.contact_practice_fraction = 0.55
        env_cfg.terminations.opening_practice = TerminationTermCfg(func=opening_practice_done)
        print("[INFO] Accelerated curriculum: 30% opening practice at reset.", flush=True)
        if env_cfg.contact_practice_fraction:
            print("[INFO] Near-contact starts enabled for eligible auxiliary receives.", flush=True)
    if args_cli.passive_action_scale is not None:
        env_cfg.passive_action_scale = args_cli.passive_action_scale
        print(f"[INFO] Passive action scale: {env_cfg.passive_action_scale}", flush=True)
    if args_cli.episode_length is not None:
        env_cfg.episode_length_s = args_cli.episode_length
        print(f"[INFO] Episode length: {env_cfg.episode_length_s}s", flush=True)
    if args_cli.serve_return_data:
        env_cfg.serve_return_replay_path = args_cli.serve_return_data
        print(f"[INFO] Serve-return replay: {env_cfg.serve_return_replay_path}", flush=True)
    if args_cli.unlock_curriculum:
        env_cfg.curriculum_unlock_all = True
        env_cfg.curriculum_state_path = None
        print("[INFO] Curriculum unlocked: all stage levels active.", flush=True)
    if args_cli.frozen_opponent:
        env_cfg.single_side = False
        env_cfg.freeze_passive = False
        env_cfg.bench_passive = False
        env_cfg.passive_action_scale = 0.0
        print(f"[INFO] Frozen opponent: {args_cli.frozen_opponent}", flush=True)
    if args_cli.physics_hz is not None:
        env_cfg.sim.dt = 1.0 / args_cli.physics_hz
        env_cfg.decimation = round(0.02 / env_cfg.sim.dt)
        env_cfg.sim.render_interval = env_cfg.decimation
        print(
            f"[INFO] Physics override: hz={args_cli.physics_hz} dt={env_cfg.sim.dt} "
            f"decimation={env_cfg.decimation} control_hz={1.0 / (env_cfg.sim.dt * env_cfg.decimation):.1f}",
            flush=True,
        )
    if args_cli.legacy_physics:
        env_cfg.sim.dt = 0.005
        env_cfg.decimation = 4
        env_cfg.sim.render_interval = 4
        print(
            f"[INFO] Legacy physics: dt={env_cfg.sim.dt} decimation={env_cfg.decimation} "
            f"control_hz={1.0 / (env_cfg.sim.dt * env_cfg.decimation):.1f}",
            flush=True,
        )
    if args_cli.reward_variant == "phase":
        if args_cli.stage != "hit_move":
            raise ValueError("--reward-variant phase is only defined for hit_move")
        for rewards in (env_cfg.rewards, env_cfg.player_1_rewards):
            for name in ("track", "move_dir", "sprint"):
                getattr(rewards, name).params["stop_after_first_hit"] = True
    if args_cli.freeze_curriculum:
        env_cfg.curriculum_window = 10**15
    agent_cfg = prepare_agent_cfg(cli_args.update_rsl_rl_cfg(agent_cfg, args_cli))
    if env_cfg.planned_outcome_rewards:
        env_cfg.planned_reward_gamma = float(agent_cfg.algorithm.gamma)
        print(f"[INFO] Outcome rewards use the PPO discount {env_cfg.planned_reward_gamma:.6f}.", flush=True)
    if env_cfg.planned_interception and args_cli.experiment_name is None:
        agent_cfg.experiment_name = args_cli.stage
        if args_cli.specialist:
            agent_cfg.experiment_name += f"_{args_cli.specialist}"
    if args_cli.learning_rate is not None:
        agent_cfg.algorithm.learning_rate = args_cli.learning_rate
    if args_cli.num_envs is not None:
        env_cfg.scene.num_envs = args_cli.num_envs
    if args_cli.max_iterations is not None:
        agent_cfg.max_iterations = args_cli.max_iterations
    if args_cli.device is not None:
        env_cfg.sim.device = args_cli.device
        agent_cfg.device = args_cli.device
    if args_cli.distributed:
        if "cpu" in env_cfg.sim.device:
            raise ValueError("Distributed training requires a CUDA device.")
        env_cfg.sim.device = f"cuda:{app_launcher.local_rank}"
        agent_cfg.device = env_cfg.sim.device
        agent_cfg.seed += app_launcher.local_rank
    env_cfg.seed = agent_cfg.seed

    log_root = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
    env_cfg.curriculum_state_path = (
        None if args_cli.freeze_curriculum or args_cli.unlock_curriculum or args_cli.specialist
        else os.path.join(log_root, "curriculum_state.json")
    )
    resume_path = None
    if agent_cfg.resume:
        resume_path = (
            retrieve_file_path(args_cli.checkpoint)
            if args_cli.checkpoint
            else get_checkpoint_path(log_root, agent_cfg.load_run, agent_cfg.load_checkpoint)
        )
    run_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if agent_cfg.run_name:
        run_name += f"_{agent_cfg.run_name}"
    log_dir = os.path.join(log_root, run_name)
    env_cfg.log_dir = log_dir
    if env_cfg.planned_interception and env_cfg.curriculum_state_path:
        env_cfg.curriculum_state_path = os.path.join(log_dir, "curriculum_state.json")
        if resume_path:
            previous_state = os.path.join(os.path.dirname(resume_path), "curriculum_state.json")
            if os.path.isfile(previous_state):
                os.makedirs(log_dir, exist_ok=True)
                shutil.copyfile(previous_state, env_cfg.curriculum_state_path)
    print(f"[INFO] Logging experiment in: {log_dir}")

    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
    try:
        if args_cli.video:
            env = gym.wrappers.RecordVideo(
                env,
                video_folder=os.path.join(log_dir, "videos", "train"),
                step_trigger=lambda step: step % args_cli.video_interval == 0,
                video_length=args_cli.video_length,
                disable_logger=True,
            )
        if args_cli.opponent_pool:
            paths = [retrieve_file_path(path) for path in args_cli.opponent_pool]
            partner = retrieve_file_path(args_cli.partner_policy) if args_cli.partner_policy else None
            env = FrozenOpponentVecEnvWrapper(
                env, paths, clip_actions=agent_cfg.clip_actions,
                specialist=args_cli.specialist, partner_checkpoint=partner,
            )
            print(f"[INFO] Frozen opponent pool: {len(paths)} policies, {env.num_envs} learners per step.")
        elif args_cli.frozen_opponent:
            env = FrozenOpponentVecEnvWrapper(
                env,
                args_cli.frozen_opponent,
                clip_actions=agent_cfg.clip_actions,
                leg_action_scale=args_cli.learner_leg_scale,
            )
            print(
                f"[INFO] Frozen-opponent training: {env.court_count} receiver samples per step, "
                f"leg_scale={args_cli.learner_leg_scale}."
            )
        else:
            env = SharedPolicyVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
            print(f"[INFO] Self-play: {env.court_count} courts, {env.num_envs} player samples per step.")
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
        if args_cli.specialist:
            mask_inactive_policy_actions(runner.alg.policy)
        if os.path.isdir(os.path.join(os.path.dirname(__file__), "..", "..", ".git")):
            runner.add_git_repo_to_log(__file__)
        if args_cli.warm_start:
            warm_start = retrieve_file_path(args_cli.warm_start)
            critic_restored = load_interception_warmstart(runner, warm_start)
            parts = "actor and critic" if critic_restored else "actor"
            print(f"[INFO] Warm-started {parts} from {warm_start}", flush=True)
        if resume_path:
            print(f"[INFO] Resuming from: {resume_path}")
            if args_cli.reset_optimizer:
                if "load_cfg" in signature(runner.load).parameters:
                    runner.load(
                        resume_path,
                        load_cfg={"actor": True, "critic": True, "optimizer": False, "iteration": True},
                    )
                else:
                    runner.load(resume_path, load_optimizer=False)
                print("[INFO] Optimizer state reset (fresh Adam moments and learning rate)")
            else:
                runner.load(resume_path)
        if args_cli.learning_rate is not None:
            runner.alg.learning_rate = args_cli.learning_rate
            for param_group in runner.alg.optimizer.param_groups:
                param_group["lr"] = args_cli.learning_rate
            print(f"[INFO] Learning rate set to {args_cli.learning_rate}")
        if args_cli.reset_noise:
            # A checkpoint from a converged stage carries a tiny exploration
            # std (0.08 for standing), which cannot discover a new gait.
            policy = runner.alg.policy
            with torch.no_grad():
                if getattr(policy, "log_std", None) is not None:
                    policy.log_std.fill_(math.log(args_cli.noise_std))
                elif getattr(policy, "std", None) is not None:
                    policy.std.fill_(args_cli.noise_std)
            print(f"[INFO] Reset action noise std to {args_cli.noise_std}")
        teacher_paths = {
            role: retrieve_file_path(path)
            for role, path in (("serve", args_cli.serve_teacher), ("receive", args_cli.receive_teacher))
            if path
        }
        if teacher_paths:
            transfer = OpeningSkillTransfer(
                runner, teacher_paths, args_cli.teacher_updates, agent_cfg.policy.activation, agent_cfg.clip_actions
            )
            transfer.attach()
            print(f"[INFO] Opening teachers: {teacher_paths}; guidance decays over {args_cli.teacher_updates} updates.")
        dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
        dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)
        if args_cli.time_budget_hours is None:
            runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)
        else:
            learn_until(runner, agent_cfg.max_iterations, started_at + 3600 * args_cli.time_budget_hours)
    finally:
        env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
