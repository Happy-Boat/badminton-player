"""Quantitatively evaluate opening returns for a hit_move checkpoint.

Every reset of a court is one opening-receive opportunity.  The policy is
 deterministic, the ball-machine curriculum is frozen at level 0, and no
curriculum state sidecar is read or written.

Example:
    python tools/eval_hit_move.py --checkpoint logs/model_20.pt \
        --num_envs 32 --opportunities 1024 --output artifacts/model_20_eval.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import statistics
import sys
import tempfile
from pathlib import Path

from isaaclab.app import AppLauncher


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return parsed


def _nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be nonnegative")
    return parsed


sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "rsl_rl"))

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", default="BadmintonLab-Game")
parser.add_argument(
    "--stage", default="hit_move", choices=("hit_move", "hit_move_p1", "p1_footwork", "p1_footwork_speed", "p1_front", "p1_front_net", "p1_front_net_l75", "p1_all", "p1_all_l90", "p1_l0_rehearsal", "hit_move_widen", "match", "planned_receive")
)
parser.add_argument("--checkpoint", required=True, help="Native RSL-RL checkpoint to evaluate.")
parser.add_argument("--legacy-checkpoint", action="store_true", help="Run a 124-input baseline on the planned court.")
parser.add_argument("--full-opponent-observations", action="store_true", help="Use the old planned actor inputs.")
parser.add_argument("--vary-opponent-stance", action="store_true",
                    help="Independently vary the opponent's position and yaw on planned ball-machine feeds.")
parser.add_argument("--num_envs", type=_positive_int, default=32, help="Number of parallel two-player courts.")
parser.add_argument("--level", type=_nonnegative_int, help="Evaluate only this stage curriculum level.")
parser.add_argument("--opportunities", type=_positive_int, default=1024, help="Number of completed opening receives.")
parser.add_argument("--seed", type=_nonnegative_int, default=42)
parser.add_argument("--output", type=Path, default=Path("artifacts/hit_move_eval.json"))
parser.add_argument("--max_steps", type=_positive_int, default=200_000, help="Safety cap on control steps.")
parser.add_argument("--no-freeze", action="store_true", help="Do not overwrite the passive action (diagnostic).")
parser.add_argument("--no-bench", action="store_true", help="Do not park the passive robot at the back line (diagnostic).")
parser.add_argument("--no-single-side", action="store_true", help="Run both robots as in hit_move (diagnostic).")
parser.add_argument(
    "--curriculum-state",
    type=Path,
    default=None,
    help="Evaluate at the ball-machine level recorded in this sidecar. The file is copied "
    "before use, so the training state file is never modified. Default: frozen level 0.",
)
parser.add_argument(
    "--feed-level",
    type=Path,
    default=None,
    help="JSON level (speed/elevation/launch_x/target_x/y_limit) that replaces the feed "
    "distribution, e.g. to probe the reach envelope outside the training box.",
)
parser.add_argument(
    "--feed-plan",
    type=Path,
    default=None,
    help="JSON curriculum level (with a 'shots' mix) or list of levels. Every listed level is "
    "unlocked, so the shared replay mix (current/previous/older) is what gets evaluated.",
)
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(headless=True, enable_cameras=False)
args_cli, hydra_args = parser.parse_known_args()
args_cli.headless = True
args_cli.enable_cameras = False
if args_cli.output.exists():
    parser.error(f"output already exists; refusing to overwrite: {args_cli.output}")
if args_cli.vary_opponent_stance and args_cli.stage != "planned_receive":
    parser.error("--vary-opponent-stance requires planned_receive.")
sys.argv = [sys.argv[0]] + hydra_args
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import badmintonlab_game.tasks  # noqa: F401,E402
import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from badmintonlab_game.tasks.manager_based.badmintonlab_game.dual_agent_env_cfg import (  # noqa: E402
    apply_stage,
)
from badmintonlab_game.tasks.manager_based.badmintonlab_game.mdp.shuttle import (  # noqa: E402
    shot_name,
)
from badmintonlab_game.tasks.manager_based.badmintonlab_game.shared_policy_wrapper import (  # noqa: E402
    SharedPolicyVecEnvWrapper,
)
from common import load_interception_warmstart, load_weights, prepare_agent_cfg  # noqa: E402
from isaaclab.utils.assets import retrieve_file_path  # noqa: E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

# These values are cleared or overwritten by the automatic reset in
# DualAgentBadmintonEnv.step(), before SharedPolicyVecEnvWrapper returns.
_SNAPSHOT_FIELDS = (
    "just_hit",
    "return_success_event",
    "net_fault",
    "out_fault",
    "last_hitter",
    "landing_event",
    "landing_local",
    # Phase 1.5 footwork ground truth.
    "intercept_distance",
    "intercept_lead",
    "body_gap_at_hit",
    "approach_event_height",
    "approach_event_distance",
    "passive_touch_event",
    "passive_touch_legal",
    "_episode_max_speed",
    "_episode_start_xy",
    "_path_length",
    "_approach_speed_sum",
    "_approach_speed_count",
)

_NUMERIC_METRICS = (
    "intercept_gap",
    "intercept_lead",
    "body_gap",
    "contact_height",
    "contact_distance",
    "approach_speed",
    "travel",
    "path_length",
    "travel_efficiency",
    "max_speed",
)

_BINARY_METRICS = (
    "receiver_contact",
    "net_cross",
    "valid_return",
    "valid_return_unresolved",
    "receiver_no_fall",
    "any_no_fall",
    "any_fall",
    "pre_first_hit_fall",
    "post_first_hit_fall",
    "receiver_pre_first_hit_fall",
    "receiver_post_first_hit_fall",
    "opponent_pre_first_hit_fall",
    "opponent_post_first_hit_fall",
    "receiver_fall",
    "opponent_fall",
    "net_fault",
    "out_fault",
    "receiver_net_fault",
    "receiver_out_fault",
    "opponent_net_fault",
    "opponent_out_fault",
)


def _court_dones(dones: torch.Tensor, court_count: int) -> torch.Tensor:
    """Reduce wrapper player dones to court dones without indexing reset state."""
    flat = dones.detach().reshape(-1).bool()
    if flat.numel() == 2 * court_count:
        return flat[:court_count] | flat[court_count:]
    if flat.numel() == court_count:
        return flat
    raise RuntimeError(f"Expected {court_count} or {2 * court_count} dones, got {flat.numel()}.")


def _falls(raw, env_ids=None) -> torch.Tensor:
    """Use the environment's termination-equivalent height/tilt fall test."""
    if env_ids is None:
        env_ids = torch.arange(raw.num_envs, device=raw.device)
    return torch.stack([raw._fallen(robot, env_ids) for robot in raw._robots], dim=1)


def _with_terminal_snapshot(current: torch.Tensor, snapshots: dict, name: str, done_ids: torch.Tensor):
    merged = current.clone()
    merged[done_ids] = snapshots[name]
    return merged


def _wilson95(count: int, total: int) -> list[float] | None:
    if total == 0:
        return None
    z = 1.959963984540054
    proportion = count / total
    denominator = 1.0 + z * z / total
    center = (proportion + z * z / (2.0 * total)) / denominator
    half_width = (
        z
        * math.sqrt(proportion * (1.0 - proportion) / total + z * z / (4.0 * total * total))
        / denominator
    )
    return [max(0.0, center - half_width), min(1.0, center + half_width)]


def _binary_summary(records: list[dict], name: str) -> dict:
    total = len(records)
    count = sum(bool(record[name]) for record in records)
    return {
        "count": count,
        "rate": count / total if total else None,
        "wilson95_ci": _wilson95(count, total),
    }


def _numeric_summary(records: list[dict], name: str) -> dict:
    values = sorted(
        float(record[name])
        for record in records
        if record.get(name) is not None and math.isfinite(float(record[name]))
    )
    if not values:
        return {"count": 0, "mean": None, "p50": None, "p90": None}
    def _q(q: float) -> float:
        if len(values) == 1:
            return values[0]
        position = q * (len(values) - 1)
        low = int(math.floor(position))
        high = min(low + 1, len(values) - 1)
        weight = position - low
        return values[low] * (1.0 - weight) + values[high] * weight

    return {
        "count": len(values),
        "mean": statistics.mean(values),
        "p50": _q(0.5),
        "p90": _q(0.9),
    }


def _summarize(records: list[dict]) -> dict:
    lengths = [record["episode_length"] for record in records]
    valid_returns = sum(bool(record["valid_return"]) for record in records)
    return {
        "opportunities": len(records),
        "successes": valid_returns,
        "net_crosses": sum(bool(record["net_cross"]) for record in records),
        "success_metric": "valid_return",
        "metrics": {
            name: _binary_summary(records, name)
            for name in (*_BINARY_METRICS, "planner_reachable")
            if name != "planner_reachable" or (records and name in records[0])
        },
        "movement": {name: _numeric_summary(records, name) for name in _NUMERIC_METRICS},
        "episode_length": {
            "count": len(lengths),
            "total": sum(lengths),
            "mean": statistics.mean(lengths) if lengths else None,
            "median": statistics.median(lengths) if lengths else None,
            "min": min(lengths) if lengths else None,
            "max": max(lengths) if lengths else None,
        },
    }


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg, agent_cfg) -> None:
    apply_stage(env_cfg, args_cli.stage)
    env_cfg.opponent_invariant_actor &= not (args_cli.legacy_checkpoint or args_cli.full_opponent_observations)
    env_cfg.independent_feed_opponent = args_cli.vary_opponent_stance
    env_cfg.interception_spawn_assist = False
    env_cfg.curriculum_window = 10**15
    if args_cli.no_single_side:
        env_cfg.single_side = False
        env_cfg.freeze_passive = False
    if args_cli.no_freeze:
        env_cfg.freeze_passive = False
    if args_cli.no_bench:
        env_cfg.passive_x = 3.35

    # apply_stage supplies exactly the level-0 feed.  Without a sidecar the feed
    # is frozen at level 0; with one, the env restores the unlocked levels and
    # keeps drawing them with the training replay mix.  Promotion cannot trigger
    # inside an evaluation (it needs a 50k-episode window), and the scratch copy
    # keeps any incidental write away from the training state.
    if args_cli.curriculum_state is not None:
        if not args_cli.curriculum_state.is_file():
            parser.error(f"curriculum state not found: {args_cli.curriculum_state}")
        scratch = Path(tempfile.mkdtemp(prefix="hit_move_eval_")) / "curriculum_state.json"
        shutil.copy(args_cli.curriculum_state, scratch)
        env_cfg.curriculum_enabled = True
        env_cfg.curriculum_state_path = str(scratch)
        print(f"[EVAL] curriculum restored from {args_cli.curriculum_state} (copy {scratch})", flush=True)
    else:
        env_cfg.curriculum_enabled = env_cfg.planned_interception
        env_cfg.curriculum_state_path = None
    if args_cli.level is not None:
        if args_cli.curriculum_state or args_cli.feed_level or args_cli.feed_plan:
            raise ValueError("--level cannot be combined with feed or curriculum state overrides.")
        if not env_cfg.curriculum_plan or args_cli.level >= len(env_cfg.curriculum_plan):
            raise ValueError(f"Invalid level {args_cli.level} for stage {args_cli.stage}.")
        env_cfg.curriculum_plan = [env_cfg.curriculum_plan[args_cli.level]]
        env_cfg.curriculum_enabled = True
    if args_cli.feed_level is not None:
        if not args_cli.feed_level.is_file():
            parser.error(f"feed level not found: {args_cli.feed_level}")
        level = json.loads(args_cli.feed_level.read_text(encoding="utf-8"))
        env_cfg.curriculum_enabled = False
        env_cfg.curriculum_state_path = None
        env_cfg.launch_speed_range = tuple(level["speed"])
        env_cfg.launch_elevation_range = tuple(level["elevation"])
        env_cfg.launch_x_range = tuple(level["launch_x"])
        env_cfg.launch_target_x = tuple(level["target_x"])
        env_cfg.launch_y_limit = float(level["y_limit"])
        print(f"[EVAL] feed level overridden from {args_cli.feed_level}: {level}", flush=True)
    if args_cli.feed_plan is not None:
        if not args_cli.feed_plan.is_file():
            parser.error(f"feed plan not found: {args_cli.feed_plan}")
        data = json.loads(args_cli.feed_plan.read_text(encoding="utf-8"))
        feed_plan_levels = data if isinstance(data, list) else [data]
        env_cfg.curriculum_enabled = True
        env_cfg.curriculum_state_path = None
        env_cfg.curriculum_plan = feed_plan_levels
        env_cfg.curriculum_unlock_all = True
        print(
            f"[EVAL] feed plan from {args_cli.feed_plan}: "
            f"{[level.get('name') for level in feed_plan_levels]}",
            flush=True,
        )
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = args_cli.seed
    agent_cfg = prepare_agent_cfg(agent_cfg)
    agent_cfg.seed = args_cli.seed
    if args_cli.device is not None:
        env_cfg.sim.device = args_cli.device
        agent_cfg.device = args_cli.device

    checkpoint = retrieve_file_path(args_cli.checkpoint)
    print(f"[EVAL] checkpoint {checkpoint}", flush=True)

    env = SharedPolicyVecEnvWrapper(
        gym.make(args_cli.task, cfg=env_cfg),
        clip_actions=agent_cfg.clip_actions,
    )
    raw = env.unwrapped
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    if args_cli.legacy_checkpoint:
        if not env_cfg.planned_interception:
            raise ValueError("--legacy-checkpoint requires the planned_receive stage.")
        load_interception_warmstart(runner, checkpoint)
    else:
        load_weights(runner, checkpoint)
    policy = runner.get_inference_policy(device=env.device)
    obs = env.get_observations()

    court_count = raw.num_envs
    device = raw.device
    snapshots: dict[str, torch.Tensor] = {}
    original_reset = raw._reset_idx

    def reset_with_snapshot(env_ids) -> None:
        if not isinstance(env_ids, torch.Tensor):
            env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=device)
        snapshots["env_ids"] = env_ids.detach().clone()
        for name in _SNAPSHOT_FIELDS:
            snapshots[name] = getattr(raw, name)[env_ids].detach().clone()
        snapshots["landing_target"] = raw._landing_target[env_ids].detach().clone()
        snapshots["shuttle_shot"] = raw._shuttle_shot[env_ids].detach().clone()
        snapshots["fell"] = _falls(raw, env_ids).detach().clone()
        if env_cfg.planned_interception:
            snapshots["opening_return"] = raw.opening_return[env_ids].clone()
            snapshots["opening_reachable"] = raw.opening_reachable[env_ids].clone()
        origins = raw.scene.env_origins[env_ids]
        snapshots["root_xy"] = torch.stack(
            [robot.data.root_pos_w[env_ids, :2] - origins[:, :2] for robot in raw._robots],
            dim=1,
        ).detach().clone()
        original_reset(env_ids)

    raw._reset_idx = reset_with_snapshot

    # Per-court state for the currently active opening opportunity.
    receiver = raw.initial_hitter.detach().clone()
    contact = torch.zeros(court_count, dtype=torch.bool, device=device)
    net_cross = torch.zeros_like(contact)
    return_completed = torch.zeros_like(contact)
    receiver_fault_after_cross = torch.zeros_like(contact)
    receiver_net_fault = torch.zeros_like(contact)
    receiver_out_fault = torch.zeros_like(contact)
    opponent_net_fault = torch.zeros_like(contact)
    opponent_out_fault = torch.zeros_like(contact)
    net_seen = torch.zeros_like(contact)
    out_seen = torch.zeros_like(contact)
    initial_falls = _falls(raw)
    fell = initial_falls.clone()
    pre_first_hit_fall = initial_falls.clone()
    post_first_hit_fall = torch.zeros_like(fell)
    age = torch.zeros(court_count, dtype=torch.long, device=device)

    records: list[dict] = []
    steps = 0
    try:
        while (
            simulation_app.is_running()
            and len(records) < args_cli.opportunities
            and steps < args_cli.max_steps
        ):
            with torch.inference_mode():
                obs, _, dones, _ = env.step(policy(obs))
            steps += 1
            age += 1
            court_dones = _court_dones(dones, court_count)
            done_ids = court_dones.nonzero(as_tuple=False).flatten()

            if done_ids.numel() > 0:
                snapshot_ids = snapshots.get("env_ids")
                if snapshot_ids is None or not torch.equal(done_ids, snapshot_ids):
                    raise RuntimeError("Terminal snapshot does not match the courts reset by this step.")
                events = {
                    name: _with_terminal_snapshot(getattr(raw, name), snapshots, name, done_ids)
                    for name in _SNAPSHOT_FIELDS
                }
                current_falls = _falls(raw)
                current_falls[done_ids] = snapshots["fell"]
            else:
                events = {name: getattr(raw, name) for name in _SNAPSHOT_FIELDS}
                current_falls = _falls(raw)

            receiver_column = receiver.view(-1, 1)
            receiver_hit = events["just_hit"].gather(1, receiver_column).squeeze(1)
            opponent_hit = events["just_hit"].gather(1, 1 - receiver_column).squeeze(1)
            crossed_now = events["return_success_event"].gather(1, receiver_column).squeeze(1)

            # A legal contact and fall observed at the same control-step boundary
            # is post-contact: contact edges are detected during physics substeps.
            contact = contact | receiver_hit
            net_cross = net_cross | crossed_now
            pre_first_hit_fall |= current_falls & ~contact.unsqueeze(1)
            post_first_hit_fall |= current_falls & contact.unsqueeze(1)
            fell |= current_falls

            new_net_fault = events["net_fault"] & ~net_seen
            new_out_fault = events["out_fault"] & ~out_seen
            receiver_fault = (new_net_fault | new_out_fault) & (events["last_hitter"] == receiver)
            receiver_net_fault |= new_net_fault & (events["last_hitter"] == receiver)
            receiver_out_fault |= new_out_fault & (events["last_hitter"] == receiver)
            opponent_net_fault |= new_net_fault & (events["last_hitter"] == 1 - receiver)
            opponent_out_fault |= new_out_fault & (events["last_hitter"] == 1 - receiver)
            receiver_fault_after_cross |= receiver_fault & net_cross
            net_seen |= events["net_fault"]
            out_seen |= events["out_fault"]

            landing_x = events["landing_local"][:, 0]
            landed_on_opponent_half = torch.where(
                receiver == 0,
                landing_x >= raw.cfg.court.net_x,
                landing_x < raw.cfg.court.net_x,
            )
            opponent_touch = events["passive_touch_event"] & events["passive_touch_legal"]
            opponent_finished_return = (
                opponent_hit
                | opponent_touch
                | (events["landing_event"] & landed_on_opponent_half)
            )
            return_completed |= net_cross & opponent_finished_return

            if done_ids.numel() > 0:
                valid_return = contact & net_cross & return_completed & ~receiver_fault_after_cross
                unresolved = contact & net_cross & ~return_completed & ~receiver_fault_after_cross
                any_fall = fell.any(dim=1)
                pre_any_fall = pre_first_hit_fall.any(dim=1)
                post_any_fall = post_first_hit_fall.any(dim=1)
                receiver_fell = fell.gather(1, receiver_column).squeeze(1)
                opponent_fell = fell.gather(1, 1 - receiver_column).squeeze(1)
                receiver_pre_fall = pre_first_hit_fall.gather(1, receiver_column).squeeze(1)
                receiver_post_fall = post_first_hit_fall.gather(1, receiver_column).squeeze(1)
                opponent_pre_fall = pre_first_hit_fall.gather(1, 1 - receiver_column).squeeze(1)
                opponent_post_fall = post_first_hit_fall.gather(1, 1 - receiver_column).squeeze(1)

                # Phase 1.5 movement ground truth for the completed opportunities.
                last_recv = receiver[done_ids]
                last_col = last_recv.view(-1, 1)
                last_col2 = last_recv.view(-1, 1, 1).expand(-1, 1, 2)

                def _pick2(tensor: torch.Tensor) -> torch.Tensor:
                    return tensor.gather(1, last_col).squeeze(1)

                start_xy = snapshots["_episode_start_xy"].gather(1, last_col2).squeeze(1)
                final_xy = snapshots["root_xy"].gather(1, last_col2).squeeze(1)
                travel = torch.linalg.norm(final_xy - start_xy, dim=-1)
                path_len = _pick2(snapshots["_path_length"])
                efficiency = torch.where(
                    path_len > 0.1,
                    travel / path_len.clamp(min=1e-6),
                    torch.full_like(path_len, float("nan")),
                ).clamp(max=2.0)
                speed_count = _pick2(snapshots["_approach_speed_count"])
                speed_sum = _pick2(snapshots["_approach_speed_sum"])
                approach_speed = torch.where(
                    speed_count > 0,
                    speed_sum / speed_count.clamp(min=1e-6),
                    torch.full_like(speed_sum, float("nan")),
                )
                intercept_gap = snapshots["intercept_distance"]
                intercept_lead = snapshots["intercept_lead"]
                body_gap = _pick2(snapshots["body_gap_at_hit"])
                body_gap = torch.where(
                    body_gap < 9.0, body_gap, torch.full_like(body_gap, float("nan"))
                )
                contact_height = _pick2(snapshots["approach_event_height"])
                contact_height = torch.where(
                    contact_height > 0.0,
                    contact_height,
                    torch.full_like(contact_height, float("nan")),
                )
                contact_distance = _pick2(snapshots["approach_event_distance"])
                contact_distance = torch.where(
                    contact_distance > 0.0,
                    contact_distance,
                    torch.full_like(contact_distance, float("nan")),
                )

                def _nan_to_none(values: torch.Tensor) -> list:
                    return [None if math.isnan(value) else value for value in values.cpu().tolist()]

                # Copy the small terminal batch once, rather than synchronizing
                # the GPU separately for every field of every opportunity.
                values = {
                    "receiver": receiver[done_ids].cpu().tolist(),
                    "feed_landing_x": snapshots["landing_target"][:, 0].cpu().tolist(),
                    "feed_landing_y": snapshots["landing_target"][:, 1].cpu().tolist(),
                    "feed_shot": [shot_name(index) for index in snapshots["shuttle_shot"].cpu().tolist()],
                    "episode_length": age[done_ids].cpu().tolist(),
                    "receiver_contact": contact[done_ids].cpu().tolist(),
                    "net_cross": net_cross[done_ids].cpu().tolist(),
                    "valid_return": (
                        snapshots["opening_return"] if env_cfg.planned_interception else valid_return[done_ids]
                    ).cpu().tolist(),
                    "valid_return_unresolved": unresolved[done_ids].cpu().tolist(),
                    "receiver_no_fall": (~receiver_fell[done_ids]).cpu().tolist(),
                    "any_no_fall": (~any_fall[done_ids]).cpu().tolist(),
                    "any_fall": any_fall[done_ids].cpu().tolist(),
                    "pre_first_hit_fall": pre_any_fall[done_ids].cpu().tolist(),
                    "post_first_hit_fall": post_any_fall[done_ids].cpu().tolist(),
                    "receiver_pre_first_hit_fall": receiver_pre_fall[done_ids].cpu().tolist(),
                    "receiver_post_first_hit_fall": receiver_post_fall[done_ids].cpu().tolist(),
                    "opponent_pre_first_hit_fall": opponent_pre_fall[done_ids].cpu().tolist(),
                    "opponent_post_first_hit_fall": opponent_post_fall[done_ids].cpu().tolist(),
                    "receiver_fall": receiver_fell[done_ids].cpu().tolist(),
                    "opponent_fall": opponent_fell[done_ids].cpu().tolist(),
                    "net_fault": events["net_fault"][done_ids].cpu().tolist(),
                    "out_fault": events["out_fault"][done_ids].cpu().tolist(),
                    "receiver_net_fault": receiver_net_fault[done_ids].cpu().tolist(),
                    "receiver_out_fault": receiver_out_fault[done_ids].cpu().tolist(),
                    "opponent_net_fault": opponent_net_fault[done_ids].cpu().tolist(),
                    "opponent_out_fault": opponent_out_fault[done_ids].cpu().tolist(),
                    "intercept_gap": _nan_to_none(
                        torch.where(
                            intercept_gap > 0.0,
                            intercept_gap,
                            torch.full_like(intercept_gap, float("nan")),
                        )
                    ),
                    "intercept_lead": _nan_to_none(
                        torch.where(
                            intercept_gap > 0.0,
                            intercept_lead,
                            torch.full_like(intercept_lead, float("nan")),
                        )
                    ),
                    "body_gap": _nan_to_none(body_gap),
                    "contact_height": _nan_to_none(contact_height),
                    "contact_distance": _nan_to_none(contact_distance),
                    "approach_speed": _nan_to_none(approach_speed),
                    "travel": travel.cpu().tolist(),
                    "path_length": path_len.cpu().tolist(),
                    "travel_efficiency": _nan_to_none(efficiency),
                    "max_speed": _pick2(snapshots["_episode_max_speed"]).cpu().tolist(),
                }
                if env_cfg.planned_interception:
                    values["planner_reachable"] = snapshots["opening_reachable"].cpu().tolist()
                for index in range(done_ids.numel()):
                    records.append({name: batch[index] for name, batch in values.items()})

                # The just-completed reset starts the next opportunity.  Include
                # its initial posture in whole-opportunity fall detection.
                new_falls = _falls(raw, done_ids)
                receiver[done_ids] = raw.initial_hitter[done_ids]
                for state in (
                    contact,
                    net_cross,
                    return_completed,
                    receiver_fault_after_cross,
                    receiver_net_fault,
                    receiver_out_fault,
                    opponent_net_fault,
                    opponent_out_fault,
                    net_seen,
                    out_seen,
                ):
                    state[done_ids] = False
                fell[done_ids] = new_falls
                pre_first_hit_fall[done_ids] = new_falls
                post_first_hit_fall[done_ids] = False
                age[done_ids] = 0

            if len(records) >= args_cli.opportunities:
                break
    finally:
        raw._reset_idx = original_reset
        env.close()

    complete = len(records) >= args_cli.opportunities
    result = {
        "schema_version": 1,
        "checkpoint": str(checkpoint),
        "opponent_invariant_actor": env_cfg.opponent_invariant_actor,
        "vary_opponent_stance": env_cfg.independent_feed_opponent,
        "seed": int(env_cfg.seed),
        "requested_opportunities": args_cli.opportunities,
        "actual_opportunities": len(records),
        "control_steps": steps,
        "complete": complete,
        "max_steps_reached": not complete and steps >= args_cli.max_steps,
        "config": {
            "task": args_cli.task,
            "stage": args_cli.stage,
            "level_override": args_cli.level,
            "num_envs": court_count,
            "policy_samples_per_step": env.num_envs,
            "opportunities": args_cli.opportunities,
            "max_steps": args_cli.max_steps,
            "seed": int(env_cfg.seed),
            "device": str(raw.device),
            "step_dt": float(raw.step_dt),
            "deterministic_policy": True,
            "rendering": False,
            "curriculum_enabled": bool(env_cfg.curriculum_enabled),
            "curriculum_frozen_level": (
                None if env_cfg.curriculum_enabled else 0
            ),
            "curriculum_state_path": (
                str(args_cli.curriculum_state) if args_cli.curriculum_state is not None else None
            ),
            "feed_level_path": (str(args_cli.feed_level) if args_cli.feed_level is not None else None),
            "feed_plan_path": (str(args_cli.feed_plan) if args_cli.feed_plan is not None else None),
            "launch_speed_range": list(env_cfg.launch_speed_range),
            "launch_elevation_range": list(env_cfg.launch_elevation_range),
            "launch_x_range": list(env_cfg.launch_x_range),
            "launch_target_x": list(env_cfg.launch_target_x),
            "launch_y_limit": float(env_cfg.launch_y_limit),
            "drag_randomization_scale": float(env_cfg.drag_randomization_scale),
            "clip_actions": agent_cfg.clip_actions,
        },
        "overall": _summarize(records),
        "per_side": {
            "p0": _summarize([record for record in records if record["receiver"] == 0]),
            "p1": _summarize([record for record in records if record["receiver"] == 1]),
        },
        "per_shot": {
            name: _summarize([record for record in records if record["feed_shot"] == name])
            for name in sorted({record["feed_shot"] for record in records})
        },
        "records": [
            {
                "receiver": int(record["receiver"]),
                "feed_shot": record["feed_shot"],
                "feed_landing_x": record["feed_landing_x"],
                "feed_landing_y": record["feed_landing_y"],
                "contact": bool(record["receiver_contact"]),
                "valid_return": bool(record["valid_return"]),
                "any_fall": bool(record["any_fall"]),
                "episode_length": record["episode_length"],
            }
            for record in records
        ],
    }

    encoded = json.dumps(result, indent=2, allow_nan=False)
    print(encoded, flush=True)
    args_cli.output.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation is race-safe as well as protecting earlier A/B runs.
    with args_cli.output.open("x", encoding="utf-8") as handle:
        handle.write(encoded)
        handle.write("\n")
    print(f"[EVAL] wrote {args_cli.output}", flush=True)


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
