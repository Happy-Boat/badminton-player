from __future__ import annotations

import math
from typing import TYPE_CHECKING

import isaaclab.sim as sim_utils
import torch
from isaaclab.assets import RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.sim.spawners.from_files.from_files import spawn_from_urdf
from isaaclab.sim.utils import bind_physics_material
from isaaclab.utils.math import quat_from_euler_xyz
from isaacsim.core.utils.stage import get_current_stage

from .practice import practice_assistance, practice_success, practice_weights
from .shuttle import SHOT_INDEX, plan_intercept, resolve_shot, sample_launch, sample_shot

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def spawn_urdf_with_racket_material(
    prim_path: str,
    cfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
):
    """Spawn the source robot and bind its racket material before replication.

    InteractiveScene replicates the source environment after all entities have
    been spawned.  Binding here therefore authors the material on editable
    source collision prims, which is inherited by every replicated instance.
    """
    prim = spawn_from_urdf(
        prim_path,
        cfg,
        translation=translation,
        orientation=orientation,
        **kwargs,
    )
    material_name = prim.GetPath().pathString.rsplit("/", 1)[-1].lower()
    material_path = f"/World/PhysicsMaterials/{material_name}_racket"
    material_cfg = sim_utils.RigidBodyMaterialCfg(
        static_friction=0.2,
        dynamic_friction=0.15,
        restitution=0.75,
        friction_combine_mode="average",
        restitution_combine_mode="max",
    )
    material_cfg.func(material_path, material_cfg)
    racket_prim = get_current_stage().GetPrimAtPath(f"{prim.GetPath().pathString}/racket_link")
    pending = [racket_prim]
    while pending:
        child = pending.pop()
        if child.IsInstance():
            child.SetInstanceable(False)
        pending.extend(child.GetChildren())
    bind_physics_material(
        f"{prim.GetPath().pathString}/racket_link",
        material_path,
        stage=get_current_stage(),
    )
    return prim


def reset_shuttle_drop_state(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg,
    canonical_position: tuple[float, float, float],
) -> None:
    """Drop the shuttle from a fixed mirrored point on a random player's side.

    ``canonical_position`` is specified for player 0 (the negative-x half).
    Player 1 resets mirror both horizontal coordinates, matching the canonical
    court transform used by the observations.  Linear and angular velocity are
    zero, so the first player must create the opening shot rather than receive
    a synthetic serve from the environment.
    """

    shuttle: RigidObject = env.scene[asset_cfg.name]
    device = shuttle.data.root_pos_w.device
    dtype = shuttle.data.root_pos_w.dtype

    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device=device)
    else:
        env_ids = env_ids.to(device=device)

    num_resets = len(env_ids)
    initial_hitter = torch.randint(0, 2, (num_resets,), device=device)
    canonical = torch.tensor(canonical_position, device=device, dtype=dtype).expand(num_resets, 3)
    mirror = torch.where(initial_hitter == 0, 1.0, -1.0).to(dtype=dtype).unsqueeze(-1)
    start_local = canonical.clone()
    start_local[:, :2] *= mirror

    root_state = torch.zeros((num_resets, 13), device=device, dtype=dtype)
    root_state[:, :3] = start_local + env.scene.env_origins[env_ids]
    root_state[:, 3] = 1.0
    shuttle.write_root_state_to_sim(root_state, env_ids=env_ids)

    env.initial_hitter[env_ids] = initial_hitter
    env._reset_last_hitter[env_ids] = -1


# Serve-ready arm pose written on serve rows at reset.  Must stay in sync with
# ``player_cfg._SERVE_READY_ARM`` / ``tools/gen_player_cfg.py``.  Verify the
# resulting sweet-spot position numerically (tools/probe_serve_pose_map.py)
# against the official opening drop (-2.55, 0, 2.20) before trusting it.
_SERVE_READY_ARM = {
    "Waist": 0.20,
    "Right_Shoulder_Pitch": 0.17,
    "Right_Shoulder_Roll": 0.79,
    "Right_Elbow_Pitch": -0.01,
    "Right_Elbow_Yaw": 1.58,
}

def _write_serve_ready_arm(robot, ids: torch.Tensor, pose: dict[str, float] | None = None) -> None:
    """Hold the serve-ready arm pose for the rows that are about to serve."""
    if ids.numel() == 0:
        return
    pose = _SERVE_READY_ARM if pose is None else pose
    joint_ids = [robot.joint_names.index(name) for name in pose]
    values = torch.tensor(
        [pose[name] for name in pose],
        device=ids.device,
        dtype=robot.data.root_pos_w.dtype,
    )
    pos = values.unsqueeze(0).expand(ids.numel(), -1)
    robot.write_joint_state_to_sim(pos, torch.zeros_like(pos), env_ids=ids, joint_ids=joint_ids)


def _write_root_pose(
    robot,
    env,
    ids: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor,
    z: torch.Tensor,
    yaw: torch.Tensor,
    roll: torch.Tensor | None = None,
    pitch: torch.Tensor | None = None,
) -> None:
    """Write a world-frame root pose with zero velocity."""
    pose = torch.zeros((ids.numel(), 13), device=ids.device, dtype=x.dtype)
    pose[:, 0] = x + env.scene.env_origins[ids, 0]
    pose[:, 1] = y + env.scene.env_origins[ids, 1]
    pose[:, 2] = z + env.scene.env_origins[ids, 2]
    if roll is None and pitch is None:
        pose[:, 3] = torch.cos(yaw * 0.5)
        pose[:, 6] = torch.sin(yaw * 0.5)
    else:
        roll = torch.zeros_like(yaw) if roll is None else roll
        pitch = torch.zeros_like(yaw) if pitch is None else pitch
        pose[:, 3:7] = quat_from_euler_xyz(roll, pitch, yaw)
    robot.write_root_state_to_sim(pose, env_ids=ids)


def _bench_passive_robot(env, env_ids: torch.Tensor) -> None:
    """Park the non-active robot behind its own back line.

    The widen drill trains one robot per rally.  The shared actor still emits
    an action for the other side, but the environment overwrites it with the
    default pose; parking it off the playable court keeps a legal return from
    bouncing off an idle opponent before the landing can be judged.
    """
    active = getattr(env, "active_side", None)
    robots = getattr(env, "_robots", None)
    if active is None or robots is None or not bool(getattr(env.cfg, "single_side", False)):
        return
    if not bool(getattr(env.cfg, "bench_passive", True)):
        # Opening-only drill: leave the frozen passive robot at the spawn it
        # was just given.  Its position is in the trained distribution, while
        # the back-line park (7.6 m) is not, and the return lands short of it.
        return
    for side, robot in enumerate(robots):
        rows = env_ids[(active[env_ids] >= 0) & (active[env_ids] != side)]
        # Serve rows keep the passive robot at the back-line spawn the harness
        # uses in ``BadmintonLab-Game-Play``: the evaluator always has both
        # players live on their own back line, and parking the receiver at
        # x = 7.6 m puts ``opponent_pos_court`` four sigma out of distribution.
        # Ball-machine rows still park it so a legal return cannot bounce off
        # an idle opponent, which is what the L/F3 retention drills were
        # trained against.
        serve_rows = getattr(env, "serve_active", None)
        if serve_rows is not None:
            rows = rows[~serve_rows[rows]]
        if rows.numel() == 0:
            continue
        sign = -1.0 if side == 0 else 1.0
        x = torch.full((rows.numel(),), sign * float(env.cfg.passive_x), device=rows.device)
        y = torch.zeros_like(x)
        z = torch.full_like(x, 0.70)
        yaw = torch.zeros_like(x)
        _write_root_pose(robot, env, rows, x, y, z, yaw)


def _replay_level_choices(env, n_levels: int, count: int, device, dtype) -> torch.Tensor:
    """Sample which unlocked level feeds each reset (current/previous/older)."""
    if n_levels <= 1:
        return torch.zeros(count, dtype=torch.long, device=device)
    current_w = float(getattr(env.cfg, "curriculum_replay_current", 0.60))
    previous_w = float(getattr(env.cfg, "curriculum_replay_previous", 0.25))
    older_w = float(getattr(env.cfg, "curriculum_replay_older", 0.15))
    if n_levels == 2:
        weights = torch.tensor((previous_w, current_w), device=device, dtype=dtype)
    else:
        older_each = older_w / max(n_levels - 2, 1)
        weights = torch.tensor(
            (older_each,) * (n_levels - 2) + (previous_w, current_w),
            device=device,
            dtype=dtype,
        )
    weights = weights / weights.sum().clamp(min=1e-6)
    return torch.multinomial(weights, count, replacement=True)


def _reset_serve_return_replay(env: ManagerBasedRLEnv, env_ids: torch.Tensor, asset_cfg: SceneEntityCfg) -> None:
    """Reset a receiver episode from a recorded post-serve shuttle state."""
    path = str(env.cfg.serve_return_replay_path)
    cache = getattr(env, "_serve_return_cache", None)
    if cache is None or cache.get("path") != path:
        cache = {"path": path, "state": torch.load(path, map_location="cpu", weights_only=False)["state"]}
        env._serve_return_cache = cache
    states = cache["state"].to(device=env.device, dtype=torch.float32)
    shuttle: RigidObject = env.scene[asset_cfg.name]
    count = env_ids.numel()
    sample = states[torch.randint(states.shape[0], (count,), device=env.device)].clone()
    server = torch.randint(0, 2, (count,), device=env.device)
    receiver = 1 - server
    sign = torch.where(server == 0, torch.ones_like(server, dtype=torch.float32), -torch.ones_like(server, dtype=torch.float32))
    mirror = sign.unsqueeze(-1)
    sample[:, 0:2] *= mirror
    sample[:, 7:9] *= mirror
    sample[:, 10:12] *= mirror
    origins = env.scene.env_origins[env_ids]
    root_state = torch.zeros((count, 13), device=env.device, dtype=torch.float32)
    root_state[:, :3] = sample[:, :3] + origins
    root_state[:, 3] = 1.0
    root_state[:, 7:10] = sample[:, 7:10]
    root_state[:, 10:13] = sample[:, 10:13]
    shuttle.write_root_state_to_sim(root_state, env_ids=env_ids)

    yaw_spread = 0.12
    for side, robot in enumerate(getattr(env, "_robots", [])):
        rows = receiver == side
        if bool(rows.any()):
            ids = env_ids[rows]
            side_sign = torch.where(
                torch.full((ids.numel(),), side, device=env.device) == 0,
                1.0,
                -1.0,
            )
            back = torch.empty(ids.numel(), device=env.device).uniform_(3.0, 3.7)
            root_x = -back * side_sign
            root_y = torch.empty(ids.numel(), device=env.device).uniform_(-0.3885, 0.3885) * side_sign
            base_yaw = torch.where(
                torch.full((ids.numel(),), side, device=env.device) == 0,
                torch.zeros(ids.numel(), device=env.device),
                torch.full((ids.numel(),), math.pi, device=env.device),
            )
            yaw = base_yaw + torch.empty(ids.numel(), device=env.device).uniform_(-yaw_spread, yaw_spread)
            _write_root_pose(
                robot,
                env,
                ids,
                root_x,
                root_y,
                torch.full((ids.numel(),), 0.70, device=env.device),
                yaw,
            )
            _write_serve_ready_arm(robot, ids)
    server_side = server
    env.initial_hitter[env_ids] = receiver
    env._reset_last_hitter[env_ids] = server_side
    env.last_hitter[env_ids] = server_side
    env.next_hitter[env_ids] = receiver
    env.serve_active[env_ids] = True
    env.serve_server[env_ids] = server_side
    env.serve_pending[env_ids] = False
    env.serve_success[env_ids] = True
    env.serve_hit_legal[env_ids] = False
    env.serve_hit_legal[env_ids, server_side] = True
    env.serve_wait_time[env_ids] = 0.0
    env.active_side[env_ids] = receiver
    env.approach_reward_pending[env_ids] = False
    env.approach_reward_pending[env_ids, receiver] = True
    env.return_opportunity_pending[env_ids] = False
    env.return_opportunity_pending[env_ids, receiver] = True
    env.return_hit_pending[env_ids] = False
    env.agent_state[env_ids] = env.READY
    env._landing_target[env_ids] = sample[:, :2]


def reset_shuttle_for_stage(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg,
    canonical_position: tuple[float, float, float],
) -> None:
    """Reset the shuttle according to the curriculum stage.

    ``shuttle_mode_probs`` selects between a parked shuttle, the evaluation
    opening drop, and a ball-machine launch.  A launch immediately puts the
    receiving player on turn, which is how the receive and cooperative-rally
    drills get realistic incoming shots.
    """
    shuttle: RigidObject = env.scene[asset_cfg.name]
    device = shuttle.data.root_pos_w.device
    dtype = shuttle.data.root_pos_w.dtype
    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device=device)
    else:
        env_ids = env_ids.to(device=device)
    num_resets = len(env_ids)
    assisted = getattr(env, "spawn_assistance_assigned", None)
    if assisted is not None:
        assisted[env_ids] = False
        env.contact_practice[env_ids] = False
    if getattr(env.cfg, "serve_return_replay_path", None):
        if hasattr(env, "_shuttle_shot"):
            env._shuttle_shot[env_ids] = -1
        _reset_serve_return_replay(env, env_ids, asset_cfg)
        return
    origins = env.scene.env_origins[env_ids]
    if hasattr(env, "_shuttle_shot"):
        env._shuttle_shot[env_ids] = -1
    if hasattr(env, "active_side"):
        env.active_side[env_ids] = -1
    if hasattr(env, "serve_active"):
        env.serve_active[env_ids] = False
        env.serve_server[env_ids] = -1
        env.serve_pending[env_ids] = False
        env.serve_hit_legal[env_ids] = False
        env.serve_success[env_ids] = False

    probabilities = torch.tensor(env.cfg.shuttle_mode_probs, device=device, dtype=dtype)
    probabilities = probabilities / probabilities.sum().clamp(min=1e-6)
    modes = torch.multinomial(probabilities, num_resets, replacement=True)

    root_state = torch.zeros((num_resets, 13), device=device, dtype=dtype)
    root_state[:, 3] = 1.0
    first_hitter = torch.zeros(num_resets, dtype=torch.long, device=device)
    last_hitter = torch.full((num_resets,), -1, dtype=torch.long, device=device)
    # Where this rally's shuttle is going to land (court-local xy), frozen for
    # the whole episode so distance shaping cannot be earned by standing still.
    landing_target = torch.zeros((num_resets, 2), device=device, dtype=dtype)

    levels = getattr(env, "_curriculum_levels", None)
    if levels is not None:
        env._shuttle_level[env_ids] = len(levels) - 1

    none_mask = modes == 0
    if bool(none_mask.any()):
        # Sentinel park: keep the shuttle exactly where the walk policy learned
        # to ignore it.  Randomizing the parked position moves the ball-height
        # observation by >10 sigma relative to the frozen empirical normalizer
        # and collapses the gait before it can adapt (2026-10-30 analysis).
        root_state[none_mask, :3] = origins[none_mask] + torch.tensor(
            (0.0, 0.0, 10.0), device=device, dtype=dtype
        )

    drop_mask = modes == 1
    if bool(drop_mask.any()):
        opener = torch.randint(0, 2, (num_resets,), device=device)
        canonical = torch.tensor(canonical_position, device=device, dtype=dtype).expand(num_resets, 3)
        mirror = torch.where(opener == 0, torch.ones_like(canonical[:, 0]), -torch.ones_like(canonical[:, 0]))
        if str(getattr(env.cfg, "feed_style", "drop")) == "toss":
            # High side toss: the shuttle starts near the net on the receiver's
            # side, arcs toward the player and passes chest height (~1.5 m).
            # The contact height is set by the feed, not by the policy's timing.
            toss_start = torch.stack(
                (
                    torch.full((num_resets,), -1.4, device=device, dtype=dtype),
                    torch.empty(num_resets, device=device).uniform_(-0.4, 0.4),
                    torch.empty(num_resets, device=device).uniform_(2.2, 2.3),
                ),
                dim=-1,
            )
            toss_start[:, 0] *= mirror
            toss_vel = torch.stack(
                (
                    torch.full((num_resets,), -2.5, device=device, dtype=dtype),
                    torch.empty(num_resets, device=device).uniform_(-0.3, 0.3),
                    torch.full((num_resets,), 1.5, device=device, dtype=dtype),
                ),
                dim=-1,
            )
            toss_vel[:, 0] *= mirror
            root_state[drop_mask, :3] = toss_start[drop_mask] + origins[drop_mask]
            root_state[drop_mask, 7:10] = toss_vel[drop_mask]
            first_hitter[drop_mask] = opener[drop_mask]
            # The feeder is the last hitter, so the first contact is a return,
            # not a serve (the serve-height rule must not fire at 1.5 m).
            last_hitter[drop_mask] = 1 - opener[drop_mask]
            landing_target[drop_mask] = toss_start[drop_mask, :2]
        else:
            start_local = canonical.clone()
            start_local[:, :2] *= mirror.unsqueeze(-1)
            root_state[drop_mask, :3] = start_local[drop_mask] + origins[drop_mask]
            first_hitter[drop_mask] = opener[drop_mask]
            last_hitter[drop_mask] = -1
            landing_target[drop_mask] = start_local[drop_mask, :2]
        if hasattr(env, "active_side"):
            env.active_side[env_ids[drop_mask]] = opener[drop_mask]

    launch_mask = modes == 2
    intercept_target = landing_target.clone()
    if bool(launch_mask.any()):
        receiver = torch.randint(0, 2, (num_resets,), device=device)
        launch_rows = torch.nonzero(launch_mask, as_tuple=False).flatten()
        launch_ids = env_ids[launch_rows]
        receiver_launch = receiver[launch_rows]
        levels = getattr(env, "_curriculum_levels", None)
        v2 = bool(levels) and "shots" in levels[0]
        curriculum = bool(getattr(env.cfg, "curriculum_enabled", False))
        if v2 and curriculum:
            level_choices = _replay_level_choices(env, len(levels), launch_rows.numel(), device, dtype)
            practice_level = getattr(env, "_opening_practice_level", None)
            practice_index = len(levels)
            if practice_level is not None:
                practice = torch.rand(level_choices.shape, device=device) < env.cfg.opening_practice_fraction
                level_choices.masked_fill_(practice, practice_index)
                levels = (*levels, practice_level)
            shot_of_row = torch.full(
                (num_resets,), -1, dtype=torch.long, device=device
            )
            for level in torch.unique(level_choices).tolist():
                level = int(level)
                sub = level_choices == level
                sub_rows = launch_rows[sub]
                sub_ids = launch_ids[sub]
                sub_receiver = receiver_launch[sub]
                level_spec = levels[level]
                practice = level == practice_index
                recorded_level = -1 if practice else level
                n_sub = int(sub_rows.numel())
                if n_sub == 0:
                    continue
                # A level can mix assignment serves with ball-machine feeds
                # (``serve_weight`` 0..1).  Serve rows own the drop above their
                # own half; feed rows own an incoming launch.
                serve_weight = float(
                    level_spec.get(
                        "serve_weight", 1.0 if level_spec.get("serve", False) else 0.0
                    )
                )
                serve_sub = torch.zeros(n_sub, dtype=torch.bool, device=device)
                if serve_weight > 0.0:
                    serve_sub = torch.rand(n_sub, device=device) < serve_weight
                feed_sub = ~serve_sub

                if bool(serve_sub.any()):
                    s_rows = sub_rows[serve_sub]
                    s_ids = sub_ids[serve_sub]
                    n_serve = int(s_rows.numel())
                    server = torch.randint(0, 2, (n_serve,), device=device)
                    receiver = 1 - server
                    side_sign = torch.where(
                        server == 0,
                        torch.ones(n_serve, device=device, dtype=dtype),
                        -torch.ones(n_serve, device=device, dtype=dtype),
                    )
                    spawn = level_spec.get("serve_spawn_x", env.cfg.serve_spawn_x)
                    back = torch.empty(n_serve, device=device, dtype=dtype).uniform_(
                        float(spawn[0]), float(spawn[1])
                    )
                    spawn_y = torch.empty(n_serve, device=device, dtype=dtype).uniform_(
                        float(env.cfg.serve_spawn_y[0]), float(env.cfg.serve_spawn_y[1])
                    )
                    # Canonical frame: player 0 owns the negative-x half.  The
                    # server stands ``back`` metres from the net, the mirror
                    # flips it for player 1.
                    root_x = -back * side_sign
                    root_y = spawn_y * side_sign
                    base_yaw = torch.where(
                        server == 0,
                        torch.zeros(n_serve, device=device, dtype=dtype),
                        torch.full((n_serve,), math.pi, device=device, dtype=dtype),
                    )
                    # Side-on serve stance: the canonical side turns by
                    # +serve_yaw (player 0) and -serve_yaw (mirrored player 1)
                    # so the forward-up racket pose lands on the fixed drop.
                    yaw_off = float(getattr(env.cfg, "serve_yaw", 0.0))
                    yaw_spread = (
                        0.12
                        if getattr(env.cfg, "stage", "") in ("serve_rally", "planned_match")
                        else 0.02
                    )
                    yaw = base_yaw + side_sign * yaw_off + torch.empty(
                        n_serve, device=device, dtype=dtype
                    ).uniform_(-yaw_spread, yaw_spread)
                    robots = getattr(env, "_robots", None)
                    if robots is not None:
                        stage_name = getattr(env.cfg, "stage", "")
                        for side, robot in enumerate(robots):
                            side_rows = server == side
                            if bool(side_rows.any()):
                                count = int(side_rows.sum())
                                root_z = 0.70 + torch.empty(
                                    count, device=device, dtype=dtype
                                ).uniform_(-0.01, 0.01)
                                root_roll = torch.empty(
                                    count, device=device, dtype=dtype
                                ).uniform_(-0.03, 0.03)
                                root_pitch = torch.empty(
                                    count, device=device, dtype=dtype
                                ).uniform_(-0.03, 0.03)
                                _write_root_pose(
                                    robot,
                                    env,
                                    s_ids[side_rows],
                                    root_x[side_rows],
                                    root_y[side_rows],
                                    root_z,
                                    yaw[side_rows],
                                    root_roll,
                                    root_pitch,
                                )
                                _write_serve_ready_arm(
                                    robot,
                                    s_ids[side_rows],
                                )
                            if stage_name in ("serve_rally", "match_serve", "planned_match"):
                                recv_rows = receiver == side
                                if bool(recv_rows.any()):
                                    # Evaluator geometry: the receiver waits at
                                    # its own mid-court reset box (|x| 3.0-3.7,
                                    # i.e. 0.5*half_length +- 0.35), not in the
                                    # ball-machine spawn box that ``apply_stage``
                                    # installs for the feed drills.  Leaving it
                                    # elsewhere trains ``opponent_pos_court`` on
                                    # positions the play harness never produces.
                                    recv_x = torch.empty(
                                        int(recv_rows.sum()),
                                        device=device,
                                        dtype=dtype,
                                    ).uniform_(
                                        float(env.cfg.serve_receiver_x[0]),
                                        float(env.cfg.serve_receiver_x[1]),
                                    )
                                    recv_y = torch.empty_like(recv_x).uniform_(
                                        float(env.cfg.serve_spawn_y[0]),
                                        float(env.cfg.serve_spawn_y[1]),
                                    )
                                    recv_yaw = torch.where(
                                        receiver[recv_rows] == 0,
                                        torch.zeros_like(recv_x),
                                        torch.full_like(recv_x, math.pi),
                                    ) + torch.empty_like(recv_x).uniform_(-0.12, 0.12)
                                    _write_root_pose(
                                        robot,
                                        env,
                                        s_ids[recv_rows],
                                        -recv_x * torch.where(
                                            receiver[recv_rows] == 0,
                                            torch.ones_like(recv_x),
                                            -torch.ones_like(recv_x),
                                        ),
                                        recv_y
                                        * torch.where(
                                            receiver[recv_rows] == 0,
                                            torch.ones_like(recv_x),
                                            -torch.ones_like(recv_x),
                                        ),
                                        0.70 + torch.empty_like(recv_x).uniform_(-0.01, 0.01),
                                        recv_yaw,
                                        torch.empty_like(recv_x).uniform_(-0.03, 0.03),
                                        torch.empty_like(recv_x).uniform_(-0.03, 0.03),
                                    )
                                    _write_serve_ready_arm(
                                        robot,
                                        s_ids[recv_rows],
                                    )
                    if level_spec.get("serve_absolute", False):
                        drop_cx = torch.full(
                            (n_serve,),
                            -abs(float(level_spec.get("serve_drop_x", -2.55))),
                            device=device,
                            dtype=dtype,
                        )
                        drop_cy = torch.zeros_like(drop_cx)
                    else:
                        # Start the drop relative to the server's ready racket
                        # (offset_x in front, offset_y sideways), then move it
                        # to the fixed match position on later levels.
                        drop_cx = -back + float(level_spec.get("serve_offset_x", 0.67))
                        drop_cy = spawn_y + float(level_spec.get("serve_offset_y", 0.0))
                    drop_x = drop_cx * side_sign
                    drop_y = drop_cy * side_sign
                    # Drop height: the official opening starts at 2.20 m, which
                    # gives the policy ~0.5 s between the reset and the legal
                    # contact window.  A policy that has never served spends
                    # that half second moving the racket away and never touches
                    # the shuttle (2026-11-20: 0% contact after 40 iterations).
                    # ``serve_drop_z_choices`` mixes shorter falls in so
                    # contact is discovered early, while the official height is
                    # still sampled every iteration.
                    choices = level_spec.get("serve_drop_z_choices")
                    if choices:
                        choice = torch.tensor(
                            tuple(float(c) for c in choices), device=device, dtype=dtype
                        )
                        drop_z = choice[
                            torch.randint(choice.numel(), (n_serve,), device=device)
                        ]
                    else:
                        drop_z = torch.full(
                            (n_serve,),
                            float(level_spec.get("serve_drop_z", 2.20)),
                            device=device,
                            dtype=dtype,
                        )
                    root_state[s_rows, :3] = torch.stack(
                        (drop_x, drop_y, drop_z), dim=-1
                    ) + origins[s_rows]
                    root_state[s_rows, 7:10] = 0.0
                    first_hitter[s_rows] = receiver
                    last_hitter[s_rows] = -1
                    landing_target[s_rows] = torch.stack((drop_x, drop_y), dim=-1)
                    intercept_target[s_rows] = landing_target[s_rows]
                    env.serve_server[s_ids] = server
                    env.serve_active[s_ids] = True
                    env.serve_pending[s_ids] = True
                    env.serve_hit_legal[s_ids] = False
                    env._shuttle_level[s_ids] = recorded_level
                    env.active_side[s_ids] = server

                if bool(feed_sub.any()):
                    items = level_spec.get("shots") or []
                    if not items:
                        raise RuntimeError(
                            f"level {level_spec.get('name')!r} has no feed shots"
                        )
                    f_rows = sub_rows[feed_sub]
                    f_ids = sub_ids[feed_sub]
                    f_receivers = sub_receiver[feed_sub]
                    mix = torch.tensor(
                        [max(float(item.get("weight", 1.0)), 0.0) for item in items],
                        device=device,
                        dtype=dtype,
                    )
                    mix = mix / mix.sum().clamp(min=1e-6)
                    if practice:
                        shot_ids = [SHOT_INDEX[item["type"]] for item in items]
                        success = practice_success(env._practice_counts)[shot_ids]
                        mix = practice_weights(mix, success)
                        assistance = practice_assistance(success)
                    shot_choices = torch.multinomial(
                        mix, int(f_rows.numel()), replacement=True
                    )
                    for item_index in torch.unique(shot_choices).tolist():
                        item_index = int(item_index)
                        mask = shot_choices == item_index
                        spec = resolve_shot(
                            items[item_index]["type"],
                            items[item_index].get("overrides"),
                        )
                        rows = f_rows[mask]
                        ids = f_ids[mask]
                        receivers = f_receivers[mask]
                        start, velocity, landing, intercept = sample_shot(
                            env, ids, receivers, spec,
                            practice_fraction=env.cfg.contact_practice_fraction if practice else 0.0,
                        )
                        root_state[rows, 7:10] = velocity
                        root_state[rows, :3] = start
                        first_hitter[rows] = receivers
                        last_hitter[rows] = 1 - receivers
                        landing_target[rows] = landing
                        intercept_target[rows] = intercept
                        # Joint spawn/feed sampling.  The level's spawn box is
                        # sampled first, then rejected if the receiver would
                        # start farther than ``max_reach`` from the intercept.
                        # A final projection guarantees a reachable pairing
                        # when the box corner and the feed corner disagree.
                        n_rows = int(rows.numel())
                        spawn_x = level_spec.get("spawn_x", env.cfg.spawn_x_range)
                        spawn_y = level_spec.get("spawn_y", env.cfg.spawn_y_range)
                        max_reach = float(level_spec.get("max_reach", 0.0))
                        side_sign = torch.where(
                            receivers == 0,
                            torch.ones(n_rows, device=device, dtype=dtype),
                            -torch.ones(n_rows, device=device, dtype=dtype),
                        )

                        def _draw_spawn() -> tuple[torch.Tensor, torch.Tensor]:
                            sx = torch.empty(n_rows, device=device, dtype=dtype).uniform_(
                                float(spawn_x[0]), float(spawn_x[1])
                            )
                            sy = torch.empty(n_rows, device=device, dtype=dtype).uniform_(
                                float(spawn_y[0]), float(spawn_y[1])
                            )
                            return sx * side_sign, sy * side_sign

                        root_x, root_y = _draw_spawn()
                        if max_reach > 0.0:
                            for _ in range(16):
                                dist = torch.linalg.norm(
                                    torch.stack(
                                        (root_x - intercept[:, 0], root_y - intercept[:, 1]),
                                        dim=-1,
                                    ),
                                    dim=-1,
                                )
                                bad = dist > max_reach
                                if not bool(bad.any()):
                                    break
                                bx, by = _draw_spawn()
                                root_x = torch.where(bad, bx, root_x)
                                root_y = torch.where(bad, by, root_y)
                            dist = torch.linalg.norm(
                                torch.stack(
                                    (root_x - intercept[:, 0], root_y - intercept[:, 1]),
                                    dim=-1,
                                ),
                                dim=-1,
                            )
                            bad = dist > max_reach
                            if bool(bad.any()):
                                scale = torch.where(
                                    bad,
                                    max_reach / dist.clamp(min=1e-6),
                                    torch.ones_like(dist),
                                )
                                root_x = intercept[:, 0] + (root_x - intercept[:, 0]) * scale
                                root_y = intercept[:, 1] + (root_y - intercept[:, 1]) * scale

                        if env.cfg.independent_feed_opponent:
                            # Draw the opponent independently of the shot
                            # and the receiver's resulting starting position.
                            opp_x = torch.empty_like(root_x).uniform_(2.6, 4.6) * side_sign
                            opp_y = torch.empty_like(root_y).uniform_(-1.5, 1.5)
                            opponent_xy = torch.stack((opp_x, opp_y), dim=-1)
                        else:
                            opponent_xy = -torch.stack((root_x, root_y), dim=-1)
                        assist = float(level_spec.get("assist_fraction", 0.0))
                        if practice or (env.cfg.interception_spawn_assist and assist > 0):
                            probability = assistance[item_index] if practice else assist
                            if not practice and env.cfg.planned_outcome_rewards:
                                probability = min(probability, 0.65)
                            help_spawn = torch.rand(n_rows, device=device) < probability
                            if practice and env.cfg.contact_practice_fraction > 0:
                                help_spawn |= env.contact_practice[ids]
                            selected = help_spawn.nonzero(as_tuple=True)[0]
                            if selected.numel() > 0:
                                assist_ids = ids[selected]
                                mirror = side_sign[selected, None]
                                root = torch.stack((root_x[selected], root_y[selected]), dim=-1) * mirror
                                pos = start[selected] - env.scene.env_origins[assist_ids]
                                vel = velocity[selected]
                                pos = torch.cat((mirror * pos[:, :2], pos[:, 2:]), dim=-1)
                                vel = torch.cat((mirror * vel[:, :2], vel[:, 2:]), dim=-1)
                                drag = env.shuttle_drag_estimate[assist_ids]
                                mass = float(env.cfg.shuttle_mass)
                                trajectory = (env._training_flight(pos, vel, drag, mass, 0.04, 75)
                                              if env._training_flight else None)
                                plan = plan_intercept(
                                    pos, vel, root, torch.zeros_like(root), drag, mass,
                                    serving=torch.zeros_like(assist_ids, dtype=torch.bool),
                                    speed_limit=level_spec["interception_speed"] if practice else env.cfg.interception_speed,
                                    trajectory=trajectory,
                                )
                                scale = (0.75 * plan.budget / plan.travel.clamp_min(1e-6)).clamp(max=1.0)
                                adjusted = plan.stance + scale[:, None] * (root - plan.stance)
                                if assisted is not None:
                                    assisted[assist_ids] = True
                                root = torch.where(plan.valid[:, None], adjusted, root) * mirror
                                root_x[selected], root_y[selected] = root.unbind(dim=-1)

                        robots = getattr(env, "_robots", None)
                        if robots is not None:
                            z = torch.full((n_rows,), 0.70, device=device, dtype=dtype)
                            for side, robot in enumerate(robots):
                                is_recv = receivers == side
                                px = torch.where(is_recv, root_x, opponent_xy[:, 0])
                                py = torch.where(is_recv, root_y, opponent_xy[:, 1])
                                base_yaw = 0.0 if side == 0 else math.pi
                                yaw_jitter = torch.empty(n_rows, device=device, dtype=dtype).uniform_(-0.10, 0.10)
                                if env.cfg.independent_feed_opponent:
                                    opponent_yaw = torch.empty_like(yaw_jitter).uniform_(-0.45, 0.45)
                                    yaw_jitter = torch.where(is_recv, yaw_jitter, opponent_yaw)
                                yaw = yaw_jitter + base_yaw
                                _write_root_pose(robot, env, ids, px, py, z, yaw)
                        shot_of_row[rows] = SHOT_INDEX[spec.name]
                        env.active_side[ids] = receivers
                    env._shuttle_level[f_ids] = recorded_level
            if hasattr(env, "_shuttle_shot"):
                env._shuttle_shot[launch_ids] = shot_of_row[launch_rows]
        elif levels is not None and curriculum and len(levels) > 1:
            # Difficulty replay: keep older ball-machine levels in the reset
            # distribution so the policy does not forget an easier feed after
            # the curriculum has moved on.
            level_choices = _replay_level_choices(env, len(levels), launch_rows.numel(), device, dtype)
            for level in torch.unique(level_choices).tolist():
                level = int(level)
                sub = level_choices == level
                sub_rows = launch_rows[sub]
                sub_ids = launch_ids[sub]
                sub_receiver = receiver_launch[sub]
                params = levels[level]
                start, velocity, landing, intercept = sample_launch(
                    env,
                    sub_ids,
                    sub_receiver,
                    speed_range=tuple(params["speed"]),
                    elevation_range=tuple(params["elevation"]),
                    target_x=tuple(params["target_x"]),
                    y_limit=float(params["y_limit"]),
                    launch_x_range=tuple(params["launch_x"]),
                )
                root_state[sub_rows, 7:10] = velocity
                root_state[sub_rows, :3] = start
                first_hitter[sub_rows] = sub_receiver
                last_hitter[sub_rows] = 1 - sub_receiver
                landing_target[sub_rows] = landing
                intercept_target[sub_rows] = intercept
            env._shuttle_level[launch_ids] = level_choices
            if hasattr(env, "active_side"):
                env.active_side[launch_ids] = receiver_launch
            if hasattr(env, "_shuttle_shot"):
                env._shuttle_shot[launch_ids] = SHOT_INDEX["slow_high"]
        else:
            if levels is not None:
                env._shuttle_level[launch_ids] = len(levels) - 1
            start, velocity, landing, intercept = sample_launch(
                env,
                launch_ids,
                receiver_launch,
                speed_range=env.cfg.launch_speed_range,
                elevation_range=env.cfg.launch_elevation_range,
                target_x=tuple(getattr(env.cfg, "launch_target_x", (-3.6, -2.0))),
                y_limit=float(getattr(env.cfg, "launch_y_limit", 2.0)),
                launch_x_range=tuple(getattr(env.cfg, "launch_x_range", (4.4, 6.0))),
            )
            root_state[launch_rows, :3] = start
            root_state[launch_rows, 7:10] = velocity
            first_hitter[launch_rows] = receiver_launch
            last_hitter[launch_rows] = 1 - receiver_launch
            landing_target[launch_rows] = landing
            intercept_target[launch_rows] = intercept
            if hasattr(env, "active_side"):
                env.active_side[launch_ids] = receiver_launch
            if hasattr(env, "_shuttle_shot"):
                env._shuttle_shot[launch_ids] = SHOT_INDEX["slow_high"]
    intercept_target[~launch_mask] = landing_target[~launch_mask]

    shuttle.write_root_state_to_sim(root_state, env_ids=env_ids)
    env.initial_hitter[env_ids] = first_hitter
    env._reset_last_hitter[env_ids] = last_hitter
    env._landing_target[env_ids] = landing_target
    env._intercept_target[env_ids] = intercept_target
    _bench_passive_robot(env, env_ids)
