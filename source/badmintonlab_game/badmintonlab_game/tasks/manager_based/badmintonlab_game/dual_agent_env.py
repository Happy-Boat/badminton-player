from __future__ import annotations

import json
import math
import os
from collections.abc import Sequence

import torch
from isaaclab.assets import Articulation, RigidObject
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import RewardManager
from isaaclab.sensors import ContactSensor
from isaaclab.utils.math import euler_xyz_from_quat, quat_apply_inverse

from badmintonlab_game.assets.court import is_net_fault, is_out_of_bounds

from .mdp.flight_backend import FlightRollout
from .mdp.outgoing import outgoing_quality
from .mdp.practice import practice_success, promotion_window_ready, update_practice_counts
from .mdp.shuttle import (
    SHOT_INDEX,
    estimate_drag_k,
    plan_intercept_world,
    predict_flight,
    predict_targets,
    resolve_shot,
    sample_launch,
)


def _move_toward(value: float, target: float, step: float) -> float:
    step = abs(step)
    if value < target:
        return min(value + step, target)
    return max(value - step, target)


class DualAgentBadmintonEnv(ManagerBasedRLEnv):
    """Two-player court whose learning interface is provided by SharedPolicyVecEnvWrapper.

    Rule handling deliberately mirrors the evaluation environment in the
    ``play`` branch:

    * hits are detected per physics substep from contact edges, so a sustained
      contact counts once;
    * hitting out of turn or above the serve-height limit ends the rally
      immediately with the offender as the loser;
    * rallies end only on landing / out / net / rule faults, never on posture.
    """

    READY = 0
    RECOVER = 1

    def __init__(self, cfg, render_mode=None, **kwargs):
        super().__init__(cfg=cfg, render_mode=render_mode, **kwargs)
        n = self.num_envs

        self.single_agent_action_dim = self.action_manager.get_term("player_0").action_dim
        self.agent_reward_buf = torch.zeros((n, 2), device=self.device)
        self.just_hit = torch.zeros((n, 2), dtype=torch.bool, device=self.device)
        self.initial_hitter = torch.zeros(n, dtype=torch.long, device=self.device)
        self.next_hitter = torch.zeros(n, dtype=torch.long, device=self.device)
        # Side that currently has to cover the court.  Equal to
        # ``initial_hitter`` for the opening-only drills; with ``rally_targets``
        # it follows ``next_hitter`` so the footwork shaping stays valid for
        # every exchange of a real rally (see ``_refresh_rally_targets``).
        self.receive_side = torch.zeros(n, dtype=torch.long, device=self.device)
        self.rally_targets = bool(getattr(cfg, "rally_targets", False))
        self.hit_count = torch.zeros((n, 2), dtype=torch.long, device=self.device)
        self.last_hitter = torch.full((n,), -1, dtype=torch.long, device=self.device)
        self.rally_resolved = torch.zeros(n, dtype=torch.bool, device=self.device)
        self.rally_just_resolved = torch.zeros(n, dtype=torch.bool, device=self.device)
        self.rally_loser = torch.full((n,), -1, dtype=torch.long, device=self.device)
        self.rally_winner = torch.full((n,), -1, dtype=torch.long, device=self.device)
        self.shuttle_landed = torch.zeros(n, dtype=torch.bool, device=self.device)
        self.prev_shuttle_pos_w = torch.zeros((n, 3), device=self.device)
        self.curr_shuttle_pos_w = torch.zeros((n, 3), device=self.device)
        self.net_fault = torch.zeros(n, dtype=torch.bool, device=self.device)
        self.out_fault = torch.zeros(n, dtype=torch.bool, device=self.device)
        self.serve_height_fault = torch.zeros(n, dtype=torch.bool, device=self.device)
        # Local x of the server's root at the serve contact.  It tells whether
        # the policy stepped past the drop (root x > -5.9) and is therefore
        # hitting the back/frame of the racket instead of its forward face.
        self.serve_contact_root_x = torch.zeros(n, device=self.device)
        self.double_hit_fault = torch.zeros(n, dtype=torch.bool, device=self.device)

        # Assignment-style opening serve: the shuttle is dropped above the
        # server's half, the server must hit it below 1.15 m, and the ball must
        # cross the net.  ``serve_active`` marks an episode that starts with a
        # serve; ``serve_server`` is the side that must hit the drop.
        self.serve_server = torch.full((n,), -1, dtype=torch.long, device=self.device)
        self.serve_active = torch.zeros(n, dtype=torch.bool, device=self.device)
        self.serve_pending = torch.zeros(n, dtype=torch.bool, device=self.device)
        # Seconds spent waiting for the opening hit.  A policy can otherwise
        # hover under the fixed drop and keep collecting the dense serve pose
        # kernels (move/windup/swing/face) for the whole 8 s episode without
        # ever contacting the shuttle; ``agent_serve_stall_penalty`` prices it.
        self.serve_wait_time = torch.zeros(n, device=self.device)
        self.serve_hit_legal = torch.zeros((n, 2), dtype=torch.bool, device=self.device)
        self.serve_success = torch.zeros(n, dtype=torch.bool, device=self.device)
        self.serve_success_event = torch.zeros((n, 2), dtype=torch.bool, device=self.device)
        # Single-robot drills: which side owns this rally (the server on a
        # serve row, the receiver on a feed row).  ``-1`` means no active side.
        self.active_side = torch.full((n,), -1, dtype=torch.long, device=self.device)
        # Diagnostic for the receive-only drills: how often a return reached the
        # frozen partner instead of the empty court (see ``_resolve_passive_touch``).
        self.passive_touch_count = torch.zeros(n, dtype=torch.long, device=self.device)
        # Compliance outcomes of the finished episode.  ``legal_return`` means
        # the receiver's shot landed inside the opponent court; ``legal_serve``
        # means the opening serve crossed the net, stayed under 1.15 m and
        # landed in.  Both are only valid at reset time (before they are
        # overwritten by the next reset).
        self.legal_return = torch.zeros(n, dtype=torch.bool, device=self.device)
        self.legal_serve = torch.zeros(n, dtype=torch.bool, device=self.device)
        self._episode_max_speed = torch.zeros((n, 2), device=self.device)

        self._in_contact = torch.zeros((n, 2), dtype=torch.bool, device=self.device)
        self._sub_prev_pos = torch.zeros((n, 3), device=self.device)
        self._sub_curr_pos = torch.zeros((n, 3), device=self.device)

        # Reset bookkeeping set by the shuttle reset event.
        self._reset_last_hitter = torch.full((n,), -1, dtype=torch.long, device=self.device)

        # One-shot reward events for the current control step.
        self.return_success_event = torch.zeros((n, 2), dtype=torch.bool, device=self.device)
        self.landing_event = torch.zeros(n, dtype=torch.bool, device=self.device)
        self.landing_local = torch.zeros((n, 3), device=self.device)
        self.coop_depth_event = torch.zeros((n, 2), dtype=torch.bool, device=self.device)
        self.coop_depth_x = torch.zeros((n, 2), device=self.device)
        self.coop_miss_event = torch.zeros((n, 2), dtype=torch.bool, device=self.device)
        self._skip_resolution = torch.zeros(n, dtype=torch.bool, device=self.device)
        self._coop_teleported = torch.zeros(n, dtype=torch.bool, device=self.device)
        self._approach_phi = torch.zeros((n, 2), device=self.device)
        # Potential shaping toward the predicted landing spot (footwork drill).
        self._landing_phi = torch.zeros((n, 2), device=self.device)
        # Potential shaping of the racket toward a low front-court shuttle
        # (``agent_net_racket_track``).  Kept separate from the landing
        # potential so both can run without one re-seeding the other.
        self._net_phi = torch.zeros((n, 2), device=self.device)
        self._net_phi_active = torch.zeros((n, 2), dtype=torch.bool, device=self.device)
        self._landing_target = torch.zeros((n, 2), device=self.device)
        self._intercept_target = torch.zeros((n, 2), device=self.device)
        # Potential shaping of the racket sweet spot toward the frozen serve
        # intercept point (``agent_serve_approach``).  ``_serve_phi_valid`` is
        # cleared on reset so the first post-reset step only initialises phi.
        self._serve_phi = torch.zeros((n, 2), device=self.device)
        self._serve_phi_valid = torch.zeros((n, 2), dtype=torch.bool, device=self.device)
        self.intercept_event = torch.zeros(n, dtype=torch.bool, device=self.device)
        self.intercept_fired = torch.zeros(n, dtype=torch.bool, device=self.device)
        self.intercept_distance = torch.zeros(n, device=self.device)
        self._episode_start_xy = torch.zeros((n, 2, 2), device=self.device)
        self._landing_active = torch.zeros((n, 2), dtype=torch.bool, device=self.device)

        # Landing-box curriculum state: widen the box once the receiver is
        # reliably arriving, never start from the full box (a 0.66 m/s walk
        # cannot cover it, so the first runs would only teach "give up").
        self._arrival_ema = 0.0
        self._curriculum_landings = 0
        self._curriculum_arrived = 0

        # Automatic ball-machine curriculum counters.  Promotion needs a high
        # return rate *and* a low fall rate over a large window, so extra
        # attempts alone cannot unlock a harder feed.
        self._curriculum_return_sum = 0.0
        self._curriculum_return_count = 0
        self._curriculum_fall_count = 0
        self._curriculum_episodes = 0
        self._curriculum_serve_sum = 0.0
        self._curriculum_serve_count = 0
        self._curriculum_hit_sum = 0.0

        # Unlocked ball-machine levels.  Older levels stay in the reset
        # distribution (difficulty replay) and the whole list is persisted so a
        # resumed run continues at its current level instead of level 0.
        self._curriculum_levels: list[dict] = []
        self._shuttle_level = torch.zeros(n, dtype=torch.long, device=self.device)
        # Shot archetype of the latest feed per court (index into SHOT_CATALOG).
        self._shuttle_shot = torch.full((n,), -1, dtype=torch.long, device=self.device)
        if self.cfg.curriculum_enabled:
            plan = getattr(self.cfg, "curriculum_plan", None)
            if plan:
                if bool(getattr(self.cfg, "curriculum_unlock_all", False)):
                    self._curriculum_levels = [
                        self._normalize_curriculum_level(item) for item in plan
                    ]
                else:
                    self._curriculum_levels = [self._normalize_curriculum_level(plan[0])]
            else:
                self._curriculum_levels = [
                    {
                        "speed": tuple(self.cfg.launch_speed_range),
                        "elevation": tuple(self.cfg.launch_elevation_range),
                        "launch_x": tuple(self.cfg.launch_x_range),
                        "target_x": tuple(self.cfg.launch_target_x),
                        "y_limit": float(self.cfg.launch_y_limit),
                    }
                ]
            self._load_curriculum_state()
            self._apply_curriculum_level(self._curriculum_levels[-1])
            if self.cfg.planned_interception:
                self._set_gates_from_level(self._curriculum_levels[-1])

        self._opening_practice_level = None
        if cfg.opening_practice_fraction > 0.0:
            mixed = next(level for level in reversed(cfg.curriculum_plan) if level["shots"])
            self._opening_practice_level = self._normalize_curriculum_level({
                **mixed,
                "name": "opening_practice",
                "serve_weight": 0.35 if cfg.stage == "planned_match" else 0.0,
                "serve_absolute": True,
                "interception_speed": 1.25,
            })
            self._practice_counts = torch.zeros((2, len(SHOT_INDEX)), device=self.device)

        self.outgoing_eval_step = torch.full((n, 2), -1, dtype=torch.long, device=self.device)

        self.approach_min_distance = torch.full((n, 2), torch.inf, device=self.device)
        self.approach_event_distance = torch.zeros((n, 2), device=self.device)
        self.approach_min_height = torch.zeros((n, 2), device=self.device)
        self.approach_event_height = torch.zeros((n, 2), device=self.device)
        self.approach_reward_event = torch.zeros((n, 2), dtype=torch.bool, device=self.device)
        self.approach_reward_pending = torch.zeros((n, 2), dtype=torch.bool, device=self.device)

        self.return_history_window = max(int(cfg.return_history_window), 1)
        self.return_history = torch.zeros((n, 2, self.return_history_window), dtype=torch.bool, device=self.device)
        self.return_history_next = torch.zeros((n, 2), dtype=torch.long, device=self.device)
        self.return_opportunity_slot = torch.full((n, 2), -1, dtype=torch.long, device=self.device)
        self.return_opportunity_pending = torch.zeros((n, 2), dtype=torch.bool, device=self.device)
        self.return_hit_pending = torch.zeros((n, 2), dtype=torch.bool, device=self.device)

        self.agent_state = torch.full((n, 2), self.READY, dtype=torch.long, device=self.device)

        self._shuttle: RigidObject = self.scene["shuttle"]
        self._robots: tuple[Articulation, Articulation] = (self.scene["robot_0"], self.scene["robot_1"])
        self._sweet_spot_ids = tuple(robot.find_bodies("racket_sweet_spot")[0][0] for robot in self._robots)
        # --- Phase 1.5 footwork instrumentation ---------------------------
        # Root-to-shuttle horizontal distance latched on the contact frame
        # (9.9 means "no contact latched").  ``body_at_contact`` reads this.
        self.body_gap_at_hit = torch.full((n, 2), 9.9, device=self.device)
        # Seconds between first entering the interception radius and the
        # 1.6 m crossing; ``early_arrival`` reads this.
        self.intercept_lead = torch.zeros(n, device=self.device)
        self._intercept_entry_step = torch.full((n, 2), -1, dtype=torch.long, device=self.device)
        # Per-step path length and projected approach speed (diagnostics).
        self._path_length = torch.zeros((n, 2), device=self.device)
        self._prev_root_xy = torch.zeros((n, 2, 2), device=self.device)
        self._approach_speed_sum = torch.zeros((n, 2), device=self.device)
        self._approach_speed_count = torch.zeros((n, 2), device=self.device)
        # Frozen passive pose, written back every control step so the partner
        # is a statue instead of a falling body that also changes the
        # opponent observation distribution.
        self._passive_root_pose = torch.zeros((n, 2, 7), device=self.device)
        self._passive_joint_pos = torch.zeros((n, 2, self._robots[0].num_joints), device=self.device)
        self.passive_touch_event = torch.zeros(n, dtype=torch.bool, device=self.device)
        # Per-episode task mask for the joint L+F3 curriculum.  True on net
        # feeds; reward functions gate the net-specific terms on it and gate the
        # high-contact L terms on its complement, so one policy can keep the
        # S2 back-court objective and the F3 net objective without the global
        # weight conflict that cost L 6-19 points in the first joint run.
        self.net_task_mask = torch.zeros(n, dtype=torch.bool, device=self.device)
        self.passive_touch_legal = torch.zeros(n, dtype=torch.bool, device=self.device)
        self._contacts: tuple[ContactSensor, ContactSensor] = (
            self.scene.sensors["racket_contact_0"],
            self.scene.sensors["racket_contact_1"],
        )
        self.player_1_reward_manager = RewardManager(cfg.player_1_rewards, self)
        # Per-environment drag randomization.  The policy never reads this
        # tensor; it only sees the online estimate below, which matches what a
        # real vision-based tracker could recover from the observed flight.
        spread = float(getattr(cfg, "drag_randomization_scale", 0.1))
        drag_scale = 1.0 + torch.empty((n, 1), device=self.device).uniform_(-1.0, 1.0) * spread
        self._drag_k = torch.full((n, 1), float(cfg.shuttle_drag_k), device=self.device) * drag_scale
        self._mass = float(cfg.shuttle_mass)
        self._g_vec = torch.tensor((0.0, 0.0, float(cfg.gravity_z)), device=self.device)
        # Online drag estimate from free-flight velocity changes.  It converges
        # within ~0.1 s of flight and is used by the observation predictor and
        # the launch-target prediction, so both agree with the actual shuttle.
        self._nominal_drag_k = float(cfg.shuttle_drag_k)
        self._track_drag = not cfg.planned_interception or spread > 0.0
        self._drag_estimate_alpha = float(getattr(cfg, "drag_estimate_alpha", 0.2))
        self.shuttle_drag_estimate = torch.full(
            (n, 1), self._nominal_drag_k, device=self.device
        )
        self._prev_shuttle_vel_w = torch.zeros((n, 3), device=self.device)
        if self.cfg.planned_interception:
            shots = len(SHOT_INDEX)
            self._curriculum_shot_counts = torch.zeros((3, shots), device=self.device)
            self.plan_contact = torch.zeros((n, 3), device=self.device)
            self.plan_stance = torch.zeros((n, 2), device=self.device)
            self.plan_time = torch.zeros(n, device=self.device)
            self.plan_slack = torch.zeros(n, device=self.device)
            self.plan_best_slack = torch.zeros(n, device=self.device)
            self.plan_valid = torch.zeros(n, dtype=torch.bool, device=self.device)
            self.plan_updated_step = torch.zeros(n, dtype=torch.long, device=self.device)
            self.opening_reachable = torch.zeros(n, dtype=torch.bool, device=self.device)
            self._episode_fell = torch.zeros((n, 2), dtype=torch.bool, device=self.device)
            self._currently_fallen = torch.zeros_like(self._episode_fell)
            self.opening_return = torch.zeros(n, dtype=torch.bool, device=self.device)
            self.spawn_assistance_assigned = torch.zeros_like(self.opening_return)
            self.contact_practice = torch.zeros_like(self.opening_return)
            self.verified_return = torch.zeros((n, 2), dtype=torch.bool, device=self.device)
            self.opening_return_event = torch.zeros_like(self.verified_return)
            if cfg.planned_outcome_rewards:
                self._planned_potential = torch.zeros((n, 2), device=self.device)
            self.verified_serve = torch.zeros_like(self.opening_return)
            self.verified_serve_event = torch.zeros_like(self.verified_return)
            self.verified_pressure = torch.zeros_like(self.verified_return, dtype=torch.float32)
            self._outgoing_pressure = torch.zeros_like(self.plan_time)
            self.outgoing_prediction = torch.zeros_like(self.plan_time)
            self._strike_handoff = torch.zeros_like(self.verified_pressure)
            self._shot_crossed_net = torch.zeros_like(self.opening_return)
            self._shot_is_return = torch.zeros_like(self.opening_return)
        self._training_flight = FlightRollout(self.device) if cfg.fast_training else None

    def _apply_serve_hold_bias(self, action: torch.Tensor) -> torch.Tensor:
        """Blend the serve-ready pose into the server's action while it serves.

        Starting from a checkpoint that has never served, the actor moves the
        racket off the drop within two control steps: the reset pose that put
        the face 0.03-0.26 m from the falling shuttle is irrelevant once the
        PD loop follows the policy instead.  Measured 2026-11-20: 0% legal
        contact over ~1000 serve rows in 45 iterations.

        This adds the fixed joint offset that reproduces the ready pose, the
        same trick the 2026-11-06 ``serve_contact`` ladder used to get its first
        contact samples.  ``serve_hold_bias`` sets the blend weight and decays
        linearly to zero over ``serve_hold_anneal_steps`` control steps, so the
        policy ends up producing the whole action itself -- the deployed
        TorchScript has no such bias, so leaving any of it in would be a
        train/deploy mismatch.
        """
        weight = float(getattr(self.cfg, "serve_hold_bias", 0.0) or 0.0)
        if weight <= 0.0:
            return action
        anneal = int(getattr(self.cfg, "serve_hold_anneal_steps", 0) or 0)
        if anneal > 0:
            progress = min(float(self.common_step_counter) / float(anneal), 1.0)
            weight *= 1.0 - progress
        if weight <= 1e-3:
            return action
        from .mdp.events import _SERVE_READY_ARM

        hold_pose = dict(_SERVE_READY_ARM)
        actions = action.to(self.device).clone().view(
            self.num_envs, 2, self.single_agent_action_dim
        )
        term = self.action_manager.get_term("player_0")
        default = self._robots[0].data.default_joint_pos[0]
        scale = term._scale
        if not torch.is_tensor(scale):
            scale = torch.full(
                (self.single_agent_action_dim,), float(scale), device=self.device
            )
        scale = scale.to(self.device).reshape(-1)
        if scale.numel() == 1:
            scale = scale.expand(self.single_agent_action_dim)
        bias = torch.zeros(self.single_agent_action_dim, device=self.device)
        hold_mask = torch.zeros(
            self.single_agent_action_dim, dtype=torch.bool, device=self.device
        )
        free_waist = bool(getattr(self.cfg, "serve_prior_free_waist", False))
        for name, value in hold_pose.items():
            if free_waist and name == "Waist":
                continue
            j = self._robots[0].joint_names.index(name)
            bias[j] = (float(value) - default[j].item()) / max(scale[j].item(), 1e-6)
            hold_mask[j] = True
        # Two-stage prior: READY+offsets while the shuttle is high, READY below.
        wind_offsets = getattr(self.cfg, "serve_windup_offsets", None) or {}
        bias_wind = bias.clone()
        for name, dv in wind_offsets.items():
            if name in hold_pose and bool(hold_mask[self._robots[0].joint_names.index(name)]):
                j = self._robots[0].joint_names.index(name)
                bias_wind[j] = bias[j] + float(dv) / max(scale[j].item(), 1e-6)
        sweep_offsets = getattr(self.cfg, "serve_sweep_offsets", None) or {}
        bias_sweep = bias.clone()
        for name, dv in sweep_offsets.items():
            if name in hold_pose and bool(hold_mask[self._robots[0].joint_names.index(name)]):
                j = self._robots[0].joint_names.index(name)
                bias_sweep[j] = bias[j] + float(dv) / max(scale[j].item(), 1e-6)
        z_start = float(getattr(self.cfg, "serve_windup_z", 1.9))
        z_low = float(getattr(self.cfg, "serve_prior_low", 0.95))
        serve = getattr(
            self, "serve_active", torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        ) & getattr(
            self, "serve_pending", torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        )
        server = getattr(
            self, "serve_server", torch.full((self.num_envs,), -1, dtype=torch.long, device=self.device)
        )
        ball_z = (self._shuttle.data.root_pos_w - self.scene.env_origins)[:, 2]
        for side in (0, 1):
            rows = serve & (server == side)
            if not bool(rows.any()):
                continue
            # Only the waist and racket arm are blended.  Blending every
            # joint leaves the legs with (1 - w) of the policy output, the
            # robot cannot hold its balance and the serve degrades to a
            # 0.87 m sag with 2-4% contact (2026-11-20 17:30 run).
            # NOTE: ``actions[rows, side][:, mask] = x`` writes into a
            # temporary copy (advanced indexing) and is silently lost;
            # the blended rows must be assigned back in one step.
            blended = actions[rows, side].clone()
            bz = ball_z[rows]
            hi = bz > z_start
            mid = (~hi) & (bz >= z_low)
            low = ~hi & ~mid
            def _mix(mask, target, w):
                if not bool(mask.any()):
                    return
                sub = blended[mask][:, hold_mask]
                sub = (1.0 - w) * sub + w * target[hold_mask]
                row = blended[mask]
                row[:, hold_mask] = sub
                blended[mask] = row
            _mix(hi, bias_wind, weight)
            _mix(mid, bias_sweep, weight)
            _mix(low, bias, 0.3 * weight)
            # Stand still while the opening is pending: the policy's feed-style
            # footwork drifts the root and carries the guided sweep off the
            # drop point (probe with zero leg action served legally).
            push = float(getattr(self.cfg, "serve_push", 0.0) or 0.0)
            push_hi = float(getattr(self.cfg, "serve_push_hi", 1.35))
            if push > 0.0:
                # Gated to the contact approach only (iter 12410: a full-fall
                # lean kept the body pitched and sent the ball down/back,
                # bvel -0.0074 despite 13% contact).
                staying = serve[rows] & (bz > z_low) & (bz < push_hi)
                if bool(staying.any()):
                    row = blended[staying]
                    for hip in range(self.single_agent_action_dim):
                        jn = self._robots[0].joint_names[hip]
                        if "Hip_Pitch" in jn:
                            row[:, hip] += -push / max(scale[hip].item(), 1e-6)
                    blended[staying] = row
            leg_bias = float(getattr(self.cfg, "serve_leg_bias", 0.0) or 0.0)
            if leg_bias > 0.0:
                stay = serve[rows] & (bz >= z_low)
                if bool(stay.any()):
                    rest_mask = ~hold_mask
                    sub = blended[stay][:, rest_mask]
                    sub = (1.0 - leg_bias) * sub
                    row = blended[stay]
                    row[:, rest_mask] = sub
                    blended[stay] = row
            actions[rows, side] = blended
        return actions.view(self.num_envs, -1)

    def step(self, action: torch.Tensor):
        """Advance physics, update event state, compute rewards, and handle resets."""
        # Remember where each player stood when the episode began, so the
        # footwork drill can report how far it actually travelled.
        fresh = self.episode_length_buf == 0
        if bool(fresh.any()):
            origins_xy = self.scene.env_origins[fresh][:, :2]
            for side, robot in enumerate(self._robots):
                self._episode_start_xy[fresh, side] = robot.data.root_pos_w[fresh, :2] - origins_xy
                self._prev_root_xy[fresh, side] = robot.data.root_pos_w[fresh, :2] - origins_xy
                # Snapshot the passive statue pose at its reset spawn.  The
                # capture must happen here, after the reset event has placed it
                # and before gravity can move it.
                self._passive_root_pose[fresh, side, :3] = robot.data.root_pos_w[fresh]
                self._passive_root_pose[fresh, side, 3:] = robot.data.root_quat_w[fresh]
                self._passive_joint_pos[fresh, side] = robot.data.joint_pos[fresh]
            self.body_gap_at_hit[fresh] = 9.9
            self.intercept_lead[fresh] = 0.0
            self._intercept_entry_step[fresh] = -1
            self._path_length[fresh] = 0.0
            self._approach_speed_sum[fresh] = 0.0
            self._approach_speed_count[fresh] = 0.0
        # Contact-first serve: hold the face-forward ready pose with a fixed
        # action bias and let PPO learn only the residual push.  Starting from
        # a random 5200 action, the policy moves the racket away from the drop,
        # which is why S0 never collected contact samples.
        if bool(getattr(self.cfg, "freeze_passive", False)):
            # Overwrite the non-active side's joint targets with the default
            # pose.  Its reward is zeroed below, so the overwritten samples
            # carry no policy gradient; the point is only to keep the idle
            # robot from wandering into a returning shuttle.
            actions = action.to(self.device).clone().view(
                self.num_envs, 2, self.single_agent_action_dim
            )
            sides = torch.arange(2, device=self.device).view(1, 2)
            passive = (self.active_side.view(-1, 1) >= 0) & (
                sides != self.active_side.view(-1, 1)
            )
            actions[passive] *= float(getattr(self.cfg, "passive_action_scale", 0.0))
            action = actions.view(self.num_envs, -1)
        action = self._apply_serve_hold_bias(action)
        self.action_manager.process_action(action.to(self.device))
        self.recorder_manager.record_pre_step()
        rendering = self.sim.has_gui() or self.sim.has_rtx_sensors()

        if self.cfg.planned_interception:
            self.verified_return.zero_()
            self.opening_return_event.zero_()
            self.verified_serve_event.zero_()
            self.verified_pressure.zero_()
        self.just_hit.zero_()
        self.rally_just_resolved.zero_()
        self.return_success_event.zero_()
        self.serve_success_event.zero_()
        self.landing_event.zero_()
        self.coop_depth_event.zero_()
        self.coop_miss_event.zero_()
        self._coop_teleported.zero_()
        self._skip_resolution.zero_()
        shuttle_active = bool(self.cfg.shuttle_active)
        start_pos = self._shuttle.data.root_pos_w.clone()
        self._sub_prev_pos.copy_(start_pos)

        for _ in range(self.cfg.decimation):
            self._sim_step_counter += 1
            self.action_manager.apply_action()
            if shuttle_active:
                if self._track_drag:
                    self._prev_shuttle_vel_w.copy_(self._shuttle.data.root_lin_vel_w)
                self._apply_shuttle_forces()
            self.scene.write_data_to_sim()
            self.sim.step(render=False)
            self.recorder_manager.record_post_physics_decimation_step()
            if self._sim_step_counter % self.cfg.sim.render_interval == 0 and rendering:
                self.sim.render()
            self.scene.update(dt=self.physics_dt)
            if not shuttle_active:
                continue
            self._sub_curr_pos.copy_(self._shuttle.data.root_pos_w)
            self._detect_landing()
            self._update_hits()
            if self.cfg.coop:
                self._maybe_coop_return()
            self._update_rally_result()
            if self._track_drag:
                self._update_drag_estimate(self._prev_shuttle_vel_w)
            self._sub_prev_pos.copy_(self._sub_curr_pos)

        self.episode_length_buf += 1
        self.common_step_counter += 1
        root_speed = torch.stack(
            [
                torch.linalg.norm(robot.data.root_lin_vel_w[:, :2], dim=-1)
                for robot in self._robots
            ],
            dim=1,
        )
        self._episode_max_speed = torch.maximum(self._episode_max_speed, root_speed)
        # Path length per player, for the travel-efficiency diagnostic.
        origins_xy = self.scene.env_origins[:, :2]
        roots_xy = torch.stack(
            [
                robot.data.root_pos_w[:, :2] - origins_xy
                for robot in self._robots
            ],
            dim=1,
        )
        self._path_length += torch.linalg.norm(roots_xy - self._prev_root_xy, dim=-1)
        self._prev_root_xy.copy_(roots_xy)
        self.prev_shuttle_pos_w.copy_(start_pos)
        self.curr_shuttle_pos_w.copy_(self._shuttle.data.root_pos_w)
        if shuttle_active:
            self._update_hit_state()
            self._update_receive_side()
            if self.cfg.planned_interception:
                refresh = self.just_hit.any(dim=-1)
                if self.common_step_counter % 4 == 0:
                    refresh |= ~self.rally_resolved
                self._refresh_interception_plan((refresh & ~self.rally_resolved).nonzero().flatten())
            else:
                self._refresh_rally_targets()
            self._update_approach_state()
            self._update_approach_speed(roots_xy)
            self._update_return_history()
            self._update_intercept_entry(roots_xy)
            self._update_intercept()
            self.serve_wait_time += self.serve_pending.float() * float(self.step_dt)
        self.reset_buf = self.termination_manager.compute()
        if self.cfg.planned_interception:
            self._currently_fallen = torch.stack(
                [self._fallen(robot, slice(None)) for robot in self._robots], dim=-1
            )
            self._first_fall = self._currently_fallen & ~self._episode_fell
            self._episode_fell |= self._currently_fallen
        self.reset_terminated = self.termination_manager.terminated
        self.reset_time_outs = self.termination_manager.time_outs
        reward_0 = self.reward_manager.compute(dt=self.step_dt)
        reward_1 = self.player_1_reward_manager.compute(dt=self.step_dt)
        self.approach_reward_event.zero_()
        self.agent_reward_buf = torch.stack((reward_0, reward_1), dim=1)
        if bool(getattr(self.cfg, "single_side", False)):
            sides = torch.arange(2, device=self.device).view(1, 2)
            self.agent_reward_buf *= (
                sides == self.active_side.view(-1, 1)
            ).to(self.agent_reward_buf.dtype)
            # The server earns its serve reward this step; from the next step
            # the receiver owns the active gradient for the return.
            served = self.serve_success_event.any(dim=1)
            if bool(served.any()):
                self.active_side[served] = 1 - self.serve_server[served]
        self.reward_buf = self.agent_reward_buf.mean(dim=1)

        self.extras["rally_resolved"] = self.rally_resolved.clone()
        self.extras["rally_winner"] = self.rally_winner.clone()
        self.extras["serve_height_fault"] = self.serve_height_fault.clone()
        self.extras["double_hit_fault"] = self.double_hit_fault.clone()

        reset_ids = self.reset_buf.nonzero(as_tuple=False).squeeze(-1)
        if len(reset_ids) > 0:
            # Preserve terminal serve metrics before reset clears the per-episode state.
            self.extras["serve_final"] = {
                "active": self.serve_active[reset_ids].clone(),
                "server": self.serve_server[reset_ids].clone(),
                "hit_count": self.hit_count[reset_ids].clone(),
                "hit_legal": self.serve_hit_legal[reset_ids].clone(),
                "success": self.serve_success[reset_ids].clone(),
                "winner": self.rally_winner[reset_ids].clone(),
                "height": self.approach_event_height[reset_ids].clone(),
                "landed": self.landing_event[reset_ids].clone(),
                "landing_local": self.landing_local[reset_ids].clone(),
                "net_fault": self.net_fault[reset_ids].clone(),
                "out_fault": self.out_fault[reset_ids].clone(),
            }
            if self.cfg.planned_interception:
                self.extras["serve_final"]["verified"] = self.verified_serve[reset_ids].clone()
                self.extras["serve_final"]["opening_return"] = self.opening_return[reset_ids].clone()
                self.extras["serve_final"]["falls"] = self._episode_fell[reset_ids].clone()
                if self._opening_practice_level is not None:
                    self.extras["serve_final"]["opening_practice"] = self._shuttle_level[reset_ids] < 0
            self.recorder_manager.record_pre_reset(reset_ids)
            self._reset_idx(reset_ids)
            self.recorder_manager.record_post_reset(reset_ids)
            # Refresh the data buffers so the first observation of the new
            # episode reflects the reset state (the evaluation env does this).
            self.scene.write_data_to_sim()
            self.sim.forward()
            new_pos = self._shuttle.data.root_pos_w[reset_ids]
            self.prev_shuttle_pos_w[reset_ids] = new_pos
            self.curr_shuttle_pos_w[reset_ids] = new_pos
            self._sub_prev_pos[reset_ids] = new_pos
            self._sub_curr_pos[reset_ids] = new_pos
        self.command_manager.compute(dt=self.step_dt)
        if "interval" in self.event_manager.available_modes:
            self.event_manager.apply(mode="interval", dt=self.step_dt)
        self.obs_buf = self.observation_manager.compute(update_history=True)
        return self.obs_buf, self.reward_buf, self.reset_terminated, self.reset_time_outs, self.extras

    def _apply_shuttle_forces(self):
        """Apply aerodynamic drag and gravity to the shuttlecock."""
        velocity = self._shuttle.data.root_lin_vel_w
        force = -self._drag_k * torch.linalg.norm(velocity, dim=-1, keepdim=True) * velocity + self._mass * self._g_vec
        force_b = quat_apply_inverse(self._shuttle.data.root_quat_w, force)
        self._shuttle.permanent_wrench_composer.set_forces_and_torques(
            forces=force_b.unsqueeze(1), torques=torch.zeros_like(force_b).unsqueeze(1), is_global=False
        )

    def _update_drag_estimate(self, prev_vel: torch.Tensor) -> None:
        """Track the per-court drag coefficient from free-flight physics."""
        measurable = (
            ~self._in_contact.any(dim=-1, keepdim=True)
            & ~self.rally_resolved.unsqueeze(-1)
            & ~self.shuttle_landed.unsqueeze(-1)
            & ~self._coop_teleported.unsqueeze(-1)
        )
        k_measured, valid = estimate_drag_k(
            prev_vel,
            self._shuttle.data.root_lin_vel_w,
            self.physics_dt,
            self._mass,
            self._nominal_drag_k,
        )
        update = measurable & valid
        alpha = self._drag_estimate_alpha
        estimate = self.shuttle_drag_estimate
        torch.where(update, (1.0 - alpha) * estimate + alpha * k_measured, estimate, out=estimate)

    def _detect_landing(self):
        """Latch the landed flag as soon as the shuttle reaches the court floor."""
        local_z = self._shuttle.data.root_pos_w[:, 2] - self.scene.env_origins[:, 2]
        self.shuttle_landed |= local_z <= self.cfg.shuttle_landing_detection_height

    def _update_hits(self):
        """Detect contact edges per physics substep and apply the hit rules."""
        contacts = torch.stack(
            [
                torch.linalg.norm(contact.data.force_matrix_w, dim=-1).flatten(1).amax(dim=1)
                > self.cfg.hit_contact_threshold
                for contact in self._contacts
            ],
            dim=1,
        )
        # A sustained contact is one hit until the racket separates.
        new_contacts = contacts & ~self._in_contact
        self._in_contact.copy_(contacts)
        height = self._shuttle.data.root_pos_w[:, 2] - self.scene.env_origins[:, 2]
        new_contacts = self._resolve_passive_touch(new_contacts)
        valid_hits = []
        for side in range(2):
            hit = new_contacts[:, side] & ~self.rally_resolved
            wrong_turn = hit & (self.next_hitter != side)
            high_serve = hit & (self.last_hitter < 0) & (height > self.cfg.max_serve_height)
            self.double_hit_fault |= wrong_turn
            self.serve_height_fault |= high_serve
            legal_serve = hit & (self.last_hitter < 0) & ~high_serve
            self.serve_hit_legal[:, side] |= (
                legal_serve & self.serve_active & (self.serve_server == side)
            )
            foul = wrong_turn | high_serve
            self.rally_winner.masked_fill_(foul, 1 - side)
            self.rally_loser.masked_fill_(foul, side)
            self.rally_resolved |= foul
            self.rally_just_resolved |= foul

            valid = hit & ~self.rally_resolved
            self.just_hit[:, side] |= valid
            self.hit_count[:, side] += valid.long()
            if self.cfg.planned_interception:
                completed = valid & self._shot_crossed_net
                self._mark_delivered_shot(completed, self.last_hitter)
                self._outgoing_pressure.masked_fill_(valid, 0.0)
                self.outgoing_prediction.masked_fill_(valid, 0.0)
                self._shot_crossed_net &= ~valid
                self._shot_is_return = torch.where(valid, self.last_hitter >= 0, self._shot_is_return)
            self.last_hitter.masked_fill_(valid, side)
            self.next_hitter.masked_fill_(valid, 1 - side)
            outgoing_step = self.outgoing_eval_step[:, side]
            torch.where(valid, self.episode_length_buf + 1, outgoing_step, out=outgoing_step)
            valid_hits.append(valid)

        # The dense rewards and scoring do not use the substep body-gap
        # diagnostics. Skip the per-substep CUDA synchronization in fast training.
        if self.cfg.fast_training:
            return
        # Read articulation positions only for substeps with a new hit. One
        # host check covers both players and retains the pre-contact geometry.
        if bool((valid_hits[0] | valid_hits[1]).any()):
            origins = self.scene.env_origins
            prev = self._sub_prev_pos - origins
            for side, valid in enumerate(valid_hits):
                root = self._robots[side].data.root_pos_w - origins
                gap = torch.linalg.norm(root[:, :2] - prev[:, :2], dim=-1)
                contact_gap = self.body_gap_at_hit[:, side]
                torch.where(valid, gap, contact_gap, out=contact_gap)
                serve_hit = valid & self.serve_active & (self.serve_server == side)
                torch.where(serve_hit, root[:, 0], self.serve_contact_root_x, out=self.serve_contact_root_x)

    def _resolve_passive_touch(self, new_contacts: torch.Tensor) -> torch.Tensor:
        """Award the point when the shuttle reaches the frozen partner.

        A receive-only drill (``single_side``) trains the robot that fields the
        ball machine's shuttle while its partner is held at the default pose at
        its normal spawn.  The frozen body is still a physical object standing
        in its own court, and the deeper curriculum levels put it right where a
        good return lands.  Crediting that contact as a hit by the frozen side
        would hand the trained robot a second exchange -- a rally against a
        statue, which is exactly what this drill must not produce, and it would
        also let a deflection off the frozen body be blamed on the trained side
        as a double hit.  The trained side already won the point the moment the
        shuttle reached the partner, so the rally ends here.

        The contact is marked as a legal return when the statue stands inside its
        own court (the normal case).  In real badminton hitting the opponent is
        a point, and it keeps the fixed evaluation's ``valid_return`` from
        under-counting every shot the statue happens to be standing in front
        of.  The flag is latched per episode so the episode-level gate can use
        it after the physics has moved the shuttle away.
        """
        if not bool(getattr(self.cfg, "single_side", False)):
            return new_contacts
        active = self.active_side
        live = active >= 0
        sides = torch.arange(2, device=self.device).view(1, 2)
        passive = (sides != active.view(-1, 1)) & live.view(-1, 1)
        touched = (
            (new_contacts & passive).any(dim=-1)
            & live
            & (self.last_hitter == active)
            & ~self.rally_resolved
        )
        torch.where(touched, active, self.rally_winner, out=self.rally_winner)
        torch.where(touched, 1 - active, self.rally_loser, out=self.rally_loser)
        self.rally_resolved |= touched
        self.rally_just_resolved |= touched
        self.passive_touch_count += touched
        self.passive_touch_event |= touched
        local = self._sub_curr_pos - self.scene.env_origins
        legal = ~is_out_of_bounds(local, self.cfg.court)
        torch.where(touched, legal, self.passive_touch_legal, out=self.passive_touch_legal)
        return new_contacts & ~touched[:, None]

    def _update_hit_state(self):
        """Advance the ready/recover state machine used by the shaping rewards."""
        self.agent_state[self.just_hit[:, 1], 0] = self.READY
        self.agent_state[self.just_hit[:, 0], 1] = self.READY
        self.agent_state[self.just_hit] = self.RECOVER

        for side in range(2):
            ready_ids = self.just_hit[:, 1 - side].nonzero(as_tuple=False).flatten()
            if ready_ids.numel() > 0:
                self.approach_reward_pending[ready_ids, side] = True
                self.approach_min_distance[ready_ids, side] = torch.inf
                slots = self.return_history_next[ready_ids, side]
                self.return_history[ready_ids, side, slots] = False
                self.return_history_next[ready_ids, side] = (slots + 1) % self.return_history_window
                self.return_opportunity_slot[ready_ids, side] = slots
                self.return_opportunity_pending[ready_ids, side] = True
                self.return_hit_pending[ready_ids, side] = False

    def _update_rally_result(self):
        """Resolve a rally per physics substep from shuttlecock events and rule faults.

        A robot falling or tilting is deliberately not a scoring event.  The
        rally continues until the shuttle lands, goes out, hits the net, or a
        player commits a hit-rule fault, so a policy cannot win merely by
        inducing an opponent posture that makes the opponent fall.
        """
        local = self._sub_curr_pos - self.scene.env_origins
        prev_local = self._sub_prev_pos - self.scene.env_origins
        active = ~self.rally_resolved & ~self._skip_resolution
        net_fault = is_net_fault(prev_local, local, self.cfg.court) & active
        out_fault = is_out_of_bounds(local, self.cfg.court) & active & (self.last_hitter >= 0)
        if self.cfg.planned_interception:
            sign = 1 - 2 * self.last_hitter
            net = self.cfg.court.net_x
            crossing = ((prev_local[:, 0] - net) * sign <= 0) & ((local[:, 0] - net) * sign > 0)
            self._shot_crossed_net |= active & crossing & ~net_fault & (self.last_hitter >= 0)
        shot_fault = net_fault | out_fault
        # Opening serve: the server's first legal hit counts once the shuttle
        # crosses the net plane.  ``serve_hit_legal`` is latched in
        # ``_update_hits`` only when the contact height was <= 1.15 m.
        prev_x, x = prev_local[:, 0], local[:, 0]
        crossed = torch.stack(((prev_x < 0.0) & (x >= 0.0), (prev_x > 0.0) & (x <= 0.0)), dim=-1)
        servers = torch.stack((self.serve_server == 0, self.serve_server == 1), dim=-1)
        pending = self.serve_active & self.serve_pending & active & ~shot_fault
        successful = pending[:, None] & servers & crossed & self.serve_hit_legal
        self.serve_success_event |= successful
        success = successful.any(dim=-1)
        self.serve_success |= success
        self.serve_pending &= ~success
        # Latch the first result: later physics substeps must not change it.
        hitter = torch.where(self.last_hitter >= 0, self.last_hitter, self.next_hitter)
        winner = torch.where(shot_fault, 1 - hitter, torch.full_like(hitter, -1))
        landed = active & self.shuttle_landed & ~shot_fault
        landing_side = (local[:, 0] >= self.cfg.court.net_x).long()
        winner = torch.where(landed, 1 - landing_side, winner)
        if self.cfg.planned_interception:
            valid_landing = landed & self._shot_crossed_net & (self.last_hitter == 1 - landing_side)
            self._mark_delivered_shot(valid_landing, self.last_hitter)
        newly = active & (shot_fault | landed)
        self.net_fault |= net_fault
        self.out_fault |= out_fault
        self.landing_event |= landed
        torch.where(landed[:, None], local, self.landing_local, out=self.landing_local)
        torch.where(newly, winner, self.rally_winner, out=self.rally_winner)
        torch.where(newly, 1 - winner, self.rally_loser, out=self.rally_loser)
        self.rally_resolved |= newly
        self.rally_just_resolved |= newly
        self._skip_resolution.zero_()

    def _mark_delivered_shot(self, mask: torch.Tensor, hitters: torch.Tensor) -> None:
        """Credit a return or a serve only when the opponent plays it or it lands in."""
        for side in (0, 1):
            delivered = mask & (hitters == side)
            returned = delivered & self._shot_is_return
            self.verified_return[:, side] |= returned
            self.verified_pressure[:, side] = torch.where(
                returned, self._outgoing_pressure, self.verified_pressure[:, side]
            )
            opening = returned & (self.initial_hitter == side) & (self.hit_count[:, side] == 1)
            self.opening_return_event[:, side] |= opening & ~self.opening_return
            self.opening_return |= opening
            served = delivered & ~self._shot_is_return & self.serve_hit_legal[:, side] & ~self.verified_serve
            self.verified_serve_event[:, side] |= served
            self.verified_serve |= served

    def _refresh_interception_plan(self, ids: torch.Tensor, *, predict_outgoing: bool = True) -> None:
        if ids.numel() == 0:
            return
        receiver = self.next_hitter[ids]
        origins = self.scene.env_origins[ids]
        root = torch.stack([robot.data.root_pos_w[ids, :2] for robot in self._robots], dim=1) - origins[:, None, :2]
        root_velocity = torch.stack([robot.data.root_lin_vel_w[ids, :2] for robot in self._robots], dim=1)
        pos = self._shuttle.data.root_pos_w[ids] - origins
        vel = self._shuttle.data.root_lin_vel_w[ids]
        drag = self.shuttle_drag_estimate[ids]
        last_hitter = self.last_hitter[ids]
        trajectory = None
        if self._training_flight or (predict_outgoing and self.cfg.planned_dense_rewards):
            rollout = self._training_flight or predict_flight
            trajectory = rollout(pos, vel, drag, self._mass, 0.04, 75)
        plan = plan_intercept_world(pos, vel, root, root_velocity, receiver, last_hitter, drag, trajectory)
        if predict_outgoing and self.cfg.planned_dense_rewards:
            actual_shot = (self.hit_count[ids].sum(dim=-1) > 0) & (last_hitter >= 0)
            in_play = actual_shot.nonzero(as_tuple=True)[0]
            if in_play.numel():
                # Mirror by the current receiver, so a legal shot travels
                # toward negative x. Reuse the interception integration.
                active_ids = ids[in_play]
                sign = (1 - 2 * receiver[in_play])[:, None]
                mirror = torch.cat((sign, sign, torch.ones_like(sign)), dim=-1)
                court = self.cfg.court
                half_width = court.singles_half_width if court.use_singles_bounds else court.doubles_half_width
                canonical = trajectory[:, in_play] * mirror
                canonical[..., 0] -= court.net_x * sign[:, 0]
                self.outgoing_prediction[active_ids] = outgoing_quality(
                    canonical, self._shot_crossed_net[active_ids], half_length=court.half_length,
                    half_width=half_width, net_center=court.net_center_height,
                    net_edge=court.net_edge_height, net_half_width=court.doubles_half_width,
                )
        self.plan_contact[ids] = plan.contact
        self.plan_stance[ids] = plan.stance
        self.plan_time[ids] = plan.time
        self.plan_slack[ids] = (plan.budget - plan.travel).clamp(-2.0, 2.0)
        self.plan_best_slack[ids] = plan.best_slack
        self.plan_valid[ids] = plan.valid
        self.plan_updated_step[ids] = self.common_step_counter
        new_shot = self.just_hit[ids].any(dim=-1)
        pressure = ((0.45 - plan.best_slack) / 1.35).clamp(0.0, 1.0)
        self._outgoing_pressure[ids] = torch.where(
            new_shot, pressure, self._outgoing_pressure[ids]
        )
        self._intercept_target[ids] = self.plan_stance[ids]

    def interception_time_left(self) -> torch.Tensor:
        elapsed = (self.common_step_counter - self.plan_updated_step) * self.step_dt
        return (self.plan_time - elapsed).clamp_min(0.0)


    def _update_approach_state(self) -> None:
        """Track minimum racket distance while a READY agent receives the shuttlecock."""
        local = self.curr_shuttle_pos_w - self.scene.env_origins
        previous_local = self.prev_shuttle_pos_w - self.scene.env_origins
        for side, robot in enumerate(self._robots):
            sign = 1.0 if side == 0 else -1.0
            min_height = float(self.cfg.approach_min_height)
            max_height = float(self.cfg.approach_max_height)
            canonical_x = sign * local[:, 0]
            in_window = (local[:, 2] >= min_height) & (local[:, 2] <= max_height)
            tracking = (
                (self.agent_state[:, side] == self.READY)
                & self.approach_reward_pending[:, side]
                & in_window
                & (canonical_x < 0.0)
            )
            sweet_pos = robot.data.body_pos_w[:, self._sweet_spot_ids[side]]
            distance = torch.linalg.norm(self._shuttle.data.root_pos_w - sweet_pos, dim=-1)
            better = tracking & (distance < self.approach_min_distance[:, side])
            self.approach_min_distance[:, side] = torch.where(
                better, distance, self.approach_min_distance[:, side]
            )
            self.approach_min_height[:, side] = torch.where(
                better, local[:, 2], self.approach_min_height[:, side]
            )

            hit = self.just_hit[:, side]
            crossed_interval = (previous_local[:, 2] >= max_height) & (local[:, 2] < min_height)
            missed = (
                (self.agent_state[:, side] == self.READY)
                & self.approach_reward_pending[:, side]
                & (previous_local[:, 2] >= min_height)
                & (local[:, 2] < min_height)
                & ((self.approach_min_distance[:, side] < torch.inf) | crossed_interval)
                & (canonical_x < 0.0)
            )
            completed = self.approach_reward_pending[:, side] & (hit | missed)
            event_distance = torch.where(
                self.approach_min_distance[:, side] < torch.inf,
                self.approach_min_distance[:, side],
                distance,
            )
            distance_buf = self.approach_event_distance[:, side]
            height_buf = self.approach_event_height[:, side]
            torch.where(completed, event_distance, distance_buf, out=distance_buf)
            torch.where(completed, self.approach_min_height[:, side], height_buf, out=height_buf)
            self.approach_reward_event[:, side] |= completed
            self.approach_reward_pending[:, side] &= ~completed
            self.approach_min_distance[:, side].masked_fill_(completed, torch.inf)
            self.approach_min_height[:, side].masked_fill_(completed, 0.0)

    def _update_receive_side(self) -> None:
        """Publish which side currently has to cover the court."""
        if self.rally_targets:
            self.receive_side = torch.where(
                self.rally_resolved, self.initial_hitter, self.next_hitter
            )
        else:
            self.receive_side = self.initial_hitter

    def _refresh_rally_targets(self) -> None:
        """Re-aim the frozen landing/interception targets at the outgoing shuttle.

        The targets are written once at reset from the ball-machine opening.  In
        a real rally that is only correct for the first exchange: afterwards both
        players must run to wherever the *opponent's* shot is going, and with a
        stale target every footwork term (``track`` / ``move_dir`` / ``sprint`` /
        ``run_speed`` / ``intercept``) pulls the receiving player back to a place
        the shuttle is no longer heading.

        The refresh happens on the contact frame only, so the target is still
        frozen between hits -- it cannot drift on its own and pay the potential
        shaping to a player that stands still (the failure mode measured on
        2026-10-30).  Prediction runs under this court's online drag estimate,
        the same one the policy observes in ``shuttle_prediction``.
        """
        if not self.rally_targets:
            return
        hitter = self.just_hit.any(dim=-1) & (~self.rally_resolved)
        local = self._shuttle.data.root_pos_w - self.scene.env_origins
        velocity = self._shuttle.data.root_lin_vel_w
        receiver = self.next_hitter
        # Canonical frame of the receiving side: receiver owns negative x.
        # The condition must be (n, 1) -- a 1-D condition against 2-D branches
        # broadcasts to (n, n).
        sign = torch.where(
            (receiver == 0).unsqueeze(-1),
            torch.ones_like(local[:, :1]),
            -torch.ones_like(local[:, :1]),
        )
        start = torch.cat((sign * local[:, :2], local[:, 2:3]), dim=-1)
        vel = torch.cat((sign * velocity[:, :2], velocity[:, 2:3]), dim=-1)
        drag_k = self.shuttle_drag_estimate.reshape(-1, 1)
        landing, intercept = predict_targets(
            start, vel, drag_k, float(self.cfg.shuttle_mass), dt=0.05, steps=60
        )
        mask = hitter.unsqueeze(-1)
        self._landing_target = torch.where(mask, sign * landing, self._landing_target)
        self._intercept_target = torch.where(mask, sign * intercept, self._intercept_target)
        # Re-seed the potential so the target jump is not charged as movement.
        self._landing_phi[hitter, receiver[hitter]] = 0.0
        self._landing_active[hitter, receiver[hitter]] = False
        # The arrival-lead clock restarts against the new interception point.
        for side in (0, 1):
            mask_side = hitter & (receiver == side)
            if bool(mask_side.any()):
                self._intercept_entry_step[mask_side, side] = -1

    def _pin_passive_robot(self) -> None:
        """Hold the frozen partner upright at its reset spawn.

        Zeroing its action is not a balance controller: the idle robot fell
        within 2-3 s in the Phase-1 evaluation (``any_fall`` 85-96%, all of it
        the partner).  A falling partner also drags the opponent observation
        (heading / root height / joint state) out of the distribution the
        active policy was trained on.  Writing the reset pose back every
        control step turns it into a statue at the spawn, which is both in
        distribution and physically predictable.
        """
        if not bool(getattr(self.cfg, "freeze_passive", False)):
            return
        active = self.active_side
        live = active >= 0
        if not bool(live.any()):
            return
        for side, robot in enumerate(self._robots):
            rows = live & (active != side)
            if not bool(rows.any()):
                continue
            ids = rows.nonzero(as_tuple=False).flatten()
            # Root pose only.  Writing joint state every control step corrupts
            # the GPU articulation view on this Isaac Sim build (illegal access
            # in get_dof_velocities on the next scene.update); the PD targets
            # already hold the default pose via the zeroed action.
            robot.write_root_pose_to_sim(self._passive_root_pose[ids, side], env_ids=ids)

    def _update_approach_speed(self, roots_xy: torch.Tensor) -> None:
        """Accumulate the receiver's projected speed toward the interception point."""
        receiver = self.receive_side
        recv_xy = roots_xy.gather(1, receiver.view(-1, 1, 1).expand(-1, 1, 2)).squeeze(1)
        to_target = self._intercept_target - recv_xy
        distance = torch.linalg.norm(to_target, dim=-1)
        direction = to_target / distance.clamp(min=1e-6).unsqueeze(-1)
        vel = torch.where(
            (receiver == 0)[:, None],
            self._robots[0].data.root_lin_vel_w[:, :2],
            self._robots[1].data.root_lin_vel_w[:, :2],
        )
        speed = (vel * direction).sum(dim=-1).clamp_min(0.0)
        height = torch.stack(
            [robot.data.root_pos_w[:, 2] - self.scene.env_origins[:, 2] for robot in self._robots],
            dim=1,
        ).gather(1, receiver.view(-1, 1)).squeeze(1)
        active = (
            (~self.rally_resolved)
            & (height > 0.45)
            & (distance > 0.25)
            & (self.hit_count.gather(1, receiver.view(-1, 1)).squeeze(1) == 0)
        )
        receive = torch.stack((receiver == 0, receiver == 1), dim=-1) & active[:, None]
        self._approach_speed_sum += torch.where(receive, speed[:, None], 0.0)
        self._approach_speed_count += receive

    def _update_intercept_entry(self, roots_xy: torch.Tensor) -> None:
        """Remember when the receiver first entered the interception radius."""
        receiver = self.receive_side
        recv_xy = roots_xy.gather(1, receiver.view(-1, 1, 1).expand(-1, 1, 2)).squeeze(1)
        inside = torch.linalg.norm(recv_xy - self._intercept_target, dim=-1) <= 0.8
        step = self.episode_length_buf
        for side in (0, 1):
            entry = self._intercept_entry_step[:, side]
            mask = (receiver == side) & inside & (entry < 0)
            torch.where(mask, step, entry, out=entry)

    def _update_intercept(self) -> None:
        """Latch the frame the descending shuttle crosses racket height (1.6 m)."""
        local = self.curr_shuttle_pos_w - self.scene.env_origins
        prev_local = self.prev_shuttle_pos_w - self.scene.env_origins
        crossed = (prev_local[:, 2] >= 1.6) & (local[:, 2] < 1.6) & (~self.rally_resolved)
        receiver = self.receive_side
        on_side = ((receiver == 0) & (local[:, 0] < 0.0)) | ((receiver == 1) & (local[:, 0] > 0.0))
        fire = crossed & on_side
        # One-shot: the event is true only on the crossing step.
        self.intercept_event = fire
        self.intercept_fired |= fire
        for side in (0, 1):
            mask = fire & (receiver == side)
            if bool(mask.any()):
                root = self._robots[side].data.root_pos_w[mask] - self.scene.env_origins[mask]
                self.intercept_distance[mask] = torch.linalg.norm(
                    root[:, :2] - self._intercept_target[mask], dim=-1
                )
                entry = self._intercept_entry_step[mask, side]
                lead = (self.episode_length_buf[mask] - entry).float() * float(self.step_dt)
                self.intercept_lead[mask] = torch.where(
                    entry >= 0, lead.clamp(min=0.0), torch.zeros_like(lead)
                )

    def _update_return_history(self) -> None:
        """Record whether each receive opportunity produces a successful return."""
        local = self.curr_shuttle_pos_w - self.scene.env_origins
        previous_local = self.prev_shuttle_pos_w - self.scene.env_origins
        for side in range(2):
            self.return_hit_pending[self.just_hit[:, side], side] = True
            if side == 0:
                crossed = (previous_local[:, 0] <= 0.0) & (local[:, 0] > 0.0)
            else:
                crossed = (previous_local[:, 0] >= 0.0) & (local[:, 0] < 0.0)
            successful_cross = crossed & (~self.net_fault) & (self.last_hitter == side)
            success = successful_cross & self.return_opportunity_pending[:, side] & self.return_hit_pending[:, side]
            success_ids = success.nonzero(as_tuple=False).squeeze(-1)
            if len(success_ids):
                slots = self.return_opportunity_slot[success_ids, side]
                self.return_history[success_ids, side, slots] = True
                self.return_opportunity_pending[success_ids, side] = False
                self.return_hit_pending[success_ids, side] = False
                self.return_opportunity_slot[success_ids, side] = -1
                self.return_success_event[success_ids, side] = True

            resolved = self.rally_just_resolved & self.return_opportunity_pending[:, side]
            resolved_ids = resolved.nonzero(as_tuple=False).squeeze(-1)
            if len(resolved_ids):
                self.return_opportunity_pending[resolved_ids, side] = False
                self.return_hit_pending[resolved_ids, side] = False
                self.return_opportunity_slot[resolved_ids, side] = -1

    def _maybe_coop_return(self) -> None:
        """Virtual opponent return used by the cooperative rally drill.

        Once a shot is about to land on the receiving side, the side that should
        have hit it is charged with a miss and a fresh incoming launch is
        generated.  This keeps rallies alive without a scripted controller, so
        the receive skill gets orders of magnitude more contacts per reset.
        """
        local = self._shuttle.data.root_pos_w - self.scene.env_origins
        velocity = self._shuttle.data.root_lin_vel_w
        last = self.last_hitter
        sign = torch.where(last == 0, torch.ones_like(local[:, 0]), -torch.ones_like(local[:, 0]))
        canonical_x = sign * local[:, 0]
        active = (~self.rally_resolved) & (last >= 0) & (~self._coop_teleported) & (~self._skip_resolution)
        trigger = active & (canonical_x > 0.5) & (local[:, 2] < 0.9) & (velocity[:, 2] < 0.0)
        ids = trigger.nonzero(as_tuple=False).flatten()
        if ids.numel() == 0:
            return
        hitter = last[ids]
        receiver = 1 - hitter
        self.coop_depth_event[ids, hitter] = True
        self.coop_depth_x[ids, hitter] = canonical_x[ids]
        self.coop_miss_event[ids, receiver] = True
        start, launch_velocity, landing, intercept = sample_launch(
            self,
            ids,
            receiver,
            speed_range=self.cfg.coop_launch_speed_range,
            elevation_range=self.cfg.coop_launch_elevation_range,
            target_x=tuple(getattr(self.cfg, "launch_target_x", (-3.6, -2.0))),
            y_limit=float(getattr(self.cfg, "launch_y_limit", 2.0)),
        )
        root_state = torch.zeros((ids.numel(), 13), device=self.device, dtype=start.dtype)
        root_state[:, :3] = start
        root_state[:, 3] = 1.0
        root_state[:, 7:10] = launch_velocity
        self._shuttle.write_root_state_to_sim(root_state, env_ids=ids)
        self._landing_target[ids] = landing
        self._intercept_target[ids] = intercept
        self.last_hitter[ids] = receiver
        self.next_hitter[ids] = hitter
        self.shuttle_landed[ids] = False
        self._coop_teleported[ids] = True
        self._skip_resolution[ids] = True
        # `_sub_*` hold world positions (see `_update_rally_result`), which is
        # what the shuttle was just teleported to.
        self._sub_prev_pos[ids] = start
        self._sub_curr_pos[ids] = start

    def _maybe_widen_landing_box(self) -> None:
        """Widen the ball-machine landing box once the receiver arrives reliably.

        A 0.6 m/s walk covers ~1.2 m in one flight, so the full 1.6 m box is
        unreachable and only teaches the policy to give up.  Starting narrow and
        widening by 0.2 m (x) / 0.1 m (|y|) after 20k landings above a 0.6
        arrival rate keeps the drill inside what the current gait can do.
        """
        if self.cfg.stage != "move":
            return
        if self._curriculum_landings < 20000 or self._arrival_ema < 0.6:
            return
        lo, hi = self.cfg.launch_target_x
        hi_max = float(getattr(self.cfg, "launch_target_x_max", (lo, hi))[1])
        y = float(self.cfg.launch_y_limit)
        y_max = float(getattr(self.cfg, "launch_y_limit_max", y))
        if hi >= hi_max - 1e-6 and y >= y_max - 1e-6:
            return
        self.cfg.launch_target_x = (lo, min(hi + 0.2, hi_max))
        self.cfg.launch_y_limit = min(y + 0.1, y_max)
        rate = self._arrival_ema
        self._curriculum_landings = 0
        self._curriculum_arrived = 0
        self._arrival_ema = 0.0
        print(
            f"[CURRICULUM] rate {rate:.2f}: landing box -> "
            f"x=({lo:+.2f},{self.cfg.launch_target_x[1]:+.2f}) |y|<={self.cfg.launch_y_limit:.2f}",
            flush=True,
        )

    def _normalize_curriculum_level(self, level: dict) -> dict:
        """Canonical, JSON-safe copy of one curriculum level.

        Plan levels mix shot archetypes (``shots``) and carry their own gates;
        legacy levels carry a single launch range set.
        """
        if "shots" in level:
            shots = []
            for item in level["shots"]:
                overrides = {}
                for key, value in (item.get("overrides") or {}).items():
                    if key in ("speed", "elevation", "launch_x", "target_x", "launch_y", "launch_z"):
                        overrides[key] = tuple(float(part) for part in value)
                    else:
                        overrides[key] = float(value)
                shots.append(
                    {
                        "type": str(item["type"]),
                        "weight": float(item.get("weight", 1.0)),
                        "overrides": overrides,
                    }
                )
            serve_weight = float(
                level.get("serve_weight", 1.0 if level.get("serve", False) else 0.0)
            )
            spawn = level.get("serve_spawn_x")
            return {
                "name": str(level.get("name") or "level"),
                "shots": shots,
                "serve": serve_weight >= 1.0,
                "serve_weight": min(max(serve_weight, 0.0), 1.0),
                "serve_absolute": bool(
                    level.get("serve_absolute", bool(level.get("serve", False)))
                ),
                "serve_drop_x": float(level.get("serve_drop_x", -2.55)),
                "serve_drop_z": float(level.get("serve_drop_z", 2.20)),
                "serve_drop_z_choices": level.get("serve_drop_z_choices"),
                "serve_offset_x": float(level.get("serve_offset_x", 0.67)),
                "serve_offset_y": float(level.get("serve_offset_y", 0.0)),
                "serve_spawn_x": (
                    tuple(float(part) for part in spawn)
                    if spawn is not None
                    else tuple(float(part) for part in self.cfg.serve_spawn_x)
                ),
                "gate_return": float(level.get("gate_return", 0.85)),
                "gate_fall": float(level.get("gate_fall", 0.03)),
                "gate_serve": float(level.get("gate_serve", 0.0)),
                "gate_hits": float(level.get("gate_hits", 0.0)),
                "run_speed_target": float(level.get("run_speed_target", self.cfg.run_speed_target)),
                # Spawn envelope owned by the level: widening it is how the
                # match ladder asks for coverage of a larger court area.  The
                # level's feed box has to stay inside the reach envelope of
                # this spawn, which ``tools/validate_match_plan.py`` checks.
                "spawn_x": (
                    tuple(float(part) for part in level["spawn_x"])
                    if level.get("spawn_x") is not None
                    else tuple(float(part) for part in self.cfg.spawn_x_range)
                ),
                "spawn_y": (
                    tuple(float(part) for part in level["spawn_y"])
                    if level.get("spawn_y") is not None
                    else tuple(float(part) for part in self.cfg.spawn_y_range)
                ),
                # Joint spawn/feed reach cap (0 disables).  The reset event
                # samples the receiver's spawn inside this level's box and
                # rejects a pairing whose intercept is farther than this.
                "max_reach": float(level.get("max_reach", 0.0)),
                "assist_fraction": float(level.get("assist_fraction", 0.0)),
                "interception_speed": float(level.get("interception_speed", self.cfg.interception_speed)),
            }
        return {
            "speed": tuple(float(part) for part in level["speed"]),
            "elevation": tuple(float(part) for part in level["elevation"]),
            "launch_x": tuple(float(part) for part in level["launch_x"]),
            "target_x": tuple(float(part) for part in level["target_x"]),
            "y_limit": float(level["y_limit"]),
            "run_speed_target": float(level.get("run_speed_target", self.cfg.run_speed_target)),
        }

    @staticmethod
    def _is_plan_level(level: dict) -> bool:
        return "shots" in level

    def _plan_shot(self, item: dict):
        return resolve_shot(item["type"], item.get("overrides"))

    def _set_gates_from_level(self, level: dict) -> None:
        cfg = self.cfg
        if self._is_plan_level(level):
            cfg.curriculum_return_target = float(level.get("gate_return", 0.85))
            cfg.curriculum_fall_target = float(level.get("gate_fall", 0.03))
            cfg.curriculum_serve_target = float(level.get("gate_serve", 0.0))
            cfg.curriculum_hits_target = float(level.get("gate_hits", 0.0))
            cfg.run_speed_target = float(level.get("run_speed_target", cfg.run_speed_target))
        else:
            gate = min(
                len(self._curriculum_levels) - 1,
                len(cfg.curriculum_return_targets) - 1,
            )
            cfg.curriculum_return_target = float(cfg.curriculum_return_targets[gate])
            cfg.curriculum_fall_target = float(cfg.curriculum_fall_targets[gate])
            cfg.curriculum_serve_target = 0.0
            cfg.curriculum_hits_target = 0.0

    def _apply_spawn_envelope(self, level: dict) -> None:
        """Push a level's spawn box onto the two reset events.

        The event manager calls ``reset_root_state_uniform`` with the term's
        ``params`` dict on every reset, so writing the ranges in place is enough
        -- no scene rebuild.  Player 1 is the mirror of player 0 in both axes.
        """
        spawn_x = level.get("spawn_x")
        spawn_y = level.get("spawn_y")
        if spawn_x is None and spawn_y is None:
            return
        cfg = self.cfg
        if spawn_x is not None:
            low, high = float(spawn_x[0]), float(spawn_x[1])
            cfg.spawn_x_range = (low, high)
            cfg.events.reset_player_0_root.params["pose_range"]["x"] = (low, high)
            cfg.events.reset_player_1_root.params["pose_range"]["x"] = (-high, -low)
        if spawn_y is not None:
            y0, y1 = float(spawn_y[0]), float(spawn_y[1])
            cfg.spawn_y_range = (y0, y1)
            cfg.events.reset_player_0_root.params["pose_range"]["y"] = (y0, y1)
            cfg.events.reset_player_1_root.params["pose_range"]["y"] = (-y1, -y0)

    def _apply_curriculum_level(self, level: dict) -> None:
        """Mirror the active level onto the legacy ``launch_*`` config fields.

        The reset event samples the level itself; these fields exist for metrics,
        logging and the evaluation harness.  For a mixed level the first shot is
        used as the representative distribution.
        """
        if self._is_plan_level(level):
            self._apply_spawn_envelope(level)
            self.cfg.interception_speed = level["interception_speed"]
            if level.get("shots"):
                shot = self._plan_shot(level["shots"][0])
                self.cfg.launch_speed_range = tuple(shot.speed)
                self.cfg.launch_elevation_range = tuple(shot.elevation)
                self.cfg.launch_x_range = tuple(shot.launch_x)
                self.cfg.launch_target_x = tuple(shot.target_x)
                self.cfg.launch_y_limit = float(shot.y_limit)
            self.cfg.run_speed_target = float(
                level.get("run_speed_target", self.cfg.run_speed_target)
            )
            # Serve levels have no launch distribution; keep the previous fields
            # for metrics only (the reset event uses the serve branch).
            return
        self.cfg.launch_speed_range = tuple(level["speed"])
        self.cfg.launch_elevation_range = tuple(level["elevation"])
        self.cfg.launch_x_range = tuple(level["launch_x"])
        self.cfg.launch_target_x = tuple(level["target_x"])
        self.cfg.launch_y_limit = float(level["y_limit"])

    def _load_curriculum_state(self) -> None:
        path = getattr(self.cfg, "curriculum_state_path", None)
        if not path or not os.path.isfile(path):
            return
        try:
            with open(path, encoding="utf-8") as handle:
                data = json.load(handle)
            if data.get("stage") != self.cfg.stage:
                return
            levels = data.get("levels") or []
            if not levels:
                return
            plan = getattr(self.cfg, "curriculum_plan", None)
            if self._is_plan_level(self._curriculum_levels[0]):
                if int(data.get("version", 1)) != 2:
                    return
                restored = [self._normalize_curriculum_level(item) for item in levels]
                if plan is None or len(restored) > len(plan):
                    return
                expected = [self._normalize_curriculum_level(item) for item in plan]
                for index, level in enumerate(restored):
                    if level["name"] != expected[index]["name"]:
                        return
                # Keep the unlocked count from the sidecar but take the level
                # definitions from the current plan, so new fields (spawn box,
                # reach cap, shot list) apply to an older state.
                self._curriculum_levels = expected[: len(restored)]
            else:
                expected = self._curriculum_levels[0]
                if (
                    tuple(levels[0]["speed"]) != expected["speed"]
                    or tuple(levels[0]["target_x"]) != expected["target_x"]
                ):
                    return
                self._curriculum_levels = [
                    self._normalize_curriculum_level(item) for item in levels
                ]
            self._apply_curriculum_level(self._curriculum_levels[-1])
            self._set_gates_from_level(self._curriculum_levels[-1])
            print(
                f"[CURRICULUM] restored level {len(self._curriculum_levels) - 1} "
                f"({self._curriculum_levels[-1].get('name', 'legacy')}) "
                f"gate=({self.cfg.curriculum_return_target:.2f},{self.cfg.curriculum_fall_target:.2f}) "
                f"from {path}",
                flush=True,
            )
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print(f"[CURRICULUM] could not load state: {exc}", flush=True)

    def _save_curriculum_state(self) -> None:
        path = getattr(self.cfg, "curriculum_state_path", None)
        if not path:
            return
        try:
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            tmp = f"{path}.tmp"
            version = 2 if self._curriculum_levels and self._is_plan_level(self._curriculum_levels[0]) else 1
            with open(tmp, "w", encoding="utf-8") as handle:
                json.dump(
                    {"version": version, "stage": self.cfg.stage, "levels": self._curriculum_levels},
                    handle,
                    indent=2,
                )
            os.replace(tmp, path)
        except OSError as exc:
            print(f"[CURRICULUM] could not save state: {exc}", flush=True)

    def _fallen(self, robot, env_ids) -> torch.Tensor:
        """Whether a robot is down at reset time (same threshold as termination)."""
        height = robot.data.root_pos_w[env_ids, 2] - self.scene.env_origins[env_ids, 2]
        roll, pitch, _ = euler_xyz_from_quat(robot.data.root_quat_w[env_ids])
        tilt = torch.maximum(roll.abs(), pitch.abs())
        return (height < 0.4) | (tilt > math.radians(60.0))

    def _promote_curriculum(self) -> None:
        """Advance the ball-machine feed one step."""
        cfg = self.cfg
        plan = getattr(cfg, "curriculum_plan", None)
        if self._curriculum_levels and self._is_plan_level(self._curriculum_levels[0]):
            index = len(self._curriculum_levels)
            if plan is None or index >= len(plan):
                print("[CURRICULUM] all planned feed levels are unlocked", flush=True)
                return
            level = self._normalize_curriculum_level(plan[index])
            self._curriculum_levels.append(level)
            self._apply_curriculum_level(level)
            self._save_curriculum_state()
            self._set_gates_from_level(level)
            shots = ", ".join(
                f"{item['type']}x{item['weight']:.2f}" for item in level["shots"]
            )
            serve_weight = float(
                level.get("serve_weight", 1.0 if level.get("serve") else 0.0)
            )
            print(
                f"[CURRICULUM] promote to level {index} ({level['name']}): {shots} "
                f"serve={serve_weight:.2f} speed_target={cfg.run_speed_target:.2f} "
                f"next_gate=({cfg.curriculum_return_target:.2f},{cfg.curriculum_fall_target:.2f},"
                f"{cfg.curriculum_serve_target:.2f})",
                flush=True,
            )
            return
        old_speed = cfg.launch_speed_range
        old_box = cfg.launch_target_x
        old_y = cfg.launch_y_limit
        low, high = old_speed
        max_low, max_high = cfg.curriculum_speed_max
        new_low = min(low + cfg.curriculum_speed_step, max_low)
        new_high = min(high + cfg.curriculum_speed_step, max_high)
        x_lo, x_hi = old_box
        target_lo, target_hi = cfg.launch_target_x_max
        x_step = cfg.curriculum_x_step
        new_x_lo = _move_toward(x_lo, target_lo, x_step)
        new_x_hi = _move_toward(x_hi, target_hi, x_step)
        new_y = min(old_y + cfg.curriculum_y_step, cfg.launch_y_limit_max)
        lx_lo, lx_hi = cfg.launch_x_range
        lx_max_lo, lx_max_hi = cfg.curriculum_launch_x_max
        new_lx_lo = min(lx_lo + cfg.curriculum_launch_x_step, lx_max_lo)
        new_lx_hi = min(lx_hi + cfg.curriculum_launch_x_step, lx_max_hi)
        if (
            (new_low, new_high) == old_speed
            and (new_x_lo, new_x_hi) == old_box
            and new_y == old_y
            and (new_lx_lo, new_lx_hi) == cfg.launch_x_range
        ):
            print("[CURRICULUM] already at maximum difficulty", flush=True)
            return
        cfg.launch_speed_range = (new_low, new_high)
        cfg.launch_target_x = (new_x_lo, new_x_hi)
        cfg.launch_y_limit = new_y
        cfg.launch_x_range = (new_lx_lo, new_lx_hi)
        self._curriculum_levels.append(
            {
                "speed": (new_low, new_high),
                "elevation": tuple(cfg.launch_elevation_range),
                "launch_x": (new_lx_lo, new_lx_hi),
                "target_x": (new_x_lo, new_x_hi),
                "y_limit": new_y,
            }
        )
        self._save_curriculum_state()
        self._set_gates_from_level(self._curriculum_levels[-1])
        print(
            f"[CURRICULUM] promote: speed=({new_low:.2f},{new_high:.2f}) "
            f"machine_x=({new_lx_lo:.2f},{new_lx_hi:.2f}) "
            f"box=({new_x_lo:+.2f},{new_x_hi:+.2f}) |y|<={new_y:.2f} "
            f"next_gate=({cfg.curriculum_return_target:.2f},{cfg.curriculum_fall_target:.2f})",
            flush=True,
        )

    def _reset_idx(self, env_ids: Sequence[int]):
        """Log episode statistics and reset all per-environment event state."""
        episode_metrics = {}
        simulated = self.episode_length_buf[env_ids] > 0
        episode_length = self.episode_length_buf[env_ids].float().mean()
        player_0_hits = self.hit_count[env_ids, 0].float().mean()
        player_1_hits = self.hit_count[env_ids, 1].float().mean()
        player_0_opening_rate = (self.initial_hitter[env_ids] == 0).float().mean()
        player_0_return_rate = self.return_history[env_ids, 0].float().mean()
        player_1_return_rate = self.return_history[env_ids, 1].float().mean()
        player_0_win_rate = (self.rally_winner[env_ids] == 0).float().mean()
        player_1_win_rate = (self.rally_winner[env_ids] == 1).float().mean()
        landed = self.landing_event[env_ids]
        landing_x = (
            self.landing_local[env_ids][landed, 0].abs().mean()
            if bool(landed.any())
            else torch.zeros((), device=self.device)
        )
        # Distance from the receiving player's racket to the shuttle at its
        # closest approach.  `approach_min_distance` is cleared once the receive
        # opportunity completes, so the latched event distance is what survives
        # to reset time; 9.9 means the ball never entered the tracking window.
        origin_xy = self.scene.env_origins[env_ids][:, :2]
        root0_xy = self._robots[0].data.root_pos_w[env_ids, :2] - origin_xy
        travel = torch.linalg.norm(root0_xy - self._episode_start_xy[env_ids, 0], dim=-1).mean()
        # Receiver-side landing distance: the ground truth for the footwork
        # drill.  "arrival" only fires inside 0.9 m; this number says whether a
        # miss is "slightly late" or "never had a chance".
        recv_side = self.initial_hitter[env_ids]
        roots_xy = torch.stack(
            (
                self._robots[0].data.root_pos_w[env_ids, :2] - origin_xy,
                self._robots[1].data.root_pos_w[env_ids, :2] - origin_xy,
            ),
            dim=1,
        )
        recv_xy = roots_xy.gather(1, recv_side.view(-1, 1, 1).expand(-1, 1, 2)).squeeze(1)
        # Only a landing on the receiver's own half is a footwork miss.  A
        # successful return lands on the opponent's half and must not count as
        # "failed to arrive"; including it made the arrival rate fall as the
        # policy improved.
        own_half = ((1.0 - 2.0 * recv_side.float()) * self.landing_local[env_ids, 0]) < 0.0
        miss_landed = landed & own_half
        landing_dist = torch.linalg.norm(recv_xy - self.landing_local[env_ids, :2], dim=-1)
        if bool(miss_landed.any()):
            frac_arrived = (landing_dist[miss_landed] <= 0.9).float().mean()
            landing_dist_mean = landing_dist[miss_landed].mean()
            self._curriculum_landings += int(miss_landed.sum())
            self._curriculum_arrived += int((landing_dist[miss_landed] <= 0.9).sum())
            self._arrival_ema = self._curriculum_arrived / max(self._curriculum_landings, 1)
            self._maybe_widen_landing_box()
        else:
            frac_arrived = torch.zeros((), device=self.device)
            landing_dist_mean = torch.zeros((), device=self.device)
        min_distance = self.approach_event_distance[env_ids, self.initial_hitter[env_ids]]
        min_distance = torch.where(
            min_distance > 0.0, min_distance, torch.full_like(min_distance, 9.9)
        )
        serve_fault_rate = self.serve_height_fault[env_ids].float().mean()
        double_hit_rate = self.double_hit_fault[env_ids].float().mean()
        net_fault_rate = self.net_fault[env_ids].float().mean()
        out_fault_rate = self.out_fault[env_ids].float().mean()
        serve_mask = self.serve_active[env_ids]
        n_serve = int(serve_mask.sum())
        serve_success_rate = (
            (self.serve_success[env_ids] & serve_mask).float().sum() / max(n_serve, 1)
        )
        # Serve landing distribution.  ``landing_local`` is world-frame and
        # ``serve_server`` tells which half is the opponent's.  Multiply x by
        # +1 for server 0 and -1 for server 1 so +x always means "past the
        # net".  This distinguishes a short serve (lands on the server's own
        # half), a long serve (>6.7 m, past the back line) and a wide serve
        # (|y|>2.59, outside the singles sideline).
        landed_serve = serve_mask & self.landing_event[env_ids]
        if bool(landed_serve.any()):
            server_sign = torch.where(
                self.serve_server[env_ids] == 0, 1.0, -1.0
            )
            land_x = self.landing_local[env_ids, 0] * server_sign
            land_y = self.landing_local[env_ids, 1].abs()
            lx = land_x[landed_serve]
            ly = land_y[landed_serve]
            in_court = (lx > 0.0) & (lx <= 6.70) & (ly <= 2.59)
            episode_metrics["Metrics/Serve/landing_x_mean"] = lx.mean()
            # Forward travel from the official serve contact at 2.55 m from
            # the net (-0.5*half_length+0.8).  +x is already "past the net", so
            # this is the distance the shuttle covered toward the opponent.
            # Was +5.90 (stale back-line era) and reported nonsense travel.
            episode_metrics["Metrics/Serve/landing_forward"] = (lx + 2.55).mean()
            episode_metrics["Metrics/Serve/landing_y_mean"] = ly.mean()
            episode_metrics["Metrics/Serve/landing_short_rate"] = (
                (lx < 0.0).float().mean()
            )
            episode_metrics["Metrics/Serve/landing_long_rate"] = (
                (lx > 6.70).float().mean()
            )
            episode_metrics["Metrics/Serve/landing_wide_rate"] = (
                ((lx > 0.0) & (ly > 2.59)).float().mean()
            )
            episode_metrics["Metrics/Serve/landing_in_rate"] = in_court.float().mean()
            episode_metrics["Metrics/Serve/landing_x_in"] = (
                lx[in_court].mean()
                if bool(in_court.any())
                else torch.zeros((), device=self.device)
            )
        # Out-of-bounds serves never produce ``landing_event`` (the ball is
        # resolved by the boundary test).  Record where the shuttle was when
        # it crossed the line, so "long" and "wide" can be told apart.
        serve_out = serve_mask & self.out_fault[env_ids]
        if bool(serve_out.any()):
            server_sign = torch.where(
                self.serve_server[env_ids] == 0, 1.0, -1.0
            )
            pos = (
                self.curr_shuttle_pos_w[env_ids]
                - self.scene.env_origins[env_ids]
            )
            ox = (pos[:, 0] * server_sign)[serve_out]
            oy = pos[:, 1].abs()[serve_out]
            episode_metrics["Metrics/Serve/out_x_mean"] = ox.mean()
            episode_metrics["Metrics/Serve/out_y_mean"] = oy.mean()
            episode_metrics["Metrics/Serve/out_long_rate"] = (
                (ox > 6.70).float().mean()
            )
            episode_metrics["Metrics/Serve/out_wide_rate"] = (
                ((ox > 0.0) & (oy > 2.59)).float().mean()
            )
            episode_metrics["Metrics/Serve/out_back_rate"] = (
                (ox < 0.0).float().mean()
            )
        serve_hits = serve_mask & (
            self.hit_count[env_ids].gather(
                1, self.serve_server[env_ids].clamp(min=0).view(-1, 1)
            ).squeeze(1) > 0
        )
        if bool(serve_hits.any()):
            episode_metrics["Metrics/Serve/contact_root_x"] = (
                self.serve_contact_root_x[env_ids][serve_hits].mean()
            )
        # Compliance ground truth.  The old ``return_history`` only asks
        # whether the shuttle crossed the net; a shot that crosses and lands
        # out still counted.  These flags require the landing to be inside the
        # opponent court, which is the actual task ("打到对面并且合规").
        receiver = self.initial_hitter[env_ids]
        receiver_hits = self.hit_count[env_ids].gather(1, receiver.view(-1, 1)).squeeze(1)
        # A return that reaches the frozen partner inside the opponent court is
        # a legal return too: the statue is where an opponent stands, and in
        # real badminton hitting the opponent wins the point.  Without this the
        # receive-only gate would under-count exactly the shots the partner is
        # standing in front of.
        legal_by_touch = (
            self.passive_touch_event[env_ids]
            & self.passive_touch_legal[env_ids]
            & (self.rally_winner[env_ids] == receiver)
            & (receiver_hits > 0)
            & ~serve_mask
        )
        legal_feed = (
            (
                self.landing_event[env_ids]
                & (self.rally_winner[env_ids] == receiver)
                & (receiver_hits > 0)
                & ~serve_mask
            )
            | legal_by_touch
        )
        server_side = self.serve_server[env_ids]
        legal_serve = (
            self.landing_event[env_ids]
            & (server_side >= 0)
            & (self.rally_winner[env_ids] == server_side)
            & serve_mask
            & self.serve_success[env_ids]
        )
        if self.cfg.planned_interception:
            legal_feed = self.opening_return[env_ids] & ~serve_mask
            legal_serve = self.verified_serve[env_ids] & serve_mask
            episode_metrics["Metrics/Plan/opening_reachable"] = self.opening_reachable[env_ids].float().mean()
            live_attempts = simulated & serve_mask & (self._shuttle_level[env_ids] >= 0)
            live_serves = live_attempts & legal_serve
            episode_metrics["Metrics/ServeRally/serve_attempts"] = live_attempts.sum()
            episode_metrics["Metrics/ServeRally/legal_serves"] = live_serves.sum()
            episode_metrics["Metrics/ServeRally/receiver_contacts"] = (live_serves & (receiver_hits > 0)).sum()
            episode_metrics["Metrics/ServeRally/first_returns"] = (live_serves & self.opening_return[env_ids]).sum()
        unassisted = ~self.spawn_assistance_assigned[env_ids] if self.cfg.planned_interception else simulated
        if self._opening_practice_level is not None:
            practice = simulated & (self._shuttle_level[env_ids] < 0)
            shot = self._shuttle_shot[env_ids]
            measured = practice & (shot >= 0)
            if self.cfg.planned_outcome_rewards:
                measured &= unassisted
            update_practice_counts(self._practice_counts, shot, measured, legal_feed)
            episode_metrics["Metrics/Practice/reset_fraction"] = practice.float().mean()
            completed = (legal_feed | legal_serve) & practice
            episode_metrics["Metrics/Practice/attempts_per_reset_batch"] = practice.sum()
            episode_metrics["Metrics/Practice/completions_per_reset_batch"] = completed.sum()
            estimated = practice_success(self._practice_counts)
            for name, index in SHOT_INDEX.items():
                episode_metrics[f"Metrics/Practice/{name}_estimated_return"] = estimated[index]
        self.legal_return[env_ids] = legal_feed
        self.legal_serve[env_ids] = legal_serve
        non_serve = ~serve_mask
        legal_return_rate = (
            legal_feed[non_serve].float().mean()
            if bool(non_serve.any())
            else torch.zeros((), device=self.device)
        )
        legal_serve_rate = (
            legal_serve[serve_mask].float().mean()
            if bool(serve_mask.any())
            else torch.zeros((), device=self.device)
        )
        if n_serve > 0:
            # Server-side opening diagnostics: "never touched the drop" and
            # "touched it but too high / into the net" need different fixes,
            # and the receiver's min-racket metric does not describe the server.
            rows = torch.arange(env_ids.numel(), device=self.device)[serve_mask]
            server = self.serve_server[env_ids][serve_mask]
            valid = server >= 0
            if bool(valid.any()):
                serve_rows = env_ids[rows[valid]]
                server_valid = server[valid]
                serve_hit = self.hit_count[serve_rows, server_valid] > 0
                episode_metrics["Metrics/Serve/server_hit_rate"] = serve_hit.float().mean()
                pair_distance = self.approach_event_distance[serve_rows, server_valid]
                pair_height = self.approach_event_height[serve_rows, server_valid]
                known = pair_distance > 0.0
                if bool(known.any()):
                    episode_metrics["Metrics/Serve/server_racket_dist"] = pair_distance[known].mean()
                    episode_metrics["Metrics/Serve/server_contact_height"] = pair_height[
                        known
                    ].mean()
        if self.cfg.curriculum_enabled and self._curriculum_levels:
            # Only current-level episodes count toward promotion; replay
            # episodes keep the older skills alive without inflating the gate.
            # The widen ladder gates on legal landings, not on a mere net
            # crossing.  Per-shot diagnostics use the receiver's own history so
            # the frozen opponent's empty record does not halve the rate.
            if self.cfg.legal_return_gate:
                feed_rate = legal_feed.float()
                serve_rate_arr = legal_serve.float()
                rate = feed_rate
            else:
                rate0 = self.return_history[env_ids, 0].float().mean(dim=-1)
                rate1 = self.return_history[env_ids, 1].float().mean(dim=-1)
                feed_rate = 0.5 * (rate0 + rate1)
                rate = self.return_history[env_ids, receiver].float().mean(dim=-1)
                serve_rate_arr = self.serve_success[env_ids].float()
            if self.cfg.single_side:
                active_now = self.active_side[env_ids]
                fell = torch.zeros_like(legal_feed)
                for side, robot in enumerate(self._robots):
                    rows = env_ids[active_now == side]
                    if rows.numel() > 0:
                        fell[active_now == side] = self._fallen(robot, rows)
            elif self.cfg.planned_interception:
                episode_fell = self._episode_fell[env_ids]
                if self.cfg.planned_outcome_rewards and self.cfg.stage == "planned_receive":
                    fell = episode_fell.gather(1, receiver[:, None]).squeeze(1)
                else:
                    fell = episode_fell.any(dim=-1)
            else:
                fell = self._fallen(self._robots[0], env_ids) | self._fallen(
                    self._robots[1], env_ids
                )
            current_level = len(self._curriculum_levels) - 1
            current_mask = simulated & (self._shuttle_level[env_ids] == current_level)
            if self.cfg.planned_outcome_rewards:
                current_mask &= unassisted
                eligible = simulated & non_serve & (self._shuttle_level[env_ids] >= 0) & unassisted
                episode_metrics["Metrics/Plan/unassisted_returns"] = (eligible & legal_feed).sum()
                episode_metrics["Metrics/Plan/unassisted_opportunities"] = eligible.sum()
                contacts = eligible & (receiver_hits > 0)
                reachable = eligible & self.opening_reachable[env_ids]
                episode_metrics["Metrics/Plan/unassisted_contacts"] = contacts.sum()
                episode_metrics["Metrics/Plan/unassisted_reachable"] = reachable.sum()
                episode_metrics["Metrics/Plan/unassisted_reachable_contacts"] = (reachable & contacts).sum()
                episode_metrics["Metrics/Plan/contact_practice_fraction"] = self.contact_practice[env_ids].float().mean()
            n_current = int(current_mask.sum())
            if n_current > 0:
                feed_current = current_mask & non_serve
                n_feed_current = int(feed_current.sum())
                if n_feed_current > 0:
                    self._curriculum_return_sum += float(feed_rate[feed_current].sum())
                    self._curriculum_return_count += n_feed_current
                self._curriculum_fall_count += int(fell[current_mask].sum())
                self._curriculum_episodes += n_current
                self._curriculum_hit_sum += float(
                    self.hit_count[env_ids][current_mask].sum(dim=-1).sum()
                )
                serve_current = current_mask & serve_mask
                n_serve_current = int(serve_current.sum())
                if n_serve_current > 0:
                    self._curriculum_serve_sum += float(
                        serve_rate_arr[serve_current].sum()
                    )
                    self._curriculum_serve_count += n_serve_current
            if self.cfg.planned_interception:
                shot = self._shuttle_shot[env_ids]
                eligible = current_mask & non_serve & (shot >= 0)
                indicators = torch.stack((eligible, eligible & legal_feed, eligible & fell)).float()
                self._curriculum_shot_counts.scatter_add_(
                    1, shot.clamp_min(0).unsqueeze(0).expand_as(indicators), indicators
                )
            check_window = self._curriculum_episodes >= self.cfg.curriculum_window
            expected = []
            if check_window and self.cfg.planned_interception:
                expected = [SHOT_INDEX[item["type"]] for item in self._curriculum_levels[-1]["shots"]
                            if item["weight"] > 0.0]
            if check_window and self.cfg.planned_outcome_rewards:
                check_window = promotion_window_ready(
                    self._curriculum_episodes, self.cfg.curriculum_window,
                    self._curriculum_shot_counts[0, expected], self._curriculum_serve_count,
                    self.cfg.curriculum_serve_target > 0.0,
                )
            if check_window:
                ret = self._curriculum_return_sum / max(self._curriculum_return_count, 1)
                fall_rate = self._curriculum_fall_count / max(self._curriculum_episodes, 1)
                serve_rate = self._curriculum_serve_sum / max(self._curriculum_serve_count, 1)
                hits_per_rally = self._curriculum_hit_sum / max(self._curriculum_episodes, 1)
                serve_ok = (
                    self.cfg.curriculum_serve_target <= 0.0
                    or serve_rate >= self.cfg.curriculum_serve_target
                )
                hits_ok = (
                    self.cfg.curriculum_hits_target <= 0.0
                    or hits_per_rally >= self.cfg.curriculum_hits_target
                )
                shots_ok = True
                if self.cfg.planned_interception:
                    count, successes, falls = self._curriculum_shot_counts
                    rates = successes / count.clamp_min(1)
                    fall_rates = falls / count.clamp_min(1)
                    shots_ok = bool(
                        ((count[expected] >= 128)
                         & (rates[expected] >= 0.55 * self.cfg.curriculum_return_target)
                         & (fall_rates[expected] <= 1.5 * self.cfg.curriculum_fall_target)).all()
                    )
                    self._curriculum_shot_counts.zero_()
                if (
                    ret >= self.cfg.curriculum_return_target
                    and shots_ok
                    and fall_rate <= self.cfg.curriculum_fall_target
                    and serve_ok
                    and hits_ok
                ):
                    self._promote_curriculum()
                else:
                    print(
                        f"[CURRICULUM] hold: return={ret:.3f} "
                        f"(target {self.cfg.curriculum_return_target:.2f}) "
                        f"fall={fall_rate:.3f} (target {self.cfg.curriculum_fall_target:.2f}) "
                        f"serve={serve_rate:.3f} "
                        f"(target {self.cfg.curriculum_serve_target:.2f}) "
                        f"hits={hits_per_rally:.2f} "
                        f"(target {self.cfg.curriculum_hits_target:.2f})",
                        flush=True,
                    )
                self._curriculum_return_sum = 0.0
                self._curriculum_return_count = 0
                self._curriculum_fall_count = 0
                self._curriculum_episodes = 0
                self._curriculum_serve_sum = 0.0
                self._curriculum_serve_count = 0
                self._curriculum_hit_sum = 0.0
            # Per-shot diagnostics: which incoming archetype is actually being
            # returned or is causing falls, independent of the level counters.
            shot_ids = self._shuttle_shot[env_ids]
            for shot, shot_id in SHOT_INDEX.items():
                mask = (shot_ids == shot_id) & (self._shuttle_level[env_ids] >= 0)
                if self.cfg.planned_outcome_rewards:
                    mask &= unassisted
                if bool(mask.any()):
                    episode_metrics[f"Metrics/Feed/{shot}_return"] = rate[mask].mean()
                    episode_metrics[f"Metrics/Feed/{shot}_fall"] = fell[mask].float().mean()
        # Phase 1.5 footwork ground truth, logged before the reset clears it.
        recv_col = recv_side.view(-1, 1)
        recv_hits = self.hit_count[env_ids].gather(1, recv_col).squeeze(1) > 0
        recv_gap = self.body_gap_at_hit[env_ids].gather(1, recv_col).squeeze(1)
        known_gap = recv_hits & (recv_gap < 9.0)
        if bool(known_gap.any()):
            episode_metrics["Metrics/Rally/body_gap_at_contact"] = recv_gap[known_gap].mean()
        contact_height = self.approach_event_height[env_ids].gather(1, recv_col).squeeze(1)
        known_height = recv_hits & (contact_height > 0.0)
        if bool(known_height.any()):
            episode_metrics["Metrics/Rally/contact_height"] = contact_height[known_height].mean()
        fired = self.intercept_fired[env_ids]
        if bool(fired.any()):
            episode_metrics["Metrics/Rally/intercept_lead"] = self.intercept_lead[env_ids][
                fired
            ].mean()
        speed_count = self._approach_speed_count[env_ids].gather(1, recv_col).squeeze(1)
        speed_sum = self._approach_speed_sum[env_ids].gather(1, recv_col).squeeze(1)
        has_speed = speed_count > 0
        if bool(has_speed.any()):
            episode_metrics["Metrics/Rally/approach_speed"] = (
                speed_sum[has_speed] / speed_count[has_speed]
            ).mean()
        path_len = self._path_length[env_ids].gather(1, recv_col).squeeze(1)
        start_xy = self._episode_start_xy[env_ids].gather(
            1, recv_side.view(-1, 1, 1).expand(-1, 1, 2)
        ).squeeze(1)
        net_travel = torch.linalg.norm(recv_xy - start_xy, dim=-1)
        moving = path_len > 0.1
        if bool(moving.any()):
            episode_metrics["Metrics/Rally/travel_efficiency"] = (
                net_travel[moving] / path_len[moving]
            ).clamp(max=2.0).mean()
        super()._reset_idx(env_ids)
        self.extras["log"].update(episode_metrics)
        if getattr(self.cfg, "serve_return_replay_path", None):
            server = self.serve_server[env_ids].clone()
            receiver = 1 - server
            self.initial_hitter[env_ids] = receiver
            self.last_hitter[env_ids] = server
            self.next_hitter[env_ids] = receiver
            self.active_side[env_ids] = receiver
            self.return_opportunity_pending[env_ids] = False
            self.return_opportunity_pending[env_ids, receiver] = True
        # The reset event has written ``_shuttle_shot``; publish the task mask
        # before the first step's rewards are computed.
        if hasattr(self, "_shuttle_shot"):
            self.net_task_mask[env_ids] = self._shuttle_shot[env_ids] == SHOT_INDEX["net"]
        for key in list(self.extras["log"]):
            if key.startswith("Episode_Reward/"):
                self.extras["log"][f"Player0/{key}"] = self.extras["log"].pop(key)
        player_1_info = self.player_1_reward_manager.reset(env_ids)
        self.extras["log"].update({f"Player1/{key}": value for key, value in player_1_info.items()})
        self.extras["log"]["Metrics/Rally/mean_length"] = episode_length
        self.extras["log"]["Metrics/Rally/hits_per_rally"] = player_0_hits + player_1_hits
        self.extras["log"]["Metrics/Rally/player_0_mean_hits"] = player_0_hits
        self.extras["log"]["Metrics/Rally/player_1_mean_hits"] = player_1_hits
        if bool(getattr(self.cfg, "single_side", False)):
            # A return that reached the frozen partner instead of the empty
            # court.  Zero means the drill really is one robot against the
            # machine; a rising rate means the partner is standing in the
            # landing zone and the level's geometry needs a look.
            touches = self.passive_touch_count[env_ids]
            self.extras["log"]["Metrics/Rally/passive_touch_rate"] = (touches > 0).float().mean()
        self.extras["log"]["Metrics/Rally/player_0_opening_rate"] = player_0_opening_rate
        self.extras["log"]["Metrics/Rally/player_0_return_rate"] = player_0_return_rate
        self.extras["log"]["Metrics/Rally/player_1_return_rate"] = player_1_return_rate
        self.extras["log"]["Metrics/Rally/player_0_win_rate"] = player_0_win_rate
        self.extras["log"]["Metrics/Rally/player_1_win_rate"] = player_1_win_rate
        self.extras["log"]["Metrics/Rally/player_0_landing_x"] = landing_x
        self.extras["log"]["Metrics/Rally/player_0_travel"] = travel
        self.extras["log"]["Metrics/Rally/receiver_landing_dist"] = landing_dist_mean
        fired = self.intercept_fired[env_ids]
        self.extras["log"]["Metrics/Rally/intercept_dist"] = (
            self.intercept_distance[env_ids][fired].mean() if bool(fired.any()) else torch.zeros((), device=self.device)
        )
        self.extras["log"]["Metrics/Rally/intercept_rate"] = fired.float().mean()
        self.extras["log"]["Metrics/Rally/receiver_within_09"] = frac_arrived
        self.extras["log"]["Metrics/Curriculum/arrival_ema"] = self._arrival_ema
        self.extras["log"]["Metrics/Curriculum/target_x_hi"] = self.cfg.launch_target_x[1]
        self.extras["log"]["Metrics/Curriculum/y_limit"] = self.cfg.launch_y_limit
        self.extras["log"]["Metrics/Curriculum/spawn_x_far"] = float(self.cfg.spawn_x_range[0])
        self.extras["log"]["Metrics/Curriculum/spawn_y"] = float(self.cfg.spawn_y_range[1])
        self.extras["log"]["Metrics/Curriculum/level"] = float(
            max(len(self._curriculum_levels) - 1, 0)
        )
        start_recv = self._episode_start_xy[env_ids].gather(
            1, receiver.view(-1, 1, 1).expand(-1, 1, 2)
        ).squeeze(1)
        reach = torch.linalg.norm(self._intercept_target[env_ids] - start_recv, dim=-1)
        active = self.active_side[env_ids]
        active_speed = self._episode_max_speed[env_ids].gather(
            1, active.clamp(min=0).view(-1, 1)
        ).squeeze(1)
        valid_active = active >= 0
        recv_travel = torch.linalg.norm(recv_xy - start_recv, dim=-1)
        self.extras["log"]["Metrics/Return/legal_rate"] = legal_return_rate
        self.extras["log"]["Metrics/Serve/legal_rate"] = legal_serve_rate
        self.extras["log"]["Metrics/Rally/active_max_speed"] = (
            active_speed[valid_active].mean()
            if bool(valid_active.any())
            else torch.zeros((), device=self.device)
        )
        self.extras["log"]["Metrics/Rally/reach_mean"] = (
            reach[non_serve].mean()
            if bool(non_serve.any())
            else torch.zeros((), device=self.device)
        )
        self.extras["log"]["Metrics/Rally/wide_return_rate"] = (
            (legal_feed & (reach > 1.2))[non_serve].float().mean()
            if bool(non_serve.any())
            else torch.zeros((), device=self.device)
        )
        self.extras["log"]["Metrics/Rally/receiver_travel"] = (
            recv_travel[non_serve].mean()
            if bool(non_serve.any())
            else torch.zeros((), device=self.device)
        )
        self.extras["log"]["Metrics/Curriculum/run_speed_target"] = self.cfg.run_speed_target
        self.extras["log"]["Metrics/Curriculum/serve_weight"] = float(
            (self._curriculum_levels[-1].get("serve_weight", 0.0))
            if self._curriculum_levels
            else 0.0
        )
        if hasattr(self, "shuttle_drag_estimate") and hasattr(self, "_drag_k"):
            estimate = self.shuttle_drag_estimate[env_ids]
            true_drag = self._drag_k[env_ids]
            self.extras["log"]["Metrics/Debug/drag_est_mean"] = estimate.mean()
            self.extras["log"]["Metrics/Debug/drag_rel_error"] = (
                (estimate - true_drag).abs() / true_drag.clamp(min=1e-6)
            ).mean()
        self.extras["log"]["Metrics/Debug/root_z"] = (
            self._robots[0].data.root_pos_w[env_ids, 2] - self.scene.env_origins[env_ids, 2]
        ).mean()
        self.extras["log"]["Metrics/Rally/receiver_min_racket_dist"] = min_distance.mean()
        self.extras["log"]["Metrics/Fault/serve_height_rate"] = serve_fault_rate
        self.extras["log"]["Metrics/Fault/double_hit_rate"] = double_hit_rate
        self.extras["log"]["Metrics/Fault/net_rate"] = net_fault_rate
        self.extras["log"]["Metrics/Fault/out_rate"] = out_fault_rate
        self.extras["log"]["Metrics/Serve/success_rate"] = serve_success_rate
        self.extras["log"]["Metrics/Serve/attempt_rate"] = serve_mask.float().mean()
        opening_hitter = self.initial_hitter[env_ids]
        self.just_hit[env_ids] = False
        # Serve episodes: the receiver owns the first return opportunity, but
        # the server is the next hitter (the drop is above its own half).
        self.next_hitter[env_ids] = torch.where(
            self.serve_active[env_ids], self.serve_server[env_ids], opening_hitter
        )
        self.hit_count[env_ids] = 0
        self.passive_touch_count[env_ids] = 0
        self.serve_wait_time[env_ids] = 0.0
        self.last_hitter[env_ids] = self._reset_last_hitter[env_ids]
        self.rally_resolved[env_ids] = False
        self.rally_just_resolved[env_ids] = False
        self.rally_loser[env_ids] = -1
        self.rally_winner[env_ids] = -1
        self.shuttle_landed[env_ids] = False
        self.net_fault[env_ids] = False
        self.out_fault[env_ids] = False
        self.serve_height_fault[env_ids] = False
        self.double_hit_fault[env_ids] = False
        self._in_contact[env_ids] = False
        self.outgoing_eval_step[env_ids] = -1
        self.approach_min_distance[env_ids] = torch.inf
        self.approach_event_distance[env_ids] = 0.0
        self.approach_min_height[env_ids] = 0.0
        self.approach_event_height[env_ids] = 0.0
        self.approach_reward_event[env_ids] = False
        self._serve_phi[env_ids] = 0.0
        self._serve_phi_valid[env_ids] = False
        serve_new = self.serve_active[env_ids]
        non_serve = ~serve_new
        self.approach_reward_pending[env_ids] = False
        if bool(non_serve.any()):
            self.approach_reward_pending[env_ids[non_serve], opening_hitter[non_serve]] = True
        # Serve rows: the server needs dense shaping toward the drop it must
        # hit.  The receiver's return opportunity is created when the serve is
        # actually hit (in ``_update_hit_state``), not at reset, so one serve
        # produces exactly one return opportunity.
        serve_ids = env_ids[serve_new]
        if serve_ids.numel() > 0:
            self.approach_reward_pending[serve_ids, self.serve_server[serve_ids]] = True
        self.return_opportunity_slot[env_ids] = -1
        self.return_opportunity_pending[env_ids] = False
        self.return_hit_pending[env_ids] = False
        if bool(non_serve.any()):
            ns_ids = env_ids[non_serve]
            ns_open = opening_hitter[non_serve]
            opening_slots = self.return_history_next[ns_ids, ns_open]
            self.return_history[ns_ids, ns_open, opening_slots] = False
            self.return_history_next[ns_ids, ns_open] = (
                opening_slots + 1
            ) % self.return_history_window
            self.return_opportunity_slot[ns_ids, ns_open] = opening_slots
            self.return_opportunity_pending[ns_ids, ns_open] = True
        self.agent_state[env_ids] = self.READY
        self.return_success_event[env_ids] = False
        self.landing_event[env_ids] = False
        self.landing_local[env_ids] = 0.0
        self.intercept_event[env_ids] = False
        self.intercept_fired[env_ids] = False
        self.intercept_distance[env_ids] = 0.0
        self.coop_depth_event[env_ids] = False
        self.coop_depth_x[env_ids] = 0.0
        self.coop_miss_event[env_ids] = False
        self._skip_resolution[env_ids] = False
        self._coop_teleported[env_ids] = False
        self._approach_phi[env_ids] = 0.0
        self._landing_phi[env_ids] = 0.0
        self._landing_active[env_ids] = False
        self._net_phi[env_ids] = 0.0
        self._net_phi_active[env_ids] = False
        new_pos = self._shuttle.data.root_pos_w[env_ids]
        self.prev_shuttle_pos_w[env_ids] = new_pos
        self.curr_shuttle_pos_w[env_ids] = new_pos
        self._sub_prev_pos[env_ids] = new_pos
        self._sub_curr_pos[env_ids] = new_pos
        self._episode_max_speed[env_ids] = 0.0
        self.body_gap_at_hit[env_ids] = 9.9
        self.intercept_lead[env_ids] = 0.0
        self._intercept_entry_step[env_ids] = -1
        self._path_length[env_ids] = 0.0
        self._approach_speed_sum[env_ids] = 0.0
        self._approach_speed_count[env_ids] = 0.0
        self.passive_touch_event[env_ids] = False
        self.passive_touch_legal[env_ids] = False
        if getattr(self.cfg, "serve_return_replay_path", None):
            server = self.serve_server[env_ids].clone()
            receiver = 1 - server
            self.initial_hitter[env_ids] = receiver
            self.last_hitter[env_ids] = server
            self.next_hitter[env_ids] = receiver
            self.active_side[env_ids] = receiver
            self.return_opportunity_pending[env_ids] = False
            self.return_opportunity_pending[env_ids, receiver] = True
        if self.cfg.planned_interception:
            self.receive_side[env_ids] = self.next_hitter[env_ids]
            self.opening_return[env_ids] = False
            if self.cfg.planned_outcome_rewards:
                self._planned_potential[env_ids] = 0.0
            self._episode_fell[env_ids] = False
            self._currently_fallen[env_ids] = False
            self.verified_serve[env_ids] = False
            self._outgoing_pressure[env_ids] = 0.0
            self.outgoing_prediction[env_ids] = 0.0
            self._strike_handoff[env_ids] = 0.0
            self._shot_crossed_net[env_ids] = False
            self._shot_is_return[env_ids] = False
            self._refresh_interception_plan(env_ids, predict_outgoing=False)
            self.opening_reachable[env_ids] = self.plan_valid[env_ids] & (self.plan_slack[env_ids] >= 0)
