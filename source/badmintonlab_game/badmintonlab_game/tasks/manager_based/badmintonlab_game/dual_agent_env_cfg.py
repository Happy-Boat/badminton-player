from __future__ import annotations

import copy

from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from badmintonlab_game.assets.robots.booster import T1_ACTION_SCALE

from . import mdp
from .badminton_scene_cfg import _COURT_CFG, DualAgentSceneCfg
from .mdp.planned_rewards import (
    agent_planned_first_fall,
    agent_planned_opening,
    agent_planned_point,
    agent_planned_progress,
)
from .mdp.shuttle import SERVE_SPAWN_X, SERVE_SPAWN_Y
from .player1_cfg import EventsCfg as Player1EventsCfg
from .player1_cfg import ObsCfg as Player1ObsCfg
from .player_cfg import EventsCfg as Player0EventsCfg
from .player_cfg import ObsCfg as Player0ObsCfg

STAGES = (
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
)


@configclass
class DualActionsCfg:
    player_0 = mdp.JointPositionActionCfg(
        asset_name="robot_0", joint_names=[".*"], use_default_offset=True, scale=T1_ACTION_SCALE
    )
    player_1 = mdp.JointPositionActionCfg(
        asset_name="robot_1", joint_names=[".*"], use_default_offset=True, scale=T1_ACTION_SCALE
    )


@configclass
class Critic0Cfg(ObsGroup):
    privileged = ObsTerm(
        func=mdp.privileged_opponent_state, params={"asset_cfg": SceneEntityCfg("robot_1")}
    )

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class Critic1Cfg(ObsGroup):
    privileged = ObsTerm(
        func=mdp.privileged_opponent_state, params={"asset_cfg": SceneEntityCfg("robot_0")}
    )

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class DualObservationsCfg:
    """Actor observations generated from the submitted spec plus a privileged critic group."""

    player_0: Player0ObsCfg = Player0ObsCfg()
    player_1: Player1ObsCfg = Player1ObsCfg()
    critic_0: Critic0Cfg = Critic0Cfg()
    critic_1: Critic1Cfg = Critic1Cfg()


@configclass
class DualEventsCfg(Player0EventsCfg, Player1EventsCfg):
    reset_shuttle_state = EventTerm(
        func=mdp.reset_shuttle_for_stage,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("shuttle"),
            "canonical_position": (-0.5 * _COURT_CFG.half_length + 0.8, 0.0, 2.2),
        },
    )


@configclass
class Player0RewardsCfg:
    """Dense badminton objective for player 0 (weights are set by ``apply_stage``)."""

    alive = RewTerm(func=mdp.agent_alive, weight=0.5)
    upright = RewTerm(
        func=mdp.agent_upright_cost, weight=-2.0, params={"asset_cfg": SceneEntityCfg("robot_0")}
    )
    height = RewTerm(
        func=mdp.agent_root_height_cost,
        weight=-5.0,
        params={"asset_cfg": SceneEntityCfg("robot_0"), "minimum_height": 0.55},
    )
    fall = RewTerm(
        func=mdp.agent_fall_penalty,
        weight=-5.0,
        params={"asset_cfg": SceneEntityCfg("robot_0"), "minimum_height": 0.4, "max_tilt_deg": 60.0},
    )
    joint_limit = RewTerm(
        func=mdp.joint_pos_limits, weight=-2.0, params={"asset_cfg": SceneEntityCfg("robot_0", joint_names=[".*"])}
    )
    action_rate = RewTerm(func=mdp.agent_action_rate_l2, weight=-0.05, params={"action_name": "player_0"})
    ang_vel_xy = RewTerm(
        func=mdp.agent_base_ang_vel_xy_penalty,
        weight=0.0,
        params={"asset_cfg": SceneEntityCfg("robot_0")},
    )
    foot_slip = RewTerm(
        func=mdp.foot_slip_penalty,
        weight=-0.05,
        params={"asset_cfg": SceneEntityCfg("robot_0", body_names=["left_foot_link", "right_foot_link"])},
    )
    racket_ground = RewTerm(
        func=mdp.racket_ground_support_penalty,
        weight=-2.0,
        params={
            "sensor_cfg": SceneEntityCfg("racket_ground_contact_0", body_names=["racket_link"]),
            "force_threshold": 3.0,
            "force_scale": 10.0,
            "max_penalty": 1.0,
        },
    )
    approach = RewTerm(
        func=mdp.agent_approach_potential,
        weight=1.5,
        params={"asset_cfg": SceneEntityCfg("robot_0"), "side": 0},
    )
    hit = RewTerm(
        func=mdp.agent_hit_reward,
        weight=4.0,
        params={"asset_cfg": SceneEntityCfg("robot_0"), "side": 0},
    )
    contact = RewTerm(
        func=mdp.agent_racket_contact_bonus,
        weight=0.0,
        # Radius stays at the 0.35 m default: tightening it to 0.45 while the
        # policy sat at 0.97 m paid exactly zero and made the metric worse
        # (0.88 -> 0.97 m over 50 iters).  The approach gradient comes from
        # ``racket_intercept`` and ``approach`` instead.
        params={"asset_cfg": SceneEntityCfg("robot_0"), "side": 0},
    )
    swing = RewTerm(
        func=mdp.agent_swing_speed,
        weight=0.0,
        params={"asset_cfg": SceneEntityCfg("robot_0"), "side": 0},
    )
    outgoing = RewTerm(
        func=mdp.agent_hit_outgoing,
        weight=0.0,
        params={"side": 0},
    )
    hit_height = RewTerm(
        func=mdp.agent_hit_height_bonus,
        weight=0.0,
        params={"side": 0},
    )
    net_clear = RewTerm(
        func=mdp.agent_hit_net_clearance,
        weight=0.0,
        params={"side": 0},
    )
    lift = RewTerm(
        func=mdp.agent_hit_lift,
        weight=0.0,
        params={"asset_cfg": SceneEntityCfg("robot_0"), "side": 0},
    )
    raise_r = RewTerm(
        func=mdp.agent_racket_raise,
        weight=0.0,
        params={"asset_cfg": SceneEntityCfg("robot_0"), "side": 0},
    )
    intercept = RewTerm(
        func=mdp.agent_intercept_arrival,
        weight=0.0,
        params={"asset_cfg": SceneEntityCfg("robot_0"), "side": 0},
    )
    # Wider-radius body-at-crossing term (Phase 1.5).  The old 0.8 m radius is
    # exactly zero at L10's measured 0.86 m gap, so it gives no gradient.
    intercept_body = RewTerm(
        func=mdp.agent_intercept_arrival,
        weight=0.0,
        params={"asset_cfg": SceneEntityCfg("robot_0"), "side": 0, "radius": 1.4},
    )
    racket_intercept = RewTerm(
        func=mdp.agent_racket_intercept,
        weight=0.0,
        # Keep the 1.5 m radius so the term pays at the current ~1 m distance
        # ((1 - 1/1.5) = 0.33 per hit); the weight is what makes closing the
        # last half metre worth something.
        params={"asset_cfg": SceneEntityCfg("robot_0"), "side": 0},
    )
    diag = RewTerm(
        func=mdp.agent_swing_diagonal,
        weight=0.0,
        params={"asset_cfg": SceneEntityCfg("robot_0"), "side": 0},
    )
    return_net = RewTerm(func=mdp.agent_return_reward, weight=6.0, params={"side": 0})
    landing = RewTerm(
        func=mdp.agent_landing_reward, weight=2.0, params={"side": 0, "deep_x": 4.0, "wide_y": 1.5}
    )
    coop_depth = RewTerm(
        func=mdp.agent_coop_depth_reward, weight=2.0, params={"side": 0, "deep_x": 4.0}
    )
    coop_miss = RewTerm(func=mdp.agent_coop_miss_penalty, weight=-1.5, params={"side": 0})
    serve_fault = RewTerm(func=mdp.agent_serve_fault_penalty, weight=-15.0, params={"side": 0})
    serve_success = RewTerm(func=mdp.agent_serve_success, weight=0.0, params={"side": 0})
    serve_stall = RewTerm(
        func=mdp.agent_serve_stall_penalty, weight=0.0, params={"side": 0, "grace": 2.0}
    )
    serve_track_cost = RewTerm(
        func=mdp.agent_serve_track_cost,
        weight=0.0,
        params={"asset_cfg": SceneEntityCfg("robot_0"), "side": 0},
    )
    serve_height = RewTerm(func=mdp.agent_serve_height_penalty, weight=0.0, params={"side": 0})
    serve_floor = RewTerm(func=mdp.agent_serve_floor_penalty, weight=0.0, params={"side": 0})
    serve_contact_high = RewTerm(func=mdp.agent_serve_contact_high, weight=0.0, params={"side": 0, "min_height": 0.90})
    serve_windup = RewTerm(
        func=mdp.agent_serve_windup,
        weight=0.0,
        params={"asset_cfg": SceneEntityCfg("robot_0"), "side": 0},
    )
    serve_ball_velocity = RewTerm(
        func=mdp.agent_serve_ball_velocity,
        weight=0.0,
        params={"side": 0, "v_target": 8.0},
    )
    serve_contact_swing = RewTerm(
        func=mdp.agent_serve_contact_swing,
        weight=0.0,
        params={"asset_cfg": SceneEntityCfg("robot_0"), "side": 0, "angle_deg": 60.0},
    )
    serve_contact_center = RewTerm(
        func=mdp.agent_serve_contact_center,
        weight=0.0,
        params={"asset_cfg": SceneEntityCfg("robot_0"), "side": 0},
    )
    serve_racket_speed = RewTerm(
        func=mdp.agent_serve_racket_speed,
        weight=0.0,
        params={"asset_cfg": SceneEntityCfg("robot_0"), "side": 0},
    )
    serve_contact_power = RewTerm(
        func=mdp.agent_serve_contact_power,
        weight=0.0,
        params={"asset_cfg": SceneEntityCfg("robot_0"), "side": 0},
    )
    serve_high = RewTerm(
        func=mdp.agent_serve_high_racket,
        weight=0.0,
        params={"asset_cfg": SceneEntityCfg("robot_0"), "side": 0},
    )
    double_hit = RewTerm(func=mdp.agent_double_hit_penalty, weight=-10.0, params={"side": 0})
    shot_fault = RewTerm(func=mdp.agent_shot_fault_penalty, weight=-8.0, params={"side": 0})
    win_loss = RewTerm(func=mdp.agent_win_loss, weight=15.0, params={"side": 0})
    track = RewTerm(
        func=mdp.agent_landing_potential, weight=0.0, params={"asset_cfg": SceneEntityCfg("robot_0"), "side": 0}
    )
    arrival = RewTerm(
        func=mdp.agent_arrival_reward, weight=0.0, params={"asset_cfg": SceneEntityCfg("robot_0"), "side": 0}
    )
    move_dir = RewTerm(
        func=mdp.agent_move_to_target, weight=0.0, params={"asset_cfg": SceneEntityCfg("robot_0"), "side": 0}
    )
    sprint = RewTerm(
        func=mdp.agent_sprint_to_target, weight=0.0, params={"asset_cfg": SceneEntityCfg("robot_0"), "side": 0}
    )
    run_speed = RewTerm(
        func=mdp.agent_run_speed, weight=0.0, params={"asset_cfg": SceneEntityCfg("robot_0"), "side": 0}
    )
    # Footwork-quality terms (Phase 1.5): body under the shuttle at contact and
    # early arrival at the interception point.  Zero-weight by default; only
    # the ``p1_footwork`` stage preset enables them.
    body_at_contact = RewTerm(
        func=mdp.agent_body_at_contact,
        weight=0.0,
        params={"asset_cfg": SceneEntityCfg("robot_0"), "side": 0},
    )
    early_arrival = RewTerm(
        func=mdp.agent_early_arrival,
        weight=0.0,
        params={"asset_cfg": SceneEntityCfg("robot_0"), "side": 0},
    )
    # Front-court / net rewards (Phase 1.5 F3).  Zero by default; the
    # ``p1_front_net`` preset enables them.
    net_racket_track = RewTerm(
        func=mdp.agent_net_racket_track,
        weight=0.0,
        params={"asset_cfg": SceneEntityCfg("robot_0"), "side": 0},
    )
    net_low_contact = RewTerm(
        func=mdp.agent_net_low_contact, weight=0.0, params={"side": 0}
    )
    net_soft_lift = RewTerm(
        func=mdp.agent_net_soft_lift, weight=0.0, params={"side": 0}
    )
    net_no_cross = RewTerm(
        func=mdp.agent_net_no_cross,
        weight=0.0,
        params={"asset_cfg": SceneEntityCfg("robot_0"), "side": 0},
    )
    wide_return = RewTerm(func=mdp.agent_wide_return_bonus, weight=0.0, params={"side": 0})
    legal_return = RewTerm(func=mdp.agent_legal_return, weight=0.0, params={"side": 0})
    pressure = RewTerm(func=mdp.agent_shot_pressure, weight=0.0, params={"side": 0})
    serve_legal = RewTerm(func=mdp.agent_serve_legal, weight=0.0, params={"side": 0})
    serve_move = RewTerm(
        func=mdp.agent_serve_approach,
        weight=0.0,
        params={"asset_cfg": SceneEntityCfg("robot_0"), "side": 0, "contact_height": 0.95},
    )
    serve_swing = RewTerm(
        func=mdp.agent_serve_swing, weight=0.0, params={"asset_cfg": SceneEntityCfg("robot_0"), "side": 0, "min_height": 0.5, "max_height": 1.6}
    )
    serve_center = RewTerm(
        func=mdp.agent_serve_center, weight=0.0, params={"asset_cfg": SceneEntityCfg("robot_0"), "side": 0}
    )
    serve_level = RewTerm(
        func=mdp.agent_serve_level, weight=0.0, params={"asset_cfg": SceneEntityCfg("robot_0"), "side": 0}
    )
    serve_face = RewTerm(
        func=mdp.agent_serve_face,
        weight=0.0,
        params={"asset_cfg": SceneEntityCfg("robot_0"), "side": 0, "tilt": 1.0},
    )
    forward = RewTerm(
        func=mdp.agent_forward_speed, weight=0.0, params={"asset_cfg": SceneEntityCfg("robot_0"), "side": 0}
    )
    feet_air = RewTerm(
        func=mdp.agent_feet_air_time,
        weight=0.0,
        params={
            "sensor_cfg": SceneEntityCfg("foot_contact_0", body_names=["left_foot_link", "right_foot_link"]),
            "threshold": 0.4,
        },
    )
    feet_slide = RewTerm(
        func=mdp.agent_feet_slide,
        weight=0.0,
        params={
            "sensor_cfg": SceneEntityCfg("foot_contact_0", body_names=["left_foot_link", "right_foot_link"]),
            "asset_cfg": SceneEntityCfg("robot_0", body_names=["left_foot_link", "right_foot_link"]),
        },
    )
    termination = RewTerm(
        func=mdp.agent_termination_penalty,
        weight=0.0,
        params={"asset_cfg": SceneEntityCfg("robot_0")},
    )


@configclass
class Player1RewardsCfg:
    """Player-1 mirror of the dense badminton objective."""

    alive = RewTerm(func=mdp.agent_alive, weight=0.5)
    upright = RewTerm(
        func=mdp.agent_upright_cost, weight=-2.0, params={"asset_cfg": SceneEntityCfg("robot_1")}
    )
    height = RewTerm(
        func=mdp.agent_root_height_cost,
        weight=-5.0,
        params={"asset_cfg": SceneEntityCfg("robot_1"), "minimum_height": 0.55},
    )
    fall = RewTerm(
        func=mdp.agent_fall_penalty,
        weight=-5.0,
        params={"asset_cfg": SceneEntityCfg("robot_1"), "minimum_height": 0.4, "max_tilt_deg": 60.0},
    )
    joint_limit = RewTerm(
        func=mdp.joint_pos_limits, weight=-2.0, params={"asset_cfg": SceneEntityCfg("robot_1", joint_names=[".*"])}
    )
    action_rate = RewTerm(func=mdp.agent_action_rate_l2, weight=-0.05, params={"action_name": "player_1"})
    ang_vel_xy = RewTerm(
        func=mdp.agent_base_ang_vel_xy_penalty,
        weight=0.0,
        params={"asset_cfg": SceneEntityCfg("robot_1")},
    )
    foot_slip = RewTerm(
        func=mdp.foot_slip_penalty,
        weight=-0.05,
        params={"asset_cfg": SceneEntityCfg("robot_1", body_names=["left_foot_link", "right_foot_link"])},
    )
    racket_ground = RewTerm(
        func=mdp.racket_ground_support_penalty,
        weight=-2.0,
        params={
            "sensor_cfg": SceneEntityCfg("racket_ground_contact_1", body_names=["racket_link"]),
            "force_threshold": 3.0,
            "force_scale": 10.0,
            "max_penalty": 1.0,
        },
    )
    approach = RewTerm(
        func=mdp.agent_approach_potential,
        weight=1.5,
        params={"asset_cfg": SceneEntityCfg("robot_1"), "side": 1},
    )
    hit = RewTerm(
        func=mdp.agent_hit_reward,
        weight=4.0,
        params={"asset_cfg": SceneEntityCfg("robot_1"), "side": 1},
    )
    contact = RewTerm(
        func=mdp.agent_racket_contact_bonus,
        weight=0.0,
        # Radius stays at the 0.35 m default: tightening it to 0.45 while the
        # policy sat at 0.97 m paid exactly zero and made the metric worse
        # (0.88 -> 0.97 m over 50 iters).  The approach gradient comes from
        # ``racket_intercept`` and ``approach`` instead.
        params={"asset_cfg": SceneEntityCfg("robot_1"), "side": 1},
    )
    swing = RewTerm(
        func=mdp.agent_swing_speed,
        weight=0.0,
        params={"asset_cfg": SceneEntityCfg("robot_1"), "side": 1},
    )
    outgoing = RewTerm(
        func=mdp.agent_hit_outgoing,
        weight=0.0,
        params={"side": 1},
    )
    hit_height = RewTerm(
        func=mdp.agent_hit_height_bonus,
        weight=0.0,
        params={"side": 1},
    )
    net_clear = RewTerm(
        func=mdp.agent_hit_net_clearance,
        weight=0.0,
        params={"side": 1},
    )
    lift = RewTerm(
        func=mdp.agent_hit_lift,
        weight=0.0,
        params={"asset_cfg": SceneEntityCfg("robot_1"), "side": 1},
    )
    raise_r = RewTerm(
        func=mdp.agent_racket_raise,
        weight=0.0,
        params={"asset_cfg": SceneEntityCfg("robot_1"), "side": 1},
    )
    intercept = RewTerm(
        func=mdp.agent_intercept_arrival,
        weight=0.0,
        params={"asset_cfg": SceneEntityCfg("robot_1"), "side": 1},
    )
    intercept_body = RewTerm(
        func=mdp.agent_intercept_arrival,
        weight=0.0,
        params={"asset_cfg": SceneEntityCfg("robot_1"), "side": 1, "radius": 1.4},
    )
    racket_intercept = RewTerm(
        func=mdp.agent_racket_intercept,
        weight=0.0,
        # Keep the 1.5 m radius so the term pays at the current ~1 m distance
        # ((1 - 1/1.5) = 0.33 per hit); the weight is what makes closing the
        # last half metre worth something.
        params={"asset_cfg": SceneEntityCfg("robot_1"), "side": 1},
    )
    diag = RewTerm(
        func=mdp.agent_swing_diagonal,
        weight=0.0,
        params={"asset_cfg": SceneEntityCfg("robot_1"), "side": 1},
    )
    return_net = RewTerm(func=mdp.agent_return_reward, weight=6.0, params={"side": 1})
    landing = RewTerm(
        func=mdp.agent_landing_reward, weight=2.0, params={"side": 1, "deep_x": 4.0, "wide_y": 1.5}
    )
    coop_depth = RewTerm(
        func=mdp.agent_coop_depth_reward, weight=2.0, params={"side": 1, "deep_x": 4.0}
    )
    coop_miss = RewTerm(func=mdp.agent_coop_miss_penalty, weight=-1.5, params={"side": 1})
    serve_fault = RewTerm(func=mdp.agent_serve_fault_penalty, weight=-15.0, params={"side": 1})
    serve_success = RewTerm(func=mdp.agent_serve_success, weight=0.0, params={"side": 1})
    serve_stall = RewTerm(
        func=mdp.agent_serve_stall_penalty, weight=0.0, params={"side": 1, "grace": 2.0}
    )
    serve_track_cost = RewTerm(
        func=mdp.agent_serve_track_cost,
        weight=0.0,
        params={"asset_cfg": SceneEntityCfg("robot_1"), "side": 1},
    )
    serve_height = RewTerm(func=mdp.agent_serve_height_penalty, weight=0.0, params={"side": 1})
    serve_floor = RewTerm(func=mdp.agent_serve_floor_penalty, weight=0.0, params={"side": 1})
    serve_contact_high = RewTerm(func=mdp.agent_serve_contact_high, weight=0.0, params={"side": 1, "min_height": 0.90})
    serve_windup = RewTerm(
        func=mdp.agent_serve_windup,
        weight=0.0,
        params={"asset_cfg": SceneEntityCfg("robot_1"), "side": 1},
    )
    serve_ball_velocity = RewTerm(
        func=mdp.agent_serve_ball_velocity,
        weight=0.0,
        params={"side": 1, "v_target": 8.0},
    )
    serve_contact_swing = RewTerm(
        func=mdp.agent_serve_contact_swing,
        weight=0.0,
        params={"asset_cfg": SceneEntityCfg("robot_1"), "side": 1, "angle_deg": 60.0},
    )
    serve_contact_center = RewTerm(
        func=mdp.agent_serve_contact_center,
        weight=0.0,
        params={"asset_cfg": SceneEntityCfg("robot_1"), "side": 1},
    )
    serve_racket_speed = RewTerm(
        func=mdp.agent_serve_racket_speed,
        weight=0.0,
        params={"asset_cfg": SceneEntityCfg("robot_1"), "side": 1},
    )
    serve_contact_power = RewTerm(
        func=mdp.agent_serve_contact_power,
        weight=0.0,
        params={"asset_cfg": SceneEntityCfg("robot_1"), "side": 1},
    )
    serve_high = RewTerm(
        func=mdp.agent_serve_high_racket,
        weight=0.0,
        params={"asset_cfg": SceneEntityCfg("robot_1"), "side": 1},
    )
    double_hit = RewTerm(func=mdp.agent_double_hit_penalty, weight=-10.0, params={"side": 1})
    shot_fault = RewTerm(func=mdp.agent_shot_fault_penalty, weight=-8.0, params={"side": 1})
    win_loss = RewTerm(func=mdp.agent_win_loss, weight=15.0, params={"side": 1})
    track = RewTerm(
        func=mdp.agent_landing_potential, weight=0.0, params={"asset_cfg": SceneEntityCfg("robot_1"), "side": 1}
    )
    arrival = RewTerm(
        func=mdp.agent_arrival_reward, weight=0.0, params={"asset_cfg": SceneEntityCfg("robot_1"), "side": 1}
    )
    move_dir = RewTerm(
        func=mdp.agent_move_to_target, weight=0.0, params={"asset_cfg": SceneEntityCfg("robot_1"), "side": 1}
    )
    sprint = RewTerm(
        func=mdp.agent_sprint_to_target, weight=0.0, params={"asset_cfg": SceneEntityCfg("robot_1"), "side": 1}
    )
    run_speed = RewTerm(
        func=mdp.agent_run_speed, weight=0.0, params={"asset_cfg": SceneEntityCfg("robot_1"), "side": 1}
    )
    body_at_contact = RewTerm(
        func=mdp.agent_body_at_contact,
        weight=0.0,
        params={"asset_cfg": SceneEntityCfg("robot_1"), "side": 1},
    )
    early_arrival = RewTerm(
        func=mdp.agent_early_arrival,
        weight=0.0,
        params={"asset_cfg": SceneEntityCfg("robot_1"), "side": 1},
    )
    net_racket_track = RewTerm(
        func=mdp.agent_net_racket_track,
        weight=0.0,
        params={"asset_cfg": SceneEntityCfg("robot_1"), "side": 1},
    )
    net_low_contact = RewTerm(
        func=mdp.agent_net_low_contact, weight=0.0, params={"side": 1}
    )
    net_soft_lift = RewTerm(
        func=mdp.agent_net_soft_lift, weight=0.0, params={"side": 1}
    )
    net_no_cross = RewTerm(
        func=mdp.agent_net_no_cross,
        weight=0.0,
        params={"asset_cfg": SceneEntityCfg("robot_1"), "side": 1},
    )
    wide_return = RewTerm(func=mdp.agent_wide_return_bonus, weight=0.0, params={"side": 1})
    legal_return = RewTerm(func=mdp.agent_legal_return, weight=0.0, params={"side": 1})
    pressure = RewTerm(func=mdp.agent_shot_pressure, weight=0.0, params={"side": 1})
    serve_legal = RewTerm(func=mdp.agent_serve_legal, weight=0.0, params={"side": 1})
    serve_move = RewTerm(
        func=mdp.agent_serve_approach,
        weight=0.0,
        params={"asset_cfg": SceneEntityCfg("robot_1"), "side": 1, "contact_height": 0.95},
    )
    serve_swing = RewTerm(
        func=mdp.agent_serve_swing, weight=0.0, params={"asset_cfg": SceneEntityCfg("robot_1"), "side": 1, "min_height": 0.5, "max_height": 1.6}
    )
    serve_center = RewTerm(
        func=mdp.agent_serve_center, weight=0.0, params={"asset_cfg": SceneEntityCfg("robot_1"), "side": 1}
    )
    serve_level = RewTerm(
        func=mdp.agent_serve_level, weight=0.0, params={"asset_cfg": SceneEntityCfg("robot_1"), "side": 1}
    )
    serve_face = RewTerm(
        func=mdp.agent_serve_face,
        weight=0.0,
        params={"asset_cfg": SceneEntityCfg("robot_1"), "side": 1, "tilt": 1.0},
    )
    forward = RewTerm(
        func=mdp.agent_forward_speed, weight=0.0, params={"asset_cfg": SceneEntityCfg("robot_1"), "side": 1}
    )
    feet_air = RewTerm(
        func=mdp.agent_feet_air_time,
        weight=0.0,
        params={
            "sensor_cfg": SceneEntityCfg("foot_contact_1", body_names=["left_foot_link", "right_foot_link"]),
            "threshold": 0.4,
        },
    )
    feet_slide = RewTerm(
        func=mdp.agent_feet_slide,
        weight=0.0,
        params={
            "sensor_cfg": SceneEntityCfg("foot_contact_1", body_names=["left_foot_link", "right_foot_link"]),
            "asset_cfg": SceneEntityCfg("robot_1", body_names=["left_foot_link", "right_foot_link"]),
        },
    )
    termination = RewTerm(
        func=mdp.agent_termination_penalty,
        weight=0.0,
        params={"asset_cfg": SceneEntityCfg("robot_1")},
    )


@configclass
class DualTerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    rally_resolved = DoneTerm(func=mdp.rally_resolved)
    fell_0 = DoneTerm(func=mdp.robot_fell, params={"asset_cfg": SceneEntityCfg("robot_0")})
    fell_1 = DoneTerm(func=mdp.robot_fell, params={"asset_cfg": SceneEntityCfg("robot_1")})


@configclass
class DualAgentBadmintonEnvCfg(ManagerBasedRLEnvCfg):
    scene: DualAgentSceneCfg = DualAgentSceneCfg(num_envs=4096, env_spacing=15.0)
    observations: DualObservationsCfg = DualObservationsCfg()
    actions: DualActionsCfg = DualActionsCfg()
    events: DualEventsCfg = DualEventsCfg()
    rewards: Player0RewardsCfg = Player0RewardsCfg()
    player_1_rewards: Player1RewardsCfg = Player1RewardsCfg()
    terminations: DualTerminationsCfg = DualTerminationsCfg()
    shuttle_mass = 0.00519
    shuttle_drag_k = 0.00110
    gravity_z = -9.81
    shuttle_landing_detection_height = 0.03
    hit_contact_threshold = 1.0
    max_serve_height = 1.15
    return_history_window = 8

    # Automatic ball-machine curriculum (hit_move).  Promotion requires a high
    # return rate and a low fall rate sustained over a large episode window, so
    # a policy cannot advance by only getting more attempts.
    # Single-robot drills (``hit_move_widen``): only the side that owns the
    # current rally is trained.  The other robot is frozen at the default pose
    # and parked behind its own back line, so a return can land and be judged
    # without a second policy interfering with it.
    single_side: bool = False
    freeze_passive: bool = False
    passive_action_scale: float = 0.0
    passive_x: float = 7.60
    # Whether the frozen passive robot is parked behind its own back line.
    # Parking keeps a return from bouncing off it, but ``passive_x=7.60`` is
    # ~4 sigma outside the opponent-position statistics learned with both
    # robots live.  Opening-only drills keep it at its normal spawn instead
    # (in-distribution) and let the ball land in the empty court.
    bench_passive: bool = True
    # Adversarial rallies (``match``): both robots are trained and the frozen
    # landing/interception target is re-aimed after every hit, so the footwork
    # shaping follows the shuttle through the whole rally instead of describing
    # only the ball-machine opening.  ``receive_side`` then tracks the side on
    # turn rather than the opening receiver.
    rally_targets: bool = False
    planned_interception: bool = False
    planned_outcome_rewards: bool = False
    planned_dense_rewards: bool = False
    opponent_invariant_actor: bool = False
    independent_feed_opponent: bool = False
    contact_practice_fraction: float = 0.0
    fast_training: bool = False
    planned_reward_gamma: float = 0.995
    interception_speed: float = 1.55
    interception_spawn_assist: bool = False
    opening_practice_fraction: float = 0.0
    # Official play-branch reset geometry (BadmintonLab-Game @ play,
    # player0_cfg.reset_player_0_root): x = -0.5*half_length +- 0.35 with
    # half_length = 6.7, i.e. MID-COURT -3.70..-3.00 (distance from net
    # 3.00..3.70, mirrored per side).  NOT the back line.  The opening drop is
    # (-0.5*half_length + 0.8, 0, 2.2) = (-2.55, 0, 2.2), 0.8 m net-ward of the
    # spawn centre; contact must stay <= 1.15 m.
    serve_spawn_x: tuple[float, float] = (3.00, 3.70)
    # The evaluator resets the receiver identically on its own mid-court box
    # (+3.00..+3.70), so serve rows must place it there too or
    # ``opponent_pos_court`` is trained out of distribution.
    serve_receiver_x: tuple[float, float] = (3.00, 3.70)
    serve_yaw: float = 0.0
    serve_return_replay_path: str | None = None
    # Official lateral spread: +-0.15 * singles_half_width = +-0.3885 m.
    serve_spawn_y: tuple[float, float] = (-0.39, 0.39)
    # Gate promotion on shots that actually land inside the opponent court
    # (``legal_return`` / ``legal_serve``), not merely on crossing the net.
    legal_return_gate: bool = False
    # Dense speed target (m/s) for the active receiver.  Each curriculum level
    # raises it so the gait is pushed beyond the 0.6 m/s walk it started from.
    run_speed_target: float = 1.0
    # Phase 1.5: discount the per-return bonus by the body's arrival quality at
    # the 1.6 m crossing (see ``agent_return_reward``).  Only p1_footwork sets it.
    footwork_return_gate: bool = False
    # Per-rally cap on how many of this player's hits still earn per-hit
    # shaping.  Used by ``_hit_budget_mask``; 0 disables it.  Competitive
    # self-play sets it so a tap rally cannot pay out forever.
    process_reward_cap: int = 0
    # Blend weight of the fixed serve-ready joint offset added to the server's
    # action while the opening has not been hit yet, and the number of control
    # steps over which it decays to zero.  Training aid only: the deployed
    # model must produce the whole action by itself.
    serve_hold_bias: float = 0.0
    serve_hold_anneal_steps: int = 0
    # Two-stage serve prior (2026-11-21): while the opening shuttle is above
    # ``serve_windup_z`` the racket is blended toward READY+offsets (wind-up);
    # below it, toward READY (sweep through the drop point).  PPO only has to
    # refine the arc the prior already places on the ball.  Offsets are joint
    # deltas (rad) from _SERVE_READY_ARM; None keeps the single-pose bias.
    serve_windup_offsets: dict | None = None
    serve_windup_z: float = 1.9
    serve_prior_low: float = 0.95
    # Sweep target = READY + these offsets: the racket must accelerate THROUGH
    # the drop point, not decelerate into it (a target at the ball brakes the
    # arm at contact -- contact_swing stayed ~0 through 263 prior iterations).
    serve_sweep_offsets: dict | None = None
    # Blend the NON-arm joints (legs, head, free arm) toward the default stance
    # while the opening is pending.  The probe (zero leg action) produced a
    # legal hit; training did not because the policy's feed-style footwork
    # drifts the root and carries the sweep off the drop.
    serve_leg_bias: float = 0.0
    # Exclude the Waist from the guided mask: the torso servo can add body
    # rotation on top of the guided arm pose -- the only remaining route to
    # the ~5 m/s racket speed the serve geometry requires (arm caps ~2 m/s).
    serve_prior_free_waist: bool = False
    # Guided hip-push during the serve fall (probe 2026-11-21 21:00: liftA +
    # push 0.4 was the only combo with deterministic contact + up velocity).
    serve_push: float = 0.0
    serve_push_hi: float = 1.5

    curriculum_enabled: bool = False
    curriculum_return_target: float = 0.70
    curriculum_fall_target: float = 0.10
    # Serve-level gate: fraction of legal serves (hit below 1.15 m and sent
    # over the net).  Zero for every non-serve level.
    curriculum_serve_target: float = 0.0
    # Rally-quality gate: minimum mean shuttle contacts per finished rally.
    # Stops the ladder from promoting on a batch of one-shot rallies, which is
    # what an outcome-only reward produces before the defence has caught up.
    curriculum_hits_target: float = 0.0
    # Staged gate: the first levels only need 70%/10%; the last levels reach
    # 90%/3%.  This keeps the final standard high without stalling at level 0.
    curriculum_return_targets: tuple[float, ...] = (0.70, 0.85, 0.90)
    curriculum_fall_targets: tuple[float, ...] = (0.10, 0.05, 0.03)
    curriculum_window: int = 50000
    curriculum_speed_step: float = 1.0
    curriculum_x_step: float = 0.05
    curriculum_y_step: float = 0.05
    curriculum_speed_max: tuple[float, float] = (17.0, 20.0)
    curriculum_launch_x_step: float = 0.3
    curriculum_launch_x_max: tuple[float, float] = (5.2, 5.6)
    # Difficulty replay weights: keep older levels in the reset distribution.
    curriculum_replay_current: float = 0.60
    curriculum_replay_previous: float = 0.25
    curriculum_replay_older: float = 0.15
    # Stable sidecar so a resumed/mixed run does not reset to level 0.
    curriculum_state_path: str | None = None
    # Curriculum v2: a list of levels, each mixing shot archetypes from
    # ``mdp.shuttle.SHOT_CATALOG`` with its own promotion gates.  When set it
    # replaces the single-range auto-widening above.
    curriculum_plan: list[dict] | None = None
    curriculum_unlock_all: bool = False

    # Curriculum state (changed by `apply_stage` before the env is built).
    stage: str = "selfplay"
    shuttle_active: bool = True
    shuttle_mode_probs: tuple[float, float, float] = (0.0, 0.8, 0.2)
    # "drop" = vertical drop from ``drop_position_xz``; "toss" = high side toss
    # from near the net (contact height ~1.5 m, not controlled by timing).
    feed_style: str = "drop"
    launch_speed_range: tuple[float, float] = (18.0, 28.0)
    launch_elevation_range: tuple[float, float] = (22.0, 38.0)
    # Where the ball machine stands, in court-local x (positive = behind the
    # serving side).  A closer machine can feed a slower shuttle that still
    # lands near the receiver, which is the basis of the hit_move curriculum.
    launch_x_range: tuple[float, float] = (4.4, 6.0)
    # Canonical (player 0) stance of both players and the opening drop, in
    # metres.  Mirrored for player 1 by `apply_stage`.
    spawn_x_range: tuple[float, float] = (-3.7, -3.0)
    # Lateral spawn spread, mirrored per side.  Widened by the match curriculum
    # together with ``spawn_x_range`` so the opening feed stays reachable.
    spawn_y_range: tuple[float, float] = (-0.35, 0.35)
    drop_position_xz: tuple[float, float] = (-3.1, 2.2)
    # Landing box for the ball machine, in court-local x and |y|.  The *_max
    # fields are the final box the automatic curriculum may widen up to.
    launch_target_x: tuple[float, float] = (-3.6, -2.0)
    launch_y_limit: float = 2.0
    launch_target_x_max: tuple[float, float] = (-3.6, -2.0)
    launch_y_limit_max: float = 2.0
    coop_launch_speed_range: tuple[float, float] = (16.0, 24.0)
    coop_launch_elevation_range: tuple[float, float] = (26.0, 40.0)
    coop: bool = False
    fall_termination: bool = False
    approach_min_height: float = 0.3
    approach_max_height: float = 2.2
    drag_randomization_scale: float = 0.1

    def __post_init__(self):
        # Eval-aligned physics (fine-tune 2026-11-22): the play harness runs
        # 1000 Hz physics with 20-step decimation; training ran 200 Hz / 4.
        # Contact energy transfer differs enough to break the serve, so the
        # fine-tune must see the eval timestep.
        self.decimation = 20
        self.episode_length_s = 30.0
        self.sim.dt = 0.001
        self.sim.render_interval = self.decimation
        # 4096 courts with falling robots exceed the default contact patch
        # capacity (5 * 2**15); PhysX then drops manifolds and the physics
        # silently degrades.
        self.sim.physx.gpu_max_rigid_patch_count = 2**19
        self.viewer.origin_type = "world"
        self.viewer.eye = (7.0, -9.0, 5.0)
        self.viewer.lookat = (0.0, 0.0, 0.8)
        self.court = _COURT_CFG
        from badmintonlab_game.assets.court import create_badminton_court

        for asset_name, asset_cfg in create_badminton_court(self.court).items():
            setattr(self.scene, asset_name, asset_cfg)


_STAGE_PRESETS = {
    "stand": {
        "spawn_x": (-3.7, -3.0),
        "drop": (-3.1, 2.2),
        "shuttle_active": False,
        "modes": (1.0, 0.0, 0.0),
        "coop": False,
        "fall_termination": True,
        "episode": 8.0,
        "speed": (18.0, 28.0),
        "elevation": (22.0, 38.0),
        "weights": {
            "alive": 1.0,
            "upright": -2.0,
            "height": -5.0,
            "fall": -5.0,
            "joint_limit": -2.0,
            "action_rate": -0.05,
            "foot_slip": -0.05,
            "racket_ground": -2.0,
            "approach": 0.0,
            "hit": 0.0,
            "contact": 0.0,
            "swing": 0.0,
            "outgoing": 0.0,
            "hit_height": 0.0,
            "net_clear": 0.0,
            "lift": 0.0,
            "raise_r": 0.0,
            "intercept": 0.0,
            "racket_intercept": 0.0,
            "diag": 0.0,
            "return_net": 0.0,
            "landing": 0.0,
            "coop_depth": 0.0,
            "coop_miss": 0.0,
            "serve_fault": 0.0,
            "double_hit": 0.0,
            "shot_fault": 0.0,
            "win_loss": 0.0,
            "track": 0.0,
            "arrival": 0.0,
            "move_dir": 0.0,
            "sprint": 0.0,
            "forward": 0.0,
            "feet_air": 0.0,
            "feet_slide": 0.0,
            "termination": 0.0,
        },
    },
    "walk": {
        "spawn_x": (-3.7, -3.0),
        "drop": (-3.1, 2.2),
        "shuttle_active": False,
        "modes": (1.0, 0.0, 0.0),
        "coop": False,
        "fall_termination": True,
        "episode": 20.0,
        "speed": (18.0, 24.0),
        "elevation": (30.0, 45.0),
        "weights": {
            "alive": 0.5,
            "upright": -1.0,
            "height": -1.0,
            "fall": 0.0,
            "joint_limit": -1.0,
            "action_rate": -0.01,
            "foot_slip": 0.0,
            "racket_ground": -1.0,
            "approach": 0.0,
            "hit": 0.0,
            "contact": 0.0,
            "swing": 0.0,
            "outgoing": 0.0,
            "hit_height": 0.0,
            "net_clear": 0.0,
            "lift": 0.0,
            "raise_r": 0.0,
            "intercept": 0.0,
            "racket_intercept": 0.0,
            "diag": 0.0,
            "return_net": 0.0,
            "landing": 0.0,
            "coop_depth": 0.0,
            "coop_miss": 0.0,
            "serve_fault": 0.0,
            "double_hit": 0.0,
            "shot_fault": 0.0,
            "win_loss": 0.0,
            "track": 0.0,
            "arrival": 0.0,
            "move_dir": 0.0,
            "sprint": 0.0,
            "forward": 1.5,
            "feet_air": 0.25,
            "feet_slide": -0.1,
            "termination": -100.0,
        },
    },
    "move": {
        "spawn_x": (-3.7, -3.0),
        "drop": (-2.4, 2.2),
        "shuttle_active": True,
        "modes": (0.0, 0.0, 1.0),
        "coop": False,
        "fall_termination": True,
        "episode": 10.0,
        "speed": (18.0, 24.0),
        "elevation": (30.0, 45.0),
        "target_x": (-2.9, -2.3),
        "target_x_max": (-2.9, -1.8),
        "y_limit": 0.7,
        "y_limit_max": 1.2,
        "weights": {
            "alive": 0.5,
            "upright": -1.0,
            "height": -1.0,
            "fall": 0.0,
            "joint_limit": -1.0,
            "action_rate": -0.01,
            "foot_slip": 0.0,
            "racket_ground": -1.0,
            "approach": 0.0,
            "hit": 0.0,
            "contact": 0.0,
            "swing": 0.0,
            "outgoing": 0.0,
            "hit_height": 0.0,
            "net_clear": 0.0,
            "lift": 0.0,
            "raise_r": 0.0,
            "intercept": 0.0,
            "racket_intercept": 0.0,
            "diag": 0.0,
            "return_net": 0.0,
            "landing": 0.0,
            "coop_depth": 0.0,
            "coop_miss": 0.0,
            "serve_fault": 0.0,
            "double_hit": -5.0,
            "shot_fault": 0.0,
            "win_loss": 0.0,
            "track": 10.0,
            "arrival": 6.0,
            "move_dir": 6.0,
            "sprint": 2.0,
            "forward": 0.0,
            "feet_air": 0.25,
            "feet_slide": -0.1,
            "termination": -100.0,
        },
    },
    "hit_move": {
        # Footwork + racket in one task: run to the landing box and hit the
        # shuttle back over the net.  Keeps the gait because locomotion is
        # rewarded every episode instead of being forgotten between stages.
        "spawn_x": (-3.7, -3.0),
        "drop": (-2.4, 2.2),
        "shuttle_active": True,
        "modes": (0.0, 0.0, 1.0),
        "coop": False,
        "fall_termination": True,
        "episode": 10.0,
        "speed": (14.0, 15.0),
        "elevation": (36.0, 39.0),
        "launch_x": (3.8, 4.2),
        "target_x": (-2.95, -2.55),
        "target_x_max": (-3.2, -2.3),
        "y_limit": 0.25,
        "y_limit_max": 0.7,
        # A slower shuttle needs a closer ball machine to still land near the
        # receiver.  Raise speed and move the machine back as the policy
        # proves it can return the easier feed with very few falls.
        "curriculum": True,
        "curriculum_return_targets": (0.70, 0.85, 0.90),
        "curriculum_fall_targets": (0.10, 0.05, 0.03),
        "curriculum_window": 30000,
        "curriculum_speed_step": 1.0,
        "curriculum_x_step": -0.05,
        "curriculum_y_step": 0.09,
        "curriculum_speed_max": (18.0, 20.0),
        "curriculum_launch_x_step": 0.3,
        "curriculum_launch_x_max": (5.2, 5.6),
        # Staged shot catalog (curriculum v2).  Each level keeps the older
        # feeds in the reset mix via the replay weights, so widening never
        # trades a learned shot for a new one.  Gates are training-time
        # return/fall rates over the current level only.
        "curriculum_plan": [
            {
                "name": "warmup_trained_feed",
                "shots": [
                    {
                        "type": "slow_high",
                        "weight": 1.0,
                        "overrides": {
                            "speed": (15.0, 17.0),
                            "elevation": (36.0, 39.0),
                            "launch_x": (4.2, 4.8),
                            "target_x": (-3.05, -2.45),
                            "y_limit": 0.45,
                        },
                    }
                ],
                "gate_return": 0.76,
                "gate_fall": 0.11,
            },
            {
                "name": "slow_wide",
                "shots": [
                    {
                        "type": "slow_high",
                        "weight": 1.0,
                        "overrides": {
                            "speed": (14.0, 18.0),
                            "elevation": (34.0, 42.0),
                            "launch_x": (4.0, 5.0),
                            "target_x": (-3.4, -2.2),
                            "y_limit": 0.9,
                        },
                    }
                ],
                "gate_return": 0.76,
                "gate_fall": 0.10,
            },
            {
                "name": "depth_front",
                "shots": [
                    {
                        "type": "slow_high",
                        "weight": 0.70,
                        "overrides": {
                            "speed": (14.0, 18.0),
                            "elevation": (34.0, 42.0),
                            "launch_x": (4.0, 5.0),
                            "target_x": (-3.4, -2.2),
                            "y_limit": 0.9,
                        },
                    },
                    {"type": "drop", "weight": 0.30},
                ],
                "gate_return": 0.74,
                "gate_fall": 0.10,
            },
            {
                "name": "depth_back",
                "shots": [
                    {
                        "type": "slow_high",
                        "weight": 0.40,
                        "overrides": {
                            "speed": (14.0, 18.0),
                            "elevation": (34.0, 42.0),
                            "launch_x": (4.0, 5.0),
                            "target_x": (-3.4, -2.2),
                            "y_limit": 0.9,
                        },
                    },
                    {"type": "drop", "weight": 0.30},
                    {"type": "deep_clear", "weight": 0.30},
                ],
                "gate_return": 0.73,
                "gate_fall": 0.10,
            },
            {
                "name": "width",
                "shots": [
                    {
                        "type": "slow_high",
                        "weight": 0.40,
                        "overrides": {
                            "speed": (14.0, 18.0),
                            "elevation": (34.0, 42.0),
                            "launch_x": (4.0, 5.0),
                            "target_x": (-3.4, -2.2),
                            "y_limit": 2.2,
                            "yaw_limit_deg": 30.0,
                        },
                    },
                    {
                        "type": "drop",
                        "weight": 0.30,
                        "overrides": {"y_limit": 2.2, "yaw_limit_deg": 30.0},
                    },
                    {
                        "type": "deep_clear",
                        "weight": 0.30,
                        "overrides": {"y_limit": 2.2, "yaw_limit_deg": 30.0},
                    },
                ],
                "gate_return": 0.72,
                "gate_fall": 0.11,
            },
            {
                "name": "net",
                "shots": [
                    {
                        "type": "slow_high",
                        "weight": 0.35,
                        "overrides": {
                            "speed": (14.0, 18.0),
                            "elevation": (34.0, 42.0),
                            "launch_x": (4.0, 5.0),
                            "target_x": (-3.4, -2.2),
                            "y_limit": 2.2,
                            "yaw_limit_deg": 30.0,
                        },
                    },
                    {
                        "type": "drop",
                        "weight": 0.25,
                        "overrides": {"y_limit": 2.2, "yaw_limit_deg": 30.0},
                    },
                    {
                        "type": "deep_clear",
                        "weight": 0.25,
                        "overrides": {"y_limit": 2.2, "yaw_limit_deg": 30.0},
                    },
                    {"type": "net", "weight": 0.15},
                ],
                "gate_return": 0.70,
                "gate_fall": 0.12,
            },
            {
                "name": "drive",
                "shots": [
                    {
                        "type": "slow_high",
                        "weight": 0.30,
                        "overrides": {
                            "speed": (14.0, 18.0),
                            "elevation": (34.0, 42.0),
                            "launch_x": (4.0, 5.0),
                            "target_x": (-3.4, -2.2),
                            "y_limit": 2.2,
                            "yaw_limit_deg": 30.0,
                        },
                    },
                    {
                        "type": "drop",
                        "weight": 0.20,
                        "overrides": {"y_limit": 2.2, "yaw_limit_deg": 30.0},
                    },
                    {
                        "type": "deep_clear",
                        "weight": 0.20,
                        "overrides": {"y_limit": 2.2, "yaw_limit_deg": 30.0},
                    },
                    {"type": "net", "weight": 0.10},
                    {"type": "drive", "weight": 0.20},
                ],
                "gate_return": 0.68,
                "gate_fall": 0.12,
            },
            {
                "name": "smash",
                "shots": [
                    {
                        "type": "slow_high",
                        "weight": 0.25,
                        "overrides": {
                            "speed": (14.0, 18.0),
                            "elevation": (34.0, 42.0),
                            "launch_x": (4.0, 5.0),
                            "target_x": (-3.4, -2.2),
                            "y_limit": 2.2,
                            "yaw_limit_deg": 30.0,
                        },
                    },
                    {
                        "type": "drop",
                        "weight": 0.20,
                        "overrides": {"y_limit": 2.2, "yaw_limit_deg": 30.0},
                    },
                    {
                        "type": "deep_clear",
                        "weight": 0.20,
                        "overrides": {"y_limit": 2.2, "yaw_limit_deg": 30.0},
                    },
                    {"type": "net", "weight": 0.10},
                    {"type": "drive", "weight": 0.15},
                    {"type": "smash", "weight": 0.10},
                ],
                "gate_return": 0.66,
                "gate_fall": 0.13,
            },
            {
                "name": "mixed",
                "shots": [
                    {
                        "type": "slow_high",
                        "weight": 0.20,
                        "overrides": {"y_limit": 2.4, "yaw_limit_deg": 30.0},
                    },
                    {
                        "type": "drop",
                        "weight": 0.20,
                        "overrides": {"y_limit": 2.4, "yaw_limit_deg": 30.0},
                    },
                    {
                        "type": "deep_clear",
                        "weight": 0.20,
                        "overrides": {"y_limit": 2.4, "yaw_limit_deg": 30.0},
                    },
                    {
                        "type": "net",
                        "weight": 0.10,
                        "overrides": {"y_limit": 2.0, "yaw_limit_deg": 30.0},
                    },
                    {"type": "drive", "weight": 0.15},
                    {"type": "smash", "weight": 0.15},
                ],
                "gate_return": 0.72,
                "gate_fall": 0.10,
            },
            {
                # Final level: the assignment's opening rule.  Each rally the
                # serving side is sampled, the shuttle is placed stationary
                # above that player's half and falls freely; the server must
                # hit it, and the contact height must not exceed 1.15 m.
                # The receiver then returns it and the rally continues.
                "name": "standard_serve",
                "serve": True,
                "shots": [],
                "gate_return": 0.55,
                "gate_fall": 0.12,
                "gate_serve": 0.60,
            },
        ],
        "weights": {
            "alive": 0.5,
            "upright": -6.0,
            "height": -6.0,
            "fall": 0.0,
            "joint_limit": -1.0,
            "action_rate": -0.12,
            "ang_vel_xy": -0.05,
            "foot_slip": -0.15,
            "racket_ground": -1.0,
            "approach": 5.0,
            "hit": 3.0,
            "contact": 4.0,
            "swing": 1.0,
            "outgoing": 6.0,
            "hit_height": 4.0,
            "net_clear": 5.0,
            "lift": 2.0,
            "raise_r": 6.0,
            "intercept": 3.0,
            "racket_intercept": 4.0,
            "diag": 5.0,
            "return_net": 25.0,
            "landing": 2.0,
            "coop_depth": 0.0,
            "coop_miss": 0.0,
            "serve_fault": -15.0,
            "serve_success": 10.0,
            "double_hit": -8.0,
            "shot_fault": -8.0,
            "win_loss": 0.0,
            "track": 6.0,
            "arrival": 6.0,
            "move_dir": 3.0,
            "sprint": 0.2,
            "forward": 0.0,
            "feet_air": 0.25,
            "feet_slide": -0.1,
            "termination": -100.0,
        },
    },
    "hit_move_p1": {
        # Phase 1: pure distribution curriculum on the hit_move reward.
        #
        # The 5100 base collapses when the spawn/feed box is moved too far at
        # once (the alpha_league attempt teleported it to x=-5 and produced
        # ~0.003 contacts per episode).  Here the reward, network, optimizer
        # and observation normalizer are all left untouched; only the slow_high
        # feed box is widened, one axis at a time, with per-level gates.
        #
        # Phase 1 is an opening-receive drill, not a rally: only the receiver
        # of the ball-machine feed is trained.  The opponent is frozen at the
        # default pose at its NORMAL spawn (not parked behind the back line,
        # which is a 4 sigma out-of-distribution opponent position) and earns
        # nothing.  The receiver's return lands in the empty court, so no
        # second exchange can happen; every reward comes from the machine's
        # shuttle.  This also makes the gate's return metric an opening-return
        # rate instead of a rally-internal exchange rate.
        "single_side": True,
        "freeze_passive": True,
        "bench_passive": False,
        # The promotion gate has to measure the same thing the drill rewards.
        # ``return_history`` is an 8-slot rolling window that only opens a slot
        # for a side when its OPPONENT hits, so with a frozen partner the
        # trained side collects at most one slot per episode and the window
        # reads ~0.18 while the real opening-return rate is ~0.56 (measured at
        # level 7, 2026-11-03).  Every level would hold forever.  The legal
        # gate counts one episode = one opening: the receiver hit the shuttle,
        # it crossed the net and it landed inside the opponent court.
        "legal_return_gate": True,
        "spawn_x": (-3.7, -3.0),
        "spawn_y": (-0.35, 0.35),
        "drop": (-2.4, 2.2),
        "shuttle_active": True,
        "modes": (0.0, 0.0, 1.0),
        "coop": False,
        "fall_termination": True,
        "episode": 10.0,
        # Level-0 feed is also the top-level fallback used when the curriculum
        # is disabled for a fixed evaluation.
        "speed": (15.0, 17.0),
        "elevation": (36.0, 39.0),
        "launch_x": (4.2, 4.8),
        "target_x": (-3.05, -2.45),
        "target_x_max": (-6.4, -5.0),
        "y_limit": 0.45,
        "y_limit_max": 2.35,
        "curriculum": True,
        "curriculum_return_targets": (0.68,),
        "curriculum_fall_targets": (0.08,),
        "curriculum_window": 4000,
        # Anti-forgetting: keep every unlocked level in the reset mix.  The
        # ladder grows to 13 levels, so the older share has to stay large
        # enough per level (20% spread over 11 levels would be <2% each).
        # 50% current + 15% previous + 35% over all older levels gives every
        # early level a few percent; each replay uses that level's own spawn.
        "replay_current": 0.50,
        "replay_previous": 0.15,
        "replay_older": 0.35,
        # Phase 1 speed curriculum (2026-11-03).  The L7 evaluation showed the
        # receiver body is ~1.1 m from the 1.6 m interception point at the
        # crossing while the racket gets within 0.18 m: it compensates with an
        # arm lunge instead of arriving early.  ``sprint`` tops out at 1.3 m/s
        # and ``run_speed`` was disabled, so the policy was never asked to
        # sustain the 1.27 m/s that L7's p90 reach requires over a 1.5 s
        # flight.  Keep the geometry unchanged for the first A/B.
        "run_speed_target": 1.3,
        "curriculum_plan": [
            {
                "name": "p1_anchor",
                "spawn_x": (-3.7, -3.0),
                "spawn_y": (-0.35, 0.35),
                "max_reach": 1.8,
                "shots": [
                    {
                        "type": "slow_high",
                        "weight": 1.0,
                        "overrides": {
                            "speed": (15.0, 17.0),
                            "elevation": (36.0, 39.0),
                            "launch_x": (4.2, 4.8),
                            "target_x": (-3.05, -2.45),
                            "y_limit": 0.45,
                            "yaw_limit_deg": 24.0,
                        },
                    }
                ],
                "gate_return": 0.68,
                "gate_fall": 0.08,
            },
            {
                "name": "p1_lateral_1",
                "spawn_x": (-3.7, -3.0),
                "spawn_y": (-0.35, 0.35),
                "max_reach": 1.8,
                "shots": [
                    {
                        "type": "slow_high",
                        "weight": 1.0,
                        "overrides": {
                            "speed": (15.0, 17.0),
                            "elevation": (36.0, 39.0),
                            "launch_x": (4.2, 4.8),
                            "target_x": (-3.3, -2.2),
                            "y_limit": 0.80,
                            "yaw_limit_deg": 26.0,
                        },
                    }
                ],
                "gate_return": 0.66,
                "gate_fall": 0.08,
            },
            {
                "name": "p1_lateral_2",
                "spawn_x": (-3.7, -3.0),
                "spawn_y": (-0.35, 0.35),
                "max_reach": 1.9,
                "shots": [
                    {
                        "type": "slow_high",
                        "weight": 1.0,
                        "overrides": {
                            "speed": (15.0, 18.0),
                            "elevation": (36.0, 39.0),
                            "launch_x": (4.2, 4.8),
                            "target_x": (-3.5, -2.2),
                            "y_limit": 1.10,
                            "yaw_limit_deg": 28.0,
                        },
                    }
                ],
                "gate_return": 0.64,
                "gate_fall": 0.08,
            },
            {
                "name": "p1_depth_1",
                "spawn_x": (-3.7, -3.0),
                "spawn_y": (-0.35, 0.35),
                "max_reach": 1.9,
                "shots": [
                    {
                        "type": "slow_high",
                        "weight": 1.0,
                        "overrides": {
                            "speed": (15.0, 18.0),
                            "elevation": (36.0, 39.0),
                            "launch_x": (4.2, 4.8),
                            "target_x": (-3.9, -2.4),
                            "y_limit": 1.30,
                            "yaw_limit_deg": 28.0,
                        },
                    }
                ],
                "gate_return": 0.62,
                "gate_fall": 0.08,
            },
            {
                "name": "p1_depth_2",
                "spawn_x": (-3.7, -3.0),
                "spawn_y": (-0.35, 0.35),
                "max_reach": 1.9,
                "shots": [
                    {
                        "type": "slow_high",
                        "weight": 1.0,
                        "overrides": {
                            "speed": (16.0, 19.0),
                            "elevation": (36.0, 39.0),
                            "launch_x": (4.2, 4.8),
                            "target_x": (-4.3, -2.6),
                            "y_limit": 1.50,
                            "yaw_limit_deg": 30.0,
                        },
                    }
                ],
                "gate_return": 0.60,
                "gate_fall": 0.08,
            },
            {
                "name": "p1_deep_1",
                "spawn_x": (-3.9, -3.2),
                "spawn_y": (-0.45, 0.45),
                "max_reach": 1.9,
                "shots": [
                    {
                        "type": "slow_high",
                        "weight": 1.0,
                        "overrides": {
                            "speed": (16.0, 19.0),
                            "elevation": (36.0, 39.0),
                            "launch_x": (4.2, 4.8),
                            "target_x": (-4.6, -3.0),
                            "y_limit": 1.60,
                            "yaw_limit_deg": 28.0,
                        },
                    }
                ],
                "gate_return": 0.58,
                "gate_fall": 0.08,
            },
            {
                "name": "p1_deep_wide",
                "spawn_x": (-4.2, -3.5),
                "spawn_y": (-0.70, 0.70),
                "max_reach": 1.95,
                "shots": [
                    {
                        "type": "slow_high",
                        "weight": 1.0,
                        "overrides": {
                            "speed": (17.0, 20.0),
                            "elevation": (36.0, 39.0),
                            "launch_x": (4.2, 4.8),
                            "target_x": (-4.8, -3.6),
                            "y_limit": 1.70,
                            "yaw_limit_deg": 28.0,
                        },
                    }
                ],
                "gate_return": 0.55,
                "gate_fall": 0.08,
            },
            {
                "name": "p1_back_1",
                "spawn_x": (-4.5, -3.8),
                "spawn_y": (-0.75, 0.75),
                "max_reach": 2.00,
                "shots": [
                    {
                        "type": "slow_high",
                        "weight": 1.0,
                        "overrides": {
                            "speed": (17.0, 20.0),
                            "elevation": (36.0, 39.0),
                            "launch_x": (4.2, 4.8),
                            "target_x": (-5.0, -3.8),
                            "y_limit": 1.80,
                            "yaw_limit_deg": 28.0,
                        },
                    }
                ],
                "gate_return": 0.54,
                "gate_fall": 0.08,
            },
            {
                "name": "p1_back_2",
                "spawn_x": (-4.8, -4.1),
                "spawn_y": (-0.80, 0.80),
                "max_reach": 2.05,
                "shots": [
                    {
                        "type": "slow_high",
                        "weight": 1.0,
                        "overrides": {
                            "speed": (18.0, 21.0),
                            "elevation": (36.0, 39.0),
                            "launch_x": (4.2, 4.8),
                            "target_x": (-5.3, -4.0),
                            "y_limit": 1.90,
                            "yaw_limit_deg": 29.0,
                        },
                    }
                ],
                "gate_return": 0.52,
                "gate_fall": 0.08,
            },
            {
                "name": "p1_back_3",
                "spawn_x": (-5.1, -4.4),
                "spawn_y": (-0.85, 0.85),
                "max_reach": 2.10,
                "shots": [
                    {
                        "type": "slow_high",
                        "weight": 1.0,
                        "overrides": {
                            "speed": (18.0, 22.0),
                            "elevation": (36.0, 39.0),
                            "launch_x": (4.2, 4.8),
                            "target_x": (-5.6, -4.2),
                            "y_limit": 2.00,
                            "yaw_limit_deg": 29.0,
                        },
                    }
                ],
                "gate_return": 0.50,
                "gate_fall": 0.08,
            },
            {
                "name": "p1_baseline",
                "spawn_x": (-5.4, -4.7),
                "spawn_y": (-0.95, 0.95),
                "max_reach": 2.15,
                "shots": [
                    {
                        "type": "slow_high",
                        "weight": 1.0,
                        "overrides": {
                            "speed": (20.0, 23.0),
                            "elevation": (36.0, 39.0),
                            "launch_x": (4.2, 4.8),
                            "target_x": (-5.9, -4.5),
                            "y_limit": 2.10,
                            "yaw_limit_deg": 30.0,
                        },
                    }
                ],
                "gate_return": 0.48,
                "gate_fall": 0.08,
            },
            {
                "name": "p1_baseline_wide",
                "spawn_x": (-5.7, -5.0),
                "spawn_y": (-1.05, 1.05),
                "max_reach": 2.20,
                "shots": [
                    {
                        "type": "slow_high",
                        "weight": 1.0,
                        "overrides": {
                            "speed": (21.0, 25.0),
                            "elevation": (36.0, 39.0),
                            "launch_x": (4.2, 4.8),
                            "target_x": (-6.2, -4.8),
                            "y_limit": 2.20,
                            "yaw_limit_deg": 30.0,
                        },
                    }
                ],
                "gate_return": 0.46,
                "gate_fall": 0.08,
            },
            {
                "name": "p1_back_wide",
                "spawn_x": (-5.9, -5.2),
                "spawn_y": (-1.15, 1.15),
                "max_reach": 2.25,
                "shots": [
                    {
                        "type": "slow_high",
                        "weight": 1.0,
                        "overrides": {
                            "speed": (22.0, 26.0),
                            "elevation": (36.0, 39.0),
                            "launch_x": (4.2, 4.8),
                            "target_x": (-6.4, -5.0),
                            "y_limit": 2.35,
                            "yaw_limit_deg": 30.0,
                        },
                    }
                ],
                "gate_return": 0.44,
                "gate_fall": 0.08,
            },
        ],
        # Exactly the hit_move reward (see the stage above), with one exception:
        # this drill is "field the ball machine's shuttle", so every positive
        # term has to be traceable to that shuttle.  ``alive`` paid ~1.3 per
        # episode (9% of the measured 13.5 mean reward) for existing, which is
        # the only reward the robot could collect without the ball, so it goes.
        # Falling is still covered by ``termination`` (-100) and the posture
        # penalties; nothing else is added, removed or retuned.
        "weights": {
            "alive": 0.0,
            "upright": -6.0,
            "height": -6.0,
            "fall": 0.0,
            "joint_limit": -1.0,
            "action_rate": -0.12,
            "ang_vel_xy": -0.05,
            "foot_slip": -0.15,
            "racket_ground": -1.0,
            "approach": 5.0,
            "hit": 3.0,
            "contact": 4.0,
            "swing": 1.0,
            "outgoing": 6.0,
            "hit_height": 4.0,
            "net_clear": 5.0,
            "lift": 2.0,
            "raise_r": 6.0,
            "intercept": 3.0,
            "racket_intercept": 4.0,
            "diag": 5.0,
            "return_net": 25.0,
            "landing": 2.0,
            "coop_depth": 0.0,
            "coop_miss": 0.0,
            "serve_fault": -15.0,
            "serve_success": 10.0,
            "double_hit": -8.0,
            "shot_fault": -8.0,
            "win_loss": 0.0,
            "track": 6.0,
            "arrival": 6.0,
            "move_dir": 3.0,
            "sprint": 0.2,
            # Dense, distance-gated speed signal (agent_run_speed).  Pays the
            # projected root speed toward the frozen interception point up to
            # ``run_speed_target``.  Unlike ``sprint`` it does not stop at
            # 1.3 m/s, and unlike a raw velocity command it is only active for
            # the receiver before contact, so it cannot reward standing.
            "run_speed": 3.0,
            "forward": 0.0,
            "feet_air": 0.25,
            "feet_slide": -0.1,
            "termination": -100.0,
        },
    },
    "hit_move_widen": {
        # Single-robot widening ladder.  The 5200 policy is kept on the task it
        # already knows (mid-court slow high feed), then the ball machine walks
        # outward in four independent directions -- lateral angle, depth,
        # pace and shot type -- and finally introduces the assignment's legal
        # serve.  Only one robot is trained per rally; the other is frozen at
        # the back line so the return can land and be judged on its own.
        #
        # Each level's gate is the fraction of openings that (a) the active
        # robot returned, (b) the shuttle landed inside the opponent court,
        # and (c) the robot stayed upright.  A serve level additionally gates
        # on serves that both crossed the net and landed in.
        "spawn_x": (-3.7, -3.0),
        "drop": (-2.4, 2.2),
        "shuttle_active": True,
        "modes": (0.0, 0.0, 1.0),
        "coop": False,
        "fall_termination": True,
        "episode": 10.0,
        "speed": (15.0, 17.0),
        "elevation": (36.0, 39.0),
        "launch_x": (4.2, 4.8),
        "target_x": (-3.05, -2.45),
        "target_x_max": (-3.05, -2.45),
        "y_limit": 0.45,
        "y_limit_max": 0.45,
        "single_side": True,
        "freeze_passive": True,
        "legal_return_gate": True,
        "passive_x": 7.60,
        "serve_spawn_x": (3.00, 3.70),
        "serve_spawn_y": (-0.39, 0.39),
        "run_speed_target": 0.9,
        "curriculum": True,
        "curriculum_window": 30000,
        "curriculum_return_targets": (0.70,),
        "curriculum_fall_targets": (0.12,),
        "curriculum_plan": [
            {
                # Re-anchor: exactly the distribution model_5200 was evaluated
                # on (level 0 of the v2 plan).  Do not start wider.
                "name": "widen_anchor",
                "shots": [
                    {
                        "type": "slow_high",
                        "weight": 1.0,
                        "overrides": {
                            "speed": (15.0, 17.0),
                            "elevation": (36.0, 39.0),
                            "launch_x": (4.2, 4.8),
                            "target_x": (-3.05, -2.45),
                            "y_limit": 0.45,
                        },
                    }
                ],
                "gate_return": 0.78,
                "gate_fall": 0.08,
                "gate_serve": 0.0,
                "run_speed_target": 0.9,
            },
            {
                # Lateral widening: same pace and depth, twice the sidestep.
                "name": "widen_lateral",
                "shots": [
                    {
                        "type": "slow_high",
                        "weight": 1.0,
                        "overrides": {
                            "speed": (15.0, 17.0),
                            "elevation": (35.0, 40.0),
                            "launch_x": (4.2, 4.8),
                            "target_x": (-3.2, -2.2),
                            "y_limit": 0.9,
                            "yaw_limit_deg": 25.0,
                        },
                    }
                ],
                "gate_return": 0.78,
                "gate_fall": 0.08,
                "run_speed_target": 1.0,
            },
            {
                # Front depth: soft drops force a forward step.
                "name": "widen_front",
                "shots": [
                    {
                        "type": "slow_high",
                        "weight": 0.70,
                        "overrides": {
                            "speed": (15.0, 17.0),
                            "elevation": (35.0, 40.0),
                            "launch_x": (4.2, 4.8),
                            "target_x": (-3.3, -2.2),
                            "y_limit": 1.1,
                            "yaw_limit_deg": 25.0,
                        },
                    },
                    {
                        "type": "drop",
                        "weight": 0.30,
                        "overrides": {"y_limit": 1.1, "yaw_limit_deg": 25.0},
                    },
                ],
                "gate_return": 0.76,
                "gate_fall": 0.09,
                "run_speed_target": 1.1,
            },
            {
                # Back depth, but inside the reachable gait envelope.  The v2
                # deep_clear (36-48 m/s, -6.4..-5.2 m) needed 1.1-1.7 m/s and
                # produced 89-96% falls at 5200.  This one asks for 1.05-2.05 m
                # of backpedalling over a longer flight instead.
                "name": "widen_back",
                "shots": [
                    {
                        "type": "slow_high",
                        "weight": 0.40,
                        "overrides": {
                            "speed": (15.0, 17.0),
                            "elevation": (35.0, 40.0),
                            "launch_x": (4.2, 4.8),
                            "target_x": (-3.4, -2.2),
                            "y_limit": 1.2,
                            "yaw_limit_deg": 30.0,
                        },
                    },
                    {
                        "type": "drop",
                        "weight": 0.30,
                        "overrides": {"y_limit": 1.2, "yaw_limit_deg": 30.0},
                    },
                    {
                        "type": "deep_clear",
                        "weight": 0.30,
                        "overrides": {
                            "speed": (28.0, 36.0),
                            "elevation": (32.0, 42.0),
                            "launch_x": (4.8, 5.6),
                            "target_x": (-5.4, -4.6),
                            "y_limit": 1.2,
                            "yaw_limit_deg": 30.0,
                            "min_cross_to_land": 0.55,
                            "max_cross_to_land": 2.6,
                        },
                    },
                ],
                "gate_return": 0.75,
                "gate_fall": 0.10,
                "run_speed_target": 1.2,
            },
            {
                # Full singles width plus the net shot.
                "name": "widen_width",
                "shots": [
                    {
                        "type": "slow_high",
                        "weight": 0.40,
                        "overrides": {
                            "speed": (15.0, 17.0),
                            "elevation": (35.0, 40.0),
                            "launch_x": (4.2, 4.8),
                            "target_x": (-3.4, -2.2),
                            "y_limit": 2.0,
                            "yaw_limit_deg": 30.0,
                        },
                    },
                    {
                        "type": "drop",
                        "weight": 0.25,
                        "overrides": {"y_limit": 2.0, "yaw_limit_deg": 30.0},
                    },
                    {
                        "type": "deep_clear",
                        "weight": 0.25,
                        "overrides": {
                            "speed": (28.0, 36.0),
                            "elevation": (32.0, 42.0),
                            "launch_x": (4.8, 5.6),
                            "target_x": (-5.4, -4.6),
                            "y_limit": 2.0,
                            "yaw_limit_deg": 30.0,
                            "min_cross_to_land": 0.55,
                            "max_cross_to_land": 2.6,
                        },
                    },
                    {
                        # Keep the hardest front-court shot rare: its
                        # interception point is ~2.7-3.0 m from the stance
                        # (1.98-2.23 m/s over the 1.3 s flight).  At 5% it
                        # trains the skill without deciding the promotion gate.
                        "type": "net",
                        "weight": 0.05,
                        "overrides": {"y_limit": 2.0, "yaw_limit_deg": 30.0},
                    },
                ],
                "gate_return": 0.74,
                "gate_fall": 0.10,
                "run_speed_target": 1.3,
            },
            {
                # Pace up: the same windows with a faster shuttle and the
                # machine farther back, so the reaction time tightens.
                "name": "widen_pace",
                "shots": [
                    {
                        "type": "slow_high",
                        "weight": 0.40,
                        "overrides": {
                            "speed": (18.0, 22.0),
                            "elevation": (35.0, 42.0),
                            "launch_x": (4.6, 5.4),
                            "target_x": (-3.4, -2.2),
                            "y_limit": 2.2,
                            "yaw_limit_deg": 30.0,
                        },
                    },
                    {
                        "type": "drop",
                        "weight": 0.25,
                        "overrides": {"y_limit": 2.2, "yaw_limit_deg": 30.0},
                    },
                    {
                        "type": "deep_clear",
                        "weight": 0.25,
                        "overrides": {
                            "speed": (30.0, 38.0),
                            "elevation": (32.0, 42.0),
                            "launch_x": (5.0, 5.8),
                            "target_x": (-5.6, -4.6),
                            "y_limit": 2.2,
                            "yaw_limit_deg": 30.0,
                            "min_cross_to_land": 0.55,
                            "max_cross_to_land": 2.6,
                        },
                    },
                    {
                        "type": "net",
                        "weight": 0.05,
                        "overrides": {"y_limit": 2.2, "yaw_limit_deg": 30.0},
                    },
                ],
                "gate_return": 0.72,
                "gate_fall": 0.11,
                "run_speed_target": 1.4,
            },
            {
                # Flat drive: low net clearance and a short reaction window.
                "name": "widen_drive",
                "shots": [
                    {
                        "type": "slow_high",
                        "weight": 0.30,
                        "overrides": {
                            "speed": (18.0, 22.0),
                            "elevation": (35.0, 42.0),
                            "launch_x": (4.6, 5.4),
                            "target_x": (-3.4, -2.2),
                            "y_limit": 2.2,
                            "yaw_limit_deg": 30.0,
                        },
                    },
                    {
                        "type": "drop",
                        "weight": 0.20,
                        "overrides": {"y_limit": 2.2, "yaw_limit_deg": 30.0},
                    },
                    {
                        "type": "deep_clear",
                        "weight": 0.20,
                        "overrides": {
                            "speed": (30.0, 38.0),
                            "elevation": (32.0, 42.0),
                            "launch_x": (5.0, 5.8),
                            "target_x": (-5.6, -4.6),
                            "y_limit": 2.2,
                            "yaw_limit_deg": 30.0,
                            "min_cross_to_land": 0.55,
                            "max_cross_to_land": 2.6,
                        },
                    },
                    {
                        "type": "net",
                        "weight": 0.05,
                        "overrides": {"y_limit": 2.2, "yaw_limit_deg": 30.0},
                    },
                    {
                        # Fast flat drive aimed at the receiver's body.  The
                        # catalog drive aims at -3.8..-2.1 m, where the 1.6 m
                        # interception point is 2.4-3.1 m away and arrives in
                        # 0.45 s (6 m/s of footwork).  Aiming near the stance
                        # keeps the reaction window (0.6-0.7 s) but makes the
                        # reach 1.0-1.5 m, inside the 1.5 m/s target.
                        "type": "drive",
                        "weight": 0.20,
                        "overrides": {
                            "speed": (18.0, 24.0),
                            "elevation": (8.0, 16.0),
                            "launch_x": (4.6, 5.6),
                            "target_x": (-4.2, -3.4),
                            "y_limit": 1.6,
                            "yaw_limit_deg": 30.0,
                            "min_cross_to_land": 0.5,
                            "max_cross_to_land": 1.1,
                            "min_arrival_speed": 5.5,
                        },
                    },
                ],
                "gate_return": 0.70,
                "gate_fall": 0.12,
                "run_speed_target": 1.5,
            },
            {
                # Steep descending smash.
                "name": "widen_smash",
                "shots": [
                    {
                        "type": "slow_high",
                        "weight": 0.25,
                        "overrides": {
                            "speed": (18.0, 22.0),
                            "elevation": (35.0, 42.0),
                            "launch_x": (4.6, 5.4),
                            "target_x": (-3.4, -2.2),
                            "y_limit": 2.2,
                            "yaw_limit_deg": 30.0,
                        },
                    },
                    {
                        "type": "drop",
                        "weight": 0.20,
                        "overrides": {"y_limit": 2.2, "yaw_limit_deg": 30.0},
                    },
                    {
                        "type": "deep_clear",
                        "weight": 0.20,
                        "overrides": {
                            "speed": (30.0, 38.0),
                            "elevation": (32.0, 42.0),
                            "launch_x": (5.0, 5.8),
                            "target_x": (-5.6, -4.6),
                            "y_limit": 2.2,
                            "yaw_limit_deg": 30.0,
                            "min_cross_to_land": 0.55,
                            "max_cross_to_land": 2.6,
                        },
                    },
                    {
                        "type": "net",
                        "weight": 0.05,
                        "overrides": {"y_limit": 2.2, "yaw_limit_deg": 30.0},
                    },
                    {
                        # Same body drive as the introduction level; keeps the
                        # fast-reaction shot in every later mixed batch.
                        "type": "drive",
                        "weight": 0.15,
                        "overrides": {
                            "speed": (18.0, 24.0),
                            "elevation": (8.0, 16.0),
                            "launch_x": (4.6, 5.6),
                            "target_x": (-4.2, -3.4),
                            "y_limit": 1.6,
                            "yaw_limit_deg": 30.0,
                            "min_cross_to_land": 0.5,
                            "max_cross_to_land": 1.1,
                            "min_arrival_speed": 5.5,
                        },
                    },
                    {
                        # Fast *flat* smash.  The catalog smash is steep (-14
                        # to -4 deg) and its 1.6 m interception point sits
                        # 1.2 m in front of the stance but arrives in 0.35 s
                        # (2.7-4.9 m/s of footwork).  A flat trajectory keeps
                        # the speed and the short reaction window while the
                        # interception point falls back near the stance
                        # (reach 0.5-1.0 m), which is trainable at 1.6 m/s.
                        "type": "smash",
                        "weight": 0.10,
                        "overrides": {
                            "speed": (16.0, 22.0),
                            "elevation": (0.0, 8.0),
                            "launch_x": (2.5, 3.2),
                            "launch_z": (2.8, 3.2),
                            "target_x": (-4.8, -3.9),
                            "y_limit": 1.2,
                            "yaw_limit_deg": 30.0,
                            "min_cross_to_land": 0.3,
                            "max_cross_to_land": 0.9,
                            "min_arrival_speed": 5.8,
                        },
                    },
                ],
                "gate_return": 0.68,
                "gate_fall": 0.12,
                "run_speed_target": 1.6,
            },
            {
                # Serve enters as a rare event (10%) while the feed mix is
                # rehearsed.  The drop is placed 0.67 m in front of the server
                # and only 1.6 m high, so the ready racket can reach it; the
                # rule height (<= 1.15 m) and the net are still enforced.
                "name": "serve_intro",
                "shots": [
                    {
                        "type": "slow_high",
                        "weight": 0.25,
                        "overrides": {
                            "speed": (18.0, 22.0),
                            "elevation": (35.0, 42.0),
                            "launch_x": (4.6, 5.4),
                            "target_x": (-3.4, -2.2),
                            "y_limit": 2.2,
                            "yaw_limit_deg": 30.0,
                        },
                    },
                    {
                        "type": "drop",
                        "weight": 0.20,
                        "overrides": {"y_limit": 2.2, "yaw_limit_deg": 30.0},
                    },
                    {
                        "type": "deep_clear",
                        "weight": 0.20,
                        "overrides": {
                            "speed": (30.0, 38.0),
                            "elevation": (32.0, 42.0),
                            "launch_x": (5.0, 5.8),
                            "target_x": (-5.6, -4.6),
                            "y_limit": 2.2,
                            "yaw_limit_deg": 30.0,
                            "min_cross_to_land": 0.55,
                            "max_cross_to_land": 2.6,
                        },
                    },
                    {
                        "type": "net",
                        "weight": 0.05,
                        "overrides": {"y_limit": 2.2, "yaw_limit_deg": 30.0},
                    },
                    {
                        # Same body drive as the introduction level; keeps the
                        # fast-reaction shot in every later mixed batch.
                        "type": "drive",
                        "weight": 0.15,
                        "overrides": {
                            "speed": (18.0, 24.0),
                            "elevation": (8.0, 16.0),
                            "launch_x": (4.6, 5.6),
                            "target_x": (-4.2, -3.4),
                            "y_limit": 1.6,
                            "yaw_limit_deg": 30.0,
                            "min_cross_to_land": 0.5,
                            "max_cross_to_land": 1.1,
                            "min_arrival_speed": 5.5,
                        },
                    },
                    {
                        # Fast *flat* smash.  The catalog smash is steep (-14
                        # to -4 deg) and its 1.6 m interception point sits
                        # 1.2 m in front of the stance but arrives in 0.35 s
                        # (2.7-4.9 m/s of footwork).  A flat trajectory keeps
                        # the speed and the short reaction window while the
                        # interception point falls back near the stance
                        # (reach 0.5-1.0 m), which is trainable at 1.6 m/s.
                        "type": "smash",
                        "weight": 0.10,
                        "overrides": {
                            "speed": (16.0, 22.0),
                            "elevation": (0.0, 8.0),
                            "launch_x": (2.5, 3.2),
                            "launch_z": (2.8, 3.2),
                            "target_x": (-4.8, -3.9),
                            "y_limit": 1.2,
                            "yaw_limit_deg": 30.0,
                            "min_cross_to_land": 0.3,
                            "max_cross_to_land": 0.9,
                            "min_arrival_speed": 5.8,
                        },
                    },
                ],
                "serve_weight": 0.10,
                "serve_offset_x": 0.80,
                "serve_offset_y": -0.25,
                "serve_drop_z": 1.60,
                "gate_return": 0.68,
                "gate_fall": 0.12,
                "gate_serve": 0.25,
                "run_speed_target": 1.6,
            },
            {
                # Lateral serve: the drop moves off the ready racket, so the
                # server must sidestep before the legal-height contact.
                "name": "serve_lateral",
                "shots": [
                    {
                        "type": "slow_high",
                        "weight": 0.25,
                        "overrides": {
                            "speed": (18.0, 22.0),
                            "elevation": (35.0, 42.0),
                            "launch_x": (4.6, 5.4),
                            "target_x": (-3.4, -2.2),
                            "y_limit": 2.2,
                            "yaw_limit_deg": 30.0,
                        },
                    },
                    {
                        "type": "drop",
                        "weight": 0.20,
                        "overrides": {"y_limit": 2.2, "yaw_limit_deg": 30.0},
                    },
                    {
                        "type": "deep_clear",
                        "weight": 0.20,
                        "overrides": {
                            "speed": (30.0, 38.0),
                            "elevation": (32.0, 42.0),
                            "launch_x": (5.0, 5.8),
                            "target_x": (-5.6, -4.6),
                            "y_limit": 2.2,
                            "yaw_limit_deg": 30.0,
                            "min_cross_to_land": 0.55,
                            "max_cross_to_land": 2.6,
                        },
                    },
                    {
                        "type": "net",
                        "weight": 0.05,
                        "overrides": {"y_limit": 2.2, "yaw_limit_deg": 30.0},
                    },
                    {
                        # Same body drive as the introduction level; keeps the
                        # fast-reaction shot in every later mixed batch.
                        "type": "drive",
                        "weight": 0.15,
                        "overrides": {
                            "speed": (18.0, 24.0),
                            "elevation": (8.0, 16.0),
                            "launch_x": (4.6, 5.6),
                            "target_x": (-4.2, -3.4),
                            "y_limit": 1.6,
                            "yaw_limit_deg": 30.0,
                            "min_cross_to_land": 0.5,
                            "max_cross_to_land": 1.1,
                            "min_arrival_speed": 5.5,
                        },
                    },
                    {
                        # Fast *flat* smash.  The catalog smash is steep (-14
                        # to -4 deg) and its 1.6 m interception point sits
                        # 1.2 m in front of the stance but arrives in 0.35 s
                        # (2.7-4.9 m/s of footwork).  A flat trajectory keeps
                        # the speed and the short reaction window while the
                        # interception point falls back near the stance
                        # (reach 0.5-1.0 m), which is trainable at 1.6 m/s.
                        "type": "smash",
                        "weight": 0.10,
                        "overrides": {
                            "speed": (16.0, 22.0),
                            "elevation": (0.0, 8.0),
                            "launch_x": (2.5, 3.2),
                            "launch_z": (2.8, 3.2),
                            "target_x": (-4.8, -3.9),
                            "y_limit": 1.2,
                            "yaw_limit_deg": 30.0,
                            "min_cross_to_land": 0.3,
                            "max_cross_to_land": 0.9,
                            "min_arrival_speed": 5.8,
                        },
                    },
                ],
                "serve_weight": 0.20,
                "serve_offset_x": 0.80,
                "serve_offset_y": 0.22,
                "serve_drop_z": 1.80,
                "gate_return": 0.66,
                "gate_fall": 0.13,
                "gate_serve": 0.40,
                "run_speed_target": 1.6,
            },
            {
                # Fixed evaluation drop: the ball no longer follows the
                # server; it is placed at the match position (-5.9, 0) and
                # the server spawns on the back line.  This is the exact
                # geometry of the play harness.
                "name": "serve_fixed",
                "shots": [
                    {
                        "type": "slow_high",
                        "weight": 0.25,
                        "overrides": {
                            "speed": (18.0, 22.0),
                            "elevation": (35.0, 42.0),
                            "launch_x": (4.6, 5.4),
                            "target_x": (-3.4, -2.2),
                            "y_limit": 2.2,
                            "yaw_limit_deg": 30.0,
                        },
                    },
                    {
                        "type": "drop",
                        "weight": 0.20,
                        "overrides": {"y_limit": 2.2, "yaw_limit_deg": 30.0},
                    },
                    {
                        "type": "deep_clear",
                        "weight": 0.20,
                        "overrides": {
                            "speed": (30.0, 38.0),
                            "elevation": (32.0, 42.0),
                            "launch_x": (5.0, 5.8),
                            "target_x": (-5.6, -4.6),
                            "y_limit": 2.2,
                            "yaw_limit_deg": 30.0,
                            "min_cross_to_land": 0.55,
                            "max_cross_to_land": 2.6,
                        },
                    },
                    {
                        "type": "net",
                        "weight": 0.05,
                        "overrides": {"y_limit": 2.2, "yaw_limit_deg": 30.0},
                    },
                    {
                        # Same body drive as the introduction level; keeps the
                        # fast-reaction shot in every later mixed batch.
                        "type": "drive",
                        "weight": 0.15,
                        "overrides": {
                            "speed": (18.0, 24.0),
                            "elevation": (8.0, 16.0),
                            "launch_x": (4.6, 5.6),
                            "target_x": (-4.2, -3.4),
                            "y_limit": 1.6,
                            "yaw_limit_deg": 30.0,
                            "min_cross_to_land": 0.5,
                            "max_cross_to_land": 1.1,
                            "min_arrival_speed": 5.5,
                        },
                    },
                    {
                        # Fast *flat* smash.  The catalog smash is steep (-14
                        # to -4 deg) and its 1.6 m interception point sits
                        # 1.2 m in front of the stance but arrives in 0.35 s
                        # (2.7-4.9 m/s of footwork).  A flat trajectory keeps
                        # the speed and the short reaction window while the
                        # interception point falls back near the stance
                        # (reach 0.5-1.0 m), which is trainable at 1.6 m/s.
                        "type": "smash",
                        "weight": 0.10,
                        "overrides": {
                            "speed": (16.0, 22.0),
                            "elevation": (0.0, 8.0),
                            "launch_x": (2.5, 3.2),
                            "launch_z": (2.8, 3.2),
                            "target_x": (-4.8, -3.9),
                            "y_limit": 1.2,
                            "yaw_limit_deg": 30.0,
                            "min_cross_to_land": 0.3,
                            "max_cross_to_land": 0.9,
                            "min_arrival_speed": 5.8,
                        },
                    },
                ],
                "serve_weight": 0.35,
                "serve_absolute": True,
                "serve_drop_x": -2.55,
                "serve_drop_z": 2.20,
                "gate_return": 0.64,
                "gate_fall": 0.14,
                "gate_serve": 0.50,
                "run_speed_target": 1.6,
            },
            {
                # Serve half of the batch.
                "name": "serve_half",
                "shots": [
                    {
                        "type": "slow_high",
                        "weight": 0.25,
                        "overrides": {
                            "speed": (18.0, 22.0),
                            "elevation": (35.0, 42.0),
                            "launch_x": (4.6, 5.4),
                            "target_x": (-3.4, -2.2),
                            "y_limit": 2.2,
                            "yaw_limit_deg": 30.0,
                        },
                    },
                    {
                        "type": "drop",
                        "weight": 0.20,
                        "overrides": {"y_limit": 2.2, "yaw_limit_deg": 30.0},
                    },
                    {
                        "type": "deep_clear",
                        "weight": 0.20,
                        "overrides": {
                            "speed": (30.0, 38.0),
                            "elevation": (32.0, 42.0),
                            "launch_x": (5.0, 5.8),
                            "target_x": (-5.6, -4.6),
                            "y_limit": 2.2,
                            "yaw_limit_deg": 30.0,
                            "min_cross_to_land": 0.55,
                            "max_cross_to_land": 2.6,
                        },
                    },
                    {
                        "type": "net",
                        "weight": 0.05,
                        "overrides": {"y_limit": 2.2, "yaw_limit_deg": 30.0},
                    },
                    {
                        # Same body drive as the introduction level; keeps the
                        # fast-reaction shot in every later mixed batch.
                        "type": "drive",
                        "weight": 0.15,
                        "overrides": {
                            "speed": (18.0, 24.0),
                            "elevation": (8.0, 16.0),
                            "launch_x": (4.6, 5.6),
                            "target_x": (-4.2, -3.4),
                            "y_limit": 1.6,
                            "yaw_limit_deg": 30.0,
                            "min_cross_to_land": 0.5,
                            "max_cross_to_land": 1.1,
                            "min_arrival_speed": 5.5,
                        },
                    },
                    {
                        # Fast *flat* smash.  The catalog smash is steep (-14
                        # to -4 deg) and its 1.6 m interception point sits
                        # 1.2 m in front of the stance but arrives in 0.35 s
                        # (2.7-4.9 m/s of footwork).  A flat trajectory keeps
                        # the speed and the short reaction window while the
                        # interception point falls back near the stance
                        # (reach 0.5-1.0 m), which is trainable at 1.6 m/s.
                        "type": "smash",
                        "weight": 0.10,
                        "overrides": {
                            "speed": (16.0, 22.0),
                            "elevation": (0.0, 8.0),
                            "launch_x": (2.5, 3.2),
                            "launch_z": (2.8, 3.2),
                            "target_x": (-4.8, -3.9),
                            "y_limit": 1.2,
                            "yaw_limit_deg": 30.0,
                            "min_cross_to_land": 0.3,
                            "max_cross_to_land": 0.9,
                            "min_arrival_speed": 5.8,
                        },
                    },
                ],
                "serve_weight": 0.50,
                "serve_absolute": True,
                "serve_drop_x": -2.55,
                "serve_drop_z": 2.20,
                "gate_return": 0.62,
                "gate_fall": 0.14,
                "gate_serve": 0.60,
                "run_speed_target": 1.7,
            },
            {
                # Pure assignment serve.
                "name": "standard_serve",
                "serve": True,
                "serve_weight": 1.0,
                "serve_absolute": True,
                "serve_drop_x": -2.55,
                "serve_drop_z": 2.20,
                "shots": [],
                "gate_return": 0.0,
                "gate_fall": 0.15,
                "gate_serve": 0.70,
                "run_speed_target": 1.7,
            },
        ],
        "weights": {
            "alive": 0.5,
            "upright": -5.0,
            "height": -5.0,
            "fall": 0.0,
            "joint_limit": -1.0,
            "action_rate": -0.10,
            "ang_vel_xy": -0.05,
            "foot_slip": -0.15,
            "racket_ground": -1.0,
            "approach": 4.0,
            "hit": 3.0,
            "contact": 4.0,
            "swing": 1.0,
            "outgoing": 6.0,
            "hit_height": 4.0,
            "net_clear": 5.0,
            "lift": 2.0,
            "raise_r": 6.0,
            "intercept": 2.0,
            "racket_intercept": 3.0,
            "diag": 5.0,
            "return_net": 15.0,
            "legal_return": 20.0,
            "wide_return": 6.0,
            "landing": 2.0,
            "coop_depth": 0.0,
            "coop_miss": 0.0,
            "serve_move": 10.0,
            "serve_swing": 10.0,
            "serve_face": 12.0,
            "serve_fault": -15.0,
            "serve_success": 15.0,
            "serve_legal": 25.0,
            "serve_height": -60.0,
            "double_hit": -8.0,
            "shot_fault": -10.0,
            "win_loss": 0.0,
            "track": 5.0,
            "arrival": 6.0,
            "move_dir": 2.0,
            "sprint": 0.2,
            "run_speed": 3.0,
            "forward": 0.0,
            "feet_air": 0.25,
            "feet_slide": -0.1,
            "termination": -100.0,
        },
    },
    "match": {
        # Adversarial self-play.  The ball machine is used *only* to open the
        # rally -- every subsequent shot is one robot hitting at the other, and
        # the rally is scored by the rules (landing / out / net / double hit).
        #
        # Why not the single-robot widen ladder: that drill froze the idle robot
        # behind its back line at x = +7.6 m.  ``opponent_pos_court`` is part of
        # the 124-dim actor observation (dims 13-15, running mean +2.10, std
        # 1.04), so parking the opponent 4.25 m outside its training range put
        # the *active* robot 4 sigma out of distribution and the 5200 policy
        # collapsed from 73% valid returns (its own hit_move stage) to 4-6%
        # (2026-11-02 widen evals).  Both robots have to be live and in
        # distribution for the shared policy to stay valid.
        #
        # Reward is outcome-led.  ``return_net`` was 25 per crossing with
        # ``win_loss`` at 0, which produced the measured cooperative equilibrium
        # (55% of rallies ran to the 10 s timeout, landings ~0, both sides at
        # 84% returns): every shot was paid the same whether or not it hurt the
        # opponent.  Here winning the rally is the single largest term, the
        # per-crossing payment is cut to a keep-alive, and ``pressure`` pays for
        # hitting away from where the opponent actually stands.
        #
        # ``rally_targets`` re-aims the frozen landing/interception point after
        # every hit, so track/move_dir/sprint/run_speed/intercept describe the
        # shot the player is really receiving instead of the opening feed.
        "spawn_x": (-3.7, -3.0),
        "spawn_y": (-0.35, 0.35),
        "drop": (-2.4, 2.2),
        "shuttle_active": True,
        "modes": (0.0, 0.0, 1.0),
        "coop": False,
        "fall_termination": True,
        "episode": 15.0,
        "speed": (15.0, 17.0),
        "elevation": (36.0, 39.0),
        "launch_x": (4.2, 4.8),
        "target_x": (-3.05, -2.45),
        "target_x_max": (-3.05, -2.45),
        "y_limit": 0.45,
        "y_limit_max": 0.45,
        "single_side": False,
        "freeze_passive": False,
        "rally_targets": True,
        "legal_return_gate": False,
        "run_speed_target": 0.9,
        # Anti-farm: after six hits in one rally the per-hit shaping is off, so
        # a net-to-net tap exchange cannot out-earn actually winning the rally.
        "process_reward_cap": 6,
        "curriculum": True,
        "curriculum_window": 30000,
        "curriculum_return_targets": (0.60,),
        "curriculum_fall_targets": (0.12,),
        # Each level widens the spawn box and the opening feed together.  The
        # feed box is kept inside the reach envelope of that level's spawn
        # (required speed <= run_speed_target), which is what the v2 deep_clear
        # violated: 36-48 m/s to -6.4..-5.2 from a -3.35 stance needed
        # 1.1-1.7 m/s against a 1.2 m/s gait and produced 89-96% falls.
        # Each level widens the spawn box and the opening feed *together*: the
        # feed box tracks the spawn so the required ground speed stays near
        # 1.0-1.3 m/s while the covered court area grows from 0.7 x 0.7 m to
        # 3.0 x 4.4 m.  Deep clears get more weight as the stance moves back
        # (they land near a back-court stance, so they stay cheap to reach),
        # which is also how a real rally distributes.
        #
        # Only shot archetypes inside the measured gait envelope are used.  The
        # offline check (tools/validate_match_plan.py) puts the catalog drive at
        # 2.8-4.9 m/s, the net shot at 2.4-3.0 m/s and the smash at 2.9-4.4 m/s
        # of required footwork from these spawns -- all unreachable at a 1.2-1.7
        # m/s gait.  Feeding them would spend a quarter of the batch on falls,
        # exactly the v2 level-3 failure (deep_clear 89-96% fall for 100+
        # iterations).  They come back once run_speed_target is actually met.
        "curriculum_plan": [
            {
                # Re-anchor on exactly the distribution model_5200 was trained
                # and evaluated on (v2 level 0: 78% contact / 78% valid return /
                # 1.2% fall).  The only change is that the two robots now play
                # against each other and the reward asks them to win.
                "name": "match_anchor",
                "spawn_x": (-3.7, -3.0),
                "spawn_y": (-0.35, 0.35),
                "shots": [
                    {
                        "type": "slow_high",
                        "weight": 1.0,
                        "overrides": {
                            "speed": (15.0, 17.0),
                            "elevation": (36.0, 39.0),
                            "launch_x": (4.2, 4.8),
                            "target_x": (-3.05, -2.45),
                            "y_limit": 0.45,
                        },
                    }
                ],
                "gate_return": 0.60,
                "gate_fall": 0.12,
                "gate_hits": 4.0,
                "run_speed_target": 0.9,
            },
            {
                # Lateral widening first: it is the cheap axis, and no change in
                # depth means no change in the timing the policy already has.
                "name": "match_lateral",
                "spawn_x": (-3.9, -3.0),
                "spawn_y": (-0.80, 0.80),
                "shots": [
                    {
                        "type": "slow_high",
                        "weight": 1.0,
                        "overrides": {
                            "speed": (15.0, 18.0),
                            "elevation": (35.0, 40.0),
                            "launch_x": (4.2, 4.9),
                            "target_x": (-3.0, -2.3),
                            "y_limit": 0.95,
                            "yaw_limit_deg": 25.0,
                        },
                    }
                ],
                "gate_return": 0.58,
                "gate_fall": 0.12,
                "gate_hits": 4.5,
                "run_speed_target": 1.05,
            },
            {
                # Forward depth: the drop pulls the receiver in.  The catalog
                # drop (-2.1..-0.9) is 2.5 m from a -3.5 stance in 1.3 s, so the
                # window is moved deeper and sped up to keep it inside the gait.
                "name": "match_front",
                "spawn_x": (-4.0, -3.0),
                "spawn_y": (-1.00, 1.00),
                "shots": [
                    {
                        "type": "slow_high",
                        "weight": 0.65,
                        "overrides": {
                            "speed": (15.0, 18.0),
                            "elevation": (35.0, 40.0),
                            "launch_x": (4.2, 4.9),
                            "target_x": (-3.1, -2.3),
                            "y_limit": 1.10,
                            "yaw_limit_deg": 26.0,
                        },
                    },
                    {
                        "type": "drop",
                        "weight": 0.35,
                        "overrides": {
                            "speed": (12.0, 17.0),
                            "elevation": (34.0, 48.0),
                            "launch_x": (4.4, 5.6),
                            "target_x": (-3.2, -2.0),
                            "y_limit": 1.10,
                            "yaw_limit_deg": 26.0,
                            "min_cross_to_land": 0.45,
                            "max_cross_to_land": 2.6,
                        },
                    },
                ],
                "gate_return": 0.55,
                "gate_fall": 0.13,
                "gate_hits": 4.5,
                "run_speed_target": 1.25,
            },
            {
                # Backward depth.  The deep clear is the corrected version of the
                # v2 level-3 shot: 28-36 m/s to -5.0..-4.2 with a 1.73 s flight,
                # i.e. 0.3-1.0 m of backpedalling instead of 1.55-2.6 m.
                "name": "match_back",
                "spawn_x": (-4.6, -3.1),
                "spawn_y": (-1.30, 1.30),
                "shots": [
                    {
                        "type": "slow_high",
                        "weight": 0.50,
                        "overrides": {
                            "speed": (15.0, 18.0),
                            "elevation": (35.0, 40.0),
                            "launch_x": (4.2, 4.9),
                            "target_x": (-3.1, -2.3),
                            "y_limit": 1.30,
                            "yaw_limit_deg": 28.0,
                        },
                    },
                    {
                        "type": "drop",
                        "weight": 0.10,
                        "overrides": {
                            "speed": (12.0, 17.0),
                            "elevation": (34.0, 48.0),
                            "launch_x": (4.4, 5.6),
                            "target_x": (-3.2, -2.0),
                            "y_limit": 1.30,
                            "yaw_limit_deg": 28.0,
                            "min_cross_to_land": 0.45,
                            "max_cross_to_land": 2.6,
                        },
                    },
                    {
                        "type": "deep_clear",
                        "weight": 0.40,
                        "overrides": {
                            "speed": (28.0, 36.0),
                            "elevation": (32.0, 42.0),
                            "launch_x": (4.8, 5.6),
                            "target_x": (-5.0, -4.2),
                            "y_limit": 1.30,
                            "yaw_limit_deg": 28.0,
                            "min_cross_to_land": 0.55,
                            "max_cross_to_land": 2.6,
                        },
                    },
                ],
                "gate_return": 0.52,
                "gate_fall": 0.13,
                "gate_hits": 5.0,
                "run_speed_target": 1.35,
            },
            {
                # Most of the singles width, and the stance starts to sit back.
                "name": "match_width",
                "spawn_x": (-5.2, -3.2),
                "spawn_y": (-1.60, 1.60),
                "shots": [
                    {
                        "type": "slow_high",
                        "weight": 0.65,
                        "overrides": {
                            "speed": (16.0, 20.0),
                            "elevation": (33.0, 41.0),
                            "launch_x": (4.4, 5.2),
                            "target_x": (-4.0, -2.8),
                            "y_limit": 1.60,
                            "yaw_limit_deg": 30.0,
                        },
                    },
                    {
                        "type": "drop",
                        "weight": 0.0,
                        "overrides": {
                            "speed": (12.0, 17.0),
                            "elevation": (34.0, 48.0),
                            "launch_x": (4.4, 5.6),
                            "target_x": (-3.2, -2.0),
                            "y_limit": 1.60,
                            "yaw_limit_deg": 30.0,
                            "min_cross_to_land": 0.45,
                            "max_cross_to_land": 2.6,
                        },
                    },
                    {
                        "type": "deep_clear",
                        "weight": 0.35,
                        "overrides": {
                            "speed": (30.0, 38.0),
                            "elevation": (32.0, 42.0),
                            "launch_x": (4.8, 5.6),
                            "target_x": (-5.4, -4.4),
                            "y_limit": 1.60,
                            "yaw_limit_deg": 30.0,
                            "min_cross_to_land": 0.55,
                            "max_cross_to_land": 2.6,
                        },
                    },
                ],
                "gate_return": 0.50,
                "gate_fall": 0.14,
                "gate_hits": 5.0,
                "run_speed_target": 1.45,
            },
            {
                # Back-court stance: the deep clear is now the cheap shot and the
                # mid-court clear is the one that asks for a run.
                "name": "match_deep",
                "spawn_x": (-5.8, -3.3),
                "spawn_y": (-1.90, 1.90),
                "shots": [
                    {
                        "type": "slow_high",
                        "weight": 0.55,
                        "overrides": {
                            "speed": (17.0, 22.0),
                            "elevation": (32.0, 40.0),
                            "launch_x": (4.6, 5.4),
                            "target_x": (-4.6, -3.2),
                            "y_limit": 1.90,
                            "yaw_limit_deg": 30.0,
                        },
                    },
                    {
                        "type": "drop",
                        "weight": 0.0,
                        "overrides": {
                            "speed": (12.0, 17.0),
                            "elevation": (34.0, 48.0),
                            "launch_x": (4.4, 5.6),
                            "target_x": (-3.2, -2.0),
                            "y_limit": 1.90,
                            "yaw_limit_deg": 30.0,
                            "min_cross_to_land": 0.45,
                            "max_cross_to_land": 2.6,
                        },
                    },
                    {
                        "type": "deep_clear",
                        "weight": 0.45,
                        "overrides": {
                            "speed": (32.0, 42.0),
                            "elevation": (31.0, 41.0),
                            "launch_x": (5.0, 5.8),
                            "target_x": (-6.0, -5.0),
                            "y_limit": 1.90,
                            "yaw_limit_deg": 30.0,
                            "min_cross_to_land": 0.55,
                            "max_cross_to_land": 2.6,
                        },
                    },
                ],
                "gate_return": 0.48,
                "gate_fall": 0.14,
                "gate_hits": 5.0,
                "run_speed_target": 1.6,
            },
            {
                # Whole singles court from the back line.  Reaching the front
                # corner from here is a 4+ m sprint, which is why the drop is
                # down to 10% and the run target is at the top of the ladder.
                "name": "match_full",
                "spawn_x": (-6.4, -3.4),
                "spawn_y": (-2.20, 2.20),
                "shots": [
                    {
                        "type": "slow_high",
                        "weight": 0.45,
                        "overrides": {
                            "speed": (18.0, 24.0),
                            "elevation": (30.0, 40.0),
                            "launch_x": (4.8, 5.6),
                            "target_x": (-5.2, -3.6),
                            "y_limit": 2.20,
                            "yaw_limit_deg": 30.0,
                        },
                    },
                    {
                        "type": "drop",
                        "weight": 0.0,
                        "overrides": {
                            "speed": (12.0, 17.0),
                            "elevation": (34.0, 48.0),
                            "launch_x": (4.4, 5.6),
                            "target_x": (-3.2, -2.0),
                            "y_limit": 2.20,
                            "yaw_limit_deg": 30.0,
                            "min_cross_to_land": 0.45,
                            "max_cross_to_land": 2.6,
                        },
                    },
                    {
                        "type": "deep_clear",
                        "weight": 0.55,
                        "overrides": {
                            "speed": (34.0, 46.0),
                            "elevation": (30.0, 40.0),
                            "launch_x": (5.2, 6.0),
                            "target_x": (-6.6, -5.4),
                            "y_limit": 2.20,
                            "yaw_limit_deg": 30.0,
                            "min_cross_to_land": 0.55,
                            "max_cross_to_land": 2.6,
                        },
                    },
                ],
                "gate_return": 0.46,
                "gate_fall": 0.15,
                "gate_hits": 5.0,
                "run_speed_target": 1.7,
            },
        ],
        "weights": {
            # Outcome: the largest single term in the stage.  Both robots are
            # trained (the wrapper exposes 2N samples with per-side rewards), so
            # the winner's +60 and the loser's -60 are separate gradients --
            # this is what turns the shared policy into an arms race instead of
            # the measured "feed each other good balls" equilibrium.
            "win_loss": 60.0,
            "landing": 15.0,
            "shot_fault": -20.0,
            "double_hit": -10.0,
            # Adversarial placement: pay for making the opponent cover ground,
            # and keep a small payment for a legal opening return so the rally
            # exists at all.  ``return_net`` drops 25 -> 2: enough to keep the
            # shuttle alive, not enough to be worth more than winning.
            "pressure": 6.0,
            "legal_return": 10.0,
            "wide_return": 4.0,
            "return_net": 2.0,
            # Striking skill carried over from model_5200, scaled to ~60% so
            # the outcome terms dominate without unlearning the swing.
            "approach": 8.0,
            "hit": 4.0,
            "contact": 6.0,
            "swing": 0.5,
            "outgoing": 3.0,
            "hit_height": 2.0,
            "net_clear": 3.0,
            "lift": 1.0,
            "raise_r": 8.0,
            "diag": 3.0,
            "intercept": 4.0,
            "racket_intercept": 12.0,
            # Footwork: now valid for every exchange, not just the opening.
            "track": 5.0,
            "arrival": 5.0,
            "move_dir": 3.0,
            "sprint": 1.0,
            "run_speed": 4.0,
            "forward": 0.0,
            "feet_air": 0.25,
            "feet_slide": -0.1,
            # Stability.
            "alive": 0.5,
            "upright": -5.0,
            "height": -5.0,
            "fall": 0.0,
            "joint_limit": -1.0,
            "action_rate": -0.10,
            "ang_vel_xy": -0.05,
            "foot_slip": -0.15,
            "racket_ground": -1.0,
            "termination": -100.0,
            # Unused: every rally is opened by the ball machine in this stage.
            "coop_depth": 0.0,
            "coop_miss": 0.0,
            "serve_move": 0.0,
            "serve_swing": 0.0,
            "serve_face": 0.0,
            "serve_fault": -15.0,
            "serve_success": 0.0,
            "serve_legal": 0.0,
            "serve_height": -60.0,
        },
    },
    "hit": {
        "spawn_x": (-3.8, -3.0),
        "drop": (-3.1, 2.2),
        "shuttle_active": True,
        "modes": (0.0, 0.15, 0.85),
        "coop": False,
        "fall_termination": False,
        "episode": 12.0,
        "speed": (18.0, 28.0),
        "elevation": (22.0, 38.0),
        "weights": {
            "alive": 0.5,
            "upright": -2.0,
            "height": -5.0,
            "fall": -5.0,
            "joint_limit": -2.0,
            "action_rate": -0.05,
            "foot_slip": -0.05,
            "racket_ground": -2.0,
            "approach": 2.0,
            "hit": 5.0,
            "contact": 4.0,
            "swing": 0.0,
            "outgoing": 0.0,
            "hit_height": 0.0,
            "net_clear": 0.0,
            "lift": 0.0,
            "raise_r": 0.0,
            "intercept": 0.0,
            "racket_intercept": 0.0,
            "diag": 0.0,
            "return_net": 4.0,
            "landing": 0.0,
            "coop_depth": 0.0,
            "coop_miss": 0.0,
            "serve_fault": -8.0,
            "double_hit": -8.0,
            "shot_fault": -2.0,
            "win_loss": 0.0,
            "track": 0.0,
            "arrival": 0.0,
            "move_dir": 0.0,
            "sprint": 0.0,
            "forward": 0.0,
            "feet_air": 0.0,
            "feet_slide": 0.0,
            "termination": 0.0,
        },
    },
    "hit_feed": {
        # Racket warm-up: the shuttle is dropped straight down next to the
        # player (no ball machine).  The sparse contact event is too rare from
        # a standing policy, so this stage pays a dense proximity bonus and
        # only asks for "swing at the thing in front of you".
        "spawn_x": (-3.8, -3.0),
        "drop": (-2.6, 3.2),
        "feed_style": "toss",
        "shuttle_active": True,
        "modes": (0.0, 1.0, 0.0),
        "coop": False,
        "fall_termination": True,
        "episode": 12.0,
        "speed": (18.0, 28.0),
        "elevation": (22.0, 38.0),
        "weights": {
            "alive": 0.5,
            "upright": -2.0,
            "height": -2.0,
            "fall": 0.0,
            "joint_limit": -1.0,
            "action_rate": -0.01,
            "foot_slip": 0.0,
            "racket_ground": -1.0,
            "approach": 2.0,
            "hit": 5.0,
            "contact": 8.0,
            "swing": 1.0,
            "outgoing": 6.0,
            "hit_height": 4.0,
            "net_clear": 8.0,
            "lift": 4.0,
            "raise_r": 3.0,
            "intercept": 0.0,
            "racket_intercept": 0.0,
            "diag": 8.0,
            "return_net": 10.0,
            "landing": 0.0,
            "coop_depth": 0.0,
            "coop_miss": 0.0,
            "serve_fault": 0.0,
            "double_hit": -8.0,
            "shot_fault": -2.0,
            "win_loss": 0.0,
            "track": 0.0,
            "arrival": 0.0,
            "move_dir": 0.0,
            "sprint": 0.0,
            "forward": 0.0,
            "feet_air": 0.0,
            "feet_slide": 0.0,
            "termination": -100.0,
        },
    },
    "receive": {
        "spawn_x": (-3.8, -3.0),
        "drop": (-3.1, 2.2),
        "shuttle_active": True,
        "modes": (0.0, 0.0, 1.0),
        "coop": False,
        "fall_termination": False,
        "episode": 12.0,
        "speed": (20.0, 30.0),
        "elevation": (18.0, 32.0),
        "weights": {
            "alive": 0.5,
            "upright": -2.0,
            "height": -5.0,
            "fall": -5.0,
            "joint_limit": -2.0,
            "action_rate": -0.05,
            "foot_slip": -0.05,
            "racket_ground": -2.0,
            "approach": 2.0,
            "hit": 4.0,
            "contact": 4.0,
            "swing": 0.0,
            "outgoing": 0.0,
            "hit_height": 0.0,
            "net_clear": 0.0,
            "lift": 0.0,
            "raise_r": 0.0,
            "intercept": 0.0,
            "racket_intercept": 0.0,
            "diag": 0.0,
            "return_net": 6.0,
            "landing": 2.0,
            "coop_depth": 0.0,
            "coop_miss": 0.0,
            "serve_fault": -5.0,
            "double_hit": -8.0,
            "shot_fault": -5.0,
            "win_loss": 0.0,
            "track": 0.0,
            "arrival": 0.0,
            "move_dir": 0.0,
            "sprint": 0.0,
            "forward": 0.0,
            "feet_air": 0.0,
            "feet_slide": 0.0,
            "termination": 0.0,
        },
    },
    "coop": {
        "spawn_x": (-3.8, -3.0),
        "drop": (-3.1, 2.2),
        "shuttle_active": True,
        "modes": (0.0, 0.35, 0.65),
        "coop": True,
        "fall_termination": False,
        "episode": 20.0,
        "speed": (18.0, 26.0),
        "elevation": (24.0, 40.0),
        "weights": {
            "alive": 0.5,
            "upright": -2.0,
            "height": -5.0,
            "fall": -5.0,
            "joint_limit": -2.0,
            "action_rate": -0.05,
            "foot_slip": -0.05,
            "racket_ground": -2.0,
            "approach": 2.0,
            "hit": 4.0,
            "contact": 4.0,
            "swing": 0.0,
            "outgoing": 0.0,
            "hit_height": 0.0,
            "net_clear": 0.0,
            "lift": 0.0,
            "raise_r": 0.0,
            "intercept": 0.0,
            "racket_intercept": 0.0,
            "diag": 0.0,
            "return_net": 6.0,
            "landing": 0.0,
            "coop_depth": 2.0,
            "coop_miss": -1.5,
            "serve_fault": -15.0,
            "double_hit": -10.0,
            "shot_fault": -5.0,
            "win_loss": 1.0,
            "track": 0.0,
            "arrival": 0.0,
            "move_dir": 0.0,
            "sprint": 0.0,
            "forward": 0.0,
            "feet_air": 0.0,
            "feet_slide": 0.0,
            "termination": 0.0,
        },
    },
    "selfplay": {
        "spawn_x": (-3.7, -3.0),
        "drop": (-3.1, 2.2),
        "shuttle_active": True,
        "modes": (0.0, 1.0, 0.0),
        "coop": False,
        "fall_termination": False,
        "episode": 30.0,
        "process_reward_cap": 6,
        "speed": (18.0, 28.0),
        "elevation": (22.0, 38.0),
        "weights": {
            "alive": 0.5,
            "upright": -2.0,
            "height": -5.0,
            "fall": -5.0,
            "joint_limit": -2.0,
            "action_rate": -0.05,
            "foot_slip": -0.05,
            "racket_ground": -2.0,
            "approach": 1.5,
            "hit": 4.0,
            "contact": 4.0,
            "swing": 0.0,
            "outgoing": 0.0,
            "hit_height": 0.0,
            "net_clear": 0.0,
            "lift": 0.0,
            "raise_r": 0.0,
            "intercept": 0.0,
            "racket_intercept": 0.0,
            "diag": 0.0,
            "return_net": 6.0,
            "landing": 2.0,
            "coop_depth": 0.0,
            "coop_miss": 0.0,
            "serve_fault": -15.0,
            "double_hit": -10.0,
            "shot_fault": -8.0,
            "win_loss": 20.0,
            "track": 0.0,
            "arrival": 0.0,
            "move_dir": 0.0,
            "sprint": 0.0,
            "forward": 0.0,
            "feet_air": 0.0,
            "feet_slide": 0.0,
            "termination": 0.0,
        },
    },
}


# ---------------------------------------------------------------------------
# Phase 1.5: footwork-first receive drill (2026-11-04)
#
# S0 measurement (model_6800, live partner, new instrumentation) shows the
# degradation is level-dependent: L5 already arrives early (gap 0.54 m, lead
# 0.28 s, 68% valid), while L7 is 0.66 m / 0.18 s / 53% and L10 is 0.86 m /
# 0.00 s / 39% with 12.5% falls.  The receive-only "arm lunge" failure grows
# with the widened feed box.  This stage therefore trains at L7, the last
# level with a healthy contact rate (57%) and acceptable falls (4.7%).
#
# It is a copy of ``hit_move_p1`` so the old stage stays a frozen baseline for
# A/B.  The curriculum is parked at L7 by the training sidecar (eight levels)
# with gates high enough to hold; geometry is not widened until the footwork
# KPIs pass.
# ---------------------------------------------------------------------------
_STAGE_PRESETS["p1_footwork"] = copy.deepcopy(_STAGE_PRESETS["hit_move_p1"])
_STAGE_PRESETS["p1_footwork"]["weights"].update(
    {
        # S0 calibration (model_6800, live partner, 128 opportunities):
        #   L5 intercept gap p50 0.54 / lead p50 0.28 s / speed 0.75 m/s
        #   L7 0.66 / 0.18 s / 0.69, fall 4.7%
        #   L10 0.86 / 0.00 s / 0.67, fall 12.5%
        # Root-to-shuttle at contact is a constant 0.69 m (the racket's reach),
        # so it cannot identify a lunge; the *crossing* gap and lead can.
        "body_at_contact": 0.0,
        # Wider-radius body-at-crossing term: the old 0.8 m radius pays zero at
        # L10's 0.86 m gap.  1.4 m keeps a gradient over the last half metre.
        "intercept_body": 10.0,
        # Early arrival: requires lead and gap at the crossing.
        "early_arrival": 8.0,
        # Dense speed command while approaching.  1.5 m/s covers L7's p95
        # required speed (1.40) and pushes toward L10's (1.58).
        "run_speed": 4.0,
        # Gait quality: a slightly stronger single-stance reward; still small
        # enough that it cannot dominate the hitting terms.
        "feet_air": 0.40,
    }
)
_STAGE_PRESETS["p1_footwork"].update(
    {
        # Match the fixed-evaluation setup: zero the partner's action (its
        # rewards are masked by ``single_side``) but leave it at its normal
        # spawn.  Writing its root/joint state every step to pin it upright
        # triggers a PhysX GPU illegal access in this Isaac Sim build, so the
        # partner is allowed to go down where it stands; any return that
        # reaches it is settled by ``_resolve_passive_touch``.
        "freeze_passive": True,
        "bench_passive": False,
        "footwork_return_gate": True,
        "run_speed_target": 1.5,
        # Hold at the parked level: the training sidecar restores eight levels
        # (L0-L7).  The gates are overwritten by ``_set_gates_from_level`` from
        # the level definition, so the freeze has to come from the window: a
        # 4000-episode window is only ~8 iterations at 4096 courts and would
        # promote L8 as soon as the L7 return rate crosses 0.54.
        "curriculum_window": 1_000_000_000,
        "curriculum_return_targets": (0.99,),
        "curriculum_fall_targets": (0.0,),
        "curriculum_return_target": 0.99,
        "curriculum_fall_target": 0.0,
    }
)

# ---------------------------------------------------------------------------
# Phase 1.5 S2: speed + depth continuation (2026-11-05)
#
# S1 (L7, run_speed 1.5) lifted L7 valid 0.352 -> 0.500, gap 0.661 -> 0.558,
# lead 0.160 -> 0.240, fall 0.094 -> 0.047.  The remaining gaps are sustained
# approach speed (p50 0.744 against the 0.90 gate) and the deep/wide levels
# (L10 valid 0.242, fall 0.164).  S2 raises the command to 1.7 m/s (L10's p95
# required speed is 1.58) and unfreezes the curriculum so L8+ can be unlocked
# only when the L7 gate (0.54 / 0.08) is met.
# ---------------------------------------------------------------------------
_STAGE_PRESETS["p1_footwork_speed"] = copy.deepcopy(_STAGE_PRESETS["p1_footwork"])
_STAGE_PRESETS["p1_footwork_speed"]["weights"].update({"run_speed": 5.0})
_STAGE_PRESETS["p1_footwork_speed"].update(
    {
        "run_speed_target": 1.7,
        "curriculum_window": 4000,
    }
)
for _level in _STAGE_PRESETS["p1_footwork_speed"]["curriculum_plan"][8:]:
    _level["run_speed_target"] = 1.7

# ---------------------------------------------------------------------------
# Phase 1.5 F-series: front-court footwork (2026-11-05)
#
# The L ladder is all slow_high: deep/wide high feeds.  The assignment also
# needs the front court, where the shuttle dies close to the net and the
# receiver must accelerate forward, lunge and recover instead of backpedal.
# F1-F4 use the catalog's ``drop`` and ``net`` types (never slow_high) and
# move the spawn box forward.  Rewards are inherited from p1_footwork_speed;
# only the speed command is lower because the distances are shorter.
# ---------------------------------------------------------------------------
_STAGE_PRESETS["p1_front"] = copy.deepcopy(_STAGE_PRESETS["p1_footwork_speed"])
_STAGE_PRESETS["p1_front"]["weights"].update({"run_speed": 4.0})
_STAGE_PRESETS["p1_front"].update(
    {
        "curriculum_window": 4000,
        "run_speed_target": 1.4,
        "curriculum_plan": [{'name': 'p1_front_drop_1',
  'spawn_x': (-2.2, -1.8),
  'spawn_y': (-0.45, 0.45),
  'max_reach': 1.6,
  'run_speed_target': 1.3,
  'shots': [{'type': 'drop',
             'weight': 1.0,
             'overrides': {'speed': (10.0, 13.0),
                           'elevation': (38.0, 50.0),
                           'launch_x': (4.2, 5.2),
                           'target_x': (-2.4, -1.2),
                           'y_limit': 1.6,
                           'yaw_limit_deg': 26.0}}],
  'gate_return': 0.55,
  'gate_fall': 0.08},
 {'name': 'p1_front_drop_2',
  'spawn_x': (-2.4, -2.0),
  'spawn_y': (-0.7, 0.7),
  'max_reach': 1.8,
  'run_speed_target': 1.4,
  'shots': [{'type': 'drop',
             'weight': 1.0,
             'overrides': {'speed': (10.0, 13.0),
                           'elevation': (38.0, 50.0),
                           'launch_x': (4.2, 5.2),
                           'target_x': (-2.4, -1.2),
                           'y_limit': 1.6,
                           'yaw_limit_deg': 26.0}}],
  'gate_return': 0.5,
  'gate_fall': 0.08},
 {'name': 'p1_front_net_1',
  'spawn_x': (-1.8, -1.4),
  'spawn_y': (-0.5, 0.5),
  'max_reach': 1.5,
  'run_speed_target': 1.3,
  'shots': [{'type': 'net',
             'weight': 1.0,
             'overrides': {'speed': (9.0, 11.0),
                           'elevation': (48.0, 60.0),
                           'launch_x': (4.0, 4.8),
                           'target_x': (-1.45, -0.55),
                           'y_limit': 1.2,
                           'yaw_limit_deg': 22.0}}],
  'gate_return': 0.48,
  'gate_fall': 0.08},
 {'name': 'p1_front_mix',
  'spawn_x': (-2.2, -1.6),
  'spawn_y': (-0.7, 0.7),
  'max_reach': 1.8,
  'run_speed_target': 1.5,
  'shots': [{'type': 'drop',
             'weight': 0.5,
             'overrides': {'speed': (10.0, 13.0),
                           'elevation': (38.0, 50.0),
                           'launch_x': (4.2, 5.2),
                           'target_x': (-2.4, -1.2),
                           'y_limit': 1.6,
                           'yaw_limit_deg': 26.0}},
            {'type': 'net',
             'weight': 0.5,
             'overrides': {'speed': (9.0, 11.0),
                           'elevation': (48.0, 60.0),
                           'launch_x': (4.0, 4.8),
                           'target_x': (-1.45, -0.55),
                           'y_limit': 1.2,
                           'yaw_limit_deg': 22.0}}],
  'gate_return': 0.45,
  'gate_fall': 0.08}],
    }
)


# ---------------------------------------------------------------------------
# Phase 1.5 F3: net-shot reward redesign (2026-11-05)
#
# F3 was the only F level the base/S1 policy could not play (valid 5-6%,
# contact 8.6%, fall 12.5%) while F1/F2 were already 59%.  The failure is not
# "not enough training": the body reaches the net (gap 0.37 m) but the racket
# stays 0.44 m away, contact is at 1.3 m, and the shot is blocked into the net.
# This stage adds net-specific terms and keeps the L ladder as replay so the
# single policy retains the back court:
#   net_racket_track  potential of the sweet spot toward the low shuttle
#   net_low_contact   Gaussian contact window at 1.0 m
#   net_soft_lift     forward x upward post-contact velocity (flat block = 0)
#   net_no_cross      penalty for diving into/past the net before contact
# The plan is L0-L11 (replay) + F3 (current), seeded with 13 unlocked levels.
# ---------------------------------------------------------------------------
_P1_FRONT_NET_LEVEL = {'name': 'p1_front_net_1',
 'spawn_x': (-2.1, -1.7),
 'spawn_y': (-0.5, 0.5),
 'max_reach': 1.5,
 'shots': ({'type': 'net',
            'weight': 1.0,
            'overrides': {'speed': (10.0, 12.5),
                          'elevation': (46.0, 62.0),
                          'launch_x': (4.0, 4.8),
                          'target_x': (-1.3, -0.8),
                          'y_limit': 1.2,
                          'yaw_limit_deg': 22.0}},),
 'gate_return': 0.48,
 'gate_fall': 0.08}

_STAGE_PRESETS["p1_front_net"] = copy.deepcopy(_STAGE_PRESETS["p1_front"])
_STAGE_PRESETS["p1_front_net"]["weights"].update(
    {
        "intercept_body": 6.0,
        "early_arrival": 6.0,
        "run_speed": 3.0,
        # High-contact shaping is counterproductive for a net shot.
        "racket_intercept": 0.0,
        "raise_r": 0.0,
        "hit_height": 0.0,
        "diag": 2.0,
        "lift": 2.0,
        "outgoing": 2.0,
        "net_clear": 8.0,
        "net_racket_track": 5.0,
        "net_low_contact": 8.0,
        "net_soft_lift": 8.0,
        "net_no_cross": -3.0,
    }
)
_STAGE_PRESETS["p1_front_net"].update(
    {
        "curriculum_window": 4000,
        "run_speed_target": 1.2,
        "curriculum_plan": copy.deepcopy(
            _STAGE_PRESETS["p1_footwork_speed"]["curriculum_plan"][:12]
        )
        + [_P1_FRONT_NET_LEVEL],
    }
)


# ---------------------------------------------------------------------------
# Phase 1.5 F3 recovery: L-heavy joint replay (2026-11-05)
#
# The 50/50 joint run lifted F1/F2/F3/F4 to 0.734/0.625/0.178/0.430 but cost
# L 6-19 points (L7 0.641 -> 0.523, L12 0.341 -> 0.148).  Swapping the L
# normalizer back made L7 worse (0.055), so the drop is a policy/replay-mix
# effect, not normalizer drift.  This stage keeps the F3 skill but rebalances
# the reset mix to 25% F3 / 75% L (10% previous L11, 65% older L0-L10).
# ---------------------------------------------------------------------------
_STAGE_PRESETS["p1_front_net_l75"] = copy.deepcopy(_STAGE_PRESETS["p1_front_net"])
_STAGE_PRESETS["p1_front_net_l75"]["weights"].update(
    {
        "net_racket_track": 4.0,
        "net_low_contact": 6.0,
        "net_soft_lift": 6.0,
        "net_no_cross": -2.0,
    }
)
_STAGE_PRESETS["p1_front_net_l75"].update(
    {
        "replay_current": 0.25,
        "replay_previous": 0.10,
        "replay_older": 0.65,
        "run_speed_target": 1.3,
    }
)


# ---------------------------------------------------------------------------
# Phase 1.5 p1_all: one policy, task-conditioned rewards (2026-11-05)
#
# The 50/50 and 75/25 joint runs exposed two concrete design errors:
#   1. the joint plan was L0-L11 + F3, so L12 received zero replay;
#   2. F3-specific weights (hit_height/raise_r/racket_intercept = 0) were
#      applied globally, so the L replay also lost its high-contact shaping.
# This stage includes L0-L12 + F3 and leaves both weight sets non-zero; the
# env publishes ``net_task_mask`` and each reward function gates on it, so an
# L episode is scored by the S2 L objective and a net episode by the F3
# objective.  One network, one checkpoint, no second expert.
# ---------------------------------------------------------------------------
_STAGE_PRESETS["p1_all"] = copy.deepcopy(_STAGE_PRESETS["p1_front_net_l75"])
_STAGE_PRESETS["p1_all"]["weights"].update(
    {
        # L (slow_high) objective, gated to non-net episodes in rewards.py.
        "hit_height": 4.0,
        "raise_r": 6.0,
        "racket_intercept": 4.0,
        "diag": 4.0,
        "outgoing": 4.0,
        "lift": 2.0,
        "intercept_body": 8.0,
        "early_arrival": 8.0,
        "run_speed": 3.0,
        "feet_air": 0.40,
        # F3 (net) objective, gated to net episodes.
        "net_racket_track": 5.0,
        "net_low_contact": 8.0,
        "net_soft_lift": 8.0,
        "net_no_cross": -3.0,
        "net_clear": 8.0,
    }
)
_STAGE_PRESETS["p1_all"].update(
    {
        "curriculum_window": 4000,
        "run_speed_target": 1.3,
        "replay_current": 0.25,
        "replay_previous": 0.15,
        "replay_older": 0.60,
        "curriculum_plan": copy.deepcopy(
            _STAGE_PRESETS["p1_footwork_speed"]["curriculum_plan"][:13]
        )
        + [_P1_FRONT_NET_LEVEL],
    }
)


# ---------------------------------------------------------------------------
# Phase 1.5 p1_all_l90: final L-recovery anneal (2026-11-05)
#
# p1_all restored L11/L12 (0.156/0.188 -> 0.312/0.242) and kept F3 at 0.258,
# but L0/L4/L7/L10 lost 6-14 points relative to S2 because the F3 share (25%)
# and the L12 share (15%) left only ~5% per lower L level.  This stage keeps
# the same task-conditioned rewards and shifts the reset mix to 15% F3 /
# 15% L12 / 70% L0-L11 for a short L-recovery anneal.
# ---------------------------------------------------------------------------
_STAGE_PRESETS["p1_all_l90"] = copy.deepcopy(_STAGE_PRESETS["p1_all"])
_STAGE_PRESETS["p1_all_l90"].update(
    {
        "replay_current": 0.15,
        "replay_previous": 0.15,
        "replay_older": 0.70,
    }
)


_WILD_RECEIVE_LEVEL = {
    "name": "wild_all",
    "spawn_x": (-4.3, -2.7),
    "spawn_y": (-1.6, 1.6),
    "max_reach": 2.2,
    "shots": [
        {
            "type": "slow_high",
            "weight": 0.20,
            "overrides": {
                "speed": (14.0, 22.0),
                "elevation": (32.0, 45.0),
                "launch_x": (3.8, 6.2),
                "launch_y": (-2.4, 2.4),
                "target_x": (-5.0, -1.2),
                "y_limit": 2.4,
                "yaw_limit_deg": 45.0,
            },
        },
        {
            "type": "drop",
            "weight": 0.18,
            "overrides": {
                "speed": (9.5, 14.0),
                "elevation": (40.0, 58.0),
                "launch_x": (3.8, 6.2),
                "launch_y": (-2.4, 2.4),
                "target_x": (-2.4, -0.6),
                "y_limit": 2.4,
                "yaw_limit_deg": 45.0,
            },
        },
        {
            "type": "deep_clear",
            "weight": 0.18,
            "overrides": {
                "speed": (30.0, 48.0),
                "elevation": (28.0, 40.0),
                "launch_x": (4.2, 6.2),
                "launch_y": (-2.4, 2.4),
                "target_x": (-6.4, -4.6),
                "y_limit": 2.4,
                "yaw_limit_deg": 42.0,
            },
        },
        {
            "type": "net",
            "weight": 0.10,
            "overrides": {
                "speed": (8.5, 13.0),
                "elevation": (45.0, 65.0),
                "launch_x": (3.8, 5.8),
                "launch_y": (-2.2, 2.2),
                "target_x": (-1.4, -0.2),
                "y_limit": 2.0,
                "yaw_limit_deg": 45.0,
            },
        },
        {
            "type": "drive",
            "weight": 0.20,
            "overrides": {
                "speed": (18.0, 30.0),
                "elevation": (4.0, 18.0),
                "launch_x": (4.0, 6.2),
                "launch_y": (-2.4, 2.4),
                "target_x": (-4.5, -1.8),
                "y_limit": 2.4,
                "yaw_limit_deg": 42.0,
            },
        },
        {
            "type": "smash",
            "weight": 0.14,
            "overrides": {
                "speed": (18.0, 28.0),
                "elevation": (-16.0, -2.0),
                "launch_x": (2.0, 4.0),
                "launch_y": (-2.2, 2.2),
                "target_x": (-5.0, -2.8),
                "y_limit": 2.4,
                "yaw_limit_deg": 38.0,
            },
        },
    ],
    "gate_return": 0.45,
    "gate_fall": 0.18,
}
_STAGE_PRESETS["serve_return"] = copy.deepcopy(_STAGE_PRESETS["p1_all_l90"])
_STAGE_PRESETS["serve_return"].update(
    {
        "single_side": True,
        "freeze_passive": True,
        "bench_passive": False,
        "passive_action_scale": 0.0,
        "episode": 4.0,
        "curriculum": False,
        "curriculum_plan": [],
    }
)
_STAGE_PRESETS["serve_return"]["weights"].update(
    {
        "legal_return": 30.0,
        "wide_return": 4.0,
        "lift": 6.0,
        "net_clear": 12.0,
    }
)
_STAGE_PRESETS["receive_wild"] = copy.deepcopy(_STAGE_PRESETS["p1_all_l90"])
_STAGE_PRESETS["receive_wild"].update(
    {
        "curriculum_unlock_all": True,
        "replay_current": 0.30,
        "replay_previous": 0.15,
        "replay_older": 0.55,
        "curriculum_plan": copy.deepcopy(_STAGE_PRESETS["p1_all_l90"]["curriculum_plan"])
        + [copy.deepcopy(_WILD_RECEIVE_LEVEL)],
    }
)


# ---------------------------------------------------------------------------
# Phase 1.5 L0 rehearsal (2026-11-05)
#
# p1_all_l90 is the best all-round joint checkpoint (L10 0.586, L11 0.326,
# L12 0.305, F1 0.719, F3 0.250) but L0 fell to 0.562.  Swapping the S2
# normalizer into it gave L0 0.008 / 45% falls, so the drop is in the policy,
# not the normalizer.  This is a short rehearsal with L0 as the current level
# (90% L0 / 10% F3 replay) to restore the anchor level without dropping the
# net skill.
# ---------------------------------------------------------------------------
_STAGE_PRESETS["p1_l0_rehearsal"] = copy.deepcopy(_STAGE_PRESETS["p1_all"])
_STAGE_PRESETS["p1_l0_rehearsal"].update(
    {
        "replay_current": 0.90,
        "replay_previous": 0.10,
        "replay_older": 0.0,
        "curriculum_plan": [
            copy.deepcopy(_P1_FRONT_NET_LEVEL),
            copy.deepcopy(_STAGE_PRESETS["p1_footwork_speed"]["curriculum_plan"][0]),
        ],
    }
)


# ---------------------------------------------------------------------------
# Play-aligned mixed Serve + Full-Court Receive (2026-11-20)
#
# Combines the p1_all_l90 full-court + net curriculum (L0-L12 + F3) with the
# exact BadmintonLab-Game-Play opening serve (drop at (-2.55, 0, 2.20),
# spawn x in [-3.70, -3.00], y in [-0.35, 0.35], _SERVE_READY_ARM on serve
# rows only).  All 15 levels are unlocked from iteration 0 with fixed replay
# shares (35% serve / 15% F3 / 50% L0-L12) so serve learning never erases
# full-court receiving, and single_side=True prevents two-robot net-tapping.
# ---------------------------------------------------------------------------
_STAGE_PRESETS["serve_rally"] = copy.deepcopy(_STAGE_PRESETS["p1_all"])
_STAGE_PRESETS["serve_rally"].update(
    {
        "single_side": True,
        "freeze_passive": True,
        "bench_passive": True,
        # Keep terminating on a fall even though the rules do not lose the rally
        # for it: without the -100 termination term a fallen robot keeps
        # collecting ``alive`` for the whole 10 s episode, and the 2026-11-20
        # first attempt showed the fall rate climbing (0.03 -> 0.22) within 20
        # iterations once this was off.
        "fall_termination": True,
        # Must equal the evaluator's reset exactly.  ``player0_cfg`` resets the
        # root at x = -0.5*half_length +- 0.35 = -3.70..-3.00 and
        # y = +-0.15*singles_half_width = +-0.3885 (BadmintonLab-Game-Play,
        # player0_cfg.ROBOT_RESET_Y_RANGE).  The previous (3.05, 3.35) / +-0.18
        # band sat *inside* the static racket reach: the serve-ready sweet spot
        # is 0.73 m in front of the root, so with the drop fixed at x=-2.55 the
        # shuttle fell 0.50-0.80 m ahead -- right onto the held racket.  The
        # policy therefore learned "stand still and let the shuttle arrive",
        # reached 97% contact in training, and never touched the ball in the
        # evaluator, where the spawn goes out to 3.70 m and the drop is 1.15 m
        # away.  Training must sample the full evaluator envelope so that
        # reaching the drop is part of the task, not an accident of the spawn.
        "serve_spawn_x": (3.00, 3.70),
        "serve_spawn_y": (-0.3885, 0.3885),
        "serve_yaw": 0.0,
        "drop": (-2.55, 2.20),
        "drag_randomization_scale": 0.0,
        # 4 s episodes, not 10 s: with 2048 courts and 32 control steps per
        # iteration only ~1/15 of the courts reset in an iteration, so a 10 s
        # episode left ~45 serve rows per iteration -- at the observed 0.6%
        # contact rate that is a quarter of one positive sample.  Short
        # episodes multiply the serve rows per iteration by 2.5x, which is what
        # PPO needs to see contact at all.  The receive drills resolve within
        # ~2 s of the reset, so nothing is truncated.
        "episode": 4.0,
        "curriculum_unlock_all": True,
        "curriculum_window": 1_000_000_000,
        # Serve rows are the only thing that transfers to the evaluator's
        # opening, and the geometry just widened by 0.35 m, so give them the
        # majority of the reset mix instead of 40%.
        "replay_current": 0.70,
        "replay_previous": 0.15,
        "replay_older": 0.15,
        # Bootstrap the opening: hold the ready pose with 85% weight and let PPO
        # learn the push on top, then anneal to 0 over ~2000 iterations so the
        # final policy produces the whole action itself (deployment has no bias).
        # Static contacting pose prior (probes 2026-11-21 17:25-17:50): the
        # sweep arc never reproduces reliably in training, but
        # REY-0.8 REP-0.3 RSR-0.1 gives a DETERMINISTIC centred legal contact
        # (minD 0.04 m, hitH 0.82 m, ball +0.75 m/s forward, Vz -0.59).
        # Hold that pose at 0.85 and let PPO learn the forward-up push from a
        # guaranteed contact; legs stand (serve_leg_bias).
        # LIFT prior (probe 2026-11-21 21:00): low wind-up -> up-swing produced
        # the project's first upward shuttle velocity (+1.84 m/s) with a legal
        # contact (0.61 m).  Weight 0.6 leaves 40% arm authority to the policy
        # to add the missing forward whip (Vx was 0.06); legs are free.
        "serve_hold_bias": 0.0,
        "serve_windup_offsets": {"Right_Shoulder_Pitch": -0.6, "Right_Elbow_Pitch": -0.9},
        "serve_windup_z": 1.5,
        "serve_prior_low": 0.95,
        "serve_sweep_offsets": {"Right_Shoulder_Pitch": 0.5, "Right_Elbow_Pitch": 0.1},
        "serve_prior_free_waist": True,
        "serve_push": 0.5,

        "serve_hold_anneal_steps": 64000,
        "curriculum_plan": copy.deepcopy(
            _STAGE_PRESETS["p1_footwork_speed"]["curriculum_plan"][:13]
        )
        + [
            copy.deepcopy(_P1_FRONT_NET_LEVEL),
            {
                "name": "standard_serve",
                "serve": True,
                "serve_absolute": True,
                "serve_drop_x": -2.55,
                "serve_drop_z": 2.20,
                "serve_spawn_x": (3.00, 3.70),
                "shots": [],
                "gate_return": 0.0,
                "gate_fall": 0.12,
                "gate_serve": 0.0,
            },
        ],
    }
)
_STAGE_PRESETS["serve_rally"]["weights"].update(
    {
        "serve_move": 25.0,
        "serve_contact_swing": 60.0,
        # Wind-up pays racket up-speed while the shuttle is still 1.15-1.95 m
        # high.  At 20 it lifted the held racket to ~1.19 m, i.e. every contact
        # landed above the 1.15 m rule and was scored as a height fault instead
        # of a hit (2026-11-20 17:45 run: contact 0.2%, height 1.15-1.19).
        # Zero: wind-up pays racket up-speed while the shuttle is above 1.15 m,
        # which walked the held racket from 0.94 m to 1.35 m over 30 iterations
        # and put every contact above the 1.15 m rule (2026-11-20 19:15 run).
        "serve_windup": 0.0,
        "serve_swing": 25.0,
        "serve_center": 20.0,
        "serve_level": 20.0,
        "serve_contact_high": 30.0,
        "serve_face": 25.0,
        "serve_success": 60.0,
        "serve_stall": -5.0,
        # Post-contact outcome: pays the shuttle's own forward+up velocity for
        # 10 steps after the opening hit.  Without it a policy that has learned
        # to *contact* the drop (3.5% of serve rows at 0.81 m, 2026-11-20) keeps
        # blocking it straight down and never earns the 40-point serve_success.
        "serve_ball_velocity": 60.0,
        # Gaussian on the racket height while the shuttle is still high, centred
        # on 1.02 m.  This is what keeps the held racket inside the 1.15 m rule
        # instead of drifting up to 1.19 m.
        "serve_high": 25.0,
        # Continuous racket-to-drop cost.  This is what actually holds the racket
        # on the shuttle; see ``agent_serve_track_cost``.
        "serve_track_cost": -15.0,
        "serve_fault": -20.0,
        "serve_height": -80.0,
        "contact": 8.0,
        "net_clear": 25.0,
        "return_net": 25.0,
    }
)


_STAGE_PRESETS["match_serve"] = copy.deepcopy(_STAGE_PRESETS["serve_rally"])
_STAGE_PRESETS["match_serve"].update(
    {
        "single_side": False,
        "freeze_passive": False,
        "bench_passive": False,
        "rally_targets": True,
        "episode": 15.0,
        "curriculum_unlock_all": False,
        "curriculum_window": 1_000_000_000,
        "replay_current": 1.0,
        "replay_previous": 0.0,
        "replay_older": 0.0,
        "process_reward_cap": 6,
        "curriculum_plan": [
            copy.deepcopy(_STAGE_PRESETS["serve_rally"]["curriculum_plan"][-1])
        ],
    }
)
_STAGE_PRESETS["match_duel"] = copy.deepcopy(_STAGE_PRESETS["match_serve"])
_STAGE_PRESETS["match_duel"].update(
    {
        "single_side": True,
        "freeze_passive": True,
        "bench_passive": False,
        "passive_action_scale": 1.0,
    }
)
_STAGE_PRESETS["match_duel_mixed"] = copy.deepcopy(_STAGE_PRESETS["match_duel"])
_STAGE_PRESETS["match_duel_mixed"].update(
    {
        "curriculum_unlock_all": True,
        "curriculum_plan": copy.deepcopy(_STAGE_PRESETS["serve_rally"]["curriculum_plan"]),
        "replay_current": 0.50,
        "replay_previous": 0.15,
        "replay_older": 0.35,
    }
)
_STAGE_PRESETS["match_bridge"] = copy.deepcopy(_STAGE_PRESETS["match"])
_STAGE_PRESETS["match_bridge"].update(
    {
        "single_side": True,
        "freeze_passive": True,
        "bench_passive": False,
        "passive_action_scale": 0.2,
        "process_reward_cap": 6,
    }
)
_STAGE_PRESETS["serve_bridge"] = copy.deepcopy(_STAGE_PRESETS["serve_rally"])
_STAGE_PRESETS["serve_bridge"].update(
    {
        "single_side": True,
        "freeze_passive": True,
        "bench_passive": False,
        "passive_action_scale": 0.05,
        "process_reward_cap": 6,
    }
)
_STAGE_PRESETS["match_serve"]["weights"].update(
    {
        "win_loss": 60.0,
        "landing": 15.0,
        "shot_fault": -20.0,
        "double_hit": -10.0,
        "pressure": 6.0,
        "legal_return": 10.0,
        "wide_return": 4.0,
        "return_net": 2.0,
    }
)


# Keep the proven slow opening and progressively expose both players to depth,
# near-net and high-pace shots. Assistance moves only the receiver at reset
# and is phased out before the final full-court level.
_planned_levels = []
for _source_name, _assist, _bounds, _return_gate, _speed in (
    ("warmup_trained_feed", 0.80, ((-3.7, -3.0), (-0.35, 0.35)), 0.60, 1.25),
    ("depth_back", 0.65, ((-4.6, -2.6), (-0.65, 0.65)), 0.55, 1.45),
    ("net", 0.40, ((-5.0, -1.7), (-1.1, 1.1)), 0.50, 1.65),
    ("mixed", 0.0, ((-4.2, -2.4), (-1.4, 1.4)), 0.45, 1.80),
):
    _level = copy.deepcopy(
        next(level for level in _STAGE_PRESETS["hit_move"]["curriculum_plan"] if level["name"] == _source_name)
    )
    _level.update(
        spawn_x=_bounds[0], spawn_y=_bounds[1], assist_fraction=_assist,
        gate_return=_return_gate, gate_fall=0.12, interception_speed=_speed,
    )
    _planned_levels.append(_level)

_stage = copy.deepcopy(_STAGE_PRESETS["match"])
_stage.update(
    planned_interception=True, interception_spawn_assist=True, legal_return_gate=True,
    curriculum_window=8000, curriculum_plan=_planned_levels, episode=12.0,
    replay_current=0.65, replay_previous=0.20, replay_older=0.15, process_reward_cap=2,
)
_stage["weights"].update(
    alive=0.0, track=0.0, arrival=0.0, move_dir=0.0, sprint=0.0, run_speed=0.0,
    approach=2.0, hit=1.0, contact=0.0, swing=0.0, outgoing=0.0,
    hit_height=0.0, net_clear=0.0, lift=0.0, raise_r=0.0, diag=0.0,
    intercept=0.0, racket_intercept=0.0, pressure=0.0, legal_return=0.0,
    wide_return=0.0, return_net=0.0, termination=-18.0, landing=1.0,
    win_loss=4.0, shot_fault=-6.0, plan_footwork=6.0, plan_swing=10.0,
    plan_recovery=1.0, verified_return=14.0,
)
_STAGE_PRESETS["planned_receive"] = _stage

_stage = copy.deepcopy(_stage)
for _level, _serve_weight in zip(_stage["curriculum_plan"], (0.10, 0.12, 0.18, 0.25)):
    _level.update(serve_weight=_serve_weight, serve_absolute=True, gate_serve=0.15)
_stage.update(
    fall_termination=False, episode=30.0, drag_randomization_scale=0.0,
    serve_spawn_x=SERVE_SPAWN_X, serve_receiver_x=SERVE_SPAWN_X, serve_spawn_y=SERVE_SPAWN_Y,
)
_stage["curriculum_plan"].append({
    "name": "course_serve",
    "serve": True,
    "serve_weight": 1.0,
    "serve_absolute": True,
    "shots": [],
    "gate_return": 0.0,
    "gate_fall": 0.12,
    "gate_serve": 0.60,
    "interception_speed": 1.80,
})
_stage["weights"].update(
    win_loss=24.0, landing=5.0, plan_footwork=4.0, plan_swing=6.0, fall=-6.0, termination=0.0,
    verified_return=7.0, serve_success=4.0, serve_legal=6.0,
    serve_ball_velocity=15.0, serve_contact_swing=20.0,
)
_STAGE_PRESETS["planned_match"] = _stage


def apply_stage(
    cfg: DualAgentBadmintonEnvCfg, stage: str, *, planned_rewards: str = "outcome"
) -> DualAgentBadmintonEnvCfg:
    """Apply a curriculum preset to an environment config in place.

    Besides the reward weights this also moves the two players to the stance the
    stage assumes (a server stands near the short service line, a receiver waits
    at mid-court) and keeps the opening drop in front of the serving stance.
    """
    if stage not in _STAGE_PRESETS:
        raise ValueError(f"Unknown stage {stage!r}; expected one of {STAGES}")
    preset = _STAGE_PRESETS[stage]
    cfg.stage = stage
    cfg.shuttle_active = preset["shuttle_active"]
    cfg.shuttle_mode_probs = preset["modes"]
    cfg.feed_style = preset.get("feed_style", "drop")
    cfg.coop = preset["coop"]
    cfg.fall_termination = preset["fall_termination"]
    cfg.episode_length_s = preset["episode"]
    cfg.single_side = bool(preset.get("single_side", False))
    cfg.freeze_passive = bool(preset.get("freeze_passive", False))
    cfg.passive_action_scale = float(preset.get("passive_action_scale", 0.0))
    cfg.bench_passive = bool(preset.get("bench_passive", True))
    cfg.rally_targets = bool(preset.get("rally_targets", False))
    cfg.planned_interception = bool(preset.get("planned_interception", False))
    cfg.planned_outcome_rewards = cfg.planned_interception and planned_rewards != "legacy"
    cfg.planned_dense_rewards = cfg.planned_interception and planned_rewards == "dense"
    cfg.opponent_invariant_actor = cfg.planned_interception
    if cfg.planned_outcome_rewards:
        # A training time cap is a terminal draw. Leave its terminal
        # potential at zero and suppress the runner's timeout bootstrap.
        cfg.is_finite_horizon = True
    cfg.interception_spawn_assist = bool(preset.get("interception_spawn_assist", False))
    outcome_terms = {
        "planned_progress": (agent_planned_progress, 1.0),
        "planned_point": (agent_planned_point, 24.0),
        "planned_opening": (agent_planned_opening, 12.0),
        "planned_first_fall": (agent_planned_first_fall, -3.0),
    }
    for side, (observations, rewards) in enumerate(
        ((cfg.observations.player_0, cfg.rewards), (cfg.observations.player_1, cfg.player_1_rewards))
    ):
        if cfg.planned_interception:
            asset = SceneEntityCfg(f"robot_{side}")
            observations.interception_plan = ObsTerm(func=mdp.interception_plan_observation, params={"side": side})
            rewards.plan_footwork = RewTerm(
                func=mdp.agent_interception_footwork, weight=0.0, params={"side": side, "asset_cfg": asset}
            )
            rewards.plan_swing = RewTerm(func=mdp.agent_interception_swing, weight=0.0, params={"side": side})
            rewards.plan_recovery = RewTerm(
                func=mdp.agent_interception_recovery, weight=0.0, params={"side": side, "asset_cfg": asset}
            )
            rewards.verified_return = RewTerm(
                func=mdp.agent_verified_return, weight=0.0,
                params={"side": side, "placement_weight": 0.6 if stage == "planned_match" else 0.0},
            )
        else:
            for group, names in (
                (observations, ("interception_plan",)),
                (rewards, ("plan_footwork", "plan_swing", "plan_recovery", "verified_return")),
            ):
                for name in names:
                    if hasattr(group, name):
                        delattr(group, name)
        for name, (function, weight) in outcome_terms.items():
            if cfg.planned_outcome_rewards:
                setattr(rewards, name, RewTerm(func=function, weight=weight, params={"side": side}))
            elif hasattr(rewards, name):
                delattr(rewards, name)
    cfg.legal_return_gate = bool(preset.get("legal_return_gate", False))
    cfg.footwork_return_gate = bool(preset.get("footwork_return_gate", False))
    cfg.passive_x = float(preset.get("passive_x", cfg.passive_x))
    cfg.serve_spawn_x = tuple(preset.get("serve_spawn_x", cfg.serve_spawn_x))
    cfg.serve_receiver_x = tuple(preset.get("serve_receiver_x", cfg.serve_receiver_x))
    cfg.serve_spawn_y = tuple(preset.get("serve_spawn_y", cfg.serve_spawn_y))
    cfg.serve_yaw = float(preset.get("serve_yaw", 0.0))
    cfg.drag_randomization_scale = float(
        preset.get("drag_randomization_scale", cfg.drag_randomization_scale)
    )
    cfg.run_speed_target = float(preset.get("run_speed_target", cfg.run_speed_target))
    cfg.launch_speed_range = preset["speed"]
    cfg.launch_elevation_range = preset["elevation"]
    cfg.launch_x_range = tuple(preset.get("launch_x", (4.4, 6.0)))
    cfg.launch_target_x = tuple(preset.get("target_x", (-3.6, -2.0)))
    cfg.launch_y_limit = float(preset.get("y_limit", 2.0))
    cfg.launch_target_x_max = tuple(preset.get("target_x_max", cfg.launch_target_x))
    cfg.launch_y_limit_max = float(preset.get("y_limit_max", cfg.launch_y_limit))
    cfg.process_reward_cap = int(preset.get("process_reward_cap", 0))
    cfg.serve_hold_bias = float(preset.get("serve_hold_bias", 0.0))
    cfg.serve_hold_anneal_steps = int(preset.get("serve_hold_anneal_steps", 0))
    cfg.serve_windup_offsets = preset.get("serve_windup_offsets")
    cfg.serve_windup_z = float(preset.get("serve_windup_z", cfg.serve_windup_z))
    cfg.serve_prior_low = float(preset.get("serve_prior_low", cfg.serve_prior_low))
    cfg.serve_sweep_offsets = preset.get("serve_sweep_offsets")
    cfg.serve_leg_bias = float(preset.get("serve_leg_bias", 0.0))
    cfg.serve_prior_free_waist = bool(preset.get("serve_prior_free_waist", False))
    cfg.serve_push = float(preset.get("serve_push", 0.0))
    cfg.serve_push_hi = float(preset.get("serve_push_hi", cfg.serve_push_hi))
    cfg.curriculum_enabled = bool(preset.get("curriculum", False))
    cfg.curriculum_unlock_all = bool(preset.get("curriculum_unlock_all", False))
    cfg.curriculum_return_targets = tuple(
        preset.get("curriculum_return_targets", cfg.curriculum_return_targets)
    )
    cfg.curriculum_fall_targets = tuple(
        preset.get("curriculum_fall_targets", cfg.curriculum_fall_targets)
    )
    cfg.curriculum_return_target = float(
        preset.get("curriculum_return", cfg.curriculum_return_targets[0])
    )
    cfg.curriculum_fall_target = float(
        preset.get("curriculum_fall", cfg.curriculum_fall_targets[0])
    )
    cfg.curriculum_window = int(preset.get("curriculum_window", cfg.curriculum_window))
    if cfg.planned_outcome_rewards:
        cfg.curriculum_window = 2048
    cfg.curriculum_hits_target = float(
        preset.get("curriculum_hits_target", cfg.curriculum_hits_target)
    )
    cfg.curriculum_replay_current = float(
        preset.get("replay_current", cfg.curriculum_replay_current)
    )
    cfg.curriculum_replay_previous = float(
        preset.get("replay_previous", cfg.curriculum_replay_previous)
    )
    cfg.curriculum_replay_older = float(
        preset.get("replay_older", cfg.curriculum_replay_older)
    )
    cfg.curriculum_speed_step = float(preset.get("curriculum_speed_step", cfg.curriculum_speed_step))
    cfg.curriculum_x_step = float(preset.get("curriculum_x_step", cfg.curriculum_x_step))
    cfg.curriculum_y_step = float(preset.get("curriculum_y_step", cfg.curriculum_y_step))
    cfg.curriculum_speed_max = tuple(preset.get("curriculum_speed_max", cfg.curriculum_speed_max))
    cfg.curriculum_launch_x_step = float(
        preset.get("curriculum_launch_x_step", cfg.curriculum_launch_x_step)
    )
    cfg.curriculum_launch_x_max = tuple(
        preset.get("curriculum_launch_x_max", cfg.curriculum_launch_x_max)
    )
    plan = preset.get("curriculum_plan")
    cfg.curriculum_plan = copy.deepcopy(plan) if plan else None
    if cfg.curriculum_plan and cfg.curriculum_enabled:
        level = cfg.curriculum_plan[0]
        print(
            f"[STAGE] curriculum plan: {len(cfg.curriculum_plan)} levels, "
            f"start={level['name']} shots={[item['type'] for item in level['shots']]}",
            flush=True,
        )
    weights = preset["weights"]
    for rewards in (cfg.rewards, cfg.player_1_rewards):
        if cfg.planned_outcome_rewards:
            weights = dict.fromkeys(
                (name for name, term in vars(rewards).items() if isinstance(term, RewTerm) and name not in outcome_terms),
                0.0,
            )
            weights.update(action_rate=-0.025, joint_limit=-0.5, racket_ground=-0.75, foot_slip=-0.05)
        for name, weight in weights.items():
            getattr(rewards, name).weight = weight
        # Phase 1.5 terms must not leak into stages whose preset predates them:
        # stage switching keeps the previous weight unless it is reset here.
        for name in ("body_at_contact", "early_arrival", "intercept_body", "net_racket_track", "net_low_contact", "net_soft_lift", "net_no_cross", "serve_center", "serve_floor", "serve_high", "serve_contact_high", "serve_contact_power", "serve_windup", "serve_ball_velocity", "serve_contact_center", "serve_racket_speed", "serve_stall", "serve_track_cost", "serve_contact_swing", "serve_level"):
            if name not in preset["weights"]:
                getattr(rewards, name).weight = 0.0
    # ``single_side`` keeps BOTH reward managers at the preset weights.  The
    # active side is chosen per episode (the ball-machine receiver is side 0 or
    # side 1 with equal probability), and DualAgentBadmintonEnv.step() masks
    # ``agent_reward_buf`` with ``sides == active_side``.  Zeroing player 1's
    # manager here used to leave every side-1 opening with no reward at all
    # while the passive action was also overwritten, so half of the shared
    # policy's samples had a zero target.

    spawn_low, spawn_high = preset["spawn_x"]
    spawn_y = tuple(preset.get("spawn_y", cfg.spawn_y_range))
    if cfg.curriculum_plan:
        # A staged plan owns the spawn envelope; level 0 is the starting one and
        # later levels widen it (see ``_apply_curriculum_level``).
        first = cfg.curriculum_plan[0]
        spawn_low, spawn_high = tuple(first.get("spawn_x", (spawn_low, spawn_high)))
        spawn_y = tuple(first.get("spawn_y", spawn_y))
    cfg.spawn_x_range = (spawn_low, spawn_high)
    cfg.spawn_y_range = spawn_y
    drop_x, drop_z = preset["drop"]
    cfg.drop_position_xz = (drop_x, drop_z)
    cfg.events.reset_player_0_root.params["pose_range"]["x"] = (spawn_low, spawn_high)
    cfg.events.reset_player_1_root.params["pose_range"]["x"] = (-spawn_high, -spawn_low)
    cfg.events.reset_player_0_root.params["pose_range"]["y"] = spawn_y
    cfg.events.reset_player_1_root.params["pose_range"]["y"] = (-spawn_y[1], -spawn_y[0])
    cfg.events.reset_shuttle_state.params["canonical_position"] = (drop_x, 0.0, drop_z)
    print(
        f"[STAGE] {stage}: spawn_x=({spawn_low:+.2f},{spawn_high:+.2f}) "
        f"spawn_y=({spawn_y[0]:+.2f},{spawn_y[1]:+.2f}) drop=({drop_x:+.2f},z={drop_z:.2f}) "
        f"speed={preset['speed']} elev={preset['elevation']} "
        f"machine_x=({cfg.launch_x_range[0]:.2f},{cfg.launch_x_range[1]:.2f}) "
        f"land_box=({cfg.launch_target_x[0]:+.2f},{cfg.launch_target_x[1]:+.2f})|y|<={cfg.launch_y_limit:.2f}",
        flush=True,
    )
    return cfg
