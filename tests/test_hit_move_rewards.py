from types import SimpleNamespace

from isaaclab.app import AppLauncher

app_launcher = AppLauncher(headless=True)
simulation_app = app_launcher.app

import pytest
import torch
from isaaclab.managers import SceneEntityCfg

from badmintonlab_game.tasks.manager_based.badmintonlab_game.dual_agent_env import _move_toward
from badmintonlab_game.tasks.manager_based.badmintonlab_game.mdp import rewards
from badmintonlab_game.tasks.manager_based.badmintonlab_game.mdp.shuttle import (
    GRAVITY,
    NOMINAL_DRAG_K,
    NOMINAL_MASS,
    _classify_launch,
    _sample_canonical,
    estimate_drag_k,
)


class _Scene(dict):
    def __init__(self, robots, env_origins):
        super().__init__(robots)
        self.env_origins = env_origins


def _robot(heights):
    count = len(heights)
    quats = torch.zeros((count, 4))
    quats[:, 0] = 1.0
    return SimpleNamespace(
        data=SimpleNamespace(
            root_pos_w=torch.tensor([[0.0, 0.0, height] for height in heights]),
            root_quat_w=quats,
        )
    )


def _termination_env(fall_termination=True):
    robots = {
        "robot_0": _robot([0.3, 0.8, 0.3, 0.8]),
        "robot_1": _robot([0.8, 0.3, 0.3, 0.8]),
    }
    return SimpleNamespace(
        num_envs=4,
        device=torch.device("cpu"),
        cfg=SimpleNamespace(fall_termination=fall_termination),
        scene=_Scene(robots, torch.zeros((4, 3))),
        env_origins=torch.zeros((4, 3)),
        reset_terminated=torch.tensor([True, True, True, False]),
        rally_just_resolved=torch.ones(4, dtype=torch.bool),
        step_dt=0.02,
    )


@pytest.mark.parametrize(
    ("side", "expected"),
    [
        (0, torch.tensor([-100.0, 0.0, -100.0, 0.0])),
        (1, torch.tensor([0.0, -100.0, -100.0, 0.0])),
    ],
)
def test_termination_penalty_is_per_side_and_not_dt_scaled(side, expected):
    env = _termination_env()
    value = rewards.agent_termination_penalty(env, SceneEntityCfg(f"robot_{side}"))
    episode_contribution = value * -100.0 * env.step_dt
    torch.testing.assert_close(episode_contribution, expected)


def test_termination_penalty_ignores_timeout_and_disabled_fall_termination():
    env = _termination_env(fall_termination=False)
    value = rewards.agent_termination_penalty(env, SceneEntityCfg("robot_0"))
    torch.testing.assert_close(value, torch.zeros(4))


def test_rally_resolution_without_fall_is_not_penalized():
    env = _termination_env()
    env.scene["robot_0"] = _robot([0.8] * 4)
    env.reset_terminated[:] = True
    value = rewards.agent_termination_penalty(env, SceneEntityCfg("robot_0"))
    torch.testing.assert_close(value, torch.zeros(4))


def _movement_env():
    root_pos = torch.tensor([[-3.0, 0.0, 0.8]])
    quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    robot = SimpleNamespace(
        data=SimpleNamespace(
            root_pos_w=root_pos,
            root_quat_w=quat,
            root_lin_vel_w=torch.tensor([[1.0, 0.0, 0.0]]),
        )
    )
    return SimpleNamespace(
        scene=_Scene({"robot_0": robot}, torch.zeros((1, 3))),
        env_origins=torch.zeros((1, 3)),
        _intercept_target=torch.tensor([[-2.0, 0.0]]),
        initial_hitter=torch.tensor([0]),
        hit_count=torch.zeros((1, 2), dtype=torch.long),
        rally_resolved=torch.zeros(1, dtype=torch.bool),
        _landing_phi=torch.zeros((1, 2)),
        _landing_active=torch.zeros((1, 2), dtype=torch.bool),
        step_dt=0.02,
    )


@pytest.mark.parametrize(
    "reward_fn",
    [
        rewards.agent_landing_potential,
        rewards.agent_move_to_target,
        rewards.agent_sprint_to_target,
    ],
)
def test_movement_rewards_stop_after_first_hit_only_when_requested(reward_fn):
    env = _movement_env()
    cfg = SceneEntityCfg("robot_0")
    common = {"asset_cfg": cfg, "side": 0}

    reward_fn(env, **common, stop_after_first_hit=True)
    before = reward_fn(env, **common, stop_after_first_hit=True)
    assert before.abs().sum() > 0

    env.hit_count[0, 0] = 1
    stopped = reward_fn(env, **common, stop_after_first_hit=True)
    reward_fn(env, **common, stop_after_first_hit=False)
    legacy = reward_fn(env, **common, stop_after_first_hit=False)
    torch.testing.assert_close(stopped, torch.zeros_like(stopped))
    assert legacy.abs().sum() > 0

    env.hit_count[0, 0] = 0
    restored = reward_fn(env, **common, stop_after_first_hit=True)
    assert restored.abs().sum() > 0
    torch.testing.assert_close(
        reward_fn(env, asset_cfg=cfg, side=1, stop_after_first_hit=True),
        torch.zeros(1),
    )


@pytest.mark.parametrize(
    ("value", "target", "step", "expected"),
    [
        (-2.95, -3.2, 0.05, -3.0),
        (-2.55, -2.3, 0.05, -2.5),
        (-3.19, -3.2, 0.05, -3.2),
        (-2.31, -2.3, 0.05, -2.3),
        (-3.2, -3.2, 0.05, -3.2),
    ],
)
def test_move_toward_clamps_in_either_direction(value, target, step, expected):
    assert _move_toward(value, target, step) == pytest.approx(expected)


def test_drag_estimate_recovers_coefficient():
    torch.manual_seed(0)
    prev = torch.tensor([[8.0, 0.0, 3.0], [-1.0, 2.0, -4.0]])
    true_k = 0.0010
    dt = 0.005
    gravity = torch.tensor(GRAVITY)
    accel = gravity - (true_k / NOMINAL_MASS) * torch.linalg.norm(prev, dim=-1, keepdim=True) * prev
    curr = prev + dt * accel
    measured, valid = estimate_drag_k(prev, curr, dt, NOMINAL_MASS, NOMINAL_DRAG_K)
    assert bool(valid.all())
    torch.testing.assert_close(measured.squeeze(-1), torch.full((2,), true_k), atol=1e-6, rtol=0)


def test_drag_estimate_rejects_unmeasurable_steps():
    prev = torch.tensor([[0.5, 0.0, 0.0]])
    _, valid = estimate_drag_k(prev, prev.clone(), 0.005, NOMINAL_MASS, NOMINAL_DRAG_K)
    assert not bool(valid.any())
    # A motion that cannot be explained by the drag envelope is rejected.
    prev = torch.tensor([[8.0, 0.0, 3.0]])
    _, valid = estimate_drag_k(
        prev, prev + torch.tensor([[8.0, 0.0, 3.0]]), 0.005, NOMINAL_MASS, NOMINAL_DRAG_K
    )
    assert not bool(valid.any())


def test_strict_launch_pool_has_no_degraded_fallback():
    torch.manual_seed(0)
    device = torch.device("cpu")
    target_x = (-2.95, -2.55)
    y_limit = 0.25
    start, vel, landing, _intercept, fills = _sample_canonical(
        256,
        (14.0, 15.0),
        (36.0, 39.0),
        device,
        target_x=target_x,
        y_limit=y_limit,
        launch_x_range=(3.8, 4.2),
    )
    assert 0 < fills < 256
    drag = torch.full((256, 1), NOMINAL_DRAG_K)
    mass = torch.full((256, 1), NOMINAL_MASS)
    _, valid, replay_landing = _classify_launch(
        start, vel, drag, mass, 0.01, 300, target_x, y_limit
    )
    assert bool(valid.all())
    torch.testing.assert_close(replay_landing[:, :2], landing, atol=1e-5, rtol=0)


def pytest_sessionfinish(session, exitstatus):
    simulation_app.close()
