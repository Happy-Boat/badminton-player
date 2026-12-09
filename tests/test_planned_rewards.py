"""Test the planned reward contracts without starting Isaac Sim."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

PROJECT = Path(__file__).resolve().parents[1]
TASK = next((PROJECT / "source").rglob("shared_policy_wrapper.py")).parent


@pytest.fixture(scope="module")
def rewards():
    package = ModuleType("test_badminton_mdp")
    package.__path__ = [str(TASK / "mdp")]
    sys.modules[package.__name__] = package
    from test_badminton_mdp import planned_rewards

    return planned_rewards


def test_discounted_progress_telescopes_across_plan_switches_and_reset(rewards):
    gamma = 0.995
    trace = torch.tensor([[1.0, 2.0], [4.0, 0.50], [1.0, 3.0], [0.0, 8.0], [24.0, 24.0]])
    # Side 0 follows a replan and times out. Side 1 switches into recovery
    # and then completes an opening drill. The terminal candidate is ignored.
    value = torch.tensor([0.4, 1.2])
    total = torch.zeros_like(value)
    for index, candidate in enumerate(trace):
        done = torch.full((2,), index == len(trace) - 1)
        gain, value = rewards.potential_transition(value, candidate, done, gamma)
        total += gamma**index * gain
    torch.testing.assert_close(total, torch.tensor([-0.4, -1.2]), rtol=1e-5, atol=2e-6)
    torch.testing.assert_close(value, torch.zeros(2))


def test_promotion_window_retains_rare_shot_and_serve_evidence(rewards):
    from test_badminton_mdp.practice import promotion_window_ready

    assert not promotion_window_ready(2048, 2048, torch.tensor([1800, 110]), 145, True)
    assert not promotion_window_ready(2200, 2048, torch.tensor([1850, 130]), 97, True)
    assert promotion_window_ready(2320, 2048, torch.tensor([1900, 154]), 145, True)
    assert promotion_window_ready(2048, 2048, torch.tensor([], dtype=torch.long), 2048, True)
    assert promotion_window_ready(2048, 2048, torch.tensor([1800, 140]), 0, False)


def test_stance_swing_and_reach_are_distinct_signals(rewards):
    root = torch.tensor([[-3.0, 0.0, 0.7], [-1.0, 0.0, 0.7], [-3.0, 0.0, 0.7], [-3.0, 0.0, 0.7]])
    contact = torch.tensor([[-2.55, 0.0, 1.2]]).expand_as(root)
    stance = torch.tensor([[-3.0, 0.0]]).expand((4, 2))
    racket = contact.clone()
    racket[1, 0] += 2.0
    value = rewards.interception_potential(
        root, torch.zeros_like(root), racket, torch.ones_like(racket), stance, contact, stance,
        torch.full((4,), 0.10), torch.tensor([0.20, 0.20, -1.0, 0.20]),
        torch.ones(4, dtype=torch.bool), torch.ones(4, dtype=torch.bool), torch.zeros(4, dtype=torch.bool),
        torch.tensor([False, False, False, True]), 0,
    )
    assert 1.0 >= value[0] > value[1] > 0.0
    torch.testing.assert_close(value[2:], torch.zeros(2))


def test_point_and_opening_credit_are_exclusive_and_one_sided(rewards):
    # Three official points followed by a successful serve, a successful
    # return, and a receiver missing its only planned opening.
    n = 6
    env = SimpleNamespace(
        cfg=SimpleNamespace(stage="planned_match"),
        step_dt=0.02,
        rally_winner=torch.tensor([0, 1, -1, 1, 0, -1]),
        rally_just_resolved=torch.tensor([True, True, False, True, True, False]),
        _shuttle_level=torch.tensor([0, 1, 1, -1, -1, -1]),
        serve_active=torch.tensor([False, True, True, True, False, False]),
        verified_serve_event=torch.tensor([[False, False], [False, True], [False, False], [False, True],
                                           [False, False], [False, False]]),
        opening_return_event=torch.tensor([[True, False], [False, False], [True, False], [False, False],
                                            [True, False], [False, False]]),
        verified_serve=torch.tensor([False, True, False, True, False, False]),
        opening_return=torch.tensor([True, False, True, False, True, False]),
        opening_reachable=torch.ones(n, dtype=torch.bool),
        serve_server=torch.tensor([-1, 1, 1, 1, -1, -1]),
        initial_hitter=torch.zeros(n, dtype=torch.long),
        reset_buf=torch.ones(n, dtype=torch.bool),
    )
    for side in (0, 1):
        point = rewards.agent_planned_point(env, side) * env.step_dt
        strike = rewards.agent_planned_opening(env, side) * env.step_dt
        sign = 1 - 2 * side
        torch.testing.assert_close(point, torch.tensor([sign, -sign, 0, 0, 0, 0]).float())
        expected = torch.tensor([0, 0, 0, 0, 1.0, -0.15] if side == 0 else [0, 0, 0, 1., 0, 0])
        torch.testing.assert_close(strike, expected)
    env.opening_reachable[-1] = False
    assert rewards.agent_planned_opening(env, 0)[-1] == 0
    env.cfg.stage = "planned_receive"
    torch.testing.assert_close(rewards.agent_planned_point(env, 0), torch.zeros(n))


def test_frozen_pool_holds_roles_until_reset_and_credits_only_the_learner(tmp_path):
    pytest.importorskip("gymnasium")
    pytest.importorskip("tensordict")
    pytest.importorskip("rsl_rl.env")
    package = ModuleType("test_badminton_task")
    package.__path__ = [str(TASK)]
    sys.modules[package.__name__] = package
    module = importlib.import_module(f"{package.__name__}.shared_policy_wrapper")

    class Court:
        device = torch.device("cpu")
        num_envs = 3
        single_agent_action_dim = 2
        max_episode_length = 100
        cfg = SimpleNamespace(is_finite_horizon=True, opponent_invariant_actor=True)
        action_manager = SimpleNamespace(get_term=lambda name: SimpleNamespace(_joint_names=("Hip", "Arm")))
        serve_active = torch.tensor([False, True, False])
        serve_server = torch.tensor([-1, 1, -1])
        initial_hitter = torch.tensor([1, 0, 0])
        _shuttle_level = torch.tensor([-1, -1, 2])
        agent_reward_buf = torch.tensor([[3., 4.], [5., 6.], [7., 8.]])
        obs = {
            "player_0": torch.full((3, 132), -1.0),
            "player_1": torch.full((3, 132), +1.0),
            "critic_0": torch.zeros((3, 5)),
            "critic_1": torch.zeros((3, 5)),
        }

        @property
        def unwrapped(self):
            return self

        def reset(self):
            return self.obs, {}

        def step(self, actions):
            self.actions = actions
            return self.obs, None, torch.tensor([False, True, False]), torch.zeros(3, dtype=torch.bool), {}

    paths = []
    for width, bias in ((124, -0.4), (132, 0.7)):
        net = torch.nn.Linear(width, 2)
        with torch.no_grad():
            net.weight.zero_()
            net.weight[:, 13] = 0.1
            net.bias.fill_(bias)
        path = tmp_path / f"policy{width}.pt"
        torch.jit.trace(net.eval(), torch.zeros(1, width)).save(str(path))
        paths.append(str(path))

    court = Court()
    wrapper = module.FrozenOpponentVecEnvWrapper(court, paths)
    assert wrapper._opponent_widths == [124, 132]
    assert wrapper.learner_side[:2].tolist() == [1, 1]
    wrapper._opponent_index[:] = torch.tensor([0, 1, 0])
    old_side = wrapper.learner_side.clone()
    old_opponent = wrapper._opponent_index.clone()
    obs, reward, done, extras = wrapper.step(torch.full((3, 2), 0.15))

    actions = court.actions.view(3, 2, 2)
    rows = torch.arange(3)
    torch.testing.assert_close(actions[rows, old_side], torch.full((3, 2), 0.15))
    for row, index in enumerate(old_opponent.tolist()):
        rival_input = court.obs[f"player_{1 - old_side[row]}"][row:row + 1, :wrapper._opponent_widths[index]]
        torch.testing.assert_close(actions[row, 1 - old_side[row]], wrapper.opponents[index](rival_input)[0])
    torch.testing.assert_close(reward, court.agent_reward_buf[rows, old_side])
    torch.testing.assert_close(wrapper.learner_side[done == 0], old_side[done == 0])
    torch.testing.assert_close(wrapper._opponent_index[done == 0], old_opponent[done == 0])
    assert wrapper.learner_side[1] == 1
    assert obs["policy"].shape == (3, 132)
    assert obs["critic"].shape == (3, 137)
    assert "time_outs" not in extras
    raw_learner = wrapper._select(court.obs, wrapper.learner_side, "player_")
    torch.testing.assert_close(obs["critic"][:, :132], raw_learner)
    torch.testing.assert_close(obs["policy"], wrapper.actor_inputs(raw_learner))

    shared = module.SharedPolicyVecEnvWrapper(court)
    shared_obs, _ = shared.reset()
    raw_players = torch.cat((court.obs["player_0"], court.obs["player_1"]))
    torch.testing.assert_close(shared_obs["critic"][:, :132], raw_players)
    torch.testing.assert_close(shared_obs["policy"], shared.actor_inputs(raw_players))

    # After a valid own serve its phase flag clears and the exact same
    # learner seat hands control to the frozen rally partner.
    split = module.FrozenOpponentVecEnvWrapper(court, paths, specialist="serve", partner_checkpoint=paths[0])
    split.learner_side[:] = torch.tensor([0, 1, 0])
    court.obs["player_0"][:, 120:122] = 0.0
    court.obs["player_1"][:, 120:122] = 0.0
    court.obs["player_0"][0, 120:122] = 1.0
    initial_side = split.learner_side.clone()
    initial = split._agent_obs(court.obs)
    assert initial["specialist_active"].squeeze(-1).tolist() == [True, False, False]
    split.step(torch.full((3, 2), 0.15))
    dispatched = court.actions.view(3, 2, 2)[rows, initial_side]
    torch.testing.assert_close(dispatched[0], torch.full((2,), 0.15))
    torch.testing.assert_close(dispatched[1:], torch.tensor([[-0.3, -0.3], [-0.5, -0.5]]))
    court.obs["player_0"][0, 121] = 0.0
    assert not split._agent_obs(court.obs)["specialist_active"][0].item()

def test_signed_flight_score_uses_actual_net_clearance_and_airborne_bounds(rewards):
    from test_badminton_mdp.outgoing import outgoing_quality

    # The linear fixtures cross the net, then finish on or off the far half.
    # The last row is already across the net when the prediction starts.
    states = torch.tensor([
        [[1.0, 0.0, 2.2], [1.0, 0.0, 1.2], [1.0, 2.3, 2.2], [1.0, 0.0, 2.2], [-0.5, 0.0, 1.8]],
        [[-1.0, 0.0, 2.0], [-1.0, 0.0, 1.0], [-1.0, 2.5, 2.0], [1.3, 0.0, 1.6], [-1.0, 0.0, 1.2]],
        [[-3.0, 0.0, 0.0], [-3.0, 0.0, 0.0], [-3.0, 3.1, 0.0], [1.5, 0.0, 0.0], [-2.0, 0.0, 0.0]],
        [[-9.0, 0.0, -1.0], [-9.0, 0.0, -1.0], [-9.0, 4.0, -1.0], [2.0, 0.0, -1.0], [-9.0, 0.0, -1.0]],
    ])
    quality = outgoing_quality(
        states, torch.tensor([False, False, False, False, True]),
        half_length=6.70, half_width=2.59, net_center=1.524, net_edge=1.55, net_half_width=3.05,
    )
    assert (quality > 0).tolist() == [True, False, False, False, True]
    assert bool((quality.abs() <= 1).all())


def test_dense_hit_direction_pays_immediately_and_settles_without_extra_return(rewards):
    gamma = 0.995
    previous = torch.tensor([7.0, 7.0])
    initial = previous.clone()
    carry = torch.zeros_like(previous)
    both = torch.tensor([True, True])
    quality = torch.tensor([0.85, -0.85])
    cumulative = torch.zeros_like(previous)
    for step in range(24):
        tag = both if step == 0 else ~both
        candidate, carry = rewards.outgoing_potential(
            torch.full_like(previous, 2.0), previous, carry, both, tag, quality, both, 0.02,
        )
        delta, previous = rewards.potential_transition(previous, candidate, both if step == 23 else ~both, gamma)
        if step == 0:
            assert delta[0] > 0.0 > delta[1]
        cumulative += gamma**step * delta
    torch.testing.assert_close(cumulative, -initial, atol=2e-6, rtol=1e-6)
