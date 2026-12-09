"""Verify the exported course interface and specialist-only PPO actions."""

from pathlib import Path

import pytest
import torch


def test_export_split_routes_each_row_and_preserves_both_specialists(tmp_path, monkeypatch):
    modules = pytest.importorskip("rsl_rl.modules")
    tensordict = pytest.importorskip("tensordict")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts" / "rsl_rl"))
    from export_split_policy import export_split

    serve_file = tmp_path / "serve.pt"
    rally_file = tmp_path / "rally.pt"
    output = tmp_path / "player.pt"
    serve = torch.nn.Linear(124, 23)
    with torch.no_grad():
        serve.weight.zero_()
        serve.weight[:, 0] = 0.25
        serve.bias.fill_(1.0)
    torch.jit.trace(serve, torch.zeros(1, 124)).save(str(serve_file))
    obs = tensordict.TensorDict({"policy": torch.zeros(1, 132), "critic": torch.zeros(1, 132)}, batch_size=[1])
    rally = modules.ActorCritic(
        obs, {"policy": ["policy"], "critic": ["critic"]}, 23, actor_hidden_dims=[8], critic_hidden_dims=[8],
    )
    with torch.no_grad():
        for parameter in rally.actor.parameters():
            parameter.zero_()
        rally.actor[-1].bias.fill_(-1.0)
    torch.save({"model_state_dict": rally.state_dict()}, rally_file)
    export_split(serve_file, rally_file, output)
    actor = torch.jit.load(str(output)).eval()
    raw = torch.zeros(5, 132)
    raw[:, 120:122] = torch.tensor([[1, 1], [0, 1], [1, 0], [0, 0], [1, 1]])
    raw[-1, 0] = 2.0
    with torch.no_grad():
        result = actor(raw)
        expected = torch.tensor([1.0, -1.0, -1.0, -1.0, 1.5])[:, None].expand(5, 23)
        torch.testing.assert_close(result, expected)
        torch.testing.assert_close(actor(raw[-1:]), expected[-1:])


def test_ppo_ignores_frozen_phase_actor_gradients_and_normalization(monkeypatch):
    modules = pytest.importorskip("rsl_rl.modules")
    algorithms = pytest.importorskip("rsl_rl.algorithms")
    tensordict = pytest.importorskip("tensordict")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts" / "rsl_rl"))
    from specialist_training import mask_inactive_policy_actions

    obs = tensordict.TensorDict({
        "policy": torch.tensor([[2.0, 4.0], [100.0, 200.0]]), "critic": torch.zeros(2, 2),
        "specialist_active": torch.tensor([[True], [False]]),
    }, batch_size=[2])
    policy = modules.ActorCritic(
        obs, {"policy": ["policy"], "critic": ["critic"]}, 3, actor_hidden_dims=[8], critic_hidden_dims=[8],
        actor_obs_normalization=True,
    )
    mask_inactive_policy_actions(policy)
    policy.update_normalization(obs)
    torch.testing.assert_close(policy.actor_obs_normalizer.mean, obs["policy"][0])
    order = torch.tensor([1, 0])
    actions = policy.act(obs[order])
    probs = policy.get_actions_log_prob(actions)
    assert actions[0].count_nonzero() == 0
    (probs[0] + policy.entropy[0]).backward()
    assert all(p.grad is None or p.grad.count_nonzero() == 0 for p in policy.actor.parameters())
    assert policy.std.grad.count_nonzero() == 0
    policy.zero_grad()
    actions = policy.act(obs[order])
    policy.get_actions_log_prob(actions)[1].backward()
    assert policy.actor[-1].bias.grad.count_nonzero() > 0

    # Exercise storage and shuffled PPO minibatches with the extra phase key.
    alg = algorithms.PPO(policy, num_learning_epochs=1, num_mini_batches=1)
    alg.init_storage("rl", 2, 2, obs, [3])
    with torch.inference_mode():
        alg.act(obs)
        alg.process_env_step(obs[order], torch.tensor([1.0, -1.0]), torch.zeros(2, dtype=torch.long), {})
        alg.act(obs[order])
        alg.process_env_step(obs, torch.tensor([-1.0, 1.0]), torch.ones(2, dtype=torch.long), {})
        alg.compute_returns(obs)
    assert all(torch.isfinite(torch.as_tensor(value)) for value in alg.update().values())
