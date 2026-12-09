"""Check expert routing and a full RSL-RL rollout without Isaac Sim."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


def test_opening_teachers_support_both_checkpoint_formats_and_keep_ppo_on_policy(tmp_path, monkeypatch):
    runners = pytest.importorskip("rsl_rl.runners")
    modules = pytest.importorskip("rsl_rl.modules")
    tensordict = pytest.importorskip("tensordict")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts" / "rsl_rl"))
    from skill_transfer import OpeningSkillTransfer, opening_teacher_masks

    torch.manual_seed(23)

    class Courts:
        num_envs = 8
        num_actions = 2
        device = "cpu"
        unwrapped = SimpleNamespace(
            next_hitter=torch.tensor([0, 1, 1, 0]),
            last_hitter=torch.tensor([-1, 0, 0, 1]),
            initial_hitter=torch.tensor([1, 1, 1, 0]),
            serve_server=torch.tensor([0, -1, 0, -1]),
            serve_active=torch.tensor([True, False, True, False]),
            serve_pending=torch.tensor([True, False, False, False]),
            rally_resolved=torch.zeros(4, dtype=torch.bool),
            _shuttle_shot=torch.tensor([-1, 1, -1, 2]),
            contact_practice=torch.tensor([False, False, False, True]),
            hit_count=torch.zeros(4, 2, dtype=torch.long),
            _currently_fallen=torch.zeros(4, 2, dtype=torch.bool),
        )

        def get_observations(self):
            actor = torch.zeros(self.num_envs, 132)
            actor[0, 0], actor[5, 0] = 1.0, -1.0
            raw = actor.clone()
            raw[[0, 5], 13] = 2.0
            return tensordict.TensorDict({"policy": actor, "critic": raw}, batch_size=[self.num_envs])

        def step(self, actions):
            if not hasattr(self, "first_actions"):
                self.first_actions = actions.clone()
            return self.get_observations(), torch.zeros(self.num_envs), torch.zeros(self.num_envs, dtype=torch.long), {}

    courts = Courts()
    masks = opening_teacher_masks(courts.unwrapped)
    assert masks["serve"].nonzero().flatten().tolist() == [0]
    assert masks["receive"].nonzero().flatten().tolist() == [5]
    pool_masks = opening_teacher_masks(courts.unwrapped, torch.tensor([1, 1, 0, 0]))
    assert pool_masks["serve"].sum() == 0
    assert pool_masks["receive"].nonzero().flatten().tolist() == [1]

    serve_path = tmp_path / "serve_native.pt"
    x = torch.zeros(1, 124)
    native = modules.ActorCritic(
        tensordict.TensorDict({"policy": x, "critic": x}, batch_size=[1]),
        {"policy": ["policy"], "critic": ["critic"]},
        2, actor_hidden_dims=[8], critic_hidden_dims=[8],
    )
    with torch.no_grad():
        for param in native.actor.parameters():
            param.zero_()
        native.actor[-1].bias.fill_(1.2)
    torch.save({"model_state_dict": native.state_dict()}, serve_path)

    receive_path = tmp_path / "receive_script.pt"
    receive = torch.nn.Linear(132, 2)
    with torch.no_grad():
        receive.weight.zero_()
        receive.weight[:, 13].fill_(-0.4)
        receive.bias.fill_(-0.4)
    torch.jit.trace(receive, torch.zeros(1, 132)).save(str(receive_path))

    runner = runners.OnPolicyRunner(courts, {
        "algorithm": {
            "class_name": "PPO", "num_learning_epochs": 1, "num_mini_batches": 1,
            "learning_rate": 0.025, "schedule": "fixed", "entropy_coef": 0.0,
        },
        "policy": {"class_name": "ActorCritic", "actor_hidden_dims": [8], "critic_hidden_dims": [8]},
        "obs_groups": {"policy": ["policy"], "critic": ["critic"]},
        "num_steps_per_env": 4,
        "save_interval": 100,
    }, log_dir=str(tmp_path / "run"))
    with torch.no_grad():
        for param in runner.alg.policy.critic.parameters():
            param.zero_()

    transfer = OpeningSkillTransfer(runner, {"serve": serve_path, "receive": receive_path}, 12, "elu", 2.0)
    assert {role: width for role, (_, width) in transfer.teachers.items()} == {"serve": 124, "receive": 132}
    transfer.attach()
    sample = courts.get_observations()
    targets = torch.tensor([[1.2, 1.2], [-1.2, -1.2]])
    with torch.no_grad():
        before = runner.alg.policy.act_inference(sample)[[0, 5]]
    runner.learn(13)
    with torch.no_grad():
        after = runner.alg.policy.act_inference(sample)[[0, 5]]
    assert ((after - targets).square().mean(dim=-1) < (before - targets).square().mean(dim=-1)).all()
    assert not torch.equal(courts.first_actions[[0, 5]], targets)
    assert transfer.completed == 12
    assert all(not frames for frames in transfer.frames.values())
    assert all(torch.count_nonzero(p) == 0 for p in runner.alg.policy.critic.parameters())
