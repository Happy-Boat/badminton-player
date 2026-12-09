"""CPU checks for trajectory planning and the course submission interface."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


generator = load_module("badminton_cfg_generator", ROOT / "tools" / "gen_player_cfg.py")
shuttle = load_module("badminton_shuttle", generator.PACKAGE_DIR / "mdp" / "shuttle.py")


def test_drag_integrator_tracks_fast_clear():
    pos = torch.tensor([[4.80, 0.0, 2.30]])
    vel = torch.tensor([[-32.0, 0.0, 25.0]])
    drag = torch.full((1, 1), shuttle.NOMINAL_DRAG_K)
    reference = shuttle.integrate(pos, vel, drag, shuttle.NOMINAL_MASS, 0.001, 2000)[::50]
    old = shuttle.integrate(pos, vel, drag, shuttle.NOMINAL_MASS, 0.05, 40)
    new = shuttle.predict_flight(pos, vel, drag, shuttle.NOMINAL_MASS, 0.05, 40)
    assert torch.linalg.vector_norm(new - reference, dim=-1).max() < 0.10
    assert torch.linalg.vector_norm(old - reference, dim=-1).max() > 1.0


def test_planner_observes_serve_height_and_net():
    pos = torch.tensor([[-2.55, 0.0, 2.20], [0.10, 0.0, 0.80], [-2.5, 0.0, 0.03]])
    vel = torch.tensor([[0.0, 0.0, 0.0], [-6.0, 0.0, 0.0], [-1.0, 0.0, -1.0]])
    root = torch.tensor([[-3.0, 0.2], [-3.0, 0.0], [-3.0, 0.0]])
    plan = shuttle.plan_intercept(
        pos, vel, root, torch.zeros_like(root), torch.full((3, 1), shuttle.NOMINAL_DRAG_K),
        serving=torch.tensor([True, False, False]), speed_limit=1.55,
    )
    assert plan.valid.tolist() == [True, False, False]
    assert 0.4 <= plan.contact[0, 2] <= 1.13
    assert plan.time[0] > 0
    torch.testing.assert_close(plan.stance[1:], root[1:])


def test_course_observation_matches_training_geometry():
    namespace = {"torch": torch}
    exec("from __future__ import annotations\n" + generator.portable_interception(), namespace)
    pos = torch.tensor([[4.5, 0.30, 2.20], [-4.5, -0.30, 2.20]])
    vel = torch.tensor([[-14.0, 0.60, 11.0], [14.0, -0.60, 11.0]])
    root = torch.tensor([[[-3.4, 0.1, 0.7], [3.3, 0.0, 0.7]], [[-3.3, 0.0, 0.7], [3.4, -0.1, 0.7]]])
    receiver = torch.tensor([0, 1])
    env = SimpleNamespace(
        scene={
            **{f"robot_{side}": SimpleNamespace(data=SimpleNamespace(
                root_pos_w=root[:, side], root_lin_vel_w=torch.zeros_like(root[:, side]),
            )) for side in (0, 1)},
            "shuttle": SimpleNamespace(data=SimpleNamespace(root_pos_w=pos, root_lin_vel_w=vel)),
        },
        next_hitter=receiver, last_hitter=1 - receiver, just_hit=torch.zeros((2, 2), dtype=torch.bool),
        _sim_step_counter=20, cfg=SimpleNamespace(decimation=20), step_dt=0.02,
        num_envs=2, device=torch.device("cpu"),
    )

    class Scene(dict):
        env_origins = torch.zeros(2, 3)

    env.scene = Scene(env.scene)
    plan = shuttle.plan_intercept_world(
        pos, vel, root[..., :2], torch.zeros_like(root[..., :2]), receiver,
        env.last_hitter, torch.full((2, 1), shuttle.NOMINAL_DRAG_K),
    )
    feature = namespace["interception_plan_observation"]
    observations = []
    for side in (0, 1):
        asset = SimpleNamespace(name=f"robot_{side}")
        actual = feature(env, asset, side)
        expected = shuttle.interception_features(
            root[:, side], side, receiver, plan.contact, plan.stance,
            plan.time, plan.budget - plan.travel, plan.valid,
        )
        torch.testing.assert_close(actual, expected)
        assert actual.shape == (2, 8)
        observations.append(actual)
    torch.testing.assert_close(observations[0][0], observations[1][1])
    env._sim_step_counter += 20
    updated = feature(env, SimpleNamespace(name="robot_0"), 0)
    torch.testing.assert_close(updated[0, 5], observations[0][0, 5] - 0.02)


def test_warm_start_actor_and_critic_and_torchscript_export(tmp_path):
    modules = pytest.importorskip("rsl_rl.modules")
    tensordict = pytest.importorskip("tensordict")
    common = load_module("badminton_runner_common", ROOT / "scripts" / "rsl_rl" / "common.py")
    export = load_module("badminton_export", ROOT / "scripts" / "rsl_rl" / "export_torchscript.py")

    def inputs(actor, critic):
        return tensordict.TensorDict({"policy": actor, "critic": critic}, batch_size=[actor.shape[0]])

    def policy(actor_dim, critic_dim):
        return modules.ActorCritic(
            inputs(torch.zeros(1, actor_dim), torch.zeros(1, critic_dim)),
            {"policy": ["policy"], "critic": ["critic"]}, 23,
            actor_obs_normalization=True, critic_obs_normalization=True, noise_std_type="log",
        )

    old = policy(124, 174)
    new = policy(132, 182)
    actor, critic = torch.randn(17, 124), torch.randn(17, 174)
    old.actor_obs_normalizer.update(actor * 2)
    old.critic_obs_normalizer.update(critic * 3)
    legacy_path = tmp_path / "legacy.pt"
    torch.save({"model_state_dict": old.state_dict()}, legacy_path)
    common.load_interception_warmstart(SimpleNamespace(alg=SimpleNamespace(policy=new)), legacy_path)

    extra = torch.randn(17, 8)
    extended_actor = torch.cat((actor, extra), dim=-1)
    old_input = inputs(actor, critic)
    new_input = inputs(extended_actor, torch.cat((critic[:, :124], extra, critic[:, 124:]), dim=-1))
    with torch.inference_mode():
        torch.testing.assert_close(old.act_inference(old_input), new.act_inference(new_input))
        torch.testing.assert_close(old.evaluate(old_input), new.evaluate(new_input))

    checkpoint = tmp_path / "planned.pt"
    scripted = tmp_path / "player.pt"
    torch.save({"model_state_dict": new.state_dict()}, checkpoint)
    export.export(checkpoint, scripted, "elu", 2.0)
    actor_ts = torch.jit.load(str(scripted))
    with torch.inference_mode():
        torch.testing.assert_close(actor_ts(extended_actor), new.act_inference(new_input).clamp(-2.0, 2.0))


def test_submission_mirror_preserves_legacy_observation_order():
    for side, name in enumerate(("player_cfg.py", "player1_cfg.py")):
        legacy = generator.render(side)
        planned = generator.render(side, planned=True)
        assert legacy == (generator.PACKAGE_DIR / name).read_text(encoding="utf-8")
        obs = planned.split("class ObsCfg(ObsGroup):", 1)[1]
        assert obs.index("match_flags = ObsTerm") < obs.index("interception_plan = ObsTerm")
        assert f'func=interception_plan_observation, params={{"asset_cfg": SceneEntityCfg("robot_{side}"), "side": {side}}}' in obs
        compile(planned, name, "exec")
