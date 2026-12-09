"""CPU checks for trajectory planning and the course submission interface."""

from __future__ import annotations
import __future__

import ast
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

    projection_module = load_module("test_actor_inputs", generator.PACKAGE_DIR / "actor_inputs.py")
    project = projection_module.OpponentInvariantObservation()
    raw = torch.zeros(2, 132)
    raw[:, 2:4] = root[:, 0, :2]
    raw[:, 11:16] = torch.tensor([-1.0, 0.0, 3.3, 0.0, 0.7])
    raw[:, 124:] = observations[0]

    rival = env.scene["robot_1"].data
    rival.root_pos_w = torch.tensor([[5.8, 2.0, 0.25], [5.8, 2.0, 0.25]])
    rival.root_lin_vel_w = torch.tensor([[1.5, 0.6, 0.0], [1.5, 0.6, 0.0]])
    env._sim_step_counter = 20
    env._student_interception_plan = None
    changed = raw.clone()
    changed[:, 11:16] = torch.tensor([0.0, -1.0, 5.8, 2.0, 0.25])
    changed[:, 124:] = feature(env, SimpleNamespace(name="robot_0"), 0)

    # Holding the ball and own state fixed, the old off-turn goal shifts.
    torch.testing.assert_close(raw[0, 124:], changed[0, 124:], atol=0, rtol=0)
    assert not torch.equal(raw[1, 124:126], changed[1, 124:126])
    torch.testing.assert_close(project(raw), project(changed), atol=0, rtol=0)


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
    assert common.load_interception_warmstart(SimpleNamespace(alg=SimpleNamespace(policy=new)), legacy_path)

    extra = torch.randn(17, 8)
    extended_actor = torch.cat((actor, extra), dim=-1)
    old_input = inputs(actor, critic)
    new_input = inputs(extended_actor, torch.cat((critic[:, :124], extra, critic[:, 124:]), dim=-1))
    with torch.inference_mode():
        torch.testing.assert_close(old.act_inference(old_input), new.act_inference(new_input))
        torch.testing.assert_close(old.evaluate(old_input), new.evaluate(new_input))

    with_new_critic = policy(132, 141)
    critic_initial = {name: param.clone() for name, param in with_new_critic.critic.state_dict().items()}
    assert not common.load_interception_warmstart(
        SimpleNamespace(alg=SimpleNamespace(policy=with_new_critic)), legacy_path
    )
    with torch.inference_mode():
        torch.testing.assert_close(old.act_inference(old_input), with_new_critic.act_inference(new_input))
    for name, param in with_new_critic.critic.state_dict().items():
        torch.testing.assert_close(critic_initial[name], param, rtol=0, atol=0)

    checkpoint = tmp_path / "planned.pt"
    scripted = tmp_path / "player.pt"
    torch.save({"model_state_dict": new.state_dict()}, checkpoint)
    export.export(checkpoint, scripted, "elu", 2.0, opponent_invariant=False)
    actor_ts = torch.jit.load(str(scripted))
    with torch.inference_mode():
        torch.testing.assert_close(actor_ts(extended_actor), new.act_inference(new_input).clamp(-2.0, 2.0))

    invariant_path = tmp_path / "player_invariant.pt"
    export.export(checkpoint, invariant_path, "elu", 2.0)
    invariant_actor = torch.jit.load(str(invariant_path))
    project = export.opponent_projection()
    raw = extended_actor.clone()
    raw[:, 131] = torch.arange(raw.shape[0]) % 2
    changed = raw.clone()
    changed[:, 11:16] = torch.randn_like(changed[:, 11:16]) * 20
    changed[changed[:, 131] == 0, 124:126] += 6.0
    assert not torch.equal(actor_ts(raw), actor_ts(changed))
    with torch.inference_mode():
        torch.testing.assert_close(invariant_actor(raw), invariant_actor(changed), rtol=0, atol=0)
        moved_shuttle = raw.clone()
        moved_shuttle[:, 5] += 1.5
        assert not torch.equal(invariant_actor(raw), invariant_actor(moved_shuttle))
        projected = project(raw)
        torch.testing.assert_close(
            invariant_actor(raw), new.act_inference(inputs(projected, new_input["critic"])).clamp(-2.0, 2.0)
        )
        torch.testing.assert_close(projected[:, :11], raw[:, :11], rtol=0, atol=0)
        torch.testing.assert_close(projected[:, 16:124], raw[:, 16:124], rtol=0, atol=0)
        torch.testing.assert_close(projected[::2, 124], (-3.35 - raw[::2, 2]).clamp(-7.0, 7.0))
        torch.testing.assert_close(projected[1::2, 124:], raw[1::2, 124:], rtol=0, atol=0)
        torch.testing.assert_close(project(projected), projected, rtol=0, atol=0)


def test_submission_mirror_preserves_legacy_observation_order():
    for side, name in enumerate(("player_cfg.py", "player1_cfg.py")):
        legacy = generator.render(side)
        planned = generator.render(side, planned=True)
        assert legacy == (generator.PACKAGE_DIR / name).read_text(encoding="utf-8")
        obs = planned.split("class ObsCfg(ObsGroup):", 1)[1]
        assert obs.index("match_flags = ObsTerm") < obs.index("interception_plan = ObsTerm")
        assert f'func=interception_plan_observation, params={{"asset_cfg": SceneEntityCfg("robot_{side}"), "side": {side}}}' in obs
        compile(planned, name, "exec")


def test_paired_flight_prediction_only_integrates_once(monkeypatch):
    tree = ast.parse(generator.FUNCTIONS.lstrip())
    names = {"_self_sign", "_predict_shuttle_features", "shuttle_prediction"}
    constants = {"_NOMINAL_DRAG_K", "_NOMINAL_MASS", "_GRAVITY_Z"}
    nodes = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in names
        or isinstance(node, ast.Assign) and node.targets[0].id in constants
    ]
    module = ast.Module(body=nodes, type_ignores=[])
    scope = {"torch": torch}
    exec(compile(module, generator.__file__, "exec", flags=__future__.annotations.compiler_flag), scope)

    pos = torch.tensor([[4.0, 0.5, 3.0], [-3.0, -0.8, 2.0], [-2.1, 0.0, 0.9]])
    velocity = torch.tensor([[-17.0, 2.0, 3.0], [15.0, 3.0, 5.0], [0.0, 0.0, -3.0]])

    class Scene(dict):
        env_origins = torch.zeros_like(pos)

    scene = Scene(
        shuttle=SimpleNamespace(data=SimpleNamespace(root_pos_w=pos, root_lin_vel_w=velocity)),
        robot_0=SimpleNamespace(data=SimpleNamespace(root_pos_w=torch.full_like(pos, -3.0))),
        robot_1=SimpleNamespace(data=SimpleNamespace(root_pos_w=torch.full_like(pos, 3.0))),
    )
    env = SimpleNamespace(scene=scene, _sim_step_counter=20)
    shuttle_cfg = SimpleNamespace(name="shuttle")
    integrate = scope["_predict_shuttle_features"]
    calls = []

    def counted(*args):
        calls.append(1)
        return integrate(*args)

    monkeypatch.setitem(scope, "_predict_shuttle_features", counted)
    original_shuttle = pos.clone()
    for side in (0, 1):
        sign = 1 - 2 * side
        mirror = torch.tensor([sign, sign, 1])
        trajectory = shuttle.integrate(
            pos * mirror, velocity * mirror, torch.full((3, 1), shuttle.NOMINAL_DRAG_K),
            shuttle.NOMINAL_MASS, dt=0.05, steps=60,
        )
        expected_future = trajectory[[3, 6, 9]].transpose(0, 1).reshape(3, 9).clamp(-20.0, 20.0)
        crossed, _, _, landing, _ = shuttle._flight_summary(trajectory, 0.05)
        x, z = trajectory[..., 0], trajectory[..., 2]
        net = (x[:-1] > 0.0) & (x[1:] <= 0.0)
        time_net = (net.float().argmax(dim=0) + 1) * 0.05 * crossed
        below = z <= 1.1
        time_below = below.float().argmax(dim=0) * 0.05 * below.any(dim=0)
        expected = torch.cat(
            (expected_future, landing[:, :2].clamp(-10.0, 10.0), time_below[:, None], time_net[:, None]), dim=1
        )
        actual = scope["shuttle_prediction"](env, SimpleNamespace(name=f"robot_{side}"), shuttle_cfg)
        torch.testing.assert_close(actual, expected)
    assert len(calls) == 1
    torch.testing.assert_close(pos, original_shuttle)

    # A new observation pass at the same tick can follow a reset.
    pos[0, 0] += 1.0
    scope["shuttle_prediction"](env, SimpleNamespace(name="robot_0"), shuttle_cfg)
    assert len(calls) == 2


@pytest.mark.parametrize("attempts", [1, 64])
def test_collected_launch_pool_preserves_strict_shot_validation(attempts):
    torch.manual_seed(0)
    count = 256
    spec = shuttle.resolve_shot("smash")
    start, velocity, duplicates = shuttle._collect_launch_pool(count, spec, "cpu", 0.01, 300, attempts=attempts)
    _, valid, _ = shuttle._classify_launch(
        start, velocity, torch.full((count, 1), shuttle.NOMINAL_DRAG_K), shuttle.NOMINAL_MASS, 0.01, 300, shot=spec,
    )
    assert valid.numel() == count
    assert bool(valid.all())
    assert (duplicates > 0) == (attempts == 1)


def test_practice_prioritization():
    practice = load_module("badminton_practice", generator.PACKAGE_DIR / "mdp" / "practice.py")
    counts = torch.zeros((2, 3))
    ids = torch.tensor([0, 0, 1, 1, 2, 2, -1, 0])
    recorded = torch.tensor([True, True, True, True, True, True, False, False])
    returned = torch.tensor([False, False, False, True, True, True, True, True])
    for _ in range(80):
        practice.update_practice_counts(counts, ids, recorded, returned)
    success = practice.practice_success(counts)
    assert success[0] < 0.05
    assert success[1] == pytest.approx(0.50)
    assert success[2] > 0.95
    weights = practice.practice_weights(torch.ones(3) / 3, success)
    assert weights[1] > weights[0] > weights[2] > 0.25 / 3
    assert weights.sum() == pytest.approx(1)
    assistance = practice.practice_assistance(success)
    assert assistance[0] > assistance[1] > assistance[2]


def test_training_substep_keeps_course_fault_order():
    env_source = generator.PACKAGE_DIR / "dual_agent_env.py"
    court_source = next((ROOT / "source").rglob("assets/court.py"))
    court = ast.parse(court_source.read_text(encoding="utf-8"))
    names = {"net_height_at_y", "is_net_fault", "crossed_net", "is_out_of_bounds"}
    nodes = [node for node in court.body if isinstance(node, ast.FunctionDef) and node.name in names]
    env = ast.parse(env_source.read_text(encoding="utf-8"))
    env_class = next(node for node in env.body if isinstance(node, ast.ClassDef) and node.name == "DualAgentBadmintonEnv")
    nodes.extend(node for node in env_class.body if isinstance(node, ast.FunctionDef) and node.name == "_update_rally_result")
    scope = {"torch": torch}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(env_source), "exec",
                 flags=__future__.annotations.compiler_flag), scope)

    def flags(*shape):
        return torch.zeros(shape, dtype=torch.bool)

    match = SimpleNamespace(
        _sub_prev_pos=torch.tensor([[-0.1, 0, 2.0], [-0.1, 0, 1.0], [-2.0, 0, 0.05], [6.5, 0, 2], [-0.1, 0, 2]]),
        _sub_curr_pos=torch.tensor([[0.1, 0, 2.0], [0.1, 0, 1.0], [-2.0, 0, 0.02], [7.0, 0, 2], [0.1, 0, 2]]),
        scene=SimpleNamespace(env_origins=torch.zeros((5, 3))),
        cfg=SimpleNamespace(
            planned_interception=True,
            court=SimpleNamespace(
                net_x=0, net_center_height=1.524, net_edge_height=1.55, half_length=6.7,
                doubles_half_width=3.05, singles_half_width=2.59, use_singles_bounds=True,
            ),
        ),
        rally_resolved=torch.tensor([False, False, False, False, True]),
        rally_just_resolved=flags(5),
        _skip_resolution=flags(5),
        _shot_crossed_net=torch.tensor([False, False, True, True, False]),
        last_hitter=torch.tensor([0, 0, 1, 0, 0]),
        next_hitter=torch.tensor([1, 1, 0, 1, 1]),
        serve_active=torch.tensor([True, True, False, False, True]),
        serve_pending=torch.tensor([True, True, False, False, True]),
        serve_server=torch.tensor([0, 0, -1, -1, 0]),
        serve_hit_legal=torch.tensor([[True, False], [True, False], [False, False], [False, False], [True, False]]),
        serve_success_event=flags(5, 2),
        serve_success=flags(5),
        net_fault=flags(5),
        out_fault=flags(5),
        shuttle_landed=torch.tensor([False, False, True, False, False]),
        rally_winner=torch.tensor([-1, -1, -1, -1, 0]),
        rally_loser=torch.tensor([-1, -1, -1, -1, 1]),
        landing_event=flags(5),
        landing_local=torch.zeros((5, 3)),
    )
    match._mark_delivered_shot = lambda landed, hitter: setattr(match, "delivered", landed & (hitter == 1))
    scope["_update_rally_result"](match)
    assert match.serve_success.tolist() == [True, False, False, False, False]
    assert match.net_fault.tolist() == [False, True, False, False, False]
    assert match.out_fault.tolist() == [False, False, False, True, False]
    assert match.delivered.tolist() == [False, False, True, False, False]
    assert match.rally_winner.tolist() == [-1, 1, 1, 1, 0]


def test_contact_practice_restarts_preserve_the_source_trajectory():
    start = torch.tensor([[4.5, 0.3, 2.2], [3.1, -0.3, 3.2], [-2.0, 0.0, 0.02]])
    vel = torch.tensor([[-14.0, 0.8, 11.0], [-19.0, 0.3, -2.0], [0.0, 0.0, 0.0]])
    drag = torch.full((3, 1), shuttle.NOMINAL_DRAG_K)
    refs = shuttle.integrate(start, vel, drag, shuttle.NOMINAL_MASS, shuttle.SIM_DT, 800)
    positions, velocities, valid = shuttle.contact_practice_starts(start, vel)
    assert valid[:, 0].any() and not valid[:, 2].any()
    for level, row in valid.nonzero(as_tuple=False).tolist():
        start_idx = (refs[:, row] - positions[level, row]).square().sum(dim=-1).argmin().item()
        assert start_idx * shuttle.SIM_DT >= 0.17
        resumed = shuttle.integrate(
            positions[level, row:row + 1], velocities[level, row:row + 1], drag[row:row + 1],
            shuttle.NOMINAL_MASS, shuttle.SIM_DT, 100,
        )
        torch.testing.assert_close(resumed[:, 0], refs[start_idx:start_idx + 101, row], atol=0.0003, rtol=0)


def test_fused_flight_matches_reference_when_cuda_or_interpreter_is_available():
    import os

    if not torch.cuda.is_available() and os.environ.get("TRITON_INTERPRET") != "1":
        pytest.skip("Requires CUDA or TRITON_INTERPRET=1.")
    pytest.importorskip("triton")
    cuda = load_module("badminton_cuda_flight", generator.PACKAGE_DIR / "mdp" / "cuda_flight.py")
    device = "cpu" if os.environ.get("TRITON_INTERPRET") == "1" else "cuda"
    generator_rng = torch.Generator(device=device).manual_seed(35)
    pos = torch.randn(143, 3, device=device, generator=generator_rng)
    vel = torch.randn(143, 3, device=device, generator=generator_rng) * 13
    drag = torch.rand(143, 1, device=device, generator=generator_rng) * 0.0013
    for split in (False, True):
        reference = shuttle.predict_flight if split else shuttle.integrate
        expected = reference(pos, vel, drag, shuttle.NOMINAL_MASS, 0.04, 75)
        actual = cuda.integrate_cuda(pos, vel, drag, shuttle.NOMINAL_MASS, 0.04, 75, split)
        torch.testing.assert_close(actual, expected, rtol=0.0, atol=8e-5)
