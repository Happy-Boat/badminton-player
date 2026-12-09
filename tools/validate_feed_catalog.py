"""Validate the ball-machine shot catalog against the drag model and PhysX.

Offline mode (default) samples every shot archetype, forward-integrates it with
the physics substep and reports net clearance, landing, reaction time and
arrival speed.  ``--isaac`` launches the same shots in the real scene and
records the shuttle's PhysX trajectory so the catalog can be compared against
the integrator it was designed with.

Example:
    python tools/validate_feed_catalog.py --output artifacts/feed_catalog.json
    python tools/validate_feed_catalog.py --isaac --num_envs 64 --resets 2
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHUTTLE_PATH = (
    ROOT
    / "source/badmintonlab_game/badmintonlab_game/tasks/manager_based/badmintonlab_game/mdp/shuttle.py"
)
STANCE_X = -3.35


def _load_shuttle_module():
    """Load shuttle.py directly so offline validation needs no Isaac import."""
    spec = importlib.util.spec_from_file_location("feed_catalog_shuttle", SHUTTLE_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _percentiles(values: list[float]) -> dict:
    ordered = sorted(values)
    if not ordered:
        return {}
    picks = {}
    for label, fraction in (("p05", 0.05), ("p25", 0.25), ("p50", 0.5), ("p75", 0.75), ("p95", 0.95)):
        index = min(len(ordered) - 1, max(0, int(round(fraction * (len(ordered) - 1)))))
        picks[label] = ordered[index]
    picks["min"] = ordered[0]
    picks["max"] = ordered[-1]
    picks["mean"] = statistics.fmean(ordered)
    return picks


def _offline_summary(shuttle, shot, count: int, device: str) -> dict:
    import torch

    start, vel, approved_landing, _intercept, fills = shuttle._sample_shot_canonical(
        count,
        shot,
        torch.device(device),
        dt=shuttle.SIM_DT,
        steps=int(4.0 / shuttle.SIM_DT),
    )
    drag = torch.full((count, 1), shuttle.NOMINAL_DRAG_K, device=device)
    mass = torch.full((count, 1), shuttle.NOMINAL_MASS, device=device)
    stats = shuttle.summarize_shots(
        start, vel, drag, mass, dt=shuttle.SIM_DT, steps=int(4.0 / shuttle.SIM_DT)
    )
    _, valid_fine, _ = shuttle._classify_launch(
        start,
        vel,
        drag,
        mass,
        shuttle.SIM_DT,
        int(4.0 / shuttle.SIM_DT),
        shot=shot,
    )
    landing = stats["landing"]
    contact = stats["contact"]
    travel = torch.linalg.norm(
        contact[:, :2] - torch.tensor((STANCE_X, 0.0), device=device), dim=-1
    )
    landing_err = torch.linalg.norm(
        landing[:, :2] - approved_landing, dim=-1
    )

    def values(tensor):
        return tensor.detach().cpu().tolist()

    return {
        "shot": shot.name,
        "samples": count,
        "duplicate_fills": fills,
        "fine_step_invalid": int((~valid_fine).sum()),
        "net_clearance": _percentiles(values(stats["net_clearance"])),
        "landing_x": _percentiles(values(landing[:, 0])),
        "landing_y": _percentiles(values(landing[:, 1])),
        "cross_to_land": _percentiles(values(stats["cross_to_land"])),
        "contact_time": _percentiles(values(stats["contact_time"])),
        "flight_time": _percentiles(values(stats["flight_time"])),
        "contact_x": _percentiles(values(contact[:, 0])),
        "contact_y": _percentiles(values(contact[:, 1])),
        "travel_to_contact": _percentiles(values(travel)),
        "arrival_speed": _percentiles(values(stats["arrival_speed"])),
        "landing_prediction_error": _percentiles(values(landing_err)),
        "spec": {
            "speed": list(shot.speed),
            "elevation": list(shot.elevation),
            "launch_x": list(shot.launch_x),
            "target_x": list(shot.target_x),
            "y_limit": shot.y_limit,
            "min_cross_to_land": shot.min_cross_to_land,
            "max_cross_to_land": shot.max_cross_to_land,
            "min_arrival_speed": shot.min_arrival_speed,
        },
    }


def _print_offline(summary: dict) -> None:
    def line(key: str, fmt: str = "{:.2f}") -> str:
        stats = summary[key]
        return (
            f"{stats['p05']:.2f}"
            f" / {stats['p50']:.2f} / {stats['p95']:.2f}"
        )

    print(
        f"{summary['shot']:<11} fills={summary['duplicate_fills']:>4} "
        f"fine_invalid={summary['fine_step_invalid']:>3}  "
        f"net={line('net_clearance')} m  "
        f"land_x={line('landing_x')}  "
        f"land_y={line('landing_y')}  "
        f"react={line('cross_to_land')} s  "
        f"contact_x={line('contact_x')}  "
        f"travel={line('travel_to_contact')} m  "
        f"arrive={line('arrival_speed')} m/s",
        flush=True,
    )


def run_offline(args) -> int:
    shuttle = _load_shuttle_module()
    import torch  # noqa: F401

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    results = []
    print(
        f"[OFFLINE] drag={shuttle.NOMINAL_DRAG_K} mass={shuttle.NOMINAL_MASS} "
        f"samples={args.samples} device={device}",
        flush=True,
    )
    for name in shuttle.SHOT_CATALOG:
        shot = shuttle.SHOT_CATALOG[name]
        summary = _offline_summary(shuttle, shot, args.samples, device)
        results.append(summary)
        _print_offline(summary)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({"mode": "offline", "shots": results}, indent=2), encoding="utf-8")
        print(f"[OFFLINE] wrote {args.output}", flush=True)
    return 0


def _sim_summary(positions, dt: float) -> dict:
    """Flight statistics of one recorded (T, N, 3) PhysX trajectory batch."""
    import torch

    if positions.dim() != 3 or positions.shape[0] < 3:
        return {}
    x, z = positions[:, :, 0], positions[:, :, 2]
    rows = torch.arange(positions.shape[1], device=positions.device)
    crossing = (x[:-1] > 0.0) & (x[1:] <= 0.0)
    crossed = crossing.any(dim=0)
    cross_idx = torch.where(crossed, crossing.float().argmax(dim=0), torch.zeros_like(rows))
    z_cross = z[cross_idx, rows]

    landed = z <= 0.03
    landed[0] = False
    has_landed = landed.any(dim=0)
    land_idx = torch.where(has_landed, landed.float().argmax(dim=0), torch.full_like(rows, z.shape[0] - 1))
    landing = positions[land_idx, rows]
    cross_to_land = (land_idx.float() - cross_idx.float()) * dt

    below = (z <= 1.6) & (x < 0.0)
    below[0] = False
    has_contact = below.any(dim=0)
    contact_idx = torch.where(has_contact, below.float().argmax(dim=0), torch.full_like(rows, z.shape[0] - 1))
    prev = (contact_idx - 1).clamp(min=0)
    p0 = positions[prev, rows]
    p1 = positions[contact_idx, rows]
    alpha = ((p0[:, 2] - 1.6) / (p0[:, 2] - p1[:, 2]).clamp(min=1e-6)).clamp(0.0, 1.0)
    contact = p0 + alpha.unsqueeze(-1) * (p1 - p0)
    arrival_speed = torch.linalg.norm(p1 - p0, dim=-1) / dt
    travel = torch.linalg.norm(
        contact[:, :2] - torch.tensor((STANCE_X, 0.0), device=positions.device), dim=-1
    )
    valid = crossed & has_landed
    return {
        "valid": valid,
        "net_clearance": z_cross,
        "landing": landing,
        "cross_to_land": cross_to_land,
        "contact": contact,
        "arrival_speed": arrival_speed,
        "travel_to_contact": travel,
        "episode_time": land_idx.float() * dt,
    }


def _sim_batch_summary(stats: dict, name: str, count: int) -> dict:
    import torch

    valid = stats["valid"]
    keep = valid.nonzero(as_tuple=False).flatten()
    if keep.numel() == 0:
        return {"shot": name, "samples": count, "valid": 0}

    def select(key):
        return stats[key][keep].detach().cpu().tolist()

    landing = stats["landing"][keep]
    return {
        "shot": name,
        "samples": int(keep.numel()),
        "valid": int(valid.sum()),
        "net_clearance": _percentiles(select("net_clearance")),
        "landing_x": _percentiles(landing[:, 0].detach().cpu().tolist()),
        "landing_y": _percentiles(landing[:, 1].detach().cpu().tolist()),
        "cross_to_land": _percentiles(select("cross_to_land")),
        "contact_x": _percentiles(stats["contact"][keep][:, 0].detach().cpu().tolist()),
        "contact_y": _percentiles(stats["contact"][keep][:, 1].detach().cpu().tolist()),
        "travel_to_contact": _percentiles(select("travel_to_contact")),
        "arrival_speed": _percentiles(select("arrival_speed")),
        "flight_time": _percentiles(select("episode_time")),
    }


def _print_sim(summary: dict) -> None:
    if summary.get("samples", 0) == 0:
        print(f"{summary['shot']:<11} no valid landings", flush=True)
        return

    def line(key: str) -> str:
        stats = summary[key]
        return f"{stats['p05']:.2f} / {stats['p50']:.2f} / {stats['p95']:.2f}"

    print(
        f"{summary['shot']:<11} valid={summary['valid']}/{summary['samples']}  "
        f"net={line('net_clearance')}  land_x={line('landing_x')}  "
        f"land_y={line('landing_y')}  react={line('cross_to_land')}  "
        f"travel={line('travel_to_contact')}  arrive={line('arrival_speed')}",
        flush=True,
    )


def _draw_random(shot, count: int, device):
    """Draw raw catalog launches without the strict rejection filter."""
    import torch

    yaw_limit = math.radians(shot.yaw_limit_deg)
    start = torch.stack(
        (
            torch.empty(count, device=device).uniform_(*shot.launch_x),
            torch.empty(count, device=device).uniform_(*shot.launch_y),
            torch.empty(count, device=device).uniform_(*shot.launch_z),
        ),
        dim=-1,
    )
    speed = torch.empty(count, device=device).uniform_(*shot.speed)
    elevation = torch.empty(count, device=device).uniform_(*shot.elevation) * math.pi / 180.0
    yaw = torch.empty(count, device=device).uniform_(-yaw_limit, yaw_limit)
    horizontal = speed * torch.cos(elevation)
    vel = torch.stack(
        (-horizontal * torch.cos(yaw), horizontal * torch.sin(yaw), speed * torch.sin(elevation)),
        dim=-1,
    )
    return start, vel


def _agreement(physx: dict, predicted: dict, count: int) -> dict:
    """Landing/net differences between a PhysX batch and the integrator."""
    import torch

    both = physx["valid"] & predicted["crossed"]
    if int(both.sum()) == 0:
        return {"samples": 0}
    landing_error = torch.linalg.norm(
        physx["landing"][both, :2] - predicted["landing"][both, :2], dim=-1
    )
    net_error = (physx["net_clearance"][both] - predicted["net_clearance"][both]).abs()
    return {
        "samples": int(both.sum()),
        "landing_error": _percentiles(landing_error.detach().cpu().tolist()),
        "net_error": _percentiles(net_error.detach().cpu().tolist()),
    }


def run_isaac(args) -> int:
    if args.headless is False:
        print("[ISAAC] forcing headless", flush=True)
    args.headless = True
    args.enable_cameras = False

    from isaaclab.app import AppLauncher

    app_launcher = AppLauncher(args)
    simulation_app = app_launcher.app

    import gymnasium as gym
    import torch
    from isaaclab_tasks.utils.hydra import hydra_task_config

    import badmintonlab_game.tasks  # noqa: F401
    from badmintonlab_game.tasks.manager_based.badmintonlab_game.dual_agent_env_cfg import (
        apply_stage,
    )
    from badmintonlab_game.tasks.manager_based.badmintonlab_game.mdp.shuttle import (
        SHOT_CATALOG,
        _classify_launch,
        summarize_shots,
    )

    @hydra_task_config(args.task, "rsl_rl_cfg_entry_point")
    def _run(env_cfg, agent_cfg) -> int:
        apply_stage(env_cfg, "hit_move")
        env_cfg.scene.num_envs = args.num_envs
        env_cfg.curriculum_enabled = False
        env_cfg.curriculum_state_path = None
        env_cfg.seed = args.seed
        env_cfg.sim.device = args.device if args.device != "cpu" else "cpu"
        env = gym.make(args.task, cfg=env_cfg)
        raw = env.unwrapped
        device = raw.device
        all_ids = torch.arange(raw.num_envs, device=device)
        dt = float(raw.physics_dt)
        steps = int(args.seconds / dt)
        origins = raw.scene.env_origins[all_ids].clone()
        drag = raw._drag_k[all_ids].reshape(-1, 1).to(device=device)
        mass = torch.full_like(drag, float(raw._mass))
        shuttle = raw._shuttle
        print(
            f"[ISAAC] num_envs={raw.num_envs} dt={dt:.4f} seconds={args.seconds} "
            f"batches={args.resets}",
            flush=True,
        )

        for robot in raw._robots:
            state = robot.data.root_state_w.clone()
            state[:, 2] = -30.0
            robot.write_root_state_to_sim(state, env_ids=all_ids)

        def write_launch(start, vel) -> None:
            state = torch.zeros((raw.num_envs, 13), device=device)
            state[:, 6] = 1.0
            state[:, :3] = start + origins
            state[:, 7:10] = vel
            shuttle.write_root_state_to_sim(state, env_ids=all_ids)

        def record() -> torch.Tensor:
            samples = []
            for _ in range(steps):
                raw._apply_shuttle_forces()
                raw.scene.write_data_to_sim()
                raw.sim.step(render=False)
                raw.scene.update(dt=dt)
                # Canonical court frame: the net sits at local x = 0.
                samples.append(shuttle.data.root_pos_w[all_ids] - origins)
            return torch.stack(samples, dim=0)

        results = []
        for name in args.shots:
            shot = SHOT_CATALOG[name]
            batches, starts, vels = [], [], []
            for _ in range(args.resets):
                start, vel = _draw_random(shot, raw.num_envs, device)
                write_launch(start, vel)
                batches.append(record())
                starts.append(start)
                vels.append(vel)
            local = torch.cat(batches, dim=1)
            counts = raw.num_envs * args.resets
            stats = _sim_summary(local, dt)
            summary = _sim_batch_summary(stats, name, counts)
            start_all = torch.cat(starts, dim=0)
            vel_all = torch.cat(vels, dim=0)
            drag_all = drag.repeat(args.resets, 1)
            mass_all = mass.repeat(args.resets, 1)
            predicted = summarize_shots(start_all, vel_all, drag_all, mass_all, dt=dt, steps=steps)
            _, valid_predicted, _ = _classify_launch(
                start_all, vel_all, drag_all, mass_all, dt, steps, shot=shot
            )
            summary["acceptance"] = int(valid_predicted.sum()) / counts
            summary["agreement"] = _agreement(stats, predicted, counts)
            results.append(summary)
            _print_sim(summary)
            agreement = summary["agreement"]
            if agreement.get("samples", 0) > 0:
                print(
                    f"            integrator agreement: "
                    f"landing_err={agreement['landing_error']['p50']:.3f}/"
                    f"{agreement['landing_error']['p95']:.3f} m  "
                    f"net_err={agreement['net_error']['p50']:.3f}/"
                    f"{agreement['net_error']['p95']:.3f} m  "
                    f"accept={summary['acceptance']:.3f}",
                    flush=True,
                )
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(
                json.dumps({"mode": "isaac", "seconds": args.seconds, "shots": results}, indent=2),
                encoding="utf-8",
            )
            print(f"[ISAAC] wrote {args.output}", flush=True)
        env.close()
        return 0

    try:
        return _run()
    finally:
        simulation_app.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--isaac", action="store_true", help="Launch the shots in the physics scene.")
    parser.add_argument("--shots", nargs="*", default=None, help="Shot names (default: whole catalog).")
    parser.add_argument("--samples", type=int, default=4096, help="Offline samples per shot type.")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--task", default="BadmintonLab-Game")
    parser.add_argument("--num_envs", type=int, default=64)
    parser.add_argument("--resets", type=int, default=4)
    parser.add_argument("--seconds", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=42)
    from isaaclab.app import AppLauncher

    AppLauncher.add_app_launcher_args(parser)
    args, hydra_args = parser.parse_known_args()
    sys.argv = [sys.argv[0]] + hydra_args

    if not args.isaac:
        args.headless = True
        if str(args.device).startswith("cuda"):
            try:
                import torch

                if not torch.cuda.is_available():
                    args.device = "cpu"
            except ImportError:
                args.device = "cpu"
    if args.shots is None:
        shuttle = _load_shuttle_module()
        args.shots = list(shuttle.SHOT_CATALOG)
    if args.isaac:
        return run_isaac(args)
    return run_offline(args)


if __name__ == "__main__":
    sys.exit(main())
