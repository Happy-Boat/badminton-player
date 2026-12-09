"""Offline reachability check for the ``match`` adversarial ladder.

The widen validator assumed a fixed mid-court stance.  The match curriculum
widens the *spawn box* together with the feed box, so the number that decides
whether a level is physically trainable is the required ground speed from a
randomly drawn spawn to the shuttle's 1.6 m interception point, inside the
flight time the feed actually leaves.  That is what killed v2 level 3: a
36-48 m/s deep clear to -6.4..-5.2 from a -3.35 stance needed 1.1-1.7 m/s
against a 1.2 m/s gait and produced 89-96% falls for 100+ iterations.

Usage:
    python tools/validate_match_plan.py
    python tools/validate_match_plan.py --samples 16384 --json artifacts/match_plan.json
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import sys
from dataclasses import replace
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
CFG_PATH = (
    ROOT
    / "source/badmintonlab_game/badmintonlab_game/tasks/manager_based/"
    "badmintonlab_game/dual_agent_env_cfg.py"
)
SHUTTLE_PATH = (
    ROOT
    / "source/badmintonlab_game/badmintonlab_game/tasks/manager_based/"
    "badmintonlab_game/mdp/shuttle.py"
)
INTERCEPT_HEIGHT = 1.6


def load_shuttle():
    spec = importlib.util.spec_from_file_location("match_shuttle", SHUTTLE_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def load_preset(stage: str = "match") -> dict:
    tree = ast.parse(CFG_PATH.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "_STAGE_PRESETS":
                    presets = ast.literal_eval(node.value)
                    return presets[stage]
    raise RuntimeError("_STAGE_PRESETS not found")


def resolve(module, name: str, overrides: dict | None):
    shot = module.SHOT_CATALOG[name]
    if not overrides:
        return shot
    return replace(shot, **overrides)


def percentile(values: torch.Tensor, q: float) -> float:
    return float(torch.quantile(values.float(), q))


def check_feed(module, spec, spawn_x, spawn_y, samples: int) -> dict:
    start, vel, landing, intercept, fills = module._sample_shot_canonical(
        samples, spec, torch.device("cpu"), dt=module.SIM_DT, steps=int(4.0 / module.SIM_DT)
    )
    drag = torch.full((samples, 1), module.NOMINAL_DRAG_K)
    mass = torch.full((samples, 1), module.NOMINAL_MASS)
    stats = module.summarize_shots(
        start, vel, drag, mass, dt=0.01, steps=300, height=INTERCEPT_HEIGHT
    )
    # Draw the receiver's spawn from this level's box (canonical frame: player 0
    # owns negative x, so the box is used as-is).
    spawn = torch.stack(
        (
            torch.empty(samples).uniform_(spawn_x[0], spawn_x[1]),
            torch.empty(samples).uniform_(spawn_y[0], spawn_y[1]),
        ),
        dim=-1,
    )
    reach = torch.linalg.norm(intercept - spawn, dim=-1)
    contact_time = stats["contact_time"]
    required = reach / contact_time.clamp(min=1e-3)
    return {
        "name": spec.name,
        "acceptance": 1.0 - fills / samples,
        "landing_x": [percentile(landing[:, 0], 0.05), percentile(landing[:, 0], 0.95)],
        "landing_y95": percentile(landing[:, 1].abs(), 0.95),
        "net_clearance_p05": percentile(stats["net_clearance"], 0.05),
        "cross_to_land_p05": percentile(stats["cross_to_land"], 0.05),
        "contact_time_p05": percentile(contact_time, 0.05),
        "contact_time_p50": percentile(contact_time, 0.50),
        "arrival_speed_p05": percentile(stats["arrival_speed"], 0.05),
        "intercept_x50": percentile(intercept[:, 0], 0.50),
        "intercept_y50": percentile(intercept[:, 1], 0.50),
        "reach_p50": percentile(reach, 0.50),
        "reach_p95": percentile(reach, 0.95),
        "required_speed_p50": percentile(required, 0.50),
        "required_speed_p90": percentile(required, 0.90),
        "required_speed_p95": percentile(required, 0.95),
        "frac_above_target": float(
            (required > float(level_target[0])).float().mean()
        ),
    }


level_target: tuple[float, ...] = (1.0,)


def main() -> None:
    global level_target
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=8192)
    parser.add_argument("--stage", default="match")
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()

    module = load_shuttle()
    preset = load_preset(args.stage)
    default_spawn_x = tuple(preset["spawn_x"])
    default_spawn_y = tuple(preset.get("spawn_y", (-0.35, 0.35)))
    report = {"stage": args.stage, "levels": []}
    verdict_ok = True
    for index, level in enumerate(preset["curriculum_plan"]):
        spawn_x = tuple(level.get("spawn_x", default_spawn_x))
        spawn_y = tuple(level.get("spawn_y", default_spawn_y))
        target = float(level.get("run_speed_target", 1.0))
        level_target = (target,)
        print(
            f"\n=== level {index}: {level['name']}  spawn_x={spawn_x} spawn_y={spawn_y} "
            f"run_speed_target={target:.2f} gate return/fall/hits="
            f"{level.get('gate_return')}/{level.get('gate_fall')}/{level.get('gate_hits', 0.0)}"
        )
        entry = {
            "level": index,
            "name": level["name"],
            "spawn_x": spawn_x,
            "spawn_y": spawn_y,
            "run_speed_target": target,
            "shots": [],
        }
        for item in level.get("shots", []):
            if float(item.get("weight", 1.0)) <= 0.0:
                continue  # retired archetype: never drawn by torch.multinomial
            spec = resolve(module, item["type"], item.get("overrides"))
            row = check_feed(module, spec, spawn_x, spawn_y, args.samples)
            row["weight"] = float(item.get("weight", 1.0))
            entry["shots"].append(row)
            flag = ""
            if row["acceptance"] < 0.5:
                flag += " LOW-ACCEPTANCE"
                verdict_ok = False
            # Calibrated on level 0, which model_5200 returns at 78% with 1.2%
            # falls: need90/target = 1.27 and 46% of samples above target.  The
            # known-bad v2 deep_clear sat at ~1.8x and >95%.  The 1.6 m
            # interception point also over-states a steep drop, which can be
            # taken lower and closer to its landing spot.
            if row["required_speed_p90"] > target * 1.5 and row["frac_above_target"] > 0.62:
                flag += " UNREACHABLE"
                verdict_ok = False
            elif row["required_speed_p90"] > target * 1.45 or row["frac_above_target"] > 0.62:
                flag += " stretch" 
            print(
                f"  {spec.name:10s} w={row['weight']:.2f} accept={row['acceptance']:.3f} "
                f"land_x={row['landing_x'][0]:+.2f}..{row['landing_x'][1]:+.2f} "
                f"|y|95={row['landing_y95']:.2f} net={row['net_clearance_p05']:.2f} "
                f"t_contact50={row['contact_time_p50']:.2f}s "
                f"intercept=({row['intercept_x50']:+.2f},{row['intercept_y50']:+.2f}) "
                f"reach50/95={row['reach_p50']:.2f}/{row['reach_p95']:.2f}m "
                f"need50/90/95={row['required_speed_p50']:.2f}/"
                f"{row['required_speed_p90']:.2f}/{row['required_speed_p95']:.2f}m/s "
                f"over-target={row['frac_above_target'] * 100:.0f}%{flag}"
            )
        report["levels"].append(entry)

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\n[INFO] wrote {args.json}")
    print(f"\n[VERDICT] {'OK' if verdict_ok else 'NEEDS FIX'}")


if __name__ == "__main__":
    main()
