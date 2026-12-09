"""Offline reachability check for the ``hit_move_widen`` difficulty ladder.

Parses ``_STAGE_PRESETS`` from the env config (pure literals, no Isaac import),
rejection-samples every feed with the same quadratic-drag model the ball
machine uses, and prints the physical envelope of each level:

* valid-launch acceptance (duplicates = the window is too tight),
* landing x / |y|, net clearance and time from net to landing,
* speed at the 1.6 m interception point and the distance/time the receiver has
  to cover from the mid-court stance.

Serve levels are checked separately: free-fall time from the drop height to the
1.15 m legal ceiling and to the racket-ready heights, plus the horizontal
offset from the server's ready racket.

Usage:
    python tools/validate_widen_plan.py
    python tools/validate_widen_plan.py --samples 16384 --json artifacts/widen_plan.json
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import math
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

# Mid-court receiver stance used by the widen stage (court-local x).
RECEIVER_X = -3.35
INTERCEPT_HEIGHT = 1.6


def load_shuttle():
    spec = importlib.util.spec_from_file_location("widen_shuttle", SHUTTLE_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def load_preset(stage: str = "hit_move_widen") -> dict:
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


def check_feed(module, spec, samples: int) -> dict:
    device = torch.device("cpu")
    start, vel, landing, intercept, fills = module._sample_shot_canonical(
        samples, spec, device, dt=module.SIM_DT, steps=int(4.0 / module.SIM_DT)
    )
    drag = torch.full((samples, 1), module.NOMINAL_DRAG_K)
    mass = torch.full((samples, 1), module.NOMINAL_MASS)
    stats = module.summarize_shots(
        start, vel, drag, mass, dt=0.01, steps=300, height=INTERCEPT_HEIGHT
    )
    reach = torch.linalg.norm(
        intercept - torch.tensor([RECEIVER_X, 0.0]), dim=-1
    )
    # Time from launch to the 1.6 m interception, and the speed the receiver
    # would need to cover ``reach`` in that time (a lower bound: it starts at
    # the stance and the shuttle is already in the air).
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
        "arrival_speed_p05": percentile(stats["arrival_speed"], 0.05),
        "intercept_x50": percentile(intercept[:, 0], 0.50),
        "intercept_y50": percentile(intercept[:, 1], 0.50),
        "reach_p50": percentile(reach, 0.50),
        "reach_p95": percentile(reach, 0.95),
        "required_speed_p50": percentile(required, 0.50),
        "required_speed_p95": percentile(required, 0.95),
    }


def check_serve(level: dict) -> dict:
    z = float(level.get("serve_drop_z", 2.2))
    g = 9.81
    # Free fall from rest: z(t) = z0 - 0.5 g t^2.
    def t_to(height: float) -> float:
        drop = z - height
        return math.sqrt(max(2.0 * drop / g, 0.0)) if drop > 0 else 0.0

    return {
        "drop_z": z,
        "t_to_1_15": t_to(1.15),
        "t_to_0_95": t_to(0.95),
        "t_to_0_60": t_to(0.60),
        "absolute": bool(level.get("serve_absolute", False)),
        "offset_x": float(level.get("serve_offset_x", 0.67)),
        "offset_y": float(level.get("serve_offset_y", 0.0)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=8192, help="Samples per shot spec.")
    parser.add_argument("--json", type=Path, default=None, help="Optional JSON output.")
    args = parser.parse_args()

    module = load_shuttle()
    preset = load_preset()
    report = {"stage": "hit_move_widen", "levels": []}
    for index, level in enumerate(preset["curriculum_plan"]):
        print(f"\n=== level {index}: {level['name']} (gate return/fall/serve="
              f"{level.get('gate_return')}/{level.get('gate_fall')}/"
              f"{level.get('gate_serve', 0.0)})")
        entry = {
            "level": index,
            "name": level["name"],
            "run_speed_target": level.get("run_speed_target"),
            "shots": [],
        }
        for item in level.get("shots", []):
            spec = resolve(module, item["type"], item.get("overrides"))
            row = check_feed(module, spec, args.samples)
            row["weight"] = float(item.get("weight", 1.0))
            entry["shots"].append(row)
            print(
                f"  {spec.name:10s} w={row['weight']:.2f} accept={row['acceptance']:.3f} "
                f"land_x={row['landing_x'][0]:+.2f}..{row['landing_x'][1]:+.2f} "
                f"|y|95={row['landing_y95']:.2f} net={row['net_clearance_p05']:.2f} "
                f"cross2land={row['cross_to_land_p05']:.2f}s "
                f"intercept=({row['intercept_x50']:+.2f},{row['intercept_y50']:+.2f}) "
                f"reach50/95={row['reach_p50']:.2f}/{row['reach_p95']:.2f}m "
                f"speed@contact95={row['arrival_speed_p05']:.1f}m/s "
                f"need50/95={row['required_speed_p50']:.2f}/{row['required_speed_p95']:.2f}m/s"
            )
        serve_weight = float(
            level.get("serve_weight", 1.0 if level.get("serve") else 0.0)
        )
        if serve_weight > 0:
            serve = check_serve(level)
            entry["serve_weight"] = serve_weight
            entry["serve"] = serve
            print(
                f"  serve w={serve_weight:.2f} drop_z={serve['drop_z']:.2f} "
                f"t@1.15={serve['t_to_1_15']:.2f}s t@0.95={serve['t_to_0_95']:.2f}s "
                f"t@0.60={serve['t_to_0_60']:.2f}s "
                f"offset=({serve['offset_x']:+.2f},{serve['offset_y']:+.2f}) "
                f"absolute={serve['absolute']}"
            )
        report["levels"].append(entry)

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\n[INFO] wrote {args.json}")


if __name__ == "__main__":
    main()
