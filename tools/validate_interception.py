"""Compare legacy and planned interception on the same sampled flights (CPU)."""

from __future__ import annotations

import argparse
import json

import torch
from validate_match_plan import load_shuttle


def evaluate(module, count: int) -> dict:
    output = {}
    for name, shot in module.SHOT_CATALOG.items():
        if name == "warmup":
            continue
        start, velocity, _, _, duplicates = module._sample_shot_canonical(
            count, shot, torch.device("cpu"), dt=0.005, steps=800
        )
        drag = torch.full((count, 1), module.NOMINAL_DRAG_K)
        mass = module.NOMINAL_MASS
        reference = module.integrate(start, velocity, drag, mass, dt=0.001, steps=3000)
        # Predicted points are compared with the same flight at the same times.
        legacy = module.integrate(start, velocity, drag, mass, dt=0.05, steps=60)
        planned = module.predict_flight(start, velocity, drag, mass, dt=0.05, steps=60)
        airborne = reference[::50, :, 2] > module.LANDING_HEIGHT
        reference = reference[::50]

        def p90_error(trajectory: torch.Tensor) -> float:
            error = torch.linalg.vector_norm(trajectory - reference, dim=-1)
            return round(float(torch.quantile(error[airborne], 0.90)), 3)

        roots = torch.stack((torch.empty(count).uniform_(-3.7, -3.0), torch.empty(count).uniform_(-0.35, 0.35)), dim=-1)
        plan = module.plan_intercept(
            start, velocity, roots, torch.zeros_like(roots), drag,
            serving=torch.zeros(count, dtype=torch.bool), speed_limit=1.55,
        )
        fixed_target = module._arrival_summary(reference, 0.05, module.INTERCEPT_HEIGHT)
        found, point, _, time = fixed_target
        # A flight already below 1.6 m at the net has no descending crossing
        # at 1.6 m on the receiver's side.
        travel_time = (time - 0.10).clamp(min=0)
        accelerating = travel_time.clamp(max=1.55 / 3.0)
        budget = 1.5 * accelerating.square() + 1.55 * (travel_time - accelerating) + 0.12
        old_reachable = found & (point[:, 0] < 0) & (
            (point[:, 2] - module.INTERCEPT_HEIGHT).abs() < 0.02
        ) & (torch.linalg.vector_norm(point[:, :2] - roots, dim=-1) <= budget)
        output[name] = {
            "samples": count,
            "duplicate_fills": duplicates,
            "legacy_prediction_p90_m": p90_error(legacy),
            "split_prediction_p90_m": p90_error(planned),
            "fixed_height_reachable": round(float(old_reachable.float().mean()), 3),
            "planned_reachable": round(float(plan.reachable.float().mean()), 3),
        }
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=512, help="Launches sampled per archetype.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    print(json.dumps(evaluate(load_shuttle(), args.samples), indent=2))


if __name__ == "__main__":
    main()
