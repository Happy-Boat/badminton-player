"""Print a one-shot snapshot of the newest rsl_rl run (for periodic monitoring)."""

from __future__ import annotations

import argparse
import subprocess
import time
from pathlib import Path
from statistics import median

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, help="An RSL-RL run directory or TensorBoard event file.")
    parser.add_argument("--root", type=Path, default=Path("logs/rsl_rl"), help="Find the newest run below this root.")
    parser.add_argument("--window", type=int, default=20, help="Number of recent iterations for medians.")
    args = parser.parse_args()
    if args.window < 1:
        parser.error("--window must be positive")
    if args.run and args.run.is_file():
        path = args.run
    else:
        search = args.run or args.root
        files = list(search.rglob("events.out.tfevents.*"))
        if not files:
            parser.error(f"No TensorBoard event files under {search}")
        path = max(files, key=lambda event: event.stat().st_mtime)
    age = time.time() - path.stat().st_mtime
    ea = EventAccumulator(str(path), size_guidance={"scalars": 1_000_000})
    ea.Reload()
    tags = ea.Tags()["scalars"]

    def series(tag):
        return ea.Scalars(tag) if tag in tags else []

    def last(tag):
        s = series(tag)
        return (s[-1].step, s[-1].value) if s else (None, None)

    def first(tag):
        s = series(tag)
        return (s[0].step, s[0].value) if s else (None, None)

    print(f"run      : {path.parent}")
    print(f"events   : {age:.0f}s since last write")

    for label, tag, unit in (
        ("samples", "Perf/total_fps", "player samples/s"),
        ("collection", "Perf/collection time", "s/iter"),
        ("PPO update", "Perf/learning_time", "s/iter"),
    ):
        recent = series(tag)[-args.window:]
        if recent:
            print(f"{label:<16}: {median(event.value for event in recent):.2f} {unit} (median of {len(recent)})")

    step, _ = last("Train/mean_reward")
    if step is None:
        step, _ = last("Perf/total_fps")
    if step is None:
        print("no scalars yet")
        return

    reward = series("Train/mean_reward")
    if len(reward) >= 2:
        dt = (reward[-1].wall_time - reward[-2].wall_time) / max(1, reward[-1].step - reward[-2].step)
        print(f"iteration: {step}   ({dt:.1f} s/iter)")
    else:
        print(f"iteration: {step}")

    def line(label, tag, fmt="{:.3f}", seconds=False):
        s, v = last(tag)
        s0, v0 = first(tag)
        if s is None:
            print(f"{label:<16}: -")
            return
        text = f"{label:<16}: {v:{fmt[2:-1]}}"
        if seconds:
            text += f"  ({v * 0.02:.2f} s)"
        if s0 is not None and s0 != s:
            text += f"   [first {s0}: {v0:.3f}]"
        print(text)

    line("mean_reward", "Train/mean_reward", "{:.2f}")
    line("episode_len", "Train/mean_episode_length", "{:.1f}", seconds=True)
    line("forward", "Player0/Episode_Reward/forward", "{:.3f}")
    line("feet_air", "Player0/Episode_Reward/feet_air", "{:.4f}")
    line("travel", "Metrics/Rally/player_0_travel", "{:.2f}")
    line("root_z", "Metrics/Debug/root_z", "{:.2f}")
    line("noise_std", "Policy/mean_noise_std", "{:.3f}")
    line("verification", "Metrics/Return/legal_rate", "{:.3f}")
    line("serve", "Metrics/Serve/legal_rate", "{:.3f}")
    line("practice share", "Metrics/Practice/reset_fraction", "{:.3f}")
    line("short feed share", "Metrics/Plan/contact_practice_fraction", "{:.3f}")

    def ratio(label, group, numerator, denominator):
        numerators = {event.step: event.value for event in series(f"Metrics/{group}/{numerator}")[-args.window:]}
        denominators = {event.step: event.value for event in series(f"Metrics/{group}/{denominator}")[-args.window:]}
        common = numerators.keys() & denominators.keys()
        opportunities = sum(denominators[step] for step in common)
        if opportunities > 0:
            rate = sum(numerators[step] for step in common) / opportunities
            print(f"{label:<26}: {rate:.2%} (recent training batches)")

    ratio("unassisted legal return", "Plan", "unassisted_returns", "unassisted_opportunities")
    ratio("reachable to contact", "Plan", "unassisted_reachable_contacts", "unassisted_reachable")
    ratio("contact to legal return", "Plan", "unassisted_returns", "unassisted_contacts")
    ratio("live legal serve", "ServeRally", "legal_serves", "serve_attempts")
    ratio("live serve to contact", "ServeRally", "receiver_contacts", "legal_serves")
    ratio("live serve to legal return", "ServeRally", "first_returns", "legal_serves")
    for role in ("serve", "receive"):
        if f"Loss/teacher_{role}_samples" in tags:
            line(f"{role} teacher n", f"Loss/teacher_{role}_samples", "{:.0f}")
            line(f"{role} teacher loss", f"Loss/teacher_{role}")
    for tag in sorted(tag for tag in tags if tag.startswith("Metrics/Practice/") and tag.endswith("_estimated_return")):
        line(tag.split("/")[-1].removesuffix("_estimated_return"), tag)
    for tag in ("Episode_Termination/fell_0", "Episode_Termination/fell_1", "Episode_Termination/time_out"):
        s, v = last(tag)
        if s is not None:
            print(f"{tag.split('/')[-1]:<16}: {v:.3f}")

    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu,power.draw,temperature.gpu", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.strip()
        print(f"gpu      : {out}")
    except Exception as exc:  # noqa: BLE001
        print(f"gpu      : unavailable ({exc})")


if __name__ == "__main__":
    main()
