"""Print a one-shot snapshot of the newest rsl_rl run (for periodic monitoring)."""

from __future__ import annotations

import glob
import os
import subprocess
import time

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

ROOT = r"D:/badminton/BadmintonLab-Game/logs/rsl_rl/badmintonlab_p1"


def main() -> None:
    files = glob.glob(os.path.join(ROOT, "*", "events*"))
    if not files:
        print("no event files")
        return
    path = max(files, key=os.path.getmtime)
    age = time.time() - os.path.getmtime(path)
    ea = EventAccumulator(path, size_guidance={"scalars": 1_000_000})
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

    print(f"run      : {os.path.basename(os.path.dirname(path))}")
    print(f"events   : {age:.0f}s since last write")

    step, _ = last("Train/mean_reward")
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
