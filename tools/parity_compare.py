"""Compare two zero-action rollouts produced by tools/parity_dump.py."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("play", type=Path)
    parser.add_argument("--tolerance", type=float, default=1e-3, help="Max shuttle position difference.")
    args = parser.parse_args()

    train = json.loads(args.train.read_text(encoding="utf-8"))
    play = json.loads(args.play.read_text(encoding="utf-8"))

    problems: list[str] = []
    if train["obs_dim"] != play["obs_dim"]:
        problems.append(f"obs_dim differs: {train['obs_dim']} vs {play['obs_dim']}")
    if train["action_dim"] != play["action_dim"]:
        problems.append(f"action_dim differs: {train['action_dim']} vs {play['action_dim']}")

    max_diff = 0.0
    first_divergence = None
    for row_t, row_p in zip(train["records"], play["records"]):
        diff = max(abs(a - b) for a, b in zip(row_t["shuttle"], row_p["shuttle"]))
        max_diff = max(max_diff, diff)
        same = (
            row_t["last_hitter"] == row_p["last_hitter"]
            and row_t["next_hitter"] == row_p["next_hitter"]
            and row_t["resolved"] == row_p["resolved"]
            and row_t["winner"] == row_p["winner"]
            and row_t["serve_fault"] == row_p["serve_fault"]
            and row_t["double_hit"] == row_p["double_hit"]
        )
        if not same and first_divergence is None:
            first_divergence = (row_t, row_p)

    print(f"obs_dim: {train['obs_dim']} vs {play['obs_dim']}")
    print(f"action_dim: {train['action_dim']} vs {play['action_dim']}")
    print(f"records: {len(train['records'])} vs {len(play['records'])}")
    print(f"max shuttle position difference: {max_diff:.6g} m")

    if first_divergence is not None:
        t, p = first_divergence
        print(f"first rule-state divergence at step {t['step']}:")
        print(f"  train: {t}")
        print(f"  play:  {p}")
    if max_diff > args.tolerance:
        problems.append(f"shuttle trajectory diverged by {max_diff:.6g} m")
    if first_divergence is not None:
        problems.append("rule-state divergence")

    if problems:
        print("PARITY FAILED")
        for problem in problems:
            print(f"  - {problem}")
        raise SystemExit(1)
    print("PARITY OK")


if __name__ == "__main__":
    main()
