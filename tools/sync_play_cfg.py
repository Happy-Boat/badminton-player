"""Copy the generated player configs into the local `play` worktree.

The evaluation harness substitutes the submitted `player_cfg.py` for both
sides.  Local evaluation must use exactly the same files, so this script
copies the generated player-0/player-1 configs into the play checkout.

Usage:
    python tools/sync_play_cfg.py
    python tools/sync_play_cfg.py --play-root D:/badminton/BadmintonLab-Game-Play
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

TASK_REL = Path("source/badmintonlab_game/badmintonlab_game/tasks/manager_based/badmintonlab_game")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--play-root", type=Path, default=Path("D:/badminton/BadmintonLab-Game-Play"))
    args = parser.parse_args()

    train_dir = args.train_root / TASK_REL
    play_dir = args.play_root / TASK_REL
    if not play_dir.is_dir():
        raise SystemExit(f"play checkout not found: {play_dir}")
    for source, target in (("player_cfg.py", "player0_cfg.py"), ("player1_cfg.py", "player1_cfg.py")):
        shutil.copyfile(train_dir / source, play_dir / target)
        print(f"copied {train_dir / source} -> {play_dir / target}")


if __name__ == "__main__":
    main()
