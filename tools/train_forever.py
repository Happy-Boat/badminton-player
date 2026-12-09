"""Run training in wall-clock-sized chunks with mandatory cooldown rests.

Each chunk resumes from the newest checkpoint, runs for roughly ``--work_seconds``
(about one hour), exits normally after saving a checkpoint, then the supervisor
sleeps ``--rest_seconds`` (15 minutes) to let the GPU cool down.  Crashes are
also recovered from the newest checkpoint.

Usage:
    python tools/train_forever.py --num_envs 4096 --stage selfplay --target_iterations 6900
"""

from __future__ import annotations

import argparse
import re
import shlex
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

CHECKPOINT_RE = re.compile(r"model_(\d+)\.pt$")
ITER_TIME_RE = re.compile(r"Iteration time:\s*([0-9.]+)s")


def newest_checkpoint(log_root: Path) -> Path | None:
    candidates: list[tuple[int, float, Path]] = []
    for path in log_root.rglob("model_*.pt"):
        match = CHECKPOINT_RE.search(path.name)
        if match is None:
            continue
        candidates.append((int(match.group(1)), path.stat().st_mtime, path))
    if not candidates:
        return None
    # The most recently written checkpoint wins: after a restart the new run
    # directory starts again at a low iteration number.
    return max(candidates, key=lambda item: (item[1], item[0]))[2]


def prune(run_dir: Path, keep: int) -> None:
    checkpoints = sorted(
        (int(m.group(1)), path)
        for path in run_dir.glob("model_*.pt")
        if (m := CHECKPOINT_RE.search(path.name)) is not None
    )
    for _, path in checkpoints[:-keep]:
        path.unlink(missing_ok=True)


def last_iteration_time(log_path: Path, default: float | None) -> float | None:
    """Read the newest "Iteration time" printed by train.py."""
    try:
        text = log_path.read_text(encoding="utf-8", errors="ignore")[-100_000:]
    except FileNotFoundError:
        return default
    matches = ITER_TIME_RE.findall(text)
    return float(matches[-1]) if matches else default


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--launcher", type=Path, default=Path("D:/badminton/run_train_py.bat"))
    parser.add_argument("--experiment_name", type=str, default="badmintonlab_p1")
    parser.add_argument("--log-root", type=Path, default=None)
    parser.add_argument("--num_envs", type=int, default=4096)
    parser.add_argument("--target_iterations", type=int, default=100_000, help="Absolute iteration to stop at.")
    parser.add_argument(
        "--stage",
        type=str,
        default="selfplay",
        choices=(
            "stand",
            "walk",
            "move",
            "hit",
            "hit_feed",
            "hit_move",
            "hit_move_p1",
            "p1_footwork", "p1_footwork_speed", "p1_front", "p1_front_net", "p1_front_net_l75", "p1_all", "p1_all_l90", "p1_l0_rehearsal", "receive_wild", "serve_return",
            "hit_move_widen",
            "match",
            "match_serve",
            "match_duel",
            "match_duel_mixed",
            "match_bridge",
            "serve_bridge",
            "serve_rally",
            "receive",
            "coop",
            "selfplay",
        ),
    )
    parser.add_argument("--work_seconds", type=float, default=3600.0, help="Target chunk length including startup.")
    parser.add_argument("--rest_seconds", type=float, default=900.0, help="Cooldown between chunks.")
    parser.add_argument("--estimate_seconds_per_iter", type=float, default=9.0)
    parser.add_argument("--chunk_iterations", type=int, default=0, help="Override the auto chunk size.")
    parser.add_argument("--min_work_for_rest", type=float, default=600.0, help="Do not rest after very short chunks.")
    parser.add_argument("--restarts", type=int, default=500, help="Maximum chunk attempts.")
    parser.add_argument("--cooldown", type=float, default=10.0, help="Short pause after an early crash.")
    parser.add_argument("--keep", type=int, default=12, help="Checkpoints kept per run directory.")
    parser.add_argument("--extra", nargs=argparse.REMAINDER, default=[], help="Extra arguments for train.py.")
    parser.add_argument(
        "--first_extra",
        type=str,
        default="",
        help=(
            "Quoted string of extra train.py arguments applied to the FIRST chunk "
            'only, e.g. --first_extra "--learning-rate 5e-5".  Use for one-off '
            "transition settings: repeating them every chunk would pin the "
            "learning rate back down (and --reset-optimizer would wipe the Adam "
            "moments) for the whole run.  Kept as a string because two argparse "
            "REMAINDER options cannot coexist."
        ),
    )
    args = parser.parse_args()
    first_extra = shlex.split(args.first_extra) if args.first_extra else []
    # REMAINDER keeps quoted strings as single tokens (e.g. "--learning-rate 7e-5"
    # from a .bat); split them so argparse in train.py sees separate argv items.
    args.extra = [tok for item in args.extra for tok in shlex.split(item)]

    if args.log_root is None:
        args.log_root = Path("D:/badminton/BadmintonLab-Game/logs/rsl_rl") / args.experiment_name
    log_path = Path("D:/badminton/BadmintonLab-Game/logs") / f"train_forever_{datetime.now():%Y%m%d_%H%M%S}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] supervisor log: {log_path}")
    print(
        f"[INFO] duty cycle: ~{args.work_seconds / 60:.0f} min work / {args.rest_seconds / 60:.0f} min rest",
        flush=True,
    )

    t_iter = args.estimate_seconds_per_iter
    attempts = 0
    while attempts <= args.restarts:
        checkpoint = newest_checkpoint(args.log_root)
        start_iteration = 0
        if checkpoint is not None:
            start_iteration = int(CHECKPOINT_RE.search(checkpoint.name).group(1))
            if start_iteration >= args.target_iterations:
                print(f"[INFO] reached {start_iteration} >= {args.target_iterations}, stopping")
                return
        # RSL-RL treats max_iterations as an additional budget and its loop saves
        # the last executed iteration (tot - 1), so ask for one extra step to
        # make the target checkpoint exist exactly.
        budget = args.target_iterations - start_iteration + 1
        if args.chunk_iterations > 0:
            chunk = min(args.chunk_iterations, budget)
        else:
            work = max(args.work_seconds - 120.0, 120.0)
            chunk = min(max(1, int(work / max(t_iter, 1e-3))), budget)
        command = [
            "cmd",
            "/c",
            str(args.launcher),
            "scripts/rsl_rl/train.py",
            "--headless",
            "--num_envs",
            str(args.num_envs),
            "--max_iterations",
            str(chunk),
            "--stage",
            args.stage,
            "--experiment_name",
            args.experiment_name,
            *(first_extra if attempts == 0 else []),
            *args.extra,
        ]
        if checkpoint is not None:
            command += ["--resume", "--checkpoint", str(checkpoint)]
            print(f"[INFO] resuming from {checkpoint}")
        else:
            print("[INFO] no checkpoint found, starting from scratch")
        print(f"[INFO] chunk: {chunk} iterations (budget {budget}, est {t_iter:.2f} s/iter)", flush=True)
        if attempts == 0 and first_extra:
            print(f"[INFO] first-chunk-only args: {' '.join(first_extra)}", flush=True)
        t0 = time.perf_counter()
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(f"\n===== attempt {attempts} @ {datetime.now():%Y-%m-%d %H:%M:%S} =====\n")
            handle.write(" ".join(command) + "\n")
            handle.flush()
            result = subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT)
        elapsed = time.perf_counter() - t0
        print(f"[INFO] training exited with code {result.returncode} after {elapsed / 60:.1f} min")

        measured = last_iteration_time(log_path, None)
        if measured is not None and measured > 0.1:
            t_iter = measured
        else:
            t_iter = max(elapsed / max(chunk, 1), args.estimate_seconds_per_iter)
        print(f"[INFO] measured iteration time: {t_iter:.2f} s", flush=True)

        if args.log_root.is_dir():
            for run_dir in args.log_root.iterdir():
                if run_dir.is_dir():
                    prune(run_dir, args.keep)

        after = newest_checkpoint(args.log_root)
        after_iteration = 0 if after is None else int(CHECKPOINT_RE.search(after.name).group(1))
        if after_iteration >= args.target_iterations:
            print(f"[INFO] target reached at {after_iteration}; stage done", flush=True)
            return
        attempts += 1
        if attempts > args.restarts:
            break
        if elapsed >= args.min_work_for_rest:
            print(
                f"[INFO] ===== REST {args.rest_seconds / 60:.0f} min (GPU idle) ===== ",
                flush=True,
            )
            time.sleep(args.rest_seconds)
        else:
            time.sleep(args.cooldown)
    print(f"[WARN] restart budget exhausted ({args.restarts})", file=sys.stderr)


if __name__ == "__main__":
    main()
