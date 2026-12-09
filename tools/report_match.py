"""Compact status snapshot for a running ``match`` (adversarial) training log.

Parses the newest rsl_rl "Learning iteration" blocks out of a train_forever log
and prints the numbers that decide whether the run is healthy, plus the process
and GPU state.  Designed to be called repeatedly (every ~10 min) without
blocking: it only reads the tail of the log.

Usage:
    python tools/report_match.py
    python tools/report_match.py --log logs/train_forever_XXXX.log --last 8
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

BLOCK_RE = re.compile(r"Learning iteration (\d+)/(\d+)")
# Keys contain spaces ("Mean reward", "Mean episode length") as well as the
# slash-separated metric paths.
KV_RE = re.compile(r"^\s*([A-Za-z0-9_/][A-Za-z0-9_/ ]*?):\s*(-?[0-9.]+)\s*$")

# (label, log key, scale) -- scale converts the logged value to a physical unit.
WANTED = [
    ("reward", "Mean reward", 1.0),
    ("ep_len", "Mean episode length", 1.0),
    ("vf_loss", "Mean value_function loss", 1.0),
    ("surr", "Mean surrogate loss", 1.0),
    ("noise", "Mean action noise std", 1.0),
    ("steps/s", "Computation", 1.0),
    ("hits/rally", "Metrics/Rally/hits_per_rally", 1.0),
    ("p0_hits", "Metrics/Rally/player_0_mean_hits", 1.0),
    ("p1_hits", "Metrics/Rally/player_1_mean_hits", 1.0),
    ("p0_win%", "Metrics/Rally/player_0_win_rate", 100.0),
    ("p1_win%", "Metrics/Rally/player_1_win_rate", 100.0),
    ("p0_ret%", "Metrics/Rally/player_0_return_rate", 100.0),
    ("p1_ret%", "Metrics/Rally/player_1_return_rate", 100.0),
    ("legal_ret%", "Metrics/Return/legal_rate", 100.0),
    ("net%", "Metrics/Fault/net_rate", 100.0),
    ("out%", "Metrics/Fault/out_rate", 100.0),
    ("dbl%", "Metrics/Fault/double_hit_rate", 100.0),
    ("fall0%", "Episode_Termination/fell_0", 100.0),
    ("fall1%", "Episode_Termination/fell_1", 100.0),
    ("resolved%", "Episode_Termination/rally_resolved", 100.0),
    ("timeout%", "Episode_Termination/time_out", 100.0),
    ("min_rack", "Metrics/Rally/receiver_min_racket_dist", 1.0),
    ("travel", "Metrics/Rally/player_0_travel", 1.0),
    ("max_spd", "Metrics/Rally/active_max_speed", 1.0),
    ("reach", "Metrics/Rally/reach_mean", 1.0),
    ("level", "Metrics/Curriculum/level", 1.0),
    ("spawn_x", "Metrics/Curriculum/spawn_x_far", 1.0),
    ("spawn_y", "Metrics/Curriculum/spawn_y", 1.0),
    ("run_tgt", "Metrics/Curriculum/run_speed_target", 1.0),
    ("land_x", "Metrics/Rally/player_0_landing_x", 1.0),
    ("iter_s", "Iteration time", 1.0),
    ("R_win_loss", "Player0/Episode_Reward/win_loss", 1.0),
    ("R_landing", "Player0/Episode_Reward/landing", 1.0),
    ("R_pressure", "Player0/Episode_Reward/pressure", 1.0),
    ("R_return_net", "Player0/Episode_Reward/return_net", 1.0),
    ("R_legal_ret", "Player0/Episode_Reward/legal_return", 1.0),
    ("R_shot_fault", "Player0/Episode_Reward/shot_fault", 1.0),
    ("R_run_speed", "Player0/Episode_Reward/run_speed", 1.0),
    ("R_track", "Player0/Episode_Reward/track", 1.0),
    ("R_contact", "Player0/Episode_Reward/contact", 1.0),
    ("R_hit", "Player0/Episode_Reward/hit", 1.0),
    ("R_term", "Player0/Episode_Reward/termination", 1.0),
]


def newest_log(explicit: str | None) -> Path:
    if explicit:
        return Path(explicit)
    logs = sorted((ROOT / "logs").glob("train_forever_*.log"), key=lambda p: p.stat().st_mtime)
    if not logs:
        raise SystemExit("no logs/train_forever_*.log found")
    return logs[-1]


def parse_blocks(text: str) -> list[dict]:
    """Split the log tail into per-iteration dicts."""
    lines = text.split("\n")
    starts = [i for i, line in enumerate(lines) if BLOCK_RE.search(line)]
    blocks = []
    for index, start in enumerate(starts):
        end = starts[index + 1] if index + 1 < len(starts) else len(lines)
        match = BLOCK_RE.search(lines[start])
        row = {"iter": int(match.group(1)), "total": int(match.group(2))}
        for line in lines[start:end]:
            kv = KV_RE.match(line)
            if kv:
                key, value = kv.group(1), kv.group(2)
                try:
                    row[key] = float(value)
                except ValueError:
                    continue
            comp = re.search(r"Computation:\s*([0-9]+)\s*steps/s", line)
            if comp:
                row["Computation"] = float(comp.group(1))
            it = re.search(r"Iteration time:\s*([0-9.]+)s", line)
            if it:
                row["Iteration time"] = float(it.group(1))
        blocks.append(row)
    return blocks


def gpu() -> str:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu,temperature.gpu,power.draw",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=15,
        )
        return out.stdout.strip() or "n/a"
    except Exception as exc:  # noqa: BLE001
        return f"nvidia-smi failed: {exc}"


def processes() -> str:
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
             "Select-Object ProcessId,ParentProcessId,CreationDate | Format-Table -AutoSize | Out-String"],
            capture_output=True, text=True, timeout=25,
        )
        return out.stdout.strip() or "no python.exe"
    except Exception as exc:  # noqa: BLE001
        return f"ps failed: {exc}"


def curriculum_lines(text: str, limit: int = 6) -> list[str]:
    out = []
    for line in text.split("\n"):
        if "[CURRICULUM]" in line or "[STAGE]" in line:
            out.append(line.strip())
    return out[-limit:]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", default=None)
    parser.add_argument("--last", type=int, default=6, help="Iterations to show.")
    parser.add_argument("--no-proc", action="store_true")
    args = parser.parse_args()

    path = newest_log(args.log)
    text = path.read_text(encoding="utf-8", errors="ignore")[-400_000:]
    blocks = parse_blocks(text)
    print(f"=== {path.name}  ({len(blocks)} iterations in tail) ===")
    if not blocks:
        print("no iteration blocks yet (startup takes ~1.5-2 min)")
    for line in curriculum_lines(text):
        print("  " + line)

    shown = blocks[-args.last:] if blocks else []
    if shown:
        header = ["iter"] + [label for label, _, _ in WANTED if any(k in b for b in shown for k in (label,))]
        keys = [(label, key, scale) for label, key, scale in WANTED]
        present = [(label, key, scale) for label, key, scale in keys
                   if any(key in b for b in shown)]
        cols = ["iter"] + [label for label, _, _ in present]
        widths = {c: max(len(c), 7) for c in cols}
        rows = []
        for b in shown:
            row = {"iter": str(b["iter"])}
            for label, key, scale in present:
                if key in b:
                    val = b[key] * scale
                    row[label] = f"{val:.0f}" if scale == 100.0 else (
                        f"{val:.0f}" if abs(val) >= 1000 else f"{val:.2f}")
                else:
                    row[label] = "-"
            rows.append(row)
        for row in rows:
            for c in cols:
                widths[c] = max(widths[c], len(row.get(c, "")))
        print("  " + " ".join(c.rjust(widths[c]) for c in cols))
        for row in rows:
            print("  " + " ".join(row.get(c, "-").rjust(widths[c]) for c in cols))

        first, last = shown[0], shown[-1]
        print(f"\n  delta over {last['iter'] - first['iter']} iters:")
        for label, key, scale in present:
            if key in first and key in last and label not in ("iter_s", "steps/s", "level", "spawn_x", "spawn_y", "run_tgt"):
                d = (last[key] - first[key]) * scale
                if abs(d) > 1e-6:
                    unit = "%" if scale == 100.0 else ""
                    print(f"    {label:12s} {first[key] * scale:8.2f}{unit} -> {last[key] * scale:8.2f}{unit}  ({d:+.2f})")

    print(f"\nGPU: {gpu()}")
    if not args.no_proc:
        print(f"processes:\n{processes()}")


if __name__ == "__main__":
    main()
