"""Build the ``match`` seed from model_5200 by widening the frozen normalizer.

Level 0 of the match ladder is exactly the distribution model_5200 was trained
and evaluated on, so the checkpoint starts in-distribution.  But the ladder
walks the stance back to -6.4 m and out to |y| = 2.2 m, and the empirical
normalizer is effectively frozen (count 1.37e9, ~2.6e5 samples per iteration =
0.019% per iteration), so a level-6 sample would arrive 2.7-3.2 sigma out on the
absolute-court-position dims.  That is the same class of failure as the
2026-10-30 walk->move collapse, just milder.

Rather than re-collecting statistics with a zero-action rollout (which measures
a collapsing robot, not a playing one), this widens 5200's *own* measured
statistics to cover the union of every level in the ladder:

* absolute court positions (robot 2-4, opponent 13-15, racket 101-103) get their
  mean moved to the centre of the union and their std widened to its spread;
* shuttle dims keep 5200's means -- level 0 is the same feed -- and get their
  std widened by the factor implied by the wider landing box and the faster deep
  clears;
* rule flags go to the neutral Bernoulli statistics.

Usage:
    python tools/patch_match_seed.py --checkpoint weights/model_5200.pt \
        --output logs/patched/model_5200_match.pt
"""

from __future__ import annotations

import argparse

import torch

# --- absolute court positions -------------------------------------------------
# The ladder's stances run from -3.35 m (level 0) to -4.9 m (level 6) mean, and
# during a rally the player stands near the interception point, which the ladder
# moves from -2.19 m to -5.39 m.  Union: x in [-6.6, -1.4].
POS_X_MEAN = -3.80
POS_X_STD = 1.75
# Lateral: spawn |y| up to 2.2 plus ~1 m of in-rally sidestep.
POS_Y_MEAN = 0.0
POS_Y_STD = 1.20
# Root height: keep 5200's mean, allow lunging/crouching.
POS_Z_MEAN = 0.62
POS_Z_STD = 0.15

# Dims 2-4 robot_pos_court, 13-15 opponent_pos_court (mirrored), 101-103 racket.
ROBOT_POS = (2, 3, 4)
OPPONENT_POS = (13, 14, 15)
RACKET_POS = (101, 102, 103)
# The racket hangs 0.067 m toward the net and 0.52 m to the right of the root in
# 5200's own statistics; keep those offsets instead of re-measuring them.
RACKET_DX = -2.034 - (-2.101)
RACKET_DY = -0.517 - 0.010
RACKET_DZ = 0.767 - 0.621

# --- shuttle dims: mean kept, std widened ------------------------------------
SHUTTLE_POS_B = (5, 6, 7)          # body frame, widens with court coverage
SHUTTLE_VEL_B = (8, 9, 10)
SHUTTLE_COURT_XY = (95, 96)        # absolute: landing box -6.6..-0.3, |y| 2.2
SHUTTLE_COURT_Z = (97,)
SHUTTLE_COURT_VEL = (98, 99, 100)
PREDICT_POS = (107, 108, 109, 110, 111, 112, 113, 114, 115)
PREDICT_LANDING = (116, 117)
PREDICT_TIMES = (118, 119)

FLAG_IDX = (120, 121, 122, 123)
FLAG_MEAN = 0.5
FLAG_STD = 0.5

STD_FLOOR = 0.05


def _widen(m, v, s, index: int, mean: float | None, std: float | None) -> None:
    if mean is not None:
        m[0, index] = mean
    if std is not None:
        std = max(std, STD_FLOOR)
        v[0, index] = std**2
        s[0, index] = std


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--std-scale",
        type=float,
        default=1.0,
        help="Extra multiplier on every widened shuttle std.",
    )
    parser.add_argument(
        "--no-widen",
        action="store_true",
        help="Leave 5200's own mean/std untouched (use with --reset-count).",
    )
    parser.add_argument(
        "--reset-count",
        type=int,
        default=0,
        help=(
            "Rewrite the normalizer sample count.  ``rate = batch / count``, so a "
            "count of 2.6e6 gives a ~10-iteration time constant at 4096 courts "
            "(262144 samples/iter) and lets the statistics follow the curriculum "
            "as it widens, instead of being frozen at 1.37e9.  Zero keeps the "
            "loaded count."
        ),
    )
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state = ckpt["model_state_dict"]
    for prefix in ("actor_obs_normalizer", "critic_obs_normalizer"):
        m = state[f"{prefix}._mean"]
        v = state[f"{prefix}._var"]
        s = state[f"{prefix}._std"]
        before = (m[0, 2:5].clone(), s[0, 2:5].clone(), s[0, 5:11].clone())
        if not args.no_widen:
            _widen_all(m, v, s, args.std_scale)
        if args.reset_count > 0:
            old = int(state[f"{prefix}.count"])
            state[f"{prefix}.count"] = torch.tensor(int(args.reset_count), dtype=torch.long)
            print(f"[{prefix}] count {old} -> {args.reset_count} "
                  f"(time constant ~{args.reset_count / 262144:.1f} iters at 4096 courts)")
        print(f"[{prefix}] pos  mean {before[0].tolist()} -> {m[0, 2:5].tolist()}")
        print(f"[{prefix}] pos  std  {before[1].tolist()} -> {s[0, 2:5].tolist()}")
        print(f"[{prefix}] shut std  {before[2].tolist()} -> {s[0, 5:11].tolist()}")
        print(f"[{prefix}] racket mean {m[0, 101:104].tolist()} std {s[0, 101:104].tolist()}")

    torch.save(ckpt, args.output)
    print(f"[INFO] wrote {args.output}")


def _widen_all(m, v, s, std_scale: float) -> None:
    scale = float(std_scale)
    for i in ROBOT_POS:
        axis = i - ROBOT_POS[0]
        _widen(m, v, s, i, (POS_X_MEAN, POS_Y_MEAN, POS_Z_MEAN)[axis],
               (POS_X_STD, POS_Y_STD, POS_Z_STD)[axis])
    for i in OPPONENT_POS:
        axis = i - OPPONENT_POS[0]
        _widen(m, v, s, i, (-POS_X_MEAN, -POS_Y_MEAN, POS_Z_MEAN)[axis],
               (POS_X_STD, POS_Y_STD, POS_Z_STD)[axis])
    for i in RACKET_POS:
        axis = i - RACKET_POS[0]
        _widen(m, v, s, i,
               (POS_X_MEAN + RACKET_DX, POS_Y_MEAN + RACKET_DY, POS_Z_MEAN + RACKET_DZ)[axis],
               (POS_X_STD, POS_Y_STD, 0.55)[axis])
    for group, factor in (
        (SHUTTLE_POS_B, 1.40),
        (SHUTTLE_VEL_B, 1.25),
        (SHUTTLE_COURT_XY, 1.45),
        (SHUTTLE_COURT_Z, 1.20),
        (SHUTTLE_COURT_VEL, 1.25),
        (PREDICT_POS, 1.40),
        (PREDICT_LANDING, 1.45),
        (PREDICT_TIMES, 1.15),
    ):
        for i in group:
            _widen(m, v, s, i, None, float(s[0, i]) * factor * scale)
    for i in FLAG_IDX:
        _widen(m, v, s, i, FLAG_MEAN, FLAG_STD)


if __name__ == "__main__":
    main()
