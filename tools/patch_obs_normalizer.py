"""Re-seed the empirical observation normalizer for a new task distribution.

The actor/critic obs normalizer stores running mean/std in the checkpoint.
Dimension groups whose distribution moves when the stage changes (ball, rule
flags, and -- since 2026-11-01 -- the absolute court position of the robot,
the opponent and the racket sweet spot) must be overwritten with statistics
measured for the new stage.  Feeding an input 3-5 sigma away from the frozen
statistics is what collapsed the gait in earlier stage switches.
"""

from __future__ import annotations

import argparse
import json

import torch

# Obs layout (124 dims):
#   0-1   robot heading        (court)
#   2-4   robot position       (court, absolute)
#   5-7   shuttle pos          (body frame)
#   8-10  shuttle velocity     (body frame)
#   11-12 opponent heading
#   13-15 opponent position    (court, absolute)
#   16-24 base vel/ang vel/gravity
#   25-47 joint pos
#   48-70 joint vel
#   71-93 last action
#   94    root height
#   95-100 shuttle state       (court)
#   101-106 racket sweet spot  (court: 101-103 position, 104-106 velocity)
#   107-119 shuttle prediction
#   120-123 rule flags
BALL_IDX = list(range(5, 11)) + list(range(95, 101)) + list(range(107, 120))
# Absolute court coordinates: the evaluation stance is the back line
# (-6.7 +- 0.35 m), the old training stance was mid-court (-3.35 m).
POS_IDX = list(range(2, 5)) + list(range(13, 16)) + list(range(101, 104))
RACKET_VEL_IDX = list(range(104, 107))
# Binary rule-state flags: in walk most of them were constant, so their
# running std is ~0.  Give them the neutral Bernoulli statistics instead of
# the measured (degenerate) ones.
FLAG_IDX = list(range(120, 124))
FLAG_MEAN = 0.5
FLAG_STD = 0.5

# Serve-ready arm joints (obs 25-47): Waist, RSP, RSR, REP, REY.  The serve
# drop is hit with the IK pose from player_cfg, which shifts these five
# dimensions by the deltas below relative to the default hanging arm.  When a
# stage mixes serve and feed rows the normalizer sees a bimodal distribution;
# scale the shift by the serve fraction and widen the std floor.
SERVE_JOINT_IDX = (28, 27, 31, 35, 39)
SERVE_JOINT_DELTA = (0.90, -0.03, -0.51, -0.01, 1.08)
SERVE_JOINT_STD_FLOOR = 0.35

# A standing sample underestimates how far a walking policy moves; keep a
# floor so the normalizer does not turn normal motion into 5-sigma inputs.
POS_STD_FLOOR = 0.5
RACKET_VEL_STD_FLOOR = 2.0
BALL_STD_FLOOR = 0.05


def _set_dim(m, v, s, index: int, mean: torch.Tensor, std: torch.Tensor, floor: float) -> None:
    assert index < m.shape[1], (index, m.shape)
    m[0, index] = mean[index]
    v[0, index] = max(std[index].item(), floor) ** 2
    s[0, index] = max(std[index].item(), floor)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--stats", required=True, help="JSON written by collect_obs_stats.py")
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--serve-joints",
        action="store_true",
        help="Shift the five serve-ready arm joints (mixed serve levels).",
    )
    parser.add_argument(
        "--serve-joint-weight",
        type=float,
        default=1.0,
        help="Fraction of rows that are serves; scales the joint mean shift.",
    )
    args = parser.parse_args()

    with open(args.stats, encoding="utf-8") as handle:
        stats = json.load(handle)
    mean = torch.tensor(stats["mean"], dtype=torch.float32)
    std = torch.tensor(stats["std"], dtype=torch.float32)
    assert mean.numel() == 124, f"unexpected obs dim {mean.numel()}"

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state = checkpoint["model_state_dict"]
    for prefix in ("actor_obs_normalizer", "critic_obs_normalizer"):
        m = state[f"{prefix}._mean"]
        v = state[f"{prefix}._var"]
        s = state[f"{prefix}._std"]
        assert m.shape[1] >= 124, (prefix, m.shape)
        print(
            f"[{prefix}] before: pos={m[0, 2:5].tolist()}"
            f" shuttle_z={m[0, 5:8].tolist()} racket_x={m[0, 101].item():.2f}"
        )
        for i in BALL_IDX:
            _set_dim(m, v, s, i, mean, std, BALL_STD_FLOOR)
        for i in POS_IDX:
            _set_dim(m, v, s, i, mean, std, POS_STD_FLOOR)
        for i in RACKET_VEL_IDX:
            _set_dim(m, v, s, i, mean, std, RACKET_VEL_STD_FLOOR)
        for i in FLAG_IDX:
            m[0, i] = FLAG_MEAN
            v[0, i] = FLAG_STD**2
            s[0, i] = FLAG_STD
        if args.serve_joints:
            weight = max(min(args.serve_joint_weight, 1.0), 0.0)
            for i, delta in zip(SERVE_JOINT_IDX, SERVE_JOINT_DELTA):
                m[0, i] += delta * weight
                s[0, i] = max(s[0, i].item(), SERVE_JOINT_STD_FLOOR)
                v[0, i] = s[0, i] ** 2
            print(
                f"[{prefix}] serve joints shifted by {weight:.2f}: "
                f"mean={[round(m[0, i].item(), 3) for i in SERVE_JOINT_IDX]}"
            )
        print(
            f"[{prefix}] after : pos={m[0, 2:5].tolist()}"
            f" shuttle_z={m[0, 5:8].tolist()} racket_x={m[0, 101].item():.2f}"
        )

    torch.save(checkpoint, args.output)
    print(
        f"[INFO] patched {len(BALL_IDX) + len(POS_IDX) + len(RACKET_VEL_IDX) + len(FLAG_IDX)} dims "
        f"with {stats['stage']} stats ({stats['count']} samples) -> {args.output}"
    )


if __name__ == "__main__":
    main()
