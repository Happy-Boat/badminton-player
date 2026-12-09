"""Build the ``match`` long-run seed from model_5200.

Two transitions have to survive the switch from the cooperative hit_move
objective to the adversarial one, and the 2026-11-02 smokes measured both:

1. **Reward-structure discontinuity.** With the loaded optimizer and its
   hit_move-scale Adam moments, the very first PPO update destroyed the gait:
   falls went 0% -> 5% -> 17% -> 42% -> 46% over four iterations and the value
   loss jumped from 64 to 4380 (smoke A/B).  With a fresh optimizer and
   lr 5e-5 the same stage is stable: falls stay at 2%, hits/rally climbs
   0 -> 5.7 and both sides reach 38% returns in nine iterations (smoke D).

2. **Curriculum widening.** The ladder walks the stance back to -6.4 m and out
   to |y| = 2.2 m, but the empirical normalizer is frozen at count 1.37e9
   (262144 samples/iter = 0.019% per iteration).  Hand-widening the statistics
   was tried and made things worse -- shrinking the ball dims' std by 1.4x
   distorts the swing timing the policy already has, and smoke C (widened seed)
   only reached 0.4 hits/rally where smoke D (untouched statistics) reached 5.7.
   Resetting the *count* instead leaves level 0 exactly in distribution and lets
   the statistics follow the curriculum with a ~20-iteration time constant.

So the seed keeps 5200's weights and normalizer statistics untouched and only
changes: normalizer count, Adam moments, and the optimizer learning rate.

Usage:
    python tools/build_match_seed.py --checkpoint weights/model_5200.pt \
        --output logs/patched/model_5200_match_seed.pt
"""

from __future__ import annotations

import argparse

import torch

# 20 iterations of 4096 courts x 2 agents x 32 steps.
DEFAULT_COUNT = 5_242_880
DEFAULT_LR = 5e-5


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--count", type=int, default=DEFAULT_COUNT)
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_LR)
    parser.add_argument(
        "--keep-moments",
        action="store_true",
        help="Keep 5200's Adam moments (default zeroes them, matching smoke D).",
    )
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state = ckpt["model_state_dict"]

    for prefix in ("actor_obs_normalizer", "critic_obs_normalizer"):
        key = f"{prefix}.count"
        old = int(state[key])
        state[key] = torch.tensor(int(args.count), dtype=torch.long)
        print(f"[{prefix}] count {old} -> {args.count} "
              f"(rate {262144 / args.count:.3f}/iter, time constant "
              f"~{args.count / 262144:.0f} iters at 4096 courts)")
        print(f"[{prefix}] mean/std left untouched: "
              f"pos mean={[round(x, 3) for x in state[f'{prefix}._mean'][0, 2:5].tolist()]} "
              f"std={[round(x, 3) for x in state[f'{prefix}._std'][0, 2:5].tolist()]}")

    opt = ckpt["optimizer_state_dict"]
    for group in opt["param_groups"]:
        old_lr = group["lr"]
        group["lr"] = float(args.learning_rate)
        print(f"[optimizer] lr {old_lr} -> {group['lr']}")
    if not args.keep_moments:
        zeroed = 0
        for entry in opt["state"].values():
            for name in ("exp_avg", "exp_avg_sq"):
                if name in entry and torch.is_tensor(entry[name]):
                    entry[name].zero_()
                    zeroed += 1
            if "step" in entry:
                entry["step"] = torch.zeros_like(entry["step"]) if torch.is_tensor(
                    entry["step"]
                ) else 0
        print(f"[optimizer] zeroed {zeroed} Adam moment buffers (fresh optimizer)")

    torch.save(ckpt, args.output)
    print(f"[INFO] wrote {args.output} (iter {ckpt.get('iter')})")


if __name__ == "__main__":
    main()
