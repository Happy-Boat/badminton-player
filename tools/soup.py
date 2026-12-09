"""Average two fine-tuned checkpoints (model soup) into one policy."""
from __future__ import annotations
import argparse
import torch

p = argparse.ArgumentParser()
p.add_argument("--a", required=True)
p.add_argument("--b", required=True)
p.add_argument("--weight-a", type=float, default=0.5)
p.add_argument("--output", required=True)
args = p.parse_args()

a = torch.load(args.a, map_location="cpu", weights_only=False)
b = torch.load(args.b, map_location="cpu", weights_only=False)
wa, wb = args.weight_a, 1.0 - args.weight_a
sd_a, sd_b = a["model_state_dict"], b["model_state_dict"]
out = {}
for key in sd_a:
    if key not in sd_b:
        out[key] = sd_a[key]
        continue
    x, y = sd_a[key], sd_b[key]
    if torch.is_floating_point(x):
        out[key] = wa * x + wb * y
    else:
        out[key] = x.clone()
a["model_state_dict"] = out
a["iter"] = max(int(a.get("iter", 0)), int(b.get("iter", 0)))
torch.save(a, args.output)
print(f"soup {wa:.2f}/{wb:.2f} -> {args.output}")
