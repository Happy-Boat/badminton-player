"""Copy the L-trained normalizer from a source checkpoint into a target checkpoint."""
from __future__ import annotations
import argparse
import torch

p = argparse.ArgumentParser()
p.add_argument("--target", required=True)
p.add_argument("--source", required=True)
p.add_argument("--output", required=True)
a = p.parse_args()
target = torch.load(a.target, map_location="cpu", weights_only=False)
source = torch.load(a.source, map_location="cpu", weights_only=False)
copied = 0
for key in target["model_state_dict"]:
    if "obs_normalizer" in key and key in source["model_state_dict"]:
        target["model_state_dict"][key] = source["model_state_dict"][key].clone()
        copied += 1
torch.save(target, a.output)
print(f"copied {copied} normalizer tensors -> {a.output}")
