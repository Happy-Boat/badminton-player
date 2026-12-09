"""Package two independent specialists in one course-compatible TorchScript file."""

import argparse
import math
from pathlib import Path

import torch
from export_torchscript import ActionClamp, native_export_actor, portable_actor_inputs
from torch import nn


def load_specialist(path: Path, activation: str, clip: float, observations: str):
    try:
        actor = torch.jit.load(str(path), map_location="cpu").eval()
    except (RuntimeError, ValueError):
        invariant = None if observations == "auto" else observations == "invariant"
        actor, width, actions, _ = native_export_actor(path, activation, clip, invariant)
        if width not in (124, 132) or actions != 23:
            raise ValueError(f"{path}: expected 124 or 132 inputs and 23 actions.")
        return actor, width
    if observations != "auto":
        raise ValueError(f"{path}: a TorchScript specialist already defines its input preprocessing.")
    with torch.inference_mode():
        for width in (132, 124):
            try:
                actions = actor(torch.zeros(2, width))
            except (RuntimeError, torch.jit.Error):
                continue
            if isinstance(actions, torch.Tensor) and actions.shape == (2, 23) and torch.isfinite(actions).all():
                return nn.Sequential(actor, ActionClamp(clip)).eval(), width
    raise ValueError(f"{path}: expected a TorchScript specialist with 124 or 132 inputs and 23 finite actions.")


def export_split(
    serve: Path, rally: Path, output: Path, activation: str = "elu", clip: float = 2.0,
    serve_observations: str = "auto", rally_observations: str = "auto",
) -> None:
    if output.resolve() in (serve.resolve(), rally.resolve()):
        raise ValueError("The output must be separate from both specialist files.")
    if not math.isfinite(clip) or clip <= 0:
        raise ValueError("Action clipping must be positive and finite.")
    server, serve_width = load_specialist(serve, activation, clip, serve_observations)
    receiver, rally_width = load_specialist(rally, activation, clip, rally_observations)
    module = portable_actor_inputs().SplitPolicy(server, receiver, serve_width, rally_width).eval()
    scripted = torch.jit.script(module)
    with torch.inference_mode():
        for batch in (1, 7, 64):
            raw = torch.zeros(batch, 132)
            raw[:, 120] = 1
            raw[::2, 121] = 1
            expected = receiver(raw[:, :rally_width])
            expected[::2] = server(raw[:, :serve_width])[::2]
            result = scripted(raw)
            if result.shape != (batch, 23) or not torch.isfinite(result).all():
                raise RuntimeError("The exported split policy returned invalid actions.")
            torch.testing.assert_close(result, expected)
    output.parent.mkdir(parents=True, exist_ok=True)
    scripted.save(str(output))
    print(f"[INFO] Saved {output}: {serve_width}-feature serve, {rally_width}-feature rally, 132-feature interface.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serve", type=Path, required=True, help="Native checkpoint or TorchScript server.")
    parser.add_argument("--rally", type=Path, required=True, help="Native checkpoint or TorchScript rally policy.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--activation", default="elu")
    parser.add_argument("--clip-actions", type=float, default=2.0)
    for role in ("serve", "rally"):
        parser.add_argument(f"--{role}-observations", choices=("auto", "full", "invariant"), default="auto")
    args = parser.parse_args()
    export_split(
        args.serve, args.rally, args.output, args.activation, args.clip_actions,
        args.serve_observations, args.rally_observations,
    )


if __name__ == "__main__":
    main()
