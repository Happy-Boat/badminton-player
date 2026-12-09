"""Measure fused and PyTorch flight integration on the training GPU."""

from __future__ import annotations

import argparse
import sys
import time
from statistics import median

import torch
from validate_match_plan import SHUTTLE_PATH, load_shuttle


def latency_ms(run, repeats: int, device: torch.device) -> float:
    run()
    torch.cuda.synchronize(device)
    timings = []
    for _ in range(repeats):
        start = time.perf_counter()
        run()
        torch.cuda.synchronize(device)
        timings.append(1000 * (time.perf_counter() - start))
    return median(timings)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--repeats", type=int, default=30)
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        parser.error("A CUDA training GPU is required.")
    if min(args.batch, args.repeats) < 1:
        parser.error("Batch and repeats must be positive.")
    sys.path.insert(0, str(SHUTTLE_PATH.parent))
    from cuda_flight import integrate_cuda

    shuttle = load_shuttle()
    torch.manual_seed(42)
    pos = torch.rand(args.batch, 3, device=device)
    pos[:, :2] = pos[:, :2] * 5.0 - 2.5
    pos[:, 2] += 1.0
    vel = torch.randn_like(pos) * pos.new_tensor([16.0, 3.0, 9.0])
    drag = pos.new_full((args.batch, 1), shuttle.NOMINAL_DRAG_K)
    mass = shuttle.NOMINAL_MASS

    def compare(label, reference, dt, steps, split):
        def eager():
            return reference(pos, vel, drag, mass, dt, steps)

        def fused():
            return integrate_cuda(pos, vel, drag, mass, dt, steps, split)

        actual, expected = fused(), eager()
        torch.testing.assert_close(actual, expected, atol=2e-4, rtol=2e-5)
        max_error = (actual - expected).abs().max().item()
        eager_ms = latency_ms(eager, args.repeats, device)
        fused_ms = latency_ms(fused, args.repeats, device)
        print(f"{label:18} {eager_ms:9.3f} ms   {fused_ms:9.3f} ms   {eager_ms / fused_ms:7.2f}x"
              f"   max error {max_error:.2e} m")

    print(f"{torch.cuda.get_device_name(device)} | {args.batch} trajectories per call")
    print(f"{'trajectory':18} {'PyTorch':>12}   {'Triton':>12}   {'speedup':>8}")
    compare("interception", shuttle.predict_flight, 0.04, 75, True)
    compare("actor observation", shuttle.integrate, 0.05, 60, False)
    compare("launch pool", shuttle.integrate, 0.005, 800, False)


if __name__ == "__main__":
    main()
