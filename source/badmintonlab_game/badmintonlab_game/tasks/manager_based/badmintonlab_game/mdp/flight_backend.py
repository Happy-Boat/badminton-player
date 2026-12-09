"""Training flight integration with a portable PyTorch fallback."""

from __future__ import annotations

from collections.abc import Callable

import torch

from .shuttle import integrate, predict_flight


class FlightRollout:
    def __init__(self, device: torch.device | str):
        self.cuda_integrate: Callable | None = None
        if torch.device(device).type == "cuda":
            try:
                from .cuda_flight import integrate_cuda
            except (ImportError, OSError) as error:
                print(f"[FLIGHT] CUDA integration unavailable. Using PyTorch ({error}).", flush=True)
            else:
                self.cuda_integrate = integrate_cuda
        self.announced = False

    def __call__(self, pos, vel, drag, mass: float, dt: float, steps: int, *, split: bool = True):
        if self.cuda_integrate is not None and pos.is_cuda and pos.dtype == torch.float32:
            try:
                result = self.cuda_integrate(pos, vel, drag, mass, dt, steps, split)
            except torch.cuda.OutOfMemoryError:
                raise
            except Exception as error:
                # Driver/toolchain support varies across training hosts.
                self.cuda_integrate = None
                print(f"[FLIGHT] CUDA integration failed. Using PyTorch ({error}).", flush=True)
            else:
                if not self.announced:
                    print("[FLIGHT] Fused CUDA trajectory integration active.", flush=True)
                    self.announced = True
                return result
        integrator = predict_flight if split else integrate
        return integrator(pos, vel, drag, mass, dt, steps)
