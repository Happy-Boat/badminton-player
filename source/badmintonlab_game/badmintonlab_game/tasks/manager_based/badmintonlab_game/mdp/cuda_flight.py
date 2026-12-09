"""Optional fused CUDA integration for the two shuttle observation models."""

import torch
import triton
import triton.language as tl


@triton.jit
def _integrate_flight(pos, vel, drag, out, count, mass, dt: tl.constexpr, steps: tl.constexpr,
                      split: tl.constexpr, block: tl.constexpr):
    row = tl.program_id(0) * block + tl.arange(0, block)
    active = row < count
    slot = 3 * row
    px = tl.load(pos + slot, active, 0.0)
    py = tl.load(pos + slot + 1, active, 0.0)
    pz = tl.load(pos + slot + 2, active, 0.0)
    vx = tl.load(vel + slot, active, 0.0)
    vy = tl.load(vel + slot + 1, active, 0.0)
    vz = tl.load(vel + slot + 2, active, 0.0)
    coefficient = tl.load(drag + row, active, 0.0) / mass
    tl.store(out + slot, px, active)
    tl.store(out + slot + 1, py, active)
    tl.store(out + slot + 2, pz, active)
    for step in range(1, steps + 1):
        if split:
            vz += -9.81 * 0.5 * dt
            decay = dt * coefficient * tl.sqrt(vx * vx + vy * vy + vz * vz)
            # The series avoids cancellation in log(1 + decay) near zero.
            denom = 1.0 + decay
            factor = tl.where(decay < 1e-3, 1.0 - 0.5 * decay + decay * decay / 3.0,
                              tl.log(denom) / tl.maximum(denom - 1.0, 1e-6))
            px += dt * vx * factor
            py += dt * vy * factor
            pz += dt * vz * factor
            vx /= 1.0 + decay
            vy /= 1.0 + decay
            vz = vz / (1.0 + decay) - 9.81 * 0.5 * dt
        else:
            friction = -coefficient * tl.sqrt(vx * vx + vy * vy + vz * vz)
            vx += dt * friction * vx
            vy += dt * friction * vy
            vz += dt * (friction * vz - 9.81)
            px += dt * vx
            py += dt * vy
            pz += dt * vz
        dest = slot + (step * count) * 3
        tl.store(out + dest, px, active)
        tl.store(out + dest + 1, py, active)
        tl.store(out + dest + 2, pz, active)


def integrate_cuda(
    pos: torch.Tensor, vel: torch.Tensor, drag: torch.Tensor, mass: float,
    dt: float, steps: int, split: bool,
) -> torch.Tensor:
    """Launch one program per block of independent trajectories."""
    count = pos.shape[0]
    out = pos.new_empty((steps + 1, count, 3))
    if count:
        block = 64
        _integrate_flight[(triton.cdiv(count, block),)](
            pos.contiguous(), vel.contiguous(), drag.contiguous(), out, count, mass, dt, steps, split, block,
            enable_fp_fusion=False, num_warps=2,
        )
    return out
