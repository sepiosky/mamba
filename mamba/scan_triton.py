"""Fused forward Triton kernel for the selective scan.

Each program handles one (batch, channel-block) tile and walks the time
axis sequentially with the per-state vector h held in registers. The
backward path re-runs the pure-PyTorch parallel scan under autograd to
recover gradients (functionally correct, but no faster than that path).
"""

from __future__ import annotations

import torch
from torch import Tensor

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:  # pragma: no cover - exercised only on CPU-only setups
    HAS_TRITON = False


def triton_available() -> bool:
    """True iff triton can be imported and we're on CUDA."""
    return HAS_TRITON and torch.cuda.is_available()


if HAS_TRITON:

    @triton.jit
    def _selective_scan_fwd_kernel(
        x_ptr, a_ptr, b_ptr, c_ptr, y_ptr,
        # sizes
        B, L, D, N,
        # strides for x: (B, L, D)
        sx_b, sx_l, sx_d,
        # strides for A_bar, B_bar: (B, L, D, N)
        sa_b, sa_l, sa_d, sa_n,
        sb_b, sb_l, sb_d, sb_n,
        # strides for C: (B, L, N)
        sc_b, sc_l, sc_n,
        # strides for y: (B, L, D)
        sy_b, sy_l, sy_d,
        BLOCK_D: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_d = tl.program_id(1)

        d_off = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        n_off = tl.arange(0, BLOCK_N)
        d_mask = d_off < D
        n_mask = n_off < N

        # State held in registers in fp32 for numerical safety.
        h = tl.zeros((BLOCK_D, BLOCK_N), dtype=tl.float32)

        # Base pointers per (b, d_block) — increment by stride_l each timestep.
        a_base = a_ptr + pid_b * sa_b + d_off[:, None] * sa_d + n_off[None, :] * sa_n
        b_base = b_ptr + pid_b * sb_b + d_off[:, None] * sb_d + n_off[None, :] * sb_n
        x_base = x_ptr + pid_b * sx_b + d_off * sx_d
        c_base = c_ptr + pid_b * sc_b + n_off * sc_n
        y_base = y_ptr + pid_b * sy_b + d_off * sy_d

        mask_dn = d_mask[:, None] & n_mask[None, :]

        for t in range(0, L):
            a = tl.load(a_base + t * sa_l, mask=mask_dn, other=0.0).to(tl.float32)
            bb = tl.load(b_base + t * sb_l, mask=mask_dn, other=0.0).to(tl.float32)
            xt = tl.load(x_base + t * sx_l, mask=d_mask, other=0.0).to(tl.float32)
            ct = tl.load(c_base + t * sc_l, mask=n_mask, other=0.0).to(tl.float32)

            h = a * h + bb * xt[:, None]
            y_t = tl.sum(ct[None, :] * h, axis=1)
            tl.store(y_base + t * sy_l, y_t, mask=d_mask)


def _triton_selective_scan_fwd(
    x: Tensor, A_bar: Tensor, B_bar: Tensor, C: Tensor
) -> Tensor:
    """Forward-only Triton fused scan. All inputs on CUDA; returns y on CUDA."""
    assert HAS_TRITON, "Triton not installed"
    assert x.is_cuda and A_bar.is_cuda and B_bar.is_cuda and C.is_cuda
    # Inputs may come in via autocast with different dtypes (e.g. x in bf16
    # but A_bar in fp32). The kernel casts each load to fp32 internally, so
    # different dtypes per pointer are fine; we just need contiguous memory.
    x = x.contiguous()
    A_bar = A_bar.contiguous()
    B_bar = B_bar.contiguous()
    C = C.contiguous()

    B, L, D = x.shape
    N = A_bar.shape[-1]
    y = torch.empty_like(x)

    # Round N up to the next power of two for tl.arange.
    BLOCK_N = max(triton.next_power_of_2(N), 16)
    BLOCK_D = 32 if D >= 32 else triton.next_power_of_2(D)

    grid = (B, triton.cdiv(D, BLOCK_D))
    _selective_scan_fwd_kernel[grid](
        x, A_bar, B_bar, C, y,
        B, L, D, N,
        x.stride(0), x.stride(1), x.stride(2),
        A_bar.stride(0), A_bar.stride(1), A_bar.stride(2), A_bar.stride(3),
        B_bar.stride(0), B_bar.stride(1), B_bar.stride(2), B_bar.stride(3),
        C.stride(0), C.stride(1), C.stride(2),
        y.stride(0), y.stride(1), y.stride(2),
        BLOCK_D=BLOCK_D, BLOCK_N=BLOCK_N,
    )
    return y


class _SelectiveScanFn(torch.autograd.Function):
    """Triton forward, pure-PyTorch backward."""

    @staticmethod
    def forward(ctx, x: Tensor, A_bar: Tensor, B_bar: Tensor, C: Tensor) -> Tensor:
        ctx.save_for_backward(x, A_bar, B_bar, C)
        return _triton_selective_scan_fwd(x, A_bar, B_bar, C)

    @staticmethod
    def backward(ctx, dy: Tensor):
        # Recompute through the pure-PyTorch parallel scan, then backprop.
        # We import locally to avoid a circular import at module load.
        from mamba.scan import parallel_scan_pytorch

        x, A_bar, B_bar, C = ctx.saved_tensors
        with torch.enable_grad():
            xd = x.detach().requires_grad_(x.requires_grad)
            Ad = A_bar.detach().requires_grad_(A_bar.requires_grad)
            Bd = B_bar.detach().requires_grad_(B_bar.requires_grad)
            Cd = C.detach().requires_grad_(C.requires_grad)
            y = parallel_scan_pytorch(xd, Ad, Bd, Cd)
            grads = torch.autograd.grad(
                y, [xd, Ad, Bd, Cd], grad_outputs=dy,
                allow_unused=True,
            )
        return grads


def triton_selective_scan(
    x: Tensor, A_bar: Tensor, B_bar: Tensor, C: Tensor
) -> Tensor:
    """Public entry point: matches the signature of `mamba.scan.selective_scan`."""
    return _SelectiveScanFn.apply(x, A_bar, B_bar, C)
