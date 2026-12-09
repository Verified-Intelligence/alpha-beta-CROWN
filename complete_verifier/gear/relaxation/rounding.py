#########################################################################
##   This file is part of the α,β-CROWN (alpha-beta-CROWN) verifier    ##
##                                                                     ##
##   Copyright (C) 2021-2026 The α,β-CROWN Team                        ##
##   Team leaders:                                                     ##
##          Faculty:   Huan Zhang <huan@huan-zhang.com> (UIUC)         ##
##          Student:   Xiangru Zhong <xiangru4@illinois.edu> (UIUC)    ##
##                                                                     ##
##   See CONTRIBUTORS for all current and past developers in the team. ##
##                                                                     ##
##     This program is licensed under the BSD 3-Clause License,        ##
##        contained in the LICENSE file in the repository root.       ##
##                                                                     ##
#########################################################################
"""Outward rounding margins for floating-point affine concretization."""
import torch

from auto_LiRPA.patches import Patches
from auto_LiRPA.utils import eyeC


class _EnclosedEndpoint(torch.autograd.Function):
    @staticmethod
    def forward(ctx, computed, enclosed):
        ctx.save_for_backward(torch.isfinite(computed))
        return enclosed.clone()

    @staticmethod
    def backward(ctx, gradient):
        finite, = ctx.saved_tensors
        return torch.where(finite, gradient, 0.), None


def with_finite_gradient(computed, enclosed):
    """Use the enclosed value and retain gradients through finite computations."""
    if torch.is_grad_enabled() and computed.requires_grad:
        return _EnclosedEndpoint.apply(computed, enclosed)
    return enclosed


def cast_outward(value, dtype, sign):
    """Store a lower (-1) or upper (+1) bound in the target dtype."""
    if value.dtype == dtype:
        return value
    rounded = value.to(dtype)
    with torch.no_grad():
        inward = rounded > value if sign == -1 else rounded < value
        enclosed = torch.where(inward, torch.nextafter(
            rounded, torch.full_like(rounded, sign * torch.inf)), rounded)
    return with_finite_gradient(rounded, enclosed)


def outward(value, magnitude, operations, sign):
    """Enclose a rounded expression given its rounded magnitude reduction."""
    finfo = torch.finfo(value.dtype)
    ku = operations * (finfo.eps / 2)
    reduced = value.dtype == torch.float32 and (
        (value.is_cuda and torch.backends.cuda.matmul.fp32_precision == 'tf32')
        or (value.device.type == 'cpu'
            and torch.backends.mkldnn.matmul.fp32_precision in ('tf32', 'bf16')))
    with torch.no_grad():
        if ku >= .5 or reduced:
            enclosed = torch.full_like(value, sign * torch.inf)
        else:
            # Both value and magnitude have at most operations rounding steps.
            error = ku / (1 - 2 * ku) * magnitude + (operations + 1) * finfo.tiny
            enclosed = torch.nextafter(value + sign * error, torch.full_like(value, sign * torch.inf))
            available = torch.isfinite(value) & torch.isfinite(error) & (error >= 0)
            enclosed = torch.where(available, enclosed, sign * torch.inf)
    return with_finite_gradient(value, enclosed)


def box_center_radius(lower, upper):
    """Compute box geometry with a scaled fallback at finite overflow."""
    center = (lower + upper) / 2
    radius = (upper - lower) / 2
    return (torch.where(torch.isfinite(center), center, lower / 2 + upper / 2),
            torch.where(torch.isfinite(radius), radius, upper / 2 - lower / 2))


def affine_box_bounds(A, b, lower, upper):
    """Enclose A*x+b on explicit (batch, coordinates) box endpoints."""
    # Keep the temporary storage bounded for large dense coefficient matrices.
    batches = max(A.shape[0], lower.shape[0])
    block = max(1, (1 << 20) // max(batches * A.shape[-1], 1))
    if A.shape[-2] > block:
        parts = []
        for start in range(0, A.shape[-2], block):
            bias = (b[..., start:start + block] if isinstance(b, torch.Tensor)
                    and b.ndim and b.shape[-1] == A.shape[-2] else b)
            parts.append(affine_box_bounds(A[..., start:start + block, :], bias, lower, upper))
        return tuple(torch.cat(side, dim=-1) for side in zip(*parts))

    dtype = torch.promote_types(torch.float32, A.dtype)
    for term in (b, lower, upper):
        if isinstance(term, torch.Tensor):
            dtype = torch.promote_types(dtype, term.dtype)
    A, lower, upper = (v.to(torch.float64) for v in (A, lower, upper))
    b = b.to(torch.float64) if isinstance(b, torch.Tensor) else b
    with torch.autocast(device_type=A.device.type, enabled=False):
        lo, hi = lower.unsqueeze(-2), upper.unsqueeze(-2)
        center = lo / 2 + hi / 2
        center = torch.where(torch.isfinite(center), center, 0.)
        # Keep the midpoint subgradient at zero, including unbounded boxes.
        left = A * torch.where(A == 0, center, torch.where(A >= 0, lo, hi))
        right = A * torch.where(A == 0, center, torch.where(A >= 0, hi, lo))
        magnitude = (torch.where(A == 0, 0., A.abs() * torch.maximum(lo.abs(), hi.abs()))
                     .sum(-1) + (b.abs() if isinstance(b, torch.Tensor) else abs(b)))
        low, high = left.sum(-1) + b, right.sum(-1) + b
    n = 2 * A.shape[-1] + 8
    # A signed coordinate selection with zero bias preserves an exact endpoint.
    exact = ((A == 0) | (A.abs() == 1)).all(-1) & ((A != 0).sum(-1) <= 1) & (b == 0)
    low = torch.where(exact & torch.isfinite(low), low, outward(low, magnitude, n, -1))
    high = torch.where(exact & torch.isfinite(high), high, outward(high, magnitude, n, 1))
    return cast_outward(low, dtype, -1), cast_outward(high, dtype, 1)


def finite_abs(value):
    """Magnitude of finite terms only; infinities already give vacuous bounds."""
    return torch.where(torch.isfinite(value), value.abs(), 0)


# Largest |A| temporary, in elements, that abs_matvec materializes at once (1 GiB in
# float64); a dense A with more rows than fit is multiplied in blocks of rows.
DENSE_BLOCK_ELEMS = 1 << 27


def abs_matvec(A, vector, finite=True):
    """|A| @ vector for a dense A (..., N, X) and a vector (..., X, 1), N rows at a time.

    |A| is a full copy of A, and finite_abs adds two more (mask and values): on
    a (2, 22780, 6613) constraint matrix those were 8.5 GiB at once. A matrix within
    DENSE_BLOCK_ELEMS takes the single product; the rows of larger ones are independent
    dot products, so blocks give the same result. finite=False is a plain abs."""
    absolute = finite_abs if finite else torch.abs
    rows = A.shape[-2]
    block = max(1, DENSE_BLOCK_ELEMS * rows // max(A.numel(), 1))
    if rows <= block:
        return absolute(A).matmul(vector)
    return torch.cat([absolute(A.narrow(-2, start, min(block, rows - start))).matmul(vector)
                      for start in range(0, rows, block)], dim=-2)


def rounding_error(magnitude, n, bias=0):
    r"""Enclose rounding in a dot product and its bias accumulation.

    fl(sum a_i x_i + b) differs from the exact value by at most
    gamma_n * (sum |a_i x_i| + |b|), where gamma_n = n u / (1 - n u).
    We use (n + 16) * torch.finfo(dtype).eps * 4: the factor 4 and +16
    leave a safety margin for the reductions' association order and bias
    accumulation. The error stays in the bound's dtype (2**-52 for float64,
    2**-23 for float32). Non-finite operands are excluded from the magnitude.
    """
    if isinstance(bias, torch.Tensor):
        magnitude = magnitude + finite_abs(bias)
    else:
        magnitude = magnitude + abs(bias)
    return magnitude * ((n + 16) * torch.finfo(magnitude.dtype).eps * 4)


def widen_bound(bound, error, sign):
    """Widen endpoints; an infinite rounding error gives a vacuous bound."""
    widened = torch.where(torch.isfinite(bound), bound + sign * error, bound)
    # Finite operands can overflow both the dot product and its magnitude.
    # An infinite error must give a vacuous endpoint, including for +inf
    # lower bounds or -inf upper bounds produced by that overflow.
    return torch.where(torch.isposinf(error), sign * torch.inf, widened)


def box_rounding_error(A, x_L, x_U, bias=0, input_shape=None, abs_A=None):
    """One absolute dot product over the largest box endpoint magnitudes.

    abs_A: finite_abs(A) when the caller already has it (dense A only)."""
    max_abs = finite_abs(torch.maximum(x_L.abs(), x_U.abs()))
    if isinstance(A, eyeC):
        magnitude = max_abs.flatten(1)  # flatten, not reshape(-1): a batch may be empty
        n = 1
    elif isinstance(A, Patches):
        if A.identity:
            magnitude, n = max_abs, 1
        else:
            patches = A.create_similar(patches=finite_abs(A.patches))
            magnitude = patches.matmul(max_abs, input_shape=input_shape)
            n = A.patches.shape[-3] * A.patches.shape[-2] * A.patches.shape[-1]
    else:
        max_abs = max_abs.flatten(1).unsqueeze(-1)
        if abs_A is None:
            magnitude = abs_matvec(A, max_abs).squeeze(-1)
        else:
            magnitude = abs_A.matmul(max_abs).squeeze(-1)
        n = A.shape[-1]
    return rounding_error(magnitude, n, bias)


def coefficient_terms(A):
    """Number of input elements reduced by one coefficient row."""
    if isinstance(A, eyeC) or (isinstance(A, Patches) and A.identity):
        return 1
    if isinstance(A, Patches):
        return A.patches.shape[-3] * A.patches.shape[-2] * A.patches.shape[-1]
    return A[0, 0].numel()


def add_bound(first, second, sign):
    """Enclose one rounded addition of enclosed bounds: its error is at most
    u * |result|, and an exact cancellation is exact."""
    result = first + second
    return widen_bound(result, rounding_error(finite_abs(result), 1), sign)
