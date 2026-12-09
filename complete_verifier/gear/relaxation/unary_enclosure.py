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
"""Enclose a unary plane's residual over a covering interval partition.

For every cell I, interval(f(I)) - interval(a I + b) contains every
f(x) - (a*x+b) on I. The smallest lower residual / largest upper residual
therefore gives a valid intercept correction for the whole input interval.
The partition affects tightness only. Function images use the same declared
libm envelope as compiled CROWN's interval propagation (68 eps plus underflow).
"""
import torch
from auto_LiRPA.operators.s_shaped import BoundPow
from auto_LiRPA.operators.convex_concave import BoundExp, BoundLog
from auto_LiRPA.operators.activations import BoundSqr, BoundAbs

from .range_gap import GapInterval


@torch.no_grad()
def enclose_unary(node, x, lower_w, lower_b, upper_w, upper_b):
    finite = torch.isfinite(x.lower) & torch.isfinite(x.upper)
    lo = torch.where(finite, x.lower, 0.)
    hi = torch.where(finite, x.upper, 1.)
    fractions = torch.linspace(0, 1, 17, dtype=lo.dtype, device=lo.device)
    points = lo[..., None] * (1-fractions) + hi[..., None] * fractions
    points = points.clamp(min=lo[..., None], max=hi[..., None])
    left, right = points[..., :-1], points[..., 1:]
    cells = GapInterval(torch.minimum(left, right), torch.maximum(left, right))
    extra = [GapInterval(torch.as_tensor(inp.forward_value, device=lo.device)[..., None],
                         torch.as_tensor(inp.forward_value, device=lo.device)[..., None])
             for inp in node.inputs[1:]]
    if isinstance(node, BoundPow) and not extra:
        exponent = torch.as_tensor(node.exponent, device=lo.device)
        extra = [GapInterval(exponent, exponent)]
    finfo = torch.finfo(lo.dtype)
    eta = finfo.tiny

    def outward(value, direction, magnitude):
        error = magnitude * (68*finfo.eps) + 16*eta
        result = value + direction*error
        result = torch.where(torch.isnan(result) | torch.isinf(error), direction*torch.inf, result)
        return torch.nextafter(result, torch.full_like(result, direction*torch.inf))

    def intercept(weight, bias, lower):
        direction = -1 if lower else 1
        # For these functions every residual extremum is an endpoint or the
        # enclosed stationary point. This is tighter than covering the full box.
        domain_lo, domain_hi = torch.broadcast_tensors(lo, weight)[0], torch.broadcast_tensors(hi, weight)[0]
        if isinstance(node, BoundExp):
            root = torch.log(torch.where(weight > 0, weight, 1.))
            root_lo = torch.where(weight > 0, outward(root, -1, root.abs()), domain_lo)
            root_hi = torch.where(weight > 0, outward(root, 1, root.abs()), domain_lo)
        elif isinstance(node, BoundLog):
            root = torch.reciprocal(torch.where(weight > 0, weight, 1.))
            root_lo = torch.where(weight > 0, outward(root, -1, root.abs()), domain_lo)
            root_hi = torch.where(weight > 0, outward(root, 1, root.abs()), domain_lo)
        elif isinstance(node, BoundSqr):
            root = weight / 2
            root_lo, root_hi = outward(root, -1, root.abs()), outward(root, 1, root.abs())
        elif isinstance(node, BoundAbs):
            root_lo = root_hi = torch.zeros_like(weight)
        else:
            root_lo = root_hi = None
        domain = cells
        if root_lo is not None:
            root_lo = root_lo.clamp(min=domain_lo, max=domain_hi)
            root_hi = root_hi.clamp(min=domain_lo, max=domain_hi)
            domain = GapInterval(torch.stack([domain_lo, domain_hi, root_lo], -1),
                                 torch.stack([domain_lo, domain_hi, root_hi], -1))
        image = node.interval_propagate(domain, *extra)
        image_lo = outward(image.lower, -1, image.lower.abs())
        image_hi = outward(image.upper, 1, image.upper.abs())
        a, b = weight[..., None], bias[..., None]
        al = torch.where(a == 0, 0., a*domain.lower)
        au = torch.where(a == 0, 0., a*domain.upper)
        plane = (torch.maximum(al, au) if lower else torch.minimum(al, au)) + b
        endpoint = image_lo if lower else image_hi
        residual = endpoint - plane
        magnitude = torch.maximum(al.abs(), au.abs()) + b.abs()
        residual = outward(residual, direction, magnitude + plane.abs() + endpoint.abs())
        correction = residual.amin(-1) if lower else residual.amax(-1)
        correction = correction.clamp(max=0) if lower else correction.clamp(min=0)
        corrected = outward(bias + correction, direction, bias.abs()+correction.abs())
        return torch.where(finite, corrected, direction*torch.inf)

    return intercept(lower_w, lower_b, True), intercept(upper_w, upper_b, False)
