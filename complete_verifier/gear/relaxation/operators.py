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
"""Named GEAR operators, with explicit bound-time parent dispatch."""
import math
import numpy as np
import torch
from torch import Tensor
from torch.nn import Module
from torch.autograd import Function
from typing import Dict, Optional, Tuple
from collections import OrderedDict
from auto_LiRPA.bound_ops import *
from auto_LiRPA.utils import *
from auto_LiRPA.operators.activation_base import BoundActivation, BoundOptimizableActivation, secant_slope
from auto_LiRPA.operators.s_shaped import BoundSShaped
from auto_LiRPA.operators.bivariate import MulHelper as MasterMulHelper
from .clampmult import multiply_by_A_signs
from .rounding import finite_abs, rounding_error, widen_bound
from .range_gap import GapInterval as Interval, defer_check, deferring
from .undefined_rows import UndefinedRelaxation, finite_bounds


class RelaxationCache:
    face_tangent_alpha = False

    def add_linear_relaxation(self, mask, type, k, x0, y0=None):
        if y0 is None:
            y0 = self.forward(x0)

        if type == 'lower':
            w_out, b_out = self.lw, self.lb
        else:
            w_out, b_out = self.uw, self.ub

        if mask is None:
            if isinstance(k, Tensor) and k.ndim > 0:
                w_out[:] = k
            else:
                w_out.fill_(k)
        elif deferring():
            w_out.copy_(torch.where(mask, k.to(w_out) if isinstance(k, Tensor) else k, w_out))
        else:
            w_out[..., mask] = (k[..., mask].to(w_out) if isinstance(k, Tensor)
                                else k)

        if (not isinstance(x0, Tensor) and x0 == 0
                and not isinstance(y0, Tensor) and y0 == 0):
            pass
        else:
            b = -x0 * k + y0
            if mask is None:
                if b.ndim > 0:
                    b_out[:] = b
                else:
                    b_out.fill_(b)
            elif deferring():
                b_out.copy_(torch.where(mask, b, b_out))
            else:
                b_out[..., mask] = b[..., mask]

    def faces(self, x, K=0, free_tangent=False, restore=True):
        """Faces of this operator's own relaxation on the bounds of x: the default lower and upper line and, for a
        tangent-alpha operator, bound_relax in opt mode at K tangent points l + (u - l) k / (K - 1) (Exp:
        optionally with free_tangent). The node's state is restored afterwards; restore=False leaves the relaxation's
        state on the node (a private copy of it, compiled_crown: dynamo cannot trace the snapshot). Returns (lower,
        upper, default lower weights, default upper weights)."""
        shape = x.lower.shape
        full = lambda t: torch.broadcast_to(torch.as_tensor(t, dtype=x.lower.dtype, device=x.lower.device), shape)
        saved = self.__dict__.copy() if restore else None
        self._certify_relaxation = True
        opts = self.options if isinstance(getattr(self, 'options', None), dict) else None
        had_ft, saved_ft = (opts is not None and 'free_tangent' in opts), (opts or {}).get('free_tangent')
        try:
            self.opt_stage = None
            self.bound_relax(x, init=True)
            lower = [((full(self.lw),), full(self.lb))]
            upper = [((full(self.uw),), full(self.ub))]
            if self.face_tangent_alpha and K > 1:
                if free_tangent and opts is not None:
                    opts['free_tangent'] = True
                w = torch.linspace(0, 1, K, dtype=x.lower.dtype, device=x.lower.device)
                a = x.lower.unsqueeze(0) + (x.upper - x.lower).unsqueeze(0) * w.view(K, *[1] * len(shape))
                anchor = getattr(self, 'face_anchor', None)
                if anchor is not None:
                    a[-1] = anchor.to(x.lower).expand_as(x.lower).clamp(min=x.lower, max=x.upper)
                self.opt_stage, self._start = 'opt', '_faces'
                self.alpha = {'_faces': torch.stack([a, a])}
                self.bound_relax(x, init=True, dim_opt=K)
                lw, lb, uw, ub = (torch.broadcast_to(t, (2, K, *shape))[0]
                                  for t in (self.lw, self.lb, self.uw, self.ub))
                lower += [((lw[k],), lb[k]) for k in range(K)]
                upper += [((uw[k],), ub[k]) for k in range(K)]
        finally:
            if restore:
                self.__dict__.clear()
                self.__dict__.update(saved)
            if opts is not None:
                if had_ft:
                    opts['free_tangent'] = saved_ft
                else:
                    opts.pop('free_tangent', None)
        one = torch.zeros(len(lower), *shape, dtype=x.lower.dtype, device=x.lower.device)
        one[0] = 1
        return lower, upper, one, one.clone()

    require_finite_relaxation_bounds = finite_bounds

    def relaxation_cache_key(self, *inputs):
        """Key under which the current relaxation may be reused, or None.

        A non-optimised relaxation is a function of the input bounds only. CROWN
        rebuilds it on every backward pass, and one compute_bounds call runs a
        backward pass per intermediate node, so on a deep graph the same
        relaxation is rebuilt hundreds of times (Case57: 186 s of a 250 s bound
        pass). The key holds the bound tensors themselves, so their storage cannot
        be freed and reused under the same id, plus their in-place version.
        Anything that depends on the start node (alpha init/opt/reuse) is never
        cached.
        """
        if deferring() or not self.get_bound_opt('relaxation_cache', True):
            return None
        if getattr(self, 'opt_stage', None) is not None:
            return None
        key = [getattr(self, '_certify_relaxation', False),
               self.bound_opts.get('fp_enclosure', {}).get('affine_backward', False)]
        for inp in inputs:
            lower, upper = getattr(inp, 'lower', None), getattr(inp, 'upper', None)
            if not isinstance(lower, Tensor) or not isinstance(upper, Tensor):
                return None
            key += [lower, upper, lower._version, upper._version]
        return tuple(key)

    def relaxation_cache_lookup(self, key):
        """Restore the cached relaxation for `key`; True on a hit."""
        cached = getattr(self, '_relaxation_cache', None)
        if key is None or cached is None or len(cached[0]) != len(key):
            return False
        old_key, values = cached
        for a, b in zip(old_key, key):
            if isinstance(a, Tensor):
                if a is not b:
                    return False
            elif a != b:
                return False
        for name, value in zip(self._relaxation_attrs, values):
            setattr(self, name, value)
        return True

    def relaxation_cache_store(self, key):
        if key is None:
            self._relaxation_cache = None
            return
        self._relaxation_cache = (
            key, tuple(getattr(self, name, None) for name in self._relaxation_attrs))

    def restrict_input_domain(self, lower, *, min_lower=None, operator):
        """Intersect an input interval with a partial operator's real domain.

        `sqrt`, `log` and non-integer `pow` are undefined outside their domain,
        so no point there can belong to a feasible point of a well-posed
        problem: intersecting the interval with the domain is a *sound
        tightening*, not an approximation. Doing so lets verification continue
        where the alternative is aborting the whole run.

        The tightening is applied in place, so it also propagates to any other
        consumer of the same node -- which is correct for the same reason.

        Returns the tightened tensor when the option is enabled, else None so
        the caller falls back to raising. A new tensor is returned rather than
        mutating in place: the stored bound may be aliased or broadcast, and
        clamping through such a view would corrupt unrelated state.
        """
        if not self.get_bound_opt('domain_aware_ops', False):
            return None
        if min_lower is None or not isinstance(lower, Tensor):
            return None
        violated = lower < min_lower
        if violated.any() and self.get_bound_opt(
                'domain_aware_ops_verbose', False):
            node = getattr(self, 'name', None) or self.__class__.__name__
            print(f'    [domain] {operator} {node}: restricted '
                  f'{int(violated.sum().item())} entries to >= {min_lower} '
                  f'(worst was {float(lower[violated].min().item()):.6g})')
        return lower.clamp(min=min_lower)

    _relaxation_attrs = ('lw', 'lb', 'uw', 'ub')

    def bound_relax(self, *inputs, **kwargs):
        key = self.relaxation_cache_key(*inputs)
        if not self.relaxation_cache_lookup(key):
            self._relaxation_impl(*inputs, **kwargs)
            certified = (getattr(self, '_certify_relaxation', False)
                         or self.bound_opts.get('fp_enclosure', {}).get('affine_backward', False))
            if certified and isinstance(self, BoundActivation):
                from .unary_enclosure import enclose_unary
                if (len(inputs) != 1 or not isinstance(self.lw, Tensor)
                        or self.lw.shape[-len(inputs[0].lower.shape):] != inputs[0].lower.shape
                        or getattr(self, 'loss_fusion', False)):
                    raise ValueError(f'Unsupported certified unary relaxation: {type(self).__name__}')
                lb, ub = enclose_unary(self, inputs[0], self.lw, self.lb, self.uw, self.ub)
                from .rounding import with_finite_gradient
                self.lb = with_finite_gradient(self.lb, lb)
                self.ub = with_finite_gradient(self.ub, ub)
            self.relaxation_cache_store(key)

class _DomainRestricted:
    """Read-only view of a bound node with its lower bound tightened to the
    operator's real domain. Attribute access falls through to the original."""

    __slots__ = ('_node', 'lower')

    def __init__(self, node, lower):
        object.__setattr__(self, '_node', node)
        object.__setattr__(self, 'lower', lower)

    def __getattr__(self, item):
        return getattr(object.__getattribute__(self, '_node'), item)

class MulHelper(MasterMulHelper):
    """Handle linear relaxation for multiplication.

    This helper can be used by BoundMul, BoundMatMul,
    BoundLinear (with weight perturbation).
    """



    @staticmethod
    def get_relaxation(x_l: Tensor, x_u: Tensor, y_l: Tensor, y_u: Tensor,
                       opt_stage: Optional[str],
                       alphas: Optional[Dict[str, Tensor]],
                       start_name: Optional[str],
                       middle: bool = False,
                       adaptive_r: Optional[Tuple[Tensor, Tensor]] = None,
                      ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        if opt_stage in ['opt', 'reuse'] and alphas is not None and start_name in alphas:
            assert x_l.ndim == y_l.ndim
            ns = start_name
            alphas[ns].data[:] = alphas[ns].data[:].clamp(min=0, max=1)
            return MulHelper.interpolated_relaxation(
                x_l, x_u, y_l, y_u, alphas[ns][:2], alphas[ns][2:4])
        elif adaptive_r is not None:
            r_l, r_u = adaptive_r
            ret = MulHelper.interpolated_relaxation(
                x_l, x_u, y_l, y_u, r_l, r_u)
            if opt_stage in ['opt', 'reuse']:
                return tuple(r.unsqueeze(0).unsqueeze(0).expand(2, 1, *r.shape) for r in ret)
            return ret
        else:
            ret = MulHelper.interpolated_relaxation(
                x_l, x_u, y_l, y_u, middle=middle)
            if opt_stage in ['opt', 'reuse']:
                # Expand to (2, 1, *shape) for compatibility with optimized bound backward
                return tuple(r.unsqueeze(0).unsqueeze(0).expand(2, 1, *r.shape) for r in ret)
            return ret

    @staticmethod
    def get_forward_relaxation(x_l, x_u, y_l, y_u, opt_stage, alpha, start_name):
        # Broadcast
        # FIXME perhaps use a more efficient way
        x_l = x_l + torch.zeros_like(y_l)
        x_u = x_u + torch.zeros_like(y_u)
        y_l = y_l + torch.zeros_like(x_l)
        y_u = y_u + torch.zeros_like(x_u)
        return MulHelper.get_relaxation(x_l, x_u, y_l, y_u, opt_stage, alpha, start_name)


class Mul(RelaxationCache, BoundMul):
    _relaxation_impl = BoundMul.bound_relax
    require_finite_relaxation_bounds = finite_bounds

    def faces(self, x, y, exact_ties=None):
        """The four McCormick faces, MulHelper.interpolated_relaxation at r in {1, 0} on each side, and the default
        relaxation as weights on them (r on the face r=1, 1 - r on r=0). exact_ties: coeff_aware's choice by
        _coeff_aware_r_exact (None: the node's coeff_aware_exact). Returns (lower, upper, weights, weights)."""
        x_l, x_u, y_l, y_u = (t.to(dtype=self.output_dtype) for t in (x.lower, x.upper, y.lower, y.upper))
        zero = torch.zeros_like(x_l) + torch.zeros_like(y_l)
        x_l, x_u, y_l, y_u = x_l + zero, x_u + zero, y_l + zero, y_u + zero
        one = torch.ones_like(zero)
        f1 = MulHelper.interpolated_relaxation(x_l, x_u, y_l, y_u, one, one)
        f0 = MulHelper.interpolated_relaxation(x_l, x_u, y_l, y_u, zero, zero)
        r = None
        if self.coeff_aware:
            r = self._compute_coeff_aware_r(x_l, x_u, y_l, y_u)
        elif self.adaptive:
            r = self._compute_adaptive_r(x_l, x_u, y_l, y_u)
        if r is None:
            r = (one * (0.5 if self.middle else 1.0),) * 2
        r_l, r_u = r
        lower = [((f1[0], f1[1]), f1[2]), ((f0[0], f0[1]), f0[2])]
        upper = [((f1[3], f1[4]), f1[5]), ((f0[3], f0[4]), f0[5])]
        return lower, upper, torch.stack([r_l, 1 - r_l]), torch.stack([r_u, 1 - r_u])


    def __init__(self, attr=None, inputs=None, output_index=0, options=None):
        BoundOptimizableActivation.__init__(self, attr, inputs, output_index, options)
        self.mul_helper = MulHelper()
        if options is None:
            options = {}
        # middle=True averages the two McCormick envelopes, halving the worst-case
        # pointwise gap versus picking a single vertex envelope. It is the safer
        # default for pure CROWN (no alpha). adaptive=True overrides middle and
        # picks between the two McCormick planes per-element based on the forward
        # operating point. coeff_aware=True (highest precedence among the three)
        # picks per-element by maximizing min_box(P_l) for the lower plane and
        # minimizing max_box(P_u) for the upper plane, independent of the upstream
        # last_A. All choices are sound McCormick envelopes, so any per-element
        # pick is sound.
        mul_opts = options.get('mul', {})
        self.coeff_aware = mul_opts.get('coeff_aware', True)
        self.middle = mul_opts.get('middle', True)
        self.adaptive = mul_opts.get('adaptive', False)
        if self.coeff_aware:
            # coeff_aware wins over both middle and adaptive
            self.middle = False
            self.adaptive = False

    def get_relaxation_opt(self, x_l, x_u, y_l, y_u):
        if self.output_dtype is None:
            raise RuntimeError(
                f'Output dtype is unavailable for node {self.name}')
        # Multiplication promotes its floating-point operands during forward.
        # Apply the same promotion locally before combining bounds in one
        # relaxation; the bounds stored on the input nodes remain unchanged.
        x_l = x_l.to(dtype=self.output_dtype)
        x_u = x_u.to(dtype=self.output_dtype)
        y_l = y_l.to(dtype=self.output_dtype)
        y_u = y_u.to(dtype=self.output_dtype)
        adaptive_r = None
        if self.opt_stage not in ['opt', 'reuse']:
            if self.coeff_aware:
                adaptive_r = self._compute_coeff_aware_r(x_l, x_u, y_l, y_u)
            elif self.adaptive:
                adaptive_r = self._compute_adaptive_r(x_l, x_u, y_l, y_u)
        return self.mul_helper.get_relaxation(
            x_l, x_u, y_l, y_u, self.opt_stage, getattr(self, 'alpha', None),
            getattr(self, '_start', None), middle=self.middle,
            adaptive_r=adaptive_r)

    def _compute_adaptive_r(self, x_l, x_u, y_l, y_u):
        """Pick McCormick lower/upper plane per element based on forward operating point.

        Both candidate planes are valid envelopes of x*y on the box; selecting
        one of them element-wise is still a valid relaxation.

        Lower planes:
          P1 (r_l=1): z ≥ y_l·x + x_l·y − x_l·y_l, pointwise gap (x−x_l)(y−y_l).
          P2 (r_l=0): z ≥ y_u·x + x_u·y − x_u·y_u, pointwise gap (x_u−x)(y_u−y).
        Upper planes:
          P1 (r_u=1): z ≤ y_u·x + x_l·y − y_u·x_l, pointwise gap (x−x_l)(y_u−y).
          P2 (r_u=0): z ≤ y_l·x + x_u·y − y_l·x_u, pointwise gap (x_u−x)(y−y_l).

        Returns None (caller falls back to middle envelope) when either forward
        value is unavailable — at the box center the criterion is degenerate,
        and middle strictly dominates a binary vertex pick in max-gap.
        """
        x_star = getattr(self.inputs[0], 'forward_value', None)
        y_star = getattr(self.inputs[1], 'forward_value', None)
        if x_star is None or y_star is None:
            return None
        x_star = x_star + torch.zeros_like(x_l)
        y_star = y_star + torch.zeros_like(y_l)
        # Clamp operating point into [l, u] so gap computations are non-negative.
        x_star = torch.min(torch.max(x_star, x_l), x_u)
        y_star = torch.min(torch.max(y_star, y_l), y_u)
        dxl, dxu = x_star - x_l, x_u - x_star
        dyl, dyu = y_star - y_l, y_u - y_star
        r_l = (dxl * dyl <= dxu * dyu).to(x_l.dtype)
        r_u = (dxl * dyu <= dxu * dyl).to(x_l.dtype)
        return r_l, r_u

    @staticmethod
    def _affine_min_box(a, b, c, x_l, x_u, y_l, y_u):
        """min over the box of P(x,y) = a*x + b*y + c. Each linear term hits its
        min at x_l if a>=0 else x_u (and analogously for b)."""
        x_min = torch.where(a >= 0, x_l, x_u)
        y_min = torch.where(b >= 0, y_l, y_u)
        return a * x_min + b * y_min + c

    @staticmethod
    def _affine_max_box(a, b, c, x_l, x_u, y_l, y_u):
        """max over the box of P(x,y) = a*x + b*y + c."""
        x_max = torch.where(a >= 0, x_u, x_l)
        y_max = torch.where(b >= 0, y_u, y_l)
        return a * x_max + b * y_max + c

    def _compute_coeff_aware_r(self, x_l, x_u, y_l, y_u):
        """Pick McCormick lower/upper plane per element by box-aware CROWN-side score.

        Lower candidates (sound: P_l <= x*y on the box):
          P1_l: a=y_l, b=x_l, c=-x_l*y_l   (touches at corner (x_l, y_l))
          P2_l: a=y_u, b=x_u, c=-x_u*y_u   (touches at corner (x_u, y_u))
        Upper candidates (sound: P_u >= x*y on the box):
          P1_u: a=y_u, b=x_l, c=-y_u*x_l   (touches at (x_l, y_u))
          P2_u: a=y_l, b=x_u, c=-y_l*x_u   (touches at (x_u, y_l))

        Through one CROWN backward step the local lower-bound contribution is
          last_lA_pos . P_l + last_lA_neg . P_u
        followed by min/max over the upstream box. To maximize that local
        contribution independently of last_A magnitude, pick the lower plane
        with the larger min over the box, and the upper plane with the smaller
        max over the box.
        """
        # Broadcast bounds to a common shape so the elementwise selection works
        # regardless of broadcast dimensions in x and y.
        x_l_b = x_l + torch.zeros_like(y_l)
        x_u_b = x_u + torch.zeros_like(y_u)
        y_l_b = y_l + torch.zeros_like(x_l)
        y_u_b = y_u + torch.zeros_like(x_u)

        # Lower planes
        a1l, b1l, c1l = y_l_b, x_l_b, -x_l_b * y_l_b
        a2l, b2l, c2l = y_u_b, x_u_b, -x_u_b * y_u_b
        min_p1l = Mul._affine_min_box(a1l, b1l, c1l, x_l_b, x_u_b, y_l_b, y_u_b)
        min_p2l = Mul._affine_min_box(a2l, b2l, c2l, x_l_b, x_u_b, y_l_b, y_u_b)
        # r_l == 1 selects P1_l (consistent with interpolated_relaxation convention
        # where r_l interpolates from y_u toward y_l as r_l goes from 0 to 1).
        r_l = (min_p1l >= min_p2l).to(x_l_b.dtype)

        # Upper planes
        a1u, b1u, c1u = y_u_b, x_l_b, -y_u_b * x_l_b
        a2u, b2u, c2u = y_l_b, x_u_b, -y_l_b * x_u_b
        max_p1u = Mul._affine_max_box(a1u, b1u, c1u, x_l_b, x_u_b, y_l_b, y_u_b)
        max_p2u = Mul._affine_max_box(a2u, b2u, c2u, x_l_b, x_u_b, y_l_b, y_u_b)
        # r_u == 1 selects P1_u (interpolated_relaxation goes from y_l toward y_u
        # as r_u goes from 0 to 1).
        r_u = (max_p1u <= max_p2u).to(x_l_b.dtype)

        return r_l, r_u



    @staticmethod
    def interval_propagate_both_perturbed(*v):
        x, y = v[0], v[1]
        if x is y:
            # A shortcut for x * x.
            h_L, h_U = v[0].lower, v[0].upper
            r0 = h_L * h_L
            r1 = h_U * h_U
            # When h_L < 0, h_U > 0, lower bound is 0.
            # When h_L < 0, h_U < 0, lower bound is h_U * h_U.
            # When h_L > 0, h_U > 0, lower bound is h_L * h_L.
            l = F.relu(h_L) - F.relu(-h_U)
            upper = torch.fmax(r0, r1)
            upper = torch.where(
                upper.isnan(), torch.full_like(upper, float('inf')), upper)
            return Interval(l * l, upper)

        r0 = x.lower * y.lower
        r1 = x.lower * y.upper
        r2 = x.upper * y.lower
        r3 = x.upper * y.upper
        # 0 * (±inf) → NaN. torch.min / torch.max propagate NaN, which would
        # taint both sides of the interval. Ignoring the NaN corner can be
        # unsound (for example [0, 1] * [inf, inf] would get lower=+inf), so
        # fail closed to an unbounded interval for affected entries.
        corner_nan = r0.isnan() | r1.isnan() | r2.isnan() | r3.isnan()
        lower = torch.fmin(torch.fmin(r0, r1), torch.fmin(r2, r3))
        upper = torch.fmax(torch.fmax(r0, r1), torch.fmax(r2, r3))
        if deferring() or corner_nan.any():
            lower = torch.where(
                corner_nan, torch.full_like(lower, float('-inf')), lower)
            upper = torch.where(
                corner_nan, torch.full_like(upper, float('inf')), upper)

        return Interval(lower, upper)

    def interval_propagate(self, x, y):
        from .range_gap import scale_gap
        x_gap, y_gap = getattr(x, 'range_gap', None), getattr(y, 'range_gap', None)
        gap = scale_gap(x_gap, y.lower, y.upper) if x_gap is not None else scale_gap(y_gap, x.lower, x.upper)
        result = BoundMul.interval_propagate(self, x, y)
        return Interval(result.lower, result.upper, gap)


class Sqr(RelaxationCache, BoundSqr):
    def require_finite_relaxation_bounds(self, lower, upper, *, operator, input_index=0):
        return finite_bounds(self, lower, upper, operator=operator,
                             input_index=input_index, convex_tangent_lower=True)

    _relaxation_impl = BoundSqr.bound_relax

    def interval_propagate(self, *v):
        result = BoundSqr.interval_propagate(self, *v)
        lower, upper = result.lower, result.upper
        if getattr(v[0], 'range_gap', None) is not None:
            from gear.relaxation.range_gap import square_gap_lower
            lower = torch.maximum(lower, square_gap_lower(getattr(v[0], 'range_gap', None)))
        return Interval(lower, upper)


class Log(RelaxationCache, BoundLog):

    def forward(self, x):
        if getattr(self, 'require_positive_base', False):
            if not defer_check(x <= 0) and (x <= 0).any():
                raise ValueError('Variable-power rewriting requires a strictly positive base domain.')
        return BoundLog.forward(self, x)

    def _check_real_domain(self, lower):
        if getattr(self, 'require_positive_base', False):
            if defer_check(lower <= 0):
                return None
            if (lower <= 0).any():
                raise ValueError('Variable-power rewriting requires a strictly positive base domain.')
        if (lower <= 0).any():
            # Intersect with the closure of the real domain x > 0 only: a positive
            # floor (range_l) would cut off feasible arguments in (0, floor) and
            # could invert the interval (hs025: argument 3.3e-16, upper 4.4e-16).
            restricted = self.restrict_input_domain(
                lower, min_lower=0.0, operator='log')
            if restricted is not None:
                return restricted
            raise OperatorDomainError(
                'log',
                'input bounds require a strictly positive lower bound',
            )

    def _relaxation_impl(self, x, init=False):
        restricted = self._check_real_domain(x.lower)
        if restricted is not None:
            x = _DomainRestricted(x, restricted)
        # log is unbounded below at 0+: no affine relaxation exists on an interval
        # whose lower end is 0 (after the restriction above: was <= 0).
        self.require_finite_relaxation_bounds(
            torch.where(x.lower > 0, x.lower, torch.full_like(x.lower, -torch.inf)),
            x.upper, operator='log')
        if init:
            self.init_linear_relaxation(x)
        rl, ru = self.forward(x.lower), self.forward(x.upper)
        du = x.upper - x.lower
        ku = (ru - rl) / du.clamp(min=epsilon)
        self.add_linear_relaxation(mask=None, type='lower', k=ku, x0=x.lower, y0=rl)
        # Parallel-tangent upper bound: make tangent slope equal to secant slope,
        # minimising max pointwise gap. For log, slope 1/m = (log(u)-log(l))/(u-l),
        # so m = (u-l)/log(u/l) — the logarithmic mean of l and u.
        dlog = (ru - rl).clamp(min=epsilon)
        m_parallel = du / dlog
        m_mid = (x.lower + x.upper) / 2
        # Fall back to midpoint when u≈l (both numerator and denominator tiny).
        m = torch.where(du > 1e-6, m_parallel, m_mid)
        m = torch.min(torch.max(m, x.lower), x.upper)
        # Clamping a positive tangent point changes its derivative and can put
        # the upper plane below log(x) on tiny intervals.
        k = torch.reciprocal(m)
        rm = self.forward(m)
        self.add_linear_relaxation(mask=None, type='upper', k=k, x0=m, y0=rm)

    def interval_propagate(self, *v):
        # NOTE adhoc implementation for loss fusion
        if self.loss_fusion:
            par = self.inputs[0].inputs[0].inputs[0]
            lower = torch.logsumexp(par.lower, dim=-1)
            upper = torch.logsumexp(par.upper, dim=-1)
            return Interval(lower, upper)
        restricted = self._check_real_domain(v[0].lower)
        if restricted is not None:
            v = (Interval(restricted, v[0].upper),) + tuple(v[1:])
        return BoundActivation.interval_propagate(self, *v)


class Sqrt(RelaxationCache, BoundSqrt):
    face_tangent_alpha = True

    def _ibp_constraint(self, node, delete_bounds_after_use=False):
        # Constraint IBP can reach a perturbed leaf directly. Its initialized
        # box is the leaf interval; master's ordinary leaf traversal raises.
        if isinstance(node, BoundInput) and not hasattr(node, 'cstr_interval'):
            if node.lower is not None and node.upper is not None:
                node.cstr_interval = Interval(node.lower, node.upper)
            else:
                node.cstr_interval = Interval(node.value, node.value)
            node.cstr_lower = node.cstr_interval.lower
            node.cstr_upper = node.cstr_interval.upper
        return Bound._ibp_constraint(self, node, delete_bounds_after_use)

    def _check_real_domain(self, lower):
        if (lower < 0).any():
            restricted = self.restrict_input_domain(
                lower, min_lower=0.0, operator='sqrt')
            if restricted is not None:
                return restricted
            raise OperatorDomainError(
                'sqrt',
                'input bounds require a non-negative lower bound',
            )

    def _relaxation_impl(self, x, init=False, dim_opt=None):
        restricted = self._check_real_domain(x.lower)
        if restricted is not None:
            x = _DomainRestricted(x, restricted)
        self.require_finite_relaxation_bounds(x.lower, x.upper, operator='sqrt')
        if init:
            self.init_linear_relaxation(x, dim_opt)

        # Check if alpha exists for this start_node (it may not exist when
        # final_layer_alpha_only=True in init_alpha).
        if self.opt_stage in ['opt', 'reuse'] and self._start in self.alpha:
            self.alpha[self._start].data[:2] = torch.min(torch.max(
                self.alpha[self._start].data[:2], x.lower), x.upper)
            mid = self.alpha[self._start]
        else:
            # Parallel-tangent: tangent slope = secant slope ⇒ 1/(2√m) = 1/(√l+√u),
            # so m = ((√l + √u) / 2)². Minimises the max pointwise tangent-to-f gap.
            sqrt_l_tmp = torch.sqrt(x.lower.clamp(min=0))
            sqrt_u_tmp = torch.sqrt(x.upper.clamp(min=0))
            mid = ((sqrt_l_tmp + sqrt_u_tmp) / 2) ** 2
            mid = torch.min(torch.max(mid, x.lower), x.upper)
        # The square-root derivative is infinite at zero, but a zero-width
        # interval at zero is represented exactly by the constant line y = 0.
        fixed_zero = (x.lower == 0) & (x.upper == 0)
        safe_mid = torch.where(fixed_zero, torch.ones_like(mid), mid)
        k = 0.5 / self.forward(safe_mid)
        k = torch.where(fixed_zero, torch.zeros_like(k), k)
        mid_value = self.forward(safe_mid)
        mid_value = torch.where(
            fixed_zero, torch.zeros_like(mid_value), mid_value)
        self.add_linear_relaxation(
            mask=None, type='upper', k=k, x0=mid, y0=mid_value)

        sqrt_l = self.forward(x.lower)
        sqrt_u = self.forward(x.upper)
        k = secant_slope(x.lower, x.upper, sqrt_l, sqrt_u)
        self.add_linear_relaxation(mask=None, type='lower', k=k, x0=x.lower)

    def interval_propagate(self, *v):
        restricted = self._check_real_domain(v[0].lower)
        if restricted is not None:
            v = (Interval(restricted, v[0].upper),) + tuple(v[1:])
        return BoundActivation.interval_propagate(self, *v)


class Reciprocal(RelaxationCache, BoundReciprocal):
    def _relaxation_impl(self, x, init=False, dim_opt=None):
        invalid = (x.lower <= 0) & (x.upper >= 0)
        if not defer_check(invalid) and invalid.any():
            raise OperatorDomainError(
                'reciprocal',
                'linear bound propagation input interval contains zero',
            )
        positive = x.lower > 0
        negative = x.upper < 0

        # Use the finite endpoint to choose a tangent for one-sided unbounded
        # intervals. Their asymptotic relaxations are assigned below.
        unbounded_lower = torch.isneginf(x.lower)
        unbounded_upper = torch.isposinf(x.upper)
        finite_lower = torch.where(
            unbounded_lower, x.upper, x.lower)
        finite_upper = torch.where(
            unbounded_upper, x.lower, x.upper)
        self.require_finite_relaxation_bounds(
            finite_lower, finite_upper, operator='reciprocal')
        if init:
            self.init_linear_relaxation(x, dim_opt)

        # Reciprocal is convex on (0, +inf) and concave on (-inf, 0), so the
        # secant and tangent exchange their upper/lower roles across zero.
        secant_k = -1. / (x.lower * x.upper)
        secant_x0 = torch.where(positive, x.lower, x.upper)
        self.add_linear_relaxation(
            mask=positive, type='upper', k=secant_k, x0=secant_x0)
        self.add_linear_relaxation(
            mask=negative, type='lower', k=secant_k, x0=secant_x0)

        # Check if alpha exists for this start_node (it may not exist when
        # final_layer_alpha_only=True in init_alpha).
        if self.opt_stage in ['opt', 'reuse'] and self._start in self.alpha:
            self.alpha[self._start].data[:2] = torch.min(torch.max(
                self.alpha[self._start].data[:2], finite_lower), finite_upper)
            mid = torch.where(
                positive,
                self.alpha[self._start].clamp(min=0.01),
                self.alpha[self._start].clamp(max=-0.01),
            )
        else:
            mid = (finite_lower + finite_upper) / 2

        tangent_k = -1. / (mid**2)
        self.add_linear_relaxation(
            mask=positive, type='lower', k=tangent_k, x0=mid)
        self.add_linear_relaxation(
            mask=negative, type='upper', k=tangent_k, x0=mid)

        if deferring():
            self.lw.masked_fill_(unbounded_upper, 0)
            self.lb.masked_fill_(unbounded_upper, 0)
            self.uw.masked_fill_(unbounded_lower, 0)
            self.ub.masked_fill_(unbounded_lower, 0)
        else:
            self.lw[..., unbounded_upper] = 0
            self.lb[..., unbounded_upper] = 0
            self.uw[..., unbounded_lower] = 0
            self.ub[..., unbounded_lower] = 0

    face_tangent_alpha = True

    def bound_backward(self, last_lA, last_uA, x, start_node=None,
                       start_shape=None, reduce_bias=True, **kwargs):
        # On [0, u] the reciprocal is unbounded above but bounded below (a tangent is
        # a valid lower plane on all of (0, u]); on [l, 0] the other way round. Such
        # an interval is admissible exactly when no backward coefficient selects the
        # unbounded side: a lower bound uses the upper relaxation where last_lA < 0,
        # an upper bound where last_uA > 0. The relaxation is then built on the
        # half interval [u/2, u] ([l, l/2]), whose bounded side stays valid on the
        # whole interval; the other side is multiplied by zero coefficients.
        touch_pos = (x.lower == 0) & (x.upper > 0)
        touch_neg = (x.upper == 0) & (x.lower < 0)
        if self.get_bound_opt('undefined_relaxation_rows', False):
            # Report every element whose interval contains zero; backward_general
            # discards the rows that select an unbounded side and reruns this on
            # the replacement interval. The half interval [u/2, u] ([l, l/2])
            # keeps the bounded side valid on (0, u] ([l, 0)); an interval that
            # crosses zero (or is {0}) has no bounded side at all.
            contains_zero = (x.lower <= 0) & (x.upper >= 0)
            if bool(contains_zero.any()):
                both = contains_zero & ~touch_pos & ~touch_neg
                dummy_l, dummy_u = UndefinedRelaxation.DUMMY
                sub_lower = torch.where(
                    touch_pos, x.upper / 2,
                    torch.where(touch_neg, x.lower, torch.full_like(x.lower, dummy_l)))
                sub_upper = torch.where(
                    touch_pos, x.upper,
                    torch.where(touch_neg, x.lower / 2, torch.full_like(x.upper, dummy_u)))
                error = OperatorDomainError(
                    'reciprocal',
                    'linear bound propagation input interval contains zero')
                error.undefined = UndefinedRelaxation(
                    no_lower=touch_neg | both, no_upper=touch_pos | both,
                    lower=sub_lower, upper=sub_upper)
                raise error
        if not (bool(touch_pos.any()) or bool(touch_neg.any())):
            return BoundOptimizableActivation.bound_backward(self,
                last_lA, last_uA, x, start_node=start_node, start_shape=start_shape,
                reduce_bias=reduce_bias, **kwargs)

        def selects(A, positive):
            if A is None:
                return torch.zeros_like(touch_pos)
            if not isinstance(A, Tensor):
                return torch.ones_like(touch_pos)
            return ((A > 0) if positive else (A < 0)).any(0).reshape(touch_pos.shape)

        needs_upper = selects(last_lA, False) | selects(last_uA, True)
        needs_lower = selects(last_lA, True) | selects(last_uA, False)
        if bool((touch_pos & needs_upper).any()) or bool((touch_neg & needs_lower).any()):
            raise OperatorDomainError(
                'reciprocal',
                'linear bound propagation input interval contains zero',
            )
        saved_lower, saved_upper = x.lower, x.upper
        try:
            x.lower = torch.where(touch_pos, saved_upper / 2, saved_lower)
            x.upper = torch.where(touch_neg, saved_lower / 2, saved_upper)
            return BoundOptimizableActivation.bound_backward(self,
                last_lA, last_uA, x, start_node=start_node, start_shape=start_shape,
                reduce_bias=reduce_bias, **kwargs)
        finally:
            x.lower, x.upper = saved_lower, saved_upper


    def interval_propagate(self, *v):
        from .range_gap import reciprocal_gap
        result = BoundReciprocal.interval_propagate(self, *v)
        return Interval(result.lower, result.upper, None if deferring() else reciprocal_gap(v[0].lower, v[0].upper))


class Exp(RelaxationCache, BoundExp):
    bound_forward = BoundActivation.bound_forward
    bound_forward = BoundActivation.bound_forward
    face_tangent_alpha = True

    def __init__(self, attr=None, inputs=None, output_index=0, options=None):
        BoundOptimizableActivation.__init__(self, attr, inputs, output_index, options)
        if options is None:
            options = {}
        self.options = options.get('exp', {})
        self.max_input = 0
        self.has_constraint = True

    def _check_nan(self, A, bias, last_A, const_bound, invalid_bound=None):
        if invalid_bound is None:
            invalid_bound = -torch.inf if const_bound == 0 else torch.inf
        """Handle non-finite backward coefficients for exp.

        The original local NaN case is ``0 * inf`` from a very loose exp
        relaxation. When ``last_A`` is finite and nonnegative, replacing the
        affected row by the global exp bound is sound: lower side uses 0,
        upper side uses +inf unless the row coefficient is exactly zero.

        If upstream coefficients are already non-finite, the local relaxation
        can no longer certify a finite affine bound. In that case we keep the
        affine row zero and set the row bias to the side-specific conservative
        bound (-inf for lower, +inf for upper).
        """
        if A is None:
            return A, bias
        if not isinstance(bias, torch.Tensor):
            return A, bias
        if not bias.isnan().any() and (
                not isinstance(A, torch.Tensor) or torch.isfinite(A).all()):
            return A, bias

        if not isinstance(A, torch.Tensor):
            bias = torch.where(
                bias.isnan(),
                torch.full_like(bias, invalid_bound),
                bias)
            return A, bias

        A_ = A.reshape(-1, *A.shape[2:]).clone()
        bias_ = bias.reshape(-1).clone()
        row_count = A_.shape[0]
        if bias_.numel() != row_count:
            # Unexpected shape; fail closed for every non-finite A/bias entry.
            if (not torch.isfinite(A_).all()) or bias_.isnan().any():
                A_.zero_()
                bias_ = torch.full_like(bias_, invalid_bound)
            return A_.reshape(A.shape), bias_.reshape(bias.shape)

        row_bad_A = ~torch.isfinite(A_).reshape(row_count, -1).all(dim=1)
        row_bias_nan = bias_.isnan()

        row_bad_last = torch.zeros(row_count, dtype=torch.bool, device=A.device)
        row_last_nonnegative = torch.zeros(
            row_count, dtype=torch.bool, device=A.device)
        row_last_nonzero = torch.zeros(
            row_count, dtype=torch.bool, device=A.device)
        if isinstance(last_A, torch.Tensor):
            last_A_ = last_A.reshape(-1, *last_A.shape[2:])
            if last_A_.shape[0] == row_count:
                last_A_flat = last_A_.reshape(row_count, -1)
                row_bad_last = ~torch.isfinite(last_A_flat).all(dim=1)
                row_last_nonnegative = (last_A_flat >= 0).all(dim=1)
                row_last_nonzero = (last_A_flat != 0).any(dim=1)
            else:
                row_bad_last[:] = True
        else:
            row_bad_last[:] = True

        relaxation_has_nan = any(
            isinstance(t, torch.Tensor) and t.isnan().any()
            for t in (self.lw, self.uw, self.lb, self.ub))
        local_ok = row_bias_nan & ~row_bad_last & row_last_nonnegative
        if relaxation_has_nan:
            local_ok = torch.zeros_like(local_ok)
        invalid = row_bad_last | (row_bias_nan & ~local_ok) | (
            row_bad_A & ~local_ok)

        if local_ok.any():
            A_[local_ok] = 0
            bias_[local_ok] = torch.where(
                row_last_nonzero[local_ok],
                torch.full_like(bias_[local_ok], const_bound),
                torch.zeros_like(bias_[local_ok]))
        if invalid.any():
            A_[invalid] = 0
            bias_[invalid] = invalid_bound

        A = A_.reshape(A.shape)
        bias = bias_.reshape(bias.shape)
        return A, bias

    def _relaxation_impl(self, x, init=False, dim_opt=None):
        self.require_finite_relaxation_bounds(x.lower, x.upper, operator='exp')
        if init:
            self.init_linear_relaxation(x, dim_opt)
        l, u = x.lower, x.upper
        # Check if alpha exists for this start_node (it may not exist when
        # final_layer_alpha_only=True in init_alpha).
        if self.opt_stage in ['opt', 'reuse'] and self._start in self.alpha:
            self.alpha[self._start].data[:2] = torch.min(torch.max(
                self.alpha[self._start].data[:2], x.lower), x.upper)
            m = self.alpha[self._start]
            # The cap is a heuristic: every point of [l, u] gives a valid tangent of the convex exp.
            # bound_opts {'exp': {'free_tangent': True}} places it where alpha says (e.g. an incumbent).
            if not (isinstance(self.options, dict) and self.options.get('free_tangent', False)):
                m = torch.min(m, x.lower + 0.99)
        else:
            # Parallel-tangent: lower tangent slope = upper secant slope ⇒
            # exp(m) = (exp(u)-exp(l))/(u-l), so m = log((exp(u)-exp(l))/(u-l)).
            # Stable form: m = u + log(1 - exp(l-u)) - log(u-l)
            #               = u + log(-expm1(l-u)) - log(u-l).
            # Falls back to midpoint when u≈l (0/0 limit is (l+u)/2).
            du = (x.upper - x.lower)
            neg_expm1_lu = -torch.expm1(x.lower - x.upper)  # (0, 1]
            m_parallel = x.upper + torch.log(neg_expm1_lu.clamp(min=epsilon)) \
                - torch.log(du.clamp(min=epsilon))
            m_mid = (x.lower + x.upper) / 2
            m = torch.where(du > 1e-6, m_parallel, m_mid)
            m = torch.min(torch.max(m, x.lower), x.upper)
        exp_l, exp_m, exp_u = torch.exp(x.lower), torch.exp(m), torch.exp(x.upper)
        # Lower bound: tangent line at m. If m is so large that exp(m)
        # overflows, fall back to the global lower bound exp(x) >= 0. This is
        # sound and avoids inf - inf in the tangent intercept.
        lower_k = torch.where(torch.isfinite(exp_m), exp_m, torch.zeros_like(exp_m))
        lower_x0 = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
        lower_b = -lower_x0 * lower_k + lower_k
        lower_safe = torch.isfinite(lower_k) & torch.isfinite(lower_b)
        self.lw[:] = torch.where(lower_safe, lower_k, torch.zeros_like(lower_k))
        self.lb[:] = torch.where(lower_safe, lower_b, torch.zeros_like(lower_b))

        # Upper bound: secant line. If exp(u) overflows, there is no finite
        # floating-point secant available; use a conservative +inf upper bias
        # instead of manufacturing NaNs or clipped, unsound finite constants.
        # The secant of the true interval: clamping l at -1e9 gave a secant that dips below
        # exp(x) < 1 further left (U(-1e10) = -8.9), and clamping the width at 1e-8 under-
        # estimated the slope of narrower intervals. exp(l) * expm1(d) / d is accurate for
        # small widths d, where the difference quotient cancels.
        d = u - l
        k = torch.where(
            d < 1,
            exp_l * torch.where(d > 0, torch.expm1(d.clamp(max=1)) / d.clamp(min=1e-300),
                                torch.ones_like(d)),
            (exp_u - exp_l) / d.clamp(min=1))
        upper_b = -l * k + exp_l
        upper_safe = torch.isfinite(k) & torch.isfinite(upper_b)
        self.uw[:] = torch.where(upper_safe, k, torch.zeros_like(k))
        self.ub[:] = torch.where(
            upper_safe, upper_b, torch.full_like(upper_b, torch.inf))

    def clamp_interim_bounds(self):
        self.cstr_lower = self.lower.clamp(min=0)
        self.cstr_upper = self.upper.clamp(min=0)
        self.cstr_interval = (self.cstr_lower, self.cstr_upper)


class Pow(RelaxationCache, BoundPow):
    require_finite_relaxation_bounds = finite_bounds

    @staticmethod
    def _check_exponent(exponent, *, method, allow_negative=False):
        if isinstance(exponent, torch.Tensor):
            if exponent.numel() != 1:
                raise OperatorCapabilityError(
                    'pow', f'{method} requires one constant scalar exponent')
            exponent = exponent.item()
        try:
            exponent = float(exponent)
        except (TypeError, ValueError, OverflowError) as error:
            raise OperatorCapabilityError(
                'pow', f'{method} requires one real scalar exponent') from error
        if math.isnan(exponent):
            raise RuntimeError(
                f'NaN detected in {method} pow exponent bound')
        if math.isinf(exponent):
            raise OperatorCapabilityError(
                'pow', f'{method} requires a finite exponent')
        if exponent == 0 or (exponent < 0 and not allow_negative):
            raise OperatorCapabilityError(
                'pow', f'{method} does not support exponent {exponent}')
        return exponent

    def _check_noninteger_domain(self, lower, exponent, *, method):
        if exponent != int(exponent) and (lower < 0).any():
            restricted = self.restrict_input_domain(
                lower, min_lower=0.0, operator='pow')
            if restricted is not None:
                return restricted
            raise OperatorDomainError(
                'pow',
                f'{method} with non-integer exponent {exponent} '
                'requires a non-negative base',
            )

    def bound_backward(self, last_lA, last_uA, x, y, start_node=None,
                       start_shape=None, **kwargs):
        if self.is_input_perturbed(1):
            raise OperatorCapabilityError(
                'pow', 'CROWN does not support a perturbed exponent')
        self._start = start_node.name if start_node is not None else None
        self._noninteger_exponent = False  # Reset flag
        y_val = self._check_exponent(
            y.forward_value, method='CROWN',
            allow_negative=self.get_bound_opt('pow_negative_exponent', False))
        self._check_noninteger_domain(
            x.lower, y_val, method='CROWN')
        if y_val == 1:
            # Identity: pow(x, 1) = x, bounds pass through directly.
            # Set exponent to 1 so that subsequent constraint logic (e.g., clamping)
            # sees the correct exponent instead of a stale default.
            self.exponent = 1
            return [(last_lA, last_uA), (None, None)], 0, 0

        if y_val == int(y_val) and int(y_val) >= 2:
            # Integer exponent >= 2: use existing S-shaped logic
            x.upper = torch.max(x.upper, x.lower + 1e-8)
            self.exponent = int(y_val)

            As, lbias, ubias = BoundSShaped.bound_backward(self,
                last_lA, last_uA, x, start_node, start_shape, **kwargs)
            return [As[0], (None, None)], lbias, ubias
        else:
            # Non-integer exponent: use simple convex/concave bounding
            x.upper = torch.max(x.upper, x.lower + 1e-8)
            self.exponent = y_val
            self._noninteger_exponent = True

            # Use BoundOptimizableActivation's bound_backward which properly handles
            # optimization mode and passes dim_opt to bound_relax
            from auto_LiRPA.operators.activation_base import BoundOptimizableActivation
            As, lbias, ubias = BoundOptimizableActivation.bound_backward(self, last_lA, last_uA, x, start_node=start_node,
                start_shape=start_shape, **kwargs)
            return [As[0], (None, None)], lbias, ubias



    def _relaxation_impl(self, x, init=False, dim_opt=None):
        noninteger = getattr(self, '_noninteger_exponent', False)
        if noninteger or self.exponent % 2 == 0:
            # An even power is convex on R with a tangent lower plane.
            self.require_finite_relaxation_bounds(
                x.lower, x.upper, operator='pow',
                convex_tangent_lower=not noninteger)

        if noninteger:
            # The base of a non-integer power is non-negative: bound on the
            # interval intersected with that domain (domain_aware_ops).
            restricted = self._check_noninteger_domain(
                x.lower, self.exponent, method='CROWN')
            if restricted is not None:
                x = _DomainRestricted(x, restricted)
            if self.exponent < 0:
                self._check_negative_exponent_pole(x)
            self.bound_relax_noninteger(x, init, dim_opt)
            return

        if self.exponent % 2 == 0:
            self.bound_relax_even_power(x, init, dim_opt)
            return

        # For powers with odd exponents, such as x^3, the overall shape is inverse S-like.
        self.inverse_s_shape = True
        self.inflections = [0.]
        BoundSShaped.bound_relax(self, x, init, dim_opt)

    def _check_negative_exponent_pole(self, x):
        """x ** y with y < 0 is convex and decreasing on (0, inf), with a pole at 0.

        An interval [0, u] keeps its lower side: any tangent at a point of (0, u]
        lies below the function on all of (0, inf), so it is built on [u/2, u];
        the upper side (a secant through the pole) does not exist. An interval
        reaching below 0 (an integer exponent) has neither side.
        """
        lower, upper = x.lower, x.upper
        bad = lower <= 0
        if not bool(bad.any()):
            return
        touch = (lower == 0) & (upper > 0)
        dummy_l, dummy_u = UndefinedRelaxation.DUMMY
        error = OperatorDomainError(
            'pow', f'negative exponent {self.exponent} requires a positive base')
        error.undefined = UndefinedRelaxation(
            no_lower=bad & ~touch, no_upper=bad,
            lower=torch.where(touch, upper / 2, torch.full_like(lower, dummy_l)),
            upper=torch.where(touch, upper, torch.full_like(upper, dummy_u)))
        raise error

    def bound_relax_even_power(self, x, init=False, dim_opt=None):
        """Linear relaxation for even integer powers, which are convex."""
        if init:
            self.init_linear_relaxation(x, dim_opt)

        l, u = x.lower, x.upper
        y_l, y_u = self.act_func(l), self.act_func(u)
        relax_eps = torch.max(y_l.abs(), y_u.abs()) * 1e-6 + 1e-12
        if self.options.get('pow', {}).get('rounding_eps', False):
            # Rounding of the lines' own coefficients only: a few units in the last place of the
            # largest term they evaluate on [l, u] (the even power is convex, so both lines are
            # exact relaxations before rounding).
            relax_eps = 8 * torch.finfo(y_l.dtype).eps * torch.max(y_l.abs(), y_u.abs()) \
                + torch.finfo(y_l.dtype).tiny

        upper_k = secant_slope(l, u, y_l, y_u)
        self.add_linear_relaxation(
            mask=None, type='upper', k=upper_k, x0=l, y0=y_l + relax_eps)

        if self.opt_stage in ['opt', 'reuse']:
            if not hasattr(self, 'alpha'):
                self._no_bound_parameters()
            ns = self._start
            self.alpha[ns].data[:2] = torch.max(
                torch.min(self.alpha[ns][:2], u), l)
            mid = self.alpha[ns][:2]
        else:
            mid = torch.where(
                l >= 0, l, torch.where(u <= 0, u, torch.zeros_like(l)))

        self.add_linear_relaxation(
            mask=None, type='lower', k=self.d_act_func(mid),
            x0=mid, y0=self.act_func(mid) - relax_eps)

    def interval_propagate(self, *v):
        if self.is_input_perturbed(1):
            raise OperatorCapabilityError(
                'pow', 'IBP does not support a perturbed exponent')
        exp = self._check_exponent(
            v[1].lower, method='IBP',
            allow_negative=self.get_bound_opt('pow_negative_exponent', False))
        h_L, h_U = v[0].lower, v[0].upper
        if exp == 1:
            # Identity: pow(x, 1) = x, valid for any x including negative.
            return Interval(h_L, h_U)

        if exp == int(exp) and int(exp) >= 2:
            # Integer exponent >= 2: existing logic
            exp = int(exp)
            pl, pu = torch.pow(h_L, exp), torch.pow(h_U, exp)
            if exp % 2 == 1:
                return Interval(pl, pu)
            else:
                pl, pu = torch.min(pl, pu), torch.max(pl, pu)
                # Select 0 where the interval contains 0 (a masked product would
                # be 0 * inf = NaN at an unbounded side).
                crossing = (h_L < 0) & (h_U > 0)
                return Interval(torch.where(crossing, torch.zeros_like(pl), pl), pu)
        else:
            # Non-integer exponent: requires x >= 0.
            restricted = self._check_noninteger_domain(h_L, exp, method='IBP')
            if restricted is not None:
                h_L = restricted
            self.exponent = exp
            if exp < 0:
                # Decreasing on (0, inf) with a pole at 0. A negative integer
                # exponent is also defined below 0: that case is left unbounded.
                positive = h_L > 0
                lower_known = positive | ((exp != int(exp)) & (h_U > 0))
                return Interval(
                    torch.where(lower_known, torch.pow(h_U, exp),
                                torch.full_like(h_U, -torch.inf)),
                    torch.where(positive, torch.pow(h_L, exp),
                                torch.full_like(h_L, torch.inf)))
            # For y > 0, function is always increasing: f(l) <= f(x) <= f(u)
            return Interval(
                torch.pow(h_L, exp), torch.pow(h_U, exp))



    @property
    def face_tangent_alpha(self):
        return getattr(self, "_noninteger_exponent", False) or self.exponent % 2 == 0


class Tan(RelaxationCache, BoundTan):
    _relaxation_impl = BoundTan.bound_relax

    @staticmethod
    def _pole_mask(lower, upper):
        """Elements whose closed interval contains a pi/2 + k pi pole (also any
        infinite or NaN endpoint)."""
        first_pole_index = torch.ceil(
            (lower - 0.5 * torch.pi) / torch.pi)
        first_pole = 0.5 * torch.pi + first_pole_index * torch.pi
        return ~(first_pole > upper)

    @staticmethod
    def _periods_for_bounds(lower, upper):
        # A closed interval containing any π/2 + kπ pole is outside tan's
        # real-valued domain, including a zero-width interval at the pole.
        pole = Tan._pole_mask(lower, upper)
        if pole.any():
            error = OperatorDomainError(
                'tan',
                'pre-activation bounds cross a pole; '
                'split the input interval',
            )
            # Unbounded on both sides of the pole: no side has a relaxation.
            error.undefined = UndefinedRelaxation(pole, pole)
            raise error

        # Lower and upper bounds must be within the same open interval between
        # adjacent poles. Period IDs are used by the relaxation below.
        lower_periods = torch.floor((lower + 0.5 * torch.pi) / torch.pi)
        upper_periods = torch.floor((upper + 0.5 * torch.pi) / torch.pi)
        if not torch.allclose(lower_periods, upper_periods):
            raise OperatorDomainError(
                'tan',
                'pre-activation bounds cross a pole; '
                'split the input interval',
            )
        # Return the period number for each neuron.
        # Period is 0 => bounds are within [-½π, ½π],
        # Period is 1 => bounds are within [-½π + π, ½π + π]
        # Period is -1 => bounds are within [-½π - π, ½π - π]
        return lower_periods

    def interval_propagate(self, *v):
        # We need to check if the input lower and upper bounds are within the same period.
        # Otherwise the bounds become infinity.
        concrete_lower, concrete_upper = v[0].lower, v[0].upper
        if self.get_bound_opt('undefined_relaxation_rows', False):
            # tan takes every real value next to a pole: the interval is R.
            pole = self._pole_mask(concrete_lower, concrete_upper)
            if pole.any():
                dummy_l, dummy_u = UndefinedRelaxation.DUMMY
                inner = BoundActivation.interval_propagate(self, Interval(
                    torch.where(pole, torch.full_like(concrete_lower, dummy_l),
                                concrete_lower),
                    torch.where(pole, torch.full_like(concrete_upper, dummy_u),
                                concrete_upper)))
                return Interval(
                    torch.where(pole, torch.full_like(inner.lower, -torch.inf),
                                inner.lower),
                    torch.where(pole, torch.full_like(inner.upper, torch.inf),
                                inner.upper))
        self._periods_for_bounds(concrete_lower, concrete_upper)
        return BoundActivation.interval_propagate(self, *v)


class Sin(RelaxationCache, BoundSin):

    def _relaxation_impl(self, x, init=False, dim_opt=None):
        _sin_relax_with_cover(self, x, init=init, dim_opt=dim_opt)


    def get_bound_tb(self, lb, ub):
        """Find lower or upper bounds from lookup table."""
        lower, upper = lb, ub
        step = 2 * torch.pi / (BoundSin.n_table_entries - 1)
        # Move to 0 to 2 pi region.
        lb_cycles = torch.floor(lb / (2 * torch.pi)) * (2 * torch.pi)
        lb = torch.clamp(lb - lb_cycles, min=0, max=2 * torch.pi)
        ub_cycles = torch.floor(ub / (2 * torch.pi)) * (2 * torch.pi)
        ub = torch.clamp(ub - ub_cycles, min=0, max=2 * torch.pi)
        # Find the indice within the lookup table from 0 - 2pi.
        indices_lb = lb.div(step).long()
        # Right-endpoint tangents must be valid up to ub, so look up the
        # next table entry. Rounding down only bounds a smaller interval.
        indices_ub = ub.div(step).ceil().long().clamp(
            max=BoundSin.n_table_entries - 1)  # ub = 2pi may round to n - 1 + eps
        tangent_left_lower = self.xl_lower_tb[0][indices_lb]
        tangent_left_upper = self.xl_upper_tb[0][indices_lb]
        tangent_right_lower = self.xu_lower_tb[0][indices_ub]
        tangent_right_upper = self.xu_upper_tb[0][indices_ub]
        # Check if alpha exists for this start_node (it may not exist when
        # final_layer_alpha_only=True in init_alpha).
        if self.opt_stage in ['opt', 'reuse'] and self._start in self.alpha:
            if not hasattr(self, 'alpha'):
                # Raise an error if alpha is not created.
                self._no_bound_parameters()
            ns = self._start

            self.alpha[ns].data[8:10, :] = torch.min(
                torch.max(self.alpha[ns][8:10, :], tangent_left_lower), tangent_right_lower)
            self.alpha[ns].data[10:12, :] = torch.min(
                torch.max(self.alpha[ns][10:12, :], tangent_left_upper), tangent_right_upper)
            tangent_lower = self.alpha[ns][8:10, :]
            tangent_upper = self.alpha[ns][10:12, :]
        else:
            # add cycles to optimizable tangent region
            unfolded_left_lower = (tangent_left_lower +
                self.xl_lower_tb[1][indices_lb] + lb_cycles)
            left_lower_ends = 1.5*torch.pi + self.xl_lower_tb[1][indices_lb] + lb_cycles
            unfolded_right_lower = (tangent_right_lower +
                self.xu_lower_tb[1][indices_ub] + ub_cycles)
            right_lower_ends = 1.5*torch.pi + self.xu_lower_tb[1][indices_ub] + ub_cycles
            mid = (lower + upper) / 2

            leftmost_mask = torch.logical_and(mid < unfolded_left_lower,
                unfolded_left_lower <= upper)
            left_range_mask = torch.logical_and(mid >= unfolded_left_lower,
                mid < left_lower_ends)
            inbetween_mask = torch.logical_and(mid >= left_lower_ends,
                mid < right_lower_ends)
            rightmost_mask = torch.logical_and(mid >= unfolded_right_lower,
                unfolded_right_lower >= lower)
            right_range_mask = torch.logical_and(~left_range_mask, torch.logical_and(mid >= right_lower_ends,
                mid < unfolded_right_lower))

            tangent_lower = (
                leftmost_mask * tangent_left_lower
                + left_range_mask * (
                    mid - self.xl_lower_tb[1][indices_lb] - lb_cycles)
                + inbetween_mask.to(mid.dtype) * (1.5 * torch.pi)
                + rightmost_mask * tangent_right_lower
                + right_range_mask * (
                    mid - self.xu_lower_tb[1][indices_ub] - ub_cycles))
            # Table rounding can put both endpoint tangents outside the
            # interval, leaving all masks false. The left endpoint's global
            # tangent remains valid even when its tangent point exceeds ub.
            tangent_lower = torch.where(
                leftmost_mask | left_range_mask | inbetween_mask
                | rightmost_mask | right_range_mask,
                tangent_lower, tangent_left_lower)

            unfolded_left_upper = (tangent_left_upper +
                self.xl_upper_tb[1][indices_lb] + lb_cycles)
            left_upper_ends = 2.5*torch.pi + self.xl_upper_tb[1][indices_lb] + lb_cycles
            unfolded_right_upper = (tangent_right_upper +
                self.xu_upper_tb[1][indices_ub] + ub_cycles)
            right_upper_ends = 2.5*torch.pi + self.xu_upper_tb[1][indices_ub] + ub_cycles
            mid = (lower + upper) / 2

            leftmost_mask = torch.logical_and(mid < unfolded_left_upper,
                unfolded_left_upper <= upper)
            left_range_mask = torch.logical_and(mid >= unfolded_left_upper,
                mid < left_upper_ends)
            inbetween_mask = torch.logical_and(mid >= left_upper_ends,
                mid < right_upper_ends)
            rightmost_mask = torch.logical_and(mid >= unfolded_right_upper,
                unfolded_right_upper >= lower)
            right_range_mask = torch.logical_and(~left_range_mask, torch.logical_and(mid >= right_upper_ends,
                mid < unfolded_right_upper))

            tangent_upper = (
                leftmost_mask * tangent_left_upper
                + left_range_mask * (
                    mid - self.xl_upper_tb[1][indices_lb] - lb_cycles)
                + inbetween_mask.to(mid.dtype) * (2.5 * torch.pi)
                + rightmost_mask * tangent_right_upper
                + right_range_mask * (
                    mid - self.xu_upper_tb[1][indices_ub] - ub_cycles))
            tangent_upper = torch.where(
                leftmost_mask | left_range_mask | inbetween_mask
                | rightmost_mask | right_range_mask,
                tangent_upper, tangent_left_upper)

            if self.opt_stage == 'init':
                ns = self._start
                self.tp_lower_init[ns] = tangent_lower.detach()
                self.tp_upper_init[ns] = tangent_upper.detach()

        d_lower = BoundSin.d_func(tangent_lower)
        b_lower = BoundSin.func(tangent_lower) - d_lower * (tangent_lower +
                    torch.where(tangent_lower <= 1.5*torch.pi,
                        self.xl_lower_tb[1][indices_lb] + lb_cycles,
                        self.xu_lower_tb[1][indices_ub] + ub_cycles))
        d_upper = BoundSin.d_func(tangent_upper)
        b_upper = BoundSin.func(tangent_upper) - d_upper * (tangent_upper +
                    torch.where(tangent_upper <= 2.5*torch.pi,
                        self.xl_upper_tb[1][indices_lb] + lb_cycles,
                        self.xu_upper_tb[1][indices_ub] + ub_cycles))
        return d_lower, b_lower, d_upper, b_upper

    def interval_propagate(self, *v):
        # Check if a point is in [l, u], considering the 2pi period
        def check_crossing(ll, uu, point):
            ll_cycles = (ll - point) / (2 * torch.pi)
            uu_cycles = (uu - point) / (2 * torch.pi)
            # Round outwards before testing for extrema. Otherwise rounding
            # the phase can hide a crossing, especially at large offsets.
            roundoff = 2 * torch.finfo(ll.dtype).eps * (
                1 + torch.maximum(ll_cycles.abs(), uu_cycles.abs()))
            return ((uu - ll >= 2 * torch.pi)
                    | ((uu_cycles + roundoff).floor()
                       > (ll_cycles - roundoff).floor()))
        h_L, h_U = v[0].lower, v[0].upper
        h_Ls, h_Us = self.forward(h_L), self.forward(h_U)
        # If crossing pi/2, then max is fixed 1.0
        max_mask = check_crossing(h_L, h_U, self.ibp_max_point)
        # If crossing pi*3/2, then min is fixed -1.0
        min_mask = check_crossing(h_L, h_U, self.ibp_min_point)
        ub = torch.max(h_Ls, h_Us)
        ub = torch.where(max_mask, torch.ones_like(ub), ub)
        lb = torch.min(h_Ls, h_Us)
        lb = torch.where(min_mask, -torch.ones_like(lb), lb)
        return Interval(lb, ub)


class Cos(RelaxationCache, BoundCos):
    get_bound_tb = Sin.get_bound_tb
    interval_propagate = Sin.interval_propagate

    def _relaxation_impl(self, x, init=False, dim_opt=None):
        # cos(x)=sin(x+pi/2). A shifted line k*z+b becomes k*x+(b+k*pi/2),
        # preserving its bounding inequality and its slope.
        half_pi = 0.5 * torch.pi
        x_shifted = SimpleNamespace()
        x_shifted.lower = x.lower + half_pi
        x_shifted.upper = x.upper + half_pi
        _sin_relax_with_cover(self, x_shifted, init=init, dim_opt=dim_opt)
        self.lb = self.lb + self.lw * half_pi
        self.ub = self.ub + self.uw * half_pi


class Add(BoundAdd):

    def interval_propagate(self, x, y):
        assert (not isinstance(y, Tensor))
        from gear.relaxation.range_gap import shift_gap
        gap = (shift_gap(getattr(x, 'range_gap', None), y.lower, y.upper) if getattr(x, 'range_gap', None) is not None
               else shift_gap(getattr(y, 'range_gap', None), x.lower, x.upper))
        return Interval(
            x.lower + y.lower, x.upper + y.upper, gap)


class Sub(BoundSub):

    def interval_propagate(self, x, y):
        from gear.relaxation.range_gap import negate_gap, shift_gap
        gap = (shift_gap(getattr(x, 'range_gap', None), -y.upper, -y.lower) if getattr(x, 'range_gap', None) is not None
               else shift_gap(negate_gap(getattr(y, 'range_gap', None)), x.lower, x.upper))
        return Interval(
            x.lower - y.upper, x.upper - y.lower, gap)


class Neg(BoundNeg):

    def interval_propagate(self, *v):
        from gear.relaxation.range_gap import negate_gap
        return Interval(-v[0].upper, -v[0].lower, negate_gap(getattr(v[0], 'range_gap', None)))


class Linear(RelaxationCache, BoundLinear):
    _relaxation_impl = BoundLinear.bound_relax

    use_bound_box = True

    @staticmethod
    # @torch.jit.script
    def propagate_A_xy(last_A: Tensor, alpha_pos: Tensor, alpha_neg: Tensor,
                       beta_pos: Tensor, beta_neg: Tensor,
                       dim_y: List[int]) -> Tuple[Tensor, Tensor]:
        # last_uA has size (batch, spec, output)
        last_A_pos = last_A.clamp(min=0).unsqueeze(-1)
        last_A_neg = last_A.clamp(max=0).unsqueeze(-1)
        # alpha_u has size (batch, spec, output, input)
        # uA_x has size (batch, spec, input).
        A_x = (alpha_pos.transpose(-1, -2).matmul(last_A_pos) +
                alpha_neg.transpose(-1, -2).matmul(last_A_neg)).squeeze(-1)
        # beta_u has size (batch, spec, output, input)
        # uA_y is for weight matrix, with parameter size (output, input)
        # uA_y has size (batch, spec, output, input). This is an element-wise multiplication.
        # Zero coefficients do not select an unbounded weight relaxation.
        A_y = (last_A_pos * torch.where(last_A_pos == 0, 0., beta_pos)
               + last_A_neg * torch.where(last_A_neg == 0, 0., beta_neg))
        if len(dim_y) != 0:
            A_y = torch.sum(A_y, dim=dim_y)
        return A_x, A_y

    def bound_backward_with_weight(self, last_lA, last_uA, input_lb, input_ub,
                                   x, y, reduce_bias=True, **kwargs):
        # FIXME This is nonlinear. Move to `bivariate.py`.

        self.require_finite_relaxation_bounds(
            input_lb[0], input_ub[0], operator='linear')
        self.require_finite_relaxation_bounds(
            input_lb[1], input_ub[1], operator='linear')

        # Note: x and y are not tranposed or scaled, and we should avoid using them directly.
        # Use input_lb and input_ub instead.
        (alpha_l, beta_l, gamma_l,
         alpha_u, beta_u, gamma_u) = self.mul_helper.get_relaxation(
            *self._reshape(input_lb[0], input_ub[0], input_lb[1], input_ub[1]),
            self.opt_stage, getattr(self, 'alpha', None),
            getattr(self, '_start', None), middle=self.mul_middle)
        x_shape = input_lb[0].size()
        if reduce_bias:
            gamma_l = torch.sum(gamma_l, dim=-1)
            gamma_u = torch.sum(gamma_u, dim=-1)

        if len(x.output_shape) != 2 and len(x.output_shape) == len(y.output_shape):
            dim_y = [-3]
        elif len(y.output_shape) == 2:
            dim_y = list(range(2, 2 + len(x_shape) - 2))
        else:
            raise NotImplementedError

        def _bound_oneside(last_A, alpha_pos, beta_pos, gamma_pos, alpha_neg, beta_neg, gamma_neg):
            if last_A is None:
                return None, None, 0
            if isinstance(last_A, eyeC):  # FIXME (12/28): Handle the OneHotC case.
                #FIXME previous implementation is incorrect
                #      expanding eyeC for now
                last_A = (torch.eye(
                    last_A.shape[0], dtype=alpha_pos.dtype, device=last_A.device)
                    .view(last_A.shape[0], 1, *last_A.shape[2:]).expand(last_A.shape))

            A_x, A_y = Linear.propagate_A_xy(
                last_A, alpha_pos, alpha_neg, beta_pos, beta_neg, dim_y)

            if reduce_bias:
                # last_uA has size (batch, spec, output)
                # gamma_u has size (batch, output, 1)
                # ubias has size (batch, spec, 1)
                if self.opt_stage in ['opt', 'reuse']:
                    bias = (torch.einsum('sb...,sb...->sb',
                                        last_A.clamp(min=0), gamma_pos)
                            + torch.einsum('sb...,sb...->sb',
                                        last_A.clamp(max=0), gamma_neg))
                else:
                    bias = (
                        self.get_bias(last_A.clamp(min=0), gamma_pos)
                        + self.get_bias(last_A.clamp(max=0), gamma_neg)
                    )
            else:
                assert self.batch_dim == 0
                assert self.opt_stage not in ['opt', 'reuse']
                assert dim_y == [-3]
                bias = (last_A.unsqueeze(-1).clamp(min=0) * gamma_pos
                        + last_A.unsqueeze(-1).clamp(max=0) * gamma_neg)
                bias_x = bias.sum(dim=-2)
                bias_y = bias.sum(dim=-3)
                bias = (bias_x, bias_y)
            return A_x, A_y, bias

        if self.opt_stage in ['opt', 'reuse']:
            lA_x, lA_y, lbias = _bound_oneside(
                last_lA, alpha_l[0], beta_l[0], gamma_l[0],
                alpha_u[0], beta_u[0], gamma_u[0])
            uA_x, uA_y, ubias = _bound_oneside(
                last_uA, alpha_u[1], beta_u[1], gamma_u[1],
                alpha_l[1], beta_l[1], gamma_l[1])
        else:
            lA_x, lA_y, lbias = _bound_oneside(
                last_lA, alpha_l, beta_l, gamma_l, alpha_u, beta_u, gamma_u)
            uA_x, uA_y, ubias = _bound_oneside(
                last_uA, alpha_u, beta_u, gamma_u, alpha_l, beta_l, gamma_l)

        return [(lA_x, uA_x), (lA_y, uA_y)], lbias, ubias

    @staticmethod
    def _bound_box(x, weight, lower_bias=0.0, upper_bias=0.0):
        """Bound an affine map over an elementwise input interval."""
        h_L, h_U = x.lower, x.upper
        if (isinstance(h_L, Tensor) and isinstance(weight, Tensor)
                and (weight.ndim == 2 or (weight.ndim == 3 and h_L.ndim == 2))
                and not bool((torch.isfinite(h_L) & torch.isfinite(h_U)).all())):
            # The center/radius form turns one infinite endpoint into
            # inf - inf = NaN in every output. Take the endpoint by the sign of
            # each weight instead; a zero weight contributes exactly 0.
            lower_in, upper_in = h_L.unsqueeze(-2), h_U.unsqueeze(-2)
            zero = torch.zeros((), dtype=weight.dtype, device=weight.device)
            lower = (torch.where(weight > 0, weight * lower_in, zero)
                     + torch.where(weight < 0, weight * upper_in, zero)).sum(-1)
            upper = (torch.where(weight > 0, weight * upper_in, zero)
                     + torch.where(weight < 0, weight * lower_in, zero)).sum(-1)
            lower, upper = lower + lower_bias, upper + upper_bias
        else:
            center, deviation = BoundLinear._propagate_Linf(x, weight)
            lower = center - deviation + lower_bias
            upper = center + deviation + upper_bias
        # First-layer IBP is also used for CROWN intermediate bounds, and an
        # IBP intersection must not reintroduce a rounded false point interval.
        magnitude = finite_abs(torch.maximum(h_L.abs(), h_U.abs()))
        abs_weight = finite_abs(weight)
        if magnitude.ndim == 2 and weight.ndim == 3:
            magnitude = torch.bmm(magnitude.unsqueeze(1),
                                  abs_weight.transpose(-1, -2)).squeeze(1)
        else:
            magnitude = magnitude.matmul(abs_weight.transpose(-1, -2))
        n = weight.shape[-1]
        return Interval(
            widen_bound(lower, rounding_error(magnitude, n, lower_bias), -1),
            widen_bound(upper, rounding_error(magnitude, n, upper_bias), 1))


class MatMul(RelaxationCache, BoundMatMul):
    _relaxation_impl = BoundMatMul.bound_relax

    use_bound_box = True

    _bound_box = staticmethod(Linear._bound_box)
    propagate_A_xy = staticmethod(Linear.propagate_A_xy)
    bound_backward_with_weight = Linear.bound_backward_with_weight


def _sin_relax_with_cover(self, x, init=False, dim_opt=None):
    BoundSin.bound_relax(self, x, init=init, dim_opt=dim_opt)
    if not self.get_bound_opt('same_slope', False):
        roundoff = 8 * torch.finfo(x.lower.dtype).eps * (1 + torch.maximum(x.lower.abs(), x.upper.abs()))
        self.lb = self.lb - roundoff
        self.ub = self.ub + roundoff


class ScatterElements(Bound):
    """Bound operator for scatter_reduce with reduction='add'/'sum'.

    Implements: y = data.scatter_add(dim, index, src)
    Semantics:  y[i] = data[i] + sum(src[j] for j where index[j]==i)

    This is affine in both data and src (index is a constant), so bound
    propagation has zero bias — similar to BoundAdd.
    """

    def __init__(self, attr, inputs, output_index, options):
        super().__init__(attr, inputs, output_index, options)
        self.axis = attr.get('axis', 0)
        self.reduction = attr.get('reduction', 'none')
        if isinstance(self.reduction, bytes):
            self.reduction = self.reduction.decode()

    def _check_reduction(self):
        if self.reduction not in ('add', 'sum'):
            raise NotImplementedError(
                f'BoundScatterElements: currently only supports reduction '
                f'in {{add, sum}}, got "{self.reduction}".')

    def _get_dim(self, ndim):
        dim = self.axis
        if dim < 0:
            dim = ndim + dim
        return dim

    @staticmethod
    def _normalize_index(index, dim, dim_size):
        index = index.to(dtype=torch.long)
        if bool((index < 0).any()):
            index = torch.where(index < 0, index + dim_size, index)
        return index

    @staticmethod
    def _expand_data(data, dim, *others):
        target = list(data.shape)
        for axis in range(data.ndim):
            if axis == dim:
                continue
            size = data.size(axis)
            for other in others:
                if other is not None and other.ndim == data.ndim:
                    size = max(size, other.size(axis))
            target[axis] = size
        return data.expand(target).clone()

    def forward(self, data, index, src):
        self._check_reduction()
        dim = self._get_dim(data.ndim)
        self.index = self._normalize_index(index, dim, data.shape[dim])
        output = self._expand_data(data, dim, self.index, src)
        return output.scatter_add_(dim, self.index, src)

    def bound_backward(self, last_lA, last_uA, data, index, src, **kwargs):
        self._check_reduction()
        assert self.batch_dim != -1
        dim = self._get_dim(len(self.output_shape))
        index_value = self._normalize_index(
            self.index, dim, data.output_shape[dim])

        def _bound_data(last_A):
            if last_A is None:
                return None
            if isinstance(last_A, Patches):
                raise NotImplementedError(
                    'BoundScatterElements does not support Patches mode.')
            return self.broadcast_backward(last_A, data)

        def _bound_src(last_A):
            if last_A is None:
                return None
            if isinstance(last_A, Patches):
                raise NotImplementedError(
                    'BoundScatterElements does not support Patches mode.')
            gather_index = index_value.unsqueeze(0).repeat(
                last_A.shape[0], *([1] * index_value.ndim))
            return torch.gather(last_A, dim=dim + 1, index=gather_index)

        lA_data, lA_src = _bound_data(last_lA), _bound_src(last_lA)
        uA_data, uA_src = _bound_data(last_uA), _bound_src(last_uA)

        return [(lA_data, uA_data), (None, None), (lA_src, uA_src)], 0, 0

    def bound_forward(self, dim_in, data, index, src):
        self._check_reduction()
        assert self.axis != 0, (
            'BoundScatterElements: axis=0 (batch dimension) is not supported.')
        dim = self._get_dim(data.lb.ndim)
        index_value = self._normalize_index(
            self.index, dim, data.lb.shape[dim])

        # Index for weight matrices: [batch, dim_in, *src_spatial]
        index_w = index_value.unsqueeze(1).expand(
            -1, dim_in, *self.index.shape[1:])

        def _scatter_add_w(w_data, w_src):
            if w_data is None and w_src is None:
                return None
            if w_data is not None:
                w = w_data.clone()
            else:
                # data has no weight; create zeros matching data output shape
                w = torch.zeros(
                    data.lb.shape[0], dim_in, *data.lb.shape[1:],
                    device=data.lb.device)
            if w_src is not None:
                w.scatter_add_(dim + 1, index_w, w_src)
            return w

        lw = _scatter_add_w(data.lw, src.lw)
        uw = _scatter_add_w(data.uw, src.uw)

        lb = self.forward(data.lb, self.index, src.lb)
        ub = self.forward(data.ub, self.index, src.ub)

        return LinearBound(lw, lb, uw, ub)

    def interval_propagate(self, *v):
        self._check_reduction()
        # v[0]=(data_lb, data_ub), v[1]=(index, index), v[2]=(src_lb, src_ub)
        assert not self.is_input_perturbed(1), (
            'BoundScatterElements: index must not be perturbed.')
        dim = self._get_dim(v[0].lower.ndim)
        index = self._normalize_index(v[1].lower, dim, v[0].lower.shape[dim])
        lower = self._expand_data(v[0].lower, dim, index, v[2].lower)
        upper = self._expand_data(v[0].upper, dim, index, v[2].upper)
        lower.scatter_add_(dim, index, v[2].lower)
        upper.scatter_add_(dim, index, v[2].upper)
        return Interval(lower, upper)

class IndexAdd(Bound):
    """Bound operator for torch.Tensor.index_add.

    Implements: y = data.index_add(dim, index, src, alpha)
    Semantics:  y[i] = data[i] + alpha * sum(src[j] for j where index[j]==i)

    The key advantage over scatter_add is that index is always 1D and is
    implicitly broadcast across all non-scatter dimensions (including batch).
    This avoids batch dimension mismatch issues.

    This is affine in both data and src (index is constant), so bound
    propagation has zero bias.

    Traced as aten::ATen with inputs: [data, dim, index, src, alpha].
    """

    def __init__(self, attr, inputs, output_index, options):
        super().__init__(attr, inputs, output_index, options)
        self.axis = None
        self.alpha = 1.0

    def forward(self, data, dim, index, src, alpha):
        self.axis = int(dim)
        if self.axis < 0:
            self.axis += data.ndim
        self.index = index
        self.alpha = float(alpha)
        # Handle batch broadcasting: index_add requires data and src to have
        # the same shape on all dims except the scatter dim. When one has a
        # larger batch than the other, expand the smaller one.
        if data.ndim == src.ndim and data.shape != src.shape:
            target_shape_data = list(data.shape)
            target_shape_src = list(src.shape)
            for i in range(data.ndim):
                if i == self.axis:
                    continue
                mx = max(data.shape[i], src.shape[i])
                target_shape_data[i] = mx
                target_shape_src[i] = mx
            data = data.expand(target_shape_data)
            src = src.expand(target_shape_src)
        return data.index_add(self.axis, index, src, alpha=self.alpha)

    def _get_dim(self):
        dim = self.axis
        if dim < 0:
            dim = len(self.output_shape) + dim
        return dim

    def bound_backward(self, last_lA, last_uA, data, dim, index, src, alpha,
                       **kwargs):
        assert self.batch_dim != -1
        ax = self._get_dim()

        def _bound_oneside(last_A):
            if last_A is None:
                return None, None
            if isinstance(last_A, Patches):
                raise NotImplementedError(
                    'BoundATenIndex_add does not support Patches mode.')
            # A_data: identity pass-through (output shape == data shape).
            A_data = last_A

            # A_src: gather from last_A at positions given by the 1D index.
            # last_A shape: [spec, batch, *output_spatial]
            # We need to gather along ax+1 (offset by the spec dim).
            # Expand the 1D index to match all other dims of last_A.
            idx = self.index
            # Build shape for index: 1 everywhere except at ax+1.
            view_shape = [1] * last_A.ndim
            view_shape[ax + 1] = len(idx)
            expand_shape = list(last_A.shape)
            expand_shape[ax + 1] = len(idx)
            idx = idx.view(view_shape).expand(expand_shape)
            A_src = torch.gather(last_A, dim=ax + 1, index=idx)
            if self.alpha != 1.0:
                A_src = A_src * self.alpha
            return A_data, A_src

        lA_data, lA_src = _bound_oneside(last_lA)
        uA_data, uA_src = _bound_oneside(last_uA)

        # Returns: [(lA, uA) for data, None for dim, None for index,
        #           (lA, uA) for src, None for alpha]
        return [
            (lA_data, uA_data), (None, None), (None, None),
            (lA_src, uA_src), (None, None)
        ], 0, 0

    def bound_forward(self, dim_in, data, dim, index, src, alpha):
        ax = self._get_dim()
        assert ax != 0, (
            'BoundATenIndex_add: axis=0 (batch dimension) is not supported.')

        # Expand 1D index for weight matrices: [batch, dim_in, *spatial].
        # Weight dim ax+1 is the scatter axis (shifted by dim_in dim).
        idx = self.index
        # For weights: shape [1, 1, ...idx_len..., 1, ...]
        w_view = [1] * (data.lb.ndim + 1)  # +1 for dim_in
        w_view[ax + 1] = len(idx)

        def _index_add_w(w_data, w_src):
            if w_data is None and w_src is None:
                return None
            if w_data is not None:
                w = w_data.clone()
            else:
                w = torch.zeros(
                    data.lb.shape[0], dim_in, *data.lb.shape[1:],
                    device=data.lb.device)
            if w_src is not None:
                w_s = w_src if self.alpha == 1.0 else w_src * self.alpha
                # Expand index to match w's shape for scatter_add along ax+1.
                expand_shape = list(w_s.shape)
                expand_shape[ax + 1] = len(idx)
                idx_expanded = idx.view(w_view).expand(expand_shape)
                w.scatter_add_(ax + 1, idx_expanded, w_s)
            return w

        lw = _index_add_w(data.lw, src.lw if self.alpha >= 0 else src.uw)
        uw = _index_add_w(data.uw, src.uw if self.alpha >= 0 else src.lw)

        lb = self.forward(data.lb, self.axis, self.index, src.lb if self.alpha >= 0 else src.ub, self.alpha)
        ub = self.forward(data.ub, self.axis, self.index, src.ub if self.alpha >= 0 else src.lb, self.alpha)

        return LinearBound(lw, lb, uw, ub)

    def interval_propagate(self, *v):
        # v: [data, dim, index, src, alpha]
        # data=(lb, ub), dim=(val, val), index=(val, val), src=(lb, ub),
        # alpha=(val, val)
        assert not self.is_input_perturbed(2), (
            'BoundATenIndex_add: index must not be perturbed.')
        return Interval(
            self.forward(v[0].lower, v[1].lower, v[2].lower, v[3].lower if v[4].lower >= 0 else v[3].upper, v[4].lower),
            self.forward(v[0].upper, v[1].lower, v[2].lower, v[3].upper if v[4].lower >= 0 else v[3].lower, v[4].lower),
        )

BoundScatterElements = ScatterElements
BoundATenIndex_add = IndexAdd

def _assert_matching_biases(first, second):
    """Check exact agreement while treating colocated NaNs as equal."""
    assert isinstance(first, torch.Tensor)
    assert isinstance(second, torch.Tensor)
    matching = (first == second) | (torch.isnan(first) & torch.isnan(second))
    assert torch.all(matching)



class Relu(RelaxationCache, BoundRelu):
    _relaxation_impl = BoundRelu.bound_relax

    def bound_backward(self, last_lA, last_uA, x=None, start_node=None,
                       unstable_idx=None, reduce_bias=True, **kwargs):
        """
        start_node: the name of the layer where the backward bound propagation starts.
                    Can be the output layer or an intermediate layer.
        unstable_idx: indices for the unstable neurons, whose bounds need to be computed.
                      Either be a tuple (for patches) or a 1-D tensor.
        """
        lower = x.lower
        upper = x.upper
        # Get element-wise CROWN linear relaxations.
        (upper_d, upper_b, lower_d, lower_b, lb_lower_d, ub_lower_d,
            lb_upper_d, ub_upper_d, lb_upper_b, ub_upper_b, alpha_lookup_idx) = \
            self._backward_relaxation(last_lA, last_uA, x, start_node, unstable_idx)
        # save for calculate babsr score
        self.d = upper_d
        self.lA = last_lA
        # Save for initialization bounds.
        self.init_d = lower_d

        # Choose upper or lower bounds based on the sign of last_A
        def _bound_oneside(last_A, d_pos, d_neg, b_pos, b_neg):
            if last_A is None:
                return None, 0
            # Obtain the new linear relaxation coefficients based on the signs in last_A.
            # Both slopes have been zero-padded by maybe_unfold_patches, so
            # their products already vanish on padding cells. Cut propagation
            # bypasses this helper and retains its own masking guarantees.
            _A, _bias = multiply_by_A_signs(
                last_A, d_pos, d_neg, b_pos, b_neg, reduce_bias=reduce_bias,
                same_slope=self.get_bound_opt('same_slope', False),
                patches_padding_pos_masked=True)
            if isinstance(last_A, Patches):
                # Save the patch size, which will be used in init_alpha() to determine the number of optimizable parameters.
                A_prod = _A.patches
                if start_node is not None:
                    if last_A.unstable_idx is not None:
                        # Sparse patches, we need to construct the full patch size: (out_c, batch, out_h, out_w, c, h, w).
                        self.patch_size[start_node.name] = [
                            last_A.output_shape[1], A_prod.size(1),
                            last_A.output_shape[2], last_A.output_shape[3],
                            A_prod.size(-3), A_prod.size(-2), A_prod.size(-1)]
                    else:
                        # Regular patches.
                        self.patch_size[start_node.name] = A_prod.size()
            return _A, _bias

        ######## A problem with patches mode for cut constraint start ##########
        # There are cases that  the node that is in the constraint but not selected by the patches for the output node
        # trick: only count the small patches that have all the split node coeffs[ci].sum() equal to coeffs_unfolded[ci][out_h, out_w, -1].sum()
        # we should force these beta to be 0 to disable the effect of these constraints
        A = last_lA if last_lA is not None else last_uA
        current_layer_shape = lower.size()[1:]
        if self.cut_used and type(A) is Patches:
            self.cut_module.patch_trick(start_node, self.name, A, current_layer_shape)
        ######## A problem with patches mode for cut constraint end ##########

        if self.cut_used:
            if self.leaky_alpha > 0:
                raise NotImplementedError
            # propagate postrelu node in cut constraints
            last_lA, last_uA = self.cut_module.relu_cut(
                start_node, self.name, last_lA, last_uA, current_layer_shape,
                unstable_idx, batch_mask=self.inputs[0].alpha_beta_update_mask)
        # In patches mode we might need an unfold.
        # lower_d, upper_d, lower_b, upper_b: 1, batch, current_c, current_w, current_h or None
        upper_d = maybe_unfold_patches(upper_d, last_lA if last_lA is not None else last_uA)
        lower_d = maybe_unfold_patches(lower_d, last_lA if last_lA is not None else last_uA)
        upper_b = maybe_unfold_patches(upper_b, last_lA if last_lA is not None else last_uA)
        lower_b = maybe_unfold_patches(lower_b, last_lA if last_lA is not None else last_uA)  # for ReLU it is always None; keeping it here for completeness.
        # ub_lower_d and lb_lower_d might have sparse spec dimension, so they may need alpha_lookup_idx to convert to actual spec dim.
        ub_lower_d = maybe_unfold_patches(ub_lower_d, last_uA, alpha_lookup_idx=alpha_lookup_idx)
        ub_upper_d = maybe_unfold_patches(ub_upper_d, last_uA, alpha_lookup_idx=alpha_lookup_idx)
        # optimizable slope lb_lower_d: spec (only channels in spec layer), batch, current_c, current_w, current_h
        # patches mode lb_lower_d after unfold: unstable, batch, in_C, H, W
        lb_lower_d = maybe_unfold_patches(lb_lower_d, last_lA, alpha_lookup_idx=alpha_lookup_idx)
        lb_upper_d = maybe_unfold_patches(lb_upper_d, last_lA, alpha_lookup_idx=alpha_lookup_idx)
        # With the same-slope constraint, the optimized lower slope also
        # determines the upper line and its bias.
        ub_upper_b = maybe_unfold_patches(ub_upper_b, last_lA, alpha_lookup_idx=alpha_lookup_idx)
        lb_upper_b = maybe_unfold_patches(lb_upper_b, last_lA, alpha_lookup_idx=alpha_lookup_idx)

        if self.cut_used:
            assert reduce_bias
            # Here, we create a tuple includes 3 masks:
            # unstable_indicators. unstable neuron mask.
            # positive_indicators. previous unstable now split on z = 1.
            # negative_indicators. previous unstable now split on z = 0.
            unstable_indicators = (lower < 0) * (upper > 0)
            positive_indicators = ~(lower < 0) & self.gcp_unstable_relu_indicators
            negative_indicators = ~(upper > 0) & self.gcp_unstable_relu_indicators
            relu_indicators = (unstable_indicators, positive_indicators, negative_indicators)
            # propagate integer var of relu neuron (arelu) in cut constraints through relu layer
            lA, uA, lbias, ubias = self.cut_module.arelu_cut(
                start_node, self.name, last_lA, last_uA, lower_d, upper_d,
                lower_b, upper_b, lb_lower_d, ub_lower_d, relu_indicators, x, self.patch_size,
                current_layer_shape, unstable_idx,
                batch_mask=self.inputs[0].alpha_beta_update_mask)
        else:
            uA, ubias = _bound_oneside(
                last_uA, ub_upper_d if upper_d is None else upper_d,
                ub_lower_d if lower_d is None else lower_d,
                ub_upper_b if ub_upper_b is not None else upper_b, lower_b)
            lA, lbias = _bound_oneside(
                last_lA, lb_lower_d if lower_d is None else lower_d,
                lb_upper_d if upper_d is None else upper_d,
                lower_b, lb_upper_b if lb_upper_b is not None else upper_b)

        if self.cut_used:
            # propagate prerelu node in cut constraints
            lA, uA = self.cut_module.pre_cut(
                start_node, self.name, lA, uA, current_layer_shape, unstable_idx,
                batch_mask=self.inputs[0].alpha_beta_update_mask)
        self.masked_beta_lower = self.masked_beta_upper = None

        return [(lA, uA)], lbias, ubias


class Tanh(RelaxationCache, BoundTanh):
    _relaxation_impl = BoundTanh.bound_relax


class Sigmoid(RelaxationCache, BoundSigmoid):
    _relaxation_impl = BoundSigmoid.bound_relax


class Atan(RelaxationCache, BoundAtan):
    _relaxation_impl = BoundAtan.bound_relax


class Max(RelaxationCache, BoundMax):
    _relaxation_impl = BoundMax.bound_relax

    def bound_backward(self, last_lA, last_uA, x=None, y=None, start_shape=None,
                       start_node=None, **kwargs):
        # Get element-wise CROWN linear relaxations.
        upper_dx, upper_dy, upper_b, lower_dx, lower_dy, lower_b = \
            self._backward_relaxation(x, y, start_node)

        # Choose upper or lower bounds based on the sign of last_A
        def _bound_oneside(last_A, d_pos, d_neg, b_pos, b_neg):
            if last_A is None:
                return None, 0
            # Obtain the new linear relaxation coefficients based on the signs in last_A.
            _A, _bias = multiply_by_A_signs(
                last_A, d_pos, d_neg, b_pos, b_neg,
                patches_padding_pos_masked=self.get_bound_opt(
                    'clampmult_patches_padding_pos_masked', False))
            if isinstance(last_A, Patches):
                # Save the patch size, which will be used in init_slope() to determine the number of optimizable parameters.
                A_prod = _A.patches
                if start_node is not None:
                    # Regular patches.
                    self.patch_size[start_node.name] = A_prod.size()
            return _A, _bias

        # In patches mode we might need an unfold.
        # lower_dx, lower_dy, upper_dx, upper_dy, lower_b, upper_b: 1, batch, current_c, current_w, current_h or None
        # In _backward_relaxation, the lb_x etc. potentially got swapped. This may cause the memory to become
        # non-contiguous. This is not a problem if the spec_size is 1, e.g. if alphas are shared.
        upper_dx = upper_dx.contiguous()
        upper_dy = upper_dy.contiguous()
        lower_dx = lower_dx.contiguous()
        lower_dy = lower_dy.contiguous()
        upper_b = upper_b.contiguous()
        lower_b = lower_b.contiguous()


        upper_dx = maybe_unfold_patches(upper_dx, last_lA if last_lA is not None else last_uA)
        upper_dy = maybe_unfold_patches(upper_dy, last_lA if last_lA is not None else last_uA)
        lower_dx = maybe_unfold_patches(lower_dx, last_lA if last_lA is not None else last_uA)
        lower_dy = maybe_unfold_patches(lower_dy, last_lA if last_lA is not None else last_uA)
        upper_b = maybe_unfold_patches(upper_b, last_lA if last_lA is not None else last_uA)
        lower_b = maybe_unfold_patches(lower_b, last_lA if last_lA is not None else last_uA)

        uAx, ubias = _bound_oneside(last_uA, upper_dx, lower_dx, upper_b, lower_b)
        uAy, ubias2 = _bound_oneside(last_uA, upper_dy, lower_dy, upper_b, lower_b)
        if isinstance(ubias, torch.Tensor):
            _assert_matching_biases(ubias, ubias2)
        else:
            assert ubias == ubias2 == 0
        lAx, lbias = _bound_oneside(last_lA, lower_dx, upper_dx, lower_b, upper_b)
        lAy, lbias2 = _bound_oneside(last_lA, lower_dy, upper_dy, lower_b, upper_b)
        if isinstance(lbias, torch.Tensor):
            _assert_matching_biases(lbias, lbias2)
        else:
            assert lbias == lbias2 == 0

        return [(lAx, uAx), (lAy, uAy)], lbias, ubias


class Min(RelaxationCache, BoundMin):
    _relaxation_impl = BoundMin.bound_relax

    def bound_backward(self, last_lA, last_uA, x=None, y=None, start_shape=None,
                       start_node=None, **kwargs):
        # Get element-wise CROWN linear relaxations.
        upper_dx, upper_dy, upper_b, lower_dx, lower_dy, lower_b = \
            self._backward_relaxation(x, y, start_node)

        # Choose upper or lower bounds based on the sign of last_A
        def _bound_oneside(last_A, d_pos, d_neg, b_pos, b_neg):
            if last_A is None:
                return None, 0
            # Obtain the new linear relaxation coefficients based on the signs in last_A.
            _A, _bias = multiply_by_A_signs(
                last_A, d_pos, d_neg, b_pos, b_neg,
                patches_padding_pos_masked=self.get_bound_opt(
                    'clampmult_patches_padding_pos_masked', False))
            if isinstance(last_A, Patches):
                # Save the patch size, which will be used in init_slope() to determine the number of optimizable parameters.
                A_prod = _A.patches
                if start_node is not None:
                    # Regular patches.
                    self.patch_size[start_node.name] = A_prod.size()
            return _A, _bias

        # In patches mode we might need an unfold.
        # lower_dx, lower_dy, upper_dx, upper_dy, lower_b, upper_b: 1, batch, current_c, current_w, current_h or None
        # In _backward_relaxation, the lb_x etc. potentially got swapped. This may cause the memory to become
        # non-contiguous. This is not a problem if the spec_size is 1, e.g. if alphas are shared.
        upper_dx = upper_dx.contiguous()
        upper_dy = upper_dy.contiguous()
        lower_dx = lower_dx.contiguous()
        lower_dy = lower_dy.contiguous()
        upper_b = upper_b.contiguous()
        lower_b = lower_b.contiguous()


        upper_dx = maybe_unfold_patches(upper_dx, last_lA if last_lA is not None else last_uA)
        upper_dy = maybe_unfold_patches(upper_dy, last_lA if last_lA is not None else last_uA)
        lower_dx = maybe_unfold_patches(lower_dx, last_lA if last_lA is not None else last_uA)
        lower_dy = maybe_unfold_patches(lower_dy, last_lA if last_lA is not None else last_uA)
        upper_b = maybe_unfold_patches(upper_b, last_lA if last_lA is not None else last_uA)
        lower_b = maybe_unfold_patches(lower_b, last_lA if last_lA is not None else last_uA)

        uAx, ubias = _bound_oneside(last_uA, upper_dx, lower_dx, upper_b, lower_b)
        uAy, ubias2 = _bound_oneside(last_uA, upper_dy, lower_dy, upper_b, lower_b)
        if isinstance(ubias, torch.Tensor):
            _assert_matching_biases(ubias, ubias2)
        else:
            assert ubias == ubias2 == 0
        lAx, lbias = _bound_oneside(last_lA, lower_dx, upper_dx, lower_b, upper_b)
        lAy, lbias2 = _bound_oneside(last_lA, lower_dy, upper_dy, lower_b, upper_b)
        if isinstance(lbias, torch.Tensor):
            _assert_matching_biases(lbias, lbias2)
        else:
            assert lbias == lbias2 == 0

        return [(lAx, uAx), (lAy, uAy)], lbias, ubias


class LeakyRelu(RelaxationCache, BoundLeakyRelu):
    _relaxation_impl = BoundLeakyRelu.bound_relax

    bound_backward = Relu.bound_backward


class SignMerge(RelaxationCache, BoundSignMerge):
    _relaxation_impl = BoundSignMerge.bound_relax

    bound_backward = Relu.bound_backward


class Activation(RelaxationCache, BoundActivation):
    _relaxation_impl = BoundActivation.bound_relax


class OptimizableActivation(RelaxationCache, BoundOptimizableActivation):
    _relaxation_impl = BoundOptimizableActivation.bound_relax


class SShaped(RelaxationCache, BoundSShaped):
    _relaxation_impl = BoundSShaped.bound_relax


class TwoPieceLinear(RelaxationCache, BoundTwoPieceLinear):
    _relaxation_impl = BoundTwoPieceLinear.bound_relax


class MinMax(RelaxationCache, BoundMinMax):
    _relaxation_impl = BoundMinMax.bound_relax


class Softplus(RelaxationCache, BoundSoftplus):
    _relaxation_impl = BoundSoftplus.bound_relax


class Abs(RelaxationCache, BoundAbs):
    _relaxation_impl = BoundAbs.bound_relax


class ATenHeaviside(RelaxationCache, BoundATenHeaviside):
    _relaxation_impl = BoundATenHeaviside.bound_relax


class Floor(RelaxationCache, BoundFloor):
    _relaxation_impl = BoundFloor.bound_relax


class MultiPiecewiseNonlinear(RelaxationCache, BoundMultiPiecewiseNonlinear):
    _relaxation_impl = BoundMultiPiecewiseNonlinear.bound_relax


class HardTanh(RelaxationCache, BoundHardTanh):
    _relaxation_impl = BoundHardTanh.bound_relax


class Gelu(RelaxationCache, BoundGelu):
    _relaxation_impl = BoundGelu.bound_relax


class Sec(RelaxationCache, BoundSec):
    _relaxation_impl = BoundSec.bound_relax


class TanhGrad(RelaxationCache, BoundTanhGrad):
    _relaxation_impl = BoundTanhGrad.bound_relax


class SigmoidGrad(RelaxationCache, BoundSigmoidGrad):
    _relaxation_impl = BoundSigmoidGrad.bound_relax


class ReluGrad(RelaxationCache, BoundReluGrad):
    _relaxation_impl = BoundReluGrad.bound_relax


class Sign(RelaxationCache, BoundSign):
    _relaxation_impl = BoundSign.bound_relax


class MaxPool(RelaxationCache, BoundMaxPool):
    _relaxation_impl = BoundMaxPool.bound_relax


OPERATOR_CLASSES = {
    BoundActivation: Activation,
    BoundOptimizableActivation: OptimizableActivation,
    BoundSShaped: SShaped,
    BoundTwoPieceLinear: TwoPieceLinear,
    BoundMinMax: MinMax,
    BoundSoftplus: Softplus,
    BoundAbs: Abs,
    BoundATenHeaviside: ATenHeaviside,
    BoundFloor: Floor,
    BoundMultiPiecewiseNonlinear: MultiPiecewiseNonlinear,
    BoundHardTanh: HardTanh,
    BoundGelu: Gelu,
    BoundSec: Sec,
    BoundTanhGrad: TanhGrad,
    BoundSigmoidGrad: SigmoidGrad,
    BoundReluGrad: ReluGrad,
    BoundSign: Sign,
    BoundMaxPool: MaxPool,

    BoundLeakyRelu: LeakyRelu,
    BoundSignMerge: SignMerge,
    BoundRelu: Relu,
    BoundTanh: Tanh,
    BoundSigmoid: Sigmoid,
    BoundAtan: Atan,
    BoundMax: Max,
    BoundMin: Min,

    BoundMul: Mul,
    BoundSqr: Sqr,
    BoundLog: Log,
    BoundSqrt: Sqrt,
    BoundReciprocal: Reciprocal,
    BoundExp: Exp,
    BoundPow: Pow,
    BoundTan: Tan,
    BoundSin: Sin,
    BoundCos: Cos,
    BoundAdd: Add,
    BoundSub: Sub,
    BoundNeg: Neg,
    BoundLinear: Linear,
    BoundMatMul: MatMul,
}
ROLE = {gear: master.__name__ for master, gear in OPERATOR_CLASSES.items()}
ROLE.update({ScatterElements: "BoundScatterElements", IndexAdd: "BoundATenIndex_add"})


def role(node):
    return ROLE.get(type(node), type(node).__name__)
