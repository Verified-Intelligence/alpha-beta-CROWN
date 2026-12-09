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
"""Per-model propagation policy; master classes and globals remain untouched."""
from __future__ import annotations
import copy
import warnings
import torch
from torch import Tensor
from auto_LiRPA.bound_ops import *
from auto_LiRPA.utils import *
from auto_LiRPA.patches import *
from auto_LiRPA.perturbations import PerturbationLpNorm
from auto_LiRPA.interval_bound import _interval_propagate as _master_interval_propagate
from .range_gap import GapInterval as Interval
from .rounding import *
from .rounding import add_bound as add_enclosed_bound
from .undefined_rows import descriptor
from .constrained import ConstrainedBox
from .operators import Linear, IndexAdd as BoundATenIndex_add

FP_AFFINE_DEFAULT = False

def _affine_output_error(node, intervals):
    """Enclose add/sub rounding before their operands cancel in a linear form."""
    magnitude = sum(finite_abs(torch.maximum(v.lower.abs(), v.upper.abs()))
                    for v in intervals)
    return rounding_error(magnitude.to(dtype=node.output_dtype), len(intervals))

def _enclose_affine_interval(node, intervals, bounds):
    """Enclose the rounding of an add/sub endpoint.

    Each endpoint is one rounded addition of enclosed endpoints, so its error is at
    most u * |result| (an exact cancellation or an exact zero is exact). Operand
    magnitudes would push the exact lower bound 0 of a sum of squares below 0, and a
    following reciprocal then sees its pole (dea).
    """
    if isinstance(node, (BoundAdd, BoundSub)):
        n = len(intervals) - 1
        return Interval(
            widen_bound(bounds.lower, rounding_error(finite_abs(bounds.lower), n), -1),
            widen_bound(bounds.upper, rounding_error(finite_abs(bounds.upper), n), 1),
            getattr(bounds, 'range_gap', None))
    return bounds

def _unbounded_interval(self, node, batch_size):
    """A conservative enclosure when an operator cannot propagate an interval."""
    shape = list(node.output_shape)
    if node.batch_dim != -1:
        shape[node.batch_dim] = batch_size
    lower = torch.full(shape, -torch.inf, device=self.device,
                       dtype=self.get_output_dtype(node))
    return Interval(lower, -lower)

def _interval_propagate(node, intervals, input_states, **kwargs):
    bounds = _master_interval_propagate(node, intervals, input_states, **kwargs)
    return _enclose_affine_interval(node, intervals, bounds)


def _undefined_rows(A, no_pos, no_neg):
    """(spec, batch) rows of one bound pass that use an undefined relaxation side.

    A backward pass takes each element's relaxation side from the sign of its
    coefficient: `no_pos` masks the elements whose side for a positive
    coefficient is undefined, `no_neg` those for a negative one (input shape
    (batch, *elem)). Rows are exact for a dense A and an identity C; otherwise a
    batch element with any undefined element loses every row (shape (1, batch)).
    """
    if A is None:
        return None
    batch = no_pos.shape[0]
    if isinstance(A, eyeC) and A.shape[1] == batch:
        flat = no_pos.reshape(batch, -1)
        if flat.shape[1] == A.shape[0]:
            # Row s has coefficient +1 on element s and 0 elsewhere.
            return flat.transpose(0, 1)
    elif (isinstance(A, Tensor) and A.ndim >= 2 and A.shape[1] == batch
            and no_pos.ndim == A.ndim - 1):
        elem = tuple(A.shape[2:])
        try:
            pos = torch.broadcast_to(no_pos, (batch, *elem)).unsqueeze(0)
            neg = torch.broadcast_to(no_neg, (batch, *elem)).unsqueeze(0)
        except RuntimeError:
            pos = neg = None
        if pos is not None:
            hit = ((A > 0) & pos) | ((A < 0) & neg)
            return hit.reshape(A.shape[0], batch, -1).any(-1)
    return (no_pos | no_neg).reshape(batch, -1).any(-1).unsqueeze(0)

def _all_finite(A, lower_b, upper_b):
    """One host synchronization for all propagated coefficients and biases."""
    tensors = [t for pair in A for t in pair if isinstance(t, Tensor)]
    tensors += [t for t in (lower_b, upper_b) if isinstance(t, Tensor)]
    if not tensors:
        return True
    return bool(torch.stack([torch.isfinite(t).all() for t in tensors]).all())

def _drop_nonfinite_rows(A, side, bias, last_A):
    """Rows of one side whose propagated coefficients or bias are not finite.

    Returns (A, bias, rows) with those rows zeroed (they are discarded at the end
    of the pass, so their content is irrelevant); rows is None when all are finite.
    """
    if last_A is None or isinstance(last_A, Patches):
        return A, bias, None
    spec, batch = last_A.shape[:2]
    tensors = [a[side] for a in A if isinstance(a[side], Tensor)]
    if isinstance(bias, Tensor):
        tensors.append(bias)
    if not tensors or bool(torch.stack(
            [torch.isfinite(t).all() for t in tensors]).all()):
        return A, bias, None
    rows = torch.zeros(spec, batch, dtype=torch.bool, device=tensors[0].device)
    for t in tensors:
        if t.ndim >= 2 and tuple(t.shape[:2]) == (spec, batch):
            rows |= ~torch.isfinite(t).reshape(spec, batch, -1).all(-1)
        elif not bool(torch.isfinite(t).all()):
            rows[:] = True
    A = [tuple(_zero_rows(a[k], rows, spec, batch) if k == side else a[k]
               for k in range(2)) for a in A]
    bias = _zero_rows(bias, rows, spec, batch)
    return A, bias, rows

def _zero_rows(t, rows, spec, batch):
    if not isinstance(t, Tensor):
        return t
    if t.ndim >= 2 and tuple(t.shape[:2]) == (spec, batch):
        mask = rows.reshape(spec, batch, *([1] * (t.ndim - 2)))
        return torch.where(mask, torch.zeros_like(t), t)
    # Not laid out by rows: only a tensor of an all-discarded pass may be zeroed
    # (a non-finite one makes every row discarded above).
    return torch.zeros_like(t) if bool(rows.all()) else t

def _node_interval(self, l, mask):
    """l's own interval: its stored bounds when current, else interval arithmetic from
    its inputs' bounds (a node feeding only linear consumers never gets stored bounds;
    a square of an unbounded residual is still [0, inf))."""
    if (l.is_lower_bound_current() and l.is_upper_bound_current()
            and isinstance(l.lower, Tensor) and isinstance(l.upper, Tensor)
            and l.lower.shape == mask.shape):
        box = Interval(l.lower, l.upper)
    else:
        box = None
    try:
        if box is None:
            box = _interval_from_inputs(self, l, mask.shape[0])
        if isinstance(l, BoundSqr):
            # Intermediate/reference dictionaries store only hulls. Reconstruct
            # the gap chain even if a cached residual hull is (-inf, inf).
            gap_box = _interval_from_inputs(self, l, mask.shape[0], recompute_gap=True)
            if gap_box is not None:
                box = (gap_box if box is None else Interval(
                    torch.maximum(box.lower, gap_box.lower),
                    torch.minimum(box.upper, gap_box.upper)))
    except Exception:
        return None
    if box is None:
        return None
    return box.lower, box.upper

def _stop_undefined_interval(l, lA, uA, no_lower, no_upper, interval=None):
    """Replace coefficients selecting the undefined side by interval contributions.

    `interval` is l's own interval (_node_interval: stored bounds, else interval
    arithmetic from its inputs). Only elementwise activations with an identity
    input/output element map support this stop. Fixed
    parameters (such as a unary power's exponent) do not participate in the map.
    Matrix products and pooling can mix elements even when their shapes match.
    Unsupported coefficient layouts keep the undefined-row fallback.
    """
    mask = no_lower | no_upper
    if (not isinstance(l, BoundActivation)
            or isinstance(l, (BoundLinear, BoundMaxPool))
            or len(l.requires_input_bounds) not in (1, 2)
            or tuple(l.output_shape[1:]) != tuple(mask.shape[1:])
            or any(tuple(inp.output_shape[1:]) != tuple(l.output_shape[1:])
                   or not isinstance(inp.lower, Tensor) or inp.lower.shape != mask.shape
                   for inp in (l.inputs[i] for i in l.requires_input_bounds))
            or interval is None
            or any(A is not None and (not isinstance(A, Tensor)
                   or tuple(A.shape[1:]) != tuple(mask.shape))
                   for A in (lA, uA))):
        return None
    lower, upper = interval
    if (not isinstance(lower, Tensor) or not isinstance(upper, Tensor)
            or lower.shape != mask.shape or upper.shape != mask.shape
            or bool((torch.isnan(lower) | torch.isnan(upper) | (lower > upper)).any())):
        return None

    def stop(A, no_pos, no_neg, first, second):
        if A is None:
            return None, 0
        hit = ((A > 0) & no_pos.unsqueeze(0)) | ((A < 0) & no_neg.unsqueeze(0))
        selected = torch.where(hit, A, torch.zeros_like(A))
        # Select endpoints before multiplication: a zero coefficient contributes
        # zero even at an infinite endpoint, including during differentiation.
        endpoints = torch.where(selected > 0, first.unsqueeze(0),
                                torch.where(selected < 0, second.unsqueeze(0), 0))
        bias = (selected * endpoints).reshape(A.shape[0], A.shape[1], -1).sum(-1)
        return torch.where(hit, torch.zeros_like(A), A), bias

    lA, lower_b = stop(lA, no_lower, no_upper, lower, upper)
    uA, upper_b = stop(uA, no_upper, no_lower, upper, lower)
    return lA, uA, lower_b, upper_b

def _bound_backward_tolerant(self: 'BoundedModule', l, lA, uA, **kwargs):
    """l.bound_backward(), tolerating relaxations undefined on some elements.

    With the bound option `undefined_relaxation_rows`, an operator error that
    carries `.undefined` (an UndefinedRelaxation: a pole inside an input
    interval, an infinite endpoint) does not abort the pass. The rows whose
    coefficients select an undefined side are recorded -- backward_general sets
    their bounds to -inf / +inf, which is sound whatever else the row holds --
    and the operator runs again with those elements' input interval replaced;
    the replacement keeps every side that is still used valid. Input bounds are
    restored afterwards. Returns (A, lbias, ubias, rows_l, rows_u).

    `undefined_relaxation_interval` requires `undefined_relaxation_rows`. When
    enabled, an identity element map and an output interval allow
    stopping only coefficients selecting the undefined side: they are zeroed
    and their sign-selected interval contributions are added to the bias. Only
    non-finite contributions discard rows; the remaining coefficients retain their
    valid relaxation. For every x in the domain, z_e(x) lies in [z_l(e), z_u(e)],
    so lA[r,e] * z_e(x) is at least its constant contribution (and uA[r,e] *
    z_e(x) is at most its upper contribution). Adding the valid relaxations of
    the other coefficients therefore gives a sound bound. The operator then runs
    on the substituted input interval, whose defined side remains valid on the
    original domain.
    """
    if not self.bound_opts.get('undefined_relaxation_rows', False):
        A, lower_b, upper_b = l.bound_backward(lA, uA, *l.inputs, **kwargs)
        return A, lower_b, upper_b, None, None
    rows_l = rows_u = None
    stop_lower = stop_upper = None
    original_interval = None
    interval_checked = False
    saved = []
    try:
        for _ in range(2 * len(l.inputs) + 2):
            try:
                A, lower_b, upper_b = l.bound_backward(
                    lA, uA, *l.inputs, **kwargs)
                if stop_lower is not None:
                    lower_b, upper_b = lower_b + stop_lower, upper_b + stop_upper
                r_l = r_u = None
                if l.requires_input_bounds and not _all_finite(
                        A, lower_b, upper_b):
                    # A relaxation that overflowed (an inf slope, 0 * inf) leaves
                    # non-finite coefficients: those rows are unknown as well, and
                    # are zeroed so that no NaN reaches the concretization. Only
                    # relaxing nodes (they read input bounds) can create them.
                    A, lower_b, r_l = _drop_nonfinite_rows(A, 0, lower_b, lA)
                    A, upper_b, r_u = _drop_nonfinite_rows(A, 1, upper_b, uA)
                if r_l is not None:
                    rows_l = r_l if rows_l is None else rows_l | r_l
                if r_u is not None:
                    rows_u = r_u if rows_u is None else rows_u | r_u
                return A, lower_b, upper_b, rows_l, rows_u
            except (OperatorDomainError, OperatorCapabilityError) as error:
                info = getattr(error, 'undefined', None)
                if info is not None:
                    info = descriptor(info)
                if info is None:
                    # A capability/domain error without a per-element descriptor
                    # has no usable affine relaxation. Only rows using this
                    # output lose their bound; unrelated rows keep propagating.
                    mask = torch.ones_like(
                        _unbounded_interval(self, l, self.batch_size).lower,
                        dtype=torch.bool)
                    r_l = _undefined_rows(lA, mask, mask)
                    r_u = _undefined_rows(uA, mask, mask)
                    if r_l is not None:
                        rows_l = r_l if rows_l is None else rows_l | r_l
                    if r_u is not None:
                        rows_u = r_u if rows_u is None else rows_u | r_u
                    return ([(None, None) for _ in l.inputs],
                            0 if stop_lower is None else stop_lower,
                            0 if stop_upper is None else stop_upper, rows_l, rows_u)
                inp = l.inputs[info.input_index]
                if (not isinstance(inp.lower, Tensor)
                        or info.mask.shape != inp.lower.shape
                        or not bool(info.mask.any())):
                    raise
                # A lower bound uses the lower relaxation where the coefficient
                # is positive and the upper one where it is negative; an upper
                # bound the other way round.
                if (self.bound_opts.get('undefined_relaxation_interval', False)
                        and not interval_checked):
                    # A binary operator can fail once per input. Compute its
                    # interval before the FIRST substitution, and reuse it:
                    # later retries must not derive an enclosure from dummy inputs.
                    original_interval = _node_interval(self, l, info.mask)
                    interval_checked = True
                if isinstance(l, BoundSqr) and original_interval is not None:
                    # A square on an unbounded hull still has a defined tangent
                    # (usually zero). A range gap can give a stronger constant
                    # lower plane. Stop those elements at the square as well,
                    # before a zero tangent loses the gap at the reciprocal.
                    hull_lower = torch.where(inp.upper < 0, inp.upper ** 2,
                                             torch.where(inp.lower > 0, inp.lower ** 2, 0))
                    info.no_lower = info.no_lower | (
                        info.mask & (original_interval[0] > hull_lower))
                stopped = (_stop_undefined_interval(
                               l, lA, uA, info.no_lower, info.no_upper, original_interval)
                           if self.bound_opts.get('undefined_relaxation_interval', False)
                           else None)
                if stopped is not None:
                    lA, uA, lower_b, upper_b = stopped
                    if stop_lower is None:
                        stop_lower, stop_upper = lower_b, upper_b
                    else:
                        stop_lower, stop_upper = stop_lower + lower_b, stop_upper + upper_b
                    r_l = r_u = None
                else:
                    r_l = _undefined_rows(lA, info.no_lower, info.no_upper)
                    r_u = _undefined_rows(uA, info.no_upper, info.no_lower)
                if r_l is not None:
                    rows_l = r_l if rows_l is None else rows_l | r_l
                if r_u is not None:
                    rows_u = r_u if rows_u is None else rows_u | r_u
                saved.append((inp, inp._lower, inp._upper,
                              inp._is_lower_bound_current,
                              inp._is_upper_bound_current))
                inp.lower, inp.upper = info.substitute(inp.lower, inp.upper)
        raise RuntimeError(
            f'{l}: relaxation still undefined after replacing input intervals')
    finally:
        for inp, lower, upper, lower_current, upper_current in reversed(saved):
            inp._lower, inp._upper = lower, upper
            inp._is_lower_bound_current = lower_current
            inp._is_upper_bound_current = upper_current

def _rows_like(rows, bound):
    """A (spec, batch) or (1, batch) row mask shaped like a (batch, spec...) bound.

    A mask whose row count does not match falls back to whole batch elements, so a
    discarded row is never kept.
    """
    flat = bound.reshape(bound.shape[0], -1)
    mask = rows.transpose(0, 1)
    if mask.shape[1] not in (1, flat.shape[1]):
        mask = mask.any(1, keepdim=True)
    return mask.expand_as(flat).reshape(bound.shape)

def _discard_undefined_rows(lb, ub, undefined_l, undefined_u):
    """Bounds of rows with an undefined relaxation are unknown: -inf / +inf."""
    if undefined_l is not None and isinstance(lb, Tensor) and lb.ndim >= 1:
        lb = torch.where(_rows_like(undefined_l, lb),
                         torch.full_like(lb, -torch.inf), lb)
    if undefined_u is not None and isinstance(ub, Tensor) and ub.ndim >= 1:
        ub = torch.where(_rows_like(undefined_u, ub),
                         torch.full_like(ub, torch.inf), ub)
    return lb, ub

def _zero_undefined_root_A(A_record, roots, undefined_l, undefined_u):
    """The saved plane of a discarded row is vacuous: A = 0 with bias -inf / +inf."""
    for root in roots:
        entry = A_record.get(root.name)
        if entry is None:
            continue
        entry['lbias'], entry['ubias'] = _discard_undefined_rows(
            entry.get('lbias'), entry.get('ubias'), undefined_l, undefined_u)
        for key, rows in (('lA', undefined_l), ('uA', undefined_u)):
            A = entry.get(key)
            if rows is None or not isinstance(A, Tensor) or A.ndim < 2:
                continue
            mask = rows.transpose(0, 1)
            if mask.shape[1] not in (1, A.shape[1]):
                mask = mask.any(1, keepdim=True)
            mask = mask.expand(A.shape[0], A.shape[1])
            entry[key] = torch.where(
                mask.reshape(*mask.shape, *([1] * (A.ndim - 2))),
                torch.zeros_like(A), A)


def _canonicalize_saved_planes(records):
    """Export a vacuous plane for each invalid saved side.

    This is a post-save policy: it never changes the computed scalar bounds.
    Dense records have batch/spec leading dimensions, as do their biases.
    """
    for entry in records.values():
        for side, infinity in (('l', -torch.inf), ('u', torch.inf)):
            A, bias = entry.get(side + 'A'), entry.get(side + 'bias')
            if bias is None:
                # Intermediate bias-free linear planes use None for zero.
                # Validate coefficients before deciding whether to retain it.
                if isinstance(A, Tensor):
                    if torch.isfinite(A).all():
                        continue
                    bias = A.new_zeros(A.shape[:2])
                elif isinstance(A, Patches) and isinstance(A.patches, Tensor):
                    if torch.isfinite(A.patches).all():
                        continue
                    shape = ((A.shape[1], A.shape[0]) if A.unstable_idx is not None
                             else (A.shape[1], A.shape[0], *A.shape[2:4]))
                    bias = A.patches.new_zeros(shape)
            if not isinstance(bias, Tensor):
                continue
            invalid = torch.isnan(bias) | (bias == -infinity)
            if isinstance(A, Tensor):
                bad_A = ~torch.isfinite(A)
                while bad_A.ndim > invalid.ndim:
                    bad_A = bad_A.any(-1)
                invalid = invalid | bad_A
                if invalid.any():
                    mask = invalid.reshape(*invalid.shape, *([1] * (A.ndim - invalid.ndim)))
                    entry[side + 'A'] = torch.where(mask, torch.zeros_like(A), A)
            elif isinstance(A, Patches):
                # Patch storage uses a different row layout; discarding the
                # whole side is conservative if any stored coefficient fails.
                bad_A = isinstance(A.patches, Tensor) and (~torch.isfinite(A.patches)).any()
                if bad_A or invalid.any():
                    invalid = torch.ones_like(invalid)
                    zeros = (torch.zeros_like(A.patches) if isinstance(A.patches, Tensor)
                             else torch.zeros(A.shape, dtype=bias.dtype, device=bias.device))
                    entry[side + 'A'] = A.create_similar(zeros, identity=0)
            elif isinstance(A, eyeC) and invalid.any():
                invalid = torch.ones_like(invalid)
                entry[side + 'A'] = torch.zeros(A.shape, dtype=bias.dtype, device=bias.device)
            if invalid.any():
                entry[side + 'bias'] = torch.where(invalid, infinity, bias)

def _interval_from_inputs(self: 'BoundedModule', node, batch, cache=None,
                          recompute_gap=False):
    """Interval of `node` by interval arithmetic from its inputs, without storing.

    Current bounds of the right batch size are used where a node has them (they
    are sound); other perturbed ancestors are evaluated here, in topological
    order, and only kept locally. None if an input has no usable interval.
    """
    def stored(n):
        if not n.perturbed:
            value = self.get_forward_value(n)
            return Interval(value, value)
        if recompute_gap and isinstance(n, (
                BoundSqr, BoundReciprocal, BoundDiv, BoundMul, BoundAdd, BoundSub, BoundNeg)):
            return None
        if (n is not node and n.is_lower_bound_current()
                and n.is_upper_bound_current()
                and isinstance(n.lower, Tensor) and isinstance(n.upper, Tensor)
                and n.lower.ndim > 0 and n.lower.shape[0] == batch):
            lower, upper = n.lower, n.upper
            inverted = lower > upper
            if inverted.any():
                # An inverted interval means "infeasible" only if a sound tightening
                # made it; interval arithmetic on it is otherwise meaningless (hs025:
                # squares of [+inf, -c] gave c^2 > 0). Use the whole real line there.
                lower = torch.where(inverted, -torch.inf, lower)
                upper = torch.where(inverted, torch.inf, upper)
            return Interval(lower, upper, getattr(n, '_range_gap', None))
        return None

    known = {} if cache is None else cache
    order, stack, seen = [], [(node, False)], set()
    while stack:
        n, expanded = stack.pop()
        if expanded:
            order.append(n)
            continue
        if n.name in seen:
            continue
        seen.add(n.name)
        if n.name in known:
            continue
        box = stored(n)
        if box is not None:
            known[n.name] = box
            continue
        if n.name in self.root_names:
            return None
        stack.append((n, True))
        for inp in n.inputs:
            if inp.name not in seen:
                stack.append((inp, False))
    for n in order:
        try:
            box = _interval_propagate(n, [known[inp.name] for inp in n.inputs], [])
        except (OperatorDomainError, OperatorCapabilityError):
            box = _unbounded_interval(self, n, batch)
        lower = torch.where(torch.isnan(box.lower), -torch.inf, box.lower)
        upper = torch.where(torch.isnan(box.upper), torch.inf, box.upper)
        known[n.name] = Interval(lower, upper, getattr(box, 'range_gap', None))
    return known.get(node.name)

def _abs_dot(A, magnitude, unbounded=None):
    """<|A|, magnitude> per (spec, batch) row, one pass over |A|; magnitude (finite) and `unbounded` (an indicator,
    > 0 where a row meets an unbounded value) broadcast to A's per-row shape; a row with |A| > 0 on an indicated
    entry gets +inf."""
    spec, batch = A.shape[0], A.shape[1]
    abs_A = A.abs().reshape(spec, batch, -1)
    vectors = [magnitude] if unbounded is None else [magnitude, unbounded]
    if all(v.ndim < A.ndim - 1 for v in vectors):     # no batch dimension: one vector for every row
        V = torch.stack([torch.broadcast_to(v, A.shape[2:]).reshape(-1) for v in vectors], -1)
        out = abs_A.matmul(V.to(A.dtype)).unbind(-1)
    else:
        try:
            V = torch.stack([torch.broadcast_to(v, A.shape[1:]).reshape(batch, -1) for v in vectors], -1)
        except RuntimeError:    # a magnitude with a larger batch than A: sum over it (conservative)
            out = [(A.abs() * v).reshape(spec, batch, -1).sum(-1) for v in vectors]
        else:
            out = torch.einsum('sbn,bnk->sbk', abs_A, V.to(A.dtype)).unbind(-1)
    total = torch.nan_to_num(out[0], nan=torch.inf)
    return total if unbounded is None else torch.where(out[1] > 0, torch.inf, total)

def _higham(magnitude, k):
    """gamma_k times a computed magnitude, rigorously: gamma_k = k u / (1 - k u) (Higham Lemma 3.1, u = eps / 2) on the
    exact magnitude, which the computed one (sums and products of nonnegative terms) underestimates by at most
    gamma_n relatively; (k + 1) u (1 + 1e-6) covers both for k and n up to 1e9 terms. Unlike rounding_error's
    (k + 16) * 4 eps, no further safety factor."""
    return magnitude * ((k + 1) * torch.finfo(magnitude.dtype).eps / 2 * (1 + 1e-6))

def _exact_charge(error, unbounded):
    """An upper bound of <|error|, inf where unbounded> for exactly known errors: +inf on rows where a nonzero error
    meets an unbounded value, else 0."""
    return _abs_dot(error, torch.zeros((), dtype=error.dtype, device=error.device), unbounded)

def _sum_error(a, b, total):
    """(a + b) - total for total = fl(a + b), exactly (Knuth's TwoSum); +inf where total is not finite."""
    b_virtual = total - a
    error = (a - (total - b_virtual)) + (b - b_virtual)
    return torch.where(torch.isfinite(total), error, torch.inf)

def _product_error(a, b):
    """a b - fl(a b), exactly (Dekker's TwoProduct, no FMA needed; eager, uncontracted arithmetic); +inf where the
    product is not finite or a split could overflow. Like rounding_error and _higham, it ignores underflow."""
    product = a * b
    info = torch.finfo(product.dtype)
    half = (round(-math.log2(info.eps)) + 2) // 2   # ceil(precision / 2): 27 for float64
    factor = 2.0 ** half + 1

    def split(x):
        t = factor * x
        high = t - (t - x)
        return high, x - high
    a_high, a_low = split(a)
    b_high, b_low = split(b)
    error = ((a_high * b_high - product) + a_high * b_low + a_low * b_high) + a_low * b_low
    limit = info.max / 2.0 ** (half + 1)
    ok = torch.isfinite(product) & (a.abs() < limit) & (b.abs() < limit)
    return torch.where(ok, error, torch.inf)

def _abs_matmul(magnitude, constant, magnitude_first):
    """magnitude @ |constant| (or |constant| @ magnitude) for a nonnegative magnitude that may be +inf: +inf where an
    unbounded entry meets a nonzero coefficient, an exact zero term adds 0."""
    unbounded = torch.isinf(magnitude)
    both = torch.stack([torch.where(unbounded, 0, magnitude), unbounded.to(magnitude.dtype)])
    product = both.matmul(constant.abs()) if magnitude_first else constant.abs().matmul(both)
    return torch.where(product[1] > 0, torch.inf, product[0])

def _gather_repeats(node):
    """How often the most repeated index of a 1-D Gather occurs (its backward scatter-adds that many terms), cached
    for the node's index tensor."""
    cached = getattr(node, '_fp_gather_repeats', None)
    if cached is None or cached[0] is not node.indices:
        indices = node.indices.reshape(-1)
        repeats = int(torch.bincount(indices).max()) if indices.numel() else 0
        cached = node._fp_gather_repeats = (node.indices, repeats)
    return cached[1]

def _affine_backward_terms(node, last_A, A):
    """The rounding of an affine node's backward step from last_A to its inputs' A.

    Returns [(i, k, magnitude, product)]: the step's coefficients for input i round at most k times each (Higham's
    k, any summation order, FMA or not), so their error times the input's values is at most
    gamma_k <|last_A|, magnitude(m)>, magnitude(m) the node's output magnitude from input i alone on input
    magnitudes m, with |constants| (<|last_A|, |T_i|(m)> = <|T_i^*|(|last_A|), m>); i = 'bias' is the dot product of
    last_A with a Linear's folded bias (magnitude(None)). Where m is unbounded the term is vacuous, except for a
    product by constants (product = the constant): its exact error is used there instead. Exact steps (copies,
    slices, the expansion of ReduceSum, the gather of index_add with alpha 1) give no term, and neither do
    relaxations (left to their operators; None for a Linear/MatMul with a perturbed weight)."""
    if isinstance(node, BoundLinear):   # and BoundMatMul
        if isinstance(node, BoundMatMul):
            relaxed = node.is_input_perturbed(0) and node.is_input_perturbed(1)
        else:
            relaxed = node.is_input_perturbed(1)    # a perturbed weight: bound_backward_with_weight
        if relaxed:
            return None
        if isinstance(last_A, eyeC) or isinstance(last_A, OneHotC) and last_A.coeffs is None:
            return []   # rows of the weight and the bias, copied
        if (not isinstance(last_A, Tensor) or node.batched_weight_and_bias
                or node.use_seperate_weights_for_lower_and_upper_bounds):
            raise NotImplementedError(f'fp_enclosure affine_backward: {type(last_A).__name__} A at {node}')
        # Every entry of the input's A sums at most one product per output element.
        k = int(prod(node.output_shape[1:]))
        if isinstance(node, BoundMatMul):
            p = 1 if node.swap_x_and_weight else 0
            other = node.inputs[1 - p].forward_value
            return [(p, k, lambda m: _abs_matmul(m, other, p == 0), None)]
        weight = node.inputs[1].forward_value    # forward: x @ weight.t() (transB) or x @ weight
        right = weight.transpose(-2, -1) if node.transB else weight
        terms = [(0, k, lambda m: _abs_matmul(m, right, True), None)]
        # A perturbed bias takes last_A itself (exact); a fixed one is folded into the bias.
        if len(node.inputs) > 2 and not node.is_input_perturbed(2):
            bias = node.inputs[2].forward_value.abs() * abs(node.beta_linear)
            terms.append(('bias', k + (node.beta_linear != 1.0), lambda m: bias, None))
        return terms
    if isinstance(node, BoundGather):
        if node.indices.ndim == 0 or _gather_repeats(node) < 2:
            return []
        # The scatter-add into zeros: its first term is exact.
        return [(0, _gather_repeats(node) - 1,
                 lambda m: torch.index_select(m, dim=node.axis, index=node.indices), None)]
    if isinstance(node, BoundATenIndex_add):
        if node.alpha == 1.0:
            return []
        # src's A is the gather of last_A times alpha: one rounding, on the output positions src is added to.
        def scattered(m):
            shape = list(last_A.shape[1:])
            shape[node.axis] = m.shape[node.axis]
            return torch.zeros(last_A.shape[1:], dtype=m.dtype, device=m.device).index_add(
                node.axis, node.index, abs(node.alpha) * m.expand(shape))
        return [(3, 1, scattered, None)]
    if isinstance(node, BoundReduceMean):
        # The expansion of last_A (exact) divided by the reduced size: one rounding.
        return [(0, 1, lambda m: node.forward(m, *[inp.forward_value for inp in node.inputs[1:]]), None)]
    if isinstance(node, BoundMul) and node.is_linear_op:
        value = node.inputs[1 if node.inputs[0].perturbed else 0].forward_value
        cached = getattr(node, '_fp_factor', None)
        if (cached is None or cached[0] is not value or cached[1].dtype != last_A.dtype
                or cached[1].device != last_A.device):
            factor = value.to(last_A)
            # Products by 0 or a power of two are exact.
            inexact = torch.where((factor == 0) | (torch.frexp(factor).mantissa.abs() == 0.5), 0, factor.abs())
            cached = node._fp_factor = (value, factor, inexact)
        factor, inexact = cached[1], cached[2]
    elif isinstance(node, (BoundAdd, BoundSub, BoundWhere, BoundExpand)):
        factor = None
    else:
        return []
    # Elementwise with broadcasting: the product by a constant (Mul), then the sum over the broadcast elements.
    expand = lambda m: torch.broadcast_to(m, last_A.shape[1:])
    terms = []
    for i, (lA_i, uA_i) in enumerate(A):
        A_i = lA_i if lA_i is not None else uA_i
        if not isinstance(A_i, Tensor):
            continue
        if factor is not None:
            terms.append((i, 1, lambda m: expand(inexact * m), factor))
        r = last_A[0, 0].numel() // max(A_i[0, 0].numel(), 1)
        if r > 1:
            terms.append((i, r - 1, lambda m: expand(m if factor is None else factor.abs() * m), None))
    return terms

def _magnitude(self: 'BoundedModule', node, batch, cache):
    """(m, unbounded): an elementwise bound m >= |h| of node's values (its infinite entries zeroed) and the 0/1
    indicator of the unbounded entries (None if there are none), from the node's own current bounds (an inverted
    interval counts as unbounded, as in _interval_from_inputs), a root's box, or interval arithmetic from its inputs;
    None if no interval is known. Cached per backward pass."""
    key = ('magnitude', node.name)
    if key not in cache:
        box = None
        if not node.perturbed:
            lower = upper = self.get_forward_value(node)
        elif (node.is_lower_bound_current() and node.is_upper_bound_current() and isinstance(node.lower, Tensor)
                and isinstance(node.upper, Tensor) and node.lower.ndim > 0 and node.lower.shape[0] == batch):
            lower, upper = node.lower, node.upper
        else:
            lower = upper = None
        # From the node's own values or bounds it is also kept on the node, for the next passes with the same ones
        # (the same tensors, not modified in place since).
        kept = getattr(node, '_fp_magnitude', None)
        if (lower is not None and kept is not None and kept[0] is lower and kept[1] is upper
                and kept[2] == (lower._version, upper._version)):
            cache[key] = kept[3]
            return kept[3]
        if lower is None:
            box = _interval_from_inputs(self, node, batch, cache=cache)
            if (box is None and node.name in self.root_names and isinstance(node.lower, Tensor)
                    and isinstance(node.upper, Tensor)):
                box = Interval(node.lower, node.upper)  # a perturbed root's own box (compute_bounds sets it)
            lower, upper = (None, None) if box is None else (box.lower, box.upper)
        if lower is None:
            cache[key] = None
        else:
            # max(|l|, |u|) = max(-l, u) for l <= u
            m = torch.where(lower > upper, torch.inf, torch.maximum(-lower, upper))
            unbounded = torch.isinf(m)
            cache[key] = (torch.where(unbounded, 0, m), unbounded.to(m.dtype) if bool(unbounded.any()) else None)
            if box is None:
                node._fp_magnitude = (lower, upper, (lower._version, upper._version), cache[key])
    return cache[key]

def _merge_charge(old, new, m, unbounded, now):
    """add_bound's old + new errs by at most u/(1 - u) |fl(old + new)| per entry: charged now as gamma_1 on the
    finite magnitudes (`now`), or later by the node itself on its final A (_enclose_affine_backward's `deferred`).
    Where the values are unbounded, the exact error (TwoSum) is charged now, so an exact merge costs nothing."""
    if not now and unbounded is None:
        return 0
    total = old + new   # what add_bound's addA computes
    charge = _higham(_abs_dot(total, m), 1) if now else 0
    if unbounded is not None:
        charge = charge + _exact_charge(_sum_error(old, new, total), unbounded)
    return charge

def _enclose_affine_backward(self: 'BoundedModule', node, lA, uA, A, batch_size, cache, remaining, deferred):
    """Rounding of one backward step through `node`, as (lower, upper) bias corrections
    (bound_opts fp_enclosure affine_backward).

    Every step is charged against the computed last_A it starts from, so the charges of all steps add up: after each
    step, C f(x) >= sum_n A_n h_n(x) + lb - e for the computed A_n. The affine step's own rounding
    (_affine_backward_terms) is concretized on its inputs' magnitudes, all terms in one pass over |last_A|. So is
    add_bound's merge of each new A into the A accumulated at an input: the last merge into a node that is processed
    later (`remaining` contributions none, recorded in `deferred`) is charged there, as gamma_1 <|its A|, its
    magnitude>, in the same pass as its own step; other merges right away (_merge_charge). Relaxations are left to
    their operators."""
    terms = _affine_backward_terms(node, lA if lA is not None else uA, A) or []
    need = {i for i, _, _, _ in terms if i != 'bias'}
    for i, inp in enumerate(node.inputs):
        for side in (0, 1):
            if A[i][side] is not None and ((inp.lA, inp.uA)[side] is not None or node.inputs.count(inp) > 1):
                need.add(i)
    own = [side for side in (0, 1) if node.name in deferred.get(side, ())]
    if not terms and not need and not own:
        return 0, 0
    magnitudes = {}
    for i in need:
        magnitudes[i] = _magnitude(self, node.inputs[i], batch_size, cache)
        if magnitudes[i] is None:
            return torch.inf, torch.inf

    corrections = []
    for side, last_A in enumerate((lA, uA)):
        error = 0
        if last_A is None:
            corrections.append(error)
            continue
        vector, unbounded = 0, 0
        for i, k, magnitude, product in terms:
            if i == 'bias':
                vector = vector + _higham(magnitude(None), k)
                continue
            m, m_unbounded = magnitudes[i]
            vector = vector + _higham(magnitude(m), k)
            if m_unbounded is None:
                continue
            if product is None:
                unbounded = unbounded + magnitude(m_unbounded)
            else:   # the exact error of the products on the unbounded entries
                hit = magnitude(m_unbounded)
                if bool((hit > 0).any()):
                    error = error + _exact_charge(_product_error(last_A, product), hit)
        if side in own:
            m, m_unbounded = _magnitude(self, node, batch_size, cache)
            if (node.lA, node.uA)[side] is last_A:
                vector = vector + _higham(m, 1)
            else:   # last_A is not the accumulated A (beta-CROWN replaced it)
                error = error + _higham(_abs_dot((node.lA, node.uA)[side], m), 1)
            deferred[side].discard(node.name)
        if torch.is_tensor(vector):
            error = error + _abs_dot(last_A, vector, unbounded if torch.is_tensor(unbounded) else None)
        accumulated = {}
        for i, inp in enumerate(node.inputs):
            new = A[i][side]
            old = accumulated.get(inp.name, (inp.lA, inp.uA)[side])
            later = inp in node.inputs[i + 1:]
            if new is not None and old is not None:
                if not (isinstance(old, Tensor) and isinstance(new, Tensor)):
                    raise NotImplementedError(f'fp_enclosure affine_backward: merging {type(old).__name__} and '
                                              f'{type(new).__name__} A at {inp}')
                last = (not later and remaining.get(inp.name, 0) == 0 and inp.perturbed
                        and inp.name not in self.root_names)
                m, m_unbounded = magnitudes[i]
                error = error + _merge_charge(old, new, m, m_unbounded, now=not last)
                if last:
                    deferred.setdefault(side, set()).add(inp.name)
            if later:
                accumulated[inp.name] = new if old is None else old if new is None else old + new
        corrections.append(error)
    return corrections[0], corrections[1]

def _interval_fallback_rows(self: 'BoundedModule', node, C, lb, ub,
                            undefined_l, undefined_u):
    """Discarded rows of a dense or identity specification C get interval bounds.

    The node's interval follows from its inputs' current bounds by interval
    arithmetic, which needs no relaxation; C maps it to row bounds with the
    matching endpoint per coefficient sign. Sound whenever the input bounds are.
    """
    if isinstance(C, eyeC):
        # Identity rows: row s is element s of the node.
        C_dense = None
    elif isinstance(C, Tensor) and C.ndim >= 2:
        C_dense = C
    else:
        return lb, ub
    spec, batch = C.shape[:2]
    try:
        box = _interval_from_inputs(self, node, batch)
    except (OperatorDomainError, OperatorCapabilityError, NotImplementedError,
            TypeError, RuntimeError):
        return lb, ub
    if box is None:
        return lb, ub
    lower, upper = box.lower, box.upper
    if (not isinstance(lower, Tensor) or not isinstance(upper, Tensor)
            or lower.ndim == 0 or lower.shape[0] != batch):
        return lb, ub
    lower = torch.where(torch.isnan(lower), -torch.inf, lower)
    upper = torch.where(torch.isnan(upper), torch.inf, upper)
    if C_dense is None:
        if lower[0].numel() != spec:
            return lb, ub

        def _row(first, second):
            return first.reshape(batch, spec)
    else:
        lower, upper = lower.unsqueeze(0), upper.unsqueeze(0)
        zero = torch.zeros((), dtype=C.dtype, device=C.device)

        def _row(first, second):
            # sum_j C_j * (first_j if C_j > 0 else second_j), skipping C_j == 0.
            value = (torch.where(C > 0, C * first, zero)
                     + torch.where(C < 0, C * second, zero))
            return value.reshape(spec, batch, -1).sum(-1).transpose(0, 1)

    if undefined_l is not None and isinstance(lb, Tensor) and lb.shape == (batch, spec):
        lb = torch.where(_rows_like(undefined_l, lb),
                         torch.fmax(lb, _row(lower, upper).to(lb)), lb)
    if undefined_u is not None and isinstance(ub, Tensor) and ub.shape == (batch, spec):
        ub = torch.where(_rows_like(undefined_u, ub),
                         torch.fmin(ub, _row(upper, lower).to(ub)), ub)
    return lb, ub

def get_bias(node, A, bias):
    # GEAR corrects stale batch_dim from the actual dense operand shapes.
    # The remaining validation, NaN fallback and Patches arithmetic stay pinned
    # to the reviewed parent, without mutating the node's persistent state.
    if (isinstance(A, Tensor) and isinstance(bias, Tensor) and node.batch_dim == -1
            and bias.ndim == A.ndim-1 and tuple(bias.shape) == tuple(A.shape[1:])):
        from types import SimpleNamespace
        return Bound.get_bias(SimpleNamespace(batch_dim=0), A, bias)
    return Bound.get_bias(node, A, bias)

def add_constant_node(lb, ub, node):
    def contribution(A, sign):
        bound = get_bias(node, A, node.forward_value)
        if not isinstance(bound, Tensor):
            return bound
        if isinstance(A, Tensor):
            abs_A = finite_abs(A)
        elif isinstance(A, Patches) and not A.identity:
            abs_A = A.create_similar(patches=finite_abs(A.patches))
        else:
            abs_A = A
        magnitude = get_bias(node, abs_A, finite_abs(node.forward_value))
        return widen_bound(bound, rounding_error(magnitude, coefficient_terms(A)), sign)

    new_lb = contribution(node.lA, -1)
    new_ub = contribution(node.uA, 1)
    if isinstance(lb, Tensor) and isinstance(new_lb, Tensor) and lb.ndim > 0 and lb.ndim != new_lb.ndim:
        new_lb = new_lb.reshape(lb.shape)
    if isinstance(ub, Tensor) and isinstance(new_ub, Tensor) and ub.ndim > 0 and ub.ndim != new_ub.ndim:
        new_ub = new_ub.reshape(ub.shape)
    lb = add_enclosed_bound(lb, new_lb, -1) # FIXME (09/16): shape for the bias of BoundConstant.
    ub = add_enclosed_bound(ub, new_ub, 1)
    return lb, ub

class BackwardPass:
    def __init__(self, model, degree_out, batch_size):
        self.model = model
        self.degree_out = degree_out
        self.batch_size = batch_size
        self.fp_affine = model.bound_opts.get('fp_enclosure', {}).get('affine_backward', FP_AFFINE_DEFAULT)
        self.deferred_merges = {}
        self.undefined_l = self.undefined_u = None
        self.rounding_intervals = {}

    def constant_node(self, lb, ub, node):
        return add_constant_node(lb, ub, node)

    def bound_backward(self, node, lA, uA, *, start_node, unstable_idx, start_shape):
        model, batch_size = self.model, self.batch_size
        A, lower_b, upper_b, rows_l, rows_u = _bound_backward_tolerant(
            model, node, lA, uA, start_node=start_node,
            unstable_idx=unstable_idx, start_shape=start_shape)
        if isinstance(node, (BoundAdd, BoundSub)):
            intervals = [_interval_from_inputs(model, inp, batch_size,
                         cache=self.rounding_intervals) for inp in node.inputs]
            if all(box is not None for box in intervals):
                error = _affine_output_error(node, intervals)
                for last_A, sign in ((lA, -1), (uA, 1)):
                    if isinstance(last_A, Tensor):
                        contribution = finite_abs(last_A) * error.unsqueeze(0)
                        contribution = contribution.reshape(last_A.shape[0], batch_size, -1).sum(-1)
                        if sign == -1:
                            lower_b = lower_b - contribution
                        else:
                            upper_b = upper_b + contribution
        if self.fp_affine:
            error_l, error_u = _enclose_affine_backward(
                model, node, lA, uA, A, batch_size, self.rounding_intervals,
                self.degree_out, self.deferred_merges)
            lower_b = lower_b - error_l
            upper_b = upper_b + error_u
        if rows_l is not None:
            self.undefined_l = rows_l if self.undefined_l is None else self.undefined_l | rows_l
        if rows_u is not None:
            self.undefined_u = rows_u if self.undefined_u is None else self.undefined_u | rows_u
        return A, lower_b, upper_b

    def add_bias(self, lb, ub, lower_b, upper_b):
        return add_enclosed_bound(lb, lower_b, -1), add_enclosed_bound(ub, upper_b, 1)

    def zero_undefined_A(self, records):
        _zero_undefined_root_A(records, self.model.nodes(), self.undefined_l, self.undefined_u)
        _canonicalize_saved_planes(records)

    def before_concretize(self, lb, ub, batch_size, output_dim):
        if lb.ndim == 0:
            lb = lb.expand(batch_size, output_dim)
        if ub.ndim == 0:
            ub = ub.expand(batch_size, output_dim)
        return lb, ub

    def finish(self, bound_node, C, lb, ub):
        if self.undefined_l is not None or self.undefined_u is not None:
            lb, ub = _discard_undefined_rows(lb, ub, self.undefined_l, self.undefined_u)
            model = self.model
            if model.return_A and model.needed_A_dict and bound_node.name in model.needed_A_dict:
                self.zero_undefined_A(model.A_dict[bound_node.name])
            lb, ub = _interval_fallback_rows(model, bound_node, C, lb, ub, self.undefined_l, self.undefined_u)
        model = self.model
        if model.return_A and model.needed_A_dict and bound_node.name in model.needed_A_dict:
            _canonicalize_saved_planes(model.A_dict[bound_node.name])
        return lb, ub


class RelaxationPolicy:
    """Enclose CROWN and alpha-CROWN backward passes for input splitting.

    The policy covers passes with INVPROP, output beta and cuts disabled.
    """

    def begin_backward(self, model, degree_out, batch_size):
        if (model.bound_opts['optimize_bound_args']['enable_beta_crown']
                or model.cut_used):
            raise ValueError('GEAR backward policy does not support output beta or cuts.')
        return BackwardPass(model, degree_out, batch_size)

    @staticmethod
    def sanitize(lower, upper):
        if isinstance(lower, Tensor) and torch.isnan(lower).any():
            lower = torch.where(torch.isnan(lower), torch.full_like(lower, -torch.inf), lower)
        if isinstance(upper, Tensor) and torch.isnan(upper).any():
            upper = torch.where(torch.isnan(upper), torch.full_like(upper, torch.inf), upper)
        return lower, upper

    @staticmethod
    def widen_constant_root(A, fv, out, sign, root, *, input_shape):
        if isinstance(A, (Patches, eyeC)) or type(root) == BoundInput:
            value = fv if isinstance(A, Patches) else fv.flatten(1)
            error = box_rounding_error(A, value, value, input_shape=input_shape).reshape(out.shape)
        else:
            error = rounding_error(
                finite_abs(A).matmul(finite_abs(fv).view(-1, 1)).squeeze(-1), fv.numel())
        return widen_bound(out, error, sign)

    @staticmethod
    def widen_box(root, A, bound, sign):
        ptb = root.perturbation
        if isinstance(ptb, ConstrainedBox) or not isinstance(ptb, PerturbationLpNorm):
            return bound
        x = root.center.unsqueeze(0) if isinstance(root, BoundParams) else root.center
        x_L, x_U, _, _ = ptb.get_input_bounds(x, A)
        error = box_rounding_error(A, x_L, x_U).reshape(bound.shape)
        return widen_bound(bound, error, sign)

    @staticmethod
    def widen_bias(lb, ub, roots):
        for side, sign in (('l', -1), ('u', 1)):
            bias = lb if side == 'l' else ub
            if isinstance(bias, Tensor):
                n = sum(coefficient_terms(A) for root in roots
                        if (A := getattr(root, side+'A')) is not None)
                bias = widen_bound(bias, rounding_error(finite_abs(bias), n), sign)
                if side == 'l':
                    lb = bias
                else:
                    ub = bias
        return lb, ub

    add = staticmethod(add_enclosed_bound)
    bound_box = staticmethod(Linear._bound_box)

    @staticmethod
    def input_intervals(node):
        return [Interval(inp.lower, inp.upper, getattr(inp, '_range_gap', None)) for inp in node.inputs]

    @staticmethod
    def interval_propagate(model, node, intervals, input_states, **kwargs):
        try:
            return _interval_propagate(node, intervals, input_states, **kwargs)
        except (OperatorDomainError, OperatorCapabilityError):
            if not model.bound_opts.get('undefined_relaxation_rows', False):
                raise
            return _unbounded_interval(model, node, model.batch_size)

    @staticmethod
    def keep_gap(node, bounds):
        node._range_gap = getattr(bounds, 'range_gap', None)
