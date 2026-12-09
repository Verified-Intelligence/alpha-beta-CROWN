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
"""GEAR graph rewrites, resolving replaced operators through the graph map."""
from fractions import Fraction
import time
import numpy as np
import torch
from auto_LiRPA.bound_ops import *
from auto_LiRPA.utils import logger
from auto_LiRPA.optimize_graph import _copy_node_properties
from .operators import OPERATOR_CLASSES, role

def matches(model, node, *classes):
    """Match exact native classes as well as their graph-local replacements."""
    return any(type(node) in (cls, model.bound_class(cls)) for cls in classes)


def replacement_class(model, node, cls):
    """Keep replacements in native complex subtrees native."""
    if node.from_complex_node or type(node) in OPERATOR_CLASSES:
        return cls
    return model.bound_class(cls)


SHARED_NODE_OPTIONS = ('undefined_relaxation_rows',)

def convert_sqr(model: 'BoundedModule'):
    """Replace BoundMul or Bound Pow with BoundSqr if applicable.

    1. If the two inputs nodes of a BoundMul node are the same, use BoundSqr.
    2. Pow(x, 2) can be replaced with BoundSqr.
    """
    nodes = list(model.nodes())
    for node in nodes:
        replace = False
        if matches(model, node, BoundMul) and node.inputs[0] == node.inputs[1]:
            replace = True
        elif matches(model, node, BoundPow):
            exponent = node.inputs[1]
            if (isinstance(exponent, (BoundBuffers, BoundConstant, BoundCast))
                    and model.get_forward_value(exponent) == 2):
                replace = True
        if replace:
            node_new = replacement_class(model, node, BoundSqr)(inputs=[node.inputs[0]])
            node_new.name = f'{node.name}/sqr'
            _copy_node_properties(node_new, node)
            model.add_nodes([node_new])
            logger.debug('Replaceing %s with %s', node, node_new)
            model.replace_node(node, node_new)

def share_node_options(model: 'BoundedModule'):
    for key in SHARED_NODE_OPTIONS:
        if key not in model.bound_opts:
            continue
        for node in model.nodes():
            opts = node.bound_opts
            if isinstance(opts, dict) and opts is not model.bound_opts:
                opts[key] = model.bound_opts[key]

class _HiddenSquareUnsupported(ValueError):
    """The exact proof cannot handle this expression within its size limits."""

class _HiddenSquarePolynomial:
    """Sparse rational polynomial; NumPy object arrays supply tensor operations.

    Monomials are sorted tuples of (input or opaque node name, flat element index).
    Arithmetic never uses floating point, including matrix/reduction sums.
    """

    def __init__(self, terms, deadline):
        self.terms = terms
        self.deadline = deadline
        self.check()

    def check(self):
        if time.monotonic() >= self.deadline:
            raise TimeoutError
        if len(self.terms) > 2000 or any(len(k) > 4 for k in self.terms):
            raise _HiddenSquareUnsupported

    def __add__(self, other):
        # Object-array sums/matmul can start their accumulation with integer 0.
        if not isinstance(other, _HiddenSquarePolynomial):
            if other == 0:
                return self
            raise _HiddenSquareUnsupported
        terms = self.terms.copy()
        for key, value in other.terms.items():
            terms[key] = terms.get(key, Fraction(0)) + value
            if not terms[key]:
                del terms[key]
        return _HiddenSquarePolynomial(terms, self.deadline)

    __radd__ = __add__

    def __neg__(self):
        return _HiddenSquarePolynomial(
            {k: -v for k, v in self.terms.items()}, self.deadline)

    def __sub__(self, other):
        return self + (-other)

    def __mul__(self, other):
        terms = {}
        for ka, va in self.terms.items():
            self.check()
            for kb, vb in other.terms.items():
                key = tuple(sorted(ka + kb))
                if len(key) > 4:
                    raise _HiddenSquareUnsupported
                terms[key] = terms.get(key, Fraction(0)) + va * vb
                if not terms[key]:
                    del terms[key]
                if len(terms) > 2000:
                    raise _HiddenSquareUnsupported
        return _HiddenSquarePolynomial(terms, self.deadline)

    def __truediv__(self, other):
        if other.terms.keys() != {()} or not other.terms[()]:
            raise _HiddenSquareUnsupported
        return _HiddenSquarePolynomial(
            {k: v / other.terms[()] for k, v in self.terms.items()}, self.deadline)

    def __pow__(self, exponent):
        terms = _HiddenSquarePolynomial({(): Fraction(1)}, self.deadline)
        if not self.terms:
            return terms if exponent == 0 else self
        if max(map(len, self.terms)) * exponent > 4:
            raise _HiddenSquareUnsupported
        base = self
        while exponent:
            if exponent & 1:
                terms = terms * base
            exponent //= 2
            if exponent:
                base = base * base
        return terms

class _HiddenSquareProof:
    def __init__(self, model, deadline):
        self.model = model
        self.deadline = deadline
        self.cache = {}

    def constant(self, value):
        values = (value if torch.is_tensor(value) else
                  torch.as_tensor(value, dtype=torch.float64)).detach().cpu()
        result = np.empty(tuple(values.shape), dtype=object)
        for i, scalar in enumerate(values.reshape(-1).tolist()):
            # Fraction(float) preserves the exact binary value of constants.
            coeff = Fraction(float(scalar)) if isinstance(scalar, float) else Fraction(scalar)
            result.flat[i] = _HiddenSquarePolynomial(
                {(): coeff} if coeff else {}, self.deadline)
        return result

    def atom(self, node, value):
        if not node.perturbed:
            return self.constant(value)
        result = np.empty(tuple(value.shape), dtype=object)
        for i in range(value.numel()):
            result.flat[i] = _HiddenSquarePolynomial(
                {((node.name, i),): Fraction(1)}, self.deadline)
        return result

    def build(self, node):
        if time.monotonic() >= self.deadline:
            raise TimeoutError
        if node in self.cache:
            result = self.cache[node]
            if result is None:
                raise _HiddenSquareUnsupported
            return result
        try:
            # NumPy's arithmetic on zero-dimensional object arrays can return
            # a bare polynomial. Keep the cache uniformly shaped, even scalars.
            result = np.asarray(self._build(node), dtype=object)
        except (_HiddenSquareUnsupported, RecursionError):
            self.cache[node] = None
            raise _HiddenSquareUnsupported from None
        self.cache[node] = result
        return result

    def _build(self, node):
        kind = type(node)
        value = self.model.get_forward_value(node)
        if kind is BoundInput:
            return self.atom(node, value)
        if kind is BoundConstant or (
                kind in (BoundBuffers, BoundParams) and not node.perturbed):
            return self.constant(value)

        if kind in (BoundGather, BoundSlice, BoundReshape, BoundUnsqueeze,
                    BoundSqueeze, BoundExpand):
            if any(p.perturbed for p in node.inputs[1:]):
                return self.atom(node, value)
            data = self.build(node.inputs[0])
            # These operators only select/rearrange elements. Running their
            # forward on integer indices gives an exact map, without arithmetic
            # on polynomial coefficients or a rounded autograd transpose.
            indices = torch.arange(data.size, device=value.device).reshape(data.shape)
            args = [self.model.get_forward_value(p) for p in node.inputs[1:]]
            selected = node.forward(indices, *args).detach().cpu().numpy()
            return data.reshape(-1)[selected]
        if kind is BoundConcat:
            return np.concatenate([self.build(p) for p in node.inputs], axis=node.axis)
        if kind is BoundReduceSum:
            if any(p.perturbed for p in node.inputs[1:]):
                return self.atom(node, value)
            axis = node.axis
            if axis is not None and not isinstance(axis, int):
                axis = tuple(axis)
            return np.asarray(self.build(node.inputs[0]).sum(
                axis=axis, keepdims=node.keepdim if axis is not None else False),
                dtype=object)
        if matches(self.model, node, BoundMatMul, BoundLinear):
            if (matches(self.model, node, BoundMatMul) and all(p.perturbed for p in node.inputs)) or (
                    matches(self.model, node, BoundLinear) and any(p.perturbed for p in node.inputs[1:])):
                return self.atom(node, value)
            a, b = [self.build(p) for p in node.inputs[:2]]
            if matches(self.model, node, BoundLinear):
                if node.transA:
                    a = a.swapaxes(-1, -2)
                if node.transB:
                    b = b.swapaxes(-1, -2)
                a = a * self.constant(node.alpha_linear)
            result = np.asarray(np.matmul(a, b), dtype=object)
            if len(node.inputs) == 3:
                result = result + self.build(node.inputs[2]) * self.constant(node.beta_linear)
            return result
        if matches(self.model, node, BoundPow):
            if node.inputs[1].perturbed:
                return self.atom(node, value)
            exponents = self.build(node.inputs[1])
            for e in exponents.flat:
                if any(k for k in e.terms):
                    return self.atom(node, value)
                exponent = e.terms.get((), Fraction(0))
                if exponent < 0 or exponent.denominator != 1:
                    return self.atom(node, value)
            a, exponents = np.broadcast_arrays(self.build(node.inputs[0]), exponents)
            result = np.empty(a.shape, dtype=object)
            for i, (p, e) in enumerate(zip(a.flat, exponents.flat)):
                exponent = e.terms.get((), Fraction(0))
                result.flat[i] = p ** int(exponent)
            return result
        if matches(self.model, node, BoundNeg, BoundSqr):
            a = self.build(node.inputs[0])
            return -a if matches(self.model, node, BoundNeg) else a * a
        if matches(self.model, node, BoundAdd, BoundSub, BoundMul, BoundDiv):
            if kind is BoundDiv and node.inputs[1].perturbed:
                return self.atom(node, value)
            a, b = [self.build(p) for p in node.inputs]
            if matches(self.model, node, BoundAdd):
                return a + b
            if matches(self.model, node, BoundSub):
                return a - b
            return a * b if matches(self.model, node, BoundMul) else a / b
        # An unsupported subgraph is an independent variable per element. Its
        # inputs are not expanded: only the same node can supply matching atoms.
        return self.atom(node, value)

    def scales(self, node):
        u, v = [self.build(p) for p in node.inputs]
        scales = []
        for pu, pv in zip(u.flat, v.flat):
            if time.monotonic() >= self.deadline:
                raise TimeoutError
            pu, pv = pu.terms, pv.terms
            if not pu or pu.keys() != pv.keys():
                return None
            anchor = next(iter(pu))
            c = pv[anchor] / pu[anchor]
            if not c or any(pv[k] != c * pu[k] for k in pu):
                return None
            if float(c) != c:
                return None
            scales.append(c)
        value = self.model.get_forward_value(node)
        result = torch.tensor([float(c) for c in scales],
                              dtype=value.dtype, device=value.device).reshape(value.shape)
        # Also reject rounding to the model's dtype (e.g. float32).
        if any(Fraction(float(a)) != c for a, c in zip(result.flatten().tolist(), scales)):
            return None
        return result

def rewrite_hidden_squares(model: 'BoundedModule'):
    """Opt-in exact proof of elementwise v = c*u, replacing u*v by c*Sqr(u).

    The replacement computes the identical polynomial in inputs and opaque
    atoms, proved with rational coefficients. Unsupported perturbed nodes are
    atoms keyed by node name and element index; unperturbed ones are constants.
    Degree > 4, > 2000 terms, and inexact scales are refused. A five-second
    budget stops proof work on the remaining Mul nodes.
    Returns the rewrite count before subsequent CSE/orphan cleanup.
    """
    if not model.bound_opts.get('hidden_square_rewrite', False):
        return 0
    deadline = time.monotonic() + 5.0
    # convert_sqr has just inserted nodes whose perturbation flags are not set.
    model._mark_perturbed_nodes(model.global_input)
    proof = _HiddenSquareProof(model, deadline)
    rewritten = 0
    for node in list(model.nodes()):
        if time.monotonic() >= deadline:
            break
        if not matches(model, node, BoundMul) or not all(p.perturbed for p in node.inputs):
            continue
        value = model.get_forward_value(node)
        if any(model.get_forward_value(p).shape != value.shape for p in node.inputs):
            continue
        try:
            scales = proof.scales(node)
        except TimeoutError:
            break
        except Exception:
            # A proof that fails for any reason (an operator attribute this walk
            # does not know, a shape it cannot map) just means no rewrite.
            continue
        if scales is None:
            continue
        square = replacement_class(model, node, BoundSqr)(inputs=[node.inputs[0]], options=model.bound_opts)
        square.name = f'{node.name}/hidden_square'
        _copy_node_properties(square, node)
        square.perturbed = True
        constant = BoundConstant(attr={'value': scales, 'device': value.device},
                                 options=model.bound_opts)
        constant.name = f'{node.name}/hidden_scale'
        constant.output_shape = scales.shape
        product = replacement_class(model, node, BoundMul)(inputs=[square, constant], options=model.bound_opts)
        product.name = f'{node.name}/hidden_scaled_square'
        _copy_node_properties(product, node)
        product.perturbed = True
        model.add_nodes([square, constant, product])
        model.replace_node(node, product)
        rewritten += 1
        logger.debug('Hidden square: replacing %s with %s', node, product)
    return rewritten

def pow_variable_exponent_to_exp_log(model: 'BoundedModule'):
    """Use exp(y log(x)) only on a strictly positive admitted base domain.

    The inserted log checks its input bounds before propagation and never clips
    a non-positive base away. A non-positive construction point retains Pow,
    whose variable-exponent bound method reports the unsupported case.
    """
    if not model.bound_opts.get('pow_variable_exponent_exp_log', False):
        return
    constant_types = (BoundBuffers, BoundConstant, BoundCast)
    for node in list(model.nodes()):
        if not matches(model, node, BoundPow) or isinstance(node.inputs[1], constant_types):
            continue
        base, exponent = node.inputs
        # A construction point outside the identity retains the literal power.
        if (model.get_forward_value(base) <= 0).any():
            continue
        node_log = replacement_class(model, node, BoundLog)(inputs=[base], options=model.bound_opts)
        node_log.require_positive_base = True
        node_log.name = f'{node.name}/log'
        _copy_node_properties(node_log, base)
        node_mul = replacement_class(model, node, BoundMul)(inputs=[exponent, node_log], options=model.bound_opts)
        node_mul.name = f'{node.name}/mul'
        _copy_node_properties(node_mul, node)
        node_exp = replacement_class(model, node, BoundExp)(inputs=[node_mul], options=model.bound_opts)
        node_exp.name = f'{node.name}/exp'
        _copy_node_properties(node_exp, node)
        model.add_nodes([node_log, node_mul, node_exp])
        logger.debug('Replacing %s with exp(y * log(x))', node)
        model.replace_node(node, node_exp)

def merge_identical_gather(model: 'BoundedModule'):
    """Merge BoundGather nodes that select the same constant index from the same node.

    Generated models write x_i * x_i as the product of two separate gathers of x_i. As
    distinct nodes the product is relaxed as a bilinear term of independent operands
    (on [-100, 100] its lower bound is -1e4 instead of 0) and convert_sqr, which needs
    one node on both sides, never fires. The merged nodes compute the same values, so
    this is exact.
    """
    seen = {}
    for node in list(model.nodes()):
        if type(node) is not BoundGather or len(node.inputs) != 2:
            continue
        x, index = node.inputs
        # A computed index may change from one forward to the next; only leaves are fixed.
        if index.perturbed or index.inputs or x.output_shape is None:
            continue
        idx = model.get_forward_value(index)
        if not isinstance(idx, torch.Tensor):
            continue
        axis = node.axis if node.axis >= 0 else node.axis + len(x.output_shape)
        key = (x.name, axis, idx.dtype, tuple(idx.shape), tuple(idx.reshape(-1).tolist()))
        if key in seen:
            logger.debug('Merging node %s to %s', node, seen[key])
            model.replace_node(node, seen[key])
        else:
            seen[key] = node

def _cse_key(model, node):
    """Hashable identity of what `node` computes, or None if it must not be merged."""
    if not node.inputs:
        if node.perturbed or role(node) == 'BoundInput':
            return None
        try:
            v = model.get_forward_value(node)
        except Exception:  # noqa: BLE001
            return None
        # Large tensors (weight matrices) are rarely duplicated; hashing their bytes
        # would copy them.
        if not isinstance(v, torch.Tensor) or v.numel() > 100_000:
            return None
        v = v.detach().cpu()
        return ('const', role(node), str(v.dtype), tuple(v.shape),
                v.contiguous().view(-1).numpy().tobytes())
    attr = getattr(node, 'attr', None) or {}
    try:
        attr_key = tuple(sorted((k, repr(v)) for k, v in attr.items() if k != 'device'))
    except Exception:  # noqa: BLE001
        return None
    # Not every op keeps its parameters in `attr` (a Cast's target dtype does not), so
    # the output dtype and shape are part of the key too.
    fv = getattr(node, 'forward_value', None)
    if not isinstance(fv, torch.Tensor):
        return None
    return (role(node), attr_key, tuple(i.name for i in node.inputs),
            getattr(node, 'output_index', 0), str(fv.dtype), tuple(fv.shape))

def merge_common_subexpressions(model: 'BoundedModule'):
    """Merge nodes that compute the same thing: leaf constants with equal values, and
    nodes of the same type and attributes on the same inputs (in topological order, so
    merged inputs expose merged consumers).

    Generated models give every sub-expression its own constant buffers, which the
    ONNX export cannot merge, so a repeated expression such as (x1 - x0^2) appears as
    distinct nodes and its product with itself is relaxed as a bilinear term of
    independent operands (-2800 instead of 0 for 100 (x1 - x0^2)^2 on [-2, 2]^2).
    Merged nodes compute identical values, so this is exact.
    """
    order, seen_names = [], set()

    def visit(node):
        stack = [(node, False)]
        while stack:
            n, done = stack.pop()
            if done:
                order.append(n)
                continue
            if n.name in seen_names:
                continue
            seen_names.add(n.name)
            stack.append((n, True))
            for i in n.inputs:
                if i.name not in seen_names:
                    stack.append((i, False))

    visit(model[model.final_name])
    canon = {}
    for node in order:
        if node.name not in model._modules:
            continue
        key = _cse_key(model, node)
        if key is None:
            continue
        other = canon.get(key)
        if other is None or other is node:
            canon[key] = node
            continue
        logger.debug('CSE: merging %s into %s', node, other)
        model.replace_node(node, other)
