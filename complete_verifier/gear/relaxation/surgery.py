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
"""Graph surgeries constructing GEAR's named activation classes."""
import torch
from auto_LiRPA.bound_ops import *
from auto_LiRPA.utils import logger
from auto_LiRPA.optimize_graph import _copy_node_properties, _check_merge, _pair_row

from .rewrites import matches, replacement_class

def _fuse_leaky_max(model: 'BoundedModule', node):
    """Fuse max(x, a*x) and return whether the node was replaced.

    A zero-dimensional literal 0 < a < 1 becomes LeakyReLU's negative slope.
    Both branches share the same FP32 or FP64 input node. Matching preserves
    shape and dtype, and other consumers keep their original inputs. At zero,
    concrete gradients follow LeakyReLU's subgradient convention.
    """
    for i, preactivation in enumerate(node.inputs):
        scaled = node.inputs[1-i]
        if not matches(model, scaled, BoundMul):
            continue
        if scaled.inputs[0] is preactivation:
            coefficient = scaled.inputs[1]
        elif scaled.inputs[1] is preactivation:
            coefficient = scaled.inputs[0]
        else:
            continue
        # Literals own fixed coefficients; model inputs and parameters stay live.
        if type(coefficient) is not BoundConstant:
            continue
        value = model.get_forward_value(coefficient)
        # A tensor with dimensions can promote the dtype of a later input.
        if value.ndim != 0:
            continue
        slope = value.item()
        if not 0 < slope < 1:
            continue
        input_value = model.get_forward_value(preactivation)
        scaled_value = model.get_forward_value(scaled)
        output = model.get_forward_value(node)
        if (input_value.dtype not in (torch.float32, torch.float64)
                or output.shape != input_value.shape
                or output.dtype != input_value.dtype
                or scaled_value.dtype != input_value.dtype):
            continue
        leaky_relu = replacement_class(model, node, BoundLeakyRelu)(
            attr={'alpha': slope}, inputs=[preactivation],
            options=model.bound_opts)
        leaky_relu.name = f'{node.name}/leaky_relu'
        _copy_node_properties(leaky_relu, node)
        model.add_nodes([leaky_relu])
        model.replace_node(node, leaky_relu)
        return True
    return False

def minmax_to_relu(model: 'BoundedModule'):
    """Rewrite constant-sided min/max and shared-input leaky maxima as ReLUs."""
    nodes = list(model.nodes())
    for node in nodes:
        if matches(model, node, BoundMax):
            if _fuse_leaky_max(model, node):
                continue
            for i, input_node in enumerate(node.inputs):
                if not input_node.perturbed:
                    logger.debug('Replacing BoundMax node %s', node)
                    # max(x, c) = ReLU(x - c) + c
                    node_sub = replacement_class(model, node, BoundSub)(inputs=[node.inputs[1-i], input_node],
                                        options=model.bound_opts)
                    node_sub.name = f'{node.name}/sub'
                    _copy_node_properties(node_sub, node)
                    node_relu = replacement_class(model, node, BoundRelu)(inputs=[node_sub],
                                          options=model.bound_opts)
                    node_relu.name = f'{node.name}/relu'
                    _copy_node_properties(node_relu, node)
                    node_add = replacement_class(model, node, BoundAdd)(inputs=[node_relu, input_node],
                                        options=model.bound_opts)
                    node_add.name = f'{node.name}/add'
                    _copy_node_properties(node_add, node)
                    model.add_nodes([node_sub, node_relu, node_add])
                    model.replace_node(node, node_add)
                    break
        elif matches(model, node, BoundMin):
            for i, input_node in enumerate(node.inputs):
                if not input_node.perturbed:
                    logger.debug('Replacing BoundMin node %s', node)
                    # min(x, c) = -ReLU(c - x) + c
                    node_sub_1 = replacement_class(model, node, BoundSub)(inputs=[input_node, node.inputs[1-i]],
                                          options=model.bound_opts)
                    node_sub_1.name = f'{node.name}/sub/1'
                    _copy_node_properties(node_sub_1, node)
                    node_relu = replacement_class(model, node, BoundRelu)(inputs=[node_sub_1],
                                          options=model.bound_opts)
                    node_relu.name = f'{node.name}/relu'
                    _copy_node_properties(node_relu, node)
                    node_sub_2 = replacement_class(model, node, BoundSub)(inputs=[input_node, node_relu],
                                          options=model.bound_opts)
                    node_sub_2.name = f'{node.name}/sub/2'
                    _copy_node_properties(node_sub_2, node)
                    model.add_nodes([node_sub_1, node_relu, node_sub_2])
                    model.replace_node(node, node_sub_2)
                    break

def optimize_relu_relation(model: 'BoundedModule'):
    """
    This graph optimization detects the optimizable path with
    the identity
        ReLU(ReLU(x + b) - ReLu(-x - b)) = ReLU(x + b)
    for both linear layer and convolution layer. Replace the
    sequence of nodes with pattern
        Gemm -> ReLU -> Gemm -> ReLU or
        Conv -> ReLU -> Conv -> ReLU
    to one single Gemm -> ReLU or Conv -> ReLU.
    """
    nodes = list(model.nodes())
    i = 0
    while i + 3 < len(nodes):
        A, B, C, D = nodes[i:i+4]

        # In Conv layers, we detect whether the optimization can be done
        # for pairs of channels. If so, the optimization eliminates one
        # Conv layer and recover the original results with the identity
        # in docstring.
        if (isinstance(A, BoundConv) and isinstance(B, BoundRelu) and
            isinstance(C, BoundConv) and isinstance(D, BoundRelu) and tuple(C.attr['kernel_shape'])==(1,1)):

            Ws = model.get_forward_value(C.inputs[1])
            Wc = model.get_forward_value(A.inputs[1])

            # We only care about 2D conv
            if Ws.ndim != 4 or Wc.ndim != 4:
                i += 1
                continue

            bs = (model.get_forward_value(C.inputs[2]) if C.has_bias
                  else torch.zeros_like(Ws[:, 0, 0, 0]))
            bc = (model.get_forward_value(A.inputs[2]) if A.has_bias
                  else torch.zeros_like(Wc[:, 0, 0, 0]))

            # Detect whether and where the identity presents in the weight matrix.
            pairs, skip = {}, set()
            for j in range(0, Wc.size(0) - 1):
                r = _pair_row(Wc, bc, Ws, j)
                if r is not None:
                    pairs[j] = r
                    skip.add(j + 1)

            ok = _check_merge(Ws, skip, pairs, bias=bs)
            if not ok:
                i += 1
                continue

            if pairs:
                Cout, Cin, kH, kW = Ws.size(0), Wc.size(1), *Wc.shape[2:]
                W_new = torch.empty((Cout, Cin, kH, kW), dtype=Wc.dtype, device=Wc.device)
                b_new = torch.empty((Cout,), dtype=bc.dtype, device=bc.device)


                # Build fused weight and bias
                dst = 0
                for src in range(Wc.size(0)):
                    if src in skip:
                        continue
                    b_new[dst] = bs[pairs[src]] + bc[src] if src in pairs else bc[src]
                    W_new[dst] = Wc[src]
                    dst += 1

                # Modify the graph using the newly built weights and bias
                weight_node = BoundParams('fused_weight', torch.nn.Parameter(W_new))
                bias_node = BoundParams('fused_bias', torch.nn.Parameter(b_new))
                weight_node.name = f'{A.name}/optimized/weight'
                bias_node.name = f'{A.name}/optimized/bias'

                fused = BoundConv(
                    attr=A.attr.copy(),
                    inputs=[A.inputs[0], weight_node, bias_node],
                    output_index=A.output_index,
                    options=model.bound_opts
                )
                fused.name = f'{A.name}/optimized'
                _copy_node_properties(fused, A)
                relu = replacement_class(model, D, BoundRelu)(inputs=[fused], options=model.bound_opts)
                relu.name = f'{A.name}/optimized/relu'
                _copy_node_properties(relu, D)

                model.add_nodes([weight_node, bias_node, fused, relu])
                model.replace_node(D, relu)
                model.replace_node(A, fused)
                model.delete_node(B)
                model.delete_node(C)

                # Skip the full sequence once the pattern is detected
                i += 4
                continue

        # In Linear layer, we detect whether the optimization can be
        # done for pair of rows. The code structure is similar the
        # one at Conv branch.
        elif (isinstance(A, BoundLinear) and isinstance(B, BoundRelu) and
            isinstance(C, BoundLinear) and isinstance(D, BoundRelu)):

            Ws = model.get_forward_value(A.inputs[1])
            Wm = model.get_forward_value(C.inputs[1])
            bs = (model.get_forward_value(A.inputs[2])
                  if len(A.inputs) == 3 else torch.zeros_like(Ws[:, 0]))
            bm = (model.get_forward_value(C.inputs[2])
                  if len(C.inputs) == 3 else torch.zeros_like(Wm[:, 0]))

            pairs, skip = {}, set()
            for j in range(0, Ws.size(0) - 1):
                r = _pair_row(Ws, bs, Wm, j)
                if r is not None:
                    pairs[j] = r
                    skip.add(j + 1)

            ok = _check_merge(Wm, skip, pairs, bias=bm)
            if not ok:
                i += 1
                continue

            if pairs:
                n_out = Wm.shape[0]
                W_new = torch.empty((n_out, Ws.shape[1]), dtype=Ws.dtype, device=A.attr['device'])
                b_new = torch.empty((n_out,), dtype=bs.dtype, device=A.attr['device'])

                dst = 0
                for src in range(Ws.size(0)):
                    if src in skip:
                        continue
                    b_new[dst] = bm[pairs[src]] + bs[src] if src in pairs else bs[src]
                    W_new[dst] = Ws[src]
                    dst += 1

                weight_node = BoundParams('fused_weight', torch.nn.Parameter(W_new), attr=dict(device=A.attr['device']))
                bias_node = BoundParams('fused_bias', torch.nn.Parameter(b_new), attr=dict(device=A.attr['device']))
                weight_node.name = f'{A.name}/optimized/weight'
                bias_node.name = f'{A.name}/optimized/bias'

                fused = replacement_class(model, A, BoundLinear)(
                    attr=A.attr.copy(),
                    inputs=[A.inputs[0], weight_node, bias_node],
                    output_index=A.output_index,
                    options=model.bound_opts
                )
                fused.name = f'{A.name}/optimized'
                _copy_node_properties(fused, A)
                relu = replacement_class(model, D, BoundRelu)(inputs=[fused], options=model.bound_opts)
                relu.name = f'{A.name}/optimized/relu'
                _copy_node_properties(relu, D)

                model.add_nodes([weight_node, bias_node, fused, relu])
                model.replace_node(D, relu)
                model.delete_node(A)
                model.delete_node(B)
                model.delete_node(C)

                i += 4
                continue
        i += 1


def merge_sec(model: 'BoundedModule'):
    nodes = list(model.nodes())
    for node in nodes:
        if matches(model, node, BoundReciprocal) and matches(model, node.inputs[0], BoundCos):
            node_new = replacement_class(model, node, BoundSec)(inputs=[node.inputs[0].inputs[0]])
            node_new.name = f'{node.inputs[0].name}/sec'
            _copy_node_properties(node_new, node)
            if node_new.name in model._modules:
                node_existing = model._modules[node_new.name]
                assert isinstance(node_existing, BoundSec)
                assert node_existing.inputs[0] == node.inputs[0].inputs[0]
                model.replace_node(node, node_existing)
            else:
                model.add_nodes([node_new])
                model.replace_node(node, node_new)
