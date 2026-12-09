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
"""GEAR graph construction, leaving auto_LiRPA defaults and classes untouched.

Nodes inside master's complex expansions (LayerNorm and complex Softmax) keep master's
classes and relaxations. GEAR's exact graph rewrites still reach those nodes and build
master-class replacements. Their bounds can therefore differ from bounds obtained with
GEAR's operator relaxations.
"""
from auto_LiRPA import BoundedModule
from auto_LiRPA.bound_ops import *
from auto_LiRPA.optimize_graph import merge_identical_act, div_to_mul
from .surgery import minmax_to_relu, optimize_relu_relation, merge_sec
from .rewrites import (convert_sqr, merge_identical_gather, merge_common_subexpressions,
    rewrite_hidden_squares, pow_variable_exponent_to_exp_log, share_node_options)
from .operators import OPERATOR_CLASSES, ScatterElements, IndexAdd
from .policy import RelaxationPolicy
from .indexing import index_add_symbolics
from .range_gap import GapInterval


class RelaxationGraph(BoundedModule):
    relaxation_policy = RelaxationPolicy()
    operator_classes = OPERATOR_CLASSES

    from .alpha import init_alpha, drop_unused_alpha, get_alpha, set_alpha

    def __init__(self, model, global_input, bound_opts=None, device='auto',
                 verbose=False, custom_ops=None):
        opts = dict(complete_square_rewrite=False, square_row_to_abs=False,
                    objective_row_alias=False, compare_crown_with_ibp_intermediate=False)
        opts.update(bound_opts or {})
        ops = {'onnx::ScatterElements': ScatterElements, 'aten::index_add': IndexAdd,
               'aten::index_add_': IndexAdd}
        ops.update(custom_ops or {})
        super().__init__(model, global_input, bound_opts=opts, device=device,
                         verbose=verbose, custom_ops=ops)
        if opts.get('fp_enclosure', {}).get('affine_backward', False):
            complex_nodes = {n.from_complex_node for n in self.nodes() if n.from_complex_node}
            if complex_nodes:
                raise ValueError('GEAR certified bounds require explicit operators; native complex '
                                 f'expansions are unsupported: {sorted(complex_nodes)}')
        self.alpha_start_nodes = [self.final_name]

    def bound_class(self, cls):
        return self.operator_classes.get(cls, cls)

    def _validate_bound_options(self, *args, **kwargs):
        # Validate before alpha-CROWN initializes its output-constraint state.
        self.invprop_enabled()
        super()._validate_bound_options(*args, **kwargs)

    def invprop_enabled(self):
        if super().invprop_enabled():
            raise ValueError('GEAR requires apply_output_constraints_to to be empty (INVPROP).')
        return False

    def _clear_and_set_new(self, *args, **kwargs):
        result = super()._clear_and_set_new(*args, **kwargs)
        for node in self.nodes():
            if not hasattr(node, 'perturbation'):
                node._range_gap = None
        return result

    def _convert_nodes(self, model, global_input):
        with index_add_symbolics():
            return super()._convert_nodes(model, global_input)

    @staticmethod
    def root_interval(node):
        if node.lower is not None and node.upper is not None:
            return GapInterval(node.lower, node.upper)
        return GapInterval(node.value, node.value)

    def _optimize_graph(self):
        """Optimize the graph to remove some unnecessary nodes."""
        merge_identical_gather(self)
        merge_common_subexpressions(self)
        merge_identical_act(self)
        convert_sqr(self)
        rewrite_hidden_squares(self)
        from .presolve import rewrite_complete_squares
        rewrite_complete_squares(self)
        pow_variable_exponent_to_exp_log(self)
        merge_common_subexpressions(self)
        div_to_mul(self)
        merge_sec(self)
        minmax_to_relu(self)
        optimize_relu_relation(self)

        if self.bound_opts['optimize_graph']['optimizer'] is not None:
            # Use the custom graph optimizer
            self.bound_opts['optimize_graph']['optimizer'](self)

        for node in list(self.nodes()):
            if (not node.output_name
                    and node.name != self.final_name
                    and node.name not in self.root_names):
                self.delete_node(node)
        share_node_options(self)
