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
"""Scoped ONNX lowering for GEAR's index_add operator."""
from contextlib import contextmanager
# GEAR follows the project's pinned PyTorch 2.11 exporter.
from torch.onnx._internal.torchscript_exporter import registration
from torch.onnx import register_custom_op_symbolic

def index_add_aten_fallback_symbolic(g, self, dim, index, source, alpha=None):
    attrs = {
        "operator_s": "index_add",
        "overload_name_s": ""
    }

    if alpha is not None:
        return g.op("aten::ATen", self, dim, index, source, alpha, **attrs)

    return g.op("aten::ATen", self, dim, index, source, **attrs)


@contextmanager
def index_add_symbolics():
    registry = registration.registry
    names = ('aten::index_add', 'aten::index_add_')
    previous = {}
    for name in names:
        group = registry.get_function_group(name)
        previous[name] = None if group is None else group._functions._overrides.copy()
        register_custom_op_symbolic(name, index_add_aten_fallback_symbolic, 17)
    try:
        yield
    finally:
        for name in names:
            group = registry.get_function_group(name)
            group._functions._overrides.clear()
            if previous[name] is not None:
                group._functions._overrides.update(previous[name])
            group._functions._merged = {**group._functions._base, **group._functions._overrides}
