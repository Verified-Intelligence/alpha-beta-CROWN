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
"""Preserve GEAR metadata on plain legacy batch copies."""

def take_batch(data, batch_size, batch_idx, device=None, batch_dim=0):
    """Keep problem metadata after master's BoundedTensor.to copy protocol."""
    import utils
    from auto_LiRPA import BoundedTensor
    result = utils.take_batch(data, batch_size, batch_idx, device, batch_dim)
    if isinstance(data, BoundedTensor):
        for name in ('base_input_linear_constraints', 'base_input_constraints'):
            rows = getattr(data.ptb, name, None)
            setattr(result.ptb, name, None if rows is None else tuple(
                utils._take_batch_Tensor(item, batch_size, batch_idx, device).detach().clone()
                for item in rows))
    return result


def expand_batch(data, batch_size, device=None, batch_dim=0, x_L=None, x_U=None):
    import utils
    from auto_LiRPA import BoundedTensor
    result = utils.expand_batch(data, batch_size, device, batch_dim, x_L, x_U)
    if isinstance(data, BoundedTensor):
        for name in ('base_input_linear_constraints', 'base_input_constraints'):
            rows = getattr(data.ptb, name, None)
            setattr(result.ptb, name, None if rows is None else tuple(
                utils._expand_batch(item, batch_size, device).detach().clone()
                for item in rows))
    return result
