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
"""Shared utilities for primal-dual solving mode."""

import torch
from torch import Tensor


def is_primal_dual_converged(
    primal_solution: Tensor,
    dual_solution: Tensor,
    abs_tol: float = 1e-5,
    rel_tol: float = 0.0,
) -> bool:
    """Return whether a minimization primal/dual gap is certified closed.

    Both values must use the verifier's internal minimization convention.
    A dual above the primal by more than ``abs_tol`` is inconsistent and is
    never accepted. Relative tolerance uses
    ``max(1, abs(primal), abs(dual))`` as its scale.
    """
    primal = torch.as_tensor(primal_solution).reshape(-1)
    dual = torch.as_tensor(
        dual_solution, device=primal.device, dtype=primal.dtype
    ).reshape(-1)
    if primal.numel() != 1 or dual.numel() != 1:
        raise ValueError("primal and dual solutions must both be scalar")
    primal, dual = primal[0], dual[0]

    if not (torch.isfinite(primal) and torch.isfinite(dual)):
        return False

    gap = float((primal - dual).item())
    if gap < -abs_tol:
        return False
    if gap <= abs_tol:
        return True

    scale = max(1.0, abs(float(primal.item())), abs(float(dual.item())))
    return gap / scale <= rel_tol
