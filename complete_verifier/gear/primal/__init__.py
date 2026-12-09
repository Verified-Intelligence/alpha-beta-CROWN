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
"""Primal search: ALM, IPOPT, falsification, continuation, LP alternation.

Importing any module of this package imports the solvers below, in the order the nlp_solver package imported them:
the first import of a solver then costs nothing inside a wall-clock budget (ALM and IPOPT race at the root).
"""
import gear.util.torch_utils  # noqa: F401
import gear.problem.nlp  # noqa: F401
import gear.primal.alm  # noqa: F401
import gear.util.statistics  # noqa: F401
import gear.primal.falsification  # noqa: F401
import gear.primal.ipopt  # noqa: F401
