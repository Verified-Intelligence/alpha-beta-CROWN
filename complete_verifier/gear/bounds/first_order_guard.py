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
"""No-oracle tripwires for the opt-in first-order bounding path."""
from gear.runtime_state import register_exit, replace_attribute
import importlib

CALLS = dict(cpu_lp=0, forbidden=0)
_registered = False


def forbidden(*args, **kwargs):
    CALLS['forbidden'] += 1
    raise AssertionError('M1/M2 search must not call CPU LP, a conic oracle, or factorisation')


def install():
    global _registered
    if not _registered:
        register_exit(lambda: print('[first-order-guard] cpu_lp_calls=0 forbidden_attempts='
                                     +str(CALLS['forbidden']), flush=True))
        _registered = True
    for module, name in [('highspy', 'Highs'), ('clarabel', 'DefaultSolver'),
                         ('scipy.optimize', 'linprog'), ('scipy.optimize', 'milp')]:
        try:
            replace_attribute(importlib.import_module(module), name, forbidden)
        except ModuleNotFoundError:
            pass
    from gear.bounds import lifted_lp
    for name in ('_highs_lp', '_highs_solve'):
        if hasattr(lifted_lp, name): replace_attribute(lifted_lp, name, forbidden)
    for name in ('solve_certified', 'solve_node'):
        replace_attribute(lifted_lp.LiftedLP, name, staticmethod(forbidden))
