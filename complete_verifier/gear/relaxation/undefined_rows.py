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
"""Undefined relaxation descriptors and vacuous-row substitution rules."""
import torch
from auto_LiRPA.operators.base import Bound, OperatorCapabilityError
from .range_gap import defer_check

class UndefinedRelaxation:
    """Elements of one input interval on which an operator has no affine relaxation.

    Attached as `.undefined` to the OperatorDomainError / OperatorCapabilityError an
    operator raises from its backward bound method (a pole inside the interval, an
    infinite endpoint). With the bound option `undefined_relaxation_rows`,
    backward_general then does not abort: the bound rows whose coefficients select
    an undefined side become -inf (+inf for upper bounds) and the operator is run
    again on the replacement interval.

    no_lower / no_upper: bool masks (input shape) of the elements whose lower /
        upper relaxation does not exist.
    lower / upper: replacement endpoints (input shape) used for the masked
        elements. A side that is NOT marked undefined must stay valid on the
        original interval when built on the replacement (for a convex function
        any tangent is); an undefined side may be anything finite, since every
        row that uses it is discarded.
    """

    __slots__ = ('input_index', 'no_lower', 'no_upper', 'lower', 'upper')

    # Replacement interval for elements whose both sides are undefined: finite and
    # inside the real domain of every restricted operator (log, sqrt, reciprocal,
    # tan, asin/acos, non-integer and negative powers).
    DUMMY = (0.25, 0.5)

    def __init__(self, no_lower, no_upper, lower=None, upper=None, input_index=0):
        self.input_index = input_index
        self.no_lower = no_lower
        self.no_upper = no_upper
        if lower is None:
            lower = torch.full_like(no_lower, self.DUMMY[0], dtype=torch.float64)
        if upper is None:
            upper = torch.full_like(no_lower, self.DUMMY[1], dtype=torch.float64)
        self.lower = lower
        self.upper = upper

    @property
    def mask(self):
        return self.no_lower | self.no_upper

    def substitute(self, lower, upper):
        """The input interval with the masked elements replaced."""
        mask = self.mask
        return (torch.where(mask, self.lower.to(lower), lower),
                torch.where(mask, self.upper.to(upper), upper))


def descriptor(info):
    if isinstance(info, UndefinedRelaxation):
        return info
    return UndefinedRelaxation(info.no_lower, info.no_upper, input_index=info.input_index)


def finite_bounds(self, lower, upper, *, operator, input_index=0,
                  convex_tangent_lower=False):
    if defer_check(~(torch.isfinite(lower) & torch.isfinite(upper) | (lower > upper))):
        return
    try:
        Bound.require_finite_relaxation_bounds(self, lower, upper, operator=operator,
                                             input_index=input_index)
    except OperatorCapabilityError as error:
        # Native callers label the operand before GEAR adapts the descriptor.
        info = getattr(error, 'undefined', None)
        if not convex_tangent_lower or info is None:
            raise
        zero = torch.zeros_like(lower)
        lower_fin = torch.where(torch.isfinite(lower), lower, zero)
        upper_fin = torch.where(torch.isfinite(upper), upper, zero)
        error.undefined = UndefinedRelaxation(
            torch.zeros_like(info.no_lower), info.no_upper,
            lower=torch.where(torch.isfinite(lower), lower, torch.minimum(upper_fin, zero)-1),
            upper=torch.where(torch.isfinite(upper), upper, torch.maximum(lower_fin, zero)+1),
            input_index=info.input_index)
        raise
