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
"""Cooperative cancellation of optional bounded work; no partial proof escapes."""
from contextlib import contextmanager
from contextvars import ContextVar
import time

_deadline = ContextVar('crown_deadline', default=None)


class BoundDeadline(BaseException):
    """Unwind an unfinished propagation without accepting its intermediate tensors."""


def check_deadline():
    deadline = _deadline.get()
    if deadline is not None and time.monotonic() >= deadline:
        raise BoundDeadline()


@contextmanager
def bound_deadline(wall_deadline, model=None):
    token = _deadline.set(time.monotonic() + max(0., wall_deadline - time.time()))
    handles = []
    try:
        check_deadline()
        if model is not None:
            handles.append(model.register_forward_pre_hook(lambda *args: check_deadline()))
            handles.append(model.register_forward_hook(lambda *args: check_deadline()))
        yield
    finally:
        for handle in handles:
            handle.remove()
        _deadline.reset(token)
