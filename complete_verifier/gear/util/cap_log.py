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
"""One log line per hard-cap trigger: `[cap] <site> <what> limit=<..> got=<..> -> <action>`.

Logging only; a site that fires per batch prints once per (site, what) for the process (= one instance)."""
_SEEN = set()


def cap_log(site, what, limit, got, action):
    key = (site, what)
    if key in _SEEN:
        return
    _SEEN.add(key)
    print(f'[cap] {site} {what} limit={limit} got={got} -> {action}', flush=True)


def reset():
    _SEEN.clear()
