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
"""Process settings owned temporarily by the outermost GEAR entry.

The entry and inherited API configure Torch arithmetic, printing and threads,
and callers extend sys.path. RNG state follows master: runs
seed from general.seed and leave the resulting state. Controller slices alone
own signals/timers and restore them in close(). Local continuation, warning
and GC contexts also restore themselves; this boundary covers other failures.
Worker-only settings in native_lane and lifted_lp are owned by their processes.
"""
import copy
import atexit
import gc
import os
import random
import sys
import warnings

import numpy as np
import torch


_exit_callbacks = []
_attribute_changes = []
_ABSENT = object()
_MODULE_SETTINGS = {
    'gear.relaxation.constrained': {'MAX_CONSTRAINT_ROWS': None, 'FUSED_SWEEP': False},
    'gear.bab.driver': {'_SB_STRONG_CHILD_CAP': None},
    'gear.bab.attack': {'_OOM_RESTART_CAP': None},
    'gear.bounds.first_order_guard': {'_registered': False, 'CALLS': {'cpu_lp': 0, 'forbidden': 0}},
    'gear.bab.crown_engine': {'LP_CALLS': {'dual': 0, 'primal': 0, 'primal_lanes': 0}, '_SITES': set()},
    'gear.bab.state': {'SearchState': {'discarded_threshold_min': None}},
}


def register_exit(callback, *args, **kwargs):
    """Track GEAR registrations so an entry cannot leak report callbacks."""
    _exit_callbacks.append(callback)
    return atexit.register(callback, *args, **kwargs)


def replace_attribute(owner, name, value):
    """Install an optional LP counter/tripwire only for this GEAR entry."""
    _attribute_changes.append((owner, name, vars(owner).get(name, _ABSENT)))
    setattr(owner, name, value)


def snapshot():
    state = dict(
        dtype=torch.get_default_dtype(),
        print_options=copy.copy(vars(torch._tensor_str.PRINT_OPTS)),
        deterministic=torch.are_deterministic_algorithms_enabled(),
        warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
        cudnn={key: getattr(torch.backends.cudnn, key)
               for key in ('benchmark', 'deterministic', 'allow_tf32')},
        matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
        linalg=torch.backends.cuda.preferred_linalg_library(),
        threads=torch.get_num_threads(), grad=torch.is_grad_enabled(),
        cublas=os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
        sys_path=list(sys.path), stdout=sys.stdout, stderr=sys.stderr,
        warning_filters=list(warnings.filters), gc_enabled=gc.isenabled(),
        exit_offset=len(_exit_callbacks), attribute_offset=len(_attribute_changes),
        module_settings={name: {key: copy.deepcopy(getattr(sys.modules.get(name), key, default))
                                for key, default in settings.items()}
                         for name, settings in _MODULE_SETTINGS.items()},
    )
    return state


def restore(state):
    torch.set_default_dtype(state['dtype'])
    torch.set_printoptions(**state['print_options'])
    torch.use_deterministic_algorithms(state['deterministic'], warn_only=state['warn_only'])
    for key, value in state['cudnn'].items():
        setattr(torch.backends.cudnn, key, value)
    torch.backends.cuda.matmul.allow_tf32 = state['matmul_tf32']
    torch.backends.cuda.preferred_linalg_library(state['linalg'])
    if torch.get_num_threads() != state['threads']:
        torch.set_num_threads(state['threads'])
    torch.set_grad_enabled(state['grad'])
    if state['cublas'] is None:
        os.environ.pop('CUBLAS_WORKSPACE_CONFIG', None)
    else:
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = state['cublas']
    for owner, name, value in reversed(_attribute_changes[state['attribute_offset']:]):
        if value is _ABSENT:
            delattr(owner, name)
        else:
            setattr(owner, name, value)
    del _attribute_changes[state['attribute_offset']:]
    for callback in _exit_callbacks[state['exit_offset']:]:
        atexit.unregister(callback)
    del _exit_callbacks[state['exit_offset']:]
    for name, settings in state['module_settings'].items():
        module = sys.modules.get(name)
        if module is not None:
            for key, value in settings.items():
                current = getattr(module, key, None)
                if isinstance(current, dict) and isinstance(value, dict):
                    current.clear()
                    current.update(value)
                else:
                    setattr(module, key, value)
    sys.path[:] = state['sys_path']
    sys.stdout, sys.stderr = state['stdout'], state['stderr']
    warnings.filters[:] = state['warning_filters']
    gc.enable() if state['gc_enabled'] else gc.disable()


def set_runtime_environment(config):
    """Set global runtime knobs (seeds, precision, determinism) from a config dict."""
    general_cfg = config["general"]
    seed = general_cfg["seed"]
    device = general_cfg["device"]

    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.set_printoptions(precision=8)

    if device != "cpu" and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        # Always disable TF32 (precision is too low for verification).
        torch.backends.cuda.matmul.allow_tf32 = False
        if hasattr(torch.backends, "cudnn") and torch.backends.cudnn.is_available():
            torch.backends.cudnn.allow_tf32 = False

    if general_cfg["deterministic"]:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.use_deterministic_algorithms(True)
        if hasattr(torch.backends, "cudnn") and torch.backends.cudnn.is_available():
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.allow_tf32 = False

    if general_cfg["double_fp"]:
        torch.set_default_dtype(torch.float64)
    else:
        torch.set_default_dtype(torch.float32)

    if general_cfg["precompile_jit"]:
        from jit_precompile import precompile_jit_kernels
        precompile_jit_kernels()

    if general_cfg["reset_seed_after_precompile"]:
        # Reset the seed after precompilation to ensure reproducibility.
        torch.manual_seed(seed)
        random.seed(seed)
        np.random.seed(seed)
        if device != "cpu" and torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
