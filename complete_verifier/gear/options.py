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
"""Entry-boundary validation of surfaces absent from the retained GEAR tree."""
# Retained options also have live compiler, layout or M1 uses.
# Only their unavailable implementation selections are rejected.
UNAVAILABLE = {
    'crown_engine_absorb': 'crown_absorb',
    'crown_engine_node_dsx': 'node_dsx',
    'crown_engine_obbt_dsx': 'dsx_obbt',
    'crown_engine_tiered': 'work_budget',
    'crown_engine_structure': 'structured_basis',
    'crown_engine_subopt': 'candidate_steps',
    'crown_engine_sparse': 'lockstep_sparse',
}


# These live NLP keys have no registered defaults. Accept them only
# when supplied: adding schema defaults would change omitted-key behavior and
# the effective configuration used by existing callers.
LIVE_UNREGISTERED_KEYS = frozenset(('solver', 'nlp', key) for key in (
    'alm_alpha',
    'alm_beta',
    'alm_eps_final',
    'alm_eta_final',
    'alm_max_rho',
    'bab_primal_dual_abs_tol',
    'bab_primal_dual_rel_tol',
    'bound_engine',
    'crown_engine_absorb',
    'crown_engine_branching',
    'crown_engine_cache_buckets',
    'crown_engine_cap',
    'crown_engine_capture_seconds',
    'crown_engine_dict',
    'crown_engine_fbbt',
    'crown_engine_fused',
    'crown_engine_ibp',
    'crown_engine_k_rebuild',
    'crown_engine_k_update',
    'crown_engine_kadapt',
    'crown_engine_lanes',
    'crown_engine_mem_gb',
    'crown_engine_mixed_squares',
    'crown_engine_node_dsx',
    'crown_engine_node_probe2',
    'crown_engine_node_probe_anytime',
    'crown_engine_node_probe_cost',
    'crown_engine_node_probe_warm',
    'crown_engine_node_pt',
    'crown_engine_node_warm',
    'crown_engine_obbt',
    'crown_engine_obbt_dsx',
    'crown_engine_obbt_full',
    'crown_engine_obbt_nodes',
    'crown_engine_obbt_warm',
    'crown_engine_perturb',
    'crown_engine_plane_schedule',
    'crown_engine_propagate',
    'crown_engine_rounds',
    'crown_engine_rounds_max',
    'crown_engine_scc',
    'crown_engine_search',
    'crown_engine_sparse',
    'crown_engine_squares',
    'crown_engine_stay',
    'crown_engine_strict_precision',
    'crown_engine_structure',
    'crown_engine_subopt',
    'crown_engine_tiered',
    'crown_engine_trig_tangents',
    'crown_engine_upgrade_seconds',
    'crown_engine_wbranch',
    'ipopt_bab_max_fails',
    'ipopt_hessian_approximation',
    'ipopt_linear_solver',
    'm2_omega_portfolio',
    'm2_rcbt',
    'm2_rotate',
    'qtb_tangent_timeout',
))


def merge_yaml_config(config, loaded):
    """Merge only schema keys and explicitly retained unregistered YAML keys."""
    import arguments
    from api import _deep_update
    allowed = {tuple(p) for p in arguments.Config.config_file_hierarchies.values() if p}
    allowed |= LIVE_UNREGISTERED_KEYS
    prefixes = {p[:i] for p in allowed for i in range(len(p))}

    def validate(value, path=()):
        if isinstance(value, dict):
            if path not in prefixes:
                raise ValueError(f'Config key {list(path)} not found!')
            for key, child in value.items():
                validate(child, path+(key,))
        elif path not in allowed:
            raise ValueError(f'Config key {list(path)} not found!')

    validate(loaded)
    _deep_update(config, loaded)


def effective_config(config):
    """Merge caller/CLI overrides over the active registry, like the master API."""
    import copy
    import arguments
    from api import _deep_update
    effective = copy.deepcopy(arguments.Config.all_args)
    _deep_update(effective, config)
    return effective


def validate_config(config):
    """Fail once, before model loading, runtime mutation or verifier setup."""
    from ast import literal_eval
    bound_opts = config.get('model', {}).get('bound_opts') or {}
    if isinstance(bound_opts, str):
        bound_opts = literal_eval(bound_opts)
    if bound_opts.get('optimize_bound_args', {}).get('apply_output_constraints_to'):
        raise ValueError('GEAR does not support INVPROP output constraints.')
    solver = config.get('solver', {})
    if any(solver.get(key, '').lower() == 'beta-crown'
           for key in ('bound_prop_method', 'init_bound_prop_method')):
        raise ValueError('GEAR does not support input-split beta (output beta was dropped)')
    if config.get('bab', {}).get('cut', {}).get('enabled', False):
        raise ValueError('GEAR does not support GCP-CROWN cuts.')
    solving = config.get('solving', {})
    if solving.get('enable_solver_res', False):
        raise ValueError('GEAR requires a checked feasible point for the primal bound.')
    nlp = solver.get('nlp', {})
    if nlp.get('concretize_fused_kernel', False):
        raise ValueError('GEAR does not support the fused constrained sweep for certified bounds.')
    for option, implementation in UNAVAILABLE.items():
        value = nlp.get(option, False)
        selected = (str(value) == 'true' if option in (
            'crown_engine_structure', 'crown_engine_subopt', 'crown_engine_sparse') else bool(value))
        # M1 returns before all legacy solvers, except absorb's configure.
        if nlp.get('crown_engine_m1', False) and option != 'crown_engine_absorb':
            selected = False
        if selected:
            raise ValueError(f'GEAR does not support solver.nlp.{option}: {implementation} is unavailable')
