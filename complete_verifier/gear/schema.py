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
"""GEAR schema. Importing registers the extension without activating it."""
import arguments
import argparse


def add_options(handler):
    h = ["solver", "nlp"]
    handler.add_argument('--nlp_crown_engine_sigma_main', action='store_true', default=False,
                      help='Select native or sparse main bounds by measured reward rate and memory.',
                      hierarchy=h+['crown_engine_sigma_main'])
    handler.add_argument('--nlp_crown_engine_m1', action='store_true', default=False,
                      help='Cold restarted sparse diagonal-QP node bounds; no CPU LP or simplex.',
                      hierarchy=h+['crown_engine_m1'])
    handler.add_argument('--nlp_crown_engine_m1_steps', type=int, default=1000,
                      help='Fixed PDHG node iteration cap (at most 4000).', hierarchy=h+['crown_engine_m1_steps'])
    handler.add_argument('--nlp_crown_engine_halpern', action='store_true', default=False,
                      help='Use reflected restarted Halpern PDHG for M1 and linear M2 tables.',
                      hierarchy=h+['crown_engine_halpern'])
    handler.add_argument('--nlp_crown_engine_implied_box', action='store_true', default=False,
                      help='Tighten each linear/diagonal QP table box by certified row FBBT.',
                      hierarchy=h+['crown_engine_implied_box'])
    handler.add_argument('--nlp_crown_engine_m1_trial_rental', action='store_true', default=False,
                      help='Ski-rent M1 trials by seconds: after f unpaid trials wait 2^(f-1) x the last trial\'s '
                           'seconds of native time before the next one.',
                      hierarchy=h+['crown_engine_m1_trial_rental'])
    handler.add_argument('--nlp_crown_engine_m2', action='store_true', default=False,
                      help='Persistent shared-table root OBBT, interleaved by measured time.',
                      hierarchy=h+['crown_engine_m2'])
    handler.add_argument('--nlp_crown_engine_m2_rounds', type=int, default=100,
                      help='Legacy Jacobi setting; ignored by asynchronous M2.', hierarchy=h+['crown_engine_m2_rounds'])
    handler.add_argument('--nlp_crown_engine_m2_steps', type=int, default=1000,
                      help='Legacy Jacobi setting; ignored by asynchronous M2.', hierarchy=h+['crown_engine_m2_steps'])
    handler.add_argument('--no_nlp_crown_engine_m2_convergence', action='store_false', default=True,
                      help='Disable support KKT stopping relative to achieved tightening and GEAR gap tolerance.',
                      hierarchy=h+['crown_engine_m2_convergence'])
    handler.add_argument('--no_nlp_crown_engine_m2_stall', action='store_false', default=True,
                      help='Legacy Jacobi setting; asynchronous M2 uses per-lane retirement.',
                      hierarchy=h+['crown_engine_m2_stall'])
    handler.add_argument("--enable_nlp", action='store_true',
                      help='Enable NLP-based falsification at root node for input split.',
                      hierarchy=h + ["enabled"])
    handler.add_argument("--nlp_max_iter", type=int, default=1000,
                      help='Maximum NLP local-solver iterations.',
                      hierarchy=h + ["max_iter"])
    handler.add_argument("--nlp_tol", type=float, default=1e-9,
                      help='NLP solver optimality tolerance.',
                      hierarchy=h + ["tol"])
    handler.add_argument("--nlp_constr_viol_tol", type=float, default=1e-4,
                      help='NLP solver constraint violation tolerance for feasibility.',
                      hierarchy=h + ["constr_viol_tol"])
    handler.add_argument("--nlp_timeout", type=float, default=60.0,
                      help='NLP local-solver timeout (seconds).',
                      hierarchy=h + ["timeout"])
    handler.add_argument("--nlp_verbose", action='store_true',
                      help='Print NLP solver output.',
                      hierarchy=h + ["verbose"])
    handler.add_argument("--nlp_method", type=str, default='ipopt',
                      choices=['ipopt'],
                      help='Root local solver method.',
                      hierarchy=h + ["method"])
    handler.add_argument("--nlp_enable_local_solver", action='store_true',
                      help='Enable the selected root local solver before or alongside ALM.',
                      hierarchy=h + ["enable_local_solver"])
    handler.add_argument("--nlp_enable_alm", action='store_true',
                      help='Enable ALM-PGD solver for comparison with IPOPT.',
                      hierarchy=h + ["enable_alm"])
    handler.add_argument("--nlp_expand_input_constraints_as_outputs", action='store_true',
                      default=False,
                      help='Expose shared input linear constraints as proof-time output rows '
                           'in the new API to match legacy expanded NLP benchmarks.',
                      hierarchy=h + ["expand_input_constraints_as_outputs"])
    handler.add_argument("--nlp_root_local_solver_warmstart", action='store_true', default=True,
                      help='Run the selected root local solver to warm-start ALM (default: on).',
                      hierarchy=h + ["root_local_solver_warmstart"])
    handler.add_argument("--nlp_root_parallel", action='store_true',
                      help='Run the selected root local solver and ALM in parallel at root.',
                      hierarchy=h + ["root_parallel"])
    handler.add_argument("--nlp_root_budget_frac", type=float, default=0.5,
                      help='Cap root NLP/IPOPT wall time at this fraction of the remaining '
                           'global timeout (<=0 disables the cap).',
                      hierarchy=h + ["root_budget_frac"])
    handler.add_argument("--nlp_controller", action='store_true', default=False,
                      help="Publish root candidates and certified LP bounds independently, with receipt accounting.",
                      hierarchy=h + ["controller"])
    handler.add_argument("--nlp_unified_root", action='store_true', default=False,
                      help='Run the root operations under the run deadline alone (no share of the remaining '
                           'time per phase), check the gap rule after each, bound the lifted LP before its '
                           'OBBT and B&B, and stop the root ALM once its last outer iteration did not beat '
                           "IPOPT's verified incumbent.",
                      hierarchy=h + ["unified_root"])
    handler.add_argument("--nlp_root_hybrid_term_bound", action='store_true', default=False,
                      help='Tighten the root objective with per-term IBP/CROWN bounds.',
                      hierarchy=h + ["root_hybrid_term_bound"])
    handler.add_argument("--nlp_root_hybrid_max_terms", type=int, default=64,
                      help='Maximum number of scalar terms in the root hybrid objective bound.',
                      hierarchy=h + ["root_hybrid_max_terms"])
    handler.add_argument("--nlp_pre_incomplete", action='store_true', default=False,
                      help='Run the root primal NLP/ALM search before incomplete bound '
                           'construction. Useful when bound propagation is singular or '
                           'consumes the primal-search budget.',
                      hierarchy=h + ["pre_incomplete"])
    handler.add_argument("--nlp_pre_incomplete_stop_on_verified",
                      action='store_true', default=False,
                      help='In solving mode, stop after pre-incomplete search finds a '
                           'raw-verified primal instead of starting dual proof.',
                      hierarchy=h + ["pre_incomplete_stop_on_verified"])
    handler.add_argument("--nlp_alm_rho0", type=float, default=10,
                      help='Initial penalty parameter for ALM.',
                      hierarchy=h + ["alm_rho0"])
    handler.add_argument("--nlp_alm_kappa", type=float, default=5,
                      help='Penalty increase factor for ALM.',
                      hierarchy=h + ["alm_kappa"])
    handler.add_argument("--nlp_alm_outer_max_iter", type=int, default=20,
                      help='Maximum outer iterations for ALM.',
                      hierarchy=h + ["alm_outer_max_iter"])
    handler.add_argument("--nlp_alm_inner_steps", type=int, default=100,
                      help='Inner PGD steps per ALM outer iteration.',
                      hierarchy=h + ["alm_inner_steps"])
    handler.add_argument("--nlp_alm_inner_lr", type=float, default=1,
                      help='Learning rate for inner PGD optimizer.',
                      hierarchy=h + ["alm_inner_lr"])
    handler.add_argument("--nlp_alm_inner_lr_outer_decay", type=float, default=1.0,
                      help='Per-outer multiplicative decay for ALM inner learning rate.',
                      hierarchy=h + ["alm_inner_lr_outer_decay"])
    handler.add_argument("--nlp_alm_inner_lr_min_factor", type=float, default=1e-6,
                      help='Minimum outer-decay factor applied to ALM inner learning rate.',
                      hierarchy=h + ["alm_inner_lr_min_factor"])
    handler.add_argument("--nlp_alm_obj_patience", type=int, default=5,
                      help='Early stop outer loop if best_obj unchanged for n iters (-1 to disable).',
                      hierarchy=h + ["alm_obj_patience"])
    handler.add_argument("--nlp_alm_obj_improvement_tol", type=float, default=1e-4,
                      help='Absolute tolerance for objective improvement detection in outer loop.',
                      hierarchy=h + ["alm_obj_improvement_tol"])
    handler.add_argument("--nlp_alm_obj_gap_threshold", type=float, default=0.1,
                      help='Min gap between best and 2nd-best domain obj for outer early stop (0=disabled).',
                      hierarchy=h + ["alm_obj_gap_threshold"])
    handler.add_argument("--nlp_alm_first_feas_patience", type=int, default=1,
                      help='Max extra outer iters after ANY domain first becomes feasible '
                           'without global best feasible obj improving (-1 to disable).',
                      hierarchy=h + ["alm_first_feas_patience"])
    handler.add_argument("--nlp_alm_inner_plateau_check", type=int, default=10,
                      help='Check L_val plateau every N inner steps (0=disabled).',
                      hierarchy=h + ["alm_inner_plateau_check"])
    handler.add_argument("--nlp_alm_inner_plateau_rtol", type=float, default=1e-3,
                      help='Relative tolerance for L_val plateau in inner loop.',
                      hierarchy=h + ["alm_inner_plateau_rtol"])
    handler.add_argument("--nlp_alm_inner_plateau_patience", type=int, default=2,
                      help='Consecutive plateau checks before inner early stop.',
                      hierarchy=h + ["alm_inner_plateau_patience"])
    handler.add_argument("--nlp_alm_scale_eps_with_bias", action='store_true', default=True,
                      help='Use the legacy Adam first-step clipping-cap expansion.',
                      hierarchy=h + ["alm_scale_eps_with_bias"])
    handler.add_argument("--nlp_alm_constraint_normalize", action='store_true', default=False,
                      help='Optimize constraints after positive per-row RMS scaling; '
                           'final feasibility remains checked on raw residuals.',
                      hierarchy=h + ["alm_constraint_normalize"])
    handler.add_argument("--nlp_alm_constraint_scale_floor", type=float, default=1.0,
                      help='Minimum positive residual RMS scale used by ALM preconditioning.',
                      hierarchy=h + ["alm_constraint_scale_floor"])
    handler.add_argument("--nlp_alm_constraint_scale_decay", type=float, default=1.0,
                      help='Per-outer decay of ALM row scales toward the scale floor.',
                      hierarchy=h + ["alm_constraint_scale_decay"])
    handler.add_argument("--nlp_alm_update_multipliers_always", action='store_true', default=False,
                      help='Update inequality multipliers every outer iteration instead of '
                           'requiring the whole restart to pass the epsilon gate.',
                      hierarchy=h + ["alm_update_multipliers_always"])
    handler.add_argument("--nlp_alm_output_affine_project_init",
                      action='store_true', default=False,
                      help='Detect affine generated equality pairs from constant opposite '
                           'Jacobians and project root ALM seeds onto their manifold.',
                      hierarchy=h + ["alm_output_affine_project_init"])
    handler.add_argument("--nlp_alm_output_affine_project_fraction", type=float, default=1.0,
                      help='Fraction of root ALM restarts constrained to the detected '
                           'generated affine-equality manifold.',
                      hierarchy=h + ["alm_output_affine_project_fraction"])
    handler.add_argument("--nlp_alm_output_affine_project_sweeps", type=int, default=3,
                      help='Generated affine-equality projection / box-clamp sweeps.',
                      hierarchy=h + ["alm_output_affine_project_sweeps"])
    handler.add_argument("--nlp_alm_output_affine_inner_sweeps", type=int, default=0,
                      help='Hard-manifold projection sweeps after every inner PGD step.',
                      hierarchy=h + ["alm_output_affine_inner_sweeps"])
    handler.add_argument("--nlp_alm_output_affine_detection_tol", type=float, default=1e-9,
                      help='Jacobian constancy and opposite-pair detection tolerance.',
                      hierarchy=h + ["alm_output_affine_detection_tol"])
    handler.add_argument("--nlp_alm_output_affine_pair_slack_tol", type=float, default=1e-4,
                      help='Maximum normalized width for a generated affine '
                           'paired-equality slab.',
                      hierarchy=h + ["alm_output_affine_pair_slack_tol"])
    handler.add_argument("--nlp_alm_raw_polish_steps", type=int, default=0,
                      help='Local trust-region PGD steps minimizing the exact raw max constraint '
                           'violation after global ALM restoration.',
                      hierarchy=h + ["alm_raw_polish_steps"])
    handler.add_argument("--nlp_alm_raw_polish_lr", type=float, default=1e-3,
                      help='Initial raw-minimax trust radius in unit-box coordinates.',
                      hierarchy=h + ["alm_raw_polish_lr"])
    handler.add_argument("--nlp_alm_raw_polish_restarts", type=int, default=8,
                      help='Number of jittered local clones for raw-minimax polish.',
                      hierarchy=h + ["alm_raw_polish_restarts"])
    handler.add_argument("--nlp_alm_raw_polish_max_parallel", type=int, default=65536,
                      help='Maximum total domain-times-clone candidates in raw polish.',
                      hierarchy=h + ["alm_raw_polish_max_parallel"])
    handler.add_argument("--nlp_alm_raw_polish_jitter", type=float, default=1e-3,
                      help='Local clone jitter as a fraction of each box width.',
                      hierarchy=h + ["alm_raw_polish_jitter"])
    handler.add_argument("--nlp_alm_raw_polish_max_viol", type=float, default=10.0,
                      help='Skip raw-minimax polish when archived violation exceeds this.',
                      hierarchy=h + ["alm_raw_polish_max_viol"])
    handler.add_argument("--nlp_alm_endgame_time_frac", type=float, default=0.0,
                      help='Wall-clock share reserved for the raw polish and Gauss-Newton '
                           'restoration endgame. The ALM outer loop stops at '
                           '(1-frac)*timeout so the endgame is never entered expired.',
                      hierarchy=h + ["alm_endgame_time_frac"])
    handler.add_argument("--nlp_alm_endgame_polish_frac", type=float, default=1.0,
                      help='Share of the reserved endgame budget the raw minimax polish may '
                           'consume; the remainder is kept for Gauss-Newton. 1.0 reproduces '
                           'the legacy behaviour where polish can starve GN.',
                      hierarchy=h + ["alm_endgame_polish_frac"])
    handler.add_argument("--nlp_alm_batched_gn_steps", type=int, default=0,
                      help='Batched Gauss-Newton feasibility restoration iterations run '
                           'after the ALM outer loop for every infeasible domain (0=off).',
                      hierarchy=h + ["alm_batched_gn_steps"])
    handler.add_argument("--nlp_alm_batched_gn_seeds", type=int, default=16,
                      help='Seeds per infeasible domain for batched Gauss-Newton restoration.',
                      hierarchy=h + ["alm_batched_gn_seeds"])
    handler.add_argument("--nlp_alm_batched_gn_damping", type=float, default=1e-6,
                      help='Batched GN Levenberg-Marquardt damping, relative to max diag(J^T J).',
                      hierarchy=h + ["alm_batched_gn_damping"])
    handler.add_argument("--nlp_alm_batched_gn_trust_radius", type=float, default=1.0,
                      help='Batched GN maximum unit-box step (infinity norm).',
                      hierarchy=h + ["alm_batched_gn_trust_radius"])
    handler.add_argument("--nlp_alm_batched_gn_max_viol", type=float, default=1e12,
                      help='Batched GN skips seeds with a larger raw violation.',
                      hierarchy=h + ["alm_batched_gn_max_viol"])
    handler.add_argument("--nlp_alm_batched_gn_max_elems", type=int, default=1 << 24,
                      help='Batched GN cap on candidates*rows*vars of the Jacobian.',
                      hierarchy=h + ["alm_batched_gn_max_elems"])
    handler.add_argument("--nlp_alm_init_scaled_fraction", type=float, default=0.0,
                      help='Share of ALM random restarts replaced by multi-scale seeds '
                           'around the projection of the origin onto the box (0=off).',
                      hierarchy=h + ["alm_init_scaled_fraction"])
    handler.add_argument("--nlp_alm_init_scaled_min", type=float, default=1e-3,
                      help='Smallest relative scale of the multi-scale restarts '
                           '(log-uniform in [min, 1]).',
                      hierarchy=h + ["alm_init_scaled_min"])
    handler.add_argument("--nlp_alm_batched_gn_improve", action='store_true', default=False,
                      help='Batched GN also searches objective <= incumbent - margin in every '
                           'domain without such a point (search-only row; raw acceptance).',
                      hierarchy=h + ["alm_batched_gn_improve"])
    handler.add_argument("--nlp_alm_batched_gn_improve_rel", type=float, default=1e-4,
                      help='Relative margin of the batched GN objective level row.',
                      hierarchy=h + ["alm_batched_gn_improve_rel"])
    handler.add_argument("--nlp_alm_batched_gn_max_time", type=float, default=0.0,
                      help='Wall-clock cap (s) of one batched GN restoration call '
                           '(0 = until the ALM deadline).',
                      hierarchy=h + ["alm_batched_gn_max_time"])
    handler.add_argument("--nlp_alm_batched_gn_interior", type=float, default=0.0,
                      help='Batched GN keeps iterates this absolute distance inside the box '
                           '(sqrt-like derivatives are infinite on a bound; 0=off).',
                      hierarchy=h + ["alm_batched_gn_interior"])
    handler.add_argument("--nlp_alm_opt_polish_candidates", type=int, default=0,
                      help='Local optimality phase after ALM: run a batched SQP (damped BFGS, '
                           'l1 merit) from this many distinct final restart points and keep a '
                           'polished point when it is raw-feasible and better. 0 disables.',
                      hierarchy=h + ["alm_opt_polish_candidates"])
    handler.add_argument("--nlp_alm_opt_polish_iters", type=int, default=50,
                      help='SQP iterations of the ALM optimality polish.',
                      hierarchy=h + ["alm_opt_polish_iters"])
    handler.add_argument("--nlp_alm_opt_polish_time", type=float, default=5.0,
                      help='Wall-clock cap in seconds of the ALM optimality polish.',
                      hierarchy=h + ["alm_opt_polish_time"])
    handler.add_argument("--nlp_alm_opt_polish_target_frac", type=float, default=0.9,
                      help='The optimality polish drives constraints to g <= frac * constr_viol_tol.',
                      hierarchy=h + ["alm_opt_polish_target_frac"])
    handler.add_argument("--nlp_alm_opt_polish_near_quantile", type=float, default=0.05,
                      help='Near-feasible candidate pool of the optimality polish: the '
                           'least-violated share of the final restart points.',
                      hierarchy=h + ["alm_opt_polish_near_quantile"])
    handler.add_argument("--nlp_alm_opt_polish_seeds", type=int, default=0,
                      help='The optimality polish also starts from this many restart start points '
                           '(restart 0 is the box midpoint or the warm start).',
                      hierarchy=h + ["alm_opt_polish_seeds"])
    handler.add_argument("--nlp_alm_deduplicate_expanded_input_constraints",
                      action='store_true', default=False,
                      help='When structural input constraints were expanded into model outputs, '
                           'do not append the identical input-side rows again inside ALM.',
                      hierarchy=h + ["alm_deduplicate_expanded_input_constraints"])
    handler.add_argument("--nlp_in_bab", action='store_true',
                      help='Enable ALM-PGD attacks during BaB iterations (not just root).',
                      hierarchy=h + ["in_bab"])
    handler.add_argument("--nlp_bab_interval", type=int, default=5,
                      help='Run ALM-PGD every N BaB iterations.',
                      hierarchy=h + ["bab_interval"])
    handler.add_argument("--nlp_bab_num_restarts", type=int, default=1000,
                      help='Number of restarts for ALM-PGD in BaB (smaller for speed).',
                      hierarchy=h + ["bab_num_restarts"])
    handler.add_argument("--nlp_bab_timeout", type=float, default=10.0,
                      help='Timeout for ALM-PGD in BaB iterations.',
                      hierarchy=h + ["bab_timeout"])
    handler.add_argument("--nlp_bab_feas_tol", type=float, default=1e-4,
                      help='Constraint violation tolerance when accepting ALM-PGD BaB primal candidates.',
                      hierarchy=h + ["bab_feas_tol"])
    handler.add_argument("--nlp_bab_outer_max_iter", type=int, default=20,
                      help='Max outer iterations for ALM-PGD in BaB (smaller for speed).',
                      hierarchy=h + ["bab_outer_max_iter"])
    handler.add_argument("--nlp_bab_inner_steps", type=int, default=50,
                      help='Inner PGD steps per ALM outer iteration in BaB (smaller than root for speed).',
                      hierarchy=h + ["bab_inner_steps"])
    handler.add_argument("--nlp_bab_alm_opt_polish_candidates", type=int, default=-1,
                      help='ALM optimality polish candidates in BaB; negative keeps alm_opt_polish_candidates.',
                      hierarchy=h + ["bab_alm_opt_polish_candidates"])
    handler.add_argument("--nlp_bab_alm_opt_polish_time", type=float, default=-1.0,
                      help='ALM optimality polish time cap (s) in BaB; negative keeps alm_opt_polish_time.',
                      hierarchy=h + ["bab_alm_opt_polish_time"])
    handler.add_argument("--nlp_bab_br_budget", type=int, default=0,
                      help='Shared ALM B*R budget for both root and BaB. Root ALM restarts resolve to floor(budget/domains); BaB chunks domain batches to stay within the same limit. If <= 0, fall back to defaults or root-profile auto-estimation.',
                      hierarchy=h + ["bab_br_budget"])
    handler.add_argument("--nlp_bab_cap_batch_by_br_budget", action='store_true', default=False,
                      help='Chunk ALM domain batches so each call respects the shared BaB B*R budget.',
                      hierarchy=h + ["bab_cap_batch_by_br_budget"])
    handler.add_argument("--nlp_bab_budget_utilization", type=float, default=0.9,
                      help='Target GPU utilization ratio when estimating BaB B*R budget from root profile.',
                      hierarchy=h + ["bab_budget_utilization"])
    handler.add_argument("--nlp_bab_budget_min_scale", type=float, default=1.0,
                      help='Minimum scaling factor from root B*R when estimating BaB budget.',
                      hierarchy=h + ["bab_budget_min_scale"])
    handler.add_argument("--nlp_bab_budget_max_scale", type=float, default=4.0,
                      help='Maximum scaling factor from root B*R when estimating BaB budget.',
                      hierarchy=h + ["bab_budget_max_scale"])
    handler.add_argument("--nlp_bab_skip_outer_width", type=float, default=0.0,
                      help='Skip ALM outer loop (set outer_max_iter=1) when avg max domain '
                           'width < this threshold. 0 = disabled.',
                      hierarchy=h + ["bab_skip_outer_width"])
    handler.add_argument("--nlp_bab_adaptive_interval", action='store_true', default=True,
                      help='Adaptively increase ALM interval when no primal improvement.',
                      hierarchy=h + ["bab_adaptive_interval"])
    handler.add_argument("--nlp_bab_max_interval", type=int, default=20,
                      help='Maximum ALM interval when using adaptive interval.',
                      hierarchy=h + ["bab_max_interval"])
    handler.add_argument("--nlp_bab_interval_patience", type=int, default=3,
                      help='Consecutive no-improvement ALM calls before doubling interval.',
                      hierarchy=h + ["bab_interval_patience"])
    handler.add_argument("--nlp_bab_alm_max_time_share", type=float, default=0.0,
                      help='Cap the in-BaB ALM (with IPOPT-in-BaB) at this fraction of the BaB '
                           'wall time since its last incumbent improvement: a scheduled call is '
                           'skipped while the calls since then used more. 0 disables the cap.',
                      hierarchy=h + ["bab_alm_max_time_share"])
    handler.add_argument("--nlp_bab_alm_stop_after_failures", type=int, default=0,
                      help='Skip scheduled in-BaB ALM calls after this many consecutive calls '
                           'without a better incumbent, unless the relative gap (P - D) / '
                           '(1 + |P|) is below bab_alm_stop_gap; an improvement resets the '
                           'count. 0 disables.',
                      hierarchy=h + ["bab_alm_stop_after_failures"])
    handler.add_argument("--nlp_bab_alm_stop_gap", type=float, default=0.01,
                      help='Relative gap below which bab_alm_stop_after_failures keeps calling.',
                      hierarchy=h + ["bab_alm_stop_gap"])
    handler.add_argument("--nlp_bab_alm_release_cache", action='store_true', default=False,
                      help='Empty the CUDA allocator cache after each in-BaB ALM call, so the '
                           'memory its restarts reserved does not stop AutoBatchSize from '
                           'enlarging the BaB batch.',
                      hierarchy=h + ["bab_alm_release_cache"])
    handler.add_argument("--nlp_ipopt_enabled", action='store_true',
                      help='Enable IPOPT-based falsification at root node for input split.',
                      hierarchy=h + ["ipopt_enabled"])
    handler.add_argument("--nlp_ipopt_max_iter", type=int, default=1000,
                      help='Maximum IPOPT solver iterations.',
                      hierarchy=h + ["ipopt_max_iter"])
    handler.add_argument("--nlp_ipopt_tol", type=float, default=1e-6,
                      help='IPOPT solver optimality tolerance.',
                      hierarchy=h + ["ipopt_tol"])
    handler.add_argument("--nlp_ipopt_constr_viol_tol", type=float, default=1e-4,
                      help='IPOPT solver constraint violation tolerance for feasibility.',
                      hierarchy=h + ["ipopt_constr_viol_tol"])
    handler.add_argument("--nlp_ipopt_timeout", type=float, default=10.0,
                      help='IPOPT solve timeout (seconds).',
                      hierarchy=h + ["ipopt_timeout"])
    handler.add_argument("--nlp_ipopt_verbose", action='store_true',
                      help='Print IPOPT solver output.',
                      hierarchy=h + ["ipopt_verbose"])
    handler.add_argument("--nlp_vector_lr", action='store_true',
                      help="Use vectorized lr during PGD optimization.",
                      hierarchy=h + ["vector_lr"])
    handler.add_argument("--nlp_dual_ascent_enabled", action='store_true', default=False,
                      help='Enable dual ascent to tighten CROWN lower bounds at BnB nodes. '
                           'Requires bounding_method=alpha-crown (needs lA/lbias).',
                      hierarchy=h + ["dual_ascent_enabled"])
    handler.add_argument("--nlp_dual_ascent_steps", type=int, default=20,
                      help='Projected gradient ascent steps for lambda optimization in dual ascent.',
                      hierarchy=h + ["dual_ascent_steps"])
    handler.add_argument("--nlp_dual_ascent_lr", type=float, default=0.05,
                      help='Adam learning rate for dual ascent lambda optimization.',
                      hierarchy=h + ["dual_ascent_lr"])
    handler.add_argument("--nlp_dual_ascent_verbose", action='store_true', default=False,
                      help='Print dual ascent d(lambda) progress per step (debug only).',
                      hierarchy=h + ["dual_ascent_verbose"])
    handler.add_argument("--nlp_dual_lp_pdhg_iters", type=int, default=0,
                      help='PDHG iterations for the LP form of the dual-ascent bound '
                           '(objective plane over the box and the node rows); 0 disables.',
                      hierarchy=h + ["dual_lp_pdhg_iters"])
    handler.add_argument("--nlp_dual_lp_exact_max", type=int, default=0,
                      help='Re-solve this many lowest-bound domains per batch exactly (scipy '
                           'HiGHS) after PDHG, for LPs with at most 2e5 coefficients.',
                      hierarchy=h + ["dual_lp_exact_max"])
    handler.add_argument("--nlp_dual_lp_halpern", action='store_true', default=False,
                      help='Solve the plane LP of each box as a restarted-Halpern lane (stops at KKT '
                           'convergence or the objective threshold; no HiGHS, exact_max ignored).',
                      hierarchy=h + ["dual_lp_halpern"])
    handler.add_argument("--nlp_dual_bound_record_all", action='store_true', default=False,
                      help='Record the dual-ascent/LP objective bound on every domain, not only '
                           'on domains it prunes or nearly certifies.',
                      hierarchy=h + ["dual_bound_record_all"])
    handler.add_argument("--nlp_quadratic_tangent_bound", action='store_true', default=False,
                      help='When the objective is provably quadratic, also bound it by its '
                           'tangent plane at the incumbent (needs dual_lp_pdhg_iters > 0).',
                      hierarchy=h + ["quadratic_tangent_bound"])
    handler.add_argument("--nlp_taylor2_bound", action='store_true', default=False,
                      help='Use interval-Hessian Taylor planes when the objective degree '
                           'proof fails (needs dual_lp_pdhg_iters > 0).',
                      hierarchy=h + ["taylor2_bound"])
    handler.add_argument("--nlp_taylor2_max_vars", type=int, default=40,
                      help='Maximum number of inputs for interval-Hessian Taylor planes.',
                      hierarchy=h + ["taylor2_max_vars"])
    handler.add_argument("--nlp_taylor2_max_domains", type=int, default=1024,
                      help='Evaluate interval Hessians for this many lowest-bound domains '
                           'per batch; other domains keep their existing bounds.',
                      hierarchy=h + ["taylor2_max_domains"])
    handler.add_argument("--nlp_convex_row_cuts", action='store_true', default=False,
                      help='Add global tangent cuts for provably convex quadratic constraint '
                           'rows at the root and on incumbent improvements (up to four rounds).',
                      hierarchy=h + ["convex_row_cuts"])
    handler.add_argument("--nlp_convex_tangent_objective", action='store_true', default=False,
                      help='Use global tangent planes for nonquadratic objectives proved '
                           'convex by composition rules on the root box (needs dual_lp_pdhg_iters > 0).',
                      hierarchy=h + ["convex_tangent_objective"])
    handler.add_argument("--nlp_convex_tangent_rows", action='store_true', default=False,
                      help='Add global tangent cuts for signed constraint rows proved convex '
                           'by composition rules on the root box (up to four incumbent rounds).',
                      hierarchy=h + ["convex_tangent_rows"])
    handler.add_argument("--nlp_qtb_quadratic_dual", action='store_true', default=False,
                      help='Retain positive curvature in the quadratic tangent bound '
                           'and minimize its Lagrangian over the box in closed form.',
                      hierarchy=h + ["qtb_quadratic_dual"])
    handler.add_argument("--nlp_qtb_crown_rewrite", action='store_true', default=False,
                      help='Bound a provably quadratic objective with native CROWN on its Hessian eigenbasis '
                           'rewrite at the QTB anchor, per box, instead of the single QTB tangent plane.',
                      hierarchy=h + ["qtb_crown_rewrite"])
    handler.add_argument("--nlp_qtb_crown_rewrite_max_vars", type=int, default=2000,
                      help='Largest number of free inputs for which the eigenbasis rewrite is built '
                           '(its Hessian and eigendecomposition are dense); above it QTB\'s plane is used.',
                      hierarchy=h + ["qtb_crown_rewrite_max_vars"])
    handler.add_argument("--nlp_qtb_accept_blend", action='store_true', default=False,
                      help='Also offer points on the segment from the QTB relaxed KKT point '
                           'to the incumbent as incumbents (each verified).',
                      hierarchy=h + ["qtb_accept_blend"])
    handler.add_argument("--nlp_structure_report", action='store_true', default=True,
                      help='Build and log the shared structure report of the root problem.',
                      hierarchy=h + ["structure_report"])
    handler.add_argument("--nlp_gp_certificate", action='store_true', default=False,
                      help='Try a structural geometric-program proof and certified log-space '
                           'outer approximation after the root primal solve.',
                      hierarchy=h + ["gp_certificate"])
    handler.add_argument("--nlp_gp_crown", action='store_true', default=False,
                      help='Generate the GP certificate\'s cutting planes with native CROWN on the log-coordinate '
                           'rewrite of its posynomials (exp tangents at the current point).',
                      hierarchy=h + ["gp_crown"])
    handler.add_argument("--nlp_gp_certificate_time", type=float, default=20.0,
                      help='CPU time budget in seconds for the root geometric-program certificate.',
                      hierarchy=h + ["gp_certificate_time"])
    handler.add_argument("--nlp_cert_crown_dual", action='store_true', default=False,
                      help='The GP, exp and structural root certificates take their LP duals from the restarted '
                           'Halpern kernel (no HiGHS/linprog); the GP epigraph column is capped by the cutoff.',
                      hierarchy=h + ["cert_crown_dual"])
    handler.add_argument("--nlp_exp_certificate", action='store_true', default=False,
                      help='Try a structural relative-entropy proof after the substitution '
                           'y = exp(x), with a certified root LP bound.',
                      hierarchy=h + ["exp_certificate"])
    handler.add_argument("--nlp_exp_certificate_time", type=float, default=20.0,
                      help='CPU time budget in seconds for the root exp-substitution certificate.',
                      hierarchy=h + ["exp_certificate_time"])
    handler.add_argument("--nlp_m3_reduce", action='store_true', default=False,
                      help='M3: when every row is an exact affine, one-product or signed-square row and the '
                           'objective is affine, replace bounding and splitting by outward interval '
                           'propagation of both midpoint children (gear/bab/reduce.py).',
                      hierarchy=h + ["m3_reduce"])
    handler.add_argument("--nlp_aux_reference_bounds", action='store_true', default=False,
                      help="Transfer scoped lifted auxiliary bounds to CROWN intermediate nodes.",
                      hierarchy=h + ["aux_reference_bounds"])
    handler.add_argument("--nlp_input_cutoff_cuts", action='store_true', default=False,
                      help="Use scoped sign-safe lifted objective cutoff aggregates in input clipping.",
                      hierarchy=h + ["input_cutoff_cuts"])
    handler.add_argument("--nlp_lp_certificate_transfer", action='store_true', default=False,
                      help="Reevaluate scoped compressed lifted LP certificates on descendants.",
                      hierarchy=h + ["lp_certificate_transfer"])
    handler.add_argument("--nlp_lifted_lp_bound", action='store_true', default=False,
                      help='Also bound the objective of each domain by the lifted McCormick '
                           'LP over the spec rows that are provably quadratic (one variable '
                           'per product, both McCormick planes; gear/bounds/lifted_lp.py).',
                      hierarchy=h + ["lifted_lp_bound"])
    handler.add_argument("--nlp_lifted_lp_convex_objective", action='store_true', default=False,
                      help='In float64, lift structurally proved convex functions of quadratic terms '
                           'in the objective using epigraphs and adaptive tangent cuts.',
                      hierarchy=h + ["lifted_lp_convex_objective"])
    handler.add_argument("--nlp_clear_denominators", action='store_true', default=False,
                      help='Add quadratic lifted LP rows by clearing monomial denominators '
                           'whose variables have strictly positive root lower bounds.',
                      hierarchy=h + ["clear_denominators"])
    handler.add_argument("--nlp_lifted_lp_obbt", action='store_true', default=False,
                      help='Tighten the root box by OBBT over the lifted McCormick LP '
                           '(objective cut off at the incumbent) before the first split.',
                      hierarchy=h + ["lifted_lp_obbt"])
    handler.add_argument("--no_nlp_lifted_lp_node_cutoff", action='store_false', default=True,
                      dest="nlp_lifted_lp_node_cutoff",
                      help='Include the incumbent cutoff row in spatial node LPs and FBBT.',
                      hierarchy=h + ["lifted_lp_node_cutoff"])
    handler.add_argument("--nlp_lifted_lp_node_obbt_gain", action='store_true', default=False,
                      help='Admit node OBBT by measured certified bound gain per paid second '
                           'relative to ordinary node solves.',
                      hierarchy=h + ["lifted_lp_node_obbt_gain"])
    handler.add_argument("--nlp_lifted_lp_rlt", action='store_true', default=False,
                      help='Multiply linear equalities by product variables in the lifted LP, '
                           'with relaxation derived from both tolerance-relaxed source rows.',
                      hierarchy=h + ["lifted_lp_rlt"])
    handler.add_argument("--nlp_lifted_lp_rlt_full_budget", action='store_true', default=False,
                      help='Charge RLT rows, columns and structural nonzeros, including product '
                           'envelopes, to the existing RLT row budget.',
                      hierarchy=h + ["lifted_lp_rlt_full_budget"])
    handler.add_argument("--nlp_lifted_lp_rlt_max_rows", type=int, default=1200,
                      help='RLT rows (two per equality product) allowed, after vertex-cover '
                           'multipliers; more needed means no RLT rows at all. Zero disables RLT.',
                      hierarchy=h + ["lifted_lp_rlt_max_rows"])
    handler.add_argument("--nlp_lifted_lp_rlt_max_columns", type=int, default=7000,
                      help='No RLT rows when the lifted LP would exceed this many columns '
                           '(inputs plus products, including RLT products).',
                      hierarchy=h + ["lifted_lp_rlt_max_columns"])
    handler.add_argument("--nlp_lifted_lp_branching", action='store_true', default=False,
                      help='SB branching takes the variable with the most violated '
                           'McCormick products at the lifted LP point of the domain.',
                      hierarchy=h + ["lifted_lp_branching"])
    handler.add_argument("--nlp_lifted_lp_split_at_point", action='store_true', default=False,
                      help='With lifted_lp_branching, split at the LP point (clamped to the '
                           'middle 80%%) instead of the midpoint (reordered BaB).',
                      hierarchy=h + ["lifted_lp_split_at_point"])
    handler.add_argument("--nlp_lifted_lp_bab_time", type=float, default=0.0,
                      help='Root-stage budget (s) of a B&B over the lifted LP alone, run when '
                           'every constraint row is lifted and the objective is quadratic; '
                           'it certifies the incumbent when it closes the gap. 0 disables.',
                      hierarchy=h + ["lifted_lp_bab_time"])
    handler.add_argument("--nlp_lifted_lp_bab_handoff", action='store_true', default=False,
                      help='When the root lifted-LP B&B does not close, start BaB from its '
                           'open leaves (with their bounds) instead of the root box.',
                      hierarchy=h + ["lifted_lp_bab_handoff"])
    handler.add_argument("--nlp_lifted_lp_leaf_ipopt", action='store_true', default=False,
                      help='When the lifted-LP B&B stays open, start the root local solver '
                           'from the LP points of its three lowest-bound leaves.',
                      hierarchy=h + ["lifted_lp_leaf_ipopt"])
    handler.add_argument("--nlp_lifted_lp_leaf_ipopt_time", type=float, default=5.0,
                      help='Timeout (s) of each such local solve.',
                      hierarchy=h + ["lifted_lp_leaf_ipopt_time"])
    handler.add_argument("--nlp_lifted_lp_bab_workers", type=int, default=1,
                      help='CPU worker processes of the lifted-LP B&B (forked; each expands '
                           'one of the best nodes per step). 1 = serial.',
                      hierarchy=h + ["lifted_lp_bab_workers"])
    handler.add_argument("--nlp_lifted_lp_bab_max_nodes", type=int, default=200000,
                      help='Node cap of the lifted-LP B&B.',
                      hierarchy=h + ["lifted_lp_bab_max_nodes"])
    handler.add_argument("--nlp_lifted_lp_obbt_rounds", type=int, default=5,
                      help='Maximum OBBT rounds over the product variables.',
                      hierarchy=h + ["lifted_lp_obbt_rounds"])
    handler.add_argument("--nlp_lifted_lp_obbt_time", type=float, default=10.0,
                      help='Wall-time budget (s) of the root OBBT.',
                      hierarchy=h + ["lifted_lp_obbt_time"])
    handler.add_argument("--nlp_lifted_lp_exact_max", type=int, default=16,
                      help='Domains per batch whose lifted LP is re-solved exactly (HiGHS).',
                      hierarchy=h + ["lifted_lp_exact_max"])
    handler.add_argument("--nlp_lifted_lp_exact_time", type=float, default=0.5,
                      help='Wall-time cap (s) of the exact lifted-LP re-solves per bounding '
                           'call; the remaining domains keep their PDHG bound.',
                      hierarchy=h + ["lifted_lp_exact_time"])
    handler.add_argument("--nlp_lifted_lp_pdhg_iters", type=int, default=500,
                      help='PDHG iterations of the batched lifted LP (0: HiGHS only).',
                      hierarchy=h + ["lifted_lp_pdhg_iters"])
    handler.add_argument("--nlp_lifted_lp_max_elems", type=int, default=25_000_000,
                      help='Dense coefficients of the batched lifted LP; the lowest-bound '
                           'domains that fit are bounded by PDHG.',
                      hierarchy=h + ["lifted_lp_max_elems"])
    handler.add_argument("--nlp_lifted_lp_max_vars", type=int, default=2000,
                      help='No lifted LP above this many input variables.',
                      hierarchy=h + ["lifted_lp_max_vars"])
    handler.add_argument("--nlp_ipopt_constraint_slack_frac", type=float, default=0.0,
                      help='IPOPT aims at g <= frac * constr_viol_tol instead of g <= 0, '
                           'using the feasibility tolerance the dual cuts already allow.',
                      hierarchy=h + ["ipopt_constraint_slack_frac"])
    handler.add_argument("--nlp_sparse_derivatives", action='store_true', default=False,
                      help='IPOPT callbacks from the exact forms of the structure walk: sparse '
                           'Jacobians, the exact Hessian of the Lagrangian, and rows merged by '
                           'exact direction (an equality is one ranged row).',
                      hierarchy=h + ["sparse_derivatives"])
    handler.add_argument("--nlp_lp_alternation", action='store_true', default=False,
                      help='Root primal on bilinear structure: block alternation of exact LPs '
                           'with an elastic phase 1, joint trust-region LP steps, then the '
                           'sparse exact-Hessian IPOPT; only verified points become incumbents.',
                      hierarchy=h + ["lp_alternation"])
    handler.add_argument("--nlp_root_lp_local_start", action='store_true', default=False,
                      help='Also start the root local solver (IPOPT) from the minimizer of '
                           'the root objective plane over the box and the root rows.',
                      hierarchy=h + ["root_lp_local_start"])
    handler.add_argument("--nlp_root_primal_first_order", action='store_true', default=False,
                      help='Start the root local solver from the first-order (PDHG, on the device) primal of the root '
                           'plane LP instead of a HiGHS solve. Does not touch lp_alternation.',
                      hierarchy=h + ["root_primal_first_order"])
    handler.add_argument("--nlp_concretize_max_constraint_rows", type=int, default=0,
                      help='At most this many binding constraint rows per domain enter the constrained-concretization dual sweep (the most binding ones); a subset only weakens the bound. 0 keeps all.',
                      hierarchy=h + ["concretize_max_constraint_rows"])
    handler.add_argument("--nlp_concretize_fused_kernel", action='store_true', default=False,
                      help='Run the constrained-concretization dual sweep as one fused Triton kernel (CUDA, float64, no gradient); same multipliers and bounds up to rounding.',
                      hierarchy=h + ["concretize_fused_kernel"])
    handler.add_argument("--nlp_alm_root_mu_warmstart", action='store_true', default=False,
                      help='Run dual ascent at the root node and use lambda* as mu_init for '
                           'root ALM. Requires dual_ascent_enabled and alpha-crown / crown lA.',
                      hierarchy=h + ["alm_root_mu_warmstart"])
    handler.add_argument("--no_nlp_dual_to_alm_mu_warmstart",
                      dest='dual_to_alm_mu_warmstart', action='store_false', default=True,
                      help='Disable warm-starting ALM mu from dual-ascent lambda* in BaB.',
                      hierarchy=h + ["dual_to_alm_mu_warmstart"])
    handler.add_argument("--nlp_dual_to_alm_mu_warmstart",
                      dest='dual_to_alm_mu_warmstart', action='store_true',
                      help='Enable warm-starting ALM mu from dual-ascent lambda* in BaB.',
                      hierarchy=h + ["dual_to_alm_mu_warmstart"], private=True)
    handler.add_argument("--nlp_alm_dual_cuts_enabled", action='store_true', default=True,
                      help='Append a small set of useful dual-derived linear cuts as temporary ALM input constraints during BaB.',
                      hierarchy=h + ["alm_dual_cuts_enabled"])
    handler.add_argument("--nlp_alm_dual_cut_topk", type=int, default=10,
                      help='Maximum number of useful dual-derived cuts kept per domain for temporary ALM use. 0 disables cut passing.',
                      hierarchy=h + ["alm_dual_cut_topk"])
    handler.add_argument("--nlp_alm_dual_cut_inactive_tol", type=float, default=1e-6,
                      help='Drop a candidate dual cut when its max slack on the evaluation domain is <= -tol.',
                      hierarchy=h + ["alm_dual_cut_inactive_tol"])
    handler.add_argument("--nlp_alm_dual_cut_eval_domain", type=str, default='complete',
                      choices=['complete', 'base', 'relaxed', 'box'],
                      help='Domain used to judge whether a candidate dual cut is still active: '
                           '"relaxed"/"box" uses only the current box, while '
                           '"complete"/"base" uses the current box intersected with the immutable base input constraints. '
                           'We intentionally do not evaluate against the full domain-constraint tuple because it contains the candidate row itself.',
                      hierarchy=h + ["alm_dual_cut_eval_domain"])
    handler.add_argument("--nlp_alm_dual_cut_score", type=str, default='ub',
                      choices=['ub', 'lambda_ub'],
                      help='Ranking heuristic for useful dual cuts before top-k selection.',
                      hierarchy=h + ["alm_dual_cut_score"])
    handler.add_argument("--nlp_alm_dual_cut_lambda_floor", type=float, default=0.0,
                      help='Lower clamp for lambda weights when --nlp_alm_dual_cut_score=lambda_ub.',
                      hierarchy=h + ["alm_dual_cut_lambda_floor"])
    handler.add_argument("--nlp_dual_ascent_lam_warmstart", action='store_true',
                      help='Warm-start dual ascent lambda from ALM mu, and vice versa.',
                      hierarchy=h + ["dual_ascent_lam_warmstart"])
    h = ["solver", "crown"]
    handler.add_argument('--crown_spec_batch_size', type=int, default=int(1e9),
                      help='Maximum number of final specification rows per CROWN compute_bounds call. '
                           'Default 1e9 = no batching (zero regression); set a small value (e.g. via '
                           'solver.crown.spec_batch_size in YAML) only for instances whose initial CROWN '
                           'OOMs on a huge number of specs (e.g. allen_cahn_g1 with 15367 specs).',
                      hierarchy=h + ["spec_batch_size"])
    h = ["solver", "multi_facet"]
    handler.add_argument('--multi_facet_enabled', action='store_true', dest='multi_facet_enabled',
                      help='Enable multi-facet relaxation cuts: use the convex-hull facets that a '
                           'single CROWN plane discards (see auto_LiRPA/multi_facet.py). Default off '
                           '(byte-identical default path, zero regression).',
                      hierarchy=h + ["enabled"])
    h = ["solver", "alpha-crown"]
    handler.add_argument('--input_split_objective_iteration', type=int, default=0,
                      help='Solving mode, input split: after the CROWN pass, re-bound only the objective '
                           'row with this many alpha-CROWN iterations (intermediate bounds fixed). 0 disables it.',
                      hierarchy=h + ['input_split_objective_iteration'])
    h = ["bab"]
    handler.add_argument("--lazy_sort_domains", action="store_true", default=False,
                      help='Input BaB: a scheduled domain sort only records the sort; pick_out_batch '
                           'then selects and orders just the rows it pops. The same domains are '
                           'popped as after a full sort (up to ties), without permuting every storage.',
                      hierarchy=h + ["lazy_sort_domains"])
    handler.add_argument("--domain_storage_gpu_mb", type=int, default=0,
                      help='Input BaB: keep the per-domain storages (bounds, boxes, cut rows) on the '
                           'GPU while they take less than this many MB, instead of host memory; past '
                           'it they move to the host for good. 0 keeps them on the host.',
                      hierarchy=h + ["domain_storage_gpu_mb"])
    h = ["bab", "branching", "input_split"]
    handler.add_argument("--use_relaxation_warmstart", action='store_true',
                      help='Use CROWN relaxation minimizer x* to warm-start PGD attack. '
                           'Extracts the minimizer of the linear relaxation and uses it as initial point.',
                      hierarchy=h + ["use_relaxation_warmstart"])
    handler.add_argument("--sb_min_width_ratio", default=0.0, type=float,
                      help='For sb branching, split the widest input (relative to the root box) instead of the chosen one when the chosen one is narrower than this fraction of it; |a_i| w_i / 2 never selects an input whose coefficient is 0, and spatial BaB needs every width to shrink. 0 disables.',
                      hierarchy=h + ["sb_min_width_ratio"])
    handler.add_argument("--angle_first_ratio", default=0.0, type=float,
                      help='For sb branching, split the widest variable of a circle equality x_i^2 + x_j^2 = const (cos/sin of a rotation in rigid-body models) while its width exceeds this fraction of its root width; the relaxation of a circle is informative only on angle sectors. Overrides the lifted violation choice and the width guard. 0 disables.',
                      hierarchy=h + ["angle_first_ratio"])
    handler.add_argument("--sb_strong_candidates", default=0, type=int,
                      help='Objective-aware strong branching (gear/bab/strong_branching.py): bound both midpoint children of the top-k sb candidates of every domain and split the one with the best product of objective-bound gains. -1 = every input, 0 disables.',
                      hierarchy=h + ["sb_strong_candidates"])
    handler.add_argument("--sb_strong_max_domains", default=-1, type=int,
                      help='Strong-branch only this many domains of each batch with the lowest objective bound; the rest keep the sb choice (-1 = all).',
                      hierarchy=h + ["sb_strong_max_domains"])
    handler.add_argument("--sb_strong_max_children", default=65536, type=int,
                      help='Candidate children bounded per strong-branching call (chunk size).',
                      hierarchy=h + ["sb_strong_max_children"])
    handler.add_argument("--sb_strong_candidates_unconstrained", default=0, type=int,
                      help='Like sb_strong_candidates, for problems whose spec is the objective row alone (no constraint rows, no input linear constraints); it replaces sb_strong_candidates there.',
                      hierarchy=h + ["sb_strong_candidates_unconstrained"])
    handler.add_argument("--sb_strong_max_inputs_unconstrained", default=0, type=int,
                      help='No strong branching on objective-only problems with more inputs than this (0 = no limit).',
                      hierarchy=h + ["sb_strong_max_inputs_unconstrained"])
    handler.add_argument("--sb_strong_domain_frac", default=1.0, type=float,
                      help='Strong-branch only this fraction of each batch (the domains with the lowest objective bound); the rest keep the sb choice.',
                      hierarchy=h + ["sb_strong_domain_frac"])
    handler.add_argument("--sb_strong_domain_frac_unconstrained", default=1.0, type=float,
                      help='Like sb_strong_domain_frac, for problems whose spec is the objective row alone.',
                      hierarchy=h + ["sb_strong_domain_frac_unconstrained"])
    handler.add_argument("--sb_strong_min_domains", default=0, type=int,
                      help='Strong-branch at least this many domains of a batch (when it has that many), whatever the fraction.',
                      hierarchy=h + ["sb_strong_min_domains"])
    handler.add_argument('--input_split_sort_heuristic', type=str,
                      default='lb_rhs', choices=['lb_rhs', 'lb_only'],
                      help='The heuristic type for sorting domains in input bab. lb_rhs means (lb-rhs).',
                      hierarchy=h + ["sort_heuristic"])
    h = ["attack", "input_split_check_adv"]
    handler.add_argument('--input_split_check_adv_auto_enlarge_batch_size',
                      choices=["auto", "true", "false"], default='auto',
                      help='Control automatic increase of PGD attack batch size during input split; "auto" follows solver.auto_enlarge_batch_size.',
                      hierarchy=h + ["auto_enlarge_batch_size"])
    h = ["debug"]
    handler.add_argument("--sanity_check_delta", type=float, default=1e-3,
                      help="Slack added on top of the PGD attack margin when --sanity_check "
                           "builds the rhs offset. Was hard-coded to 1e-3.",
                      hierarchy=h + ['sanity_check_delta'], private=True)
    handler.add_argument("--lp_sanity_check", action='store_true',
                      help="Using linear programming as the solver to check the feasibility of the method,",
                      hierarchy=h + ['lp_sanity_check'], private=True)
    h = ["solving"]
    handler.add_argument('--enable_attack_counter', action="store_true",
                      help='Whether to enable attack_counter or not in domain.',
                      hierarchy=h+ ['enable_attack_counter'])
    handler.add_argument('--enable_solution_point', action="store_true", default=False,
                      help='Whether to apply location of the solver_res.',
                      hierarchy=h+["enable_solution_point"])
    handler.add_argument('--solution_point', type=str, default="",
                      help='The location of the solution point.',
                      hierarchy=h+ ['solution_point'])
    handler.add_argument('--is_maximization', action='store_true', default=False,
                      help='Whether the optimization problem is a maximization problem. When True, primal and dual solutions are negated for display.',
                      hierarchy=h + ['is_maximization'])

    h = ["solver", "nlp"]
    for kind, what in (("diameter", "ordered polar polygon area with a complete diameter graph"),
                       ("assignment", "almost-binary cardinality assignment with squared-affine group costs"),
                       ("eigenblock", "normalized symmetric eigenpair rows")):
        handler.add_argument(f"--nlp_struct_cert_{kind}", action='store_true', default=False,
                          help=f'Root structure certificate ({what}): a certified objective floor on every '
                               'box and a constructive point verified on the original model '
                               '(nlp_solver/structure/certificates.py).',
                          hierarchy=h + [f"struct_cert_{kind}"])

    handler.add_argument('--nlp_enable_ipopt_in_bab', action=argparse.BooleanOptionalAction,
                         default=False, help='Enable the optional IPOPT primal search inside BaB.',
                         hierarchy=['solver', 'nlp', 'enable_ipopt_in_bab'])
    handler.add_argument('--nlp_ipopt_bab_topk', type=int, default=2,
                         help='Maximum number of domains for each IPOPT search inside BaB.',
                         hierarchy=['solver', 'nlp', 'ipopt_bab_topk'])
    handler.add_argument('--nlp_ipopt_bab_timeout', type=float, default=3.0,
                         help='Time limit in seconds for each IPOPT search inside BaB.',
                         hierarchy=['solver', 'nlp', 'ipopt_bab_timeout'])

    # Root-only overrides are optional: None inherits the general ALM option.
    # Register the supported root aliases without adding defaults for other
    # live keys, preserving the effective configuration when they are absent.
    for name in (
            'inner_lr', 'inner_lr_outer_decay', 'scale_eps_with_bias', 'rho0', 'kappa',
            'update_multipliers_always', 'deduplicate_expanded_input_constraints',
            'constraint_normalize', 'constraint_scale_floor', 'constraint_scale_decay',
            'first_feas_patience', 'output_affine_project_init', 'output_affine_project_fraction',
            'output_affine_project_sweeps', 'output_affine_inner_sweeps', 'raw_polish_steps',
            'raw_polish_lr', 'raw_polish_restarts', 'raw_polish_jitter', 'raw_polish_max_viol',
            'batched_gn_steps', 'batched_gn_seeds', 'batched_gn_interior', 'batched_gn_max_elems',
            'endgame_time_frac', 'batched_gn_max_time', 'init_scaled_fraction'):
        source = handler.defaults_parser._option_string_actions[f'--nlp_alm_{name}']
        kwargs = ({'action': argparse.BooleanOptionalAction}
                  if isinstance(source.default, bool) else {'type': source.type})
        handler.add_argument(f'--nlp_root_alm_{name}', default=None, **kwargs,
                             help=f'Override ALM {name} at the root only; unset inherits the general ALM option.',
                             hierarchy=['solver', 'nlp', f'root_alm_{name}'])


def bounded_module(*args, **kwargs):
    from gear.relaxation.graph import RelaxationGraph
    return RelaxationGraph(*args, **kwargs)


def solving_rows(*args, **kwargs):
    from gear.entry import solving_rows as target
    return target(*args, **kwargs)


def root_bounds(*args, **kwargs):
    from gear.entry import root_bounds as target
    return target(*args, **kwargs)


def constraint_tolerance(rhs):
    from gear.entry import constraint_tolerance as target
    return target(rhs)


def input_bab(*args, **kwargs):
    from gear.bab.driver import input_bab_parallel
    return input_bab_parallel(*args, **kwargs)


def enabled(config):
    return config['solver']['nlp']['enabled']


def register(config):
    """Install this extension once on the actual configuration being used."""
    if 'gear' not in config._extensions:
        config.register_extension('gear', add_options, {
            'bounded_module': bounded_module,
            'solving_rows': solving_rows,
            'root_bounds': root_bounds,
            'constraint_tolerance': constraint_tolerance,
            'input_bab': input_bab,
        }, enabled)


register(arguments.Config)
