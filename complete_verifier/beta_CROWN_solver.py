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
import multiprocessing
import os
import ast
import copy
from collections import defaultdict

import torch
import arguments
import warnings

from auto_LiRPA import BoundedModule, BoundedTensor
from auto_LiRPA.bound_ops import BoundRelu, BoundInput
from auto_LiRPA.sdp.activation import has_split_basis
from auto_LiRPA.utils import (
        stop_criterion_placeholder, stop_criterion_all,
        stop_criterion_batch_any, stop_criterion_general,
        reduction_str2func, transfer)

from attack import attack
from input_split.input_split_on_relu_domains import input_branching_decisions
from utils import (
    Timer,
    take_batch,
    expand_batch,
    transfer_obj,
    assert_allowed_caller,
)
from load_model import Customized
from state import (
    AlphaValueData,
    AlphaFullInfoData,
    BetaFullData,
    NumsEffectiveBetasPerDomain,
    BatchedlA,
    IntermBoundsFactory,
)
from state.alpha import SDP_DOMAIN_PREFIX
from state.alpha import resolve_alpha_storage_dtype
from prune import PruneAfterCROWN
from beta_CROWN_solver_utils import build_history_and_set_bounds_static
from heuristics.branching_heuristics import reads_saved_A
from heuristics.nonlinear import precompute_A
from domain_clipper import DomainClipper
from cuts.cplex_cut_recorder import CplexCutRecorder
from state import WorkingIntermBoundsInfo


def _validate_sdp_root_norm(norm):
    """SDP-CROWN needs an L1, L2 or Linf (box) root perturbation."""
    if norm not in (1, 2, float("inf")):
        raise NotImplementedError(
            "SDP-CROWN supports L1, L2, and Linf/elementwise-box root "
            f"perturbations; got norm {norm!r}.")


def _retain_initial_crown_lower_bound(optimized_ret, crown_lb):
    """Elementwise best of the SDP-CROWN lower bound and the warm-up alpha-CROWN bound `crown_lb`.

    `keep_best` cannot recover `crown_lb`: it was computed before the optimizer loop.
    """
    optimized_lb = optimized_ret[0]
    if optimized_lb is None:
        return optimized_ret
    if optimized_lb.shape != crown_lb.shape:
        raise ValueError(
            'SDP-CROWN and warm-up alpha-CROWN lower bounds have different '
            f'shapes: {tuple(optimized_lb.shape)} versus '
            f'{tuple(crown_lb.shape)}.')
    if optimized_lb.dtype != crown_lb.dtype:
        # Never silently round a certified lower bound to a less precise type.
        raise ValueError(
            'SDP-CROWN and warm-up alpha-CROWN lower bounds have different '
            f'dtypes: {optimized_lb.dtype} versus {crown_lb.dtype}.')
    crown_lb = crown_lb.to(device=optimized_lb.device)
    finite_optimized = torch.isfinite(optimized_lb)
    finite_crown = torch.isfinite(crown_lb)
    # The larger bound if both are finite, else the finite one (torch.fmax would keep a +inf).
    retained_lb = torch.where(
        finite_crown,
        torch.where(
            finite_optimized,
            torch.maximum(optimized_lb, crown_lb),
            crown_lb,
        ),
        optimized_lb,
    )
    return (retained_lb,) + tuple(optimized_ret[1:])


def _activation_sdp_bound_opts(crown_args, nonlinear_branching):
    """The `sdp_*` options of `optimize_bound_args` for the root call (`solver.sdp-crown`).

    The root call reserves spare constraint slots for the branch-and-bound children. Intermediate
    multipliers are dropped unless nonlinear branching reads the A matrices they give.
    """
    constraint_args = crown_args['constraints']
    ellipsoid_args = crown_args['ellipsoids']
    iteration_args = crown_args['iterations']
    return {
        'sdp_mode': crown_args['mode'],
        'sdp_affine_image_layers': crown_args['affine_image_layers'],
        'sdp_affine_image_intermediate': crown_args['affine_image_intermediate'],
        'sdp_adam_g_form': crown_args['g_form'],
        'sdp_adam_relu_upper_line': crown_args['relu_upper_line'],
        'sdp_ellipsoid_kind': ellipsoid_args['kind'],
        'sdp_ellipsoid_count': ellipsoid_args['count'],
        'sdp_optimizer': crown_args['optimizer'],
        'sdp_perron_iterations': crown_args['perron_iterations'],
        # The learned scale l applies to the affine-image form with Adam and no Perron iterations.
        'sdp_learn_scale': (crown_args['learn_scale'] and crown_args['mode'] == 'affine-image'
                            and crown_args['optimizer'] == 'adam'
                            and not crown_args['perron_iterations']),
        'sdp_adam_row_smoothing': crown_args['row_smoothing'],
        'sdp_sectors': constraint_args['sectors'],
        'sdp_quadratic_bounds': constraint_args['quadratic_bounds'],
        'sdp_linear_bounds': constraint_args['linear_bounds'],
        'sdp_iterations': iteration_args['final'],
        'sdp_intermediate_iterations': iteration_args['intermediate'],
        'sdp_intermediate_batch_size': crown_args['intermediate_batch_size'],
        'sdp_alpha_rounds': crown_args['alpha_rounds'],
        'sdp_continue': False,
        'sdp_reserve_slots': True,
        'sdp_refresh_slots': False,
        'sdp_drop_intermediate_states': not nonlinear_branching,
    }


class LiRPANet:
    def __init__(self, model_ori, in_size, c=None, device=None):
        """
        convert pytorch model to auto_LiRPA module
        """
        general_args = arguments.Config['general']
        solver_args = arguments.Config['solver']
        model_args = arguments.Config['model']
        bab_args = arguments.Config['bab']
        # c is not None only when LiRPANet is initialized from construct_mip_with_model()
        self.c = c
        self.model_ori = model_ori
        self.input_shape = in_size
        self.device = device or general_args['device']
        model_ori_state_dict = copy.deepcopy(model_ori.state_dict())
        bound_opts = {
            'deterministic': general_args['deterministic'],
            'conv_mode': general_args['conv_mode'],
            'sparse_features_alpha': general_args['sparse_alpha'],
            'sparse_spec_alpha': general_args['sparse_alpha'],
            'sparse_intermediate_bounds': general_args['sparse_interm'],
            'batched_crown_max_vram_ratio': solver_args['batched_crown_auto_enlarge_max_vram_ratio'],
            'crown_batch_size': solver_args['crown']['batch_size'],
            'max_crown_size': solver_args['crown']['max_crown_size'],
            'forward_refinement': solver_args['forward']['refine'],
            'forward_max_dim': solver_args['forward']['max_dim'],
            'use_full_conv_alpha': solver_args['alpha-crown']['full_conv_alpha'],
            'disable_optimization': solver_args['alpha-crown']['disable_optimization'],
            'fixed_reducemax_index': True,
            'matmul': {'share_alphas': solver_args['alpha-crown']['matmul_share_alphas']},
            'tanh': {'loose_threshold': bab_args['branching']['nonlinear_split']['loose_tanh_threshold']},
            'same_slope': solver_args['crown']['same_slope'],
            'buffers': {'has_batchdim': general_args['buffer_has_batchdim']},
            'optimize_bound_args': {
                'apply_output_constraints_to': solver_args['invprop']['apply_output_constraints_to'],
                'tighten_input_bounds': solver_args['invprop']['tighten_input_bounds'],
                'best_of_oc_and_no_oc': solver_args['invprop']['best_of_oc_and_no_oc'],
                'directly_optimize': solver_args['invprop']['directly_optimize'],
                'oc_lr': solver_args['invprop']['oc_lr'],
                'share_gammas': solver_args['invprop']['share_gammas'],
            },
            "optimize_graph": {
                "optimizer": eval(model_args['optimize_graph']) if model_args['optimize_graph'] else None,
            },
            "compare_crown_with_ibp": solver_args['crown']['compare_crown_with_ibp'],
            "forward_before_compute_bounds": solver_args['forward_before_compute_bounds'],
        }
        # Update with user-provided bound_opts if specified
        user_bound_opts_str = model_args['bound_opts']
        if user_bound_opts_str:
            try:
                user_bound_opts = ast.literal_eval(user_bound_opts_str)
            except Exception as e:
                raise ValueError(
                    f"Invalid --bound_opts argument: must be a valid Python dictionary literal.\n"
                    f"Error: {e}"
                )
            # Recursively update nested dictionaries
            def update_nested_dict(base, updates):
                for key, value in updates.items():
                    if isinstance(value, dict) and key in base and isinstance(base[key], dict):
                        update_nested_dict(base[key], value)
                    else:
                        base[key] = value
            update_nested_dict(bound_opts, user_bound_opts)
        module = arguments.Config.hook('bounded_module') or BoundedModule
        self.net = module(
            model_ori, torch.zeros(in_size, device=self.device),
            bound_opts=bound_opts,
            device=self.device
        )
        eval(general_args['graph_optimizer'])(self.net)
        self.root = self.net[self.net.root_names[0]]

        self.net.eval()
        self.return_A = False
        self.needed_A_dict = None
        self.cutter = None # class for generating and optimizing cuts
        self.biccos = None # class for BICCOS
        self.timer = Timer()
        self.recorder: CplexCutRecorder | None = None

        # for fetching cplex in parallel
        self.mip_building_proc: None | multiprocessing.Process = None
        self.processes: None | dict = None
        self.get_cuts_watch_dog_proc: None | multiprocessing.Process = None
        self.pool = self.pool_result = self.pool_termination_flag = None # For multi-process.

        # for recording whether we need to return intermediate bounds
        # after initial intermediate bounds fetching, this switch will be
        # aligned with arg.bab.interm_transfer
        self.interm_transfer = True

        self.domain_clipper = None # class for domains clipper

        self.final_name = self.net.final_name
        self.alpha_start_nodes = [self.final_name] + list(filter(
            lambda x: len(x.strip()) > 0,
            bab_args['optimized_interm'].split(',')))

        # If input split is enabled, we do not split nodes, self.nonlinear_split is False
        self.nonlinear_split = (
            not bab_args['branching']['input_split']['enable']
            and bab_args['branching']['method'] == 'nonlinear'
        )

        if arguments.Config['model']['with_jacobian']:
            print('Not checking the conversion correctness for this model with JacobianOP')
        else:
            # check conversion correctness
            dummy = torch.randn(in_size, device=self.device)
            try:
                assert torch.allclose(model_ori(dummy), self.net(dummy), atol=1e-7, rtol=5e-4)
            except AssertionError:
                print('torch allclose failed: norm '
                    f'{torch.norm(model_ori(dummy) - self.net(dummy))}')
        model_ori.load_state_dict(model_ori_state_dict, strict=False)

        self.unstable_mask = {}
        self.domain_interm_factory: IntermBoundsFactory | None = None

        self.tot_ambi_nodes = 0  # total number of ambiguous nodes, predefined here.
        # get_split_nodes enables depth exhaustion for ReLU-only bound graphs.
        self.split_depth_is_finite = False
        self.solver_model_initialized = False

    @property
    def split_nodes(self):
        return self.net.split_nodes

    def get_split_node_dtype_map(self):
        """Return the computation dtype owned by each split node."""
        return {
            node.name: self.net.get_output_dtype(node)
            for node in self.net.split_nodes
        }

    @torch.no_grad()
    def get_primal_upper_bound(self, A):
        assert self.x.ptb.norm == torch.inf, (
            'We only support to get primals for Linf norm perturbation so far')
        input_A_lower = A[self.net.output_name[0]][self.net.input_name[0]]['lA']
        batch = input_A_lower.shape[0]

        x_lb, x_ub = self.x.ptb.x_L, self.x.ptb.x_U
        input_primal = x_lb.clone().detach()
        input_primal[input_A_lower.squeeze(1) < 0] = x_ub[input_A_lower.squeeze(1) < 0]

        assert self.c.size(0) == 1
        return input_primal, self.model_ori(input_primal).matmul(self.c[0].transpose(-1, -2))

    def get_mask(self):
        masks = {}
        if arguments.Config['bab']['branching']['input_split']['enable']:
            # input bab does not need to fetch split masks.
            return masks
        for node in self.net.get_splittable_activations():
            mask = []
            for idx, input_node in enumerate(node.inputs):
                if not input_node.perturbed:
                    continue
                if input_node.lower is None and input_node.upper is None:
                    mask.append(None)
                else:
                    mask.append(node.get_split_mask(
                        input_node.lower, input_node.upper, idx))
            masks[node.name] = mask
        return masks

    def prune_setting(self, d, beta, beta_bias, lb_last, ub_last,
                        batch_mask, enable_opt_interm_bounds):
        """Prune the setting after clipping the input domain."""
        c = d['cs']
        decision_thresh = d['thresholds']
        batch = c.shape[0]
        lb_last, ub_last = lb_last[batch_mask], ub_last[batch_mask]
        if beta:
            # nums_effective_beta_per_domain = self.beta_set_net_from_d(d, bias=beta_bias)
            full_beta_info, nums_effective_beta_per_domain = BetaFullData.from_domain_dict(
                d, bias=beta_bias,
                dtype_map=self.get_split_node_dtype_map(), device=self.device
            )
            full_beta_info.attach_to_net(self)
            AlphaValueData.from_domain_dict(d).attach_to_net(self)
            self.net.set_bound_opts({
                'optimize_bound_args': {
                    'stop_criterion_func': self.domain_clipper.stop_func(decision_thresh),
            }})
            self.set_crown_bound_opts('beta')
        return c, decision_thresh, batch, lb_last, ub_last, nums_effective_beta_per_domain

    @torch.no_grad()
    def _expand_tensors(self, d, batch):
        lb, ub = d['lower_bounds'], d['upper_bounds']
        cs, x_Ls, x_Us = d.get('cs', None), d.get('x_Ls', None), d.get('x_Us', None)
        # Only the last element is used later.
        lb_last, ub_last = lb[self.final_name], ub[self.final_name]
        interm_bounds = {k: [lb[k], ub[k]] for k in lb if k != self.final_name}
        # create new_x here since batch may change
        new_x = expand_batch(self.x, batch, x_L=x_Ls, x_U=x_Us)
        if cs is None:
            assert self.c.size(0) == 1
            cs = None if self.c is None else self.c.expand(new_x.shape[0], -1, -1)
        return interm_bounds, lb_last, ub_last, cs, new_x, x_Ls, x_Us

    def update_bounds(self, d, beta=None, fix_interm_bounds=True,
                      shortcut=False, stop_criterion_func=stop_criterion_placeholder(),
                      multi_spec_keep_func=None, beta_bias=True, enable_clip_domains=False):
        """[deprecated] Main function for computing bounds after branch and bound in Beta-CROWN.

        Consider use activation_split.update_bounds_phases.py: update_bounds_pre, update_bounds_core, update_bounds_post

        This legacy function is only allowed for existing calls in:
        * bab.py:multi_tree_bab shortcut=False
        * heuristics/fsb.py:compute_branching_decisions shortcut=True
        * heuristics/nonlinear/bbps.py:_compute_actual_bounds shortcut=True

        """

        assert shortcut or assert_allowed_caller(["multi_tree_bab"]), (
            "Misuse of legacy update_bounds() function."
            "=========================================="
            f"{self.update_bounds.__doc__}"
            "=========================================="
        )

        assert (not shortcut) or assert_allowed_caller(
            ["compute_branching_decisions", "_compute_actual_bounds",
             "_run_update_bounds_reference"]
        ), (
            "Misuse of legacy update_bounds() function with shortcut=True."
            "=========================================="
            f"{self.update_bounds.__doc__}"
            "=========================================="
        )

        solver_args = arguments.Config['solver']
        reproduce_alpha_bounds = solver_args['reproduce_alpha_bounds']
        beta_args = solver_args['beta-crown']
        bab_args = arguments.Config['bab']
        if beta is None:
            # might need to set beta False in FSB node selection
            beta = beta_args['beta']
        alpha = True

        iteration = beta_args['iteration']
        get_upper_bound = bab_args['get_upper_bound']
        enable_opt_interm_bounds = beta_args['enable_opt_interm_bounds']
        branching_input_and_activation = bab_args['branching']['branching_input_and_activation']
        batch = d['upper_bounds'][self.final_name].shape[0]
        decision_thresh = d.get('thresholds', None)

        if shortcut:
            self.timer.start("shortcut=>func")
            self.timer.start("shortcut=>prepare")
        else:
            self.timer.start("func")
            self.timer.start("prepare")

        ret = self._expand_tensors(d, batch)
        interm_bounds, lb_last, ub_last, c, new_x, x_Ls, x_Us = ret
        new_x_Ls, new_x_Us = None, None

        if self.net.cut_used:
            self.disable_cut_for_branching()
        if beta:
            # nums_effective_beta_per_domain = self.beta_set_net_from_d(d, bias=beta_bias)
            beta_full_data, nums_effective_beta_per_domain = BetaFullData.from_domain_dict(
                d, bias=beta_bias,
                dtype_map=self.get_split_node_dtype_map(), device=self.device
            )
            beta_full_data.attach_to_net(self)
            self.net.cut_used = (
                    arguments.Config['bab']['cut']['enabled']
                    and arguments.Config['bab']['cut']['bab_cut']
                    and getattr(self.net, 'cut_module', None) is not None)
            # even we need to use cut, maybe the cut is not fetched yet
            if self.net.cut_used:
                iteration = self.set_cut_params(
                    batch, batch, d.get('split_history'), num_specs=c.size(1))
            # here to handle the case where the split node happen to be in the
            # cut constraint !!!
        else:
            nums_effective_beta_per_domain = ValueError("beta flag is not on")

        if alpha:
            AlphaValueData.from_domain_dict(d).attach_to_net(self)
        if shortcut:
            self.timer.add("shortcut=>prepare")
            self.timer.start("shortcut=>bound")
        else:
            self.timer.add("prepare")
            self.timer.start("bound")

        self.net.set_bound_opts({
            'optimize_bound_args': {
                'enable_beta_crown': beta,
                'fix_interm_bounds': fix_interm_bounds,
                'stop_criterion_func': stop_criterion_func,
                'multi_spec_keep_func': multi_spec_keep_func,
                'iteration': iteration,
            },
            'enable_opt_interm_bounds': enable_opt_interm_bounds,
        })
        self.set_crown_bound_opts('beta')

        if shortcut:
            self.timer.start('shortcut=>compute_bounds')
            args_compute_bounds = dict(x=(new_x,), C=c, reuse_alpha=True,
                interm_bounds=interm_bounds, bound_upper=False,
                decision_thresh=decision_thresh)
            with (torch.enable_grad() if beta else torch.no_grad()):
                lb, _, = self.net.compute_bounds(
                    method='CROWN-optimized' if beta else 'backward',
                    **args_compute_bounds)
            self.timer.add('shortcut=>compute_bounds')
            self.timer.add("shortcut=>bound")
            self.timer.add("shortcut=>func")
            return lb

        # we need A matrix to construct adv example
        temp_return_A = get_upper_bound or branching_input_and_activation
        temp_needed_A_dict = self.needed_A_dict
        if enable_clip_domains and self.domain_clipper.using_final_layer:
            temp_return_A, temp_needed_A_dict = self._set_tmp_A(True, 'alpha-crown')
        original_size = new_x.shape[0]

        if fix_interm_bounds:
            reference_bounds = {}
            for name in self.alpha_start_nodes:
                if name in interm_bounds:
                    reference_bounds[name] = interm_bounds[name]
                    interm_bounds.pop(name)
        else:
            reference_bounds = interm_bounds
            interm_bounds = {}
        if len(reference_bounds):
            print('Recompute intermediate bounds for nodes:',
                ', '.join(list(reference_bounds.keys())))

        ######### Clip and Verify Domains Start ########
        if enable_clip_domains and self.domain_clipper is not None:
            if self.domain_clipper.clip_input_domain:
                new_x, interm_bounds, d, batch_mask = (
                    self.domain_clipper.domain_clip_ReLU(
                        d, new_x, interm_bounds))
                if self.domain_clipper.prune and batch_mask is not None:
                    ret_prune = self.prune_setting(d, beta, beta_bias, lb_last, ub_last,
                                                batch_mask, enable_opt_interm_bounds)
                    (c, decision_thresh, batch,
                        lb_last, ub_last, nums_effective_beta_per_domain) = ret_prune

            if self.domain_clipper.clip_interm_domain:
                interm_bounds = self.domain_clipper.optimize_interm_bounds(
                    d, new_x.ptb.x_L, new_x.ptb.x_U, interm_bounds,
                    self.split_activations)
        ######### Clip and Verify Domains End ##########

        self.timer.start('update_bounds.compute_bounds')
        tmp_ret = self.net.compute_bounds(
            x=(new_x,), C=c, method='CROWN-optimized',
            interm_bounds=interm_bounds, reference_bounds=reference_bounds,
            return_A=temp_return_A, needed_A_dict=temp_needed_A_dict,
            cutter=self.cutter, bound_upper=False,
            decision_thresh=decision_thresh)
        self.timer.add('update_bounds.compute_bounds')

        self.timer.add('bound')

        A = tmp_ret[2] if temp_return_A else None
        lb, _ = tmp_ret[0], tmp_ret[1]

        # Using output constraints to clip input region.
        # TODO: clean up implementation, and make it more general.
        if enable_clip_domains and self.domain_clipper.using_final_layer:
            new_x_Ls, new_x_Us, interm_bounds = self.domain_clipper.domain_clip_outputs(A, new_x, interm_bounds)

        if get_upper_bound:
            primal_x, ub = self.get_primal_upper_bound(A)
        else:
            ub = torch.full_like(lb, fill_value=torch.inf)  # dummy upper bound
            primal_x = None
        # Use A matrix of the input, the find best neuron to branch in input space.

        input_split_idx = input_branching_decisions(
            self.net, lb,
            A[self.net.output_name[0]][self.net.input_name[0]]['lA'],
            x_Ls, x_Us, decision_thresh
        ) if branching_input_and_activation else None

        with torch.no_grad():
            # Move tensors to CPU for all elements in this batch.
            self.timer.start('transfer')
            lb, ub = lb.to(device='cpu'), ub.to(device='cpu')
            lAs = BatchedlA.from_net(
                self,
                preserve_mask=self.net.last_update_preserve_mask,
                tot_cells=original_size,
                device="cpu",
            )
            self.timer.add('transfer')
            self.timer.start('finalize')
            if alpha:
                alpha_storage_dtype = resolve_alpha_storage_dtype(
                    arguments.Config["solver"]["alpha-crown"]["alpha_dtype"],
                    reproduce_alpha_bounds=reproduce_alpha_bounds,
                )
                ret_alphas = AlphaValueData.from_net(
                    self,
                    starting_node_scope="all",
                ).to(device="cpu", dtype=alpha_storage_dtype)
            else:
                ret_alphas = {}
            if beta:
                # ret_betas = self.beta_get_from_net(nums_effective_beta_per_domain, device="cpu")
                assert not isinstance(nums_effective_beta_per_domain, ValueError)
                full_beta_info = BetaFullData.from_net(self, nums_effective_beta_per_domain[0].keys())
                ret_betas = full_beta_info.to_domain_dict(nums_effective_beta_per_domain, device="cpu")
            else:
                ret_betas = [{} for _ in range(batch)]
            # Reorganize tensors.
            working_interm_bounds = WorkingIntermBoundsInfo.from_net(self, move=False)
            unstable_bounds = working_interm_bounds.to_unstable_bounds(
                unstable_mask=self.unstable_mask,
                layers_requiring_bounds_names=[n.name for n in self.net.layers_requiring_bounds],
                split_nodes_names=[n.name for n in self.net.split_nodes],
                device='cpu',
            )
            if ub is None:
                ub = lb + torch.inf
            ret_l = {self.final_name: lb.detach().to('cpu')}
            ret_u = {self.final_name: ub.detach().to('cpu')}
            if not reproduce_alpha_bounds:
                ret_l[self.final_name] = torch.max(
                    ret_l[self.final_name], lb_last.cpu())
                if not get_upper_bound:
                    # Do not set to min so the primal is always corresponding
                    # to the upper bound.
                    ret_u[self.final_name] = torch.min(
                        ret_u[self.final_name], ub_last.cpu())
            self.timer.add('finalize')

        if self.net.cut_used:
            new_split_history = self.get_cut_new_split_history(batch)
        else:
            new_split_history = [{} for _ in range(batch)]

        self.timer.add('func')
        self.timer.print()

        lbs_final = ret_l[self.final_name]
        verified_elements = lbs_final > decision_thresh.to('cpu')
        v_idx = torch.where(torch.any(verified_elements, dim=1))[0]
        print("max lb", lbs_final.max(), "min lb", lbs_final.min())
        print(f'Number of Verified Splits: {len(v_idx)} of {len(lbs_final)}')

        return {
            'lower_bounds': ret_l, 'upper_bounds': ret_u,
            'lAs': lAs, 'alphas': ret_alphas,
            'betas': ret_betas, 'split_history': new_split_history,
            'unstable_bounds': unstable_bounds,
            'primals': primal_x,
            'c': c, 'x_Ls': x_Ls if new_x_Ls is None else new_x_Ls,
            'x_Us': x_Us if new_x_Us is None else new_x_Us,
            'input_split_idx': input_split_idx
        }
    
    def get_split_nodes(self, verbose=False):
        if arguments.Config['bab']['branching']['nonlinear_split']['relu_only']:
            self.net.disabled_split_nodes.update(
                node for node in self.net.nodes()
                if not isinstance(node, BoundRelu))
        self.net.get_split_nodes()
        self.split_activations = self.net.split_activations
        # A ReLU bound graph needs at most one phase split per unstable coordinate.
        # Split policy chooses candidates; all perturbed nonlinearities count here.
        self.split_depth_is_finite = all(
            isinstance(node, BoundRelu)
            for node in self.net.bound_ancestors
            if node.perturbed and node.requires_input_bounds)
        if verbose:
            print('Split layers:')
            for layer in self.net.split_nodes:
                print(f'  {layer}: {self.split_activations[layer.name]}')
            print('Nonlinear functions:')
            for node in self.net.nodes():
                if node.perturbed and len(node.requires_input_bounds):
                    print('  ', node)
        if not self.nonlinear_split:
            self.nonlinear_split = any(
                not isinstance(node, BoundRelu)
                for node in self.net.get_splittable_activations())

    def build(self, x, c, rhs,
              stop_criterion,
              bounding_method=None, vnnlib_handler=None,
              interm_bounds=None, return_A=False,
              or_spec_size=None,
              full_alpha_info=False,
              sdp_fix_interm_bounds=None,
              ):
        # TODO merge with build_with_refined_bounds()
        solver_args = arguments.Config['solver']
        bab_args = arguments.Config['bab']
        branching_args = bab_args['branching']
        share_alphas = solver_args['alpha-crown']['share_alphas']
        bounding_method = bounding_method or solver_args['bound_prop_method']
        batch_size_target = solver_args['build_batch_size']
        branching_input_and_activation = branching_args['branching_input_and_activation']
        enable_clip_domains = (bab_args["clip_n_verify"]["clip_interm_domain"]['enabled'])
        clip_in_alpha_crown = (
            bab_args["clip_n_verify"]["clip_interm_domain"]["clip_in_alpha_crown"])
        enable_opt_interm_bounds = arguments.Config["solver"]["beta-crown"]["enable_opt_interm_bounds"]
        enable_input_split = branching_args["input_split"]['enable']
        # BaB domains carry alpha: SDP-CROWN keeps the initial values for the domain transport.
        need_alphas = bounding_method in ['alpha-crown', 'sdp-crown', 'alpha-forward']
        # get_all_alphas: we need both intermediate and final alphas
        get_all_alphas = enable_opt_interm_bounds or enable_input_split
        # For grouped OR specifications, solving_rows must preserve clause
        # counts, group membership and clause order: or_spec_size still
        # describes the original layout. The check below only validates counts.
        rows = arguments.Config.hook('solving_rows')
        if rows is not None:
            num_rows = c.shape[1]
            c, rhs = rows(c, rhs)
            if (stop_criterion in (stop_criterion_general, stop_criterion_all)
                    and (c.shape[1] != num_rows or rhs.shape[1] != num_rows)):
                raise ValueError('solving_rows cannot change clause counts for grouped OR '
                                 'specifications; OR group sizes must stay aligned.')
        # When full_alpha_info is True, we get all items related to alpha,
        #   including alpha values, some indices (like alpha_lookup_idx if sparse alpha is enabled)...
        #   the alpha dict is in the form of
        #       {node_name: {'alpha': {start_node_name: alpha_value},
        #                    'alpha_lookup_idx': {start_node_name: alpha_lookup_idx}, ...}}
        # When full_alpha_info is False, we only get alpha values.
        #   the alpha dict is in the form of
        #       {node_name: {start_node_name: alpha_value}}
        #   Compared with the dict if full_alpha_info is True, we reduce one level of nesting.
        batch_handler = BatchHandler(
            x, c, rhs, stop_criterion, or_spec_size,
            interm_bounds, batch_size_target, self.final_name,
            need_alphas, full_alpha_info, None, clip_in_alpha_crown
        )

        self.net.set_bound_opts({'verbosity': 1})
        self.set_crown_bound_opts('alpha')
        # If input split is enabled, we do not need to get split nodes.
        if not branching_args['input_split']['enable']:
            self.get_split_nodes(verbose=True)

        self._set_A_options(return_A=return_A or enable_clip_domains or clip_in_alpha_crown)
        if clip_in_alpha_crown:
            self.net.set_bound_opts({
                'clip_in_alpha_crown': True,
                'clip_in_alpha_crown_disjuncts_separated': (
                    batch_handler.optimize_disjuncts_separately),
            })

        # Saved bounds follow the original specification order along dimension 0.
        # Each list holds CPU snapshots for the batches completed at that stage;
        # an early PGD return may leave CROWN ahead of alpha-CROWN by one batch.
        saved_crown_bounds, saved_alpha_bounds = [], []
        if arguments.Config['general']['save_output']:
            arguments.Globals['out']['init_crown_bounds'] = None
            arguments.Globals['out']['init_alpha_crown'] = None

        total_batches = batch_handler.total_batches
        for now_batch in range(total_batches):
            print(f'build batch [{now_batch+1}/{total_batches}]')
            torch.cuda.empty_cache()

            # Get batch input.
            batch_x, batch_c, batch_rhs, stop_criterion_func, batch_interm_bounds, _, batch_or_spec_size = (
                batch_handler.get_batch_input(now_batch, self.device)
            )
            self.net.set_bound_opts({'optimize_bound_args': {'stop_criterion_func': stop_criterion_func}})
            self.x = batch_x
            self.c = batch_c

            # ---------- Compute bounds with different methods START ----------
            prune_after_crown = None
            if bounding_method in ('alpha-crown', 'sdp-crown'):
                # NOTE: There are some fast paths for alpha-crown.
                # 1. If we have only one batch, and we can verify it, we can return directly.
                # 2. If we enable attack with middle order and the attack is successful, we can return directly.
                # Besides, we can prune the specifications verified by initial CROWN bounds
                # to save the computational cost of alpha-crown.

                # first get CROWN bounds
                # Reference bounds are intermediate layer bounds from initial CROWN bounds.
                lb, ub, aux_reference_bounds = self.net.init_alpha(
                    (batch_x,), share_alphas=share_alphas, c=batch_c, bound_upper=False)
                print('initial CROWN bounds (first 10 items):', lb.flatten()[:10].tolist())

                if arguments.Config['general']['save_output']:
                    saved_crown_bounds.append(lb.detach().cpu().clone())
                    arguments.Globals['out']['init_crown_bounds'] = torch.cat(
                        saved_crown_bounds, dim=0)

                if bab_args['cut']['enabled']:
                    assert total_batches == 1
                    self.enable_cuts()

                if stop_criterion_func(lb).all().item():
                    # Fast path. Initial CROWN bound can verify the network.
                    print('Verified with initial CROWN!')
                    ret = (lb, None)
                    if total_batches == 1:
                        # If we only have one batch, we can return the result directly.
                        return lb, {}
                else:
                    # Prune the specifications that can be verified by initial CROWN bounds.
                    if solver_args['prune_after_crown']:
                        prune_after_crown = PruneAfterCROWN(
                            self.net, batch_x, batch_c, batch_rhs, lb,
                            aux_reference_bounds,
                            stop_criterion,
                            or_spec_size=batch_or_spec_size)
                        # Update batched data after pruning.
                        batch_x, batch_c, batch_rhs, batch_or_spec_size, stop_criterion_func = prune_after_crown.get_pruned_data()
                        self.x = batch_x
                        self.c = batch_c
                        self.net.set_bound_opts({
                            'optimize_bound_args': {'stop_criterion_func': stop_criterion_func},
                        })
                    if arguments.Config['attack']['pgd_order'] == 'middle' and vnnlib_handler is not None:                        
                        _, verified_success, attack_examples, _, _ = attack(
                            self.model_ori, batch_x, batch_c, batch_rhs, batch_or_spec_size,
                            vnnlib_handler.vnnlib,
                            verified_status="unknown", verified_success=False)

                        if verified_success:
                            print("pgd attack succeed in middle order")
                            return None, {'attack_examples': attack_examples}

                    root_alpha_options = dict(
                        self.net.bound_opts['optimize_bound_args'])
                    if bounding_method == 'sdp-crown':
                        _validate_sdp_root_norm(batch_x.ptb.norm)
                        if branching_args['input_split']['enable']:
                            raise NotImplementedError(
                                'SDP-CROWN is currently integrated with activation BaB only.')
                        if bab_args['cut']['enabled']:
                            raise NotImplementedError(
                                'SDP-CROWN BaB does not yet support cutting planes.')
                        self._set_sdp_root_bound_opts(
                            sdp_fix_interm_bounds=sdp_fix_interm_bounds)
                        print('Using SDP-CROWN to initialize bounds.')
                    elif enable_clip_domains or clip_in_alpha_crown:
                        print('Using alpha-CROWN with output constraints to initialize bounds.')
                    else:
                        print('Using alpha-CROWN to initialize bounds.')
                    compute_options = dict(
                        x=(batch_x,), C=batch_c, method='CROWN-Optimized',
                        return_A=self.return_A, needed_A_dict=self.needed_A_dict,
                        bound_upper=False, aux_reference_bounds=aux_reference_bounds,
                        cutter=self.cutter, interm_bounds=batch_interm_bounds,
                        decision_thresh=rhs)
                    if (bounding_method == 'sdp-crown'
                            and solver_args['alpha-crown']['iteration'] != 0):
                        ret = self._run_split_root_with_alpha(
                            stop_criterion_func, root_alpha_options,
                            **compute_options)
                    else:
                        ret = self.net.compute_bounds(**compute_options)
            elif bounding_method == 'alpha-forward':
                warnings.warn('alpha-forward can only be used with input split for now')
                self.net.bound_opts['optimize_bound_args']['init_alpha'] = True
                ret = self.net.compute_bounds(
                    x=(batch_x,), C=batch_c, method='forward-optimized', bound_upper=False)
            else:
                with torch.no_grad():
                    if bounding_method == 'init-crown':
                        assert not self.return_A
                        lb, ub, _ = self.net.init_alpha(
                            (batch_x,), share_alphas=share_alphas, c=batch_c,
                            bound_upper=False
                            )
                        ret = lb, ub
                    else:
                        bounds = arguments.Config.hook('root_bounds')
                        if bounds is not None:
                            ret = bounds(self, batch_x, batch_c, method=bounding_method,
                                         return_A=self.return_A, needed_A_dict=self.needed_A_dict)
                        else:
                            ret = self.net.compute_bounds(
                                x=(batch_x,), C=batch_c, method=bounding_method,
                                bound_upper=False, return_A=self.return_A,
                                needed_A_dict=self.needed_A_dict)
            # ----------- Compute bounds with different methods END -----------

            lb, ub = ret[0], ret[1]
            A = ret[-1]

            if branching_input_and_activation:
                assert total_batches == 1
                # Use A matrix of the input, the find best neuron to branch in input space.
                batch_input_split_idx = input_branching_decisions(
                    self.net, lb,
                    A[self.net.output_name[0]][self.net.input_name[0]]['lA'],
                    self.x.ptb.x_L, self.x.ptb.x_U, rhs)
            else:
                batch_input_split_idx = {}

            print(f'initial {bounding_method} bounds (first 10 items):', lb.flatten()[:10].tolist())
            global_lb = lb.min().item()
            print(f'Global lower bound: {global_lb}')

            # DEBUG: check loose bounds
            if os.environ.get('ABCROWN_VIEW_INTERM', False):
                print('Intermediate bounds after initial alpha-CROWN:')
                self._print_interm_bounds()
                import pdb; pdb.set_trace()

            # Get batch results.
            if need_alphas:
                AlphaClass = AlphaFullInfoData if full_alpha_info else AlphaValueData
                batch_alpha = AlphaClass.from_net(
                    self,
                    starting_node_scope="all" if get_all_alphas else "part",
                ).to(
                    device="cpu",
                    dtype=resolve_alpha_storage_dtype(
                        arguments.Config["solver"]["alpha-crown"]["alpha_dtype"],
                        reproduce_alpha_bounds=arguments.Config[
                            "solver"]["reproduce_alpha_bounds"],
                    ),
                )
            else:
                batch_alpha = None
            batch_lb, batch_ub = WorkingIntermBoundsInfo.from_net(self, move=False).to_complete_init_bounds(
                self, lb, None
            )  # primals are better upper bounds
            batch_mask = self.get_mask()
            batch_lA = BatchedlA.from_net(self)
            batch_mask = self.get_mask()
            if prune_after_crown:
                prune_after_crown.recover(batch_lb, batch_ub, batch_lA, batch_alpha, 
                                        batch_mask, batch_input_split_idx, full_alpha_info)

            # save initial alpha-crown for tests
            if arguments.Config['general']['save_output'] and bounding_method == 'alpha-crown':
                # Pruned properties have been restored to their original positions.
                # This also includes batches proved by CROWN without optimization.
                saved_alpha_bounds.append(
                    batch_lb[self.final_name].detach().cpu().clone())
                arguments.Globals['out']['init_alpha_crown'] = torch.cat(
                    saved_alpha_bounds, dim=0)

            batch_handler.add_batch_result(batch_lb, batch_ub, batch_lA, batch_alpha,
                batch_mask, batch_input_split_idx, A)

        # The BBPS branching heuristic reads the A matrices of all split-node
        # inputs from `self.A_saved`. Compute the missing ones if BaB will use
        # it, and will run: when the stop criterion (lb vs. rhs) is not met,
        # and always in solving mode, where the criterion also covers the
        # objective.
        if (reads_saved_A(self) and self.return_A
                and (arguments.Config['solving']['solving_mode']
                     or not stop_criterion_func(lb).all())):
            assert total_batches == 1
            precompute_A(self.net, A, batch_x,
                         interm_bounds={k: (batch_lb[k], batch_ub[k]) for k in batch_lb})
        if bab_args['cut']['enabled']:
            assert total_batches == 1
            self.create_cutter(A, batch_x)

        # FIXME There is not only A here. There are also biases.
        # Need to rename.
        self.A_saved = A

        ####### Clip and Verify Domains Initialization #######
        if enable_clip_domains:
            self.domain_clipper = DomainClipper(batch_handler.batch_A[-1],
                    batch_x, self.final_name, self.net.input_name,
                    lb, ub, batch_mask)
        ###### Clip and Verify Domains Initialization END #######

        result = batch_handler.get_results(self.empty_history())

        return result['global_lb'], result

    def build_with_refined_bounds(
            self, x, c, rhs,
            stop_criterion,
            refined_lower_bounds, refined_upper_bounds,
            reference_lA,
            reference_alphas, refined_betas,
            or_spec_size=None,
            full_alpha_info=False
            ):
        solver_args = arguments.Config['solver']
        bab_args = arguments.Config['bab']
        branch_args = bab_args['branching']
        share_alphas = solver_args['alpha-crown']['share_alphas']
        batch_size_target = solver_args['build_batch_size']
        branching_input_and_activation = branch_args['branching_input_and_activation']
        enable_opt_interm_bounds = arguments.Config["solver"]["beta-crown"]["enable_opt_interm_bounds"]
        need_alphas = True
        assert refined_lower_bounds is not None and refined_upper_bounds is not None
        interm_bounds = {k: [refined_lower_bounds[k], refined_upper_bounds[k]]
                         for k in refined_lower_bounds if k != self.final_name}

        batch_handler = BatchHandler(
            x, c, rhs, stop_criterion, or_spec_size,
            interm_bounds, batch_size_target, self.final_name, 
            need_alphas, full_alpha_info, reference_alphas, reference_lA,
        )

        # FIXME: BaB-Attack requires refined_lower_bounds and refined_upper_bounds
        # Here we save them together into interm_bounds.
        # We need to update BaB-Attack in the future.
        self.interm_bounds = batch_handler.interm_bounds

        # reset the A options since they are set in the previous build() and then set it again
        self.needed_A_dict = None
        self.return_A = False
        self._set_A_options(bab=True)

        total_batches = batch_handler.total_batches
        # We assume that this function is only called in activation bab with not large instances.

        for now_batch in range(total_batches):
            print(f'build_with_refined_bounds batch [{now_batch+1}/{total_batches}]')
            torch.cuda.empty_cache()

            # Get batch input.
            batch_x, batch_c, batch_rhs, stop_criterion_func, batch_interm_bounds, batch_alphas, _ = (
                batch_handler.get_batch_input(now_batch, self.device)
            )
            self.net.set_bound_opts({'optimize_bound_args': {'stop_criterion_func': stop_criterion_func}})
            self.x = batch_x
            self.c = batch_c

            # ---------- Compute bounds with different methods START ----------
            skip_backward_pass = False
            self.net.init_alpha(
                (batch_x,), share_alphas=share_alphas, c=batch_c,
                interm_bounds=batch_interm_bounds,
                reference_alphas=batch_alphas,
                skip_bound_compute=True)
            if batch_alphas is not None:
                # init_alpha restores the alpha entries only; attach the SDP entries explicitly.
                sdp_batch_values = {
                    name: values for name, values in batch_alphas.items()
                    if name.startswith(SDP_DOMAIN_PREFIX)
                }
                AlphaValueData(_data=sdp_batch_values).attach_to_net(self)

            split_handoff = (solver_args['bound_prop_method'] == 'sdp-crown'
                             and batch_alphas is not None
                             and has_split_basis(self.net, self.final_name))
            self.set_crown_bound_opts('sdp' if split_handoff else 'alpha')

            if split_handoff:
                self.net.set_bound_opts({'optimize_bound_args': {
                    'enable_beta_crown': False, 'enable_alpha_crown': False,
                    'fix_interm_bounds': True}})
                self.set_split_continue_opts()
                print('SDP-CROWN on the children: fixed intermediate bounds, '
                      'no alpha optimization.')
                ret = self.net.compute_bounds(
                    x=(batch_x,), method='crown-optimized', bound_upper=False,
                    return_A=self.return_A, C=batch_c, interm_bounds=batch_interm_bounds,
                    needed_A_dict=self.needed_A_dict)
            elif solver_args['skip_with_refined_bound']:
                print('all alpha initialized')
                if not self.return_A:
                    # FIXME "A" is incorrect later when calling get_lA
                    skip_backward_pass = True
                    print('directly get lb and ub from refined bounds')
                    # Make sure the shape of reference_lA looks good so that we
                    # can recover the batch_lA
                    print('c shape:', batch_c.shape)
                    assert reference_lA is not None
                    batch_reference_lA = {k: batch_handler.take_batch(A, now_batch)
                                          for k, A in reference_lA.items()}
                    print('lA shapes:', [A.shape for A in batch_reference_lA.values()])
                    # A shape: [batch, num_output, *output_shape]
                    assert all([A.shape[0] == batch_c.shape[0] for A in batch_reference_lA.values()])
                    # Try to directly recover l and u from refined_lower_bounds
                    # and refined_upper_bounds without a backward crown pass
                    lb = batch_handler.take_batch(refined_lower_bounds[self.final_name], now_batch)
                    ub = batch_handler.take_batch(refined_upper_bounds[self.final_name], now_batch)
                    ret = (lb, ub)
                    # restore bounds back to the model only for all_node_split_LP
                    if solver_args['beta-crown']['all_node_split_LP']:
                        for node in batch_interm_bounds:
                            self.net[node].lower = batch_interm_bounds[node][0]
                            self.net[node].upper = batch_interm_bounds[node][1]
                        self.net[self.final_name].lower = lb
                        self.net[self.final_name].upper = ub
                else:
                    # do a backward crown pass
                    print('true A is required, we do a full backward CROWN pass to obtain it')
                    ret = self.net.compute_bounds(
                        x=(batch_x,), method='backward', C=batch_c,
                        return_A=self.return_A, reuse_alpha=True,
                        interm_bounds=batch_interm_bounds,
                        needed_A_dict=self.needed_A_dict)
            else:
                print('Restore to original setting since some alphas are not '
                    'initialized yet or being asked not to skip')
                ret = self.net.compute_bounds(
                    x=(batch_x,), method='crown-optimized',
                    return_A=self.return_A, C=batch_c,
                    interm_bounds=batch_interm_bounds,
                    needed_A_dict=self.needed_A_dict)
            # ----------- Compute bounds with different methods END -----------

            lb, ub = ret[0], ret[1]
            A = ret[-1]

            if branching_input_and_activation:
                assert total_batches == 1
                # Use A matrix of the input, the find best neuron to branch in input space.
                batch_input_split_idx = input_branching_decisions(
                    self.net, lb,
                    A[self.net.output_name[0]][self.net.input_name[0]]['lA'],
                    batch_x.ptb.x_L, batch_x.ptb.x_U, rhs)
            else:
                batch_input_split_idx = {}

            batch_lb, batch_ub = WorkingIntermBoundsInfo.from_net(self, move=False).to_complete_init_bounds(
                self, lb, None
            )  # primals are better upper bounds

            print('(alpha-)CROWN with fixed intermediate bounds:', lb, ub)
            print('Intermediate layers:', ','.join(list(batch_interm_bounds.keys())))
            if arguments.Config['bab']['attack']['enabled']:
                assert total_batches == 1
                # Save all alphas, which will be further refined in bab-attack.
                self.refined_alpha = reference_alphas
            AlphaClass = AlphaFullInfoData if full_alpha_info else AlphaValueData
            batch_alpha = AlphaClass.from_net(
                self,
                starting_node_scope="all" if enable_opt_interm_bounds else "part",
            ).to(
                device="cpu",
                dtype=resolve_alpha_storage_dtype(
                    arguments.Config["solver"]["alpha-crown"]["alpha_dtype"],
                    reproduce_alpha_bounds=arguments.Config[
                        "solver"]["reproduce_alpha_bounds"],
                ),
            )

            batch_mask = self.get_mask()
            if skip_backward_pass:
                # If we skip the backward pass, we use the reference lA.
                batch_lA = None
            else:
                batch_lA = BatchedlA.from_net(self)

            batch_handler.add_batch_result(batch_lb, batch_ub, batch_lA, batch_alpha, batch_mask, batch_input_split_idx, A)
        if refined_betas is not None:
            assert total_batches == 1
            # only has batch size 1 for refined betas
            assert len(refined_betas[0]) == 1
            history, ret_betas = refined_betas[0][0], refined_betas[1][0]
        else:
            history, ret_betas = self.empty_history(), None

        result = batch_handler.get_results(history, ret_betas)

        return result

    def build_history_and_set_bounds(self, d, split, mode="depth"):
        """
        Create new domains as the result of split decisions. Inplace d_inout
        """
        return build_history_and_set_bounds_static(
            d_inout=d,
            split=split,
            mode=mode,
            final_name=self.final_name,
            split_nodes_names=[n.name for n in self.net.split_nodes],
        )

    def _set_A_options(self, bab=False, return_A=False):
        branching_args = arguments.Config['bab']['branching']
        input_and_act = branching_args['branching_input_and_activation']
        get_upper_bound = bab and arguments.Config['bab']['get_upper_bound']
        if get_upper_bound or input_and_act:
            self.needed_A_dict = defaultdict(set)
            self.needed_A_dict[self.net.output_name[0]].add(
                self.net.input_name[0])
        if self.nonlinear_split or return_A:
            self.needed_A_dict = defaultdict(set)
            for node in self.net.nodes():
                if node != self.net.final_name:
                    self.needed_A_dict[node.name].add(self.net.input_name[0])
        # FIXME just use "self.needed_A_dict is not None" without the extra "self.return_A"
        if self.needed_A_dict is not None:
            self.return_A = True
        else:
            self.return_A = False

    def _set_tmp_A(self, enable_clip_domains, bounding_method):
        temp_return_A = self.return_A
        temp_needed_A_dict = defaultdict(set)
        if enable_clip_domains and bounding_method != 'alpha-forward':
            if not self.return_A:
                # clip domains needs lA and lbias
                temp_needed_A_dict[self.net.output_name[0]].add(self.net.input_name[0])
                temp_return_A = True
            else:
                # if A_dict was already required, also get lA and lbias of the whole network
                temp_needed_A_dict[self.net.output_name[0]].add(self.net.input_name[0])
                temp_needed_A_dict.update(self.needed_A_dict)
        return temp_return_A, temp_needed_A_dict

    def empty_history(self):
        '''
        history: a tuple of tensors
            history[0]: relu_idx
            history[1]: relu_status
            history[2]: relu_bias
            history[3]: relu_score
            history[4]: depths
        '''
        if arguments.Config['bab']['branching']['input_split']['enable']:
            # For input split, we do not need to track the history.
            return None
        return {layer.name: ([], [], [], [], []) for layer in self.net.split_nodes}

    def set_split_continue_opts(self):
        """Make the next split-PDHG call continue from the state stored with the BaB domains.

        It has the step budget `iterations.child` and fills the spare slots on the domains'
        intervals. Call it after `set_crown_bound_opts('sdp')`.
        """
        sdp_args = arguments.Config['solver']['sdp-crown']
        self.net.set_bound_opts({'optimize_bound_args': {
            # The domains carry their alpha, as for beta-CROWN; new alpha would not match it.
            'init_alpha': False,
            'sdp_continue': True,
            'sdp_iterations': sdp_args['iterations']['child'],
            'sdp_reserve_slots': False,
            'sdp_refresh_slots': True,
        }})

    def set_crown_bound_opts(self, crown_name):
        solver_args = arguments.Config['solver']
        bab_args = arguments.Config['bab']
        crown_args = solver_args[f'{crown_name}-crown']
        if crown_name == 'sdp':
            self.net.set_bound_opts({'optimize_bound_args': {
                # CROWN lines come from alpha-CROWN; BaB children set their own alpha policy later.
                'enable_alpha_crown': True,
                'enable_SDP_GH_crown': True,
                'lr_alpha': solver_args['alpha-crown']['lr_alpha'],
                'use_shared_alpha': solver_args['alpha-crown'][
                    'share_alphas'],
                **_activation_sdp_bound_opts(crown_args, self.nonlinear_split),
                # A fresh root call; update_bounds_core makes BaB calls continue from stored state.
                'fix_interm_bounds': True,
                'init_alpha': True,
                'keep_best': True,
                # Shared by the root and BaB calls; update_bounds_core sets the BaB-only values.
                'pruning_in_iteration': False,
                'start_save_best': solver_args['start_save_best'],
                'loss_reduction_func': reduction_str2func(
                    arguments.Config['general']['loss_reduction_func']),
                'reproduce_alpha_bounds':
                    solver_args['reproduce_alpha_bounds'],
            }})
            return
        opt_bound_args = {
            'reproduce_alpha_bounds': (
                solver_args['reproduce_alpha_bounds']),
            'lr_alpha': crown_args['lr_alpha'],
            'iteration': crown_args['iteration'],
            'lr_decay': crown_args['lr_decay'],
            'start_save_best': solver_args['start_save_best'],
            'loss_reduction_func': reduction_str2func(
                arguments.Config['general']['loss_reduction_func']),
        }
        if crown_name == 'alpha':
            opt_bound_args.update({
                'alpha_width_penalty': crown_args.get('width_penalty', 0.0),
                'enable_alpha_crown': True, 'enable_beta_crown': False,
                # set_bound_opts merges, so switch off SDP-CROWN set by an earlier call.
                'enable_SDP_GH_crown': False,
                'init_alpha': False, 'fix_interm_bounds': True,
                'use_shared_alpha': crown_args['share_alphas'],
                'early_stop_patience': solver_args['early_stop_patience'],
                'pruning_in_iteration': False,
                'max_time': crown_args['max_time'] * bab_args['timeout'],
            })
        elif crown_name == 'beta':
            opt_bound_args.update({
                # Off for beta-CROWN; SDP-CROWN children switch it on (update_bounds_phases.py).
                'enable_SDP_GH_crown': False,
                'optimizer': crown_args['optimizer'],
                'lr_beta': crown_args['lr_beta'],
                'pruning_in_iteration': bab_args['pruning_in_iteration'],
                'pruning_in_iteration_threshold': bab_args['pruning_in_iteration_ratio'],
                'lr_cut_beta': bab_args['cut']['lr_beta'],
                'apply_output_constraints_to': [],
                'tighten_input_bounds': False,
                'directly_optimize': [],
                'share_gammas': False,
            })
        self.net.set_bound_opts({'optimize_bound_args': opt_bound_args})

    def _set_sdp_root_bound_opts(self, sdp_fix_interm_bounds=None):
        """SDP-CROWN options of the root call, optionally with `fix_interm_bounds` overridden."""
        self.set_crown_bound_opts('sdp')
        if sdp_fix_interm_bounds is not None:
            self.net.set_bound_opts({'optimize_bound_args': {
                'fix_interm_bounds': bool(sdp_fix_interm_bounds),
            }})

    def _run_split_root_with_alpha(self, stop_criterion, alpha_bound_options,
                                   **compute_options):
        """Root bound: alpha-CROWN with optimized intermediate bounds, then SDP-CROWN from there.

        SDP-CROWN starts from the alpha-CROWN intervals and alpha; where it ends below the
        alpha-CROWN bound, that bound is kept. Both stages run inside build(), so inside
        abcrown's per-instance timer.
        """
        iterations = int(arguments.Config['solver']['alpha-crown']['iteration'])
        if iterations < 0:
            raise ValueError('solver.alpha-crown.iteration must be nonnegative.')
        saved_opts = dict(self.net.bound_opts['optimize_bound_args'])
        saved_interm = self.net.bound_opts.get('enable_opt_interm_bounds', False)
        alpha_options = dict(compute_options)
        alpha_options['reference_bounds'] = compute_options.get('aux_reference_bounds')
        try:
            # The full alpha option set from before the SDP setup (a partial update keeps SDP's).
            self.net.bound_opts['optimize_bound_args'].clear()
            self.net.bound_opts['optimize_bound_args'].update(alpha_bound_options)
            self.net.set_bound_opts({'enable_opt_interm_bounds': True,
                'optimize_bound_args': {
                    'iteration': iterations, 'init_alpha': False,
                    'fix_interm_bounds': False,
                    'stop_criterion_func': saved_opts['stop_criterion_func'],
                    'early_stop_patience': iterations + 1}})
            alpha_ret = self.net.compute_bounds(**alpha_options)
            print('alpha-CROWN bounds before SDP-CROWN (first 10 items):',
                  alpha_ret[0].detach().flatten()[:10].tolist())
            prepared = dict(compute_options.get('interm_bounds') or {})
            prepared.update({n.inputs[0].name: (
                n.inputs[0].lower.detach().clone(),
                n.inputs[0].upper.detach().clone())
                for n in self.net.get_enabled_alpha_activations()})
        finally:
            self.net.bound_opts['optimize_bound_args'].clear()
            self.net.bound_opts['optimize_bound_args'].update(saved_opts)
            self.net.bound_opts['enable_opt_interm_bounds'] = saved_interm
        if bool(stop_criterion(alpha_ret[0]).all()):
            print('Verified with alpha-CROWN before SDP-CROWN!')
            return alpha_ret
        compute_options['interm_bounds'] = prepared
        # Start from the alpha and intervals the warm-up left on the nodes: no init_alpha.
        options = self.net.bound_opts['optimize_bound_args']
        init_alpha = options['init_alpha']
        options['init_alpha'] = False
        try:
            sdp_ret = self.net.compute_bounds(**compute_options)
        finally:
            options['init_alpha'] = init_alpha
        ret = _retain_initial_crown_lower_bound(sdp_ret, alpha_ret[0].detach())
        retained = int((ret[0] > sdp_ret[0]).sum().detach().cpu().item())
        if retained:
            print(f'alpha-CROWN bound kept for {retained} items where SDP-CROWN is looser.')
        return ret

    def _print_interm_bounds(self, lb=None, ub=None):
        if lb is not None:
            for k in lb:
                print(self.net[k])
                for out in self.net[k].output_name:
                    print('  ', self.net[out])
                print('  lower:', lb[k])
                if ub is not None and k in ub:
                    print('  upper:', ub[k])
                unstable = torch.logical_and(lb[k] < 0, ub[k] > 0).float()
                unstable = unstable.reshape(unstable.size(0), -1).sum(dim=-1)
                print('  unstable:', unstable, unstable.mean(), unstable.max())
        else:
            for node in self.net.nodes():
                if not node.perturbed:
                    continue
                if isinstance(node.lower, torch.Tensor):
                    print(node)
                    print('  lower:', node.lower.reshape(-1)[:10])
                    if isinstance(node.upper, torch.Tensor):
                        print('  upper:', node.upper.reshape(-1)[:10])
                        print(' Average gap:', (node.upper-node.lower).mean())

    def initialize_lp_solver_for_bab(self: "LiRPANet"):
        # Initialize the LP solver model and pre-store the names of the layers
        timeout = arguments.Config["bab"]["timeout"]
        self.build_solver_model(timeout, model_type="lp")
        self.pre_relu_layer_names = [
            relu_layer.inputs[0].name for relu_layer in self.net.relus
        ]
        self.relu_layer_names = [relu_layer.name for relu_layer in self.net.relus]
        input_name = [
            name for name in self.net.input_name if type(self.net[name]) == BoundInput
        ]
        assert len(input_name) == 1, "there should be only 1 BoundInput!"
        input_name = input_name[0]

        def extract_var_names(solver_vars):
            if isinstance(solver_vars, list):
                return [
                    extract_var_names(sub_solver_vars) for sub_solver_vars in solver_vars
                ]
            else:
                return solver_vars.VarName

        self.input_name = extract_var_names(self.net[input_name].solver_vars)

    def alpha_drop_unused(self):
        optimizable_activations = self.net.get_enabled_alpha_activations()
        keep_nodes = self.alpha_start_nodes
        for m in optimizable_activations:
            m.drop_unused_alpha(keep_nodes)
    from lp_mip_solver import (
    build_solver_model, update_mip_model_fix_relu,
    build_the_model_mip_refine, build_the_model_mip_or,
    build_the_model_mip_and, all_node_split_LP, check_lp_cut, update_the_model_cut)
    from input_split.bounding import get_lower_bound_naive
    from cuts.cut_verification import (
        enable_cuts, create_cutter, set_cuts, create_mip_building_proc,
        set_cut_params, get_cut_new_split_history,
        disable_cut_for_branching)
    from cuts.infered_cuts import biccos_verification

    from activation_split.decision_precompute import (
        update_bounds_precompute_extract,
        update_bounds_precompute_biccos_extract,
        update_bounds_extract_no_mask_no_precompute,
    )

class BatchHandler:
    """
    A helper class to handle batching of inputs and results in build() of LiRPANet.
    """
    def __init__(self, x: BoundedTensor, c, rhs, stop_criterion, or_spec_size, interm_bounds, 
                 batch_size_target, final_name, need_alphas, full_alpha_info,
                 reference_alphas=None, reference_lA=None, clip_in_alpha_crown=False):

        batch_size_ori = c.shape[0]
        same_x_range = (x[0:1] == x).all().item()
        # the batch size of x should be the same as c and rhs or 1 when the input range is the same.
        assert same_x_range or (x.shape[0] == batch_size_ori)

        if arguments.Config['general']['store_all_specs_on_cpu']:
            self.device = "cpu"
        else:
            self.device = arguments.Config['general']['device']

        self.x = x
        self.c = c
        self.rhs = rhs
        self.stop_criterion = stop_criterion
        self.or_spec_size = or_spec_size
        self.need_alphas = need_alphas
        self.full_alpha_info = full_alpha_info
        self.interm_bounds = interm_bounds
        self.batch_size_ori = batch_size_ori
        self.batch_size_target = batch_size_target
        self.final_name = final_name
        self.total_batches = (batch_size_ori + batch_size_target - 1) // batch_size_target
        self.reference_alphas = reference_alphas
        self.reference_lA = reference_lA

        # stop_criterion_general and stop_criterion_all are only used when
        # different OR specs are optimized together,
        # i.e., the original batch size should be exactly 1.
        if stop_criterion is stop_criterion_general or stop_criterion is stop_criterion_all:
            self.optimize_disjuncts_separately = False
            assert batch_size_ori == 1
        elif stop_criterion is stop_criterion_batch_any:
            self.optimize_disjuncts_separately = True

        if clip_in_alpha_crown:
            assert self.optimize_disjuncts_separately, (
                "clip_in_alpha_crown requires optimize_disjuncts_separately "
                "before batching disjunctive specifications. If this causes "
                "OOM, reduce build_batch_size to a smaller value."
            )

        # when the x range is not the same, the alpha can be different for different x or batches.
        # example: BoundRelu. alpha shape, alpha_lookup_idx and alpha_indices can be different,
        # when sparse alpha is enabled, making merging batches infeasible.
        # so we only support one batch when the x range is not the same.
        if need_alphas:
            assert same_x_range or self.total_batches == 1

        self.batch_lb, self.batch_ub = [], []
        self.batch_lA, self.batch_alpha = [], []
        self.batch_mask, self.batch_input_split_idx = [], []
        self.batch_A = []

    def take_batch(self, data, batch_idx, device=None, batch_dim=0):
        return take_batch(data, self.batch_size_target, batch_idx, device, batch_dim)

    def get_batch_input(self, batch_idx, device):
        batch_x = self.take_batch(self.x, batch_idx, device=device)
        batch_c = self.take_batch(self.c, batch_idx, device)
        batch_rhs = self.take_batch(self.rhs, batch_idx, device)
        actual_batch_size = batch_c.shape[0]


        # update decision_thresh used in stop_criterion_func to the current batch
        stop_criterion = self.stop_criterion
        batch_or_spec_size = None
        if self.or_spec_size is not None:
            if self.optimize_disjuncts_separately:
                batch_or_spec_size = self.take_batch(self.or_spec_size, batch_idx, device)
            else:
                batch_or_spec_size = self.or_spec_size
        if stop_criterion is stop_criterion_general:
            assert self.or_spec_size is not None
            batch_or_spec_size = self.or_spec_size
            stop_criterion_func = stop_criterion(batch_or_spec_size, batch_rhs)
        elif (stop_criterion is stop_criterion_batch_any) or (stop_criterion is stop_criterion_all):
            stop_criterion_func = stop_criterion(batch_rhs)
        else:
            raise ValueError(f'Unknown stop criterion function: {self.stop_criterion_name}')

        batch_interm_bounds = None
        if self.interm_bounds is not None:
            batch_interm_bounds = {}
            for k in self.interm_bounds:
                if k != self.final_name:
                    interm_bound_batch_size = self.interm_bounds[k][0].shape[0]
                    if interm_bound_batch_size == 1:
                        # if the interm bounds are shared before, we expand them to the batch size.
                        batch_interm_bounds[k] = [
                            expand_batch(self.interm_bounds[k][0], actual_batch_size, device),
                            expand_batch(self.interm_bounds[k][1], actual_batch_size, device)
                        ]
                    else:
                        # otherwise, the batch size of the interm bounds should be the same as the batch size of c and rhs,
                        # and we should take the batch size from the interm bounds.
                        assert interm_bound_batch_size == self.batch_size_ori
                        batch_interm_bounds[k] = [
                            self.take_batch(self.interm_bounds[k][0], batch_idx, device),
                            self.take_batch(self.interm_bounds[k][1], batch_idx, device)
                        ]

        batch_alphas = None
        if self.reference_alphas is not None:
            batch_alphas = {}
            # since we assume when alphas are needed,
            # the x range is the same, or the total batches is 1,
            # here we should take batch alpha values from the reference alphas
            # and just copy other items like alpha_lookup_idx, alpha_indices... if exist.
            for node_name in self.reference_alphas:
                batch_alphas[node_name] = {}
                if node_name.startswith(SDP_DOMAIN_PREFIX):
                    stored_values = self.reference_alphas[node_name]
                    if "alpha" in stored_values:
                        stored_values = stored_values["alpha"]
                    for start_node_name, parameter in (
                            stored_values.items()):
                        # [side, spec, 1, ...] of incomplete verification -> [side, 1, domain, ...].
                        if (parameter.size(2) == 1
                                and parameter.size(1) == self.batch_size_ori):
                            parameter = parameter[:, :, 0, ...].unsqueeze(1)
                        if parameter.size(2) == 1:
                            parameter = expand_batch(
                                parameter, actual_batch_size, device, 2)
                        else:
                            assert parameter.size(2) == self.batch_size_ori
                            parameter = self.take_batch(
                                parameter, batch_idx, device, 2)
                        batch_alphas[node_name][start_node_name] = parameter
                    continue
                for kk in self.reference_alphas[node_name]:
                    if kk == 'alpha':
                        # alpha values are different for different batches.
                        batch_alphas[node_name][kk] = {}
                        for start_node_name, alpha_value in self.reference_alphas[node_name][kk].items():
                            # [alpha_size, prod(start_node_shape), batch_size, *node_shape]
                            alpha_batch_dim = 2
                            alpha_batch_size = alpha_value.shape[alpha_batch_dim]
                            if alpha_batch_size == 1:
                                # if the alpha is shared before, we expand it to the batch size.
                                batch_alphas[node_name][kk][start_node_name] = expand_batch(
                                    alpha_value, actual_batch_size, device, alpha_batch_dim
                                )
                            else:
                                # otherwise, the batch size of the alpha should be the same as the batch size of c and rhs,
                                # and we should take the batch size from the alpha.
                                assert alpha_batch_size == self.batch_size_ori
                                batch_alphas[node_name][kk][start_node_name] = self.take_batch(
                                    alpha_value, batch_idx, device, alpha_batch_dim
                                )
                    else:
                        # other items are the same for all batches.
                        batch_alphas[node_name][kk] = self.reference_alphas[node_name][kk]

        # rhs will be used to prune the verified or specs.
        self.curr_rhs = batch_rhs

        return batch_x, batch_c, batch_rhs, stop_criterion_func, batch_interm_bounds, batch_alphas, batch_or_spec_size

    def add_batch_result(self, lb, ub, lA, alphas, mask, input_split_idx, A):
        device = self.device
        self.batch_lb.append(transfer_obj(lb, device))
        self.batch_ub.append(transfer_obj(ub, device))
        self.batch_lA.append(transfer_obj(lA, device))
        self.batch_alpha.append(transfer_obj(alphas, device))
        self.batch_mask.append(transfer_obj(mask, device))
        self.batch_input_split_idx.append(transfer_obj(input_split_idx, device))
        if A is not None:
            self.batch_A.append(transfer_obj(A, device))

    def get_results(self, history, ret_betas=None):
        lb = {k: torch.cat([item_lb[k] for item_lb in self.batch_lb])
              for k in self.batch_lb[0]}
        ub = {k: torch.cat([item_ub[k] for item_ub in self.batch_ub])
              for k in self.batch_ub[0]}
        lA = None
        if self.batch_lA[0] is not None:
            lA = {k: torch.cat([item_lA[k] for item_lA in self.batch_lA])
                for k in self.batch_lA[0]}

        if not self.need_alphas:
            alphas = None
        elif self.full_alpha_info:
            alphas = {}
            for k in self.batch_alpha[0]:
                alphas[k] = {}
                alphas[k]['alpha'] = {}
                for kk in self.batch_alpha[0][k]['alpha']:
                    alphas[k]['alpha'][kk] = torch.cat([item_alpha[k]['alpha'][kk] for item_alpha in self.batch_alpha], dim=2)
                for opt_key in self.batch_alpha[0][k]:
                    if opt_key != 'alpha':
                        # NOTE: assume all other keys are the same for all batches
                        # FIXME: assertion needed
                        alphas[k][opt_key] = self.batch_alpha[0][k][opt_key]
        else:
            alphas = {k: {kk: torch.cat([item_alpha[k][kk] for item_alpha in self.batch_alpha], dim=2)
                    for kk in self.batch_alpha[0][k]} for k in self.batch_alpha[0]}

        mask = {}
        for k in self.batch_mask[0]:
            for i in range(len(self.batch_mask[0][k])):
                if self.batch_mask[0][k][i] is None:
                    assert all(item_mask[k][i] is None for item_mask in self.batch_mask)
                    mask[k] = [None] * len(self.batch_mask[0][k])
                else:
                    mask[k] = [torch.cat([item_mask[k][i] for item_mask in self.batch_mask])
                            for i in range(len(self.batch_mask[0][k]))]

        input_split_idx = {k: torch.cat([item_input_split_idx[k] for item_input_split_idx in self.batch_input_split_idx])
                for k in self.batch_input_split_idx[0]}

        ret = {
            'mask': mask, 'lA': lA, 'lower_bounds': lb, 'upper_bounds': ub,
            'alphas': alphas, 'history': history,
            'input_split_idx': input_split_idx,
            'global_lb': lb[self.final_name],
            'global_ub': ub[self.final_name],
        }
        if ret['lA'] is None:
            ret['lA'] = self.reference_lA

        ret['betas'] = ret_betas

        return ret
