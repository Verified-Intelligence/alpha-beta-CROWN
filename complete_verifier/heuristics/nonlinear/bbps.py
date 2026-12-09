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
import copy
import time
import tqdm
import numpy as np

import torch

import arguments
from heuristics.base import NeuronBranchingHeuristic
from heuristics.decision_types import BranchingDecisions
from heuristics.nonlinear.babsr import BaBSRNonlinearBranching
from heuristics.nonlinear.utils import set_roots
from heuristics.nonlinear.bp_opt import BranchingPointOpt
from utils import get_reduce_op, expand_batch
from auto_LiRPA.bound_ops import *
from auto_LiRPA.utils import stop_criterion_batch_any, multi_spec_keep_func_all


class NonlinearBranching(NeuronBranchingHeuristic):
    """A general branching heuristic for nonlinear functions.

    TODO Scores are computed by calling the heuristic score function of the
    corresponding operator. We also want to implement optimizable branching
    point not limited to 0.
    """

    supports_decision_sub_batch_size = True

    def __init__(self, net, **kwargs):
        super().__init__(net)
        self.input_split_method = 'sb'
        self.branching_point_method = kwargs.pop('branching_point_method')
        self.num_branches = kwargs.pop('num_branches')
        self.method = kwargs.pop('method')
        self.filter = kwargs.pop('filter')
        self.filter_beta = kwargs.pop('filter_beta')
        self.filter_batch_size = kwargs.pop('filter_batch_size')
        self.filter_iterations = kwargs.pop('filter_iterations')
        self.filter_clamp = kwargs.pop('filter_clamp')
        self.relu_only = kwargs.pop('relu_only')
        self.root_name = self.net.net.root_names[0]
        self.model = net.net
        self.roots = self.model.roots()
        if self.method == 'babsr-like':
            self.babsr = BaBSRNonlinearBranching(net, self.num_branches)

        if self.branching_point_method == 'opt':
            assert self.num_branches == 2
            self.bp_opt = BranchingPointOpt(
                net=net,
                **arguments.Config['bab']['branching']['nonlinear_split']['branching_point']
            )
        else:
            assert self.branching_point_method == 'uniform'

    def _get_uniform_branching_points(self, lb, ub, num_branches=None):
        if num_branches is None:
            num_branches = self.num_branches
        ratio = torch.arange(0, 1, step=1./num_branches)[1:].to(lb)
        assert ratio.shape[-1] == num_branches - 1
        points = lb.unsqueeze(-1) * (1 - ratio) + ub.unsqueeze(-1) * ratio
        return points

    def get_heuristic_decisions(self, domains, verbose=False,
                                branching_point_method=None, **kwargs):
        """Get rough decisions by a heuristic."""

        split_masks = domains['mask']
        self.update_batch_size_and_device(domains['lower_bounds'])

        sub_batch_size = arguments.Config['bab']['branching']['decision_sub_batch_size']
        batch = self.batch_size
        if sub_batch_size is None or batch <= sub_batch_size:
            chunk_bounds = [(0, batch)]
        else:
            num_chunks = (batch + sub_batch_size - 1) // sub_batch_size
            chunk_bounds = [
                (c * sub_batch_size, min((c + 1) * sub_batch_size, batch))
                for c in range(num_chunks)
            ]
            print(f'Chunked branching decisions: {num_chunks} chunks of at '
                  f'most {sub_batch_size} domains')

        if len(chunk_bounds) == 1:
            return self._heuristic_decisions_for_chunk(
                domains, split_masks, verbose=verbose,
                branching_point_method=branching_point_method)

        # The heavy intermediate tensors (e.g. margin_after in _fast_heuristic,
        # the full per-neuron score dict, and the top-k buffers) all scale with
        # the domain batch. When decision_sub_batch_size is set we run the
        # entire heuristic query -- scores, top-k selection and branching point
        # gathering -- per chunk and only concatenate the (small) final
        # decisions, so the peak memory is bounded by a single chunk.
        layers_chunks, indices_chunks, points_chunks = [], [], []
        for i, j in chunk_bounds:
            sub_domains = self._slice_domains_for_scoring(domains, i, j)
            sub_masks = {k: v[i:j] for k, v in split_masks.items()}
            chunk_layers, chunk_indices, chunk_points = (
                self._heuristic_decisions_for_chunk(
                    sub_domains, sub_masks, verbose=verbose,
                    branching_point_method=branching_point_method))
            layers_chunks.append(chunk_layers)
            indices_chunks.append(chunk_indices)
            points_chunks.append(chunk_points)

        # All domains in the returned batch must share the same split depth.
        # Each chunk's depth is the min number of valid neurons within that
        # chunk; the global min over chunks equals the min over the full batch,
        # so slicing every chunk to it reproduces the un-chunked result.
        min_depth = min(layer.shape[1] for layer in layers_chunks)
        layers = torch.cat([l[:, :min_depth] for l in layers_chunks], dim=0)
        indices = torch.cat([idx[:, :min_depth] for idx in indices_chunks], dim=0)
        if self.relu_only:
            points = None
        else:
            points = torch.cat([p[:, :min_depth] for p in points_chunks], dim=0)

        return layers, indices, points

    def _heuristic_decisions_for_chunk(self, domains, split_masks, verbose=False,
                                       branching_point_method=None):
        """Run the full heuristic query (scores, top-k, points) for one chunk.

        `domains` and `split_masks` must already be sliced to this chunk. The
        chunk batch size (read by find_topk_scores) is derived dynamically from
        `domains` rather than relying on a caller-set self.batch_size.
        """
        self.update_batch_size_and_device(domains['lower_bounds'])
        scores = {}
        if not self.relu_only:
            points = {}
        for node in self.net.split_nodes:
            name = node.name
            if verbose:
                print(f'Computing branching score for {name}')
            ret = self.compute_branching_scores(
                node, domains=domains,
                branching_point_method=branching_point_method)
            scores[name] = ret['scores'].flatten(1) * split_masks[name]
            scores[name] += split_masks[name] * 1e-10
            if not self.relu_only:
                points[name] = ret['points'].flatten(1, -2)

        layers, indices, scores = self.find_topk_scores(
            scores, split_masks, self.branching_candidates, return_scores=True)
        if not self.relu_only:
            num_branching_points = self.num_branches - 1
            points_ret = torch.full(
                (layers.shape[0], layers.shape[1], num_branching_points), -np.inf,
                device=scores.device)
            for idx, layer in enumerate(self.net.split_nodes):
                mask = layers.reshape(-1) == idx
                if mask.sum() == 0:
                    continue
                name = layer.name
                indices_ = indices.clamp(max=points[name].shape[1]-1)
                points_ = torch.gather(
                    points[name], dim=1,
                    index=indices_.unsqueeze(-1).repeat(1, 1, num_branching_points))
                points_ret.view(-1, num_branching_points)[
                    mask, :] = points_.view(-1, num_branching_points)[mask, :]
            points = points_ret
        else:
            points = None

        return layers, indices, points

    def _slice_domains_for_scoring(self, domains, i, j):
        """Slice the domain dict over the batch dimension for score computation.

        Only the entries read by compute_branching_scores / _fast_heuristic are
        sliced (intermediate bounds, lA matrices and thresholds). net.A_saved is
        reduced to its first element internally, so it does not need slicing
        here; the per-neuron masks are sliced separately by the caller.
        """
        sub_domains = {
            'lower_bounds': {k: v[i:j] for k, v in domains['lower_bounds'].items()},
            'upper_bounds': {k: v[i:j] for k, v in domains['upper_bounds'].items()},
            'lAs': {k: v[i:j] for k, v in domains['lAs'].items()},
        }
        if domains.get('thresholds', None) is not None:
            sub_domains['thresholds'] = domains['thresholds'][i:j]
        return sub_domains

    def compute_branching_decisions(self, domains, split_depth=1,
                                branching_candidates=1, verbose=False,
                                branching_reduceop='min', **kwargs):
        self.update_batch_size_and_device(domains['lower_bounds'])
        # Each entry marks a domain with an enabled split candidate.
        can_split = torch.zeros(self.batch_size, dtype=torch.bool, device=self.device)
        for node in self.net.split_nodes:
            can_split |= domains['mask'][node.name].any(dim=1)
        # A shared split depth is zero when any domain exhausts its candidates.
        if not can_split.all():
            return BranchingDecisions(
                branching_decision=[], branching_points=None,
                split_depth=0, batch_size=self.batch_size)

        # Only split_depth = 1 is supported for now
        if split_depth > 1:
            split_depth = 1
            branching_candidates = arguments.Config['bab']['branching']['candidates']
        if not self.filter:
            branching_candidates = 1
        self.branching_candidates = branching_candidates
        self.reduce_op = get_reduce_op(branching_reduceop, with_dim=True)

        layers, indices, points = self.get_heuristic_decisions(
            domains, verbose=verbose, **kwargs)
        if self.filter:
            layers, indices, points = self._filter(
                domains, layers, indices, points)

        return self.format_decisions(layers, indices, points)

    def _compute_actual_bounds(self, domains, decisions, iterations=None):
        if iterations is None:
            iterations = self.filter_iterations

        lb, ub = domains['lower_bounds'], domains['upper_bounds']
        num_domain = domains['cs'].shape[0]
        decision_list = decisions.branching_decision
        points_all = decisions.branching_points
        # Number of candidate splits evaluated per domain. Decisions are laid
        # out candidate-major: index = cur_split * num_domain + domain_idx.
        num_split = len(decision_list) // num_domain

        # `build_history_and_set_bounds(mode='breadth')` expands the working set
        # to (num_split * num_branches * num_domain) rows all at once, which is
        # the dominant memory consumer (it materializes repeated copies of every
        # intermediate bound / alpha). To bound peak memory we chunk along the
        # candidate dimension so each build expands at most ~filter_batch_size
        # rows. Concatenating the per-chunk results in candidate order
        # reproduces the exact same [num_split, num_branches, num_domain] layout
        # that a single full build would have produced.
        rows_per_cand = self.num_branches * num_domain
        cand_per_chunk = max(1, self.filter_batch_size // max(rows_per_cand, 1))
        num_cand_chunks = (num_split + cand_per_chunk - 1) // cand_per_chunk

        print(f'Start filtering... ({num_split} candidates, '
              f'{cand_per_chunk} candidate(s)/chunk, {num_cand_chunks} chunk(s))')

        ret_lbs = []
        iterations_bak = arguments.Config['solver']['beta-crown']['iteration']
        arguments.Config['solver']['beta-crown']['iteration'] = iterations
        for c in tqdm.tqdm(range(num_cand_chunks)):
            c0 = c * cand_per_chunk
            c1 = min((c + 1) * cand_per_chunk, num_split)
            # Slice the candidate-major decision/point tensors for this chunk.
            sub_split = {
                'decision': decision_list[c0 * num_domain:c1 * num_domain],
                'points': (points_all[c0 * num_domain:c1 * num_domain]
                           if points_all is not None else None),
            }
            # Rebuild the (un-expanded) arg dict from the original per-domain
            # tensors each chunk; build_history_and_set_bounds reassigns the
            # top-level keys with freshly repeated tensors and never mutates the
            # originals, so this is safe to repeat.
            args_update_bounds = {
                'lower_bounds': lb, 'upper_bounds': ub,
                'alphas': domains['alphas'], 'cs': domains['cs'],
                'thresholds': domains.get('thresholds', None)
            }
            if self.filter_beta:
                args_update_bounds.update({
                    'betas': domains['betas'],
                    'history': domains['history']
                })
            self.net.build_history_and_set_bounds(
                args_update_bounds, sub_split, mode='breadth')

            # The expanded chunk may still exceed filter_batch_size when a single
            # candidate's expansion (num_branches * num_domain) is large; keep
            # sub-batching the update_bounds call as before.
            chunk_total = args_update_bounds['cs'].shape[0]
            num_batches = (
                chunk_total + self.filter_batch_size - 1
            ) // self.filter_batch_size
            for i in range(num_batches):
                args_update_bounds_ = self._take_filter_batch(args_update_bounds, i)
                ret_lbs_ = self.net.update_bounds(
                    copy.deepcopy(args_update_bounds_),
                    shortcut=True, beta=self.filter_beta, beta_bias=True,
                    stop_criterion_func=stop_criterion_batch_any(args_update_bounds_['thresholds']),
                    multi_spec_keep_func=multi_spec_keep_func_all)
                ret_lbs.append(ret_lbs_.detach())
        arguments.Config['solver']['beta-crown']['iteration'] = iterations_bak
        ret_lbs = torch.concat(ret_lbs, dim=0)
        return ret_lbs

    def _take_filter_batch(self, args_update_bounds, i):
        args_update_bounds_ = {
            'lower_bounds': {
                k: v[i*self.filter_batch_size:(i+1)*self.filter_batch_size]
                for k, v in args_update_bounds['lower_bounds'].items()},
            'upper_bounds': {
                k: v[i*self.filter_batch_size:(i+1)*self.filter_batch_size]
                for k, v in args_update_bounds['upper_bounds'].items()}
        }
        for k in ['cs', 'thresholds']:
            args_update_bounds_[k] = args_update_bounds[k][
                i*self.filter_batch_size:(i+1)*self.filter_batch_size]
        if self.filter_beta:
            for k in ['betas', 'history']:
                args_update_bounds_[k] = (args_update_bounds[k][
                    i*self.filter_batch_size:(i+1)*self.filter_batch_size])
        args_update_bounds_['alphas'] = {
            k: {kk: vv[:, :, i*self.filter_batch_size:(i+1)*self.filter_batch_size]
                for kk, vv in v.items()}
            for k, v in args_update_bounds['alphas'].items()
        }
        return args_update_bounds_

    def _filter(self, domains, layers, indices, points, verbose=False):
        filter_start_time = time.time()
        decisions = self.format_decisions(layers, indices, points)

        ret_lbs = self._compute_actual_bounds(domains, decisions)

        kfsb_scores = []
        # [branching_candidates, num_branches, num_domains]
        branching_candidates = layers.shape[1]
        scores = (
            ret_lbs.view(branching_candidates, self.num_branches,
                         -1, ret_lbs.shape[-1]) - domains['thresholds']
        ).amax(dim=-1)

        if self.filter_clamp:
            scores = scores.clamp(max=0)
        kfsb_scores = self.reduce_op(scores, dim=1)
        if not isinstance(kfsb_scores, torch.Tensor):
            kfsb_scores = kfsb_scores.values
        kfsb_choice = kfsb_scores.argmax(dim=0)
        print('kfsb choice (first 10):', kfsb_choice[:10])

        layers = torch.gather(layers, index=kfsb_choice.unsqueeze(-1), dim=1)
        indices = torch.gather(indices, index=kfsb_choice.unsqueeze(-1), dim=1)
        kfsb_choice = kfsb_choice.unsqueeze(-1).unsqueeze(-1).repeat(
            1, 1, self.num_branches - 1)
        if points is not None:
            points = torch.gather(points, index=kfsb_choice, dim=1)
        if verbose:
            lb_old = domains['lower_bounds'][self.net.final_name]
            previous_best = (lb_old-domains['thresholds']).amax(dim=-1).max()
            previous_worst = (lb_old-domains['thresholds']).amax(dim=-1).min()
            new_worst = kfsb_scores.max(dim=0).values.min()
            print('Previous best:', previous_best)
            print('Previous worst:', previous_worst)
            print('New worst:', new_worst)
        print('Filtering time:', time.time() - filter_start_time)
        return layers, indices, points

    def compute_branching_scores(self, node, domains, branching_point_method=None):
        lb_ori = domains['lower_bounds'][node.name]
        ub_ori = domains['upper_bounds'][node.name]

        if branching_point_method is None:
            branching_point_method = self.branching_point_method

        if branching_point_method == 'uniform':
            points = self._get_uniform_branching_points(
                lb_ori, ub_ori, self.num_branches)
        elif branching_point_method.startswith('opt'):
            points = self._get_optimized_branching_points(node, domains)
            if points is None:
                # Optimized branching points are not supported or not needed
                # Fall back to uniform branching points
                points = self._get_uniform_branching_points(
                    lb_ori, ub_ori, self.num_branches)
        else:
            raise NameError(branching_point_method)

        return self.compute_scores_with_points(node, domains, points)

    def compute_scores_with_points(self, node, domains, points):
        name = node.name
        lb, ub = domains['lower_bounds'], domains['upper_bounds']
        lb_ori, ub_ori = lb[name], ub[name]

        for n in self.net.net.nodes():
            if hasattr(n, 'opt_stage'):
                n.opt_stage = None

        start_nodes = [act[0] for act in self.net.split_activations[name]]

        # Special cases for now
        if len(start_nodes) == 1:
            start_node = start_nodes[0]
            if isinstance(start_node, (BoundRelu, BoundSign, BoundSignMerge, BoundMul)):
                # For ReLU or LeakyReLU, always branch at 0.
                mask_unstable = torch.logical_and(lb_ori < 0, ub_ori > 0)
                points[mask_unstable, :] = 0
            elif isinstance(start_node, BoundMultiPiecewiseNonlinear):
                offset = self.model.get_forward_value(start_node.inputs[2])
                mask = (lb_ori.unsqueeze(-1) < offset) & (ub_ori.unsqueeze(-1) > offset)
                mask_cumsum = mask.cumsum(dim=-1)
                index = (mask_cumsum[:, :, -1] + 1) // 2
                take = mask & (mask_cumsum == index.unsqueeze(-1))
                assert take.sum(dim=-1).max() <= 1
                points = (take * offset).sum(dim=-1)
                points = torch.min(ub_ori, torch.max(lb_ori, points))
                points = points.unsqueeze(-1)

        global_lb = domains['lower_bounds'][self.net.final_name]
        margin_before = (global_lb - domains['thresholds']).unsqueeze(1)

        if self.method == 'babsr-like':
            return self.babsr.compute_heuristic(
                node, points, domains, margin_before)
        else:
            return self._fast_heuristic(
                node, points, domains, margin_before)

    def _fast_heuristic(self, node, points, domains, margin_before):
        name = node.name
        lAs = domains['lAs']
        lb, ub = domains['lower_bounds'], domains['upper_bounds']
        lb_ori, ub_ori = lb[name], ub[name]
        start_nodes = [act[0] for act in self.net.split_activations[name]]

        A_before, bound_before, unstable_idx = self._fast_backward_propagation(
            lAs, lb, ub, node, start_nodes)
        dim_output, batch_size, num_neurons = bound_before.shape
        assert isinstance(self.roots[0], BoundInput)
        x_new = expand_batch(self.net.x, batch_size)
        set_roots(self.roots, x_new, A_before)
        # (batch_size, dim_output)
        bound_from_A = self.model.backward_concretize(
            batch_size, dim_output,
            torch.zeros((batch_size, dim_output), device=bound_before.device))[0]
        # (batch_size, num_neurons, dim_output)
        bound_before = bound_from_A.unsqueeze(1) + bound_before.permute(1, 2, 0)

        margin_afters = []
        for i in range(self.num_branches):
            lb_branched = lb_ori if i == 0 else points[..., i - 1]
            ub_branched = ub_ori if i + 1 == self.num_branches else points[..., i]

            lb_ = {k: lb_branched if k == name else v
                   for k, v in lb.items()}
            ub_ = {k: ub_branched if k == name else v
                   for k, v in ub.items()}

            A_after, bound_after, _ = self._fast_backward_propagation(
                lAs, lb_, ub_, node, start_nodes)
            # A_before: (dim_output, batch_size, num_neurons, dim_input)
            diff_A = A_after - A_before
            A_ = A_before.sum(dim=2, keepdim=True) + diff_A
            # (dim_output * num_neurons, batch_size, dim_input)
            self.roots[0].lA = A_.transpose(1, 2).reshape(
                -1, batch_size, A_after.shape[-1])
            # (batch_size, dim_output * num_neurons)
            bound_after = bound_after.transpose(
                1, 2).reshape(-1, batch_size).transpose(0, 1)
            # (batch_size, dim_output, num_neurons)
            bound_after = self.model.backward_concretize(
                bound_after.shape[0], bound_after.shape[1], bound_after)[0]
            # (batch_size, num_neurons, dim_output)
            bound_after = bound_after.reshape(
                batch_size, dim_output, num_neurons).transpose(1, 2)
            # (batch_size, dim_output, num_neurons)
            bound_delta = bound_after - bound_before
            margin_after_ = margin_before + bound_delta
            margin_afters.append(margin_after_)

        margin_after = torch.concat(margin_afters).reshape(
            -1, *margin_afters[0].shape)

        ret = {
            'points': points.flatten(1, -2),
            'margin_after': margin_after,
        }

        margin_after_reduced = self.reduce_op(margin_after, dim=0)
        if not isinstance(margin_after_reduced, torch.Tensor):
            margin_after_reduced = margin_after_reduced.values

        def _unfold_margin_after(margin, unstable_idx):
            margin_full = torch.zeros(
                margin.shape[0], *node.output_shape[1:],
                margin.shape[-1], device=margin.device)
            if isinstance(unstable_idx, torch.Tensor):
                margin_full[:, unstable_idx, :] = margin
            else:
                margin_full[:, unstable_idx[0],
                            unstable_idx[1], unstable_idx[2], :] = margin
            return margin_full.reshape(
                margin_full.shape[0], -1,  margin_full.shape[-1])

        if unstable_idx is not None:
            margin_after_reduced = _unfold_margin_after(
                margin_after_reduced, unstable_idx)

        scores = self.reduce_op(margin_after_reduced - margin_before, dim=-1)
        if not isinstance(scores, torch.Tensor):
            scores = scores.values
        ret['scores'] = scores

        return ret

    def _fast_backward_propagation(self, lAs, lb, ub, branched_node, start_nodes):
        A_root = None
        bound = None
        unstable_idx = None
        for node in start_nodes:
            if node.name not in lAs:
                continue
            lA = lAs[node.name].transpose(0, 1)
            for i in node.requires_input_bounds:
                inp = node.inputs[i]
                inp.lower, inp.upper = lb[inp.name], ub[inp.name]
            if not isinstance(node, (BoundActivation,
                                     BoundOptimizableActivation)):
                raise NotImplementedError
            with torch.no_grad():
                A, lower_b, _ = node.bound_backward(
                    lA, None, *node.inputs,
                    start_node=self.model[self.model.final_name], reduce_bias=False)
            for i, node_pre in enumerate(node.inputs):
                if node_pre != branched_node:
                    continue
                bound_ = lower_b[i] if isinstance(lower_b, tuple) else lower_b
                if bound_.shape[2:] != branched_node.output_shape[1:]:
                    print('Error: incorrect shapes in the branching heuristic.')
                    print('It may be because that _fast_backward_propagation has '
                          f'not been supported for {node} yet')
                    print('Please debug:')
                    import pdb; pdb.set_trace()

                def maybe_convert_A(A):
                    if isinstance(A, torch.Tensor):
                        return A
                    else:
                        return A.to_matrix(self.roots[0].output_shape)

                A_saved = self.net.A_saved[node_pre.name][self.model.input_name[0]]
                lA_next = maybe_convert_A(A_saved['lA'])
                uA_next = maybe_convert_A(A_saved['uA'])
                lbias = A_saved['lbias']
                ubias = A_saved['ubias']
                lA_next = lA_next[:1]
                uA_next = uA_next[:1]
                lbias = lbias[:1]
                ubias = ubias[:1]
                lA_next = lA_next.reshape(lA_next.shape[1], -1)
                uA_next = uA_next.reshape(uA_next.shape[0], uA_next.shape[1], -1)
                lbias = lbias.flatten() if lbias is not None else None
                ubias = ubias.flatten() if ubias is not None else None
                A_ = A[i][0]

                if A_saved['unstable_idx'] is not None:
                    assert unstable_idx is None
                    unstable_idx = A_saved['unstable_idx']
                    if isinstance(A_saved['unstable_idx'], torch.Tensor):
                        A_ = A_[:, :, A_saved['unstable_idx']]
                        assert A_saved['unstable_idx'].max()<bound_.shape[2]
                        bound_ = bound_[:, :, A_saved['unstable_idx']]
                    else:
                        A_ = A_[:, :,
                                A_saved['unstable_idx'][0],
                                A_saved['unstable_idx'][1],
                                A_saved['unstable_idx'][2]]
                        assert A_saved['unstable_idx'][0].max()<bound_.shape[2]
                        assert A_saved['unstable_idx'][1].max()<bound_.shape[3]
                        assert A_saved['unstable_idx'][2].max()<bound_.shape[4]
                        bound_ = bound_[:, :, A_saved['unstable_idx'][0],
                                        A_saved['unstable_idx'][1],
                                        A_saved['unstable_idx'][2]]

                A_ = A_.reshape(A_.shape[0], A_.shape[1], -1)
                bound_ = bound_.reshape(bound_.shape[0], bound_.shape[1], -1)

                if lbias is not None:
                    bound_  = bound_ + (A_.clamp(min=0) * lbias
                                        + A_.clamp(max=0) * ubias)

                A_ = A_.unsqueeze(-1)
                A_root_ = A_.clamp(min=0) * lA_next + A_.clamp(max=0) * uA_next
                if A_root is None:
                    A_root = A_root_
                else:
                    assert A_root.shape == A_root_.shape
                    A_root += A_root_

                if bound is None:
                    bound = bound_
                else:
                    bound += bound_

        if bound.ndim < 3:
            breakpoint()
        return A_root, bound, unstable_idx

    def _get_optimized_branching_points(self, node, domains):
        points = self.bp_opt.get_branching_points(
            node,
            lower_bounds=domains['lower_bounds'],
            upper_bounds=domains['upper_bounds'],
        )
        return points
