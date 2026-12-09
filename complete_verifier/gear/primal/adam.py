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
"""GEAR's adaptive clipped Adam; other callers retain the master update."""
import math
import torch
from attack.attack_utils import AdamClipping as MasterAdamClipping


class AdamClipping(MasterAdamClipping):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8,
                 weight_decay=0, amsgrad=False, lr_vec=None):
        # lr can be a float, 0-dimensional tensor, or a vector tensor
        if (  isinstance(lr, float)
                or (isinstance(lr, torch.Tensor) and lr.ndim==0)
            ):
            if not 0.0 <= lr:
                raise ValueError("Invalid learning rate: {}".format(lr))
        elif not 0.0 <= lr.any():
            raise ValueError("Invalid learning rate: {}".format(lr.min()))
        if not 0.0 <= eps:
            raise ValueError("Invalid epsilon value: {}".format(eps))
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError("Invalid beta parameter at index 0: {}".format(betas[0]))
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError("Invalid beta parameter at index 1: {}".format(betas[1]))
        if not 0.0 <= weight_decay:
            raise ValueError("Invalid weight_decay value: {}".format(weight_decay))
        defaults = dict(lr=lr, betas=betas, eps=eps,
                        weight_decay=weight_decay, amsgrad=amsgrad, lr_vec=lr_vec)
        torch.optim.Optimizer.__init__(self, params, defaults)

    @staticmethod
    @torch.no_grad()
    def _clip_update(exp_avg: torch.Tensor, denom: torch.Tensor, step_size: float,
                     clipping_step_eps, lower_limit: torch.Tensor,
                     upper_limit: torch.Tensor, p: torch.Tensor):
        """Apply Adam update with element-wise clipping and projection.

        This is a TRUE Adam-PGD: the update direction uses Adam's adaptive
        scaling (exp_avg / denom), and we clip the per-element step size
        before projecting onto the box constraint.

        Args:
            exp_avg: First moment estimate.
            denom: Denominator (sqrt of second moment + eps, bias corrected).
            step_size: Base step size (lr / bias_correction1).
            clipping_step_eps: Element-wise max step size (typically epsilon / num_steps).
            lower_limit: Lower bound for box constraint.
            upper_limit: Upper bound for box constraint.
            p: Parameter tensor (will be updated in-place).
        """
        # Compute the TRUE Adam update direction with adaptive scaling
        adam_update = exp_avg / denom * step_size

        # Element-wise clipping: limit step magnitude without destroying direction
        # This preserves Adam's per-coordinate learning rates unlike sign()*eps
        if isinstance(clipping_step_eps, torch.Tensor):
            # A per-domain epsilon needs the restart axis inserted to line up
            # with adam_update; a scalar lr or an already-matching lr_vec
            # broadcasts right-aligned on its own.
            if clipping_step_eps.ndim >= 2 and clipping_step_eps.ndim == adam_update.ndim - 1:
                clipping_step_eps = clipping_step_eps.unsqueeze(2)

        # Clamp each element's update magnitude, preserving sign and relative scaling
        clipped_update = adam_update.clamp(min=-clipping_step_eps, max=clipping_step_eps)

        # Apply the update (gradient ascent)
        d = p.data + clipped_update

        # Project onto box constraint
        d = d.clamp(min=lower_limit, max=upper_limit)
        p.copy_(d)

    @torch.no_grad()
    def step(self, clipping=None, lower_limit=None, upper_limit=None, sign=None, closure=None):
        """Performs a single optimization step.

        Arguments:
            closure (callable, optional): A closure that reevaluates the model
                and returns the loss.
        """
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        # Currently we only deal with 1 parameter group.
        assert len(self.param_groups) == 1
        for group in self.param_groups:
            for i, p in enumerate(group['params']):
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError('Adam does not support sparse gradients, please consider SparseAdam instead')
                amsgrad = group['amsgrad']

                state = self.state[p]

                # State initialization
                if len(state) == 0:
                    state['step'] = 0
                    # Exponential moving average of gradient values
                    state['exp_avg'] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    # Exponential moving average of squared gradient values
                    state['exp_avg_sq'] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    if amsgrad:
                        # Maintains max of all exp. moving avg. of sq. grad. values
                        state['max_exp_avg_sq'] = torch.zeros_like(p, memory_format=torch.preserve_format)

                exp_avg, exp_avg_sq = state['exp_avg'], state['exp_avg_sq']
                if amsgrad:
                    max_exp_avg_sq = state['max_exp_avg_sq']
                beta1, beta2 = group['betas']

                state['step'] += 1
                bias_correction1 = 1 - beta1 ** state['step']
                bias_correction2 = 1 - beta2 ** state['step']

                if group['weight_decay'] != 0:
                    grad = grad.add(p, alpha=group['weight_decay'])

                # Decay the first and second moment running average coefficient
                exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                if amsgrad:
                    # Maintains the maximum of all 2nd moment running avg. till now
                    torch.max(max_exp_avg_sq, exp_avg_sq, out=max_exp_avg_sq)
                    # Use the max. for normalizing running avg. of gradient
                    denom = (max_exp_avg_sq.sqrt() / math.sqrt(bias_correction2)).add_(group['eps'])
                else:
                    denom = (exp_avg_sq.sqrt() / math.sqrt(bias_correction2)).add_(group['eps'])

                step_size = group['lr'] / bias_correction1

                if clipping:
                    assert sign == 1  # gradient ascent for adversarial attacks.
                    # Use raw lr for clipping epsilon, NOT bias-corrected step_size.
                    # This prevents early-iteration explosion where step_size = lr / 0.1 = 10*lr
                    clipping_step_eps = group.get("lr_vec", None)
                    if clipping_step_eps is None:
                        clipping_step_eps = group['lr']  # Raw lr, not step_size
                    # Note: step_size (which includes bias correction) is still used
                    # for the Adam update magnitude inside _clip_update
                    self._clip_update(exp_avg, denom, step_size, clipping_step_eps, lower_limit, upper_limit, p)
                else:
                    # No clipping. Original Adam update.
                    p.addcdiv_(exp_avg, denom, value=-step_size)

        return loss
