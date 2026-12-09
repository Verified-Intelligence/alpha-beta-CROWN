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
from input_split.clip import _in_depth_volume_metrics, concretize_bounds, check_lbias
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

import torch
from torch import Tensor
from typing import Tuple, Optional, Union

import arguments
from gear.problem.input_constraints import (
    normalize_input_linear_constraints,
)
from gear.bab.utils import bound_thresholds
from gear.relaxation.rounding import box_center_radius, box_rounding_error, finite_abs

log_underflow = torch.log(torch.tensor([torch.finfo(torch.float64).tiny], dtype=torch.float64)).item()


def _underflow(t: Tensor, n: int) -> float:
    """Absolute rounding allowance of (n+16) elementwise products/sums in the subnormal range: each is below half
    the smallest subnormal (tiny*eps); the relative margins do not cover it. Below one ulp of any normal value."""
    fi = torch.finfo(t.dtype)
    return (n + 16) * fi.tiny * fi.eps


def _concretize_error(lA: Tensor, x_L: Tensor, x_U: Tensor, lbias: Tensor) -> Tensor:
    """Bound on the rounding error of concretize_bounds. box_rounding_error is (n+16)*4 eps * M with
    M = |A| max|x| + |bias|; this evaluation is two n-term dot products, a sum and the rounding of
    xhat/eps, i.e. below (n+4) eps/2 * M, so (n+4) eps * M has 2x slack and keeps clipped boxes close
    to the plain computation."""
    n = lA.shape[-1]
    return box_rounding_error(lA, x_L, x_U, lbias) * ((n + 4) / (4 * (n + 16))) + _underflow(lA, n)


def _clip_main_fn(x_L: Tensor, x_U: Tensor, lA:Tensor, lbias: Union[Tensor, None], thresholds: Tensor, dm_lb: Tensor,
                  num_iters: int, is_lower: int, dm_lb_err: Union[Tensor, None] = None,
)->Tuple[Tensor, Tensor]:
    """

    The main clipping algorithm. Applies constraints one at a time in order to use a closed-form solution that can
    potentially clip off axis-aligned regions of the input box.

    :param x_L:         The lower bound on the inputs of the subdomains
    :param x_U:         The upper bound on the inputs of the subdomains
    :param lA:          CROWN lA for subdomains
    :param lbias:       CROWN lbias for subdomains
    :param thresholds:  The specification threshold where dom_lb > thresholds implies the subdomain is verified
    :param dm_lb:       The lower bound on the outputs of the domains
    :param num_iters:   Number of times to perform clipping as this may potentially improve clipping. Requires
                        lbias to be given.
    :param is_lower:    If set to true, we are currently lower bounding the network output, else we are upper
    :param dm_lb_err:   Rounding error already made in the given dm_lb (batch, num_spec); 0 if None.
    :return:            The new x_L, x_U. Every candidate bound is rounded outward and widened by the rounding error
                        of its own formula, so no exactly feasible point is removed.
    """
    sign = 1 if is_lower else -1
    batches, num_spec, _ = lA.shape
    # adds singleton dimension so that we can later broadcast multiplication/addition/subtraction operations along
    # this dimension
    thresholds = thresholds.reshape(batches, num_spec, 1)
    dm_lb = dm_lb.reshape(batches, num_spec, 1)
    for i in range(num_iters):
        previous_L, previous_U = x_L, x_U
        # The order in which the constraints are applied affect clipping. We can repeatedly perform clipping to
        # take advantage of this sequential dependency.
        xhat, eps = box_center_radius(x_L, x_U)
        if i > 0:
            # after each clip, we need to update the domain lower bound
            dm_lb = concretize_bounds(xhat, eps, lA, lbias, is_lower).reshape(batches, num_spec, 1)
            dm_lb_err = _concretize_error(lA, x_L, x_U, lbias)

        # Solve for x across all batches, all specifications, and all input dimensions; The following three lines greatly
        # simplify and parallelize an operation that naively require 3 nested for-loops.
        eop = 'bsn,bn->bsn'  # specify multiplication broadcasting
        concrete_minus_one = dm_lb - torch.einsum(eop, lA, xhat) + sign * torch.einsum(eop, lA.abs(), eps)
        # Error of the numerator: xhat, eps, two products, three add/sub are each below eps_mach/2 of
        # the magnitude of the terms involved, so 4 eps_mach * magnitude encloses them (2x slack).
        numerator = thresholds - concrete_minus_one
        magnitude = (finite_abs(thresholds) + finite_abs(dm_lb) + finite_abs(torch.einsum(eop, lA, xhat))
                     + finite_abs(torch.einsum(eop, lA.abs(), eps)))
        num_err = magnitude * (4 * torch.finfo(magnitude.dtype).eps) + _underflow(magnitude, lA.shape[-1])
        if dm_lb_err is not None:      # the plane value dm_lb itself is only known to dm_lb_err
            num_err = num_err + dm_lb_err.reshape(batches, num_spec, 1)
        finite = torch.isfinite(numerator)
        num_lo = torch.where(finite, numerator - num_err, numerator)
        num_hi = torch.where(finite, numerator + num_err, numerator)
        q_lo, q_hi = num_lo / lA, num_hi / lA
        # Division rounds to nearest: step one ulp outward on each side.
        inf = torch.full_like(q_hi, torch.inf)
        curr_x_U = torch.nextafter(torch.maximum(q_lo, q_hi), inf)
        curr_x_L = torch.nextafter(torch.minimum(q_lo, q_hi), -inf)
        # concrete_minus_one and curr_x: (b=batch, s=num_spec, n=input_dim)

        # Sort solutions appropriately
        x_U_candidates = torch.where(lA > 0, curr_x_U, torch.inf)
        x_L_candidates = torch.where(lA < 0, curr_x_L, -torch.inf)

        # Update new_x_U(L)
        usable = torch.isfinite(dm_lb).flatten(1).all(1).unsqueeze(1)
        x_U = torch.min(x_U_candidates.amin(dim=1), x_U)
        x_L = torch.max(x_L_candidates.amax(dim=1), x_L)

        x_L = torch.where(usable, x_L, previous_L)
        x_U = torch.where(usable, x_U, previous_U)

    return x_L, x_U


def _append_base_input_constraints(
    x_L: Tensor,
    x_U: Tensor,
    lA: Tensor,
    lbias: Optional[Tensor],
    thresholds: Tensor,
    dm_lb: Optional[Tensor],
    base_input_linear_constraints: Optional[Tuple[Tensor, Tensor]],
) -> Tuple[Tensor, Optional[Tensor], Tensor, Optional[Tensor]]:
    """Append problem-side input constraints A x <= b as extra clip rows."""
    if base_input_linear_constraints is None:
        return lA, lbias, thresholds, dm_lb

    base_A, base_b = base_input_linear_constraints
    if base_A.shape[1] == 0:
        return lA, lbias, thresholds, dm_lb

    batch_size = x_L.shape[0]
    base_lbias = torch.zeros(
        (batch_size, base_A.shape[1]),
        device=x_L.device,
        dtype=lA.dtype,
    )
    xhat = (x_U + x_L) / 2
    eps = (x_U - x_L) / 2
    base_dm_lb = concretize_bounds(xhat, eps, base_A, base_lbias, is_lower=True)

    lA = torch.cat([lA, base_A], dim=1)
    thresholds = torch.cat([thresholds, base_b], dim=1)
    lbias = base_lbias if lbias is None else torch.cat([lbias, base_lbias], dim=1)
    dm_lb = base_dm_lb if dm_lb is None else torch.cat([dm_lb, base_dm_lb], dim=1)
    return lA, lbias, thresholds, dm_lb


def _slice_constraints(
    constraints: Optional[Tuple[Tensor, Tensor]],
    mask: Tensor,
) -> Optional[Tuple[Tensor, Tensor]]:
    if constraints is None:
        return None
    return constraints[0][mask], constraints[1][mask]

def clip_domains(
        x_L: Tensor,
        x_U: Tensor,
        thresholds: Tensor,
        lA: Tensor,
        lbias: Tensor,
        dm_lb: Optional[Tensor] = None,
        is_lower: bool = True,
        num_iters: int = 1,
        calculate_volume: bool = False,
        base_input_linear_constraints: Optional[Tuple[Tensor, Tensor]] = None,
        base_input_constraints: Optional[Tuple[Tensor, Tensor]] = None,
        domain_constraints: Optional[Tuple[Tensor, Tensor]] = None,
        rowpool=None,
) -> Tuple[Tensor, Tensor]:
    """
    Takes a batch of subdomains and shrinks along dimensions to remove verified portions of the input domain
    to remove redundancy and allow for more effective splits. Domains already verified before clipping are
    represented as empty input boxes in the returned tensors.
    @param x_L:                 The lower bound on the inputs of the subdomains
    @param x_U:                 The upper bound on the inputs of the subdomains
    @param thresholds:          The specification threshold where dom_lb > thresholds implies the subdomain is verified
    @param lA:                  CROWN lA for subdomains
    @param dm_lb:               The lower bound on the outputs of the domains
    @param lbias:               CROWN lbias for subdomains. Needed to concretize dm_lb if dm_lb is not given/incorrect
    @param is_lower:            If set to true, we are currently lower bounding the network output, else we are upper
    @param num_iters:           Number of times to perform clipping as this may potentially improve clipping. Requires
                                lbias to be given
    @param base_input_linear_constraints:
                                Optional original problem constraints A x <= b appended as extra clip rows.
    @param rowpool:             The instance's RowPool (solving mode): the constraint rows are clipped at its relaxed
                                thresholds. None: `thresholds` are used as given.
    @return:                    The new x_L, x_U
    """
    # save original shapes
    x_L_shape = x_L.shape
    x_U_shape = x_U.shape
    # Get initial variables and correct views
    lA = lA.flatten(2)                 # (batch, num_spec, input_dim)
    # lbias shape: (batch, num_spec)
    batches, num_spec, input_dim = lA.shape

    thresholds = thresholds.reshape(batches, -1)
    # Constraint rows are clipped at rhs + constr_viol_tol, the feasibility tolerance the
    # filter and the primal already use (the pool applies it, see RowPool.thresholds);
    # the objective row keeps the raw incumbent. The recursive call below receives the
    # raw thresholds so they are relaxed exactly once.
    thresholds_raw = thresholds
    thresholds = bound_thresholds(rowpool, thresholds)
    if lbias is not None:
        lbias = lbias.reshape(batches, -1)
    if dm_lb is not None:
        dm_lb = dm_lb.reshape(batches, -1)

    x_L = x_L.clone().view(batches, input_dim) # (batch, input_dim)
    x_U = x_U.clone().view(batches, input_dim) # (batch, input_dim)
    original_x_L = x_L.clone()         # (batch, input_dim)
    original_x_U = x_U.clone()         # (batch, input_dim)

    normalized_base_input_linear_constraints = normalize_input_linear_constraints(
        base_input_linear_constraints,
        batch_size=batches,
        input_shape=(input_dim,),
        device=x_L.device,
        dtype=lA.dtype,
    )

    if (rowpool is not None and getattr(rowpool, 'derived_cut_registry', None) is not None
            and arguments.Config['solver']['nlp'].get('input_cutoff_cuts', False)):
        derived = rowpool.derived_cut_view(x_L, x_U, thresholds_raw[:, 0])
        if derived is not None:
            if normalized_base_input_linear_constraints is None:
                normalized_base_input_linear_constraints = derived
            else:
                normalized_base_input_linear_constraints = tuple(
                    torch.cat((old, new), dim=1)
                    for old, new in zip(normalized_base_input_linear_constraints, derived))
            base_input_linear_constraints = normalized_base_input_linear_constraints

    # The rows as given: a recursive call appends the base constraints itself.
    lA_given, lbias_given, dm_lb_given = lA, lbias, dm_lb
    if base_input_linear_constraints is not None:
        if not is_lower:
            raise ValueError(
                "base_input_linear_constraints are only supported for lower-bound relaxed clipping."
            )
        lA, lbias, thresholds, dm_lb = _append_base_input_constraints(
            x_L,
            x_U,
            lA,
            lbias,
            thresholds,
            dm_lb,
            normalized_base_input_linear_constraints,
        )
        num_spec = lA.shape[1]

    # A +inf threshold is an inactive row (no incumbent yet): it can neither certify
    # (dm_lb > inf) nor clip ((inf - c) / a is an infinite candidate), so it must not
    # disable clipping on the other rows.
    supplied_dm_lb = dm_lb
    if lbias is not None:
        xhat, eps = box_center_radius(x_L, x_U)
        dm_lb = concretize_bounds(xhat, eps, lA, lbias, is_lower) # (batch, num_spec)
    elif dm_lb is None:
        # if lbias is not given, we cannot concretize dm_lb, so we assume it is already correct
        assert lbias is not None, "lbias must be given if dm_lb is not given"

    finite_mask = (torch.isfinite(lA).all(dim=(1, 2))
                   & (torch.isfinite(thresholds) | torch.isposinf(thresholds)).all(dim=1))
    if lbias is not None:
        finite_mask = finite_mask & torch.isfinite(lbias).all(dim=1)
    if dm_lb is not None:
        finite_mask = finite_mask & torch.isfinite(dm_lb).all(dim=1)
    if supplied_dm_lb is not None:
        finite_mask = finite_mask & torch.isfinite(supplied_dm_lb).all(dim=1)
    if not finite_mask.all():
        num_skipped = (~finite_mask).sum().item()
        print(
            f"Domain clipping: skipping {num_skipped}/{batches} domains due to non-finite clipping data."
        )
        if not finite_mask.any():
            return x_L.view(x_L_shape), x_U.view(x_U_shape)
        clipped_x_L, clipped_x_U = clip_domains(
            x_L[finite_mask],
            x_U[finite_mask],
            thresholds_raw[finite_mask],
            lA_given[finite_mask],
            lbias_given[finite_mask] if lbias_given is not None else None,
            dm_lb=dm_lb_given[finite_mask] if dm_lb_given is not None else None,
            is_lower=is_lower,
            num_iters=num_iters,
            calculate_volume=calculate_volume,
            base_input_linear_constraints=_slice_constraints(
                normalized_base_input_linear_constraints, finite_mask
            ),
            rowpool=rowpool,
        )
        x_L[finite_mask] = clipped_x_L.view(-1, input_dim)
        x_U[finite_mask] = clipped_x_U.view(-1, input_dim)
        return x_L.view(x_L_shape), x_U.view(x_U_shape)


    dm_lb_err = None
    certified_lb = dm_lb
    if lbias is not None:
        # a domain is emptied only when the lb clears the threshold by the library's standard margin
        certified_lb = dm_lb - box_rounding_error(lA, x_L, x_U, lbias) - _underflow(lA, lA.shape[-1])  # (batch, num_spec)
        dm_lb_err = _concretize_error(lA, x_L, x_U, lbias)
    certified_mask = (certified_lb > thresholds).any(1)
    num_verified = certified_mask.sum().item()
    unresolved_mask = torch.logical_not(certified_mask)
    num_unverified = batches - num_verified

    # A certified domain has no region left to search, so encode it directly as
    # an empty input box for domain-list filtering. Do not rely on
    # _clip_main_fn to make it empty: zero affine coefficients cannot shrink
    # the box, and finite-precision rounding can leave a boundary point even
    # when the relevant coefficient is nonzero.
    if num_verified:
        certified_x_U = x_U[certified_mask, 0]
        x_L[certified_mask, 0] = torch.nextafter(
            certified_x_U, torch.full_like(certified_x_U, torch.inf))

    if num_unverified == 0:
        print(
            f"All {batches} domains are already verified; "
            "returning empty input boxes.")
        return x_L.view(x_L_shape), x_U.view(x_U_shape)

    # Avoid gather/scatter overhead on the common path where every domain still
    # needs clipping. Mixed batches only clip their unresolved residuals.
    if num_verified == 0:
        x_L, x_U = _clip_main_fn(
            x_L, x_U, lA, lbias, thresholds, dm_lb, num_iters, is_lower, dm_lb_err)
    else:
        unresolved_lbias = (
            lbias[unresolved_mask] if lbias is not None else None)
        x_L[unresolved_mask], x_U[unresolved_mask] = _clip_main_fn(
            x_L[unresolved_mask], x_U[unresolved_mask],
            lA[unresolved_mask], unresolved_lbias,
            thresholds[unresolved_mask], dm_lb[unresolved_mask],
            num_iters, is_lower,
            None if dm_lb_err is None else dm_lb_err[unresolved_mask])

    # Extract domains that were unresolved before clipping for statistics.
    unresolved_x_L = x_L[unresolved_mask]
    unresolved_x_U = x_U[unresolved_mask]
    original_unresolved_x_L = original_x_L[unresolved_mask]
    original_unresolved_x_U = original_x_U[unresolved_mask]
    # Each true entry selects a nonempty residual for optional volume metrics.
    volume_mask = unresolved_mask

    # on these unverified domains, calculate the number of domains that became verified after clipping
    # (this scenario is only possible if there are at least 2 constraints, otherwise it will always be 0)
    if num_spec > 1:
        clipped_empty_mask = (unresolved_x_L > unresolved_x_U).any(1)
        shrunken_and_verified = clipped_empty_mask.sum().item()
        if calculate_volume:
            # Volume metrics include only domains with a nonempty residual box.
            volume_mask = unresolved_mask.clone()
            volume_mask[unresolved_mask] = torch.logical_not(
                clipped_empty_mask)
    else:
        shrunken_and_verified = 0

    # on these unverified domains, calculate the number that were clipped along any dimension
    num_shrunken = torch.logical_or(
        (unresolved_x_L > original_unresolved_x_L).any(1),
        (unresolved_x_U < original_unresolved_x_U).any(1)).sum(0).item()

    shrunken_str = (f"Domain clipping ({num_iters} iterations): shrunken {num_shrunken}/{num_unverified} "
                    f"({100 * (num_shrunken / num_unverified):.2f}%), ")
    batch_str = (f"Of {batches} batches, {num_verified} were verified before clipping, {num_shrunken} domains "
                 f"were shrunken, and {shrunken_and_verified} were shrunken and additionally verified.")
    domain_str = shrunken_str + batch_str
    if not arguments.Config["solving"]["solving_mode"]:
        print(domain_str)

    if calculate_volume:
        if volume_mask.sum() > 0:
            # calculate the total volume of this batch of subdomains before and after clipping
            _in_depth_volume_metrics(
                original_x_L, original_x_U, x_L, x_U,
                volume_mask, lA, thresholds, dm_lb, is_lower)
        else:
            print(f"Domain clipping (input dim {input_dim}, spec dim {num_spec}): No volume calculations to perform; "
                  f"Some (potentially none) domains were verified before clipping, but all domains became verified "
                  f"after clipping.")

    return x_L.view(x_L_shape), x_U.view(x_U_shape)


def deconstruct_bias(
    x_L: Tensor,
    x_U: Tensor,
    A: Optional[Tensor],
    dm_ob: Tensor,
    is_lower: bool = True,
) -> Optional[Tensor]:
    """
    Deconstructs the bias parameter given the A matrix and domain lower/upper bounds.
    :param x_L:         Domain input lower bound
    :param x_U:         Domain input upper bound
    :param A:           Hyperplane coefficients
    :param dm_ob:       Domain output lower/upper bounds
    :param is_lower:    If true, these parameters are for the domain lower bound, else upper bound.
    :return:
    """
    if A is None:
        return None
    sign = 1 if is_lower else -1  # sign based on if the network was being lower/upper bounded
    A = A.flatten(2) # (batch, num_spec, in_dim)
    xhat_vect = ((x_U + x_L) / 2).flatten(1).unsqueeze(2) # (batch, in_dim, 1)
    eps_vect = ((x_U - x_L) / 2).flatten(1).unsqueeze(2) # (batch, in_dim, 1)
    dm_ob_vect = dm_ob.unsqueeze(2) # (batch, num_spec, 1)
    bias = dm_ob_vect - (A.bmm(xhat_vect) - sign*A.abs().bmm(eps_vect))
    return bias.squeeze(2) # (batch, num_spec)
