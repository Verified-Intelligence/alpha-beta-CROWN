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
"""GEAR constrained concretization, intentionally pinned separately from master."""
import torch
import time
import warnings
import numpy as np
from torch import Tensor
from math import floor, ceil
from auto_LiRPA.utils import eyeC
from auto_LiRPA.perturbations import PerturbationLpNorm
from auto_LiRPA.patches import Patches, patches_to_matrix
from auto_LiRPA.concretize_func import construct_constraints, _dist_rearrange, _solve_dual_var
from gear.util.torch_utils import select_rows
from .rounding import affine_box_bounds, box_center_radius, box_rounding_error, outward, widen_bound

MAX_CONSTRAINT_ROWS = None
FUSED_SWEEP = False


def _box_bound(lower, upper, objective, sign):
    """Enclose the objective on the original endpoints, in batch/spec order."""
    lower = lower.flatten(1) if lower.ndim > 1 else lower.unsqueeze(-1)
    upper = upper.flatten(1) if upper.ndim > 1 else upper.unsqueeze(-1)
    if isinstance(objective, eyeC):
        return (lower if sign == -1 else upper).unsqueeze(-1)
    bounds = affine_box_bounds(objective, 0., lower, upper)
    return bounds[0 if sign == -1 else 1].unsqueeze(-1)


def _finite_constraints(A, b):
    """Represent an unavailable affine constraint as a redundant row."""
    valid = torch.isfinite(A).all(-1) & torch.isfinite(b)
    return torch.where(valid.unsqueeze(-1), A, 0.), torch.where(valid, b, -1.)


def _sort_out_constraints(A, b, x0, epsilon):
    """Classify only rows with an available outward enclosure."""
    lower, upper = affine_box_bounds(
        A, b, (x0 - epsilon).squeeze(-1), (x0 + epsilon).squeeze(-1))
    infeasible = (lower > 0).any(1)
    return (infeasible if infeasible.any() else None), (upper <= 0).all(1)

def _disable_fused_sweep(exc):
    global FUSED_SWEEP
    FUSED_SWEEP = False
    warnings.warn(f"Fused constrained-concretization kernel failed ({exc!r}); "
                  "using the PyTorch sweep for the rest of the run.")

def drop_redundant_constraints(constr_A, constr_b, epsilon, x0=None, max_rows=None):
    r"""
    Remove the constraints that hold on the whole box x0 +- epsilon.

    A row a^T x + b <= 0 whose maximum over the box, a^T x0 + b + |a|^T epsilon, is <= 0
    never binds: `_solve_dual_var` gives it beta = 0, so dropping it changes no bound, and
    it stays redundant on every sub-box. With many output specs nearly all rows are like
    this (KS50: 1676 of 1677), and the sequential dual sweep spent almost all its time on
    them. Each batch keeps its other rows in their original order, and batches with fewer
    of them are padded with some of their own redundant rows, which stay inert.

    Args:
        constr_A (Tensor): Shape (B, N_constr, X).
        constr_b (Tensor): Shape (B, N_constr). Already centred (b + A x0) when x0 is None.
        epsilon (Tensor): Shape (B, X, 1).
        x0 (Tensor, optional): Shape (B, X, 1).

        max_rows (int, optional): keep at most this many binding rows per batch, those
            with the largest worst-case value over the box (the most binding), in their
            original order.

    Returns:
        The kept (constr_A, constr_b), with the same batch size and at most N_constr rows.
    """
    if constr_A.shape[0] == 0 or constr_A.shape[1] == 0:
        return constr_A, constr_b
    max_val = constr_b + torch.einsum('bkx,bxo->bk', constr_A.abs(), epsilon)
    if x0 is not None:
        max_val = max_val + torch.einsum('bkx,bxo->bk', constr_A, x0)
    redundant = max_val <= 0     # a NaN row is kept, as before
    n_keep = max(int((~redundant).sum(1).max()), 1)
    if max_rows is not None and n_keep > max_rows:
        score = torch.where(redundant, torch.full_like(max_val, -torch.inf),
                            torch.nan_to_num(max_val, nan=torch.inf))
        order = score.topk(max_rows, dim=1).indices.sort(dim=1).values
        return (constr_A.gather(1, order.unsqueeze(-1).expand(-1, -1, constr_A.shape[-1])),
                constr_b.gather(1, order))
    if n_keep == constr_A.shape[1]:
        return constr_A, constr_b
    order = redundant.to(torch.uint8).argsort(dim=1, stable=True)[:, :n_keep]
    return (constr_A.gather(1, order.unsqueeze(-1).expand(-1, -1, constr_A.shape[-1])),
            constr_b.gather(1, order))

def sort_out_constr_batches(x_L, x_U, constraints, rearrange_constraints=False, no_return_inf=False,
                            discard_abnormal=False):
    r"""
    Filter and preprocess input batches based on constraint feasibility.

    This function examines which input regions
        1) has no intersection with one of the constraints.
        2) is fully covered by the all the constraints.

    It also optionally rearranges constraint order for better numerical behavior,
    and keeps original `(A, b)` rows until the solve precision is known.
    Here x0 means the centroid of the input region, that is x0 = (x_L + x_U) / 2.

    Args:
        x_L (Tensor): Lower bound of input box, shape (B, *).
        x_U (Tensor): Upper bound of input box, shape (B, *).
        constraints (Tuple[Tensor, Tensor] or None):
            A tuple `(A, b)` representing per-batch linear constraints.
            - `A`: shape (B, N_constr, X)
            - `b`: shape (B, N_constr)
            If None or empty, the function returns early.
        rearrange_constraints (bool):
            Whether to rearrange constraints for better solver performance. Default: False.
        no_return_inf (bool):
            If True, infeasible batches will be excluded from `active_indices`.
            Otherwise, infeasible batches are still marked active. Default: False.
        discard_abnormal (bool):
            Retained for caller compatibility. Nonfinite affine proposals are
            always replaced by redundant rows, for every constraint index.

    Returns:
        constraints (Optional[Tuple[Tensor, Tensor]]):
            Filtered and reshaped original constraint tuple `(A, b)` for active batches only.
            - `A`: shape (B_active, N_constr, X)
            - `b`: shape (B_active, N_constr)
            If all batches are fully covered, returns None.

        sorted_out_batches (dict): Diagnostic and filtering info with keys:
            - 'infeasible_batches' (BoolTensor): Shape (B,), True if batch has no feasible region.
                                                 If all the elements are False, it would be None. This would save space and time.
            - 'fully_covered' (BoolTensor): Shape (B,), True if batch is completely covered by constraints.
            - 'active_indices' (LongTensor): Indices of batches that are neither fully covered nor infeasible.
    """
    sorted_out_batches = None
    if constraints is None or constraints[0] is None or constraints[0].numel() == 0:
        return None, sorted_out_batches

    # Input bounds and constraints may come from different calculation stages.
    # Promote them once before the first matrix multiplication.
    assert x_L is not None and x_U is not None, "If constrained concretize is enabled, x_L and x_U cannot be None!"
    constraints_A, constraints_b = constraints
    calculation_dtype = torch.promote_types(x_L.dtype, x_U.dtype)
    calculation_dtype = torch.promote_types(
        calculation_dtype, constraints_A.dtype)
    calculation_dtype = torch.promote_types(
        calculation_dtype, constraints_b.dtype)
    calculation_dtype = torch.promote_types(calculation_dtype, torch.float32)
    x_L = x_L.to(dtype=calculation_dtype)
    x_U = x_U.to(dtype=calculation_dtype)
    constraints_A = constraints_A.to(dtype=calculation_dtype)
    constraints_b = constraints_b.to(dtype=calculation_dtype)
    x0, epsilon = box_center_radius(x_L, x_U)
    batch_size = x0.shape[0]
    x_dim = x0[0].numel()
    x0 = x0.view((batch_size, x_dim, 1))                        # shape: (B, X, 1)
    epsilon = epsilon.view((batch_size, x_dim, 1))              # shape: (B, X, 1)

    # Nonfinite planes are unavailable bounds, never infeasibility certificates.
    safe_A, safe_b = _finite_constraints(constraints_A, constraints_b)
    row_lower, row_upper = affine_box_bounds(safe_A, safe_b, x_L.flatten(1), x_U.flatten(1))
    no_intersection = (row_lower > 0).any(1)
    no_intersection = no_intersection if no_intersection.any() else None
    fully_covered = (row_upper <= 0).all(1)
    if fully_covered.all():
        print("All the added constraints fully cover the input space. No need to apply constraints .")
        return None, sorted_out_batches
    sorted_out_batches = {}
    sorted_out_batches["infeasible_batches"] = no_intersection
    # If there's no infeasible batch, simply set it to be None.
    # This will provide a shortcut when update the infeasible_batches vector.
    # When batchsize is large and NN model has a lot of perturbed roots, this can save us some time.
    sorted_out_batches["fully_covered"] = fully_covered
    active_mask = ~fully_covered
    if no_intersection is not None and no_return_inf:
        active_mask = ~no_intersection & active_mask
    active_indices = torch.nonzero(active_mask, as_tuple=True)[0]
    sorted_out_batches["active_indices"] = active_indices

    # Now constraints tuple only contains active constraints, shape change: (B, N_Constr, X) -> (B_act, N_constr, X)
    constraints_A = select_rows(constraints_A, active_indices)   # shape: (B_act, N_Constr, X)
    constraints_b = select_rows(constraints_b, active_indices)   # shape: (B_act, N_Constr)
    active_x0 = select_rows(x0, active_indices)
    if rearrange_constraints:
        constraints_A, constraints_b = _dist_rearrange(constraints_A, constraints_b, active_x0)
    # Keep original rows; center them only in this solve's precision.
    constraints = _finite_constraints(constraints_A, constraints_b)

    return constraints, sorted_out_batches

def _chunking_free_memory(device) -> int:
    """Bytes the chunked solver may still allocate on `device`.

    Only host-side bookkeeping is read (torch.cuda.mem_get_info would synchronize the
    device for 20-30 ms). The allocator's cached-but-unused memory alone is not the
    free memory: right after torch.cuda.empty_cache() it is a few MB, every chunk then
    held one or two items, and a call took 2.1 s instead of 0.26 s (B=256, H=200, X=60,
    200 constraints) -- constrained concretization then filled most of the BaB time.
    Like AutoBatchSize, the process is taken to own 90% of the device.
    """
    total = torch.cuda.get_device_properties(device).total_memory
    allocated = torch.cuda.memory_allocated(device)
    reserved = torch.cuda.memory_reserved(device)
    return max(reserved - allocated, int(0.9 * total) - allocated, 0)

def constraints_solving(
    x_L, x_U, objective, constraints, sign=-1.0,
    sorted_out_batches=None, objective_indices=None,
    constraints_enable=True, no_return_inf=False,
    max_chunk_size=None, safety_factor=0.8, solver_memory_factor=2.0,
    timer=None,
    aux_bounds=None,
    x0=None, epsilon=None,
    act_x0=None, act_eps=None,
    use_grad=True
    ):
    r"""
    Normalize operands and dispatch box or constrained concretization.

    - If objective is eyeC or broadcastable (shape[0]=1), uses a vectorized,
        auto-chunked approach.
    - If objective has batch dim matching input (shape[0]=N_batch), uses the
        original approach (repeating inputs, no chunking).

    Solves LP: max / min A_t * x, s.t. A_c * x + b_c <= 0, x_L <= x <= x_U

    Args:
        x_L, x_U (Tensor)               : Input bounds tensors.
        objective (Tensor)              : Target coefficients (Tensor or eyeC).
            - Tensor shape: (1, H, X) or (N_batch, H, X).
            - eyeC: Represents the identity matrix.
        constraints (tuple, optional)   : Active-batch original rows (A_c, b_c) from
                                          sort_out_constr_batches, or None.
        sign (float, optional)          : -1.0 for lower bound, +1.0 for upper bound.
        sorted_out_batches (dict, optional): Dict with pre-filtered batch masks. Please check `sort_out_constr_batches` for more info.
        constraints_enable (bool, optional): Flag for enabling constraints solving, this is set for heuristic hybrid solving, should be True by default.
        no_return_inf (bool, optional)  : Replace infeasible constrained
            objectives with naive box bounds and return an infeasibility mask.
        max_chunk_size, safety_factor, solver_memory_factor: Params for chunking memory.
                max_chunk_size:
                        A hard upper limit on the number of problems to be processed in a single
                        chunk, regardless of available memory. If set to an integer, the
                        auto-calculated chunk size will not exceed this value.
                        Use Case: Prevents the solver from creating a single, massive chunk that
                        could cause system unresponsiveness, even if memory is technically
                        available. Set to None to allow the function to use its own dynamic
                        calculation.
                safety_factor:
                        A float between 0.0 and 1.0 that specifies what fraction of the free
                        GPU memory should be considered "usable" for the calculation. For example,
                        a value of 0.8 means the function will only use 80% of the available
                        free memory as its budget.
                        Use Case: This buffer helps prevent "Out of Memory" (OOM) errors by
                        accounting for memory fragmentation, memory used by other processes, or
                        overhead from the CUDA driver itself. A lower value is safer but may
                        result in smaller chunks and thus slower overall processing.
                solver_memory_factor:
                        A heuristic multiplier used to estimate the memory consumed by the
                        iterative solver loop. The theoretical memory usage is multiplied by
                        this factor to create a more realistic estimate.
                        Use Case: The exact memory allocated for intermediate tensors and
                        computations within the solver can be complex to predict perfectly. This
                        factor provides a "fudge factor" to pad the memory estimation, ensuring
                        that the dynamically created tensors inside the solver loop do not cause
                        an OOM error. Adjust this if you consistently face memory issues during
                        the solver phase.
        objective_indices (Tensor, optional): Indices tensor of shape (N_batch, H_active) indicating
                            which objectives to compute. If None, all are computed.
        timer: Optional Timer object.
        aux_bounds (Tensor, optional)   : When hybrid constraint solving is enbaled, constrains_solving function will be called twice.
                                       For its second run, we will load the result from the first run to save time computing naive results.
        x0, eps (Tensor, optional)      : x0 and epsilon to solve on.
                                    Without these two, we can still compute x0 and eps out of x_L and x_U.
        act_x0, act_eps (Tensor, optional): Active x0 and epsilon to solve on.
        use_grad (bool, optional): If False, the main computation is wrapped in
                                    `torch.no_grad()` for better performance and lower
                                    memory usage. Set to True only when gradients are
                                    required (e.g., for clip during alpha crown). Defaults to True.

    Returns:
        bound (Tensor): Computed bounds (N_batch, H, 1).
        With no_return_inf=True, return (bound, infeasible_batches), where the
        mask has shape (N_batch,) and marks batches found infeasible by this
        call. The mask is None when no new infeasibility is reported, including
        box-only calls. Otherwise, return only the bound tensor.
    """
    if timer: timer.start('init')
    if timer: timer.start("concretize")
    deadline = getattr(timer, 'deadline', None)

    N_batch = x_L.size(0)
    calculation_dtype = torch.promote_types(x_L.dtype, x_U.dtype)
    if isinstance(objective, Tensor):
        calculation_dtype = torch.promote_types(
            calculation_dtype, objective.dtype)
    if constraints is not None:
        # The coefficient dtype participates even for empty or disabled constraints.
        calculation_dtype = torch.promote_types(
            calculation_dtype, constraints[0].dtype)

    calculation_dtype = torch.promote_types(calculation_dtype, torch.float32)
    x_L = x_L.to(dtype=calculation_dtype)
    x_U = x_U.to(dtype=calculation_dtype)
    center, radius = box_center_radius(x_L, x_U)
    epsilon = radius if epsilon is None else epsilon.to(dtype=calculation_dtype)
    x0 = center if x0 is None else x0.to(dtype=calculation_dtype)
    epsilon = epsilon.reshape((N_batch, -1, 1))
    x0 = x0.reshape((N_batch, -1, 1))
    if isinstance(objective, Tensor):
        objective = objective.to(dtype=calculation_dtype)

    assert (act_x0 is None) == (act_eps is None), (
        'act_x0 and act_eps must be provided together')
    if constraints is None or not constraints_enable or constraints[0].numel() == 0:
        bound = _box_bound(x_L, x_U, objective, sign)
        bound = torch.where(torch.isfinite(bound), bound, sign * torch.inf)
        if timer: timer.add('init')
        if timer: timer.add('concretize')
        return (bound, None) if no_return_inf else bound

    if act_x0 is not None:
        act_x0 = act_x0.to(dtype=calculation_dtype)
        act_eps = act_eps.to(dtype=calculation_dtype)
    if aux_bounds is not None:
        aux_bounds = aux_bounds.to(dtype=calculation_dtype)
    # Direct callers also supply original rows; unavailable proposals are inert.
    constraints = _finite_constraints(
        constraints[0].to(dtype=calculation_dtype),
        constraints[1].to(dtype=calculation_dtype),
    )
    return _concretize_constraints(
        x_L, x_U, x0, epsilon, objective, constraints, sign,
        sorted_out_batches=sorted_out_batches,
        objective_indices=objective_indices, no_return_inf=no_return_inf,
        max_chunk_size=max_chunk_size, safety_factor=safety_factor,
        solver_memory_factor=solver_memory_factor, timer=timer,
        aux_bounds=aux_bounds, act_x0=act_x0, act_eps=act_eps,
        use_grad=use_grad, deadline=deadline)


def _concretize_constraints(
        x_L, x_U, x0, epsilon, objective, constraints, sign, *, sorted_out_batches,
        objective_indices, no_return_inf, max_chunk_size, safety_factor,
        solver_memory_factor, timer, aux_bounds, act_x0, act_eps, use_grad,
        deadline=None):
    """Solve enabled nonempty constraints with normalized tensor operands.

    ``constraints=(A_c, b_c)`` contains the active batches. Batch filtering,
    selected objectives, and cached naive bounds use the original batch
    coordinates. Centers and radii have shape ``(B, X, 1)``.
    """
    device = x0.device
    N_batch = x0.size(0)
    calculation_dtype = x0.dtype
    is_eyeC = isinstance(objective, eyeC)
    if sorted_out_batches is None:
        sorted_out_batches = {}
    with torch.set_grad_enabled(use_grad):
        is_broadcastable = False
        is_batch_specific = False
        H = -1 # Hidden dimension
        X = x0.size(1) # Input X dimension
        if is_eyeC:
            is_broadcastable = True
            H = X
            # Internally represent eyeC as identity matrix for broadcastable path.
            objective_tensor = torch.eye(
                X, device=device, dtype=x0.dtype).unsqueeze(0) # Shape (1, X, X)
        else:
            if objective.shape[0] != N_batch:
                # objective comes in shape of (H, X) or (1, H, X).
                # It will be broadcasted to (B, H, X) later.
                # Currently, is_broadcastable is designed for relu-bab, which usually takes much gpu memory,
                # so is_broadcastable is also a control flag for objective chunking.
                is_broadcastable = True
            else:
                # objective comes in shape of (B, H, X).
                is_batch_specific = True
            H = objective.shape[1]
            objective_tensor = objective
            if objective.shape[2] != X: raise ValueError("Objective shape mismatch")

        # --- Constrained Case ---
        # Terms shared by the box bound and the dual sweep of every chunk.
        equation = 'shx,bxo->bho' if is_broadcastable else 'bhx,bxo->bho'
        objective_abs = objective_tensor.abs()
        objective_magnitude = objective_abs
        base_magnitude_all = torch.einsum(equation, objective_magnitude, x0.abs())
        base_term_all = torch.einsum(equation, objective_tensor, x0)        # (N_batch, H, 1)

        # The original endpoints, rather than reconstructed midpoint endpoints,
        # define both the fallback and the retained proof domain.
        naive_bounds_all = (_box_bound(x_L, x_U, objective, sign) if aux_bounds is None
                            else aux_bounds.flatten(1).unsqueeze(-1))
        del objective_abs
        naive_bounds = naive_bounds_all
        final_bounds = naive_bounds.clone()

        # --- Initial Batch Filtering (Common Logic) ---
        infeasible_batches = sorted_out_batches.get("infeasible_batches")
        active_indices = sorted_out_batches.get("active_indices", None)
        if active_indices is None:
            fully_covered = sorted_out_batches.get("fully_covered", torch.zeros(N_batch, dtype=torch.bool, device=device))
            active_batches_mask = ~fully_covered # Batches requiring solver
            if no_return_inf and infeasible_batches is not None:
                active_batches_mask = ~infeasible_batches & active_batches_mask
            active_indices = torch.nonzero(active_batches_mask, as_tuple=True)[0]
        B_act = active_indices.numel() # Number of batches needing the solver.
        if timer: timer.add('init') # Combined timing for setup.

        # --- Early Exit if No Active Batches ---
        if B_act == 0:
            print(f"Constrained concretize: No active batches after filtering.")
            # Ensure non-active parts have naive bounds before returning.
            # (already done above by initializing with naive/inf)
            if timer: timer.add("concretize")
            final_bounds = naive_bounds
            if no_return_inf:
                return final_bounds, infeasible_batches
            else:
                return final_bounds

        constraints_A, constraints_b = constraints
        n_constraints = constraints_A.size(1)

        # --- Dynamic Chunk Size Calculation ---
        if is_batch_specific:
            # If objective is batch-specific, we do not chunk it.
            num_chunks = 1
            final_chunk_size = B_act
        elif torch.device(device).type != 'cuda':
            # GPU memory probing is unavailable on CPU and other devices.
            final_chunk_size = B_act
            if max_chunk_size is not None and max_chunk_size > 0:
                final_chunk_size = min(final_chunk_size, max_chunk_size)
            num_chunks = ceil(B_act / final_chunk_size)
        else:
            # This block dynamically estimates the optimal chunk size to maximize GPU
            # utilization while preventing out-of-memory (OOM) errors.
            calculated_chunk_size = B_act
            usable_mem = _chunking_free_memory(device) * safety_factor
            obj_dtype = calculation_dtype
            dtype_size = torch.finfo(obj_dtype).bits // 8
            mem_constraints_per_item = (n_constraints * X + n_constraints) * dtype_size
            mem_x0eps_per_item = 2 * X * dtype_size
            mem_ori_c_per_item = H * X * dtype_size
            mem_dual_obj_per_item = H * dtype_size
            mem_solver_per_item_bh = H * (X + X + 1 + X + 1) * dtype_size * solver_memory_factor
            mem_masks_temps_per_item = H * 2 # approx
            mem_per_item_est = (mem_constraints_per_item + mem_x0eps_per_item +
                                mem_ori_c_per_item + mem_dual_obj_per_item +
                                mem_solver_per_item_bh + mem_masks_temps_per_item) * 5
            if mem_per_item_est > 0:
                estimated_max_chunk = max(1, floor(usable_mem / mem_per_item_est))
                calculated_chunk_size = min(B_act, estimated_max_chunk)
            if max_chunk_size is not None and max_chunk_size > 0:
                final_chunk_size = min(calculated_chunk_size, max_chunk_size)
            else:
                final_chunk_size = calculated_chunk_size
            final_chunk_size = max(1, final_chunk_size) # Ensure chunk size is at least 1.
            num_chunks = ceil(B_act / final_chunk_size)

        for i_chunk in range(num_chunks):
            if deadline is not None and time.time() >= deadline:
                break       # untouched chunks retain the enclosed box bound
            # --- Handle size and idx for this chunk ---
            chunk_start_idx_rel = i_chunk * final_chunk_size
            chunk_end_idx_rel = min(chunk_start_idx_rel + final_chunk_size, B_act)
            current_chunk_size = chunk_end_idx_rel - chunk_start_idx_rel
            if current_chunk_size == 0: continue
            chunk_indices_abs = active_indices[chunk_start_idx_rel:chunk_end_idx_rel]

            # --- Get matrices for this chunk ---
            constr_A_mat = constraints_A[chunk_start_idx_rel:chunk_end_idx_rel]             # shape (B_act, n_constraints, X)
            constr_b_mat = constraints_b[chunk_start_idx_rel:chunk_end_idx_rel]             # shape (B_act, n_constraints)
            if act_x0 is not None:
                x0_mat = act_x0[chunk_start_idx_rel:chunk_end_idx_rel]
            else:
                x0_mat = x0[chunk_indices_abs]                                              # shape (B_act, X, 1)
            if act_eps is not None:
                eps_mat = act_eps[chunk_start_idx_rel:chunk_end_idx_rel]
            else:
                eps_mat = epsilon[chunk_indices_abs]                                        # shape (B_act, X, 1)
            required = torch.maximum((x0_mat.squeeze(-1) - x_L[chunk_indices_abs].flatten(1)).abs(),
                                     (x_U[chunk_indices_abs].flatten(1) - x0_mat.squeeze(-1)).abs())
            if act_eps is None:
                eps_mat = torch.maximum(eps_mat, outward(required, required, 2, 1).unsqueeze(-1))
            active_center = x0_mat.squeeze(-1)
            constr_d_mat, _ = affine_box_bounds(
                constr_A_mat, constr_b_mat, active_center, active_center)
            constr_A_mat, constr_d_mat = _finite_constraints(constr_A_mat, constr_d_mat)
            constr_A_mat, constr_d_mat = drop_redundant_constraints(
                constr_A_mat, constr_d_mat, eps_mat, max_rows=MAX_CONSTRAINT_ROWS)

            use_fused = FUSED_SWEEP and constr_d_mat.dtype == torch.float64
            if use_fused:
                from gear.relaxation.concretize_triton import fused_sweep_supported, fused_dual_sweep

            if is_broadcastable:
                ori_c_mat = objective_tensor.expand(current_chunk_size, H, X)
            else:
                ori_c_mat = objective_tensor[chunk_indices_abs]                     # shape: (B_act, H, X)

            if objective_indices is not None:                                       # shape: (B, H_act)
                # Select the mask rows corresponding to the active batches in this chunk
                current_objective_indices = objective_indices[chunk_indices_abs]    # shape: (B_act, H_act)
                idx_unsqueeze = current_objective_indices.unsqueeze(-1)             # shape: (B_act, H_act, 1)
                idx_expand = idx_unsqueeze.expand(-1, -1, X)                        # shape: (B_act, H_act, X)
                ori_c_mat = ori_c_mat.gather(index=idx_expand, dim=1)               # shape: (B_act, H_act, X)

            obj_mat = ori_c_mat                                                             # shape (B_act, H_act, X)
            # Initialize dual part and base part
            # Note that the final minimal value is:
            #    objective^T x0 +                                                                base_part
            #    constr_d_0 * beta_0 + constr_d_1 * beta_1 + ... +                               dual_part 1
            #    - ( objective+ constr_a_0 * beta_0 + constr_a_1 * beta_1)^T epsilon             dual_part 2
            if act_x0 is None:
                base_objective_term = base_term_all[chunk_indices_abs].squeeze(-1)
                base_magnitude = base_magnitude_all[chunk_indices_abs].squeeze(-1)
            else:
                # An explicitly supplied active centre may differ from x0.
                base_objective_term = torch.einsum('bhx,bxo->bh', obj_mat, x0_mat)
                base_magnitude = torch.einsum('bhx,bxo->bh', obj_mat.abs(), x0_mat.abs())
            if objective_indices is not None:
                if act_x0 is None:
                    base_objective_term = base_objective_term.gather(1, current_objective_indices)
                    base_magnitude = base_magnitude.gather(1, current_objective_indices)

            # --- Initialize State for Vectorized Loop (Chunk) ---
            if sign == 1.0: # Adjust for minimization problem solved by _solve
                base_objective_term = -base_objective_term

            if use_fused and obj_mat.shape[1] == 0:
                use_fused = False
            if use_fused:
                # Objective selection can change H and therefore BLOCK_H.
                use_fused = fused_sweep_supported(obj_mat, constr_A_mat, eps_mat, True)
            if use_fused:
                try:
                    with torch.no_grad():
                        dual_objective_part, dual_magnitude = fused_dual_sweep(
                            -obj_mat if sign == 1.0 else obj_mat,
                            constr_A_mat, constr_d_mat, eps_mat,
                            return_magnitude=True, deadline=deadline)
                except torch.OutOfMemoryError:
                    raise
                except Exception as exc:  # pylint: disable=broad-except
                    # A kernel that cannot be built for this shape (compiler, registers)
                    # must not end the run: fall back to the PyTorch sweep from now on.
                    _disable_fused_sweep(exc)
                    use_fused = False
            if not use_fused:
                dual_objective_part = torch.zeros_like(base_objective_term)
                dual_magnitude = torch.zeros_like(base_objective_term)
                coefficient_magnitude = (objective_magnitude.expand(current_chunk_size, H, X)
                                         if is_broadcastable else objective_magnitude[chunk_indices_abs])
                if objective_indices is not None:
                    coefficient_magnitude = coefficient_magnitude.gather(1, idx_expand)
                # Only the PyTorch sweep writes the objective. Clone after
                # deriving its error/magnitude so autograd retains the original
                # operands, including when the fused kernel failed.
                obj_mat = obj_mat.clone()
                if sign == 1.0:
                    obj_mat *= -1.0
            # --- Vectorized Constraint Loop (Operating on Chunk) ---
            for k in range(0 if use_fused else constr_A_mat.shape[1]):
                if deadline is not None and time.time() >= deadline:
                    break   # the partial nonnegative multiplier vector is valid
                constr_a_solve = constr_A_mat[:, k, :] # constraint A matrix shape (B_act, X)
                constr_d_solve = constr_d_mat[:, k]    # related bias term   shape (B_act,)
                epsilon_solve = eps_mat                # epsilon             shape (B_act, X)
                object_a_solve = obj_mat               # objective matrix    shape (B_act, H_act, X)

                with torch.no_grad():   # Otherwise, the gradients will mess up the alpha crown optimization.
                    optimal_beta = _solve_dual_var(constr_a_solve, object_a_solve, constr_d_solve, epsilon_solve) # shape (B_act, H_act)

                    # A subnormal update can lose a material term after
                    # multiplication by the box radius. Ignore that proposal.
                    magnitude = constr_a_solve.abs()
                    smallest = magnitude.masked_fill(magnitude == 0, torch.inf).amin(-1)
                    offset = constr_d_solve.abs()
                    smallest = torch.minimum(
                        smallest, offset.masked_fill(offset == 0, torch.inf))
                    underflow = ((optimal_beta > 0) &
                                 (optimal_beta * smallest.unsqueeze(1)
                                  < torch.finfo(optimal_beta.dtype).tiny))
                    optimal_beta = torch.where(
                        torch.isfinite(optimal_beta) & ~underflow, optimal_beta.clamp(min=0), 0.)
                # Accumulation for the parentheses term in dual part 2
                coefficient_update = optimal_beta.unsqueeze(-1) * constr_a_solve.unsqueeze(1)
                obj_mat += coefficient_update    # shape (B_act, H_act, X)
                coefficient_magnitude = coefficient_magnitude + coefficient_update.abs()
                #            (B_act, H_act, 1)          (B_act, 1, X)
                # Accumulation of dual part 1
                dual_objective_part += optimal_beta * constr_d_solve.unsqueeze(1)      # shape (B_act, H_act)
                dual_magnitude = dual_magnitude + (optimal_beta * constr_d_solve.unsqueeze(1)).abs()
                #                     (B_act, H_act)    (B_act, 1)

            # --- End of k loop ---
            # --- Final Objective Calculation for Unfinished Items in Chunk ---
            if not use_fused:
                final_obj_abs = obj_mat.abs() # shape: (B_act, H_act, X)
                final_eps_mat = eps_mat       # shape: (B_act, X, 1)
                final_eps_term = torch.einsum('nhx,nxo->nh', final_obj_abs, final_eps_mat) # shape: (B_act, H_act)
                dual_objective_part -= final_eps_term
                dual_magnitude = dual_magnitude + final_eps_term.abs()
                dual_magnitude = dual_magnitude + torch.einsum(
                    'bhx,bxo->bh', coefficient_magnitude, eps_mat.abs())

            # --- Combine terms and handle mask ---
            final_obj_minimized = base_objective_term + dual_objective_part # shape: (B_act, H_act)
            if sign == 1.0: final_obj_optimal = -final_obj_minimized        # Flip sign back if maximizing.
            else: final_obj_optimal = final_obj_minimized
            final_obj_optimal = outward(final_obj_optimal, base_magnitude + dual_magnitude,
                                        2 * (X + constr_A_mat.shape[1]) + 16, sign)

            # A nonfinite dual evaluation (including either infinity) proves
            # nothing. Fall back per objective to its enclosed box bound.
            # Only the independently enclosed row tests above mark infeasibility.
            fallback = naive_bounds[chunk_indices_abs].squeeze(-1)
            if objective_indices is not None:
                fallback = fallback.gather(1, current_objective_indices)
            final_obj_optimal = torch.where(torch.isfinite(final_obj_optimal), final_obj_optimal, fallback)

            # Put the result of this chunk back into the overall final bounds
            if objective_indices is not None:
                final_bounds_active_chunk = final_bounds[chunk_indices_abs]
                final_bounds_active_chunk.scatter_(dim=1, index=idx_unsqueeze, src=final_obj_optimal.unsqueeze(-1))
                final_bounds[chunk_indices_abs] = final_bounds_active_chunk
            else:
                final_bounds[chunk_indices_abs] = final_obj_optimal.unsqueeze(-1)

        # Both enclosures are sound; rounding margins can otherwise make a
        # zero-multiplier dual sweep weaker than the already enclosed box bound.
        final_bounds = (torch.maximum(final_bounds, naive_bounds_all) if sign == -1
                        else torch.minimum(final_bounds, naive_bounds_all))
        if not no_return_inf and infeasible_batches is not None:
            final_bounds = torch.where(infeasible_batches[:, None, None], -sign * torch.inf, final_bounds)

        if no_return_inf:
            if timer: timer.add("concretize")
            return final_bounds, infeasible_batches
        else:
            if timer: timer.add("concretize")
            return final_bounds


class ConstrainedBox(PerturbationLpNorm):

    def __init__(self, eps=0, norm=np.inf, x_L=None, x_U=None, eps_min=0,
                 constraints=None, rearrange_constraints=False, no_return_inf=False, timer=None,
                 discard_abnormal=False, base_input_linear_constraints=None,
                 base_input_constraints=None):
        super().__init__(eps=eps, norm=norm, x_L=x_L, x_U=x_U, eps_min=eps_min,
                         constraints=None, rearrange_constraints=rearrange_constraints,
                         no_return_inf=no_return_inf, timer=timer)
        self.constraints, self.sorted_out_batches = sort_out_constr_batches(
            x_L, x_U, constraints, rearrange_constraints=rearrange_constraints,
            no_return_inf=no_return_inf, discard_abnormal=discard_abnormal)
        self._constraints_enable = self.constraints is not None and self.constraints[0].numel() != 0
        for name, rows in (('base_input_linear_constraints', base_input_linear_constraints),
                           ('base_input_constraints', base_input_constraints)):
            setattr(self, name, None if rows is None else tuple(
                torch.as_tensor(item).detach().clone() for item in rows))

    def _copy_with_converted_inputs(self, convert):
        if (self.constraints is not None or self.sorted_out_batches is not None
                or self.aux_lb is not None or self.aux_ub is not None
                or self.objective_indices is not None):
            return NotImplemented
        # Endpoints define an explicit box; its center, radius and sparse
        # forward coordinates belong to the target representation.
        box = self.norm == np.inf and self.x_L is not None and self.x_U is not None
        result = ConstrainedBox(
            norm=self.norm, eps=0 if box else convert(self.eps),
            x_L=convert(self.x_L), x_U=convert(self.x_U),
            eps_min=convert(self.eps_min), rearrange_constraints=self.rearrange_constraints,
            no_return_inf=self.no_return_inf, timer=self.timer)
        result.use_grad = self.use_grad
        # The base input constraints belong to the input domain: convert them with it.
        for attr in ('base_input_linear_constraints', 'base_input_constraints'):
            rows = getattr(self, attr)
            if rows is not None:
                setattr(result, attr, tuple(convert(item) for item in rows))
        return result

    def init_sparse_linf(self, x, x_L, x_U):
        linear, center, aux = super().init_sparse_linf(x, x_L, x_U)
        if self.constraints is not None:
            # Sparse coordinates omit the contribution of fixed input values.
            A, b = self.constraints
            active = self.sorted_out_batches['active_indices']
            fixed = linear.lb[active].flatten(1)
            shifted, _ = affine_box_bounds(A, b, fixed, fixed)
            selector = linear.lw[active].flatten(2)
            index = selector.argmax(-1).unsqueeze(1).expand(-1, A.shape[1], -1)
            projected = torch.where(selector.any(-1).unsqueeze(1), A.gather(-1, index), 0.)
            self.constraints_sparse = projected, shifted
        return linear, center, aux

    def add_infeasible_batches(self, infeasible_batches):
        if (self.sparse and self.constraints is not None
                and infeasible_batches is not None and infeasible_batches.any()):
            active = self.sorted_out_batches['active_indices']
            keep = ~infeasible_batches[active]
            if not keep.all():
                self.constraints_sparse = tuple(item[keep] for item in self.constraints_sparse)
        super().add_infeasible_batches(infeasible_batches)

    def concretize_matrix(self, x, A, sign, constraints=None):
        if not isinstance(A, eyeC):
            # Flatten input dimensions while preserving batch and specification.
            A = A.reshape(A.shape[0], A.shape[1], -1)

        if self.norm == np.inf:
            x_L, x_U, _, _ = self.get_input_bounds(x, A)
            if constraints is None:
                constraints = self.get_constraints(A)
            aux_bounds = self.aux_lb if sign == -1.0 else self.aux_ub
            results = constraints_solving(x_L, x_U, A, constraints, sign,
                                        sorted_out_batches=self.sorted_out_batches, objective_indices=self.objective_indices,
                                        constraints_enable=self._constraints_enable, no_return_inf=self.no_return_inf,
                                        timer=self.timer,
                                        aux_bounds=aux_bounds,
                                        use_grad=self._use_grad)

            if self.no_return_inf:
                bound = results[0]
                infeasible_bounds = results[1]
                self.add_infeasible_batches(infeasible_bounds)
            else:
                bound = results
        else:
            x_L, x_U, _, _ = self.get_input_bounds(x, A)
            x = x.reshape(x.shape[0], -1, 1)
            if not isinstance(A, eyeC):
                norms = A.norm(self.dual_norm, -1)
                deviation = norms * self.per_sample_radius(x.shape[0], norms.ndim)
                bound = A.matmul(x) + sign * deviation.unsqueeze(-1)
            else:
                bound = x + sign * self.per_sample_radius(x.shape[0], x.ndim)
            error = box_rounding_error(A, x_L, x_U).unsqueeze(-1)
            bound = widen_bound(bound, error, sign)
        bound = bound.squeeze(-1)
        return bound

    def concretize_patches(self, x, A, sign):
        bound = PerturbationLpNorm.concretize_patches(self, x, A, sign)
        x_L, x_U, _, _ = self.get_input_bounds(x, A)
        error = box_rounding_error(A, x_L, x_U).reshape(bound.shape)
        return widen_bound(bound, error, sign)
