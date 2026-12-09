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
"""GEAR's verifier entry points and the five accepted verifier hooks."""
from __future__ import annotations

import copy
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from functools import wraps
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple, Union
import warnings
import torch

import arguments
from api import ABCrownSolver, VerificationSpec
from specifications import vnnlibHandler, BatchedSpecs
from auto_LiRPA import BoundedTensor
from auto_LiRPA.perturbations import PerturbationLpNorm
from utils import pad_list_of_input_to_tensor
from gear.problem.input_constraints import (
    normalize_input_linear_constraints, input_constraints_to_standard_form,
    repeat_interleave_input_constraints,
)
from gear.bab.utils import relax_input_constraints
from gear.relaxation.constrained import ConstrainedBox
from gear.problem.spec_batching import compute_bounds_in_spec_batches


_run_spec_handler = ContextVar('gear_spec_handler', default=None)
_entry_depth = ContextVar('gear_entry_depth', default=0)
_run_outcome = ContextVar('gear_run_outcome', default=None)
DEFAULT_YAML = Path(__file__).resolve().parent / 'configs/gear.yaml'


def record_outcome(**values):
    """Keep the run's final certified values for solve(); a no-op outside it.

    P and D are the final primal and dual values in the solver's minimization
    sense; x is the incumbent's coordinates.
    """
    outcome = _run_outcome.get()
    if outcome is not None:
        outcome.update({key: value if key == 'x' else float(torch.as_tensor(value).reshape(-1)[0])
                        for key, value in values.items()})


@contextmanager
def activated():
    """The outermost entry owns activation and finally cleanup.

    Like master ABCROWN, each run seeds Python/NumPy/Torch from general.seed
    and leaves RNG state in place, including deferred accelerator seeds.
    """
    from gear import schema
    schema.register(arguments.Config)
    from gear.runtime_state import snapshot, restore
    outermost = _entry_depth.get() == 0
    state = snapshot() if outermost else None
    token = _run_spec_handler.set(None) if outermost else None
    depth_token = _entry_depth.set(_entry_depth.get() + 1)
    try:
        with arguments.Config.activated('gear') if outermost else nullcontext():
            yield
    finally:
        if outermost:
            _run_spec_handler.reset(token)
        _entry_depth.reset(depth_token)
        if outermost:
            restore(state)


def gear_run(method):
    @wraps(method)
    def run(*args, **kwargs):
        with activated():
            if args and isinstance(args[0], Solver):
                from gear.options import effective_config, validate_config
                validate_config(effective_config(args[0].config))
            return method(*args, **kwargs)
    return run


class _StructuralConstraintOutputWrapper(torch.nn.Module):
    """Append shared input linear constraints as explicit model outputs."""

    def __init__(
        self,
        base_model: torch.nn.Module,
        constraint_A: torch.Tensor,
        constraint_b: torch.Tensor,
    ) -> None:
        super().__init__()
        self.base_model = base_model
        self.register_buffer("constraint_A", constraint_A.detach().clone())
        self.register_buffer("constraint_b", constraint_b.detach().clone())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_output = self.base_model(x)
        if base_output.ndim != 2:
            raise ValueError("Structural constraint augmentation expects a 2-D model output tensor.")
        x_flat = x.reshape(x.shape[0], -1)
        structural_output = torch.nn.functional.linear(
            x_flat,
            self.constraint_A,
            -self.constraint_b,
        )
        return torch.cat([base_output[:, :1], structural_output, base_output[:, 1:]], dim=1)

    def get_output_dimension(self) -> int:
        if hasattr(self.base_model, "get_output_dimension"):
            base_dim = int(self.base_model.get_output_dimension())
        elif hasattr(self.base_model, "out_features"):
            base_dim = int(self.base_model.out_features)
        else:
            raise AttributeError(
                "Base model does not expose output dimension; implement get_output_dimension()."
            )
        return base_dim + int(self.constraint_A.shape[0])

def _collapse_shared_input_linear_constraints(
    input_linear_constraints: Optional[Tuple[torch.Tensor, torch.Tensor]],
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Return a shared `(A, b)` pair if the batch carries identical input constraints."""
    if input_linear_constraints is None:
        return None
    A, b = input_linear_constraints
    if A.ndim == 2:
        return A, b
    if A.ndim != 3 or b.ndim != 2:
        raise ValueError("input_linear_constraints must be shaped as (m, d)/(B, m, d) and (m,)/(B, m).")
    if A.shape[0] == 1:
        return A[0], b[0]
    if torch.equal(A, A[0:1].expand_as(A)) and torch.equal(b, b[0:1].expand_as(b)):
        return A[0], b[0]
    return None


class SpecHandler(vnnlibHandler):
    """Build constrained roots and preserve the run's raw and relaxed rows."""
    def __init__(self, vnnlib, vnnlib_shape, input_linear_constraints=None):
        self.base_input_linear_constraints = None
        self.base_input_constraints = None
        self._pending_input_constraints = input_linear_constraints
        super().__init__(vnnlib, vnnlib_shape)

    def _set_all_specs(self):
        self._root_bounds_offset = 0
        if hasattr(self, '_pending_input_constraints'):
            rows = self._pending_input_constraints
            del self._pending_input_constraints
            if rows is not None:
                constraint_A, constraint_b = rows
                constraint_A = constraint_A.to(device=self.device, dtype=torch.get_default_dtype())
                constraint_b = constraint_b.to(device=self.device, dtype=torch.get_default_dtype())
                repeats = torch.tensor([len(vnn[1]) for vnn in self.vnnlib],
                                       dtype=torch.int, device=self.device)
                repeated = repeat_interleave_input_constraints((constraint_A, constraint_b), repeats)
                self.base_input_linear_constraints = repeated
                self.base_input_constraints = relax_input_constraints(
                    input_constraints_to_standard_form(repeated))
        return super()._set_all_specs()

    def _pop(self, batch_size):
        """Pop a batch of specs from the VNNLibBatcher."""
        if self.current_index >= self.total_num_or:
            return None  # No more data

        # Update index
        start_idx = self.current_index
        end_idx = min(self.current_index + batch_size, self.total_num_or)
        batch_size = end_idx - start_idx
        self.current_index = end_idx

        # for general Lp norm, eps should be the same for all specs in this batch
        if not self.is_linf_norm:
            assert torch.all(self.eps[start_idx:end_idx] == self.eps[start_idx])

        # slice input
        # [batch_size, *input_shape[1:]]
        batch_x = self.x[start_idx:end_idx].view(self.input_shape)
        batch_data_min = self.data_min[start_idx:end_idx].view(self.input_shape)
        batch_data_max = self.data_max[start_idx:end_idx].view(self.input_shape)

        # Check if data_min and data_max are identical in this batch
        same_x_range = ((batch_data_min == batch_data_min[0:1]).all() and
                        (batch_data_max == batch_data_max[0:1]).all())
        # If the input range is the same, we only need one copy of it.

        # slice c and rhs
        # [batch_size]
        batch_or_spec_size = self.or_spec_size[start_idx:end_idx]
        # [num_spec_in_batch, num_output], [num_spec_in_batch]
        # num_spec_in_batch = sum(batch_num_and)
        batch_c = self.c[self.start_idx_per_or[start_idx]: self.end_idx_per_or[end_idx-1]]
        batch_rhs = self.rhs[self.start_idx_per_or[start_idx]: self.end_idx_per_or[end_idx-1]]

        same_or_spec_size = (batch_or_spec_size == batch_or_spec_size[0]).all()
        if same_or_spec_size:
            # [batch_size, num_and, num_output], [batch_size, num_and]
            batch_c = batch_c.view(batch_size, -1, self.num_output)
            batch_rhs = batch_rhs.view(batch_size, -1)
        else:
            # split c and rhs by or_spec_size to tuples of tensors with different sizes
            batch_c = torch.split(batch_c, batch_or_spec_size.tolist(), dim=0)
            batch_rhs = torch.split(batch_rhs, batch_or_spec_size.tolist(), dim=0)

            # pad c and rhs and convert to tensors
            # we pad c with 0s and rhs with infs to
            # make the padded specs always unverifiable
            # and have no effect on the original specs
            # [batch_size, max_num_and, num_output], [batch_size, max_num_and]
            batch_c = pad_list_of_input_to_tensor(
                batch_c, pad_value=0, pad_dim=0, batch_dim=None, is_orginal_tensor=True, device=self.device
            )
            batch_rhs = pad_list_of_input_to_tensor(
                batch_rhs, pad_value=float("inf"), pad_dim=0, batch_dim=None, is_orginal_tensor=True, device=self.device
            )

        norm = arguments.Config['specification']['norm']
        base_constraints = None
        if self.base_input_constraints is not None:
            base_constraints = (
                self.base_input_constraints[0][start_idx:end_idx],
                self.base_input_constraints[1][start_idx:end_idx],
            )
        if self.is_linf_norm:
            ptb = ConstrainedBox(
                norm=norm,
                x_L=batch_data_min,
                x_U=batch_data_max,
                constraints=base_constraints,
                base_input_linear_constraints=None if self.base_input_linear_constraints is None else (
                    self.base_input_linear_constraints[0][start_idx:end_idx],
                    self.base_input_linear_constraints[1][start_idx:end_idx],
                ),
                base_input_constraints=base_constraints,
            )
        else:
            ptb = ConstrainedBox(
                norm=norm,
                eps=self.eps[start_idx].item(),
                x_L=batch_data_min,
                x_U=batch_data_max,
                constraints=base_constraints,
                base_input_linear_constraints=None if self.base_input_linear_constraints is None else (
                    self.base_input_linear_constraints[0][start_idx:end_idx],
                    self.base_input_linear_constraints[1][start_idx:end_idx],
                ),
                base_input_constraints=base_constraints,
            )
        batch_x = BoundedTensor(batch_x, ptb)

        batched_specs = BatchedSpecs(
            batch_size=batch_c.shape[0],
            x=batch_x,
            c=batch_c,
            rhs=batch_rhs,
            or_spec_size=batch_or_spec_size,
            same_x_range=same_x_range,
            same_or_spec_size=same_or_spec_size,
        )
        if not self.is_linf_norm:
            batched_specs.eps = self.eps[start_idx]

        return batched_specs

    def prune_verified_or_specs(self, unverified_or_mask):
        unverified_or_mask = unverified_or_mask.to(self.device)
        unverified_spec_mask = unverified_or_mask.repeat_interleave(
            self.or_spec_size, dim=0
        )
        # Prune the specifications based on the unverified mask
        self.x = self.x[unverified_or_mask]
        self.data_min = self.data_min[unverified_or_mask]
        self.data_max = self.data_max[unverified_or_mask]
        if not self.is_linf_norm:
            self.eps = self.eps[unverified_or_mask]
        if self.base_input_linear_constraints is not None:
            self.base_input_linear_constraints = (
                self.base_input_linear_constraints[0][unverified_or_mask],
                self.base_input_linear_constraints[1][unverified_or_mask],
            )
        if self.base_input_constraints is not None:
            self.base_input_constraints = (
                self.base_input_constraints[0][unverified_or_mask],
                self.base_input_constraints[1][unverified_or_mask],
            )
        # Nothing verified: keep the (spec rows x outputs) matrix; indexing it with an
        # all-true mask would copy 3.3 GiB on pooling_sppc1stp for the same values.
        if not bool(unverified_spec_mask.all()):
            self.c = self.c[unverified_spec_mask]
            self.rhs = self.rhs[unverified_spec_mask]
        self.or_spec_size = self.or_spec_size[unverified_or_mask]

        # Update total number of OR specs and reset current index
        self.total_num_or = self.x.shape[0]
        self.current_index = 0

        # Update the end and start indices for OR specs
        self.end_idx_per_or = torch.cumsum(self.or_spec_size, dim=0, dtype=torch.int64)
        self.start_idx_per_or = torch.roll(self.end_idx_per_or, 1)
        if self.total_num_or > 0:
            self.start_idx_per_or[0] = 0

        # Update all_specs
        self._set_all_specs()


class Solver(ABCrownSolver):
    """Run the master verifier with GEAR's schema, model and specification hooks."""
    def __init__(self, *args, input_linear_constraints=None, **kwargs):
        self.input_linear_constraints = input_linear_constraints
        super().__init__(*args, **kwargs)
        if self.constraint is not None:
            self._attach_constraint_rows(self.constraint)

    def _attach_constraint_rows(self, spec):
        rows = normalize_input_linear_constraints(
            self.input_linear_constraints, batch_size=spec.input_spec.num_inputs,
            input_shape=spec.input_spec.data_shape, dtype=spec.lower.dtype,
            device=spec.lower.device)
        spec.input_linear_constraints = rows
        return spec

    def _normalize_constraint(self, constraint):
        if isinstance(constraint, Mapping):
            self.input_linear_constraints = constraint.get(
                'input_linear_constraints', self.input_linear_constraints)
        return self._attach_constraint_rows(super()._normalize_constraint(constraint))

    @gear_run
    def solve(self, *args, **kwargs):
        return super().solve(*args, **kwargs)

    @gear_run
    def verify(self, *args, **kwargs):
        return super().verify(*args, **kwargs)

    @gear_run
    def compute_bounds(self, *args, **kwargs):
        return super().compute_bounds(*args, **kwargs)

    def _build_vnnlib_handler(self, constraints):
        handler = SpecHandler(constraints.to_vnnlib(), constraints.input_shape,
                              input_linear_constraints=constraints.input_linear_constraints)
        _run_spec_handler.set(handler)
        return handler

    def _prepare_model(self, device):
        model = super()._prepare_model(device)
        return self._maybe_augment_model_with_structural_constraints(model, self.constraint, device)

    def _prepare_runtime_spec(self) -> VerificationSpec:
        """Build the spec object used by the current solve call."""
        if self.constraint is None:
            raise RuntimeError("constraints must be set before verification.")
        if torch.isnan(self.constraint.lower).any() or torch.isnan(self.constraint.upper).any():
            raise ValueError('Input box endpoints must not contain NaN.')
        runtime_spec = copy.deepcopy(self.constraint)
        if self._should_expand_input_constraints_as_outputs(runtime_spec):
            shared_constraints = _collapse_shared_input_linear_constraints(runtime_spec.input_linear_constraints)
            if shared_constraints is None:
                print("Skipping structural output augmentation: input constraints differ across the batch.")
            else:
                runtime_spec = self._expand_input_constraints_as_outputs(
                    runtime_spec, shared_constraints[0].shape[0]
                )
        self._runtime_spec = runtime_spec
        return runtime_spec

    def _should_expand_input_constraints_as_outputs(self, spec: VerificationSpec) -> bool:
        """Whether runtime proof should expose input constraints as explicit outputs."""
        nlp_cfg = arguments.Config["solver"].get("nlp", {})
        return bool(
            spec.input_linear_constraints is not None
            and nlp_cfg.get("expand_input_constraints_as_outputs", False)
        )

    def _expand_input_constraints_as_outputs(
        self,
        spec: VerificationSpec,
        num_structural_constraints: int,
    ) -> VerificationSpec:
        """Append structural linear constraints to each AND-clause as output rows."""
        new_num_outputs = int(spec.output_spec.num_outputs or 0) + num_structural_constraints
        new_clauses: list[list[Tuple[torch.Tensor, torch.Tensor]]] = []

        for per_input_clauses in spec.clauses:
            augmented_clauses: list[Tuple[torch.Tensor, torch.Tensor]] = []
            for c_tensor, rhs_tensor in per_input_clauses:
                c_tensor = c_tensor.detach().clone()
                rhs_tensor = rhs_tensor.detach().clone()
                shifted = torch.zeros(
                    (c_tensor.shape[0], new_num_outputs),
                    dtype=c_tensor.dtype,
                    device=c_tensor.device,
                )
                shifted[:, :1] = c_tensor[:, :1]
                if c_tensor.shape[1] > 1:
                    shifted[:, 1 + num_structural_constraints:] = c_tensor[:, 1:]

                structural_c = torch.zeros(
                    (num_structural_constraints, new_num_outputs),
                    dtype=c_tensor.dtype,
                    device=c_tensor.device,
                )
                structural_c[
                    torch.arange(num_structural_constraints),
                    1 + torch.arange(num_structural_constraints),
                ] = 1.0
                structural_rhs = torch.zeros(
                    num_structural_constraints,
                    dtype=rhs_tensor.dtype,
                    device=rhs_tensor.device,
                )
                augmented_clauses.append((
                    torch.cat([shifted, structural_c], dim=0),
                    torch.cat([rhs_tensor, structural_rhs], dim=0),
                ))
            new_clauses.append(augmented_clauses)

        result = VerificationSpec(
            input_spec=VerificationSpec.InputSpec(
                spec.lower.detach().clone(),
                spec.upper.detach().clone(),
            ),
            output_spec=VerificationSpec.OutputSpec(new_clauses, num_outputs=new_num_outputs),
        )
        result.input_linear_constraints = spec.input_linear_constraints
        return result

    def _maybe_augment_model_with_structural_constraints(
        self,
        model: torch.nn.Module,
        runtime_spec: VerificationSpec,
        device: str,
    ) -> torch.nn.Module:
        """Wrap the runtime model so structural input constraints become explicit outputs."""
        if not self._should_expand_input_constraints_as_outputs(runtime_spec):
            return model
        shared_constraints = _collapse_shared_input_linear_constraints(runtime_spec.input_linear_constraints)
        if shared_constraints is None:
            return model

        model_dtype = torch.float64 if arguments.Config["general"]["double_fp"] else torch.float32
        for tensor in list(model.parameters()) + list(model.buffers()):
            if tensor.is_floating_point() or tensor.is_complex():
                model_dtype = tensor.dtype
                break

        constraint_A, constraint_b = shared_constraints
        wrapped = _StructuralConstraintOutputWrapper(
            model,
            constraint_A.to(device=device, dtype=model_dtype),
            constraint_b.to(device=device, dtype=model_dtype),
        ).to(device=device, dtype=model_dtype)
        wrapped.eval()
        self._model = wrapped
        return wrapped

def gear_config(overrides=None, yaml_path=None):
    """The effective GEAR configuration: master defaults, GEAR's registered defaults,
    the YAML file (default: configs/gear.yaml), then the caller's nested overrides."""
    import yaml
    from api import _deep_update
    from gear.options import effective_config, merge_yaml_config
    config = effective_config({'general': {'complete_verifier': 'auto'}})
    with open(yaml_path or DEFAULT_YAML) as source:
        merge_yaml_config(config, yaml.safe_load(source) or {})
    _deep_update(config, overrides or {})
    return config


def solve(model, spec, *, input_linear_constraints=None, config=None, yaml_path=None):
    """Minimize model(x)[:, 0] over the one region of `spec` (box and rows C y <= rhs) and
    the optional input rows A x <= b, with the GEAR configuration of gear_config(config, yaml_path).

    The call reads no model or specification files. It returns the master SolveResult; result.stats['gear'] holds
    the final certified primal P, dual D and incumbent x (when found) in minimization sense.
    """
    import arguments
    from gear.options import effective_config, validate_config
    from gear.runtime_state import set_runtime_environment
    with activated():
        merged = gear_config(config, yaml_path)
        validate_config(effective_config(merged))
        set_runtime_environment(merged)
        nlp = merged.get('solver', {}).get('nlp', {})
        if nlp.get('controller', False) and nlp.get('enabled', False):
            from gear.bab.native_lane import prewarm
            prewarm()
        arguments.Config.parse_config([])
        device = merged['general']['device']
        arguments.Config['general']['device'] = device
        if device == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA was requested but is not available.')
        if device == 'cuda':
            # With the bounds on the GPU, torch's CPU work is the local solvers' one-point
            # evaluations of small models, where extra intra-op threads cost more than they
            # compute: at 8 threads a 133-variable Jacobian took 73 ms instead of 4 ms and
            # the root Ipopt of such a model ran out of time; at 1 it converged in 5.9 s.
            torch.set_num_threads(1)
            # MAGMA's batched factorizations allocate their pointer arrays with a raw
            # cudaMalloc and abort the process (assert) when the caching allocator holds the
            # memory: two 699-variable instances died after the root ALM. cuSOLVER takes its
            # workspace from the caching allocator, so a shortage is a catchable OOM.
            torch.backends.cuda.preferred_linalg_library('cusolver')
        outcome = {}
        token = _run_outcome.set(outcome)
        try:
            result = Solver(spec, model, config=merged,
                            input_linear_constraints=input_linear_constraints).solve()
        finally:
            _run_outcome.reset(token)
        result.stats['gear'] = outcome
        return result


def _collect_ibp_reference_bounds(net, batch_x, batch_c):
    reference_interm_bounds = {}
    try:
        net.compute_bounds(
            x=(batch_x,), C=batch_c, method="ibp", bound_upper=False)
    except (AssertionError, ValueError) as exc:
        warnings.warn(
            "IBP enhancement failed; continuing without IBP reference "
            f"bounds: {exc}"
        )
        return reference_interm_bounds

    for node in net.nodes():
        if (node.perturbed
            and isinstance(node.lower, torch.Tensor)
            and isinstance(node.upper, torch.Tensor)):
            reference_interm_bounds[node.name] = (node.lower, node.upper)
    return reference_interm_bounds


def solving_rows(c, rhs):
    if not arguments.Config['solving']['solving_mode']:
        return c, rhs
    assert c.shape[0] == 1, "For now, solving mode does not support multiple OR."
    output_dim = c.shape[2]
    assert rhs.shape[0] == 1 and rhs.shape[1] == c.shape[1], "C and rhs shape do not match!"
    obj_index = arguments.Config['solving']['obj_index']
    assert obj_index < output_dim, "Objective index exceeds range!"
    new_one_hot = torch.zeros((1, 1, output_dim), device=c.device)
    new_one_hot[0, 0, obj_index] = 1
    c = torch.cat((new_one_hot, c), dim=1)
    new_rhs = torch.zeros((1, 1), device=rhs.device)
    rhs = torch.cat((new_rhs, rhs), dim=1)
    rhs[:, 0] = float('inf')
    return c, rhs


def constraint_tolerance(rhs):
    if arguments.Config['solving']['solving_mode']:
        from gear.structure.rowpool import spec_tau
        tau = spec_tau(rhs.shape[-1] + 1)[1:]
        rhs = rhs + torch.tensor(tau).to(rhs)
    return rhs


def root_bounds(lirpa_net, batch_x, batch_c, *, method, return_A, needed_A_dict):
    # Master's legacy batch factories deliberately omit extension fields. Restore
    # GEAR's metadata here, using this run's handler, before either bound pass.
    handler = _run_spec_handler.get()
    if handler is not None and handler.base_input_constraints is not None:
        # BatchHandler visits contiguous OR rows in order. Its native tensor
        # factory drops extension metadata, so mirror that same slice here.
        # A new all_specs (including pruning) resets the cursor.
        start = handler._root_bounds_offset
        count = batch_c.shape[0]
        end = min(start + count, handler.total_num_or)
        def select(rows):
            return tuple(v[start:end].repeat(
                count if v[start:end].shape[0] == 1 else 1,
                *([1] * (v.ndim - 1))).to(batch_x) for v in rows)
        batch_x.ptb.base_input_constraints = select(handler.base_input_constraints)
        batch_x.ptb.base_input_linear_constraints = select(handler.base_input_linear_constraints)
        handler._root_bounds_offset = end % handler.total_num_or
        # GEAR's legacy batch factory carries base metadata but constructs an
        # unconstrained root; the fork consumes these rows at root setup.
    reference_interm_bounds = {}
    input_split = arguments.Config['bab']['branching']['input_split']
    if input_split['enable'] and input_split['ibp_enhancement']:
        reference_interm_bounds = _collect_ibp_reference_bounds(lirpa_net.net, batch_x, batch_c)
    crown = arguments.Config['solver']['crown']
    return compute_bounds_in_spec_batches(
        lirpa_net.net, spec_batch_size=crown.get('spec_batch_size', crown['batch_size']),
        oom_retry=True, x=(batch_x,), C=batch_c, method=method,
        bound_upper=False, return_A=return_A, needed_A_dict=needed_A_dict,
        reference_bounds=reference_interm_bounds)


def _share_spec_matrix(lirpa_model, c):
    """The incomplete verifier's bound model built this same matrix (objective row on top
    of the specs) for its own bound computations; hold one copy of the (spec rows x
    outputs) matrix, 3.3 GiB on pooling_sppc1stp, not two."""
    shared = getattr(lirpa_model, "c", None)
    if (torch.is_tensor(shared) and shared.shape == c.shape and shared.dtype == c.dtype
            and shared.device == c.device and torch.equal(shared, c)):
        return shared
    return c
