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
"""GEARSolver: master's ABCrownSolver whose minimize() and maximize() run GEAR's global solver."""
from __future__ import annotations

import copy
import math
import time
from typing import Any, Mapping

import torch

import api
from api import ABCrownSolver, LinearExpr, OptimizeResult, VariableVector, VerificationSpec
from gear import entry


def _explicit(config: Mapping[str, Any], base: Mapping[str, Any]) -> dict:
    """The leaves of `config` that differ from, or are absent in, `base`."""
    out = {}
    for key, value in config.items():
        if isinstance(value, Mapping) and isinstance(base.get(key), Mapping):
            sub = _explicit(value, base[key])
            if sub:
                out[key] = sub
        elif key not in base or base[key] != value:
            out[key] = copy.deepcopy(value)
    return out


def _objective_row(objective: Any, width: int) -> tuple[torch.Tensor, float]:
    """(row, constant) of a scalar linear expression of output variables, in float64."""
    if isinstance(objective, VariableVector):
        if objective.size != 1:
            raise ValueError('The objective must be a scalar expression of the output variables.')
        objective = objective[0]
    if not isinstance(objective, LinearExpr):
        raise TypeError('The objective must be a linear expression of the output variables.')
    row = torch.zeros(width, dtype=torch.float64)
    for (kind, index), coefficient in objective.coeffs.items():
        if kind != 'output':
            raise ValueError('The objective must not contain input variables.')
        if not 0 <= index < width:
            raise ValueError(f'The objective uses output {index}; the model has {width} outputs.')
        row[index] += coefficient
    offset = float(objective.constant)
    if not torch.isfinite(row).all() or not math.isfinite(offset):
        raise ValueError('GEARSolver requires a finite objective.')
    return row, offset


class GEARSolver(ABCrownSolver):
    """Solve min or max of a scalar objective of the outputs of a torch model over an input box, one
    region of output rows C y <= rhs, and optional input rows A x <= b, with GEAR's global solver.

    The constructor and the constraint formats are master's, so `output_constraint` is the property to
    verify and the solver searches its complement, the feasible region. The region must be one box and
    one conjunction of output rows C y <= rhs: the property must be one strict comparison or an OR of
    them (their complement is the conjunction), and a property that is an AND of comparisons, several
    clauses or several input boxes is rejected with a ValueError before any solve. To state the region
    directly, give its complement as the property. The input rows are the constructor keyword
    `input_linear_constraints=(A, b)`, meaning A @ x.flatten() <= b. `return_bound_history=True` and
    graphs that are not a torch.nn.Module are rejected as well; the budget is bab/timeout or
    bab/override_timeout.

    Configuration. GEAR runs with master's defaults, GEAR's schema and gear.yaml, and then the leaves of
    `config` that differ from master's defaults. Edge case: a leaf set to master's own default value
    does not override gear.yaml, because it is indistinguishable from an unset leaf.

    Precision. GEAR works in float64 and so does the objective row built here. Master builds the rows of
    the output constraints in float32, so a comparison such as y[1] > 0.1 is held with float32's
    rounding even under torch.set_default_dtype(torch.float64); give rows that must be exact as a
    VerificationSpec or as {'lower', 'upper', 'clauses'} built under float64.

    Result. Incumbents satisfy the configured feasibility tolerance. `status`
    is 'optimal' (the search closed its gap with an incumbent), 'infeasible' (closed with no
    incumbent point), 'feasible' (an incumbent without a closed gap) or 'infeasible_or_no_solution'; `success` is
    true when a point was found; `primal_value` and `x_best` are the incumbent in the caller's objective
    and input shape. `stats['dual_bound']` is the certified bound in the caller's sense (a lower bound for
    minimize, an upper bound for maximize; -inf or +inf when none was certified); the stats also hold
    `direction`, `gap`, `elapsed`, `nodes` and the entry's own status as `gear_status`.
    """

    def __init__(self, *args: Any, input_linear_constraints: Any = None, **kwargs: Any) -> None:
        self.input_linear_constraints = input_linear_constraints
        super().__init__(*args, **kwargs)

    def minimize(self, objective: Any = None, constraints: Any = None,
                 return_bound_history: bool = False) -> OptimizeResult:
        return self._optimize(objective, constraints, 1.0, return_bound_history)

    def maximize(self, objective: Any = None, constraints: Any = None,
                 return_bound_history: bool = False) -> OptimizeResult:
        return self._optimize(objective, constraints, -1.0, return_bound_history)

    def _optimize(self, objective: Any, constraints: Any, sign: float, history: bool) -> OptimizeResult:
        if history:
            raise ValueError('GEARSolver reports the certified bound in stats["dual_bound"]; '
                             'return_bound_history is not supported.')
        if not isinstance(self.computing_graph, torch.nn.Module):
            raise TypeError('GEARSolver needs the model as a torch.nn.Module.')
        if constraints is not None:
            self.constraint = self.spec = self._normalize_constraint(constraints)
        spec = self.constraint
        if spec is None:
            raise ValueError('constraints must be provided in constructor or minimize()/maximize().')
        if spec.num_inputs != 1 or len(spec.clauses[0]) > 1:
            raise ValueError('GEARSolver solves one input box and one conjunction of output rows, the '
                             'complement of the property: the property must be one strict comparison or an '
                             'OR of them.')
        if objective is None:
            if self.output_vars is None:
                raise ValueError('objective must be provided when solver has no output_vars.')
            if self.output_vars.size != 1:
                raise ValueError('objective is ambiguous when output_vars has more than one element; '
                                 'please provide a scalar objective expression.')
            objective = self.output_vars[0]
        width = self.output_vars.size if self.output_vars is not None else spec.output_spec.num_outputs
        if width is None:
            raise ValueError('The number of outputs is unknown: pass output_vars to the solver.')
        row, offset = _objective_row(objective, width)

        first = torch.zeros(width, dtype=torch.float64)
        first[0] = 1.0
        identity = sign > 0 and bool((row == first).all())      # output 0 already is the objective
        if identity:
            model, shift = self.computing_graph, 0
        else:
            model, shift = api._ObjectiveOutputWrapper(self.computing_graph, sign * row), 1
        if identity and spec.output_spec.num_outputs == width:
            canonical = spec
        else:
            clauses = [[(torch.cat([torch.zeros(C.shape[0], shift, dtype=C.dtype), C], 1), rhs)
                        for C, rhs in spec.clauses[0]]]
            canonical = VerificationSpec(
                input_spec=VerificationSpec.InputSpec(spec.lower, spec.upper),
                output_spec=VerificationSpec.OutputSpec(clauses, num_outputs=width + shift))
        overrides = _explicit(self.config, api.default_config())
        api._deep_update(overrides, {'solving': {'is_maximization': sign < 0}})

        start = time.time()
        result = entry.solve(model, canonical, config=overrides,
                             input_linear_constraints=self.input_linear_constraints)
        outcome = result.stats['gear']
        primal, dual, x = outcome.get('P', math.inf), outcome.get('D', -math.inf), outcome.get('x')
        found = math.isfinite(primal) and x is not None
        if result.status == 'verified':
            if found:
                status = 'optimal'
            elif x is None and primal == math.inf:
                status = 'infeasible'
            else:
                status = 'infeasible_or_no_solution'
        else:
            status = 'feasible' if found else 'infeasible_or_no_solution'
        bab = result.stats.get('bab')
        nodes = int(bab[0][2]) if bab else None
        dual_bound = sign * dual + offset
        if offset and math.isfinite(dual):
            # Translate the certified endpoint toward the enclosing direction.
            dual_bound = math.nextafter(dual_bound, -sign * math.inf)
        return OptimizeResult(
            status=status, success=found,
            primal_value=sign * primal + offset if found else None,
            x_best=x.reshape(spec.lower.shape[1:]).clone() if found else None,
            solver='gear',
            stats=dict(direction='minimize' if sign > 0 else 'maximize', dual_bound=dual_bound,
                       gap=abs(primal - dual) if found and math.isfinite(dual) else math.inf,
                       elapsed=time.time() - start, nodes=nodes, gear_status=result.status))
