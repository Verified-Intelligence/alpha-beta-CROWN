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
"""Minimize (x0 - 1)^2 + (x1 - .5)^2 over [-2, 2]^2 under x0 + x1 <= 1 with GEARSolver.

Run from complete_verifier:  python -m gear.example
GEAR works in float64: build the constraints and call the solver under float64 as below.
"""
import torch

from api import ConfigBuilder, IOConstraints, input_vars, output_vars
from gear.solver import GEARSolver


class Model(torch.nn.Module):
    def forward(self, x):
        return torch.stack([(x[:, 0] - 1) ** 2 + (x[:, 1] - .5) ** 2, x[:, 0] + x[:, 1] - 1], 1)


def main():
    torch.set_default_dtype(torch.float64)
    x, y = input_vars(2), output_vars(2)
    constraints = IOConstraints(input_vars=x, output_vars=y, input_constraint=(x >= -2.) & (x <= 2.),
                                output_constraint=y[1] > 0)    # the property; the feasible region is y1 <= 0
    config = ConfigBuilder.from_defaults().set('general/device', 'cpu')
    result = GEARSolver(Model(), x, y, config=config).minimize(y[0], constraints)
    print(result.status, result.primal_value, result.stats['dual_bound'], result.x_best)


if __name__ == '__main__':
    main()
