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
"""Face-node classification for GEAR structure analysis."""
from auto_LiRPA.bound_ops import BoundActivation, BoundMul, BoundLinear

def _nonlinear(node):
    """a node whose forward is not affine in its perturbed inputs (it must be a face node of the LP)"""
    if isinstance(node, BoundMul):
        return not node.is_linear_op
    if isinstance(node, BoundLinear):
        return sum(i.perturbed for i in node.inputs[:2]) > 1
    return isinstance(node, BoundActivation)


def face_nodes(net):
    """the face nodes of `net` in net.nodes() order: the perturbed nonlinear nodes (pivot_crown._nonlinear) whose
    face-dual step runs (face_dual.install's predicate less the linear family, which has no faces)"""
    return [node.name for node in net.nodes() if node.perturbed and _nonlinear(node) and not isinstance(node, BoundLinear)]
