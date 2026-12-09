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
"""Unit tests for cuts/infered_cuts.py module.

This module tests the BICCOS (Branch-and-bound Inferred Cuts with Constraint
Strengthening) class and related functions for cut inference in neural network
verification.
"""

import copy
import json
import os
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch
from functools import partial
from itertools import product

import pytest
import torch

# Add complete_verifier to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# =============================================================================
# Pytest Fixtures
# =============================================================================

def setup_test_config():
    """Setup arguments.Config for testing BICCOS."""
    import arguments
    new_config = arguments.ConfigHandler()
    new_config.construct_config_dict(new_config.default_args)
    new_config.file = None
    # Set required config values for BICCOS
    new_config['solver']['batch_size'] = 64
    new_config['solver']['min_batch_size_ratio'] = 0.1
    new_config['solver']['beta-crown']['all_node_split_LP'] = False
    new_config['solver']['beta-crown']['enable_opt_interm_bounds'] = False
    new_config['bab']['timeout'] = 100
    new_config['bab']['max_domains'] = 10000
    new_config['bab']['cut']['enabled'] = True
    new_config['bab']['cut']['bab_cut'] = True
    new_config['bab']['cut']['number_cuts'] = 200
    new_config['bab']['cut']['cplex_cuts'] = False
    new_config['bab']['cut']['patches_cut'] = False
    new_config['bab']['cut']['biccos']['enabled'] = True
    new_config['bab']['cut']['biccos']['max_infer_iter'] = 20
    new_config['bab']['cut']['biccos']['max_domain'] = 10000
    new_config['bab']['cut']['biccos']['drop_ratio'] = 0.5
    new_config['bab']['cut']['biccos']['save_cuts'] = False
    new_config['bab']['cut']['biccos']['heuristic'] = 'neuron_influence_score'
    new_config['bab']['cut']['biccos']['auto_param'] = False
    new_config['bab']['cut']['biccos']['constraint_strengthening'] = True
    new_config['bab']['cut']['biccos']['multi_tree_branching'] = {
        'enabled': False,
        'target_batch_size': 64,
        'keep_n_best_domains': 16,
        'iterations': 10,
        'restore_best_tree': False
    }
    new_config['debug']['sanity_check'] = None
    return new_config


@pytest.fixture
def test_config():
    """Fixture to set up and restore arguments.Config for testing."""
    import arguments
    original_config = arguments.Config
    arguments.Config = setup_test_config()
    yield arguments.Config
    arguments.Config = original_config


@pytest.fixture
def biccos_factory(test_config):
    """Factory fixture for creating BICCOS instances.

    Returns a function that creates BICCOS instances with configurable parameters.
    Supports three modes:
    - 'simple': Only /output layer (default)
    - 'with_relu': Includes /relu_0 and /output layers
    - 'multi_layer': Multiple relu layers with configurable count
    """
    from cuts.infered_cuts import BICCOS

    def _create(batch_size=4, mode='simple', num_layers=2, neurons_per_layer=10) -> BICCOS:
        if mode == 'simple':
            ret = {
                'lower_bounds': {'/output': torch.randn(batch_size, 1)},
                'upper_bounds': {'/output': torch.randn(batch_size, 1) + 1},
                'lA': {'/output': torch.randn(batch_size, 1, 1)}
            }
        elif mode == 'with_relu':
            ret = {
                'lower_bounds': {
                    '/relu_0': torch.randn(batch_size, neurons_per_layer),
                    '/output': torch.randn(batch_size, 1)
                },
                'upper_bounds': {
                    '/relu_0': torch.randn(batch_size, neurons_per_layer) + 1,
                    '/output': torch.randn(batch_size, 1) + 1
                },
                'lA': {
                    '/relu_0': torch.randn(batch_size, 1, neurons_per_layer),
                    '/output': torch.randn(batch_size, 1, 1)
                }
            }
        elif mode == 'multi_layer':
            ret = {
                'lower_bounds': {},
                'upper_bounds': {},
                'lA': {}
            }
            for i in range(num_layers):
                key = f'/relu_{i}/Relu'
                ret['lower_bounds'][key] = torch.randn(batch_size, neurons_per_layer)
                ret['upper_bounds'][key] = torch.randn(batch_size, neurons_per_layer) + 1
                ret['lA'][key] = torch.randn(batch_size, 1, neurons_per_layer)
            final_key = '/output/Gemm'
            ret['lower_bounds'][final_key] = torch.randn(batch_size, 1)
            ret['upper_bounds'][final_key] = torch.randn(batch_size, 1) + 1
            ret['lA'][final_key] = torch.randn(batch_size, 1, 1)
            return BICCOS(ret, torch.tensor([0.0]), final_key,
                          relu_input_names=[f'/relu_{i}/Relu' for i in range(num_layers)]), ret, final_key
        else:
            raise ValueError(f"Unknown mode: {mode}")

        return BICCOS(ret, torch.tensor([0.0]), '/output',
                      relu_input_names=('/relu_0',) if mode == 'with_relu' else ())

    return _create


@pytest.fixture
def mock_ret_factory():
    """Factory fixture for creating mock ret dictionaries."""
    def _create(batch_size=4, num_layers=2, neurons_per_layer=10):
        ret = {
            'lower_bounds': {},
            'upper_bounds': {},
            'lA': {}
        }
        for i in range(num_layers):
            key = f'/relu_{i}/Relu'
            ret['lower_bounds'][key] = torch.randn(batch_size, neurons_per_layer)
            ret['upper_bounds'][key] = torch.randn(batch_size, neurons_per_layer) + 1
            ret['lA'][key] = torch.randn(batch_size, 1, neurons_per_layer)
        final_key = '/output/Gemm'
        ret['lower_bounds'][final_key] = torch.randn(batch_size, 1)
        ret['upper_bounds'][final_key] = torch.randn(batch_size, 1) + 1
        ret['lA'][final_key] = torch.randn(batch_size, 1, 1)
        return ret, final_key

    return _create


@pytest.fixture
def mock_net_factory():
    """Factory fixture for creating mock network objects."""
    def _create():
        mock_net = MagicMock()
        mock_net.final_name = '/output'
        mock_net.cutter = MagicMock()
        mock_net.cutter.cuts = None
        mock_net.cutter.construct_cut_module = MagicMock(return_value=MagicMock())
        mock_net.net = MagicMock()
        mock_net.net.relus = []
        mock_net.net.cut_used = False
        mock_net.biccos_verification = MagicMock(return_value={
            'lower_bounds': {'/output': torch.tensor([0.5])},
            'betas': [None]
        })
        return mock_net

    return _create


@pytest.fixture(params=('lists', 'tensors'))
def split_history_factory(request):
    """Create split indices, sides, points, scores, and depths in either form."""
    def _create(points, sides):
        count = len(points)
        fields = (list(range(count)), sides, points, [0.5] * count,
                  list(range(1, count + 1)))
        if request.param == 'lists':
            return fields
        dtypes = (torch.long, torch.float64, torch.float64,
                  torch.float64, torch.long)
        return tuple(torch.tensor(field, dtype=dtype)
                     for field, dtype in zip(fields, dtypes))

    return _create


def make_cut(arelu_decision, arelu_coeffs, bias=0, c=-1):
    """Helper function to create a cut dictionary."""
    return {
        'x_decision': [],
        'x_coeffs': [],
        'relu_decision': [],
        'relu_coeffs': [],
        'arelu_decision': arelu_decision,
        'arelu_coeffs': arelu_coeffs,
        'pre_decision': [],
        'pre_coeffs': [],
        'bias': bias,
        'c': c,
    }


# =============================================================================
# Test Classes
# =============================================================================

class TestBICCOSInit:
    """Tests for BICCOS class initialization."""

    def test_basic_init(self, mock_ret_factory, test_config):
        """Test basic BICCOS initialization."""
        from cuts.infered_cuts import BICCOS

        ret, final_name = mock_ret_factory()
        rhs = torch.tensor([0.0])

        biccos = BICCOS(ret, rhs, final_name, relu_input_names=())

        assert biccos.biccos_cuts == []
        assert biccos.cumulative_time == 0
        assert biccos.final_name == final_name

    @pytest.mark.parametrize('sanity_check', (None, 'Full'))
    def test_cut_store_requires_a_shared_query_threshold(
            self, mock_ret_factory, test_config, sanity_check):
        """Each cut store uses one shared proof threshold across domains."""
        from cuts.infered_cuts import BICCOS

        test_config['debug']['sanity_check'] = sanity_check
        ret, final_name = mock_ret_factory()
        rhs = torch.tensor([[0.], [0.5]], dtype=torch.float64)
        with pytest.raises(NotImplementedError):
            BICCOS(ret, rhs, final_name, relu_input_names=())

    def test_init_bounds_stored(self, mock_ret_factory, test_config):
        """Test that initial bounds are stored correctly."""
        from cuts.infered_cuts import BICCOS

        ret, final_name = mock_ret_factory()
        rhs = torch.tensor([0.0])

        biccos = BICCOS(ret, rhs, final_name, relu_input_names=())

        # Check that lb_init and ub_init have correct keys
        assert len(biccos.lb_init) == len(ret['lower_bounds'])
        assert len(biccos.ub_init) == len(ret['upper_bounds'])

    def test_init_remaining_spec_count(self, mock_ret_factory, test_config):
        """Test that remaining_OR_spec_count is set correctly."""
        from cuts.infered_cuts import BICCOS

        batch_size = 8
        ret, final_name = mock_ret_factory(batch_size=batch_size)
        rhs = torch.tensor([0.0])

        biccos = BICCOS(ret, rhs, final_name, relu_input_names=())

        assert biccos.remaining_OR_spec_count == batch_size


class TestGenerateCut:
    """Tests for BICCOS.generate_cut method."""

    def test_generate_empty_cut(self, biccos_factory):
        """Test generating an empty cut."""
        biccos = biccos_factory()

        cut = biccos.generate_cut()

        expected = {
            'x_decision': [],
            'x_coeffs': [],
            'relu_decision': [],
            'relu_coeffs': [],
            'arelu_decision': [],
            'arelu_coeffs': [],
            'pre_decision': [],
            'pre_coeffs': [],
            'bias': 0,
            'c': -1,
        }
        assert cut == expected

    def test_generate_cut_with_input_decision(self, biccos_factory):
        """Test generating a cut with input decision."""
        biccos = biccos_factory()

        cut = biccos.generate_cut(
            input_decision=[[0, 1], [0, 2]],
            input_coeffs=[1.0, -1.0],
            b=0.5
        )

        assert cut['x_decision'] == [[0, 1], [0, 2]]
        assert cut['x_coeffs'] == [1.0, -1.0]
        assert cut['bias'] == 0.5

    def test_generate_cut_with_relu_activation(self, biccos_factory):
        """Test generating a cut with ReLU activation decision."""
        biccos = biccos_factory()

        cut = biccos.generate_cut(
            relu_activation_decision=[[0, 5], [1, 3]],
            relu_activation_coeffs=[1.0, -1.0],
            b=2
        )

        assert cut['arelu_decision'] == [[0, 5], [1, 3]]
        assert cut['arelu_coeffs'] == [1.0, -1.0]
        assert cut['bias'] == 2

    def test_generate_cut_with_all_components(self, biccos_factory):
        """Test generating a cut with all components."""
        biccos = biccos_factory()

        cut = biccos.generate_cut(
            input_decision=[[0, 0]],
            input_coeffs=[0.5],
            post_relu_decision=[[1, 2]],
            post_relu_coeffs=[1.0],
            relu_activation_decision=[[0, 3]],
            relu_activation_coeffs=[-1.0],
            pre_relu_decision=[[2, 4]],
            pre_relu_coeffs=[2.0],
            b=-1,
            c=1
        )

        assert cut['x_decision'] == [[0, 0]]
        assert cut['relu_decision'] == [[1, 2]]
        assert cut['arelu_decision'] == [[0, 3]]
        assert cut['pre_decision'] == [[2, 4]]
        assert cut['bias'] == -1
        assert cut['c'] == 1

    def test_generate_cut_default_c(self, biccos_factory):
        """Test that default c value is -1."""
        biccos = biccos_factory()

        cut = biccos.generate_cut()
        assert cut['c'] == -1

    def test_generate_cut_custom_c(self, biccos_factory):
        """Test generating a cut with custom c value."""
        biccos = biccos_factory()

        cut = biccos.generate_cut(c=1)
        assert cut['c'] == 1


class TestIsCutAParent:
    """Tests for BICCOS.is_cut_a_parent method."""

    def test_exact_match_is_parent(self, biccos_factory):
        """Test that identical cuts are considered parent."""
        biccos = biccos_factory()

        cut = {
            'arelu_decision': [[0, 1], [0, 2]],
            'arelu_coeffs': [1.0, -1.0]
        }
        potential_parent = {
            'arelu_decision': [[0, 1], [0, 2]],
            'arelu_coeffs': [1.0, -1.0]
        }

        result = biccos.is_cut_a_parent(cut, potential_parent)
        assert result

    def test_subset_is_parent(self, biccos_factory):
        """Test that a subset of decisions is a parent."""
        biccos = biccos_factory()

        cut = {
            'arelu_decision': [[0, 1], [0, 2], [0, 3]],
            'arelu_coeffs': [1.0, -1.0, 1.0]
        }
        potential_parent = {
            'arelu_decision': [[0, 1], [0, 2]],
            'arelu_coeffs': [1.0, -1.0]
        }

        result = biccos.is_cut_a_parent(cut, potential_parent)
        assert result

    def test_different_coeffs_not_parent(self, biccos_factory):
        """Test that different coefficients means not a parent."""
        biccos = biccos_factory()

        cut = {
            'arelu_decision': [[0, 1], [0, 2]],
            'arelu_coeffs': [1.0, -1.0]
        }
        potential_parent = {
            'arelu_decision': [[0, 1], [0, 2]],
            'arelu_coeffs': [-1.0, 1.0]  # Different coefficients
        }

        result = biccos.is_cut_a_parent(cut, potential_parent)
        assert not result

    def test_missing_decision_not_parent(self, biccos_factory):
        """Test that missing a decision means not a parent."""
        biccos = biccos_factory()

        cut = {
            'arelu_decision': [[0, 1]],
            'arelu_coeffs': [1.0]
        }
        potential_parent = {
            'arelu_decision': [[0, 1], [0, 2]],  # Has extra decision
            'arelu_coeffs': [1.0, -1.0]
        }

        result = biccos.is_cut_a_parent(cut, potential_parent)
        assert not result

    def test_empty_parent_is_always_parent(self, biccos_factory):
        """Test that an empty parent is always a parent."""
        biccos = biccos_factory()

        cut = {
            'arelu_decision': [[0, 1], [0, 2]],
            'arelu_coeffs': [1.0, -1.0]
        }
        potential_parent = {
            'arelu_decision': [],
            'arelu_coeffs': []
        }

        result = biccos.is_cut_a_parent(cut, potential_parent)
        assert result

    def test_disjoint_decisions_not_parent(self, biccos_factory):
        """Test that disjoint decisions are not parent."""
        biccos = biccos_factory()

        cut = {
            'arelu_decision': [[0, 1], [0, 2]],
            'arelu_coeffs': [1.0, -1.0]
        }
        potential_parent = {
            'arelu_decision': [[0, 3], [0, 4]],  # Different neurons
            'arelu_coeffs': [1.0, -1.0]
        }

        result = biccos.is_cut_a_parent(cut, potential_parent)
        assert not result


class TestMergeCuts:
    """Tests for BICCOS.merge_cuts method."""

    def test_merge_empty_cuts(self, biccos_factory):
        """Test merging with empty input."""
        biccos = biccos_factory()
        biccos.biccos_cuts = []

        result = biccos.merge_cuts({})

        assert result == []

    def test_merge_single_cut(self, biccos_factory):
        """Test merging with a single cut."""
        biccos = biccos_factory()
        biccos.biccos_cuts = []

        cut = make_cut([[0, 1]], [1.0], bias=0)
        cut_key = json.dumps(cut, sort_keys=True)

        result = biccos.merge_cuts({cut_key: cut})

        assert len(result) == 1
        assert result[0]['arelu_decision'] == [[0, 1]]

    def test_merge_sibling_cuts(self, biccos_factory):
        """Test merging two sibling cuts that differ by one coefficient."""
        biccos = biccos_factory()
        biccos.biccos_cuts = []

        # Two cuts that only differ in one coefficient (1.0 vs -1.0)
        cut1 = make_cut([[0, 1], [0, 2]], [1.0, 1.0], bias=1)
        cut2 = make_cut([[0, 1], [0, 2]], [1.0, -1.0], bias=0)

        cut1_key = json.dumps(cut1, sort_keys=True)
        cut2_key = json.dumps(cut2, sort_keys=True)

        result = biccos.merge_cuts({cut1_key: cut1, cut2_key: cut2})

        # Should be merged into one parent cut with the common decision removed
        # The parent should have only the first decision
        assert len(result) <= 2

    def test_merge_preserves_unrelated_cuts(self, biccos_factory):
        """Test that unrelated cuts are preserved."""
        biccos = biccos_factory()
        biccos.biccos_cuts = []

        # Two completely unrelated cuts
        cut1 = make_cut([[0, 1]], [1.0], bias=0)
        cut2 = make_cut([[1, 5]], [-1.0], bias=1)

        cut1_key = json.dumps(cut1, sort_keys=True)
        cut2_key = json.dumps(cut2, sort_keys=True)

        result = biccos.merge_cuts({cut1_key: cut1, cut2_key: cut2})

        assert len(result) == 2

    def test_merge_with_existing_biccos_cuts(self, biccos_factory):
        """Test merging new cuts with existing biccos_cuts."""
        biccos = biccos_factory()

        existing_cut = make_cut([[0, 3]], [1.0], bias=0)
        biccos.biccos_cuts = [existing_cut]

        new_cut = make_cut([[0, 4]], [-1.0], bias=1)
        new_cut_key = json.dumps(new_cut, sort_keys=True)

        result = biccos.merge_cuts({new_cut_key: new_cut})

        # Both cuts should be in result
        assert len(result) == 2

    def test_merge_removes_empty_arelu_cuts(self, biccos_factory):
        """Test that cuts with empty arelu_decision are removed."""
        biccos = biccos_factory()
        biccos.biccos_cuts = []

        # Create a cut that will become empty after merging
        cut = make_cut([], [], bias=0)
        cut_key = json.dumps(cut, sort_keys=True)

        result = biccos.merge_cuts({cut_key: cut})

        # Empty arelu_decision cuts should be filtered out
        for r in result:
            if 'arelu_decision' in r:
                assert r['arelu_decision'] != []


class TestPickD:
    """Tests for BICCOS.pick_d method."""

    def test_pick_d_depths(self, biccos_factory):
        """Test picking depths from d."""
        biccos = biccos_factory()

        d = {
            'depths': [1, 2, 3, 4, 5]
        }
        v_idx = torch.tensor([0, 2, 4])

        result = biccos.pick_d(v_idx, d)

        assert len(result['depths']) == 3
        assert result['depths'][0] == 1
        assert result['depths'][1] == 3
        assert result['depths'][2] == 5

    def test_pick_d_history(self, biccos_factory):
        """Test picking history from d."""
        biccos = biccos_factory()

        d = {
            'history': [
                {'layer0': 'hist0'},
                {'layer0': 'hist1'},
                {'layer0': 'hist2'},
            ]
        }
        v_idx = torch.tensor([0, 2])

        result = biccos.pick_d(v_idx, d)

        assert len(result['history']) == 2

    def test_pick_d_lower_bounds(self, biccos_factory):
        """Test picking lower_bounds from d."""
        biccos = biccos_factory()

        d = {
            'lower_bounds': {
                'layer0': torch.tensor([[1.0], [2.0], [3.0], [4.0]]),
                'layer1': torch.tensor([[5.0], [6.0], [7.0], [8.0]]),
            }
        }
        v_idx = torch.tensor([1, 3])

        result = biccos.pick_d(v_idx, d)

        assert torch.allclose(result['lower_bounds']['layer0'],
                              torch.tensor([[2.0], [4.0]]))

    def test_pick_d_lAs(self, biccos_factory):
        """Test picking lAs from d."""
        biccos = biccos_factory()

        d = {
            'lAs': {
                'layer0': torch.randn(4, 2, 3),
            }
        }
        v_idx = torch.tensor([0, 2])

        result = biccos.pick_d(v_idx, d)

        assert result['lAs']['layer0'].shape[0] == 2

    def test_pick_d_tensors(self, biccos_factory):
        """Test picking tensor fields (cs, thresholds) from d."""
        biccos = biccos_factory()

        d = {
            'cs': torch.tensor([[1.0], [2.0], [3.0], [4.0]]),
            'thresholds': torch.tensor([0.1, 0.2, 0.3, 0.4]),
        }
        v_idx = torch.tensor([0, 3])

        result = biccos.pick_d(v_idx, d)

        assert torch.allclose(result['cs'], torch.tensor([[1.0], [4.0]]))
        assert torch.allclose(result['thresholds'], torch.tensor([0.1, 0.4]))

    def test_pick_d_alphas(self, biccos_factory):
        """Test picking alphas from d."""
        biccos = biccos_factory()

        # Alphas have structure: {sub_key: {tensor_key: tensor}}
        # where tensor has shape [..., batch, ...]
        d = {
            'alphas': {
                'layer0': {
                    'relu0': torch.randn(2, 3, 4, 5)  # [..., batch=4, ...]
                }
            }
        }
        v_idx = torch.tensor([0, 2])

        result = biccos.pick_d(v_idx, d)

        # After picking, batch dimension (dim 2) should be 2
        assert result['alphas']['layer0']['relu0'].shape[2] == 2

    def test_pick_d_out_of_bounds_indices_filtered(self, biccos_factory):
        """Test that out-of-bounds indices are handled gracefully."""
        biccos = biccos_factory()

        d = {
            'depths': [1, 2, 3]
        }
        # Index 5 is out of bounds
        v_idx = torch.tensor([0, 1, 5])

        result = biccos.pick_d(v_idx, d)

        # Only valid indices should be picked
        assert len(result['depths']) == 2


class TestNeuronInfluenceScore:
    """Tests for BICCOS neuron influence score methods."""

    def test_neuron_influence_score_above_criterion(self, biccos_factory):
        """Test neuron influence score returns True when above criterion."""
        biccos = biccos_factory()

        score = 0.8
        criterion = 0.5

        result = biccos.neuron_influence_score(score, criterion)
        assert result

    def test_neuron_influence_score_below_criterion(self, biccos_factory):
        """Test neuron influence score returns False when below criterion."""
        biccos = biccos_factory()

        score = 0.3
        criterion = 0.5

        result = biccos.neuron_influence_score(score, criterion)
        assert not result

    def test_neuron_influence_score_equal_criterion(self, biccos_factory):
        """Test neuron influence score returns True when equal to criterion."""
        biccos = biccos_factory()

        score = 0.5
        criterion = 0.5

        result = biccos.neuron_influence_score(score, criterion)
        assert result

    def test_influence_criterian_get(self, biccos_factory):
        """Test influence_criterian_get computes correct quantile."""
        biccos = biccos_factory()
        biccos.drop_ratio = 0.5

        hist = {
            'layer0': (None, None, None, torch.tensor([0.1, 0.2, 0.3, 0.4]), None),
            'layer1': (None, None, None, torch.tensor([0.5, 0.6, 0.7, 0.8]), None),
        }

        result = biccos.influence_criterian_get(hist)

        # Should be the median (0.5 quantile) of [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
        # Median of 8 elements is between 0.4 and 0.5 -> 0.45
        assert abs(result.item() - 0.45) < 0.01

    def test_influence_criterian_get_single_layer(self, biccos_factory):
        """Test influence_criterian_get with single layer."""
        biccos = biccos_factory()
        biccos.drop_ratio = 0.5

        hist = {
            'layer0': (None, None, None, torch.tensor([1.0, 2.0, 3.0, 4.0]), None),
        }

        result = biccos.influence_criterian_get(hist)

        # Median of [1, 2, 3, 4] = 2.5
        assert abs(result.item() - 2.5) < 0.01


class TestNeuronInfluenceScoreCal:
    """Tests for BICCOS.neuron_influence_score_cal method."""

    def test_neuron_influence_score_cal_updates_zero_scores(self, biccos_factory):
        """Test that zero scores are updated."""
        biccos = biccos_factory()

        # Create history with some zero scores
        d_hist = [
            {
                'layer0': (
                    torch.tensor([0, 1]),
                    torch.tensor([1, -1]),
                    torch.tensor([0.0, 0.0]),
                    torch.tensor([0.0, 0.5]),  # First score is zero
                    None
                )
            }
        ]
        d_lbs_final = torch.tensor([0.5])
        lbs_final = torch.tensor([1.0])

        biccos.neuron_influence_score_cal(d_hist, d_lbs_final, lbs_final)

        # The zero score should now be updated
        updated_score = d_hist[0]['layer0'][3]
        assert updated_score[0].item() != 0.0

    def test_neuron_influence_score_cal_preserves_nonzero(self, biccos_factory):
        """Test that non-zero scores are preserved."""
        biccos = biccos_factory()

        d_hist = [
            {
                'layer0': (
                    torch.tensor([0]),
                    torch.tensor([1]),
                    torch.tensor([0.0]),
                    torch.tensor([0.8]),  # Non-zero score
                    None
                )
            }
        ]
        d_lbs_final = torch.tensor([0.5])
        lbs_final = torch.tensor([1.0])

        biccos.neuron_influence_score_cal(d_hist, d_lbs_final, lbs_final)

        # The non-zero score should remain 0.8
        updated_score = d_hist[0]['layer0'][3]
        assert abs(updated_score[0].item() - 0.8) < 1e-5

    def test_neuron_influence_score_cal_multiple_domains(self, biccos_factory):
        """Test score calculation with multiple domains."""
        biccos = biccos_factory()

        d_hist = [
            {
                'layer0': (
                    torch.tensor([0]),
                    torch.tensor([1]),
                    torch.tensor([0.0]),
                    torch.tensor([0.0]),
                    None
                )
            },
            {
                'layer0': (
                    torch.tensor([0]),
                    torch.tensor([-1]),
                    torch.tensor([0.0]),
                    torch.tensor([0.0]),
                    None
                )
            }
        ]
        d_lbs_final = torch.tensor([0.2, 0.3])
        lbs_final = torch.tensor([1.0, 0.8])

        biccos.neuron_influence_score_cal(d_hist, d_lbs_final, lbs_final)

        # Both domains should have updated scores
        assert d_hist[0]['layer0'][3][0].item() != 0.0
        assert d_hist[1]['layer0'][3][0].item() != 0.0


class TestRandomDrop:
    """Tests for BICCOS.random_drop method."""

    def test_random_drop_returns_bool(self, biccos_factory):
        """Test that random_drop returns a boolean."""
        biccos = biccos_factory()

        result = biccos.random_drop()

        assert isinstance(result, bool)

    def test_random_drop_distribution(self, biccos_factory):
        """Test that random_drop has roughly 50% distribution."""
        biccos = biccos_factory()

        # Run many times and check distribution
        results = [biccos.random_drop() for _ in range(1000)]
        true_count = sum(results)

        # Should be roughly 50% (with some tolerance)
        assert true_count > 350
        assert true_count < 650


class TestSaveLoadCuts:
    """Tests for BICCOS save/load cuts methods."""

    def test_save_biccos_cuts(self, biccos_factory, tmp_path):
        """Test saving cuts to file."""
        biccos = biccos_factory()
        temp_file = tmp_path / "cuts.txt"

        cuts = [
            {'arelu_decision': [[0, 1]], 'arelu_coeffs': [1.0], 'bias': 0},
            {'arelu_decision': [[0, 2]], 'arelu_coeffs': [-1.0], 'bias': 1},
        ]

        biccos.save_biccos_cuts(cuts, str(temp_file))

        assert temp_file.exists()
        assert 'arelu_decision' in temp_file.read_text()

    def test_save_empty_cuts(self, biccos_factory, tmp_path):
        """Test saving empty cuts list."""
        biccos = biccos_factory()
        temp_file = tmp_path / "empty_cuts.txt"

        biccos.save_biccos_cuts([], str(temp_file))

        assert temp_file.read_text() == ''

    def test_load_biccos_cuts(self, biccos_factory, tmp_path):
        """Test loading cuts from file."""
        biccos = biccos_factory()
        temp_file = tmp_path / "load_cuts.txt"
        temp_file.write_text("{'arelu_decision': [[0, 1]]}\n{'arelu_decision': [[0, 2]]}\n")

        cuts = biccos.load_biccos_cuts(str(temp_file))

        assert len(cuts) == 2
        assert 'arelu_decision' in cuts[0]


class TestSetAutoParams:
    """Tests for BICCOS.set_auto_params method."""

    def test_set_auto_params_disabled(self, biccos_factory):
        """Test set_auto_params when auto_param is disabled."""
        biccos = biccos_factory()
        biccos.auto_param = False

        bs_ratio, mts_enabled = biccos.set_auto_params()

        assert bs_ratio == biccos.initial_bs_ratio

    def test_set_auto_params_few_candidates_enables_mts(self, biccos_factory, test_config):
        """Test that few candidates enables MTS."""
        import arguments
        biccos = biccos_factory(batch_size=2)
        biccos.auto_param = True
        biccos.remaining_OR_spec_count = 2

        biccos.set_auto_params()

        assert arguments.Config['bab']['cut']['biccos']['multi_tree_branching']['enabled']

    def test_set_auto_params_many_candidates_disables_mts(self, biccos_factory, test_config):
        """Test that many candidates disables MTS."""
        import arguments
        biccos = biccos_factory(batch_size=5)
        biccos.auto_param = True
        biccos.remaining_OR_spec_count = 5

        biccos.set_auto_params()

        assert not arguments.Config['bab']['cut']['biccos']['multi_tree_branching']['enabled']


class TestInferenceSplitPoints:
    """Phase cuts accept zero-point histories and reject thresholded splits."""

    @pytest.mark.parametrize('inference,beta', (
        ('original', 1.), ('strengthened', 0.), ('strengthened', 1.)))
    @pytest.mark.parametrize('point, side', ((2., 1), (-2., -1), (1e-50, 1)))
    def test_nonzero_points_rejected_before_inference(
            self, biccos_factory, split_history_factory, inference, point, side, beta):
        """Every selected split is checked before cut creation or domain weakening.

        A verified branch z >= 2 for ReLU(z) >= 1.5 cannot imply a <= 0:
        that phase cut would also exclude the counterexample z = 1, a = 1.
        """
        biccos = biccos_factory(mode='with_relu')
        existing_cut = make_cut([[0, 2]], [-1.], bias=-1.)
        biccos.tmp_cuts = [existing_cut]
        histories = [
            {'/relu_0': split_history_factory([0.], [1])},
            {'/relu_0': split_history_factory([point], [side])},
        ]
        lower = torch.full((2, 1), -3.)
        upper = torch.full((2, 1), 3.)
        d = {
            'history': histories,
            'lower_bounds': {'/relu_0': lower.clone()},
            'upper_bounds': {'/relu_0': upper.clone()},
            'depths': [1, 1],
            'betas': [None, None],
        }
        ret = {'betas': [{'/relu_0': torch.tensor([value])} for value in (1., beta)]}
        verified_indices = torch.tensor([0, 1])

        with pytest.raises(NotImplementedError):
            if inference == 'original':
                biccos.original_cut_inference(histories, verified_indices)
            else:
                biccos.cut_inference(d, ret, verified_indices, heuristic=None)

        assert biccos.tmp_cuts == [existing_cut]
        torch.testing.assert_close(d['lower_bounds']['/relu_0'], lower)
        torch.testing.assert_close(d['upper_bounds']['/relu_0'], upper)

    @pytest.mark.parametrize('inference', ('original', 'strengthened'))
    def test_zero_point_cuts_preserved_for_selected_domains(
            self, biccos_factory, split_history_factory, inference):
        """Zero-point cuts keep their coefficients; unselected histories are unused."""
        biccos = biccos_factory(mode='with_relu')
        biccos.tmp_cuts = []
        histories = [
            {'/relu_0': split_history_factory([2.], [1])},
            {'/relu_0': split_history_factory([0., -0.], [1, -1])},
        ]
        ret = {'betas': [{}, {'/relu_0': torch.tensor([1., 1.])}]}
        verified_indices = torch.tensor([1])

        if inference == 'original':
            biccos.original_cut_inference(histories, verified_indices)
            cuts = biccos.tmp_cuts
        else:
            d = {
                'history': histories,
                'lower_bounds': {'/relu_0': torch.full((2, 2), -3.)},
                'upper_bounds': {'/relu_0': torch.full((2, 2), 3.)},
                'depths': [1, 2],
                'betas': [None, None],
            }
            _, cuts = biccos.cut_inference(d, ret, verified_indices, heuristic=None)

        assert cuts == [make_cut([[0, 0], [0, 1]], [1., -1.], bias=0.)]


class TestOriginalCutInference:
    """Tests for BICCOS.original_cut_inference method."""

    def test_original_cut_inference_empty_history(self, biccos_factory):
        """Test with empty history."""
        biccos = biccos_factory(mode='with_relu')
        biccos.tmp_cuts = []

        d_hists = [{}]
        v_idx = torch.tensor([0])

        biccos.original_cut_inference(d_hists, v_idx)

        # No cuts should be added with empty history
        assert len(biccos.tmp_cuts) == 0

    def test_original_cut_inference_with_history(self, biccos_factory):
        """Test with valid history."""
        biccos = biccos_factory(mode='with_relu')
        biccos.tmp_cuts = []

        # Create history where relu_idx and relu_status are already tensors
        d_hists = [
            {
                '/relu_0': (
                    torch.tensor([0, 1, 2]),  # relu_idx
                    torch.tensor([1, -1, 1]),  # relu_status (1 for >=0, -1 for <=0)
                    torch.tensor([0.0, 0.0, 0.0]),  # relu_bias
                    torch.tensor([0.5, 0.5, 0.5]),  # relu_score
                    torch.tensor([1, 2, 3])  # depths
                )
            }
        ]
        v_idx = torch.tensor([0])

        biccos.original_cut_inference(d_hists, v_idx)
        assert biccos.tmp_cuts == [make_cut([[0, 0], [0, 1], [0, 2]],
                                          [1., -1., 1.], bias=1.)]


class TestCutInference:
    """Tests for BICCOS.cut_inference method."""

    def test_cut_inference_returns_tuple(self, biccos_factory):
        """Test that cut_inference returns a tuple of d_revise and cuts."""
        biccos = biccos_factory(mode='with_relu')

        d = {
            'history': [
                {
                    '/relu_0': (
                        torch.tensor([0]),
                        torch.tensor([1]),
                        torch.tensor([0.0]),
                        torch.tensor([0.5]),
                        torch.tensor([1])
                    )
                }
            ],
            'depths': [1],
            'lower_bounds': {'/relu_0': torch.randn(1, 10)},
            'upper_bounds': {'/relu_0': torch.randn(1, 10) + 1},
            'lAs': {'/relu_0': torch.randn(1, 1, 10)},
            'betas': [None],
        }
        ret = {
            'betas': [{'/relu_0': torch.tensor([1.0])}]
        }
        v_idx = torch.tensor([0])

        result = biccos.cut_inference(d, ret, v_idx, heuristic=None)

        assert isinstance(result, tuple)
        assert len(result) == 2
        d_revise, cuts = result
        assert isinstance(d_revise, dict)
        assert isinstance(cuts, list)


class TestBICCOSEdgeCases:
    """Edge case tests for BICCOS class."""

    def test_biccos_with_single_batch(self, test_config):
        """Test BICCOS with batch size of 1."""
        from cuts.infered_cuts import BICCOS

        ret = {
            'lower_bounds': {'/output': torch.randn(1, 1)},
            'upper_bounds': {'/output': torch.randn(1, 1) + 1},
            'lA': {'/output': torch.randn(1, 1, 1)}
        }
        rhs = torch.tensor([0.0])

        biccos = BICCOS(ret, rhs, '/output', relu_input_names=())

        assert biccos.remaining_OR_spec_count == 1

    def test_biccos_with_large_batch(self, test_config):
        """Test BICCOS with large batch size."""
        from cuts.infered_cuts import BICCOS

        batch_size = 1000
        ret = {
            'lower_bounds': {'/output': torch.randn(batch_size, 1)},
            'upper_bounds': {'/output': torch.randn(batch_size, 1) + 1},
            'lA': {'/output': torch.randn(batch_size, 1, 1)}
        }
        rhs = torch.tensor([0.0])

        biccos = BICCOS(ret, rhs, '/output', relu_input_names=())

        assert biccos.remaining_OR_spec_count == batch_size

    def test_generate_cut_with_empty_lists(self, biccos_factory):
        """Test generate_cut with all empty lists."""
        biccos = biccos_factory()

        cut = biccos.generate_cut()

        # All lists should be empty
        assert cut['x_decision'] == []
        assert cut['x_coeffs'] == []
        assert cut['relu_decision'] == []
        assert cut['relu_coeffs'] == []
        assert cut['arelu_decision'] == []
        assert cut['arelu_coeffs'] == []
        assert cut['pre_decision'] == []
        assert cut['pre_coeffs'] == []


class TestMergeCutsComplex:
    """Complex tests for merge_cuts method."""

    def test_merge_multiple_pairs(self, biccos_factory):
        """Test merging multiple pairs of sibling cuts."""
        biccos = biccos_factory()
        biccos.biccos_cuts = []

        # Create cuts with various decisions
        cuts = {}
        cut1 = make_cut([[0, 1]], [1.0], bias=0)
        cut2 = make_cut([[0, 2]], [1.0], bias=0)
        cut3 = make_cut([[0, 3]], [-1.0], bias=0)

        for cut in [cut1, cut2, cut3]:
            key = json.dumps(cut, sort_keys=True)
            cuts[key] = cut

        result = biccos.merge_cuts(cuts)

        # All unrelated cuts should be preserved
        assert len(result) == 3

    def test_merge_preserves_cut_structure(self, biccos_factory):
        """Test that merged cuts preserve the correct structure."""
        biccos = biccos_factory()
        biccos.biccos_cuts = []

        cut = make_cut([[0, 1], [0, 2]], [1.0, -1.0], bias=1, c=-1)
        cut_key = json.dumps(cut, sort_keys=True)

        result = biccos.merge_cuts({cut_key: cut})

        assert len(result) == 1
        merged = result[0]

        # Check all fields are present
        assert 'x_decision' in merged
        assert 'x_coeffs' in merged
        assert 'relu_decision' in merged
        assert 'relu_coeffs' in merged
        assert 'arelu_decision' in merged
        assert 'arelu_coeffs' in merged
        assert 'pre_decision' in merged
        assert 'pre_coeffs' in merged
        assert 'bias' in merged
        assert 'c' in merged


class TestPickDComplex:
    """Complex tests for pick_d method."""

    def test_pick_d_intermediate_betas(self, biccos_factory):
        """Test picking intermediate_betas from d."""
        biccos = biccos_factory()

        d = {
            'intermediate_betas': ['beta0', 'beta1', 'beta2', 'beta3']
        }
        v_idx = torch.tensor([1, 3])

        result = biccos.pick_d(v_idx, d)

        assert len(result['intermediate_betas']) == 2
        assert result['intermediate_betas'][0] == 'beta1'
        assert result['intermediate_betas'][1] == 'beta3'

    def test_pick_d_split_history(self, biccos_factory):
        """Test picking split_history from d."""
        biccos = biccos_factory()

        d = {
            'split_history': [
                {'split': 'h0'},
                {'split': 'h1'},
                {'split': 'h2'}
            ]
        }
        v_idx = torch.tensor([0, 2])

        result = biccos.pick_d(v_idx, d)

        assert len(result['split_history']) == 2
        assert result['split_history'][0] == {'split': 'h0'}
        assert result['split_history'][1] == {'split': 'h2'}

    def test_pick_d_betas_list(self, biccos_factory):
        """Test picking betas from d."""
        biccos = biccos_factory()

        d = {
            'betas': [
                {'layer0': torch.tensor([1.0])},
                {'layer0': torch.tensor([2.0])},
                {'layer0': torch.tensor([3.0])}
            ]
        }
        v_idx = torch.tensor([0, 2])

        result = biccos.pick_d(v_idx, d)

        assert len(result['betas']) == 2

    def test_pick_d_preserves_original(self, biccos_factory):
        """Test that pick_d doesn't modify the original d."""
        biccos = biccos_factory()

        original_depths = [1, 2, 3, 4]
        d = {
            'depths': original_depths.copy()
        }
        v_idx = torch.tensor([0, 2])

        biccos.pick_d(v_idx, d)

        # Original should be unchanged
        assert d['depths'] == original_depths


class TestUpdateCut:
    """Tests for BICCOS.update_cut method."""

    def test_cut_coefficients_follow_cutter_relu_order(self, test_config, mock_net_factory):
        """An unrelated intermediate bound cannot shift the installed phase variable."""
        from types import SimpleNamespace

        from auto_LiRPA.operators import BoundRelu
        from cuts.cutter import Cutter
        from cuts.infered_cuts import BICCOS

        net = mock_net_factory()
        net.net.input_name = ['input']
        net.net.output_name = ['/output']
        net.net['/output'].name = '/output'
        net.net.relus = []
        for i in range(2):
            relu = BoundRelu(inputs=[SimpleNamespace(name=f'/pre{i}')])
            relu.name = f'/relu{i}'
            relu.flattened_nodes = 1
            net.net.relus.append(relu)
        net.cutter = Cutter(net, device='cpu', fix_intermediate_bounds=True)
        names = ('/tanh_input', '/pre0', '/pre1', '/output')
        root = {
            'lower_bounds': {name: -torch.ones(1, 1) for name in names},
            'upper_bounds': {name: torch.ones(1, 1) for name in names},
        }
        biccos = BICCOS(root, torch.zeros(1), net.final_name,
                        relu_input_names=[relu.inputs[0].name for relu in net.cutter.relus])
        biccos.enable_constraint_strengthen = False
        history = ([0], [1.], [0.], [0.], [1])
        ret = {'lower_bounds': {'/output': torch.tensor([[0.5], [-0.5]])}}

        with pytest.raises(NotImplementedError):
            biccos.update_cut({'history': [{'/tanh_input': history}, {}]}, net, ret,
                              enforce_usage=False, domain_visited=0, iter_idx=1)
        assert net.cutter.cuts == []

        biccos.update_cut({'history': [{'/pre0': history}, {}]}, net, ret,
                          enforce_usage=False, domain_visited=0, iter_idx=1)
        coeffs = net.net.cut_module.arelu_coeffs
        torch.testing.assert_close(coeffs['/relu0'], torch.tensor([[-1.]]))
        assert coeffs['/relu1'] is None
        torch.testing.assert_close(net.net.cut_module.cut_bias, torch.zeros(1))

    def test_multi_spec_inference_scores_and_selects_each_domain_once(
            self, test_config, mock_net_factory):
        """A refuted conjunction yields one proof domain, even if two atoms pass."""
        from cuts.infered_cuts import BICCOS

        root = {
            'lower_bounds': {'/pre': -torch.ones(1, 2), '/output': torch.tensor([[-3., -3., 0.]])},
            'upper_bounds': {'/pre': torch.ones(1, 2), '/output': torch.tensor([[2., 2., 0.]])},
        }
        rhs = torch.tensor([[-1., -1., torch.inf]])
        biccos = BICCOS(root, rhs, '/output', relu_input_names=('/pre',), num_specs=2)
        net = mock_net_factory()
        histories = [
            {'/pre': ([0, 1], [1., side], [0., 0.], [0.1, 0.], [1, 2])}
            for side in (1., -1.)
        ]
        d = {
            'history': histories,
            'lower_bounds': {'/pre': torch.tensor([[0., 0.], [0., -1.]]),
                             '/output': torch.tensor([[-3., -2.5, 0.], [-4., -2., 0.]])},
            'upper_bounds': {'/pre': torch.tensor([[1., 1.], [1., 0.]]),
                             '/output': torch.tensor([[2., 2., 0.], [2., 2., 0.]])},
            'betas': [None, None],
            'thresholds': rhs.expand(2, -1),
        }
        ret = {
            'lower_bounds': {'/output': torch.tensor([[0.5, 1., 0.], [-1.5, -1., 0.]])},
            'betas': [{'/pre': torch.tensor([0., 1.])} for _ in histories],
        }

        def reverify(revised, **kwargs):
            assert len(revised['history']) == 1
            torch.testing.assert_close(revised['history'][0]['/pre'][0], torch.tensor([1]))
            return {'lower_bounds': {'/output': torch.tensor([[-1.25, -0.5, 0.]])}}

        net.biccos_verification.side_effect = reverify
        biccos.update_cut(d, net, ret, enforce_usage=False, domain_visited=0,
                          heuristic='neuron_influence_score', iter_idx=1)

        torch.testing.assert_close(histories[0]['/pre'][3], torch.tensor([0.1, 3.500001]))
        torch.testing.assert_close(histories[1]['/pre'][3], torch.tensor([0.1, 1.000001]))
        assert net.cutter.cuts == [make_cut([[0, 1]], [1.], bias=0.)]

    @pytest.mark.parametrize('dtype', (torch.float32, torch.float64))
    @pytest.mark.parametrize('sanity_check', (None, 'Full'))
    # Expected clauses are (coefficients, bias) for binary phases (a0, a1, a2).
    @pytest.mark.parametrize('rhs_value,output_shift,rhs_shape,clause', (
        pytest.param(4., 0., (), None, id='positive-rhs-none-proved'),
        pytest.param(0., 0., (1,), ((1, 1, -1), 1), id='zero-rhs-original-clause'),
        pytest.param(4., 4., (1, 1), ((1, 1, -1), 1), id='translated-original-clause'),
        pytest.param(-0.75, 0., (2, 1), ((0, 1, -1), 0), id='negative-rhs-shorter-clause'),
    ))
    def test_installed_cuts_certify_the_shared_query(
            self, test_config, mock_net_factory, dtype, sanity_check,
            rhs_value, output_shift, rhs_shape, clause):
        """Query thresholds govern both original and shortened proof clauses."""
        from cuts.infered_cuts import BICCOS

        # y=shift+1/2+z0+ReLU(z0)+ReLU(z1)-ReLU(z2), z in [-1,1]^3.
        # Under z1>=0, z2<=0, the z0 children have minima shift+(-1/2,1/2).
        test_config['debug']['sanity_check'] = sanity_check
        root = {
            'lower_bounds': {'/pre': -torch.ones(1, 3, dtype=dtype),
                             '/output': torch.tensor([[output_shift - 1.5]], dtype=dtype)},
            'upper_bounds': {'/pre': torch.ones(1, 3, dtype=dtype),
                             '/output': torch.tensor([[output_shift + 3.5]], dtype=dtype)},
            'lA': {'/pre': torch.zeros(1, 1, 3, dtype=dtype)},
        }
        biccos = BICCOS(root, torch.full(rhs_shape, rhs_value, dtype=dtype), '/output',
                        relu_input_names=('/pre',))
        # A loose first-child certificate leaves room for a stronger recheck.
        scores = output_shift + torch.tensor([[-1.5], [0.5]], dtype=dtype)
        histories = [
            {'/pre': (torch.arange(3), torch.tensor([side, 1., -1.], dtype=dtype),
                      torch.zeros(3, dtype=dtype), torch.zeros(3, dtype=dtype),
                      torch.arange(1, 4))} for side in (-1., 1.)]
        d = {
            'history': histories, 'depths': [3, 3], 'betas': [None, None],
            'lower_bounds': {'/pre': torch.tensor([[-1, 0, -1], [0, 0, -1]], dtype=dtype),
                             '/output': scores.clone()},
            'upper_bounds': {'/pre': torch.tensor([[0, 1, 0], [1, 1, 0]], dtype=dtype),
                             '/output': torch.full((2, 1), output_shift + 3.5, dtype=dtype)},
            'thresholds': torch.full((2, 1), rhs_value, dtype=dtype),
        }
        ret = {'lower_bounds': {'/output': scores},
               'betas': [{'/pre': torch.tensor([0., 1., 1.], dtype=dtype)} for _ in range(2)]}
        net = mock_net_factory()

        def reverify(revised, **kwargs):
            # Removing the z0 phase gives minimum shift-1/2 at z0=-1, z1=0.
            return {'lower_bounds': {'/output': torch.full(
                (len(revised['history']), 1), output_shift - 0.5, dtype=dtype)}}

        net.biccos_verification.side_effect = reverify
        biccos.update_cut(d, net, ret, enforce_usage=True, domain_visited=0,
                          heuristic=None, iter_idx=1)
        cuts = biccos.biccos_cuts

        def allows(phases):
            return all(sum(coefficient * phases[neuron]
                           for (_, neuron), coefficient in zip(
                               cut['arelu_decision'], cut['arelu_coeffs']))
                       <= cut['bias'] for cut in cuts)

        # Compare Boolean clauses so equivalent merged forms have equal meaning.
        for phases in product((0, 1), repeat=3):
            expected = clause is None or sum(
                coefficient * phase for coefficient, phase in zip(clause[0], phases)
            ) <= clause[1]
            assert allows(phases) == expected
        points = torch.tensor([[-1., 0.25, -0.5], [0.5, 0.25, -0.5],
                               [-1., -0.25, 1.]], dtype=dtype)
        values = output_shift + 0.5 + points[:, 0] + points[:, 0].relu() + points[:, 1].relu() - points[:, 2].relu()
        feasible = values <= rhs_value
        assert feasible.any()
        for phases in (points[feasible] > 0).tolist():
            assert allows(phases)

    def _create_mock_net(self):
        """Create a mock network object."""
        mock_net = MagicMock()
        mock_net.final_name = '/output'
        mock_net.cutter = MagicMock()
        mock_net.cutter.cuts = None
        mock_net.cutter.construct_cut_module = MagicMock(return_value=MagicMock())
        mock_net.net = MagicMock()
        mock_net.net.relus = []
        mock_net.net.cut_used = False
        mock_net.biccos_verification = MagicMock(return_value={
            'lower_bounds': {'/output': torch.tensor([0.5])},
            'betas': [None]
        })
        return mock_net

    @pytest.mark.parametrize('strengthening', (False, True))
    def test_thresholded_history_rejected_before_installing_cuts(
            self, biccos_factory, split_history_factory, strengthening):
        """Both inference policies fail before reverification or cut installation."""
        biccos = biccos_factory(mode='with_relu')
        biccos.enable_constraint_strengthen = strengthening
        mock_net = self._create_mock_net()
        d = {'history': [{'/relu_0': split_history_factory([2.], [1])}, {}]}
        ret = {
            'lower_bounds': {'/output': torch.tensor([[0.5], [-0.5]])},
            'betas': [{'/relu_0': torch.tensor([1.])}, {}],
        }

        with pytest.raises(NotImplementedError):
            biccos.update_cut(d, mock_net, ret, enforce_usage=True,
                             domain_visited=0, iter_idx=1, heuristic=None)

        assert biccos.biccos_cuts == []
        assert mock_net.cutter.cuts is None
        mock_net.biccos_verification.assert_not_called()
        mock_net.cutter.construct_cut_module.assert_not_called()

    @patch('cuts.infered_cuts.cut_analysis')
    @patch('cuts.infered_cuts.fetch_cut_from_cplex')
    def test_update_cut_max_iteration_exceeded(self, mock_fetch, mock_analysis, biccos_factory):
        """Test update_cut when max iteration is exceeded."""
        mock_fetch.return_value = (None, None)

        biccos = biccos_factory(mode='with_relu')
        mock_net = self._create_mock_net()

        d = {
            'history': [],
            'lower_bounds': {'/output': torch.tensor([-1.0, -2.0])},
        }
        ret = {
            'lower_bounds': {'/output': torch.tensor([-1.0, -2.0])},
            'betas': []
        }

        # Set iter_idx > max_iter
        biccos.update_cut(d, mock_net, ret, enforce_usage=False,
                         domain_visited=0, iter_idx=100)

        # Should not have inferred any cuts
        assert len(biccos.biccos_cuts) == 0

    @patch('cuts.infered_cuts.cut_analysis')
    @patch('cuts.infered_cuts.fetch_cut_from_cplex')
    def test_update_cut_max_domain_exceeded(self, mock_fetch, mock_analysis, biccos_factory):
        """Test update_cut when max domain is exceeded."""
        mock_fetch.return_value = (None, None)

        biccos = biccos_factory(mode='with_relu')
        mock_net = self._create_mock_net()

        d = {
            'history': [],
            'lower_bounds': {'/output': torch.tensor([-1.0, -2.0])},
        }
        ret = {
            'lower_bounds': {'/output': torch.tensor([-1.0, -2.0])},
            'betas': []
        }

        # Set domain_visited > max_domain
        biccos.update_cut(d, mock_net, ret, enforce_usage=False,
                         domain_visited=100000, iter_idx=1)

        # Should truncate cuts to max_cuts_num + 1
        assert len(biccos.biccos_cuts) <= biccos.max_cuts_num + 1

    @patch('cuts.infered_cuts.cut_analysis')
    @patch('cuts.infered_cuts.fetch_cut_from_cplex')
    def test_update_cut_all_verified(self, mock_fetch, mock_analysis, biccos_factory):
        """Test update_cut when all bounds are verified (no inference needed)."""
        mock_fetch.return_value = (None, None)

        biccos = biccos_factory(mode='with_relu')
        mock_net = self._create_mock_net()

        lower_bounds = {'/output': torch.tensor([[1., -1.], [-1., 2.]])}
        d = {
            'history': [],
            'lower_bounds': lower_bounds,
        }
        ret = {
            'lower_bounds': lower_bounds,
            'betas': []
        }

        biccos.update_cut(d, mock_net, ret, enforce_usage=False,
                         domain_visited=0, iter_idx=1)

        # No cuts should be inferred when all are verified
        assert len(biccos.biccos_cuts) == 0

    @patch('cuts.infered_cuts.cut_analysis')
    @patch('cuts.infered_cuts.fetch_cut_from_cplex')
    def test_update_cut_none_verified(self, mock_fetch, mock_analysis, biccos_factory):
        """Test update_cut when no bounds are verified."""
        mock_fetch.return_value = (None, None)

        biccos = biccos_factory(mode='with_relu')
        mock_net = self._create_mock_net()

        d = {
            'history': [],
            'lower_bounds': {'/output': torch.tensor([-1.0, -2.0])},  # All negative
        }
        ret = {
            'lower_bounds': {'/output': torch.tensor([-1.0, -2.0])},
            'betas': []
        }

        biccos.update_cut(d, mock_net, ret, enforce_usage=False,
                         domain_visited=0, iter_idx=1)

        # No cuts should be inferred when none are verified
        assert len(biccos.biccos_cuts) == 0

    @patch('cuts.infered_cuts.cut_analysis')
    @patch('cuts.infered_cuts.fetch_cut_from_cplex')
    def test_update_cut_random_drop_heuristic(self, mock_fetch, mock_analysis, biccos_factory):
        """Test update_cut with random_drop heuristic."""
        mock_fetch.return_value = (None, None)

        biccos = biccos_factory(mode='with_relu')
        mock_net = self._create_mock_net()

        d = {
            'history': [
                {
                    '/relu_0': (
                        torch.tensor([0]),
                        torch.tensor([1]),
                        torch.tensor([0.0]),
                        torch.tensor([0.5]),
                        torch.tensor([1])
                    )
                }
            ],
            'lower_bounds': {'/output': torch.tensor([1.0, -1.0]), '/relu_0': torch.randn(1, 10)},  # Mixed
            'upper_bounds': {'/relu_0': torch.randn(1, 10) + 1},
            'depths': [1],
            'betas': [None],
            'lAs': {'/relu_0': torch.randn(1, 1, 10)},
            'thresholds': torch.tensor([0.0]),
            'cs': torch.tensor([[1.0]]),
        }
        ret = {
            'lower_bounds': {'/output': torch.tensor([1.0, -1.0])},
            'betas': [{'/relu_0': torch.tensor([1.0])}]
        }

        # Should not raise with random_drop heuristic
        biccos.update_cut(d, mock_net, ret, enforce_usage=False,
                         domain_visited=0, heuristic='random_drop', iter_idx=1)

    @patch('cuts.infered_cuts.cut_analysis')
    @patch('cuts.infered_cuts.fetch_cut_from_cplex')
    def test_update_cut_enforce_usage(self, mock_fetch, mock_analysis, biccos_factory):
        """Test update_cut with enforce_usage=True."""
        mock_fetch.return_value = (None, None)

        biccos = biccos_factory(mode='with_relu')
        mock_net = self._create_mock_net()

        d = {
            'history': [
                {
                    '/relu_0': (
                        torch.tensor([0]),
                        torch.tensor([1]),
                        torch.tensor([0.0]),
                        torch.tensor([0.5]),
                        torch.tensor([1])
                    )
                }
            ],
            'lower_bounds': {'/output': torch.tensor([1.0])},
            'upper_bounds': {'/relu_0': torch.randn(1, 10) + 1},
            'depths': [1],
            'betas': [None],
            'lAs': {'/relu_0': torch.randn(1, 1, 10)},
            'cs': torch.tensor([[1.0]]),
            'thresholds': torch.tensor([0.0]),
        }
        ret = {
            'lower_bounds': {'/output': torch.tensor([1.0])},
            'betas': [{'/relu_0': torch.tensor([1.0])}]
        }

        # With enforce_usage=True, should proceed even with max_iter exceeded
        biccos.update_cut(d, mock_net, ret, enforce_usage=True,
                         domain_visited=100000, iter_idx=100)

    @patch('cuts.infered_cuts.cut_analysis')
    @patch('cuts.infered_cuts.fetch_cut_from_cplex')
    def test_update_cut_with_cplex_cuts(self, mock_fetch, mock_analysis, biccos_factory, test_config):
        """Test update_cut when CPLEX cuts are available."""
        import arguments
        arguments.Config['bab']['cut']['cplex_cuts'] = True

        cplex_cuts = [{'arelu_decision': [[0, 5]], 'arelu_coeffs': [1.0]}]
        mock_fetch.return_value = (cplex_cuts, 12345)

        biccos = biccos_factory(mode='with_relu')
        mock_net = self._create_mock_net()

        d = {
            'history': [],
            'lower_bounds': {'/output': torch.tensor([-1.0])},
        }
        ret = {
            'lower_bounds': {'/output': torch.tensor([-1.0])},
            'betas': []
        }

        biccos.update_cut(d, mock_net, ret, enforce_usage=False,
                         domain_visited=0, iter_idx=1)

        # CPLEX cuts should be stored
        assert biccos.cplex_cuts == cplex_cuts

        # Reset config
        arguments.Config['bab']['cut']['cplex_cuts'] = False


@pytest.fixture
def installed_phase_cut(test_config):
    """Build y = ReLU(x) on [-1, 1] and infer a cut from its inactive phase."""
    from auto_LiRPA import BoundedTensor, PerturbationLpNorm
    from auto_LiRPA.utils import stop_criterion_batch_any
    from beta_CROWN_solver import LiRPANet
    from cuts.infered_cuts import BICCOS
    from utils import get_unstable_neurons

    test_config['general']['device'] = 'cpu'
    test_config['solver']['alpha-crown']['iteration'] = 2
    test_config['solver']['skip_with_refined_bound'] = False
    test_config['bab']['cut']['bab_iteration'] = 2
    test_config['bab']['cut']['biccos']['constraint_strengthening'] = False

    def build(c, rhs, num_specs):
        model = torch.nn.Sequential(torch.nn.Linear(1, 1, bias=False), torch.nn.ReLU())
        with torch.no_grad():
            model[0].weight.fill_(1.)
        net = LiRPANet(model, (1, 1), device='cpu')
        x = BoundedTensor(torch.zeros(1, 1), PerturbationLpNorm(
            norm=torch.inf, x_L=-torch.ones(1, 1), x_U=torch.ones(1, 1)))
        _, reference = net.build(
            x, c, rhs, stop_criterion_batch_any, bounding_method='alpha-crown',
            full_alpha_info=True)
        get_unstable_neurons(reference['mask'], net)
        pre_relu = net.net.relus[0].inputs[0].name
        net.biccos = BICCOS(reference, rhs, net.final_name,
                            relu_input_names=(pre_relu,), num_specs=num_specs)
        # The inactive phase gives exactly zero for every specification row,
        # so it cannot satisfy -y <= -1/4.
        history = {pre_relu: (torch.tensor([0]), torch.tensor([-1.]),
                              torch.tensor([0.]), torch.tensor([0.]), torch.tensor([1]))}
        net.biccos.update_cut(
            {'history': [history]}, net,
            {'lower_bounds': {net.final_name: torch.zeros_like(rhs)}},
            enforce_usage=True, domain_visited=0, heuristic=None, iter_idx=1)
        return net, x, reference

    return build


@pytest.mark.parametrize('second_coeff,second_rhs,num_specs', [
    pytest.param(-2., -0.25, 2, id='two-active-rows'),
    pytest.param(0., torch.inf, 1, id='one-active-row-with-padding'),
])
def test_reverify_with_installed_cut_preserves_spec_rows(
        installed_phase_cut, second_coeff, second_rhs, num_specs):
    """GCP-CROWN returns one lower bound for each row, including padding."""
    from auto_LiRPA.utils import stop_criterion_batch_any, multi_spec_keep_func_all

    c = torch.tensor([[[-1.], [second_coeff]]])
    rhs = torch.tensor([[-0.25, second_rhs]])
    net, _, reference = installed_phase_cut(c, rhs, num_specs)
    d = {
        'lower_bounds': {**reference['lower_bounds'],
                         net.final_name: torch.full_like(rhs, -torch.inf)},
        'upper_bounds': reference['upper_bounds'],
        'history': [reference['history']],
        'betas': [None],
        'alphas': {k: state['alpha'] for k, state in reference['alphas'].items()},
        'thresholds': rhs,
        'cs': c,
    }
    ret = net.biccos_verification(
        d, stop_criterion_func=stop_criterion_batch_any(rhs),
        multi_spec_keep_func=multi_spec_keep_func_all)
    # x = 1 attains all these lower bounds in the region kept by the cut.
    torch.testing.assert_close(ret['lower_bounds'][net.final_name],
                               torch.tensor([[-1., second_coeff]]))


def test_next_biccos_query_recomputes_root_with_fresh_cuts(installed_phase_cut):
    """A cut from the first query cannot enter the next query's root pass."""
    from activation_split.bab_bootstrap import general_bab

    c = torch.tensor([[[-1.], [-2.]]])
    net, x, reference = installed_phase_cut(c, torch.full((1, 2), -0.25), 2)
    # The next query forces an actual root pass. The tightest margin of its
    # two clauses is 1, attained by -2 * ReLU(x) at x = 1.
    lb, visited, status = general_bab(
        net, x, c, torch.full((1, 2), -3.), reference_dict=reference, num_specs=2)
    assert lb == pytest.approx(1.)
    assert visited == 0
    assert status == 'safe'
    assert net.cutter.cut_module is None


class TestConstraintStrengthening:
    """Tests for BICCOS.constraint_strengthening method."""

    @pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
    @pytest.mark.parametrize('linear_term', [0, 1], ids=['zero-betas', 'mixed-betas'])
    @pytest.mark.parametrize('fix_intermediate', [None, True, False],
                             ids=['original-only', 'fixed-bounds', 'reference-bounds'])
    def test_installed_phase_cuts_preserve_feasible_points(
            self, test_config, split_history_factory, mock_net_factory,
            dtype, linear_term, fix_intermediate):
        """Original clauses and independently checked shortening preserve the query."""
        from auto_LiRPA import BoundedTensor
        from auto_LiRPA.perturbations import PerturbationLpNorm
        from beta_CROWN_solver import LiRPANet
        from cuts.infered_cuts import BICCOS, biccos_verification

        # h=ReLU(z0)-1/2; y=1/4-ReLU(h)+t*z1+ReLU(z1)+ReLU(z2).
        # Under z0<=0, the two z1 phases have these valid lower certificates.
        scores = torch.tensor([[0.25 - linear_term], [0.25]], dtype=dtype)
        root = {
            'lower_bounds': {'/pre': -torch.ones(1, 3, dtype=dtype),
                             '/h': torch.tensor([[-0.5]], dtype=dtype),
                             '/output': torch.tensor([[-1.25]], dtype=dtype)},
            'upper_bounds': {'/pre': torch.ones(1, 3, dtype=dtype),
                             '/h': torch.tensor([[0.5]], dtype=dtype),
                             '/output': torch.tensor([[3.25]], dtype=dtype)},
            'lA': {'/pre': torch.zeros(1, 1, 3, dtype=dtype)},
        }
        test_config['bab']['cut']['biccos']['constraint_strengthening'] = (
            fix_intermediate is not None)
        biccos = BICCOS(root, torch.zeros(1, dtype=dtype), '/output',
                        relu_input_names=('/pre',))
        d = {
            'history': [{'/pre': split_history_factory([0., 0.], [-1, side])}
                        for side in (-1, 1)],
            'lower_bounds': {'/pre': torch.tensor([[-1, -1, -1], [-1, 0, -1]], dtype=dtype),
                             '/h': torch.full((2, 1), -0.5, dtype=dtype),
                             '/output': scores.clone()},
            'upper_bounds': {'/pre': torch.tensor([[0, 0, 1], [0, 1, 1]], dtype=dtype),
                             '/h': torch.full((2, 1), -0.5, dtype=dtype),
                             '/output': torch.full((2, 1), 3.25, dtype=dtype)},
            'betas': [{'/pre': torch.tensor([0., 2. * linear_term], dtype=dtype)}
                      for _ in range(2)],
            'depths': [2, 2], 'alphas': {},
            'thresholds': torch.zeros(2, 1, dtype=dtype),
            'cs': torch.ones(2, 1, 1, dtype=dtype),
        }
        ret = {'lower_bounds': {'/output': scores},
               'betas': [{'/pre': torch.tensor([0., 2. * linear_term], dtype=dtype)}
                         for _ in range(2)]}
        before = copy.deepcopy((d['lower_bounds'], d['upper_bounds']))
        point = torch.tensor([[1., 1 / 16, -0.5]], dtype=dtype)
        h = point[:, :1].relu() - 0.5
        reachable = 0.25 - h.relu() + linear_term * point[:, 1:2] + point[:, 1:].relu().sum(1, keepdim=True)
        assert (reachable < 0).all()

        net = mock_net_factory()
        net.device = 'cpu'
        net.x = BoundedTensor(torch.zeros(1, 3, dtype=dtype), PerturbationLpNorm(
            x_L=-torch.ones(1, 3, dtype=dtype), x_U=torch.ones(1, 3, dtype=dtype)))
        net.c = torch.ones(1, 1, 1, dtype=dtype)
        net.alpha_start_nodes = ['/h']
        net.needed_A_dict = {}
        net._expand_tensors = partial(LiRPANet._expand_tensors, net)
        net.net.get_enabled_alpha_activations.return_value = []

        def bound_revised(**kwargs):
            bounds = kwargs['interm_bounds'] | kwargs['reference_bounds']
            # Removing z0<=0 makes h=1/2 reachable in either bounds route.
            assert (bounds['/h'][0] <= h).all() and (h <= bounds['/h'][1]).all()
            assert (bounds['/pre'][0] <= point).all() and (point <= bounds['/pre'][1]).all()
            batch = kwargs['x'][0].shape[0]
            # The relaxed minimum is -1/4 at z0=1, z1=0, z2<=0.
            return torch.full((batch, 1), -0.25, dtype=dtype), None

        def reverify(revised, **kwargs):
            for history, beta in zip(revised['history'], revised['betas']):
                torch.testing.assert_close(beta['/pre'], torch.zeros_like(history['/pre'][2]))
                assert beta['/pre'].dtype == dtype
            result = biccos_verification(
                net, revised, beta=False, fix_interm_bounds=fix_intermediate, **kwargs)
            # The recomputed final bound covers the reachable output.
            assert (result['lower_bounds']['/output'] <= reachable).all()
            return result

        net.net.compute_bounds.side_effect = bound_revised
        net.biccos_verification.side_effect = reverify
        for iteration in (0, 1):
            biccos.update_cut(d, net, ret, enforce_usage=True, domain_visited=0,
                              heuristic=None, iter_idx=iteration)
            cuts = net.cutter.cuts
            for cut in cuts:
                assert cut['c'] == -1
                assert all(layer == 0 and neuron in (0, 1)
                           for layer, neuron in cut['arelu_decision'])
            # The joint truth table is a1<=a0 for t=1 and a0>=1 for t=0.
            for a0, a1 in ((0, 0), (0, 1), (1, 0), (1, 1)):
                allowed = all(sum(coefficient * (a0, a1)[neuron]
                                  for (_, neuron), coefficient in zip(
                                      cut['arelu_decision'], cut['arelu_coeffs']))
                              <= cut['bias'] for cut in cuts)
                assert allowed == (a1 <= a0 if linear_term else bool(a0))
            for endpoint, original in zip(('lower_bounds', 'upper_bounds'), before):
                for name, values in original.items():
                    torch.testing.assert_close(d[endpoint][name], values)

    def test_constraint_strengthening_disabled(self, biccos_factory):
        """Test constraint_strengthening when disabled."""
        biccos = biccos_factory(mode='with_relu')
        biccos.enable_constraint_strengthen = False
        biccos.tmp_cuts = []

        d = {
            'history': [
                {
                    '/relu_0': (
                        torch.tensor([0]),
                        torch.tensor([1]),
                        torch.tensor([0.0]),
                        torch.tensor([0.5]),
                        torch.tensor([1])
                    )
                }
            ]
        }
        ret = {
            'betas': [{'/relu_0': torch.tensor([1.0])}]
        }
        v_idx = torch.tensor([0])

        mock_net = MagicMock()

        biccos.constraint_strengthening(d, mock_net, ret, v_idx, heuristic=None)

        # Should only call original_cut_inference, not biccos_verification
        mock_net.biccos_verification.assert_not_called()


class TestCutInferenceWithHeuristics:
    """Tests for BICCOS.cut_inference with different heuristics."""

    def test_cut_inference_with_random_drop(self, biccos_factory):
        """Test cut_inference with random_drop heuristic."""
        biccos = biccos_factory(mode='with_relu')

        d = {
            'history': [
                {
                    '/relu_0': (
                        torch.tensor([0, 1]),
                        torch.tensor([1, -1]),
                        torch.tensor([0.0, 0.0]),
                        torch.tensor([0.5, 0.5]),
                        torch.tensor([1, 2])
                    )
                }
            ],
            'depths': [1],
            'lower_bounds': {'/relu_0': torch.randn(1, 10)},
            'upper_bounds': {'/relu_0': torch.randn(1, 10) + 1},
            'lAs': {'/relu_0': torch.randn(1, 1, 10)},
            'betas': [None],
        }
        ret = {
            'betas': [{'/relu_0': torch.tensor([0.0, 0.0])}]  # Zero betas to trigger heuristic
        }
        v_idx = torch.tensor([0])

        d_revise, cuts = biccos.cut_inference(d, ret, v_idx, heuristic='random_drop')

        assert isinstance(d_revise, dict)
        assert isinstance(cuts, list)
        assert len(cuts) == 1

    def test_cut_inference_with_neuron_influence_score(self, biccos_factory):
        """Test cut_inference with neuron_influence_score heuristic."""
        biccos = biccos_factory(mode='with_relu')

        d = {
            'history': [
                {
                    '/relu_0': (
                        torch.tensor([0, 1]),
                        torch.tensor([1, -1]),
                        torch.tensor([0.0, 0.0]),
                        torch.tensor([0.8, 0.2]),  # Different scores
                        torch.tensor([1, 2])
                    )
                }
            ],
            'depths': [1],
            'lower_bounds': {'/relu_0': torch.randn(1, 10)},
            'upper_bounds': {'/relu_0': torch.randn(1, 10) + 1},
            'lAs': {'/relu_0': torch.randn(1, 1, 10)},
            'betas': [None],
        }
        ret = {
            'betas': [{'/relu_0': torch.tensor([0.0, 0.0])}]
        }
        v_idx = torch.tensor([0])

        d_revise, cuts = biccos.cut_inference(d, ret, v_idx, heuristic='neuron_influence_score')

        assert isinstance(d_revise, dict)
        assert isinstance(cuts, list)

    def test_cut_inference_with_none_heuristic(self, biccos_factory):
        """Test cut_inference with None heuristic (should always keep neurons)."""
        biccos = biccos_factory(mode='with_relu')

        d = {
            'history': [
                {
                    '/relu_0': (
                        torch.tensor([0]),
                        torch.tensor([1]),
                        torch.tensor([0.0]),
                        torch.tensor([0.5]),
                        torch.tensor([1])
                    )
                }
            ],
            'depths': [1],
            'lower_bounds': {'/relu_0': torch.randn(1, 10)},
            'upper_bounds': {'/relu_0': torch.randn(1, 10) + 1},
            'lAs': {'/relu_0': torch.randn(1, 1, 10)},
            'betas': [None],
        }
        ret = {
            'betas': [{'/relu_0': torch.tensor([0.0])}]  # Zero beta
        }
        v_idx = torch.tensor([0])

        d_revise, cuts = biccos.cut_inference(d, ret, v_idx, heuristic=None)

        # With None heuristic and zero beta, neuron should be dropped
        assert len(cuts[0]['arelu_decision']) == 0

    def test_cut_inference_updates_bounds(self, biccos_factory):
        """Retained phases apply to root bounds across every coordinate."""
        biccos = biccos_factory(mode='with_relu')

        lb_init = torch.tensor([[-2.0, -3.0, -4.0]])
        ub_init = torch.tensor([[4.0, 5.0, 6.0]])

        d = {
            'history': [
                {
                    '/relu_0': (
                        torch.tensor([0, 1]),  # Two neurons
                        torch.tensor([1, -1]),
                        torch.tensor([0.0, 0.0]),
                        torch.tensor([0.5, 0.5]),
                        torch.tensor([1, 2])
                    )
                }
            ],
            'depths': [2],
            'lower_bounds': {'/relu_0': torch.tensor([[0.0, 0.0, 0.0]])},
            'upper_bounds': {'/relu_0': torch.tensor([[1.0, 1.0, 1.0]])},
            'lAs': {'/relu_0': torch.zeros(1, 1, 3)},
            'betas': [None],
        }
        ret = {
            'betas': [{'/relu_0': torch.tensor([1.0, 0.0])}]  # Only first has positive beta
        }
        v_idx = torch.tensor([0])

        # Store initial bounds
        biccos.lb_init['/relu_0'] = lb_init
        biccos.ub_init['/relu_0'] = ub_init

        d_revise, cuts = biccos.cut_inference(d, ret, v_idx, heuristic=None)

        assert cuts == [make_cut([[0, 0]], [1.], bias=0.)]
        torch.testing.assert_close(d_revise['lower_bounds']['/relu_0'],
                                   torch.tensor([[0., -3., -4.]]))
        torch.testing.assert_close(d_revise['upper_bounds']['/relu_0'], ub_init)
        torch.testing.assert_close(d['lower_bounds']['/relu_0'], torch.zeros(1, 3))
        torch.testing.assert_close(d['upper_bounds']['/relu_0'], torch.ones(1, 3))


class TestCutInferenceDepths:
    """Tests for cut_inference handling of depths."""

    def test_cut_inference_with_none_depths(self, biccos_factory):
        """Test cut_inference when depths is None."""
        biccos = biccos_factory(mode='with_relu')

        d = {
            'history': [
                {
                    '/relu_0': (
                        torch.tensor([0]),
                        torch.tensor([1]),
                        torch.tensor([0.0]),
                        torch.tensor([0.5]),
                        None  # depths is None
                    )
                }
            ],
            'depths': [1],
            'lower_bounds': {'/relu_0': torch.randn(1, 10)},
            'upper_bounds': {'/relu_0': torch.randn(1, 10) + 1},
            'lAs': {'/relu_0': torch.randn(1, 1, 10)},
            'betas': [None],
        }
        ret = {
            'betas': [{'/relu_0': torch.tensor([1.0])}]
        }
        v_idx = torch.tensor([0])

        # Should not raise with None depths
        d_revise, cuts = biccos.cut_inference(d, ret, v_idx, heuristic=None)

        assert len(cuts) == 1

    def test_cut_inference_with_mismatched_depths(self, biccos_factory):
        """Test cut_inference when depths length doesn't match relu_status."""
        biccos = biccos_factory(mode='with_relu')

        d = {
            'history': [
                {
                    '/relu_0': (
                        torch.tensor([0, 1]),
                        torch.tensor([1, -1]),
                        torch.tensor([0.0, 0.0]),
                        torch.tensor([0.5, 0.5]),
                        torch.tensor([1])  # Only one depth for two neurons
                    )
                }
            ],
            'depths': [1],
            'lower_bounds': {'/relu_0': torch.randn(1, 10)},
            'upper_bounds': {'/relu_0': torch.randn(1, 10) + 1},
            'lAs': {'/relu_0': torch.randn(1, 1, 10)},
            'betas': [None],
        }
        ret = {
            'betas': [{'/relu_0': torch.tensor([1.0, 1.0])}]
        }
        v_idx = torch.tensor([0])

        # Should handle mismatched depths gracefully (not raise an exception)
        d_revise, cuts = biccos.cut_inference(d, ret, v_idx, heuristic=None)

        # Verify valid output is returned despite mismatched depths
        assert isinstance(d_revise, dict)
        assert isinstance(cuts, list)
        assert len(cuts) == 1
        # The cut should still have valid structure
        assert 'arelu_decision' in cuts[0]
        assert 'arelu_coeffs' in cuts[0]
