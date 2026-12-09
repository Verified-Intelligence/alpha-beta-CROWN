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
"""
AlphaValueData: A batch of Alpha **values**, mainly used in BaB interations.
AlphaFullInfoData: A batch of Alpha **values and related auxilaries**, used during .build() stage.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import torch

from auto_LiRPA.sdp.activation import clear_split_state, split_group
from state.traits_mixin import DictLikeMixIn
from utils import transfer_obj

if TYPE_CHECKING:
    from beta_CROWN_solver import LiRPANet

# `part` keeps the final node plus configured optimized intermediates;
# `all` keeps every starting node present in the network.
AlphaDataStartingNodeScope = Literal["part", "all"]
# Prefix of the BaB domain entries that hold the SDP-CROWN state of an activation.
SDP_DOMAIN_PREFIX = "__sdp_crown__:"


def sdp_state_dicts(activation):
    """The SDP-CROWN state on an activation, `{group: {start node: tensor}}`.

    It has alpha's layout `[side, spec, batch, ...]` (one dummy side), so it travels with alpha.
    """
    return getattr(activation, "sdp_split", {})


def resolve_alpha_storage_dtype(
    configured_dtype: str,
    *,
    reproduce_alpha_bounds: bool,
) -> torch.dtype | None:
    """Resolve the dtype used for alpha tensors stored between BaB updates.

    Args:
        configured_dtype: Value of the ``alpha_dtype`` verifier option.
        reproduce_alpha_bounds: Whether stored alpha must reproduce the bound
            that produced it without a lossy dtype conversion.

    Returns:
        ``torch.float16`` when compact storage is enabled, or ``None`` to
        preserve the source tensor dtype.
    """
    if configured_dtype == "float16" and not reproduce_alpha_bounds:
        return torch.float16
    return None


@dataclass
class AlphaValueData(DictLikeMixIn):
    """
    A batch of Alpha **values**, mainly used in BaB interations.

    Format
    {activation_layer -> {
                final_layer -> tensor(2,1,batch,fixed_number),
                ... -> ...
            }
        ...
    }
    """

    _data: dict

    @staticmethod
    def _add_sdp_values(
        raw_data: dict,
        net: "LiRPANet",
        *,
        kept_start_nodes=None,
        move: bool = False,
    ):
        """Add the SDP-CROWN state of the activations under `SDP_DOMAIN_PREFIX` names."""
        for activation in net.net.get_enabled_alpha_activations():
            # Under its own prefix the state keeps its dtype when alpha is stored in float16.
            for parameter_name, parameter_dict in sdp_state_dicts(activation).items():
                storage_name = (
                    f"{SDP_DOMAIN_PREFIX}{parameter_name}:{activation.name}"
                )
                values = {}
                for spec_name, value in parameter_dict.items():
                    if (kept_start_nodes is not None
                            and spec_name not in kept_start_nodes):
                        continue
                    if not isinstance(value, torch.Tensor):
                        continue
                    values[spec_name] = value.detach()
                    if move:
                        parameter_dict[spec_name] = ValueError(
                            "SDP parameter has been moved into BaB domain storage."
                        )
                if values:
                    raw_data[storage_name] = values

    @staticmethod
    def from_net_part(
        net: "LiRPANet",
        *,
        move: bool = False,
    ) -> "AlphaValueData":
        """
        Extract alpha values from the network with part scope (alpha_start_nodes).
        Args:
            net: The network to extract from.
            move: If True, remove the alpha values from the network after extraction.
        Returns:
            An AlphaValueData instance containing the extracted alpha values
        """
        net.alpha_drop_unused()
        alpha_start_nodes = net.alpha_start_nodes
        raw_alpha_by_layer = {}
        optimizable_activations = net.net.get_enabled_alpha_activations()

        for m in optimizable_activations:
            raw_alpha_by_layer[m.name] = {}
            for spec_name, alpha in m.alpha.items():
                if spec_name in alpha_start_nodes:
                    raw_alpha_by_layer[m.name][spec_name] = alpha.detach()
                    if move:
                        m.alpha[spec_name] = ValueError(
                            "Alpha has been popped and is no longer available "
                            "before assigning it again."
                        )

        AlphaValueData._add_sdp_values(
            raw_alpha_by_layer, net,
            kept_start_nodes=alpha_start_nodes, move=move)
        return AlphaValueData(_data=raw_alpha_by_layer)

    @staticmethod
    def from_net_full(
        net: "LiRPANet",
        *,
        move: bool = False,
    ) -> "AlphaValueData":
        """
        Extract alpha values from the network with full scope (all nodes).
        Args:
            net: The network to extract from.
            move: If True, remove the alpha values from the network after extraction.
        Returns:
            An AlphaValueData instance containing the extracted alpha values
        """
        raw_alpha_by_layer = {}
        optimizable_activations = net.net.get_enabled_alpha_activations()

        for m in optimizable_activations:
            raw_alpha_by_layer[m.name] = {}
            for spec_name, alpha in m.alpha.items():
                raw_alpha_by_layer[m.name][spec_name] = alpha.detach()
                if move:
                    m.alpha[spec_name] = ValueError(
                        "Alpha has been popped and is no longer available "
                        "before assigning it again."
                    )

        AlphaValueData._add_sdp_values(
            raw_alpha_by_layer, net, move=move)
        return AlphaValueData(_data=raw_alpha_by_layer)

    @staticmethod
    def from_net(
        net: "LiRPANet",
        *,
        starting_node_scope: Literal["part", "all"],
        move: bool = False,
    ) -> "AlphaValueData":
        """
        Extract alpha values from the network.
        Args:
            net: The network to extract from.
            starting_node_scope: The scope of starting nodes to extract. Additionally, if "part", call net.alpha_drop_unused() first.
            move: If True, remove the alpha values from the network after extraction.
        Returns:
            An AlphaValueData instance containing the extracted alpha values
        """
        if starting_node_scope == "part":
            return AlphaValueData.from_net_part(net, move=move)
        elif starting_node_scope == "all":
            return AlphaValueData.from_net_full(net, move=move)
        else:
            raise ValueError(f"Unknown starting_node_scope: {starting_node_scope}")

    @staticmethod
    def from_domain_dict(d: dict) -> "AlphaValueData":
        """Create AlphaValueData from a domain dictionary from pick_out."""
        assert "alphas" in d
        return AlphaValueData(_data=d["alphas"])

    def attach_to_net(self, net: "LiRPANet"):
        """
        Attach all stored alpha values to the network.

        Args:
            net: The network to attach to.
        """

        # Replace the nodes' whole split-PDHG state, including groups these domains lack.
        clear_split_state(net.net)
        for storage_name, values in self._data.items():
            if not storage_name.startswith(SDP_DOMAIN_PREFIX):
                continue
            encoded = storage_name[len(SDP_DOMAIN_PREFIX):]
            parameter_name, layer_name = encoded.split(":", maxsplit=1)
            # Not optimizer leaves: kept as stored, without gradients.
            group = split_group(net.net[layer_name], parameter_name)
            for spec_name, value in values.items():
                group[spec_name] = value.detach()

        optimizable_activations = net.net.get_enabled_alpha_activations()
        for m in optimizable_activations:
            layer_alpha = self._data.get(m.name)
            if not layer_alpha:
                continue
            if m.output_dtype is None:
                raise RuntimeError(
                    f'Cannot restore alpha for {m.name} without its '
                    'graph output dtype.')
            for spec_name, alpha in layer_alpha.items():
                # Domain storage may reduce alpha precision; optimization
                # resumes with the dtype owned by the computation graph.
                m.alpha[spec_name] = alpha.to(
                    device=net.device, dtype=m.output_dtype
                ).detach().requires_grad_(True)

    def clone_tensor(self) -> "AlphaValueData":
        """Clone all tensors in the data structure."""
        new_dict = AlphaValueData(_data={})
        for layer_name, layer_alpha in self.items():
            if isinstance(layer_alpha, dict):
                new_dict[layer_name] = {
                    spec_name: alpha.clone() for spec_name, alpha in layer_alpha.items()
                }
            else:
                raise ValueError("Unexpected alpha structure.")

        return new_dict

    def mask_batch_dim_inplace(self, batch_mask) -> "AlphaValueData":
        """Inplace mask the batch dimension."""
        for _, layer_alpha in self.items():
            if isinstance(layer_alpha, dict):
                for spec_name, alpha in layer_alpha.items():
                    layer_alpha[spec_name] = alpha[:, :, batch_mask, ...]
            else:
                raise ValueError("Unexpected alpha structure.")
        return self

    def mask_batch_dim(self, batch_mask) -> "AlphaValueData":
        """Return a new AlphaValueData with the batch dimension masked."""
        new_dict = AlphaValueData(_data={})
        for layer_name, layer_alpha in self.items():
            if isinstance(layer_alpha, dict):
                new_dict[layer_name] = {
                    spec_name: alpha[:, :, batch_mask, ...]
                    for spec_name, alpha in layer_alpha.items()
                }
            else:
                raise ValueError("Unexpected alpha structure.")
        return new_dict

    def to(self, *, device=None, dtype=None, non_blocking=False) -> "AlphaValueData":
        """Return a new AlphaValueData with tensors moved to the specified device and/or dtype."""
        new_dict = AlphaValueData(_data={})
        for layer_name, layer_alpha in self.items():
            if isinstance(layer_alpha, dict):
                layer_dtype = (
                    None if layer_name.startswith(SDP_DOMAIN_PREFIX)
                    else dtype
                )
                new_dict[layer_name] = {
                    spec_name: alpha.to(
                        device=device, dtype=layer_dtype,
                        non_blocking=non_blocking
                    )
                    for spec_name, alpha in layer_alpha.items()
                }
            else:
                raise ValueError("Unexpected alpha structure.")
        return new_dict


@dataclass
class AlphaFullInfoData(DictLikeMixIn):
    """
    A batch of Alpha **values and related auxilaries**, used during .build() stage.

    For each layer, store its full information. Used during initialization stage.
    (e.g. layer.alpha/layer.alpha_lookup_idx/layer.alpha_indices/layer.init)

    Format:
    {activation_layer -> {
                final_layer -> {alpha-> tensor(2,1,batch,fixed_number), alpha_lookup_idx -> ..., ... -> ...}
                ... -> ...
            }
        ...
    }
    """

    _data: dict

    @staticmethod
    def from_net_part(
        net: "LiRPANet",
        *,
        move: bool = False,
    ) -> "AlphaFullInfoData":
        """
        Extract full alpha info from the network with part scope (alpha_start_nodes).
        Args:
            net: The network to extract from.
            move: If True, remove the alpha values from the network after extraction.
        Returns:
            An AlphaFullInfoData instance containing the extracted alpha values
        """
        net.alpha_drop_unused()
        raw_alpha_by_layer = {}
        optimizable_activations = net.net.get_enabled_alpha_activations()

        for m in optimizable_activations:
            if not move:
                raw_alpha_by_layer[m.name] = m.dump_alpha()
            else:
                raw_alpha_by_layer[m.name] = m.pop_alpha()

        sdp_values = {}
        AlphaValueData._add_sdp_values(
            sdp_values, net,
            kept_start_nodes=net.alpha_start_nodes, move=move)
        raw_alpha_by_layer.update({
            name: {"alpha": values}
            for name, values in sdp_values.items()
        })
        return AlphaFullInfoData(_data=raw_alpha_by_layer)

    @staticmethod
    def from_net_full(
        net: "LiRPANet",
        *,
        move: bool = False,
    ) -> "AlphaFullInfoData":
        """
        Extract full alpha info from the network with full scope (all nodes).
        Args:
            net: The network to extract from.
            move: If True, remove the alpha values from the network after extraction.
        Returns:
            An AlphaFullInfoData instance containing the extracted alpha values
        """
        raw_alpha_by_layer = {}
        optimizable_activations = net.net.get_enabled_alpha_activations()

        for m in optimizable_activations:
            if not move:
                raw_alpha_by_layer[m.name] = m.dump_alpha()
            else:
                raw_alpha_by_layer[m.name] = m.pop_alpha()

        sdp_values = {}
        AlphaValueData._add_sdp_values(
            sdp_values, net, move=move)
        raw_alpha_by_layer.update({
            name: {"alpha": values}
            for name, values in sdp_values.items()
        })
        return AlphaFullInfoData(_data=raw_alpha_by_layer)

    @staticmethod
    def from_net(
        net: "LiRPANet",
        *,
        starting_node_scope: Literal["part", "all"],
        move: bool = False,
    ) -> "AlphaFullInfoData":
        """
        Extract full alpha info from the network, including alpha tensor and other related info.
        Args:
            net: The network to extract from.
            starting_node_scope: The scope of starting nodes to extract. Additionally, if "part", call net.alpha_drop_unused() first.
            move: If True, remove the alpha values from the network after extraction.
        Returns:
            An AlphaFullInfoData instance containing the extracted alpha values
        """
        if starting_node_scope == "part":
            return AlphaFullInfoData.from_net_part(net, move=move)
        elif starting_node_scope == "all":
            return AlphaFullInfoData.from_net_full(net, move=move)
        else:
            raise ValueError(f"Unknown starting_node_scope: {starting_node_scope}")

    def to(self, *, device=None, dtype=None, non_blocking=False) -> "AlphaFullInfoData":
        """Return a new AlphaFullInfoData with tensors moved to the specified device and/or dtype."""
        new_dict = AlphaFullInfoData(_data={})
        for layer_name, layer_alpha in self.items():
            if isinstance(layer_alpha, dict):
                # The SDP state keeps its dtype (no float16 storage).
                sdp_layer = layer_name.startswith(SDP_DOMAIN_PREFIX)
                new_dict[layer_name] = {
                    item_name: transfer_obj(
                        item,
                        device=device,
                        dtype=dtype if item_name == 'alpha' and not sdp_layer else None,
                        non_blocking=non_blocking,
                    )
                    for item_name, item in layer_alpha.items()
                }
            else:
                raise ValueError("Unexpected alpha structure.")
        return new_dict
