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
"""GEAR storage extensions using the unchanged master allocation layouts."""
import torch
import arguments
from tensor_storage import StackTensorStorage, QueueTensorStorage, HugeTensorAllocator


class GrowableStorage:
    @torch.no_grad()
    def widen(self, dim, new_size, fill_value):
        """Grow the non-batch dimension `dim` to `new_size`, filling the new entries with
        `fill_value`. Stored items keep their positions along the batch dimension, so this
        holds for every storage layout."""
        assert dim != self.concat_dim, "Use append() to grow the batch dimension."
        old_size = self.shape[dim]
        if new_size <= old_size:
            return
        self.shape[dim] = new_size
        try:
            new_tensor = self._allocate(self._storage.size(self.concat_dim))
        except BaseException:
            # _allocate reads the new width from self.shape; a failed allocation must
            # leave the logical width matching the storage that is still in place.
            self.shape[dim] = old_size
            raise
        new_tensor.narrow(dim, old_size, new_size - old_size).fill_(fill_value)
        new_tensor.narrow(dim, 0, old_size).copy_(self._storage)
        # Outstanding views retain the previous buffer's allocation.
        self._storage = new_tensor

    @torch.no_grad()
    def move_to(self, device):
        """Move the stored items to `device` (e.g. from the GPU to host memory)."""
        if str(device) == str(self.device):
            return
        used = self.tensor()
        old_storage = self._storage
        self.device = device
        self.use_hugepage = HugeTensorAllocator.is_supported() if device == 'cpu' else False
        capacity = max(old_storage.size(self.concat_dim), 1)
        new_storage = self._allocate(capacity)
        new_storage.narrow(self.concat_dim, 0, self.num_used).copy_(used)
        del used
        del old_storage
        self._storage = new_storage
        if hasattr(self, '_usage_start'):
            self._usage_start = 0


class GrowableStackStorage(GrowableStorage, StackTensorStorage):
    pass


class GrowableQueueStorage(GrowableStorage, QueueTensorStorage):
    pass


def get_tensor_storage(full_shape, initial_size=1024, switching_size=65536,
        dtype=None, device='cpu', concat_dim=0):
    # Avoid preallocating hundreds of GiB/TiB when one domain contains a wide
    # [spec, output] tensor. Storage remains dynamic and grows on demand.
    try:
        elements_per_domain = 1
        for axis, size in enumerate(full_shape):
            if axis != concat_dim:
                elements_per_domain *= int(size)
        element_size = (
            torch.empty(0, dtype=dtype).element_size()
            if dtype is not None else 8)
        initial_budget_bytes = 2 * 1024 ** 3
        if elements_per_domain * element_size > 0:
            byte_cap = max(
                4,
                initial_budget_bytes // (elements_per_domain * element_size))
            initial_size = int(min(initial_size, byte_cap))
    except (TypeError, ValueError, OverflowError):
        pass
    tree_traversal = arguments.Config['bab']['tree_traversal']
    if tree_traversal == 'depth_first':
        return GrowableStackStorage(full_shape, initial_size, switching_size, dtype, device, concat_dim)
    elif tree_traversal == 'breadth_first':
        return GrowableQueueStorage(full_shape, initial_size, switching_size, dtype, device, concat_dim)
    else:
        raise ValueError(f"Unknown tree traversal mode: {tree_traversal}")
