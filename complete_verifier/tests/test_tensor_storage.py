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
"""Unit tests for tensor_storage.py"""
import gc
import os
import subprocess
import sys
import textwrap
import unittest
import weakref
from unittest.mock import patch

import pytest
import torch

# Add complete_verifier to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tensor_storage import (
    TensorStorage, StackTensorStorage, QueueTensorStorage,
    HugeTensorAllocator
)


class TestTensorStorageDtype(unittest.TestCase):
    """Tests for the dtype contract shared by all tensor storages."""

    def test_tensor_input_owns_storage_dtype(self):
        """Tensor initialization preserves its dtype through storage use."""
        original_default = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float64)
            for storage_cls in (StackTensorStorage, QueueTensorStorage):
                for input_dtype in (torch.float16, torch.int64):
                    with self.subTest(
                            storage=storage_cls.__name__, dtype=input_dtype):
                        data = torch.arange(
                            6, dtype=input_dtype).reshape(2, 3)
                        storage = storage_cls(
                            data, initial_size=2, switching_size=4)
                        self.assertEqual(storage.dtype, input_dtype)
                        self.assertEqual(storage.tensor().dtype, input_dtype)

                        storage.append(torch.ones(
                            3, 3, dtype=input_dtype))
                        self.assertEqual(storage.tensor().dtype, input_dtype)
                        self.assertEqual(storage.pop(1).dtype, input_dtype)
        finally:
            torch.set_default_dtype(original_default)

    def test_explicit_dtype_overrides_tensor_dtype(self):
        """An explicit storage dtype takes precedence over input dtype."""
        data = torch.arange(6, dtype=torch.float64).reshape(2, 3)
        for storage_cls in (StackTensorStorage, QueueTensorStorage):
            with self.subTest(storage=storage_cls.__name__):
                storage = storage_cls(data, dtype=torch.float32)
                self.assertEqual(storage.dtype, torch.float32)
                self.assertEqual(storage.tensor().dtype, torch.float32)
                self.assertTrue(torch.equal(storage.tensor(), data.float()))

    def test_shape_input_uses_default_dtype(self):
        """Shape-only initialization retains the default dtype contract."""
        original_default = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float64)
            for storage_cls in (StackTensorStorage, QueueTensorStorage):
                with self.subTest(storage=storage_cls.__name__):
                    storage = storage_cls((0, 3), initial_size=2)
                    self.assertEqual(storage.dtype, torch.float64)
                    self.assertEqual(storage.tensor().dtype, torch.float64)
        finally:
            torch.set_default_dtype(original_default)


class TestStackTensorStorage(unittest.TestCase):
    """Tests for StackTensorStorage class."""

    def test_init_empty(self):
        """Test initialization with empty storage."""
        storage = StackTensorStorage((0, 10), initial_size=16)
        self.assertEqual(len(storage), 0)
        self.assertEqual(storage.num_used, 0)

    def test_init_with_data(self):
        """Test initialization with initial data tensor."""
        data = torch.randn(5, 10)
        storage = StackTensorStorage(data)
        self.assertEqual(len(storage), 5)
        self.assertTrue(torch.allclose(storage.tensor(), data))

    def test_append_single(self):
        """Test appending a single tensor."""
        storage = StackTensorStorage((0, 10), initial_size=16)
        tensor = torch.randn(4, 10)
        storage.append(tensor)
        self.assertEqual(len(storage), 4)
        self.assertTrue(torch.allclose(storage.tensor(), tensor))

    def test_append_multiple(self):
        """Test appending multiple tensors."""
        storage = StackTensorStorage((0, 10), initial_size=16)
        t1 = torch.randn(3, 10)
        t2 = torch.randn(5, 10)
        storage.append(t1)
        storage.append(t2)
        self.assertEqual(len(storage), 8)
        expected = torch.cat([t1, t2], dim=0)
        self.assertTrue(torch.allclose(storage.tensor(), expected))

    def test_append_triggers_reallocation(self):
        """Test that appending beyond initial size triggers reallocation."""
        storage = StackTensorStorage((0, 10), initial_size=4)
        tensor = torch.randn(10, 10)
        storage.append(tensor)
        self.assertEqual(len(storage), 10)
        self.assertTrue(torch.allclose(storage.tensor(), tensor))

    def test_pop_single(self):
        """Test popping elements from storage."""
        storage = StackTensorStorage((0, 10), initial_size=16)
        tensor = torch.randn(8, 10)
        storage.append(tensor)
        popped = storage.pop(3)
        self.assertEqual(popped.shape, (3, 10))
        self.assertEqual(len(storage), 5)
        self.assertTrue(torch.allclose(popped, tensor[5:8]))

    def test_pop_more_than_available(self):
        """Test popping more elements than available."""
        storage = StackTensorStorage((0, 10), initial_size=16)
        tensor = torch.randn(5, 10)
        storage.append(tensor)
        popped = storage.pop(10)  # Try to pop more than available
        self.assertEqual(popped.shape, (5, 10))
        self.assertEqual(len(storage), 0)

    def test_pop_zero(self):
        """Test popping zero elements."""
        storage = StackTensorStorage((0, 10), initial_size=16)
        tensor = torch.randn(5, 10)
        storage.append(tensor)
        popped = storage.pop(0)
        self.assertEqual(popped.shape, (0, 10))
        self.assertEqual(len(storage), 5)

    def test_pop_negative(self):
        """Test popping negative number of elements (should be treated as 0)."""
        storage = StackTensorStorage((0, 10), initial_size=16)
        tensor = torch.randn(5, 10)
        storage.append(tensor)
        popped = storage.pop(-5)
        self.assertEqual(popped.shape, (0, 10))
        self.assertEqual(len(storage), 5)

    def test_tensor_view(self):
        """Test that tensor() returns correct view."""
        storage = StackTensorStorage((0, 10), initial_size=16)
        t1 = torch.randn(3, 10)
        t2 = torch.randn(2, 10)
        storage.append(t1)
        storage.append(t2)
        result = storage.tensor()
        self.assertEqual(result.shape, (5, 10))

    def test_reorder(self):
        """Test reordering elements in storage."""
        storage = StackTensorStorage((0, 10), initial_size=16)
        tensor = torch.arange(40).reshape(4, 10).float()
        storage.append(tensor)
        indices = torch.tensor([3, 1, 0, 2])
        storage.reorder(4, indices)
        expected = tensor[indices]
        self.assertTrue(torch.allclose(storage.tensor(), expected))

    def test_reorder_partial(self):
        """Test reordering only a portion of elements."""
        storage = StackTensorStorage((0, 10), initial_size=16)
        tensor = torch.arange(50).reshape(5, 10).float()
        storage.append(tensor)
        indices = torch.tensor([2, 0, 1])
        storage.reorder(3, indices)
        # First 3 elements should be reordered
        self.assertTrue(torch.allclose(storage.tensor()[:3], tensor[:3][indices]))
        # Last 2 elements should remain unchanged
        self.assertTrue(torch.allclose(storage.tensor()[3:], tensor[3:]))

    def test_getitem(self):
        """Test indexing into storage."""
        storage = StackTensorStorage((0, 10), initial_size=16)
        tensor = torch.randn(5, 10)
        storage.append(tensor)
        self.assertTrue(torch.allclose(storage[0], tensor[0]))
        self.assertTrue(torch.allclose(storage[2:4], tensor[2:4]))

    def test_sub(self):
        """Test subtraction between storages."""
        s1 = StackTensorStorage((0, 10), initial_size=16)
        s2 = StackTensorStorage((0, 10), initial_size=16)
        t1 = torch.randn(5, 10)
        t2 = torch.randn(5, 10)
        s1.append(t1)
        s2.append(t2)
        result = s1 - s2
        expected = t1 - t2
        self.assertTrue(torch.allclose(result, expected))

    def test_calculate_memory(self):
        """Test memory calculation."""
        storage = StackTensorStorage((0, 10), initial_size=100, dtype=torch.float32)
        tensor = torch.randn(50, 10)
        storage.append(tensor)
        allocated_mb, used_mb = storage.calculate_memory()
        # 100 * 10 * 4 bytes = 4000 bytes allocated
        self.assertGreater(allocated_mb, 0)
        # 50 * 10 * 4 bytes = 2000 bytes used
        self.assertGreater(used_mb, 0)
        self.assertGreater(allocated_mb, used_mb)

    def test_different_concat_dim(self):
        """Test storage with different concatenation dimension."""
        storage = StackTensorStorage((10, 0, 5), initial_size=16, concat_dim=1)
        tensor = torch.randn(10, 4, 5)
        storage.append(tensor)
        self.assertEqual(len(storage), 4)
        self.assertEqual(storage.tensor().shape, (10, 4, 5))

    def test_different_dtype(self):
        """Test storage with different data type."""
        storage = StackTensorStorage((0, 10), initial_size=16, dtype=torch.float64)
        tensor = torch.randn(5, 10, dtype=torch.float64)
        storage.append(tensor)
        self.assertEqual(storage.tensor().dtype, torch.float64)

    def test_exponential_growth(self):
        """Test exponential growth for small tensors."""
        storage = StackTensorStorage((0, 10), initial_size=4, switching_size=1000)
        # Append enough to trigger multiple reallocations
        for _ in range(10):
            storage.append(torch.randn(3, 10))
        self.assertEqual(len(storage), 30)

    def test_linear_growth(self):
        """Test linear growth for large tensors."""
        storage = StackTensorStorage((0, 10), initial_size=100, switching_size=50)
        # Append to trigger linear growth mode
        storage.append(torch.randn(60, 10))
        storage.append(torch.randn(20, 10))
        self.assertEqual(len(storage), 80)


class TestQueueTensorStorage(unittest.TestCase):
    """Tests for QueueTensorStorage class."""

    def test_init_empty(self):
        """Test initialization with empty storage."""
        storage = QueueTensorStorage((0, 10), initial_size=16)
        self.assertEqual(len(storage), 0)
        self.assertEqual(storage.num_used, 0)

    def test_append_single(self):
        """Test appending a single tensor."""
        storage = QueueTensorStorage((0, 10), initial_size=16)
        tensor = torch.randn(4, 10)
        storage.append(tensor)
        self.assertEqual(len(storage), 4)
        self.assertTrue(torch.allclose(storage.tensor(), tensor))

    def test_append_multiple(self):
        """Test appending multiple tensors."""
        storage = QueueTensorStorage((0, 10), initial_size=16)
        t1 = torch.randn(3, 10)
        t2 = torch.randn(5, 10)
        storage.append(t1)
        storage.append(t2)
        self.assertEqual(len(storage), 8)
        expected = torch.cat([t1, t2], dim=0)
        self.assertTrue(torch.allclose(storage.tensor(), expected))

    def test_pop_fifo(self):
        """Test that pop removes from the front (FIFO behavior)."""
        storage = QueueTensorStorage((0, 10), initial_size=16)
        t1 = torch.arange(30).reshape(3, 10).float()
        t2 = torch.arange(30, 50).reshape(2, 10).float()
        storage.append(t1)
        storage.append(t2)
        popped = storage.pop(2)
        self.assertEqual(popped.shape, (2, 10))
        # Should pop first 2 elements (from t1)
        self.assertTrue(torch.allclose(popped, t1[:2]))
        self.assertEqual(len(storage), 3)

    def test_pop_zero(self):
        """Test popping zero elements."""
        storage = QueueTensorStorage((0, 10), initial_size=16)
        tensor = torch.randn(5, 10)
        storage.append(tensor)
        popped = storage.pop(0)
        self.assertEqual(popped.shape, (0, 10))
        self.assertEqual(len(storage), 5)

    def test_circular_buffer_wrap(self):
        """Test circular buffer behavior when wrapping around."""
        storage = QueueTensorStorage((0, 10), initial_size=8)
        # Fill partially
        t1 = torch.randn(5, 10)
        storage.append(t1)
        # Pop some from front
        storage.pop(3)
        self.assertEqual(len(storage), 2)
        # Append more - should wrap around
        t2 = torch.randn(4, 10)
        storage.append(t2)
        self.assertEqual(len(storage), 6)
        # Verify data integrity
        result = storage.tensor()
        expected = torch.cat([t1[3:], t2], dim=0)
        self.assertTrue(torch.allclose(result, expected))

    def test_pop_across_wrap(self):
        """Test popping when data spans the buffer wrap point."""
        storage = QueueTensorStorage((0, 10), initial_size=8)
        # Setup: fill, pop, append to create wrap
        storage.append(torch.randn(6, 10))
        storage.pop(4)  # usage_start = 4
        storage.append(torch.randn(5, 10))  # wraps around
        self.assertEqual(len(storage), 7)
        # Pop across wrap boundary
        popped = storage.pop(5)
        self.assertEqual(popped.shape, (5, 10))
        self.assertEqual(len(storage), 2)

    def test_reorder(self):
        """Test reordering elements in queue storage."""
        storage = QueueTensorStorage((0, 10), initial_size=16)
        tensor = torch.arange(40).reshape(4, 10).float()
        storage.append(tensor)
        indices = torch.tensor([3, 1, 0, 2])
        storage.reorder(4, indices)
        expected = tensor[indices]
        self.assertTrue(torch.allclose(storage.tensor(), expected))

    def test_reorder_with_wrap(self):
        """Test reordering when buffer has wrapped."""
        storage = QueueTensorStorage((0, 10), initial_size=8)
        # Create wrapped state
        storage.append(torch.randn(5, 10))
        storage.pop(3)
        tensor = torch.arange(40).reshape(4, 10).float()
        storage.append(tensor)
        # Clear and add fresh data for reorder test
        storage.pop(len(storage))
        tensor = torch.arange(40).reshape(4, 10).float()
        storage.append(tensor)
        indices = torch.tensor([2, 0, 1, 3])
        storage.reorder(4, indices)
        result = storage.tensor()
        expected = tensor[indices]
        self.assertTrue(torch.allclose(result, expected))

    def test_reorder_raises_on_invalid_num_domains(self):
        """Test that reorder raises ValueError for invalid num_domains."""
        storage = QueueTensorStorage((0, 10), initial_size=16)
        storage.append(torch.randn(3, 10))
        with self.assertRaises(ValueError):
            storage.reorder(5, torch.tensor([0, 1, 2, 3, 4]))

    def test_tensor_makes_contiguous(self):
        """Test that tensor() returns contiguous data."""
        storage = QueueTensorStorage((0, 10), initial_size=8)
        # Create wrapped state
        storage.append(torch.randn(6, 10))
        storage.pop(4)
        storage.append(torch.randn(4, 10))
        # tensor() should reorganize to make data contiguous
        result = storage.tensor()
        self.assertEqual(result.shape[0], 6)
        self.assertTrue(result.is_contiguous())

    def test_calculate_memory(self):
        """Test memory calculation for queue storage."""
        storage = QueueTensorStorage((0, 10), initial_size=100, dtype=torch.float32)
        storage.append(torch.randn(50, 10))
        allocated_mb, used_mb = storage.calculate_memory()
        self.assertGreater(allocated_mb, 0)
        self.assertGreater(used_mb, 0)


class TestHugeTensorAllocator(unittest.TestCase):
    """Tests for HugeTensorAllocator class."""

    def test_is_supported_returns_bool(self):
        """Test that is_supported returns a boolean."""
        result = HugeTensorAllocator.is_supported()
        self.assertIsInstance(result, bool)

    def test_allocate_fallback(self):
        """Test allocation fallback when hugepages not supported."""
        with patch.object(HugeTensorAllocator, 'is_supported', return_value=False):
            with torch.device('meta'):
                tensor = HugeTensorAllocator.allocate((10, 10), torch.float32)
        self.assertEqual(tensor.shape, (10, 10))
        self.assertEqual(tensor.dtype, torch.float32)
        self.assertEqual(tensor.device.type, 'cpu')

    def test_allocate_empty_tensor(self):
        """Test allocation of empty tensor."""
        tensor = HugeTensorAllocator.allocate((0, 10), torch.float32)
        self.assertEqual(tensor.shape, (0, 10))


class TestTensorStorageAttributes(unittest.TestCase):
    """Tests for TensorStorage attribute proxying."""

    def test_shape_attribute(self):
        """Test accessing shape through proxy."""
        storage = StackTensorStorage((0, 10), initial_size=16)
        storage.append(torch.randn(5, 10))
        # Access shape through __getattr__
        self.assertEqual(storage.size(), (5, 10))

    def test_device_attribute(self):
        """Test accessing device through proxy."""
        storage = StackTensorStorage((0, 10), initial_size=16, device='cpu')
        storage.append(torch.randn(5, 10))
        self.assertEqual(storage.tensor().device.type, 'cpu')


@pytest.fixture
def hugepage_cpu_buffers(monkeypatch):
    """Exercise the CPU hugepage policy without allocating any CUDA tensors."""
    if HugeTensorAllocator._libc is None:
        pytest.skip('Hugepage allocation requires Linux libc with madvise')
    monkeypatch.setattr(HugeTensorAllocator, 'is_supported', lambda: True)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)


@pytest.mark.parametrize('dtype', (torch.float32, torch.float64, torch.int64))
@pytest.mark.parametrize('size_bytes', (0, 32, HugeTensorAllocator.ALIGN_SIZE + 32))
@pytest.mark.parametrize('default_device', ('cpu', 'meta'))
def test_hugepage_allocation_shape_dtype_and_alignment(
        hugepage_cpu_buffers, dtype, size_bytes, default_device):
    """Page-aligned CPU buffers preserve shape and dtype across default devices."""
    shape = (2, size_bytes // (2 * dtype.itemsize))
    with torch.device(default_device):
        tensor = HugeTensorAllocator.allocate(shape, dtype)
    assert tensor.shape == shape
    assert tensor.dtype == dtype
    assert tensor.device.type == 'cpu'
    assert tensor.is_contiguous()
    if size_bytes >= HugeTensorAllocator.ALIGN_SIZE:
        assert tensor.data_ptr() % HugeTensorAllocator.ALIGN_SIZE == 0
    tensor.fill_(3)
    assert torch.equal(tensor, torch.full(shape, 3, dtype=dtype))


@pytest.mark.parametrize('storage_cls', (StackTensorStorage, QueueTensorStorage))
def test_popped_hugepage_view_outlives_storage(hugepage_cpu_buffers, storage_cls):
    """A popped view retains its buffer after the domain storage is destroyed."""
    width = HugeTensorAllocator.ALIGN_SIZE // (2 * torch.float64.itemsize)
    data = torch.zeros(2, width, dtype=torch.float64)
    data[:, :2] = torch.tensor([[1., 2.], [3., 4.]], dtype=torch.float64)
    storage = storage_cls(data, initial_size=2)
    popped = storage.pop(1)
    owner = weakref.ref(storage)
    del storage
    gc.collect()
    assert owner() is None
    expected = [[3., 4.]] if storage_cls is StackTensorStorage else [[1., 2.]]
    torch.testing.assert_close(popped[:, :2], data.new_tensor(expected))
    popped[:, :2].add_(1)
    torch.testing.assert_close(popped[:, :2], data.new_tensor(expected) + 1)


@pytest.mark.parametrize('storage_cls', (StackTensorStorage, QueueTensorStorage))
def test_hugepage_storage_growth_preserves_contents(hugepage_cpu_buffers, storage_cls):
    """Growing a stack or a wrapped queue preserves the remaining domain data."""
    width = HugeTensorAllocator.ALIGN_SIZE // (2 * torch.float32.itemsize)
    data = torch.arange(1., 5., dtype=torch.float32)[:, None].expand(4, width)
    storage = storage_cls(data, initial_size=4)
    storage.pop(3)
    # The queue writes across its buffer boundary before the next append grows it.
    storage.append(torch.full((2, width), 5., dtype=torch.float32))
    storage.append(torch.full((2, width), 6., dtype=torch.float32))
    first = 1. if storage_cls is StackTensorStorage else 4.
    expected = torch.tensor([first, 5., 5., 6., 6.], dtype=torch.float32)
    torch.testing.assert_close(storage.tensor()[:, 0], expected)
    torch.testing.assert_close(storage.tensor()[:, -1], expected)


@pytest.mark.parametrize('storage_cls', (StackTensorStorage, QueueTensorStorage))
def test_repeated_hugepage_storages_release_memory(hugepage_cpu_buffers, storage_cls):
    """Repeated BaB-style buffer growth and destruction have bounded host RSS."""
    script = textwrap.dedent('''
        import gc
        import os
        import sys
        import torch
        from tensor_storage import HugeTensorAllocator, StackTensorStorage, QueueTensorStorage

        torch.set_num_threads(1)
        HugeTensorAllocator.is_supported = classmethod(lambda cls: True)
        torch.cuda.is_available = lambda: True
        storage_cls = {'StackTensorStorage': StackTensorStorage,
                       'QueueTensorStorage': QueueTensorStorage}[sys.argv[1]]
        width = 1024 * 1024 // torch.float32.itemsize

        def cycle():
            data = torch.ones(4, width)
            storage = storage_cls(data, initial_size=4)
            storage.append(torch.ones(4, width))
            popped = storage.pop(1)
            del storage, data
            assert popped[0, 0] == 1
            del popped
            gc.collect()

        def rss():
            with open('/proc/self/statm') as status:
                return int(status.read().split()[1]) * os.sysconf('SC_PAGE_SIZE')

        cycle()
        before = rss()
        for _ in range(20):
            cycle()
        print(rss() - before)
    ''')
    result = subprocess.run(
        [sys.executable, '-c', script, storage_cls.__name__],
        cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        capture_output=True, text=True, timeout=60, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    # Allow allocator caching; retaining each final 8 MiB buffer grows by 160 MiB.
    assert int(result.stdout.strip()) < 64 * 1024 * 1024


if __name__ == '__main__':
    unittest.main()
