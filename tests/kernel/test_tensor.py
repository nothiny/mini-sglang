from __future__ import annotations

import pytest
import torch
from minisgl.kernel import test_tensor as kernel_test_tensor


def test_tensor_copy_to_available_cuda_device() -> None:
    if torch.cuda.device_count() < 2:
        pytest.skip("kernel test module currently requires two CUDA devices")
    x = torch.empty((12, 2048), dtype=torch.int32, device="cpu")[:, :1024]
    y = torch.empty((12, 1024), dtype=torch.int64, device="cuda:1")
    kernel_test_tensor(x, y)


if __name__ == "__main__":
    test_tensor_copy_to_available_cuda_device()
