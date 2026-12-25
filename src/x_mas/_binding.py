import functools

import mojo.importer  # noqa: F401 ; builds _mas.mojo on import
import torch
from torch import Tensor
from typing_extensions import Self

from . import _mas

_DTYPES = {torch.float32: 0, torch.float16: 1, torch.bfloat16: 2}
"""Input dtypes read as they are. Accumulation is always in float32."""


@functools.cache
def _shared_limit(device: int) -> int:
    """Shared memory a block may opt in to, in bytes."""
    return torch.cuda.get_device_properties(device).shared_memory_per_block_optin


class Duration(Tensor):
    """Number of x each y takes, shaped [B, Y].

    Attributes:
        X: Length of the padded domain, or |X|.
    """

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        return torch._C._disabled_torch_function_impl(func, types, args, kwargs or {})

    def __new__(cls, data: Tensor, *, X: int) -> Self:  # noqa: N803
        return Tensor._make_subclass(cls, data, data.requires_grad)

    def __init__(self, data: Tensor, *, X: int) -> None:  # noqa: N803
        self.X = X

    def to_alignment(self) -> Tensor:
        """Returns the y each x aligns to, shaped [B, X]. x beyond its length maps to -1."""
        ends = self.cumsum(1)
        i = torch.arange(self.X, device=self.device).expand(self.size(0), -1)
        alignment = torch.searchsorted(ends, i.contiguous(), right=True)
        return alignment.masked_fill(i >= ends[:, -1:], -1)

    def to_path(self) -> Tensor:
        """Returns one-hot representation of the alignment, shaped [B, X, Y]."""
        return torch.nn.functional.one_hot(
            self.to_alignment() + 1, num_classes=self.size(1) + 1
        )[..., 1:]


def maximum_alignment(value: Tensor, mask: Tensor) -> Duration:
    r"""Find the most probable alignment given likelihood tensor.

    Given finite sequences x_1, ..., x_X and y_1, ..., y_Y, a monotonic
    alignment is an order-preserving surjection A: [X] -> [Y], i.e.

        i <= i'  =>  A(i) <= A(i')    (monotonicity),

    where [X] = {1, ..., X}.

    This function returns the monotonic alignment that maximizes the total
    log-likelihood:

        A* = argmax_A  sum_{i=1}^{X} log p(x_i | y_{A(i)})

    Args:
        value: Log-likelihood tensor of shape [B, X, Y], where
            value[b, i, j] = log p(x_i | y_j). float16 and bfloat16 are read
            as they are; any other dtype is converted to float32.
        mask: Validity mask of shape [B, X, Y].

    Returns:
        Duration tensor of shape [B, Y], where D[b, j] is the number of
        x_i with A*(i) = j.
    """
    if value.device.type == "cpu":
        raise RuntimeError(
            f"Expected tensors on a non-CPU device, but got device '{value.device}'."
        )
    B, X, Y = value.shape
    if value.dtype not in _DTYPES:
        value = value.to(torch.float32)
    value = value.contiguous()
    # The kernels count the lengths from the mask themselves.
    if mask.dtype != torch.bool:
        mask = mask != 0
    mask = mask.contiguous()
    workspace = value.new_empty(_mas.workspace_size(B, X, Y), dtype=torch.uint8)
    durations = value.new_empty((B, Y), dtype=torch.long)
    _mas.maximum_alignment(
        value.data_ptr(),
        mask.data_ptr(),
        workspace.data_ptr(),
        durations.data_ptr(),
        B,
        X,
        Y,
        _DTYPES[value.dtype],
        _shared_limit(value.device.index),
        value.device.index,
        torch.cuda.current_stream(value.device).cuda_stream,
    )
    return Duration(durations, X=X)
