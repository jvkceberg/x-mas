from max.gpu import WARP_SIZE, lane_id
from max.gpu.primitives.warp import shuffle_xor

comptime UNROLL = 8
"""Entries a lane loads at once while counting."""


@always_inline
def warp_sum(value: Int32) -> Int32:
    var total = value
    comptime for offset in [16, 8, 4, 2, 1]:
        total += shuffle_xor(total, UInt32(offset))
    return total


@always_inline
def lengths(
    mask: Pointer[UInt8, ImmutAnyOrigin], b: Int, X: Int, Y: Int
) -> Tuple[Int, Int]:
    """Valid lengths of sample b from its [X, Y] mask: the first column and
    the first row, as mask[:, :, 0].sum(1) and mask[:, 0, :].sum(1) would.

    The whole warp counts both in one pass: each lane takes every
    WARP_SIZE-th entry, and the lanes add up once at the end.
    """
    var base = b * X * Y
    var rows = Int32(0)
    var cols = Int32(0)
    var k = Int(lane_id())
    while k < max(X, Y):
        # UNROLL loads at once, each clamped into the tensor rather than
        # skipped, so they are all in flight together instead of one by one.
        comptime for u in range(UNROLL):
            var at = k + u * WARP_SIZE
            var row = mask[base + min(at, X - 1) * Y]
            var col = mask[base + min(at, Y - 1)]
            rows += Int32(1) if at < X and row != 0 else Int32(0)
            cols += Int32(1) if at < Y and col != 0 else Int32(0)
        k += UNROLL * WARP_SIZE
    return (Int(warp_sum(rows)), Int(warp_sum(cols)))
