from std.math import ceildiv
from std.sys import size_of
from std.utils import StaticTuple
from std.utils.numerics import neg_inf
from max.gpu import (
    MAX_THREADS_PER_BLOCK_METADATA,
    WARP_SIZE,
    barrier,
    block_dim,
    block_idx,
    lane_id,
    warp_id,
)
from max.gpu.memory import AddressSpace, external_memory
from max.gpu.primitives.warp import shuffle_up, vote

from .backward import walk_shared
from .mask import lengths
from .bits import Word, column

comptime F32 = DType.float32


@always_inline
def load_row[
    dtype: DType, K: Int, aligned: Bool
](
    q: Pointer[Scalar[dtype], ImmutAnyOrigin],
    i: Int,
    X: Int,
    Y: Int,
    chunk: Int,
    lane: Int,
) -> SIMD[dtype, K]:
    """Row i of the K columns lane holds, as stored.

    Row and columns are clamped into the tensor instead of skipped, so every
    lane loads without a branch: a branch would make the loaded value
    conditional, and the compiler would then copy it before it arrives,
    waiting for DRAM. What a clamped load reads is never used.

    It stays in dtype until used: converting here would wait for the load
    and undo the prefetch. aligned (Y % K == 0) allows one vector load.
    """
    var at = q + min(i, X - 1) * Y
    comptime if aligned:
        return (at + min(column[K](chunk, lane, 0), Y - K)).load[
            width=K, alignment = K * size_of[dtype]()
        ]()
    else:
        var row = SIMD[dtype, K]()
        comptime for k in range(K):
            row[k] = (at + min(column[K](chunk, lane, k), Y - 1)).load()
        return row


@__llvm_metadata(
    MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](
        Int32(max_warps * WARP_SIZE)
    )
)
def forward[
    dtype: DType,
    K: Int,
    D: Int,
    shared_moves: Bool,
    solo: Bool,
    aligned: Bool,
    max_warps: Int,
](
    value: Pointer[Scalar[dtype], ImmutAnyOrigin],
    mask: Pointer[UInt8, ImmutAnyOrigin],
    moves: Pointer[Scalar[Word], MutAnyOrigin],
    halos: Pointer[Float32, MutAnyOrigin],
    durations: Pointer[Int64, MutAnyOrigin],
    B_: Int64,
    X_: Int64,
    Y_: Int64,
    words_: Int64,
):
    """Accumulate value along X and record in moves whether each step moved.

    moves[i, j] := whether score[i, j] prefers score[i-1, j-1] or not.

    For parallelism, value is split along Y into tiles of the block's width,
    each spanning all of X, processed in order. A warp holds WARP_SIZE * K
    contiguous columns, K to a lane, so only the first column of a lane
    comes from its neighbor. The left edge of a warp comes through shared
    memory, and that of a tile through halos [B, X, 2].

    q is loaded D rows ahead of use, so a row does not wait on DRAM.

    With solo, one warp covers Y in one tile: there is no neighbor, so no
    halo and no barrier per row.

    With shared_moves, moves [words, X] live in shared memory and warp 0
    walks them back into durations right after. Otherwise they go to
    moves [B, words, X] for the backward kernel.
    """
    var B = Int(B_)
    var X = Int(X_)
    var Y = Int(Y_)
    var words = Int(words_)
    var b = Int(block_idx.x)
    var warp = Int(warp_id())
    var lane = Int(lane_id())
    var num_warps = Int(block_dim.x) // WARP_SIZE
    var n_x, n_y = lengths(mask, b, X, Y)
    var q = value + b * X * Y
    var neg = neg_inf[F32]()

    # Dynamic shared memory: the warp halos [num_warps, 2], then the moves.
    var warp_halos = external_memory[
        Float32, address_space = AddressSpace.SHARED, alignment=16, name="smem"
    ]()
    var shared = external_memory[
        Scalar[Word], address_space = AddressSpace.SHARED, alignment=16, name="smem_moves"
    ]() + 2 * num_warps

    var width = num_warps * WARP_SIZE * K
    for tile in range(ceildiv(n_y, width)):
        var chunk = tile * num_warps + warp
        var live = chunk * WARP_SIZE * K < n_y
        var stay = SIMD[F32, K](neg)
        if tile == 0 and warp == 0 and lane == 0:
            stay[0] = q.load().cast[F32]()
        # One slot more than D, so a load never lands in a register whose
        # value is still to be used: that would need a copy, which waits.
        comptime RING = D + 1
        var ahead = StaticTuple[SIMD[dtype, K], RING]()
        comptime for d in range(D):
            ahead[d] = load_row[dtype, K, aligned](q, 1 + d, X, Y, chunk, lane)

        # The previous tile may still be reading what step 1 overwrites.
        barrier()
        var i = 1
        while i < n_x:
            # Unrolled by RING so that the ring index is known at compile
            # time. No guard on i: the last rows past n_x (fewer than RING)
            # compute what is never stored, and a guard would bring back the
            # copies the spare slot avoids.
            comptime for d in range(RING):
                var row = ahead[d].cast[F32]()
                ahead[(d + D) % RING] = load_row[dtype, K, aligned](
                    q, i + D, X, Y, chunk, lane
                )

                var halo = neg
                comptime if not solo:
                    # Send the right edge of row i-1 to the right neighbor.
                    if lane == WARP_SIZE - 1 and i < n_x:
                        if warp == num_warps - 1:
                            halos[(b * X + i - 1) * 2 + tile % 2] = stay[K - 1]
                        else:
                            warp_halos[warp * 2 + i % 2] = stay[K - 1]
                    barrier()
                    if warp == 0:
                        if tile > 0:
                            halo = halos[(b * X + min(i, n_x) - 1) * 2 + 1 - tile % 2]
                    else:
                        halo = warp_halos[(warp - 1) * 2 + i % 2]

                var move = SIMD[F32, K]()
                var left = shuffle_up(stay[K - 1], 1)
                move[0] = halo if lane == 0 else left
                comptime for k in range(1, K):
                    move[k] = stay[k - 1]

                comptime for k in range(K):
                    var bits = vote[Word](move[k] > stay[k])
                    if lane == 0 and live and i < n_x:
                        var n = chunk * K + k
                        comptime if shared_moves:
                            shared[n * X + i] = bits
                        else:
                            moves[(b * words + n) * X + i] = bits

                comptime for k in range(K):
                    stay[k] = (
                        max(stay[k], move[k]) + row[k]
                    ) if column[K](chunk, lane, k) < n_y else neg
                i += 1

    comptime if shared_moves:
        barrier()
        if warp == 0:
            walk_shared[K](shared, X, n_x, n_y, durations + b * Y, Y)
