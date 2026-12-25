from max.gpu import WARP_SIZE

comptime WORD_BITS = WARP_SIZE
"""How many booleans a word holds."""

comptime Word: DType = .uint32 if WORD_BITS == 32 else .uint64


@always_inline
def column[K: Int](chunk: Int, lane: Int, k: Int) -> Int:
    """Column of the k-th value of lane, in the chunk a warp holds.

    A chunk is WARP_SIZE * K columns, and each lane holds K contiguous ones.
    """
    return (chunk * WARP_SIZE + lane) * K + k


@always_inline
def word_of[K: Int](j: Int) -> Int:
    """Which word holds column j.

    The k-th value of every lane of a chunk is voted into one word, so chunk
    c fills words c*K ..< (c+1)*K.
    """
    return (j // (WARP_SIZE * K)) * K + j % K


@always_inline
def bit_of[K: Int](j: Int) -> Int:
    """Which bit of word_of(j) holds column j: the lane that holds it."""
    return (j % (WARP_SIZE * K)) // K
