from std.bit import count_trailing_zeros
from max.gpu import WARP_SIZE, block_idx, lane_id
from max.gpu.memory import AddressSpace
from max.gpu.primitives.warp import shuffle_idx, vote

from .mask import lengths
from .bits import Word, bit_of, word_of


@always_inline
def finish(
    durations: Pointer[Int64, MutAnyOrigin], j: Int, count: Int, n_y: Int, Y: Int
):
    """Row 0 is the rest of j; zero what the path never reached."""
    var lane = Int(lane_id())
    if lane == 0:
        durations[j] = Int64(count)
    for outside in range(lane, j, WARP_SIZE):
        durations[outside] = 0
    for outside in range(n_y + lane, Y, WARP_SIZE):
        durations[outside] = 0


def walk_shared[
    K: Int
](
    moves: Pointer[Scalar[Word], MutUntrackedOrigin, address_space = AddressSpace.SHARED],
    X: Int,
    n_x: Int,
    n_y: Int,
    durations: Pointer[Int64, MutAnyOrigin],
    Y: Int,
):
    """Walk moves [words, X] back from the end, one warp, into durations.

    Lane l takes row start - l. While the path stays at j, every lane checks
    column j of its row and vote gathers them into one word: its lowest set
    bit past the rows already walked is the row where the path leaves j, and
    the rows walked until then are the duration. So the serial steps are
    about (moves + X / WARP_SIZE) instead of X.
    """
    var lane = Int(lane_id())
    var j = n_y - 1
    var count = 0
    var start = n_x - 1
    while start >= 1:
        var rows = min(WARP_SIZE, start)
        var walked = 0
        while True:
            var moved = False
            if lane < rows and lane >= walked and j > 0:
                var word = moves[word_of[K](j) * X + start - lane]
                moved = (word >> Scalar[Word](bit_of[K](j))) & 1 != 0
            var leaves = vote[Word](moved)
            if leaves == 0:
                count += rows - walked
                break
            var at = Int(count_trailing_zeros(leaves))
            count += at - walked + 1
            if lane == 0:
                durations[j] = Int64(count)
            count = 0
            j -= 1
            walked = at + 1
        start -= WARP_SIZE
    finish(durations, j, count + 1, n_y, Y)


def backward[
    K: Int
](
    moves: Pointer[Scalar[Word], ImmutAnyOrigin],
    mask: Pointer[UInt8, ImmutAnyOrigin],
    durations: Pointer[Int64, MutAnyOrigin],
    B_: Int64,
    X_: Int64,
    Y_: Int64,
    words_: Int64,
):
    """Walk moves [B, words, X] back from the end, when they live in DRAM.

    For prefetch, a warp walks WARP_SIZE rows at a time. Each lane loads the
    words of its own row that j can fall in, and the walk takes them from
    that lane in turn. Within WARP_SIZE rows j drops below its chunk at most
    once, so the words of this chunk and the one before are enough.
    """
    comptime WINDOW = 2 * K
    var B = Int(B_)
    var X = Int(X_)
    var Y = Int(Y_)
    var words = Int(words_)
    var b = Int(block_idx.x)
    var lane = Int(lane_id())
    var n_x, n_y = lengths(mask, b, X, Y)

    var j = n_y - 1
    var count = 0
    var start = n_x - 1
    while start > 0:
        var row = start - lane
        var first = (j // (WARP_SIZE * K) - 1) * K
        var window = SIMD[Word, WINDOW](0)
        if row >= 1:
            comptime for w in range(WINDOW):
                if first + w >= 0:
                    window[w] = moves[(b * words + first + w) * X + row]
        for step in range(min(WARP_SIZE, start)):
            count += 1
            var wanted = word_of[K](j) - first
            var word = Scalar[Word](0)
            comptime for w in range(WINDOW):
                if wanted == w:
                    word = window[w]
            var taken = shuffle_idx(word, UInt32(step))
            if (taken >> Scalar[Word](bit_of[K](j))) & 1 != 0:
                if lane == 0:
                    durations[b * Y + j] = Int64(count)
                count = 0
                j -= 1
        start -= WARP_SIZE
    finish(durations + b * Y, j, count + 1, n_y, Y)
