from std.bit import log2_floor
from std.math import ceildiv
from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder
from std.sys import size_of
from max.gpu import WARP_SIZE
from max.gpu.host import DeviceAttribute, DeviceContext, DeviceStream, FuncAttribute
from max.gpu.host.func_attribute import Attribute

from kernels.backward import backward
from kernels.bits import WORD_BITS, Word
from kernels.forward import forward

comptime MAX_WARPS = 32
"""How many warps a block takes at most: 1024 threads on every NVIDIA GPU."""

comptime MAX_VALUES_PER_LANE = 16
"""values_per_lane is compiled for each power of two up to this."""

comptime MAX_SOLO_VALUES = 4
"""Values per lane up to which one warp takes Y on its own."""


@export
def PyInit__mas() abi("C") -> PythonObject:
    """Build the _mas module for Python."""
    try:
        var module = PythonModuleBuilder("_mas")
        module.def_function[workspace_size]("workspace_size")
        module.def_function[maximum_alignment]("maximum_alignment")
        return module.finalize()
    except e:
        abort(String("X-MAS: failed to build the module: ", e))


struct Shape(ImplicitlyCopyable):
    """[B, X, Y] and the quantities forward derives from Y."""

    var B: Int
    var X: Int
    var Y: Int

    def __init__(
        out self, B: PythonObject, X: PythonObject, Y: PythonObject
    ) raises:
        self.B = Int(py=B)
        self.X = Int(py=X)
        self.Y = Int(py=Y)

    def values_per_lane(self, ctx: DeviceContext) raises -> Int:
        """The fewest values per lane that fit Y in a single tile.

        It stops at MAX_VALUES_PER_LANE.
        """
        var max_warps = (
            ctx.get_attribute(DeviceAttribute.MAX_THREADS_PER_BLOCK)
            // WARP_SIZE
        )
        var values_per_lane = 1
        while (
            max_warps * values_per_lane * WARP_SIZE < self.Y
            and values_per_lane < MAX_VALUES_PER_LANE
        ):
            values_per_lane *= 2
        return values_per_lane

    def num_warps(self, values_per_lane: Int) -> Int:
        """Warps a block takes to cover Y with values_per_lane."""
        return min(ceildiv(self.Y, values_per_lane * WARP_SIZE), MAX_WARPS)

    def words(self, values_per_lane: Int) -> Int:
        """Words of moves per row: whole chunks of WARP_SIZE * K columns."""
        return (
            ceildiv(self.Y, WORD_BITS * values_per_lane) * values_per_lane
        )


@fieldwise_init
struct Workspace(ImplicitlyCopyable):
    """Memory the kernels pass to each other within a call: the tile halos,
    then the moves when they do not fit in shared memory.

    The caller allocates it on torch's stream: a DeviceStream can't allocate,
    and memory from ctx would live on another stream.
    """

    var address: Int
    var shape: Shape

    @staticmethod
    def size(shape: Shape) -> Int:
        """Bytes of workspace for shape, enough for any values_per_lane."""
        return Self._moves_offset(shape) + (
            shape.B
            * (ceildiv(shape.Y, WORD_BITS) + MAX_VALUES_PER_LANE)
            * shape.X
            * size_of[Word]()
        )

    @staticmethod
    def _moves_offset(shape: Shape) -> Int:
        return shape.B * shape.X * 2 * size_of[Float32]()

    def halos(self) -> Pointer[Float32, MutAnyOrigin]:
        """The tile halos, [B, X, 2], at the start."""
        return Pointer[Float32, MutAnyOrigin](unsafe_from_address=self.address)

    def moves(self) -> Pointer[Scalar[Word], MutAnyOrigin]:
        """The moves, [B, words, X], right after the halos."""
        return Pointer[Scalar[Word], MutAnyOrigin](
            unsafe_from_address=self.address + Self._moves_offset(self.shape)
        )


def workspace_size(
    B: PythonObject, X: PythonObject, Y: PythonObject
) raises -> PythonObject:
    """Bytes of workspace for an input of [B, X, Y]."""
    return PythonObject(Workspace.size(Shape(B, X, Y)))


def maximum_alignment(
    value: PythonObject,
    mask: PythonObject,
    workspace: PythonObject,
    durations: PythonObject,
    B: PythonObject,
    X: PythonObject,
    Y: PythonObject,
    dtype: PythonObject,
    shared_limit: PythonObject,
    device: PythonObject,
    stream: PythonObject,
) raises -> PythonObject:
    """Find the durations of the most probable alignment, on torch's stream.

    value, mask, workspace and durations are addresses of torch tensors; mask
    is a contiguous bool [B, X, Y].
    dtype is 0, 1, 2 for float32, float16, bfloat16. shared_limit is the
    opt-in shared memory per block of the device, in bytes.
    """
    var shape = Shape(B, X, Y)
    var ctx = DeviceContext(Int(py=device))
    var torch_stream = ctx.create_external_stream(
        Pointer[NoneType, MutAnyOrigin](unsafe_from_address=Int(py=stream))
    )
    var call = Call(
        shape,
        Int(py=value),
        Int(py=mask),
        Workspace(Int(py=workspace), shape),
        Int(py=durations),
        Int(py=shared_limit),
    )
    var code = Int(py=dtype)
    if code == 0:
        launch_any[DType.float32](ctx, torch_stream, call)
    elif code == 1:
        launch_any[DType.float16](ctx, torch_stream, call)
    else:
        launch_any[DType.bfloat16](ctx, torch_stream, call)
    return PythonObject(None)


@fieldwise_init
struct Call(ImplicitlyCopyable):
    var shape: Shape
    var value: Int
    var mask: Int
    var workspace: Workspace
    var durations: Int
    var shared_limit: Int


def launch_any[
    dtype: DType
](ctx: DeviceContext, stream: DeviceStream, call: Call) raises:
    var shape = call.shape
    # One warp when it covers Y in one tile: then no barrier per row, which
    # is what short inputs are made of. It needs no more than MAX_SOLO_VALUES.
    comptime for p in range(log2_floor(MAX_SOLO_VALUES) + 1):
        comptime candidate = 1 << p
        if candidate * WARP_SIZE >= shape.Y and (
            candidate == 1 or candidate * WARP_SIZE < 2 * shape.Y
        ):
            if launch_shape[dtype, candidate, 4, True, 1](
                ctx, stream, call, 1, False
            ):
                return

    # Try from what Y wants downward, and within a values_per_lane from the
    # deepest prefetch downward: launch declines whatever spills. D = 8 was
    # fastest on A10 for one value per lane; more values leave fewer
    # registers for the ring under the 64 a thread gets at 1024 threads.
    var ideal = shape.values_per_lane(ctx)
    var sm_count = ctx.get_attribute(DeviceAttribute.MULTIPROCESSOR_COUNT)
    comptime for p in range(log2_floor(MAX_VALUES_PER_LANE), -1, -1):
        comptime candidate = 1 << p
        if candidate <= ideal:
            var num_warps = shape.num_warps(candidate)
            # With a block to each SM at most, a block may take more
            # registers a thread than 1024 threads would leave; tell the
            # compiler the real width, so the ring fits without spilling.
            var roomy = num_warps <= 16 and shape.B <= sm_count
            comptime for D in [8, 4, 3, 2, 1]:
                comptime if (
                    (candidate == 1 and D != 3)
                    or (candidate == 2 and D == 3)
                    or D <= 2
                ):
                    var last = D == 1 and candidate == 1
                    if roomy:
                        if launch_shape[dtype, candidate, D, False, 16](
                            ctx, stream, call, num_warps, last
                        ):
                            return
                    elif launch_shape[dtype, candidate, D, False, MAX_WARPS](
                        ctx, stream, call, num_warps, last
                    ):
                        return
    abort("X-MAS: nothing launched")


def launch_shape[
    dtype: DType, values_per_lane: Int, D: Int, solo: Bool, warp_cap: Int
](
    ctx: DeviceContext,
    stream: DeviceStream,
    call: Call,
    num_warps: Int,
    last: Bool,
) raises -> Bool:
    """Pick where moves live and whether rows take one vector load."""
    var shape = call.shape
    var shared = (
        2 * num_warps * size_of[Float32]()
        + shape.words(values_per_lane) * shape.X * size_of[Word]()
        <= call.shared_limit
    )
    # One value per lane is always aligned; skip compiling the other case.
    var aligned = values_per_lane == 1 or shape.Y % values_per_lane == 0
    comptime if values_per_lane == 1:
        if shared:
            return launch[dtype, 1, D, True, solo, True, warp_cap](
                ctx, stream, call, num_warps, last
            )
        return launch[dtype, 1, D, False, solo, True, warp_cap](
            ctx, stream, call, num_warps, last
        )
    if shared:
        if aligned:
            return launch[dtype, values_per_lane, D, True, solo, True, warp_cap](
                ctx, stream, call, num_warps, last
            )
        return launch[dtype, values_per_lane, D, True, solo, False, warp_cap](
            ctx, stream, call, num_warps, last
        )
    if aligned:
        return launch[dtype, values_per_lane, D, False, solo, True, warp_cap](
            ctx, stream, call, num_warps, last
        )
    return launch[dtype, values_per_lane, D, False, solo, False, warp_cap](
        ctx, stream, call, num_warps, last
    )


def launch[
    dtype: DType,
    values_per_lane: Int,
    D: Int,
    shared_moves: Bool,
    solo: Bool,
    aligned: Bool,
    warp_cap: Int,
](
    ctx: DeviceContext,
    stream: DeviceStream,
    call: Call,
    num_warps: Int,
    last: Bool,
) raises -> Bool:
    """Enqueue the kernels with values_per_lane, unless forward spills.

    Beyond what registers hold, forward spills to local memory. Then nothing
    is enqueued and this returns False, so the caller steps D, then
    values_per_lane, down. The last resort launches regardless.

    With shared_moves the moves stay in shared memory and forward walks them
    back itself. Otherwise they go through the workspace to backward.
    """
    var shape = call.shape
    var words = shape.words(values_per_lane)
    var shared_bytes = 2 * num_warps * size_of[Float32]()
    comptime if shared_moves:
        shared_bytes += words * shape.X * size_of[Word]()

    var mask = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=call.mask)
    var durations = Pointer[Int64, MutAnyOrigin](unsafe_from_address=call.durations)
    var moves = call.workspace.moves()

    var forward_fn = ctx.compile_function[
        # The compiler gets 65536 / (warp_cap * WARP_SIZE) registers a
        # thread: 64 at 32 warps, 255 for one warp.
        forward[
            dtype, values_per_lane, D, shared_moves, solo, aligned, warp_cap
        ]
    ](
        func_attribute=FuncAttribute.MAX_DYNAMIC_SHARED_SIZE_BYTES(
            UInt32(call.shared_limit)
        )
    )
    if not last and forward_fn.get_attribute(Attribute.LOCAL_SIZE_BYTES) > 0:
        return False
    stream.enqueue_function(
        forward_fn,
        Pointer[Scalar[dtype], ImmutAnyOrigin](unsafe_from_address=call.value),
        mask,
        moves,
        call.workspace.halos(),
        durations,
        Int64(shape.B),
        Int64(shape.X),
        Int64(shape.Y),
        Int64(words),
        grid_dim=shape.B,
        block_dim=num_warps * WARP_SIZE,
        shared_mem_bytes=shared_bytes,
    )
    comptime if not shared_moves:
        var backward_fn = ctx.compile_function[backward[values_per_lane]]()
        stream.enqueue_function(
            backward_fn,
            Pointer[Scalar[Word], ImmutAnyOrigin](
                unsafe_from_address=call.workspace.address
                + Workspace._moves_offset(shape)
            ),
            mask,
            durations,
            Int64(shape.B),
            Int64(shape.X),
            Int64(shape.Y),
            Int64(words),
            grid_dim=shape.B,
            block_dim=WARP_SIZE,
        )
    return True
