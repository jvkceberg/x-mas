def workspace_size(B: int, X: int, Y: int) -> int:
    """Bytes of workspace for an input of [B, X, Y]."""

def maximum_alignment(
    value: int,
    mask: int,
    workspace: int,
    durations: int,
    B: int,
    X: int,
    Y: int,
    dtype: int,
    shared_limit: int,
    device: int,
    stream: int,
) -> None:
    """Find the durations of the most probable alignment, on torch's stream."""
