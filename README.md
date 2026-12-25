# X-MAS: :christmas_tree: eXcellent Monotonic Alignment Search

> Much of this project was delegated to Claude, and it was not written up as a paper.

Here, we propose X-MAS: register-resident monotonic alignment search (MAS) on GPU via [Mojo/MAX](https://github.com/modular/modular).

[Super-MAS](https://arxiv.org/abs/2409.07704) pointed out that MAS runs on the CPU and spends much of its time moving GPU tensors back and forth. It moved MAS onto the GPU with Triton, parallelized it over the text axis T, and reported a speedup of at least 19x over Cython. Still, Super-MAS leaves some work on the table:

1. **DRAM round trips.** Every step writes the accumulated scores to DRAM and reads them back. X-MAS keeps them in registers and gets neighboring values through warp shuffles.
2. **Repeated comparisons.** The backward pass reloads the scores and compares them again. X-MAS stores each comparison from the forward pass as a single bit and reuses it.
3. **One warp per sample.** The longer the text, the more values each thread has to handle. X-MAS splits a sample across several warps.
4. **Waiting on input.** Every step waits for its input to arrive from DRAM. X-MAS loads it a few steps ahead.
5. **Output as large as the input.** Super-MAS zero-fills and writes a full `[B, T, S]` path. X-MAS returns only the durations, `[B, T]`.

## Benchmark

Time per call on LJSpeech batches of 32, compilation excluded.

| GPU | Super-MAS | X-MAS | Speedup |
|---|---|---|---|
| A10 | 2.11 ms | 0.35 ms | **6.0x** |
| RTX 3090 | 1.64 ms | 0.29 ms | **5.6x** |
| RTX A6000 | 1.66 ms | 0.30 ms | **5.6x** |

The gap widens with length: 73x on an A10 at 2048 tokens and 5427 frames. Durations matched the Cython implementation on every input we measured.

## Installation

Requires an NVIDIA GPU and Python 3.10 or later.

```sh
uv add git+https://github.com/jvkceberg/x-mas
```

## Usage

```python
from x_mas import maximum_alignment

# value: log-likelihood [B, X, Y] on a GPU (X: mel frames, Y: text tokens)
# mask:  [B, X, Y], True where valid
duration = maximum_alignment(value, mask)  # [B, Y]

alignment = duration.to_alignment()  # [B, X], -1 on padding
path = duration.to_path()            # [B, X, Y], one-hot
```

- The axis order is `[B, S, T]`, as in VITS. If yours is `[B, T, S]`, as in Glow-TTS, transpose both tensors first.
- fp16 and bf16 inputs are read as they are and accumulated in fp32.
- The kernels are compiled on the first import, so it takes a while.

## Credits

Co-authored by [Claude](https://claude.com/claude-code), which optimized the kernels, ran the benchmarks, and wrote this README.

## License

[MIT](./LICENSE)
