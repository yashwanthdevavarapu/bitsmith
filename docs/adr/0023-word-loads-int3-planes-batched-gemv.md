# 0023. Word loads, INT3 in two bit planes, and a tensor core GEMV for small batches

- Status: Accepted (extends ADR 0010, 0020, 0021 and 0022, and replaces the INT3 layout of ADR 0014)
- Date: 2026-12-12

## Context

Three gaps were left in the fused kernels:

- INT4 read its weights at up to 271 GB/s on a GPU with 936 GB/s, far below what cuBLAS
  reaches with fp16 (about 700 GB/s).
- INT3 was slower than INT4 and than fp16, because its codes straddle bytes and each 24-bit
  word needs three strided byte loads (ADR 0021).
- From 2 to 64 rows (batched decoding) every format was slower than fp16. The GEMV stopped
  at 4 rows and multiplied on CUDA cores.

## Decision

- **Read weights as 32-bit words.** One load brings 8 INT4 or 16 INT2 codes instead of 2 or
  4. The codes are split with shifts and put in column order with `tl.join`, as before.
  Packed rows are always a multiple of 4 bytes for the supported group sizes, so the buffers
  are only viewed as `int32`; the storage does not change.
- **INT3 is stored as two bit planes.** In each row, the low two bits of every code come
  first, packed like INT2, then the high bits, eight per byte. It is still exactly 3 bits per
  weight, and no code straddles a byte. The kernel reads 16 codes as one word of the low
  plane and one half word of the high plane. INT3 has not been in a release, so no
  published checkpoint uses the old layout.
- **The GEMV multiplies with `tl.dot` from 2 rows on**, with the rows padded to a power of
  two of at least 16, and serves up to 64 rows. It keeps its large K tiles, split-K and
  fixed summation order. Tile shapes that `tl.dot` cannot use are removed before autotuning.
- **New switch points.** Up to 64 rows: GEMV. Above that: the fused GEMM if `K <= N` and there
  are fewer than 1024 rows, otherwise unpack + cuBLAS. They come from
  `results/int4_rows_rtx3090_shared.txt`.
- **`GraphDecoder(batch_size=...)`** decodes several prompts of equal length together.

Variants that lost, 7B MLP down layer (4096 x 11008):

| Variant | 1 row | 4 rows |
|---------|------:|-------:|
| INT4, byte loads | 90 us | 190 us |
| INT4, word loads, codes split by broadcasting a shift vector | 63 us | 169 us |
| **INT4, word loads, codes split with joins** | **60 us** | **105 us** |
| INT3 planes, byte loads | 81 us | 125 us |
| INT3 planes, word loads, each plane joined on its own | 186 us | 119 us |

## Consequences

- Layers on a shared RTX 3090 at group 64, speed against fp16 cuBLAS over six layer shapes
  (`results/fused_kernels_rtx3090_shared.txt`), with the earlier kernels in brackets:

  | Rows | INT4 | NF4 | MXFP4 | INT3 | INT2 |
  |-----:|-----:|----:|------:|-----:|-----:|
  | 1 | 1.04x to 2.37x (1.00x to 1.57x) | 1.04x to 1.44x (0.98x to 1.26x) | 1.02x to 2.12x (1.00x to 1.45x) | 1.04x to 1.82x (0.57x to 0.88x) | 1.03x to 2.64x (1.00x to 2.09x) |
  | 4 | 0.96x to 1.59x (0.52x to 0.83x) | 0.96x to 1.07x (0.50x to 0.78x) | 0.96x to 1.37x (0.59x to 0.82x) | 0.93x to 1.33x (0.37x to 0.62x) | 1.00x to 1.75x (0.66x to 0.90x) |
  | 16 | 1.00x to 1.76x (0.45x to 0.94x) | 0.97x to 1.16x (0.44x to 0.88x) | 1.04x to 1.56x (0.46x to 0.88x) | 1.00x to 1.38x (0.23x to 0.84x) | 1.04x to 1.88x (0.47x to 1.33x) |

- INT4 now reads up to 422 GB/s, 45% of the peak bandwidth.
- INT3 went from slower than fp16 to as much as 1.82x faster. INT4 is still faster than INT3
  at one row on the large layers, since splitting two planes costs more work per byte.
- NF4 gains least. Its select tree makes it bound by decoding work, not by memory.
- The smallest layer (1536 x 1536) stays at fp16 speed: at under 30 us, launching the two
  kernels takes most of the time.
- Between 128 and 512 rows INT4 is still slower than fp16 (0.68x to 1.04x).
- Whole models decode faster than bf16 from a CUDA graph (`results/decode_7b_rtx3090_shared.txt`,
  `results/decode_batch_rtx3090_shared.txt`): Qwen2.5-7B 1.77x in INT4 and 1.94x in INT2 with
  one sequence, 1.39x and 1.52x with eight. Qwen2.5-1.5B 1.36x in INT4, from 1.07x with the
  earlier kernels. SmolLM2-135M stays at 0.87x to 0.92x, as its bf16 layers dominate.
