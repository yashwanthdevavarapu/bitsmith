# 0022. Fused kernels for NF4 and MXFP4, with the tables in registers

- Status: Accepted (extends ADR 0010 and ADR 0021)
- Date: 2026-12-04

## Context

NF4 with GPTQ is the best 4-bit format in the accuracy results, and MXFP4 is the format new
hardware supports (ADR 0011). Both only ran on the reference runtime, which decodes
Qwen2.5-7B at about 2 tokens per second. Their codes are packed like INT4, but a code is an
index into a table of 16 values, not a number to shift and scale.

## Decision

- **One switch for the grid.** `GRID` replaces the symmetric flag in `_dequant_tile`:
  0 = affine, 1 = symmetric, 2 = NF4, 3 = MXFP4. Loading, the GEMV, the GEMM and the
  unpack + cuBLAS path are shared with INT4. Like `BITS`, it is passed positionally so that
  the autotuner keys on it (ADR 0021).
- **No table in memory.** NF4 levels come from a tree of selects on the four code bits, with
  the 16 constants in the instructions. FP4 magnitudes are nibbles of the constant
  `0xC8643210`, in units of 0.5, with the sign in bit 3. MXFP4 scale bytes are shifted into
  the exponent field of a float32.
- **`grid="int" | "nf4" | "fp4"`** on `int4_linear` and `int4_dequantize`. The `triton`
  backend now accepts `nf4` and `mxfp4` layers.

Prototype times for one 7B MLP down layer (4096 x 11008) at one row:

| Variant | Time |
|---------|-----:|
| fp16 cuBLAS | 130 us |
| INT4 | 90 us |
| NF4, 16-entry table read from memory | 240 us |
| NF4, table of code pairs read from memory | 264 us |
| **NF4, select tree** | **115 us** |
| **MXFP4, shifted constant** | **103 us** |

## Consequences

- Layers on a shared RTX 3090 (`results/table_kernels_rtx3090_shared.txt`), speed against
  fp16 cuBLAS:

  | Rows | INT4 | NF4 | MXFP4 |
  |-----:|-----:|----:|------:|
  | 1 | 1.00x to 1.57x | 0.98x to 1.26x | 1.00x to 1.45x |
  | 4 | 0.52x to 0.78x | 0.50x to 0.78x | 0.59x to 0.82x |
  | 16 | 0.46x to 0.88x | 0.44x to 0.88x | 0.46x to 0.88x |

- Whole models from a CUDA graph (`results/decode_table_rtx3090_shared.txt`): Qwen2.5-1.5B
  decodes at 1.07x (INT4), 0.98x (NF4) and 1.06x (MXFP4) of bf16. The smaller models stay at
  0.84x to 0.92x. Graph and eager decoding give the same tokens in every run.
- NF4 is up to 1.26x slower than INT4 per layer at one row, the cost of the selects. It
  keeps its accuracy lead, so the choice is between speed and quality.
- From 4 rows on, every 4-bit format is slower than fp16, as in ADR 0021.
- GPU tests check that the kernels dequantize both formats to exactly the codec's values.
