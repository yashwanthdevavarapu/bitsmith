# 0024. Fold SmoothQuant and AWQ scales into the previous layer

- Status: Accepted (builds on ADR 0007 and ADR 0018)
- Date: 2027-01-01

## Context

SmoothQuant and AWQ rewrite a linear layer as `y = (x / s) (W s)^T`. Since ADR 0007 each
layer keeps `1 / s` as an `input_scale` buffer and multiplies its input by it on every
forward. On the fused INT4 path that is two extra small kernels per layer (the cast of the
scale and the product), about 390 per decode step on Qwen2.5-7B. Inside a CUDA graph the
launches are cheap, but each kernel still reads and writes the activation.

The SmoothQuant and AWQ papers fold `1 / s` into the operation that produces `x` instead.
bitsmith has no model graph, so it could not tell which layer produces a given input.

## Decision

- `calibrate_and_quantize(fold=True)` (off by default) folds the scales where that is exact:
  - **Into a norm**: `norm(x) / s` is the same norm with `weight / s` and `bias / s`. All layers
    that read one norm output share one `s`, searched over their weights side by side (q, k
    and v together, gate and up together).
  - **Into a linear layer's rows**: the input of `down_proj` is `act(gate(x)) * up(x)`, linear in
    each output channel of `up_proj`. With one KV head per query head, `o_proj` folds into
    `v_proj` the same way.
- Candidates come from hooks on one calibration forward: a layer whose input is the very
  tensor a norm returned, or a sibling whose output width equals a layer's input width.
- Each pattern (the same fold in every block) is checked by a probe: scale by alternating
  powers of two, which a valid fold leaves bit for bit unchanged, run the model again and
  compare with the reference. A failing pattern is dropped and its layers keep the runtime
  scale. This rejects a GELU between the layers, Gemma style `1 + weight` norms and tied
  weights without knowing the architecture.
- Only folds whose layers are all being quantized are kept, so `lm_head` and other full
  precision layers are never rescaled.
- The norm weight is rounded to its dtype first, and the layers are scaled by the ratio that
  rounding produced, so a bf16 norm adds no error of its own.
- `ConversionReport.folded` lists the folded layers; the CLI gains `int4+awq+fold`,
  `nf4+awq+fold`, `mxfp4+awq+fold` and `w8a8+smoothquant+fold`.

## Consequences

- On Llama and Qwen2 style models, 6 of 7 layers per block run without an input scale. With
  grouped KV heads `o_proj` keeps its scale.
- A shared scale per norm is less flexible than one per layer, so AWQ quality can move a
  little either way. That is why folding is off by default until it is measured on real
  models (WikiText-2 perplexity and decode speed, pending on the GPU server).
- The probe costs one extra forward per fold pattern (about six on a Llama) on one
  calibration sample.
