"""One call to calibrate and quantize a whole model.

Two calibration orders are supported (see ADR 0009):

* ``sequential=True`` (default): layers are grouped by transformer block (the module path
  up to the first numeric index, for example ``model.layers.3``). Blocks are calibrated and
  quantized in order, and each block's statistics are collected with every earlier block
  already quantized, so later layers learn to compensate for earlier errors. Each
  calibration pass stops as soon as the current block has run.
* ``sequential=False``: statistics for every layer are captured once from the full
  precision model ("one-shot", ADR 0005). Faster, slightly less accurate.

With ``fold=True``, SmoothQuant and AWQ fold their input scales into the preceding norm or
linear layer where that is exact (see :mod:`bitsmith.calib.fold` and ADR 0024), so those
layers run without a runtime input scale. Layers that read the same norm share one scale.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Literal, cast

import torch
from torch import Tensor, nn

from bitsmith.calib.awq import awq_search
from bitsmith.calib.capture import LayerStats, collect_activation_stats
from bitsmith.calib.fold import FoldPlan, fold_norm, fold_product, plan_folds
from bitsmith.calib.gptq import gptq_quantize, gptq_quantize_table
from bitsmith.calib.smoothquant import smooth_weight, smoothing_factors, smoothquant_search
from bitsmith.nn.codecs import TABLE_SCHEMES, TableCodec, make_codec
from bitsmith.nn.convert import (
    DEFAULT_EXCLUDE,
    ConversionReport,
    _excluded,
    linear_layers,
    linearize_conv1d,
    quantize_model,
)
from bitsmith.quant import QTensor

Method = Literal["rtn", "awq", "gptq", "smoothquant"]
METHODS: tuple[str, ...] = ("rtn", "awq", "gptq", "smoothquant")


def block_of(name: str) -> str:
    """Module path up to and including the first numeric component, or ``""`` if none."""
    parts = name.split(".")
    for i, part in enumerate(parts):
        if part.isdigit():
            return ".".join(parts[: i + 1])
    return ""


def group_by_block(names: Sequence[str]) -> list[tuple[str, list[str]]]:
    """Group layer names by block, keeping model order. Unblocked layers come last."""
    groups: dict[str, list[str]] = {}
    for name in names:
        groups.setdefault(block_of(name), []).append(name)
    tail = groups.pop("", None)
    ordered = list(groups.items())
    if tail:
        ordered.append(("", tail))
    return ordered


GPTQ_SCHEMES = ("int4", "int4-sym", "int3", "int2", *TABLE_SCHEMES)


def calibrate_and_quantize(
    model: nn.Module,
    calib_inputs: Sequence[Tensor] | Iterable[Tensor],
    *,
    method: Method = "rtn",
    scheme: str = "int4",
    group_size: int = 128,
    exclude: Iterable[str] = DEFAULT_EXCLUDE,
    act_bits: int | None = None,
    alpha: float | None = None,
    damp: float = 0.01,
    act_order: bool = True,
    sequential: bool = True,
    fold: bool = False,
) -> ConversionReport:
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; choose from {METHODS}")
    exclude = tuple(exclude)
    if method == "rtn":
        return quantize_model(model, scheme, group_size, exclude=exclude, act_bits=act_bits)
    if method == "gptq" and scheme not in GPTQ_SCHEMES:
        raise ValueError(f"gptq supports the {', '.join(GPTQ_SCHEMES)} schemes")

    calib = list(calib_inputs)
    linearize_conv1d(model)  # GPT-2 style Conv1D layers become nn.Linear before the hooks go in
    names = [n for n in linear_layers(model) if not _excluded(n, exclude)]
    groups = group_by_block(names) if sequential else [("", names)]
    plan = plan_folds(model, calib[0], names) if fold and method in ("awq", "smoothquant") and calib else None
    report = ConversionReport(scheme=f"{scheme}+{method}")
    for block, layer_names in groups:
        stop = model.get_submodule(block) if (sequential and block) else None
        stats = collect_activation_stats(
            model,
            calib,
            layer_names,
            track_hessian=method == "gptq",
            keep_samples=method == "awq" or (method == "smoothquant" and alpha is None),
            stop_after=stop,
        )
        handled, folded = (
            _fold_layers(model, stats, plan, method, scheme, group_size, alpha, act_bits) if plan else (set(), set())
        )
        overrides, qtensors, encoded = _calibrate_layers(
            model,
            {n: st for n, st in stats.items() if n not in handled},
            method,
            scheme,
            group_size,
            alpha=alpha,
            damp=damp,
            act_order=act_order,
            act_bits=act_bits,
        )
        report.folded += sorted(folded)
        report.merge(
            quantize_model(
                model,
                scheme,
                group_size,
                exclude=exclude,
                act_bits=act_bits,
                overrides=overrides,
                qtensors=qtensors,
                encoded=encoded,
                include=set(layer_names),
            )
        )
        del stats
    report.skipped = [n for n in linear_layers(model) if _excluded(n, exclude)]
    return report


def _shared_scale(
    method: str,
    weights: list[Tensor],
    st: LayerStats,
    scheme: str,
    group_size: int,
    alpha: float | None,
    act_bits: int | None,
) -> Tensor | None:
    """One input scale for layers that read the same input, searched over their weights side by side."""
    w = torch.cat([x.detach() for x in weights])
    if method == "awq":
        return awq_search(w, st.abs_mean, st.samples, scheme=scheme, group_size=group_size).scale
    if alpha is not None:
        return smoothing_factors(st.act_absmax, w, alpha)
    found = smoothquant_search(w, st.act_absmax, st.samples, scheme=scheme, group_size=group_size, act_bits=act_bits)
    return found.scale


def _fold_layers(
    model: nn.Module,
    stats: dict[str, LayerStats],
    plan: FoldPlan,
    method: str,
    scheme: str,
    group_size: int,
    alpha: float | None,
    act_bits: int | None,
) -> tuple[set[str], set[str]]:
    """Search and fold the scales of this block's foldable layers.

    Returns the layers handled and, among them, those whose scale was folded. A handled
    layer needs no input scale: its scale was folded, or the search chose none.
    Norm folds go first, so a layer that is both (``up_proj``) has its columns scaled before
    its rows; the two commute up to rounding.
    """
    done: set[str] = set()
    folded: set[str] = set()
    for f in plan.norms:
        if not all(n in stats and stats[n].n_rows for n in f.layers):
            continue
        layers = [cast(nn.Linear, model.get_submodule(n)) for n in f.layers]
        s = _shared_scale(method, [m.weight for m in layers], stats[f.layers[0]], scheme, group_size, alpha, act_bits)
        if s is not None:
            fold_norm(model.get_submodule(f.norm), layers, s)
            folded.update(f.layers)
        done.update(f.layers)
    for p in plan.products:
        if p.consumer not in stats or p.producer not in stats or not stats[p.consumer].n_rows:
            continue
        consumer = cast(nn.Linear, model.get_submodule(p.consumer))
        s = _shared_scale(method, [consumer.weight], stats[p.consumer], scheme, group_size, alpha, act_bits)
        if s is not None:
            fold_product(cast(nn.Linear, model.get_submodule(p.producer)), consumer, s)
            folded.add(p.consumer)
        done.add(p.consumer)
    return done, folded


def _calibrate_layers(
    model: nn.Module,
    stats: dict[str, LayerStats],
    method: str,
    scheme: str,
    group_size: int,
    *,
    alpha: float | None,
    damp: float,
    act_order: bool,
    act_bits: int | None = None,
) -> tuple[dict[str, tuple[Tensor, Tensor | None]], dict[str, QTensor], dict[str, dict[str, Tensor]]]:
    overrides: dict[str, tuple[Tensor, Tensor | None]] = {}
    qtensors: dict[str, QTensor] = {}
    encoded: dict[str, dict[str, Tensor]] = {}
    for name, st in stats.items():
        linear = model.get_submodule(name)
        assert isinstance(linear, nn.Linear)
        if st.n_rows == 0:
            continue
        if method == "smoothquant":
            if alpha is None:  # per-layer choice, which includes not smoothing at all
                found = smoothquant_search(
                    linear.weight, st.act_absmax, st.samples, scheme=scheme, group_size=group_size, act_bits=act_bits
                )
                s_opt = found.scale
            else:
                s_opt = smoothing_factors(st.act_absmax, linear.weight, alpha)
            if s_opt is not None:
                w, inv = smooth_weight(linear.weight, s_opt)
                overrides[name] = (w, inv.to(torch.float16))
        elif method == "awq":
            res = awq_search(linear.weight, st.abs_mean, st.samples, scheme=scheme, group_size=group_size)
            scaled = (linear.weight.float() * res.scale).to(linear.weight.dtype)
            overrides[name] = (scaled, (1.0 / res.scale).to(torch.float16))
        elif scheme in TABLE_SCHEMES:  # gptq onto the NF4 or MX grid
            codec = cast(TableCodec, make_codec(scheme, group_size))
            res_t = gptq_quantize_table(linear.weight, st.take_hessian(), codec, damp=damp, act_order=act_order)
            encoded[name] = res_t.buffers
        else:  # gptq
            res_g = gptq_quantize(
                linear.weight,
                st.take_hessian(),
                bits=int(scheme[3]),
                group_size=group_size,
                symmetric=scheme == "int4-sym",
                damp=damp,
                act_order=act_order,
            )
            qtensors[name] = res_g.qtensor
    return overrides, qtensors, encoded
