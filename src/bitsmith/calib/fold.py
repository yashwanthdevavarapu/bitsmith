"""Fold SmoothQuant and AWQ input scales into the layer that produces the input.

Both methods rewrite a linear layer as ``y = (x / s) (W s)^T``. Stored as is, every layer
keeps ``1 / s`` and multiplies its input by it on each forward: one extra elementwise pass
per layer. When ``x`` comes straight from something linear in each channel, the division
can move there instead, and the quantized model runs with no input scales at all:

* **A norm** (``RMSNorm``, ``LayerNorm``): ``norm(x) / s`` only needs ``weight / s`` (and
  ``bias / s``). Every layer that reads the same norm output must then share one ``s``, so
  the scale is searched once over their weights side by side (q, k and v together, gate
  and up together), as the original AWQ does.
* **A linear layer through a product**: in ``down(act(gate(x)) * up(x))`` the input of
  ``down`` is linear in ``up``'s output, so ``1 / s`` goes into ``up``'s rows (and bias).

Candidates are found by hooks on one calibration forward: a norm fold where a layer's input
is the very tensor a norm returned, a product fold where a sibling layer's output width
matches the layer's input width. Each kind of candidate (the same pattern in every block)
is then checked by an exact probe: scale by alternating powers of two, which a correct fold
leaves bit for bit unchanged in floating point, run the model again and compare. A wrong
guess (a GELU between the layers, a ``1 + weight`` norm, a tied weight) changes the output
and the candidate is dropped, so those layers keep their runtime scale.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class NormFold:
    """``layers`` all read the output of ``norm`` and nothing else feeds them."""

    norm: str
    layers: tuple[str, ...]


@dataclass(frozen=True)
class ProductFold:
    """``consumer``'s input is linear in each output channel of ``producer``."""

    producer: str
    consumer: str


@dataclass
class FoldPlan:
    norms: list[NormFold]
    products: list[ProductFold]

    def folded_layers(self) -> set[str]:
        """Layers whose input scale has somewhere to go."""
        return {n for f in self.norms for n in f.layers} | {f.consumer for f in self.products}


def _is_norm(module: nn.Module) -> bool:
    """A leaf module with a 1-D ``weight``, other than the layer types that also have one."""
    w = getattr(module, "weight", None)
    if not isinstance(w, nn.Parameter) or w.dim() != 1 or any(True for _ in module.children()):
        return False
    return not isinstance(module, (nn.Linear, nn.Embedding, nn.modules.conv._ConvNd))


def _weight(norm: nn.Module) -> Tensor:
    w = norm.weight
    assert isinstance(w, Tensor)
    return w


def _pattern(name: str) -> str:
    return re.sub(r"\.\d+(?=\.|$)", ".*", name)


def _logits(out: object) -> Tensor:
    if isinstance(out, Tensor):
        return out
    logits = getattr(out, "logits", None)
    if isinstance(logits, Tensor):
        return logits
    if isinstance(out, (tuple, list)) and out and isinstance(out[0], Tensor):
        return out[0]
    raise TypeError(f"cannot find the logits in a {type(out).__name__}")


@torch.no_grad()
def _candidates(model: nn.Module, sample: Tensor, layers: dict[str, nn.Linear]) -> FoldPlan:
    produced: dict[int, tuple[Tensor, str]] = {}  # id of a norm output -> (the tensor, norm name)
    readers: dict[str, list[str]] = {}
    seen: dict[str, int] = {}
    handles = []

    def norm_hook(name: str):  # type: ignore[no-untyped-def]
        def hook(_m: nn.Module, _args: object, out: object) -> None:
            if isinstance(out, Tensor):
                produced[id(out)] = (out, name)  # keep the tensor alive so its id stays unique

        return hook

    def linear_hook(name: str):  # type: ignore[no-untyped-def]
        def hook(_m: nn.Module, args: tuple[object, ...]) -> None:
            x = args[0] if args else None
            hit = produced.get(id(x)) if isinstance(x, Tensor) else None
            src = hit[1] if hit is not None and hit[0] is x else ""
            seen[name] = seen.get(name, 0) + 1
            if seen[name] == 1:
                readers.setdefault(src, []).append(name)

        return hook

    for name, module in model.named_modules():
        if name and _is_norm(module):
            handles.append(module.register_forward_hook(norm_hook(name)))
    for name, layer in layers.items():
        handles.append(layer.register_forward_pre_hook(linear_hook(name)))
    try:
        model(sample)
    finally:
        for h in handles:
            h.remove()
        produced.clear()

    norms = [NormFold(norm, tuple(names)) for norm, names in readers.items() if norm]
    products = []
    normed = {n for f in norms for n in f.layers}
    for name, layer in layers.items():
        if name in normed:
            continue
        parent = name.rpartition(".")[0]
        for other, cand in layers.items():
            if other != name and other.rpartition(".")[0] == parent and cand.out_features == layer.in_features:
                products.append(ProductFold(other, name))
    return FoldPlan(norms, products)


def _probe_scale(n: int, device: torch.device) -> Tensor:
    s = torch.ones(n, device=device)
    s[1::2] = 2.0
    s[2::4] = 0.5
    return s


@torch.no_grad()
def _scale_norm(norm: nn.Module, inv: Tensor) -> None:
    w = _weight(norm)
    w.mul_(inv.to(w.dtype))
    bias = getattr(norm, "bias", None)
    if isinstance(bias, Tensor):
        bias.mul_(inv.to(bias.dtype))


@torch.no_grad()
def _scale_rows(layer: nn.Linear, inv: Tensor) -> None:
    layer.weight.mul_(inv.to(layer.weight.dtype).unsqueeze(1))
    if layer.bias is not None:
        layer.bias.mul_(inv.to(layer.bias.dtype))


@torch.no_grad()
def _scale_columns(layer: nn.Linear, s: Tensor) -> None:
    layer.weight.mul_(s.to(layer.weight.dtype).unsqueeze(0))


def _apply_probe(model: nn.Module, folds: Sequence[NormFold | ProductFold], invert: bool) -> None:
    for f in folds:
        if isinstance(f, NormFold):
            norm = model.get_submodule(f.norm)
            s = _probe_scale(_weight(norm).numel(), _weight(norm).device)
            s = 1.0 / s if invert else s
            _scale_norm(norm, 1.0 / s)
            for name in f.layers:
                _scale_columns(model.get_submodule(name), s)  # type: ignore[arg-type]
        else:
            consumer: nn.Linear = model.get_submodule(f.consumer)  # type: ignore[assignment]
            s = _probe_scale(consumer.in_features, consumer.weight.device)
            s = 1.0 / s if invert else s
            _scale_rows(model.get_submodule(f.producer), 1.0 / s)  # type: ignore[arg-type]
            _scale_columns(consumer, s)


@torch.no_grad()
def _exact(model: nn.Module, sample: Tensor, ref: Tensor, folds: Sequence[NormFold | ProductFold]) -> bool:
    _apply_probe(model, folds, invert=False)
    try:
        out = _logits(model(sample))
    finally:
        _apply_probe(model, folds, invert=True)  # powers of two: undone exactly
    tol = 1e-4 * float(ref.abs().max()) + 1e-6
    return bool((out - ref).abs().max() <= tol)


def _key(f: NormFold | ProductFold) -> tuple[str, ...]:
    if isinstance(f, NormFold):
        return ("norm", _pattern(f.norm), *map(_pattern, f.layers))
    return ("product", _pattern(f.producer), _pattern(f.consumer))


@torch.no_grad()
def plan_folds(model: nn.Module, sample: Tensor, layer_names: Iterable[str]) -> FoldPlan:
    """Find where the input scales of ``layer_names`` can be folded, checked exactly.

    Only folds whose layers are all in ``layer_names`` are kept, so a layer that stays in
    full precision (``lm_head``, often tied to the embedding) is never rescaled. A layer is
    the consumer of at most one product fold, the first sibling that passes the check.
    """
    wanted = set(layer_names)
    layers = {n: m for n, m in model.named_modules() if isinstance(m, nn.Linear) and n in wanted}
    if not layers:
        return FoldPlan([], [])
    plan = _candidates(model, sample, layers)
    ref = _logits(model(sample))

    by_kind: dict[tuple[str, ...], list[NormFold | ProductFold]] = {}
    candidates: list[NormFold | ProductFold] = [*plan.norms, *plan.products]
    for f in candidates:
        by_kind.setdefault(_key(f), []).append(f)
    norms: list[NormFold] = []
    products: list[ProductFold] = []
    consumers: set[str] = set()
    for _, folds in sorted(by_kind.items()):  # sorted, so the first passing sibling is stable
        if isinstance(folds[0], ProductFold) and any(f.consumer in consumers for f in folds):  # type: ignore[union-attr]
            continue
        if not _exact(model, sample, ref, folds):
            continue
        for f in folds:
            if isinstance(f, NormFold):
                norms.append(f)
            else:
                products.append(f)
                consumers.add(f.consumer)
    return FoldPlan(norms, products)


@torch.no_grad()
def fold_norm(norm: nn.Module, layers: Sequence[nn.Linear], s: Tensor) -> None:
    """Make ``layer(norm(x))`` equal ``(x -> layer with W s)(norm(x) / s)`` in place.

    The norm weight is rounded to its own dtype; the layers are scaled by the ratio that
    rounding actually produced, so the pair stays equal to the original up to the weights'
    own rounding.
    """
    w = _weight(norm)
    old = w.detach().to(torch.float32)
    new = (old / s).to(w.dtype)
    nonzero = new.to(torch.float32) != 0
    eff = torch.where(nonzero, old / torch.where(nonzero, new.to(torch.float32), 1.0), s)
    w.copy_(new)
    bias = getattr(norm, "bias", None)
    if isinstance(bias, Tensor):
        bias.copy_((bias.to(torch.float32) / eff).to(bias.dtype))
    for layer in layers:
        layer.weight.copy_((layer.weight.to(torch.float32) * eff.unsqueeze(0)).to(layer.weight.dtype))


@torch.no_grad()
def fold_product(producer: nn.Linear, consumer: nn.Linear, s: Tensor) -> None:
    """Divide ``producer``'s rows (and bias) by ``s`` and multiply ``consumer``'s columns by it."""
    w = producer.weight
    old = w.detach().to(torch.float32)
    w.copy_((old / s.unsqueeze(1)).to(w.dtype))
    if producer.bias is not None:
        producer.bias.copy_((producer.bias.to(torch.float32) / s).to(producer.bias.dtype))
    consumer.weight.copy_((consumer.weight.to(torch.float32) * s.unsqueeze(0)).to(consumer.weight.dtype))
