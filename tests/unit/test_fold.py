"""Folding SmoothQuant and AWQ input scales into the previous norm or linear layer."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from bitsmith.calib import calibrate_and_quantize
from bitsmith.calib.fold import NormFold, ProductFold, fold_norm, fold_product, plan_folds
from bitsmith.eval import TinyLM, TinyLMConfig
from bitsmith.nn import QLinear, linear_layers


class _GatedMlp(nn.Module):
    def __init__(self, dim: int = 32, hidden: int = 64) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.gate_proj = nn.Linear(dim, hidden)
        self.up_proj = nn.Linear(dim, hidden)
        self.down_proj = nn.Linear(hidden, dim)

    def forward(self, x: Tensor) -> Tensor:
        h = self.norm(x)
        return self.down_proj(F.silu(self.gate_proj(h)) * self.up_proj(h))


class _OffsetNorm(nn.Module):
    """``x * (1 + weight)``, as Gemma does: dividing ``weight`` by ``s`` is not a fold."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(dim) * 0.1)

    def forward(self, x: Tensor) -> Tensor:
        return x * (1 + self.weight)


class _OffsetModel(nn.Module):
    def __init__(self, dim: int = 32) -> None:
        super().__init__()
        self.norm = _OffsetNorm(dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: Tensor) -> Tensor:
        return self.proj(self.norm(x))


def _tiny_lm() -> TinyLM:
    torch.manual_seed(0)
    return TinyLM(TinyLMConfig(vocab_size=32, dim=32, n_layers=2, n_heads=2, max_len=32)).eval()


def _tiny_llama(kv_heads: int = 2) -> nn.Module:
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    cfg = transformers.LlamaConfig(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=kv_heads,
        max_position_embeddings=64,
    )
    return transformers.LlamaForCausalLM(cfg).eval()


def _state(model: nn.Module) -> dict[str, Tensor]:
    return {k: v.clone() for k, v in model.state_dict().items()}


def _quantizable(model: nn.Module) -> list[str]:
    return [n for n in linear_layers(model) if n != "lm_head"]


# the fold itself ----------------------------------------------------------------------


@torch.no_grad()
def test_fold_norm_keeps_the_output() -> None:
    torch.manual_seed(0)
    m = _GatedMlp()
    nn.init.normal_(m.norm.bias)
    x = torch.randn(4, 32)
    ref = m(x)
    fold_norm(m.norm, [m.gate_proj, m.up_proj], torch.rand(32) * 4 + 0.25)
    torch.testing.assert_close(m(x), ref, rtol=1e-5, atol=1e-5)


@torch.no_grad()
def test_fold_product_keeps_the_output() -> None:
    torch.manual_seed(0)
    m = _GatedMlp()
    x = torch.randn(4, 32)
    ref = m(x)
    fold_product(m.up_proj, m.down_proj, torch.rand(64) * 4 + 0.25)
    torch.testing.assert_close(m(x), ref, rtol=1e-5, atol=1e-5)


@torch.no_grad()
def test_fold_norm_compensates_the_rounding_of_a_bf16_norm() -> None:
    torch.manual_seed(0)
    norm = nn.LayerNorm(32, elementwise_affine=True).to(torch.bfloat16)
    nn.init.normal_(norm.weight)
    layer = nn.Linear(32, 8, bias=False)
    w_before = norm.weight.float() * layer.weight
    s = torch.rand(32) * 4 + 0.25
    fold_norm(norm, [layer], s)
    torch.testing.assert_close(norm.weight.float() * layer.weight, w_before, rtol=1e-6, atol=1e-6)


# planning -----------------------------------------------------------------------------


@torch.no_grad()
def test_plan_finds_the_norm_groups_and_rejects_a_gelu() -> None:
    m = _tiny_lm()
    plan = plan_folds(m, torch.randint(0, 32, (1, 16)), _quantizable(m))
    assert NormFold("blocks.0.norm1", ("blocks.0.q_proj", "blocks.0.k_proj", "blocks.0.v_proj")) in plan.norms
    assert NormFold("blocks.1.norm2", ("blocks.1.up_proj",)) in plan.norms
    assert ProductFold("blocks.0.v_proj", "blocks.0.o_proj") in plan.products  # attention is linear in v
    assert all(p.consumer != "blocks.0.down_proj" for p in plan.products)  # a GELU sits in between
    assert "lm_head" not in plan.folded_layers()


@torch.no_grad()
def test_plan_leaves_the_model_unchanged() -> None:
    m = _tiny_lm()
    before = _state(m)
    plan_folds(m, torch.randint(0, 32, (1, 16)), _quantizable(m))
    after = m.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before)


@torch.no_grad()
def test_plan_rejects_a_norm_that_is_not_a_plain_scale() -> None:
    torch.manual_seed(0)
    m = _OffsetModel()
    assert plan_folds(m, torch.randn(2, 32), ["proj"]).folded_layers() == set()


@torch.no_grad()
def test_plan_skips_a_norm_shared_with_a_layer_left_out() -> None:
    m = _GatedMlp()
    plan = plan_folds(m, torch.randn(4, 32), ["up_proj", "down_proj"])  # gate_proj also reads the norm
    assert plan.norms == []
    assert plan.products == [ProductFold("up_proj", "down_proj")]


@torch.no_grad()
def test_plan_on_a_llama_with_grouped_kv_heads() -> None:
    m = _tiny_llama(kv_heads=2)
    plan = plan_folds(m, torch.randint(0, 64, (1, 16)), _quantizable(m))
    attn = tuple(f"model.layers.0.self_attn.{p}_proj" for p in "qkv")
    assert NormFold("model.layers.0.input_layernorm", attn) in plan.norms
    mlp = ("model.layers.1.mlp.gate_proj", "model.layers.1.mlp.up_proj")
    assert NormFold("model.layers.1.post_attention_layernorm", mlp) in plan.norms
    assert ProductFold("model.layers.0.mlp.up_proj", "model.layers.0.mlp.down_proj") in plan.products
    assert "model.layers.0.self_attn.o_proj" not in plan.folded_layers()  # v is shared across heads
    assert len(plan.folded_layers()) == 12  # all but o_proj, in two blocks


@torch.no_grad()
def test_plan_folds_v_into_o_without_grouped_kv_heads() -> None:
    m = _tiny_llama(kv_heads=4)
    plan = plan_folds(m, torch.randint(0, 64, (1, 16)), _quantizable(m))
    assert ProductFold("model.layers.1.self_attn.v_proj", "model.layers.1.self_attn.o_proj") in plan.products
    assert len(plan.folded_layers()) == 14


# the pipeline -------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["awq", "smoothquant"])
@pytest.mark.parametrize("sequential", [True, False])
def test_pipeline_fold_removes_the_input_scales(method: str, sequential: bool) -> None:
    m = _tiny_llama(kv_heads=2)
    ids = torch.randint(0, 64, (1, 32))
    with torch.no_grad():
        ref = m(ids).logits
    calib = [torch.randint(0, 64, (1, 32)) for _ in range(4)]
    scheme, act_bits = ("int8", 8) if method == "smoothquant" else ("int4", None)
    report = calibrate_and_quantize(
        m,
        calib,
        method=method,  # type: ignore[arg-type]
        scheme=scheme,
        group_size=32,
        act_bits=act_bits,
        alpha=0.5 if method == "smoothquant" else None,
        sequential=sequential,
        fold=True,
    )
    layers = {n: q for n, q in m.named_modules() if isinstance(q, QLinear)}
    assert len(layers) == 14 and len(report.folded) == 12
    assert all(layers[n].input_scale is None for n in report.folded)
    assert all(layers[f"model.layers.{i}.self_attn.o_proj"].input_scale is not None for i in (0, 1))
    with torch.no_grad():
        out = m(ids).logits
    assert F.cosine_similarity(out.flatten(), ref.flatten(), dim=0) > 0.98


def test_pipeline_fold_with_awq_matches_the_unfolded_quality() -> None:
    ids = torch.randint(0, 64, (2, 32), generator=torch.Generator().manual_seed(3))
    calib = [torch.randint(0, 64, (1, 32), generator=torch.Generator().manual_seed(i)) for i in range(4)]
    errors = []
    for fold in (False, True):
        m = _tiny_llama()
        with torch.no_grad():
            ref = m(ids).logits
        calibrate_and_quantize(m, calib, method="awq", scheme="int4", group_size=32, fold=fold)
        with torch.no_grad():
            errors.append(float((m(ids).logits - ref).norm() / ref.norm()))
    assert errors[1] < 1.5 * errors[0]


@pytest.mark.parametrize("method", ["rtn", "gptq"])
def test_fold_is_a_no_op_without_input_scales(method: str) -> None:
    m = _tiny_lm()
    calib = [torch.randint(0, 32, (1, 32)) for _ in range(2)]
    report = calibrate_and_quantize(m, calib, method=method, scheme="int4", group_size=32, fold=True)  # type: ignore[arg-type]
    assert report.folded == []
