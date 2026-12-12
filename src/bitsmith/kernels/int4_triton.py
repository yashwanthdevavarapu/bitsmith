"""Fused INT4 dequantize + matmul kernels in Triton (CUDA only).

The reference runtime unpacks the whole weight to a dense matrix and then calls a normal
matmul, which reads the packed bytes, writes a full precision copy and reads it again.
These kernels read the packed bytes once and dequantize in registers, which is what makes
low-bit weights faster in bandwidth bound decoding (ADR 0010).

Storage layout (same as ``Int4Codec``)::

    qweight  uint8   (N, K / 2)   element 2k in the low nibble, 2k + 1 in the high nibble
    scale    fp16    (N, K / G)
    zero     uint8   (N, K / G)   absent for symmetric weights

The packed weights are read as 32-bit words (ADR 0023). Inside a tile the codes of a word are
split and re-interleaved with ``tl.join`` so the activations can be read contiguously. INT3,
INT2 (ADR 0021), NF4 and MXFP4 (ADR 0022) share the kernels and only change how a tile is
unpacked and decoded.

Three paths, chosen by the number of activation rows ``M``:

* ``_gemv``  for a few rows (decoding, batched or not, up to ``GEMV_MAX_ROWS``). Each program
  owns a block of output features and a slice of K (split-K), dequantizes that weight tile
  once for all rows, and multiplies it by them: in registers for one row, with ``tl.dot`` on
  tensor cores for more. Large K tiles keep many bytes in flight per
  program, which is what a bandwidth bound kernel needs. Each K slice stores its partial
  sums in its own slot of an fp32 buffer (the first slice also zeroes the unused slots),
  and ``_sum_slots`` adds the slots in a fixed order and casts to the activation dtype.
  With fp32 atomics the order of the additions depended on which program finished first,
  and on a busy GPU the same input could round differently from one call to the next
  (ADR 0021).
* ``_gemm``  for medium batches, with ``tl.dot`` on tensor cores.
* ``_dequant`` + cuBLAS for many rows (prefill, ADR 0020). The GEMM is compute bound there,
  and every block of rows in ``_gemm`` dequantizes the same weights again. Unpacking the
  weight once to the activation dtype (about 2.5 bytes moved per weight) and calling cuBLAS
  costs a few percent over a 16-bit GEMM and reaches cuBLAS speed. The weights are the
  same values the fused kernels compute, so only the summation order changes.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

try:  # pragma: no cover - depends on the platform
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except ImportError:  # pragma: no cover
    TRITON_AVAILABLE = False


def triton_available() -> bool:
    return TRITON_AVAILABLE and torch.cuda.is_available()


def _gemv_configs(configs: list[Any], nargs: dict[str, Any], **constants: Any) -> list[Any]:  # pragma: no cover
    """Tile shapes to time: ``tl.dot`` (more than one row) needs 16 features and short K tiles."""
    if constants["BLOCK_M"] == 1:
        return configs
    return [c for c in configs if c.kwargs["BLOCK_N"] >= 16 and c.kwargs["BLOCK_K"] <= 512]


if TRITON_AVAILABLE:  # pragma: no cover - exercised on GPU machines only

    @triton.jit
    def _join4(a, b, c, d):
        """Interleave four tiles along the columns: a0 b0 c0 d0 a1 b1 c1 d1 ..."""
        return tl.join(tl.join(a, c), tl.join(b, d))

    @triton.jit
    def _code3(lo, hi, i: tl.constexpr):
        """Code ``i`` of a 16-code unit: two bits from the low plane, one from the high plane."""
        return ((lo >> (2 * i)) & 3) | (((hi >> i) & 1) << 2)

    @triton.jit
    def _unpack_tile(
        w_ptr, h_ptr, offs_n, mask_n, k0, K, stride_wn, BITS: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr
    ):
        """Unsigned codes of a (BLOCK_N, BLOCK_K) tile, in column order, as int32.

        Weights are read as 32-bit words: 8 codes for INT4, 16 for INT2. INT3 reads 16 codes as
        a word of its low plane and a half word (``h_ptr``) of its high plane, so both tiles have
        the same shape. Byte loads were 1.3x to 2x slower (ADR 0023). ``tl.join`` puts the last
        join's pair closest together, so joining codes that are half a word apart, then a
        quarter, and so on, gives the natural order after the reshape.
        """
        PER: tl.constexpr = 8 if BITS == 4 else 16  # codes per loaded word
        cols = k0 // PER + tl.arange(0, BLOCK_K // PER)
        mask = mask_n[:, None] & (cols < K // PER)[None, :]
        v = tl.load(w_ptr + offs_n[:, None] * stride_wn + cols[None, :], mask=mask, other=0)
        if BITS == 4:
            q = tl.join(
                _join4(v & 15, (v >> 8) & 15, (v >> 16) & 15, (v >> 24) & 15),
                _join4((v >> 4) & 15, (v >> 12) & 15, (v >> 20) & 15, (v >> 28) & 15),
            )
        elif BITS == 2:
            q = _join4(
                _join4(v & 3, (v >> 8) & 3, (v >> 16) & 3, (v >> 24) & 3),
                _join4((v >> 2) & 3, (v >> 10) & 3, (v >> 18) & 3, (v >> 26) & 3),
                _join4((v >> 4) & 3, (v >> 12) & 3, (v >> 20) & 3, (v >> 28) & 3),
                _join4((v >> 6) & 3, (v >> 14) & 3, (v >> 22) & 3, (v >> 30) & 3),
            )
        else:  # the high plane starts K / 4 bytes into the row: K / 8 half words
            h_ptrs = h_ptr + offs_n[:, None] * (2 * stride_wn) + K // 8 + cols[None, :]
            h = tl.load(h_ptrs, mask=mask, other=0).to(tl.int32)
            q = _join4(
                _join4(_code3(v, h, 0), _code3(v, h, 4), _code3(v, h, 8), _code3(v, h, 12)),
                _join4(_code3(v, h, 1), _code3(v, h, 5), _code3(v, h, 9), _code3(v, h, 13)),
                _join4(_code3(v, h, 2), _code3(v, h, 6), _code3(v, h, 10), _code3(v, h, 14)),
                _join4(_code3(v, h, 3), _code3(v, h, 7), _code3(v, h, 11), _code3(v, h, 15)),
            )
        return tl.reshape(q, (BLOCK_N, BLOCK_K))

    @triton.jit
    def _nf4_levels(c):
        """NF4 level of each code: the 16 table entries as a tree of selects on the code bits.

        The table lives in the instructions. Reading it from memory was about 2x slower (ADR 0022).
        """
        b0, b1, b2, b3 = (c & 1) != 0, (c & 2) != 0, (c & 4) != 0, (c & 8) != 0
        q0 = tl.where(b1, tl.where(b0, -0.3949175, -0.52507305), tl.where(b0, -0.6961929, -1.0))
        q1 = tl.where(b1, tl.where(b0, 0.0, -0.09104999), tl.where(b0, -0.18477343, -0.28444135))
        q2 = tl.where(b1, tl.where(b0, 0.33791518, 0.24611229), tl.where(b0, 0.16093017, 0.07958033))
        q3 = tl.where(b1, tl.where(b0, 1.0, 0.7229567), tl.where(b0, 0.56261694, 0.4407098))
        return tl.where(b3, tl.where(b2, q3, q2), tl.where(b2, q1, q0))

    @triton.jit
    def _fp4_levels(c):
        """FP4 E2M1 value of each code. Magnitudes 0, 0.5, 1, 1.5, 2, 3, 4, 6 are stored as
        nibbles in units of 0.5; bit 3 of the code is the sign."""
        mag = ((0xC8643210 >> ((c & 7) * 4)) & 15).to(tl.float32) * 0.5
        return tl.where(c >= 8, -mag, mag)

    @triton.jit
    def _dequant_tile(
        w_ptr,
        h_ptr,
        s_ptr,
        z_ptr,
        offs_n,
        mask_n,
        k0,
        K,
        stride_wn,
        stride_sn,
        GROUP: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GRID: tl.constexpr,
        BITS: tl.constexpr,
    ):
        """Load a (BLOCK_N, BLOCK_K) tile of packed weights and return it dequantized in fp32.

        GRID: 0 = (code - zero) * scale, 1 = signed code * scale, 2 = NF4 level * scale,
        3 = FP4 level * 2^e with a one-byte exponent per group (MXFP4).
        """
        c = _unpack_tile(w_ptr, h_ptr, offs_n, mask_n, k0, K, stride_wn, BITS, BLOCK_N, BLOCK_K)
        if GRID == 2:
            q = _nf4_levels(c)
        elif GRID == 3:
            q = _fp4_levels(c)
        elif GRID == 1:
            q = tl.where(c >= 8, c - 16, c).to(tl.float32)
        else:
            q = c.to(tl.float32)
        G_TILE: tl.constexpr = BLOCK_K // GROUP
        offs_g = k0 // GROUP + tl.arange(0, G_TILE)
        mask_g = mask_n[:, None] & (offs_g < K // GROUP)[None, :]
        s = tl.load(s_ptr + offs_n[:, None] * stride_sn + offs_g[None, :], mask=mask_g, other=0)
        if GRID == 3:  # E8M0: the stored byte is the float32 exponent field
            s = (s.to(tl.int32) << 23).to(tl.float32, bitcast=True)
        q3 = tl.reshape(q, (BLOCK_N, G_TILE, GROUP))
        if GRID == 0:
            z = tl.load(z_ptr + offs_n[:, None] * stride_sn + offs_g[None, :], mask=mask_g, other=0)
            q3 = q3 - z.to(tl.float32)[:, :, None]
        w = q3 * s.to(tl.float32)[:, :, None]
        return tl.reshape(w, (BLOCK_N, BLOCK_K))

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_N": bn, "BLOCK_K": bk, "SPLIT_K": sk}, num_warps=w)
            for bn, bk, sk, w in (
                (4, 1024, 1, 4),
                (4, 1024, 4, 4),
                (8, 512, 4, 4),
                (8, 1024, 4, 8),
                (16, 128, 4, 4),
                (16, 256, 4, 4),
                (16, 512, 2, 4),
                (16, 512, 4, 8),
                (16, 1024, 2, 8),
                (32, 128, 4, 4),
                (32, 256, 2, 4),
                (32, 256, 4, 8),
                (32, 512, 2, 8),
                (64, 128, 1, 4),
                (64, 128, 4, 4),
                (64, 128, 4, 8),
                (128, 128, 4, 8),
            )
        ],
        prune_configs_by={"early_config_prune": _gemv_configs},
        key=["M", "N", "K", "GROUP", "BITS", "GRID"],
    )
    @triton.jit
    def _gemv(
        x_ptr,
        w_ptr,
        h_ptr,
        s_ptr,
        z_ptr,
        y_ptr,
        M,
        N,
        K,
        K_REAL,
        stride_xm,
        stride_wn,
        stride_sn,
        stride_yk,
        stride_ym,
        BITS: tl.constexpr,  # BITS and GRID are positional, so the autotuner can key on them
        GRID: tl.constexpr,
        GROUP: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        SPLIT_K: tl.constexpr,
        BLOCK_M: tl.constexpr,
        SLOTS: tl.constexpr,
    ):
        # One program per (feature block, K slice) serves every row: the weight tile is read
        # and dequantized once, then multiplied by up to BLOCK_M activation rows, on tensor cores
        # when there is more than one.
        pid_n = tl.program_id(0)
        pid_k = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        offs_m = tl.arange(0, BLOCK_M)
        mask_n = offs_n < N
        mask_m = offs_m < M
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(pid_k * BLOCK_K, K, SPLIT_K * BLOCK_K):
            w = _dequant_tile(
                w_ptr,
                h_ptr,
                s_ptr,
                z_ptr,
                offs_n,
                mask_n,
                k0,
                K,
                stride_wn,
                stride_sn,
                GROUP,
                BLOCK_N,
                BLOCK_K,
                GRID,
                BITS,
            )
            kk = k0 + offs_k
            xv = tl.load(
                x_ptr + offs_m[:, None] * stride_xm + kk[None, :],
                mask=mask_m[:, None] & (kk < K_REAL)[None, :],
                other=0.0,
            )
            if BLOCK_M == 1:
                acc += tl.sum(w * xv.to(tl.float32), axis=1)[None, :]
            else:
                acc += tl.dot(xv, tl.trans(w.to(xv.dtype)))
        # slot pid_k holds this slice's partial sums; slots SPLIT_K..SLOTS-1 are zeroed by the
        # first slice, so the buffer needs no memset and _sum_slots can add all of them
        y_ptrs = y_ptr + pid_k * stride_yk + offs_m[:, None] * stride_ym + offs_n[None, :]
        mask_y = mask_m[:, None] & mask_n[None, :]
        tl.store(y_ptrs, acc, mask=mask_y)
        if pid_k == 0:
            for s in tl.static_range(SPLIT_K, SLOTS):
                tl.store(y_ptrs + s * stride_yk, tl.zeros_like(acc), mask=mask_y)

    @triton.jit
    def _sum_slots(p_ptr, y_ptr, numel, SLOTS: tl.constexpr, BLOCK: tl.constexpr):
        # y = ((p[0] + p[1]) + p[2]) + ..., always in this order, cast to y's dtype
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < numel
        acc = tl.load(p_ptr + offs, mask=mask, other=0.0)
        for s in tl.static_range(1, SLOTS):
            acc += tl.load(p_ptr + s * numel + offs, mask=mask, other=0.0)
        tl.store(y_ptr + offs, acc.to(y_ptr.dtype.element_ty), mask=mask)

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_M": bm, "BLOCK_N": bn}, num_warps=w, num_stages=st)
            for bm, bn, w, st in (
                (16, 64, 4, 3),
                (32, 64, 4, 3),
                (64, 64, 4, 3),
                (64, 128, 4, 3),
                (128, 64, 4, 3),
                (128, 128, 8, 3),
                (128, 256, 8, 3),
            )
        ],
        key=["M", "N", "K", "GROUP", "BITS", "GRID"],
    )
    @triton.jit
    def _gemm(
        x_ptr,
        w_ptr,
        h_ptr,
        s_ptr,
        z_ptr,
        y_ptr,
        M,
        N,
        K,
        K_REAL,
        stride_xm,
        stride_wn,
        stride_sn,
        stride_ym,
        BITS: tl.constexpr,  # BITS and GRID are positional, so the autotuner can key on them
        GRID: tl.constexpr,
        GROUP: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        mask_m = offs_m < M
        mask_n = offs_n < N
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            w = _dequant_tile(
                w_ptr,
                h_ptr,
                s_ptr,
                z_ptr,
                offs_n,
                mask_n,
                k0,
                K,
                stride_wn,
                stride_sn,
                GROUP,
                BLOCK_N,
                BLOCK_K,
                GRID,
                BITS,
            )
            kk = k0 + offs_k
            xt = tl.load(
                x_ptr + offs_m[:, None] * stride_xm + kk[None, :],
                mask=mask_m[:, None] & (kk < K_REAL)[None, :],
                other=0.0,
            )
            acc += tl.dot(xt, tl.trans(w.to(xt.dtype)))
        y_ptrs = y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :]
        tl.store(y_ptrs, acc.to(y_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_N": bn, "BLOCK_K": bk}, num_warps=w)
            for bn, bk, w in (
                (16, 128, 4),
                (16, 256, 4),
                (32, 128, 4),
                (32, 256, 4),
                (64, 128, 4),
                (64, 256, 8),
                (128, 128, 8),
                (8, 512, 4),
            )
        ],
        key=["N", "K", "GROUP", "BITS", "GRID"],
    )
    @triton.jit
    def _dequant(
        w_ptr,
        h_ptr,
        s_ptr,
        z_ptr,
        out_ptr,
        N,
        K,
        K_REAL,
        stride_wn,
        stride_sn,
        stride_on,
        BITS: tl.constexpr,  # BITS and GRID are positional, so the autotuner can key on them
        GRID: tl.constexpr,
        GROUP: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        offs_n = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
        k0 = tl.program_id(1) * BLOCK_K
        mask_n = offs_n < N
        w = _dequant_tile(
            w_ptr, h_ptr, s_ptr, z_ptr, offs_n, mask_n, k0, K, stride_wn, stride_sn, GROUP, BLOCK_N, BLOCK_K, GRID, BITS
        )
        kk = k0 + tl.arange(0, BLOCK_K)
        mask = mask_n[:, None] & (kk < K_REAL)[None, :]
        tl.store(out_ptr + offs_n[:, None] * stride_on + kk[None, :], w.to(out_ptr.dtype.element_ty), mask=mask)


GEMV_MAX_ROWS = 64  # what path="auto" uses
GEMV_ROW_LIMIT = 256  # path="gemv": the next tile, 512 rows, does not fit in shared memory
SPLIT_K_MAX = 4  # the largest SPLIT_K among the GEMV configs
# Switch points from scripts/bench_int4_prefill.py on an RTX 3090 (ADR 0023). Up to 64 rows the
# GEMV wins on almost every shape. Above that the GEMM reuses each weight tile for more rows and
# wins on layers that are not wider than they are long (K <= N) until about 1024 rows.
DEQUANT_MIN_ROWS = 1024


def use_dequant(rows: int, in_features: int, out_features: int) -> bool:
    """Whether ``int4_linear(path="auto")`` unpacks the weight and calls cuBLAS."""
    return rows > GEMV_MAX_ROWS and (rows >= DEQUANT_MIN_ROWS or in_features > out_features)


def _grid_code(grid: str, bits: int, has_zero: bool) -> int:
    """Check the weight format and return the kernels' ``GRID`` constant (see ``_dequant_tile``)."""
    if grid not in ("int", "nf4", "fp4"):
        raise ValueError(f"grid must be int, nf4 or fp4, not {grid!r}")
    if bits not in (2, 3, 4):
        raise ValueError(f"bits must be 4, 3 or 2, not {bits}")
    if grid != "int":
        if bits != 4 or has_zero:
            raise ValueError(f"{grid} weights have 4 bits and no zero point")
        return {"nf4": 2, "fp4": 3}[grid]
    if not has_zero and bits != 4:
        raise ValueError("only INT4 weights can be symmetric (no zero point)")
    return 0 if has_zero else 1


def int4_dequantize(
    qweight: Tensor,
    scale: Tensor,
    zero: Tensor | None,
    in_features: int,
    group_size: int,
    dtype: torch.dtype = torch.float16,
    *,
    bits: int = 4,
    grid: str = "int",
) -> Tensor:
    """Unpack packed 4-, 3- or 2-bit weights to a dense ``(N, in_features)`` matrix in one kernel."""
    if not triton_available():
        raise RuntimeError("int4_dequantize needs Triton and a CUDA device")
    grid_code = _grid_code(grid, bits, zero is not None)
    n, k = qweight.shape[0], qweight.shape[1] * 8 // bits
    words, halves = qweight.view(torch.int32), qweight.view(torch.int16)
    out = torch.empty(n, in_features, device=qweight.device, dtype=dtype)
    launch = lambda meta: (triton.cdiv(n, meta["BLOCK_N"]), triton.cdiv(k, meta["BLOCK_K"]))  # noqa: E731
    _dequant[launch](
        words,
        halves,
        scale,
        zero if zero is not None else scale,
        out,
        n,
        k,
        in_features,
        words.stride(0),
        scale.stride(0),
        out.stride(0),
        bits,
        grid_code,
        GROUP=group_size,
    )
    return out


def int4_linear(
    x: Tensor,
    qweight: Tensor,
    scale: Tensor,
    zero: Tensor | None,
    in_features: int,
    group_size: int,
    bias: Tensor | None = None,
    *,
    path: str = "auto",
    bits: int = 4,
    grid: str = "int",
) -> Tensor:
    """``x @ W^T + bias`` with ``W`` stored as packed INT4 (or INT3, INT2 with ``bits``).

    ``grid="nf4"`` and ``grid="fp4"`` read the 4-bit codes as NF4 levels (fp16 scale per group)
    or MXFP4 elements (one exponent byte per group of 32), without zero points (ADR 0022).

    ``path="auto"``: up to ``GEMV_MAX_ROWS`` rows use the fused GEMV; above that, the
    shapes picked by :func:`use_dequant` unpack the weight once and call cuBLAS, and the
    rest use the fused tensor core GEMM. ``"gemv"``, ``"fused"`` (the GEMM) and ``"dequant"``
    force one of them (for benchmarks and tests).
    """
    if not triton_available():
        raise RuntimeError("int4_linear needs Triton and a CUDA device")
    if x.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError("int4_linear expects fp16 or bf16 activations")
    if group_size < 32 or group_size > 128 or group_size & (group_size - 1):
        raise ValueError("the triton kernel needs a power of two group_size between 32 and 128")
    grid_code = _grid_code(grid, bits, zero is not None)
    lead = x.shape[:-1]
    x2 = x.reshape(-1, in_features).contiguous()
    m, n = x2.shape[0], qweight.shape[0]
    k = qweight.shape[1] * 8 // bits  # padded width, a multiple of group_size
    words, halves = qweight.view(torch.int32), qweight.view(torch.int16)
    z = zero if zero is not None else scale  # dummy pointer, never read without zero points
    if path not in ("auto", "gemv", "fused", "dequant"):
        raise ValueError(f"path must be auto, gemv, fused or dequant, not {path!r}")
    if path == "gemv" and m > GEMV_ROW_LIMIT:
        raise ValueError(f"path='gemv' takes at most {GEMV_ROW_LIMIT} rows, got {m}")
    if path == "dequant" or (path == "auto" and use_dequant(m, in_features, n)):
        w = int4_dequantize(qweight, scale, zero, in_features, group_size, x.dtype, bits=bits, grid=grid)
        return torch.nn.functional.linear(x, w, bias.to(x.dtype) if bias is not None else None)
    if path == "gemv" or (path == "auto" and m <= GEMV_MAX_ROWS):
        # one slot per K slice, written (or zeroed) by the kernel itself
        partial = torch.empty(SPLIT_K_MAX, m, n, device=x.device, dtype=torch.float32)
        launch = lambda meta: (triton.cdiv(n, meta["BLOCK_N"]), meta["SPLIT_K"])  # noqa: E731
        _gemv[launch](
            x2,
            words,
            halves,
            scale,
            z,
            partial,
            m,
            n,
            k,
            in_features,
            x2.stride(0),
            words.stride(0),
            scale.stride(0),
            partial.stride(0),
            partial.stride(1),
            bits,
            grid_code,
            GROUP=group_size,
            BLOCK_M=1 if m == 1 else max(16, triton.next_power_of_2(m)),  # tl.dot needs 16 rows
            SLOTS=SPLIT_K_MAX,
        )
        y = torch.empty(m, n, device=x.device, dtype=x.dtype)
        _sum_slots[(triton.cdiv(m * n, 1024),)](partial, y, m * n, SLOTS=SPLIT_K_MAX, BLOCK=1024)
    else:
        y = torch.empty(m, n, device=x.device, dtype=x.dtype)
        launch = lambda meta: (triton.cdiv(m, meta["BLOCK_M"]), triton.cdiv(n, meta["BLOCK_N"]))  # noqa: E731
        _gemm[launch](
            x2,
            words,
            halves,
            scale,
            z,
            y,
            m,
            n,
            k,
            in_features,
            x2.stride(0),
            words.stride(0),
            scale.stride(0),
            y.stride(0),
            bits,
            grid_code,
            GROUP=group_size,
            BLOCK_K=group_size,
        )
    if bias is not None:
        y += bias.to(y.dtype)
    return y.reshape(*lead, n)
