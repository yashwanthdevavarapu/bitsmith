"""Pack unsigned 3-bit and 2-bit codes.

INT3: two bit planes along the last dimension, so no code straddles a byte (ADR 0023).
For ``K`` codes, the first ``K / 4`` bytes hold the low two bits of every code, packed
like INT2, and the last ``K / 8`` bytes hold the high bits, code ``8j + i`` at bit ``i``::

    byte[j]         = lo[4j] | lo[4j+1] << 2 | lo[4j+2] << 4 | lo[4j+3] << 6     j < K / 4
    byte[K / 4 + j] = hi[8j] | hi[8j+1] << 1 | ... | hi[8j+7] << 7               j < K / 8

3 bits per weight, no padding. A packed row must be unpacked whole: the position of the
high bits depends on ``K``.

INT2: four codes per byte, element ``4k + i`` at bit offset ``2i``, the same layout as
the 2-bit ternary format.
"""

from __future__ import annotations

import torch
from torch import Tensor


def _check(codes: Tensor, bits: int, multiple: int, validate: bool) -> Tensor:
    if codes.shape[-1] % multiple:
        raise ValueError(f"last dimension must be a multiple of {multiple}, got {codes.shape[-1]}")
    c = codes.to(torch.int32)
    if validate and c.numel() and (int(c.min()) < 0 or int(c.max()) >= 1 << bits):
        raise ValueError(f"int{bits} codes must lie in [0, {(1 << bits) - 1}]")
    return c


def pack_int3(codes: Tensor, *, validate: bool = True) -> Tensor:
    """Pack codes in ``[0, 7]`` (last dim a multiple of 8) into ``3/8`` as many bytes.

    ``validate=False`` skips the range check (a host read), as in :func:`pack_int4`.
    """
    c = _check(codes, 3, 8, validate)
    shifts = torch.arange(8, device=c.device, dtype=torch.int32)
    high = ((c >> 2).reshape(*c.shape[:-1], -1, 8) << shifts).sum(dim=-1)  # one bit each, so the sum is an OR
    return torch.cat([pack_int2(c & 0b11, validate=False), high.to(torch.uint8)], dim=-1)


def unpack_int3(packed: Tensor) -> Tensor:
    """Inverse of :func:`pack_int3`. Returns uint8 codes."""
    if packed.shape[-1] % 3:
        raise ValueError(f"last dimension must be a multiple of 3, got {packed.shape[-1]}")
    k = packed.shape[-1] // 3 * 8
    low = unpack_int2(packed[..., : k // 4])
    shifts = torch.arange(8, device=packed.device, dtype=torch.int32)
    high = (packed[..., k // 4 :].to(torch.int32).unsqueeze(-1) >> shifts) & 1
    return low | (high.reshape(*packed.shape[:-1], -1) << 2).to(torch.uint8)


def pack_int2(codes: Tensor, *, validate: bool = True) -> Tensor:
    """Pack codes in ``[0, 3]`` (last dim a multiple of 4), four per byte."""
    c = _check(codes, 2, 4, validate)
    groups = c.reshape(*c.shape[:-1], -1, 4)
    shifts = torch.arange(0, 8, 2, device=c.device, dtype=torch.int32)
    return (groups << shifts).sum(dim=-1).to(torch.uint8)


def unpack_int2(packed: Tensor) -> Tensor:
    """Inverse of :func:`pack_int2`. Returns uint8 codes."""
    shifts = torch.arange(0, 8, 2, device=packed.device, dtype=torch.int32)
    codes = (packed.to(torch.int32).unsqueeze(-1) >> shifts) & 0b11
    return codes.reshape(*packed.shape[:-1], -1).to(torch.uint8)
