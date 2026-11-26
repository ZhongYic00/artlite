"""A single-stream DiT's AdaLN on the host (MOSS-Image's blocks): the modulation folded into a norm's coefficients, the
gate's reference arithmetic, and the two forms the gate answers to.

MOSS-Image computes one `mod[6][dim]` per sample and timestep (``shared_block_modulation``), shared by every block
(``pipeline_moss_image.py``): a block's norm input is ``rms(x) * (1 + scale) + shift`` and each sub-block's output is
gated, ``x + sub(x) * gate``. Both are per-sample constants, so neither needs an activation-side op of its own:

- the norm's input modulation is folded into the coefficients the apply already takes: ``gamma * (1 + scale)`` for its
  per-channel gamma and ``shift`` for its beta (``core``'s apply is a full affine, ``z = (x a + b) s + t``, so a change
  of ``s`` and ``t`` is all it takes: ``Apply.gamma_beta`` carries them, fp32);
- the gate is ``Gemm.gate``: the pass's fp32 C tile times the pass's bf16 gate before the residual add
  (``core``'s ``_gate_f``, an exact bf16 product by ``al::mulc``).

This module is the host side of both: the fold, and the arithmetic in the order the kernels compute it, which a model's
CPU reference and its tests judge against plain fp32.
"""

from __future__ import annotations

import numpy as np
from ml_dtypes import bfloat16


def bf(x: np.ndarray) -> np.ndarray:
    """x rounded to bf16 (nearest even, as the kernels' ``conv_even``)."""
    return np.asarray(x, np.float32).astype(bfloat16).astype(np.float32)


def split2(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A value as bf16 hi + lo (``al::split2``: the kernels' ~16-bit fp32 pairs)."""
    hi = np.asarray(x, np.float32).astype(bfloat16)
    lo = (np.asarray(x, np.float32) - hi.astype(np.float32)).astype(bfloat16)
    return hi, lo


def fold(gamma: np.ndarray, beta: np.ndarray, scale: np.ndarray, shift: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A step's norm coefficients: ``gamma * (1 + scale)`` and ``beta + shift`` (fp32: an op's norm with a zero beta
    takes the shift alone). One multiply per channel per norm: 42 blocks of a DiT of dim 3072 fold in 258 048
    multiplies, and the two conditional branches of a classifier-free guidance share one timestep's modulation."""
    g = np.asarray(gamma, np.float32) * (1.0 + np.asarray(scale, np.float32).reshape(-1))
    b = np.asarray(beta, np.float32).reshape(-1) + np.asarray(shift, np.float32).reshape(-1)
    return g.astype(np.float32), b.astype(np.float32)


def apply(x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, *, eps: float = 1e-6) -> np.ndarray:
    """The apply's arithmetic, bf16 out: ``(x a) * s + t`` with ``a = 1 / rms`` fp32, ``s`` and ``t`` the fp32
    coefficients split to bf16 hi + lo (``Apply.gamma_beta``'s slots), one rounding at the end."""
    x = np.asarray(x, np.float32)
    a = 1.0 / np.sqrt((x * x).mean(-1, keepdims=True) + eps)
    v = x * a
    sh, sl = split2(gamma)
    th, tl = split2(beta)
    return bf(v * (sh.astype(np.float32) + sl.astype(np.float32)) + th.astype(np.float32) + tl.astype(np.float32))


def gate_values(gate: np.ndarray, *, tokens: int = 64) -> np.ndarray:
    """A pass's gate over a C tile's values in the order ``_gate_f`` walks: per 64-value block ([8 tokens][8 channels])
    its ``cb``'s 8 channels, over the tile's [rb][cb] blocks (the host packs the 80 channels, ``Gemm.gate_bytes``)."""
    per_block = np.tile(np.asarray(gate, np.float32).reshape(-1, 8), (1, 8)).reshape(-1)  # (640 per row block)
    return np.tile(per_block, tokens // 8)


def gate_res(gate: np.ndarray, delta: np.ndarray, res: np.ndarray) -> np.ndarray:
    """The gated residual epilogue, bf16 out: ``_gate_f`` (``al::mulc``, two products against an exact bf16) then the
    residual MAC of ``_res_f2b``, one rounding at the end. gate: per value, ``gate_values`` of a pass's 80 channels."""
    d = np.asarray(delta, np.float32)
    hi, lo = split2(d)
    g = np.asarray(gate, np.float32)
    return bf(hi.astype(np.float32) * g + lo.astype(np.float32) * g + np.asarray(res, np.float32))
