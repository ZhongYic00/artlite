"""The DiT's gated residual GEMM on the design of its own (``VisionDesign(dit=True, gate=True)``: 2 496 B off the
resident, role x's ``gres`` on): ``y = bf16(gate * (x W^T) + r)`` at a block's shape and the dispatch's effective TFLOPS.

The memtile is the budget: the output's C tiles (N/80 * ct_bytes(m)) + the residual's (the same) + the input's A panels
(K/8 * T/8 * 72) fit 512 KB. m 16 ntile 1: N 320 -> 81 KB, 1280 -> 115 KB, 3200 -> 288 KB; the wide GEMM of a block
runs at m 64 with N split (3200 = 960 + 960 + 960 + 320: 476 KB), 512 tokens a weight pass instead of 128.
"""

from __future__ import annotations

import statistics

import numpy as np
import pytest
import torch

from artlite.vision import design as D
from artlite.vision import layout as L
from artlite.vision.device import VisionDevice
from artlite.vision.ops import Gemm, Out

from ..numerics import rel_native
from .ops_ref import q
from .test_ops import drains, fills, gemm_rows, merge

COLS = 8
SD15_TFLOPS = 6.5  # (the shared overlay's measured SD 1.5 UNet, for the dispatch's effective TFLOPS)


@pytest.fixture(scope="module")
def dit_npu() -> VisionDevice:
    """The DiT's own design, its pages (``ln`` / ``r`` / ``s``) and the gate's role ``x``."""
    return VisionDevice(D.VisionDesign(gate=True, dit=True, roles=("ln", "r", "s")))


# (m, ntile, K, N, res, gate): the shape the shared tests run, the DiT's three widths at m 16, and the shape a block's
# wide GEMM runs at (m 64, N split to 960); the gate's own case last (role x's page load: see its xfail).
CASES = [(16, 1, 2560, 320, False, False), (16, 1, 3200, 320, True, False), (16, 1, 3200, 1280, True, False),
         (16, 1, 3200, 3200, True, False), (64, 1, 3200, 960, True, False), (16, 1, 3200, 320, True, True)]


@pytest.mark.parametrize("m, ntile, K, N, res, gate", [
    pytest.param(*c, marks=pytest.mark.xfail(strict=True, reason="role x's page: the gate's call corrupts the output "
                                               "(the op without the gate is bit-exact; open)")
    ) if c[-1] else pytest.param(*c) for c in CASES])
def test_dit_gated_gemm(dit_npu: VisionDevice, m: int, ntile: int, K: int, N: int, res: bool, gate: bool) -> None:
    """Within 2e-2 of the bf16 reference and cos >= 0.999; the dispatch's steady time (5 runs, median) and TFLOPS."""
    torch.manual_seed(0)
    T = m * ntile
    x = torch.randn(COLS * T, K)
    w = torch.randn(N, K) / K ** 0.5
    r = torch.randn(COLS * T, N)
    gv = torch.rand(N).bfloat16().float() * 0.5 + 0.5  # (the modulation is bf16: the command carries the same)
    X, RES = 0, K // 8 * T // 8 * L.PANEL
    Y = RES + N // 80 * ntile * L.ct_bytes(m)
    g = Gemm(m=m, ntile=ntile, K=K, N=N, x=X, y=Y, res=RES if res else None, out=Out.BF16,
             gate=gv.numpy() if gate else None)
    ybytes = N // 80 * ntile * L.ct_bytes(m)
    s = dit_npu.seq()
    f = [fills(dit_npu, "x", [L.panels(x[c * T:(c + 1) * T].numpy()) for c in range(COLS)], X)]
    if res:
        f.append(fills(dit_npu, "r", [L.ctiles(r[c * T:(c + 1) * T].numpy(), m) for c in range(COLS)], RES))
    s.op(merge(*f), {})
    s.op({c: g.col_ops() for c in range(COLS)}, gemm_rows(dit_npu, "w", g, w, None))
    s.op(drains(dit_npu, "y", ybytes, Y), {})
    tr = dit_npu.transaction(s)
    for _ in range(5):
        dit_npu.run(tr)
    dt = statistics.median(list(tr.durations)[1:])  # (the first dispatch maps the buffers and runs the prologue)
    y = np.concatenate([L.from_ctiles(yb, T, N, m)
                        for yb in dit_npu.read("y", COLS * ybytes).reshape(COLS, ybytes)])
    ref = q(x) @ q(w).T * (gv[None, :] if gate else 1.0)
    if res:
        ref = ref + r.bfloat16().float()  # (the C tile holds the residual in bf16)
    ref = ref.bfloat16().float()
    rel = rel_native(torch.from_numpy(y), ref)
    cos = float(torch.nn.functional.cosine_similarity(torch.from_numpy(y).flatten(), ref.flatten(), dim=0))
    flops = 2 * COLS * T * K * N  # (the dispatch: COLS columns of T tokens)
    tf = flops / dt / 1e12
    print(f"  m {m} K {K} N {N} res {res} gate {gate}: t {dt * 1e6:.0f} us  {tf:.2f} TFLOPS (SD 1.5 {SD15_TFLOPS})  "
          f"rel-L2 {rel:.3e}  cos {cos:.6f}")
    assert rel <= 0.02 and cos >= 0.999
