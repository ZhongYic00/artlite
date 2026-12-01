"""D1: the patch embed's single-segment device dispatch (a host test that dispatches once).

The op's arguments are the driver's (the image's packed region for W, the panels for A); the reference is the same
GEMM at the padded K the op reads (128 real columns, the rest of the kc chunk zero). The measure is the output's
rel-L2 (the C argument plain bf16 (M, N), row-major).
"""
from __future__ import annotations

import numpy as np
import torch
from ml_dtypes import bfloat16 as mlbf

from artlite.gemm.gemm_q import GemmQOperator
from artlite.operators import bfp16
from artlite.operators.fused.operator import FusedOperator
from models.moss_image import dit_chain as C
from models.moss_image import moss_image as MI
from models.moss_image import moss_plan as P

from ..numerics import rel_native


def test_the_patch_embed_dispatches() -> None:
    """One dispatch of the patch embed: rel-L2 <= 2e-2 against the host GEMM at the padded K."""
    T, K, N, KC, NROWS = 512, 1024, 3072, 1024, 4
    img = MI.MossImage((P.PATCH_EMBED,))
    col_bytes = (N // 8) // P.ROWT * MI.TILE_BYTES
    passes = (N // 8) // 64
    op = GemmQOperator(fmt="BFP16", rows=P.ROWT, M=T, K=K, N=N, tile_bytes=MI.TILE_BYTES, col_bytes=col_bytes,
                       passes=passes, out_cols=[[(N // 8) * c + 64 * p for p in range(passes)] for c in range(8)],
                       kc=KC, tiles=8, nrows=NROWS)
    fused = FusedOperator(name="moss_d1_t", runlist=[(op, "X", "W", "C")], input_args=["X", "W"],
                          output_args=["C"])
    fused.compile()
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, (T, K)).astype(np.float32)
    w = rng.normal(0, 0.02, (N, K)).astype(np.float32)
    fused.get_buffer("X")[:] = np.asarray(bfp16.to_panels(x))
    nb = np.asarray(fused.get_buffer("W")).size
    fused.get_buffer("W")[:] = np.frombuffer(img.pack({"patch_embed": w[:, :128]}), np.uint8)[:2 * nb].view(mlbf)
    fused.sync_inputs()
    fused()
    fused.sync_outputs()
    c = np.asarray(fused.get_buffer("C"), np.float32).reshape(T, N)
    wref = np.zeros((N, K), np.float32)
    wref[:, :128] = w[:, :128]  # (the op reads the rest of the kc chunk as zero)
    ref = C.linear(wref, x)
    rel = rel_native(torch.from_numpy(c[:, :N]), torch.from_numpy(ref))
    assert rel <= 2e-2, rel
