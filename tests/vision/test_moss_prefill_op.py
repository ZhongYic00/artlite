"""B①: the DiT's patch embed as a single prefill GEMM over the prefill overlay's BFP16 tiles (compile only).

The op needs no weight image: `GemmQOperator` takes the geometry explicitly. The contracts this pins (each is a
comment in `artlite.gemm.gemm_q`): BFP16 tiles are 8 rows of 288-byte row/super-blocks (a 9 216-byte image object),
`nrows` is the A producers' rows (<= 4: their shim columns are 2 * row), and the GEMM's passes are the M dimension's
(M / (nrows * 16)).
"""
from __future__ import annotations

from artlite.gemm.gemm_q import GemmQOperator


def test_the_patch_embed_as_a_prefill_gemm() -> None:
    """M 512, K 1024 (the latent's 128 padded to one kc chunk), N 3072: constructs and compiles."""
    M, K, N, KC, ROWS_T, NROWS = 512, 1024, 3072, 1024, 8, 4
    tile_bytes = 9_216
    n_rt = (N // 8) // ROWS_T
    passes = M // (NROWS * 16)
    cols = N // 8
    op = GemmQOperator(fmt="BFP16", rows=ROWS_T, M=M, K=K, N=N, tile_bytes=tile_bytes,
                       col_bytes=n_rt * tile_bytes, passes=passes,
                       out_cols=[[c * cols + p * NROWS for p in range(passes)] for c in range(8)], kc=KC,
                       tiles=8, nrows=NROWS)
    # (the contracts the geometry pins)
    assert op.geo.R == 8 and op.geo.nrows == NROWS and op.geo.passes == passes
    assert op.geo.tile_bytes == tile_bytes and op.geo.col_bytes == n_rt * tile_bytes
    op.compile()
