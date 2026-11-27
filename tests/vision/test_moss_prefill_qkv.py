"""B③: the DiT's qkv (N 9216) as one prefill GEMM over BFP16 tiles (compile only).

The same geometry as the patch embed (B①): 8-row BFP16 tiles (9 216-byte objects), `nrows` 4, the M dimension's
passes (M / 64), a column's 1 152 output rows over 144 row tiles. K 3 072 = 3 kc chunks, the fill's chain within
`MAX_CHAIN_BDS` (16): no part split.
"""
from __future__ import annotations

from artlite.gemm.gemm_q import GemmQOperator


def test_the_qkv_as_a_prefill_gemm() -> None:
    M, K, N, KC, ROWS_T, NROWS = 512, 3072, 9216, 1024, 8, 4
    tile_bytes = 9_216
    n_rt = (N // 8) // ROWS_T
    passes = M // (NROWS * 16)
    cols = N // 8
    op = GemmQOperator(fmt="BFP16", rows=ROWS_T, M=M, K=K, N=N, tile_bytes=tile_bytes, col_bytes=n_rt * tile_bytes,
                       passes=passes, out_cols=[[c * cols + p * NROWS for p in range(passes)] for c in range(8)],
                       kc=KC, tiles=8, nrows=NROWS)
    assert op.geo.nsb == 4 and op.geo.k_rep == 1 and not op.geo.planar
    assert (K // KC) <= 16  # (the fill's chain: a shim BD per K chunk and block)
    op.compile()
