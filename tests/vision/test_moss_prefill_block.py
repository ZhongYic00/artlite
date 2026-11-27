"""B④ extended: the whole DiT block's seven segments in one design (the attention is an input for now).

patch_embed -> norm1 -> qkv -> [attention] -> o -> norm2 -> gate_up -> down, the buffers chained by name; the qkv's C
and the last residual are the chain's outputs. This is a3-1's 1-dispatch shape: every projection and the two norms in
one fused design (the attention, being the prefill operator's, is the eighth segment to come). ``qk``/``o``/``gu``/
``dn`` run the same BFP16 geometry the patch embed pins (8-row tiles, `nrows` 4, the M dimension's passes).
"""
from __future__ import annotations

from artlite.gemm.gemm_q import GemmQOperator
from artlite.operators.fused.operator import FusedOperator
from artlite.prefill.norm.prefill_norm import PrefillNormOperator

M, KC, ROWS_T, NROWS = 512, 1024, 8, 4


def _gemm(K: int, N: int) -> GemmQOperator:
    tile_bytes, n_rt = 9_216, (N // 8) // ROWS_T
    passes, cols = M // (NROWS * 16), N // 8
    return GemmQOperator(fmt="BFP16", rows=ROWS_T, M=M, K=K, N=N, tile_bytes=tile_bytes, col_bytes=n_rt * tile_bytes,
                         passes=passes, out_cols=[[c * cols + p * NROWS for p in range(passes)] for c in range(8)],
                         kc=KC, tiles=8, nrows=NROWS)


def test_the_block_s_seven_segments_in_one_design() -> None:
    """The block without the attention (an input buffer in its place): constructs and compiles."""
    pe, qkv, opj = _gemm(1024, 3072), _gemm(3072, 9216), _gemm(3072, 3072)
    gu, dn = _gemm(3072, 16256), _gemm(8192, 3072)
    nm1, nm2 = (PrefillNormOperator(T=512, add=False, E=3072, eps=1e-5, cols=8) for _ in range(2))
    fused = FusedOperator(name="moss_block",
                          runlist=[(pe, "X", "PEW", "H1"), (nm1, "H1", "NMW1", "H2"), (qkv, "H2", "QKVW", "Q3"),
                                   (opj, "Q3b", "OW", "H3"), (nm2, "H3", "NMW2", "H4"), (gu, "H4", "GUW", "GU"),
                                   (dn, "GU", "DW", "H5")],
                          input_args=["X", "Q3b"], output_args=["Q3", "H5"])
    fused.compile()
