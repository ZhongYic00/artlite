"""B④: the prototype's three segments in one design (patch_embed -> norm -> qkv), the buffers chained by name.

The C of one operator is the A of the next (`X -> H1 -> H2 -> Q`); the fused operator's buffer layout is what makes
the L1 regions alias (each operator's own `_l1_layout` alone sums past a core's 64 KB, so the chain is only feasible
as a fused design's sequence). The norm's weight is its own argument (`NMW`), where the step's fold writes
`gamma * (1 + scale)`; its post-norm shift (the fold's other half, #9) is the norm operator's `shift` parameter to come.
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


def test_the_prototype_s_three_segments_in_one_design() -> None:
    """The patch embed, the norm and the qkv chained by buffer names: constructs and compiles."""
    pe, qkv = _gemm(1024, 3072), _gemm(3072, 9216)
    nm = PrefillNormOperator(T=512, add=False, E=3072, eps=1e-5, cols=8)
    assert len(pe.get_arg_spec()) == 3 and len(nm.get_arg_spec()) == 3
    fused = FusedOperator(name="moss_b4", runlist=[(pe, "X", "PEW", "H1"), (nm, "H1", "NMW", "H2"),
                                                   (qkv, "H2", "QKVW", "Q")], input_args=["X"], output_args=["Q"])
    fused.compile()
