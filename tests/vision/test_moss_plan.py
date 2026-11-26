"""`artlite.vision.moss_plan`: the DiT's projections against the prefill GEMM's tiling (a host plan, no weights)."""
from __future__ import annotations

from artlite.vision import moss_plan as P


def test_the_prefill_tiling_of_the_dit_s_projection_ends() -> None:
    """The N the image must carry: whole passes (64 rows a column, 512 rows a projection); the K: whole `kc` chunks
    (the patch embed's 128 pads to one); and whether each fits one GEMM's fill and pass limits."""
    # (the model's N vs what the tiling needs)
    assert P.PATCH_EMBED.n_padded == 3072 and P.PATCH_EMBED.n_padded == P.D_MODEL
    assert P.QKV.n_padded == 9216 == 3 * 3072
    assert P.GATE_UP.n_padded == 16384 == 2 * P.F_MODEL
    assert P.DOWN.n_padded == 3072
    # (the K chunks: kc 1024; the patch embed's 128 takes one)
    assert P.PATCH_EMBED.k_chunks == 1 and P.PATCH_EMBED.k_padded == 1024
    assert P.QKV.k_chunks == 3 and P.QKV.k_padded == 3072
    assert P.DOWN.k_chunks == 8 and P.DOWN.k_padded == 8192
    # (a column's passes and the chain's BDs, against the GEMM's limits)
    for p in P.PROJECTIONS:
        assert p.n_per_col % P.PASS == 0, p.name
        assert p.fits_one_gemm, p.name
    assert P.GATE_UP.passes_per_col == 16384 // P.COLS // P.PASS == 32
    assert P.QKV.chain_bds == 3
    # (the bytes the image carries: the padded shapes' zeros included)
    assert P.PATCH_EMBED.weight_bytes == 1024 * 3072 * 2 == 6_291_456
    assert P.QKV.weight_bytes == 3072 * 9216 * 2 == 56_623_104
