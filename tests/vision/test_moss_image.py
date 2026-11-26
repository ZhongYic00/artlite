"""`artlite.vision.moss_image`: the DiT block's weights packed as the prefill GEMMs' BFP16 tiles (synthetic weights)."""
from __future__ import annotations

import numpy as np
from ml_dtypes import bfloat16 as mlbf

from artlite.vision import moss_image as I
from artlite.vision import moss_plan as P


def _weights(scale: float = 0.02) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(5)
    return {p.name: rng.normal(0, scale, (p.N, p.K)).astype(np.float32) for p in P.PROJECTIONS}


def test_region_layout_and_byte_totals() -> None:
    """The regions' offsets (aligned) and sizes (the projections' bf16 bytes, `moss_plan`'s table), the GEMMs' limits
    (passes <= 32, chain BDs <= 8) and the whole image's size."""
    img = I.MossImage()
    img.verify()
    for p in P.PROJECTIONS:
        off, size = img.at(p.name)
        assert size == p.weight_bytes == p.k_padded * p.n_padded * 2
        assert off % I.ALIGN == 0
        assert p.passes_per_col <= 32 and p.chain_bds <= 8
    # (the tile walk: 8 columns of 16-row tiles over the K chunks)
    want = sum(p.row_tiles * p.k_chunks * P.COLS for p in P.PROJECTIONS)
    data = img.pack(_weights())
    assert len(data) >= img.size and len(data) % I.ALIGN == 0
    assert want * I.TILE_BYTES <= len(data) < want * I.TILE_BYTES + P.COLS * I.ALIGN


def test_the_padding_is_zero_and_the_weights_round_trip() -> None:
    """The model's rows and columns survive the pack (bf16), and the padding (the patch embed's K 128 -> 1024 and the
    rows past the model's N) is zero."""
    img = I.MossImage()
    w = _weights()
    data = img.pack(w)
    pe_off, _ = img.at("patch_embed")
    # (the patch embed's first column, first tile: the first 16 rows of the model's 128 columns, then the K padding)
    tile = np.frombuffer(data[pe_off:pe_off + I.TILE_BYTES], np.uint8).view(mlbf)
    got = tile.astype(np.float32).reshape(16, P.KC)
    want = np.zeros((16, P.KC), np.float32)
    want[:, :P.PATCH_EMBED.K] = w["patch_embed"][:16]
    assert np.allclose(got, np.asarray(want).astype(mlbf).astype(np.float32))
    # (a qkv tile of the model's rows and columns: bf16-rounded)
    q_off, _ = img.at("qkv")
    tile = np.frombuffer(data[q_off:q_off + I.TILE_BYTES], np.uint8).view(mlbf)
    got = tile.astype(np.float32).reshape(16, P.KC)
    assert np.allclose(got, np.asarray(w["qkv"][:16, :P.KC]).astype(mlbf)
                       .astype(np.float32))
