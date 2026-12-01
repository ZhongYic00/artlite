"""`models.moss_image.moss_image`: the DiT block's weights packed as the prefill GEMMs' BFP16 tiles (synthetic weights)."""
from __future__ import annotations

import numpy as np
from ml_dtypes import bfloat16 as mlbf

from models.moss_image import moss_image as I
from models.moss_image import moss_plan as P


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
        assert size == p.weight_bytes * 9 // 16 == p.k_padded * p.n_padded * 9 // 8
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
    from artlite.operators import bfp16
    pe_off, _ = img.at("patch_embed")
    # (the patch embed's first column, first tile: the first 8 rows of the model's 128 columns, then the K padding)
    tile = np.frombuffer(data[pe_off:pe_off + I.TILE_BYTES], np.uint8).view(mlbf)
    got = np.asarray(bfp16.from_panels(tile, 8, P.KC), np.float32)
    want = np.zeros((8, P.KC), np.float32)
    want[:, :P.PATCH_EMBED.K] = w["patch_embed"][:8]
    assert np.allclose(got, np.asarray(want).astype(mlbf).astype(np.float32), atol=2e-2)  # (bfp16's 7-bit mantissa)
    # (a qkv tile of the model's rows and columns: bf16-rounded)
    q_off, _ = img.at("qkv")
    tile = np.frombuffer(data[q_off:q_off + I.TILE_BYTES], np.uint8).view(mlbf)
    got = np.asarray(bfp16.from_panels(tile, 8, P.KC), np.float32)
    assert np.allclose(got, np.asarray(w["qkv"][:8, :P.KC]).astype(mlbf).astype(np.float32), atol=2e-2)


def test_the_whole_model_s_regions() -> None:
    """The whole model's image: 42 layers of four weight-bearing projections (the block's qkv / o / gate_up / down) and
    one shared patch embed — the offsets contiguous (no overlap), the sizes the block's, and the total the arithmetic
    that separates §42's block figure (the patch embed counted once per block) from the model's (it is shared)."""
    from models.moss_image import moss_plan as P

    regions = __import__("models.moss_image.moss_image", fromlist=["model_regions"]).model_regions()
    assert len(regions) == P.LAYERS * 4 + 1 == 169
    keys = [k for k in regions if k != "patch_embed"]
    assert keys[0] == "L0.qkv" and keys[-1] == f"L{P.LAYERS - 1}.down"
    ends = []
    for k in keys:
        off, size = regions[k]
        assert off >= (ends[-1] if ends else 0), k
        assert off % I.ALIGN == 0
        ends.append(off + size)
    total = __import__("models.moss_image.moss_image", fromlist=["model_bytes"]).model_bytes()
    block = I.MossImage()
    per = {n: sz for n, (o, sz) in block.regions.items()}
    want = sum(P.LAYERS * per[n] for n in ("qkv", "o", "gate_up", "down")) + per["patch_embed"]
    assert total == want
    # (§42: 232.78 MB a block with the patch embed counted in it; the model shares the embed: 42 * (that - 6.29 MB) + 6.29)
    assert block.size == 130_940_928  # (the image packs 9/16 of the data's bytes)
    assert total == P.LAYERS * (block.size - per["patch_embed"]) + per["patch_embed"] == 5_354_422_272
    # (the model's bf16 arithmetic: 4.76 B params of a block times 42 plus the embed — the index's 10.16 GB is +6.7%)
    assert abs(total - 10_164_617_280) / 10_164_617_280 < 0.5  # (packed at 9/16: the model image is 5.36 GB)
