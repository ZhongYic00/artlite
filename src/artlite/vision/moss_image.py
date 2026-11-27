"""The DiT's weight image: the block's projections packed as the prefill GEMMs' BFP16 tiles.

A projection's region holds, per column (8) and row tile (16 rows of the model's N per column), its K chunk tiles
(1024 columns a tile, the image's ``kc``), in ``gemm_q``'s convention (a row tile's chunks consecutive: ``kc_group``
all of them here). A tile is 16 rows x 1024 columns of bf16: 32 768 B. A projection whose K is short of a chunk
(the patch embed's 128) pads to one chunk with zero columns; a projection whose N is short of whole passes pads with
zero rows — both never read by the GEMMs that matter, but they keep the tile walk simple.

This is the layout, not the weights: a synthetic bf16 tensor of the right shape packs the same bytes the model's
would (the packer takes the model's (N, K) matrix, pads it, and rounds to bf16), so the offsets, the tile walk and the
byte totals can be asserted without a 10 GB download.
"""

import numpy as np

from ..operators import bfp16
from . import moss_plan as P

TILE_BYTES = 8 * P.KC * 9 // 16 * 2  # (a BFP16 tile: 8 rows of a K chunk, packed: 4 608 bf16 = 9 216 B)
ALIGN = 4096  # (a region's start: a page's granularity, the MEMTILE / DMA's comfort)


def _align(v: int) -> int:
    return -(-v // ALIGN) * ALIGN


class MossImage:
    """The block's five projections as one image: the regions' offsets and sizes, and the packer of their tiles."""

    def __init__(self, projections: tuple[P.Projection, ...] = P.PROJECTIONS) -> None:
        self.projections = tuple(projections)
        self.regions = {}
        off = 0
        for p in self.projections:
            size = p.weight_bytes * 9 // 16  # (the image packs a tile's values at 9/16: 4 608 bf16 elements = 9 216 B)
            self.regions[p.name] = (off, size)
            off = _align(off + size)
        self.size = off

    def at(self, name: str) -> tuple[int, int]:
        return self.regions[name]

    def pack(self, weights: dict[str, np.ndarray]) -> bytes:
        """The image's bytes: per projection, a column of its rows as 16-row tiles over its K chunks (the model's
        (N, K) matrix padded on both sides, the padding zero), in the columns' walk."""
        out = bytearray()
        for p in self.projections:
            w = np.asarray(weights[p.name], np.float32)
            assert w.shape == (p.N, p.K), (p.name, w.shape)
            img = np.zeros((p.n_padded, p.k_padded), np.float32)
            img[:p.N, :p.K] = w
            for c in range(P.COLS):
                for rt in range(p.row_tiles):
                    for kc in range(p.k_chunks):
                        # (the tile's values as bfp16 panels: 4 608 elements = 9 216 B, the image's object)
                        tile = img[c * p.n_per_col + 8 * rt:c * p.n_per_col + 8 * rt + 8,
                                   kc * P.KC:(kc + 1) * P.KC]
                        out += np.asarray(bfp16.to_panels(tile)).tobytes()
            out += b"\x00" * (_align(len(out)) - len(out))
        return bytes(out)

    def verify(self) -> None:
        """The image's regions and the GEMMs' limits (`moss_plan`)."""
        for p in self.projections:
            assert p.fits_one_gemm, p.name
            off, size = self.regions[p.name]
            assert off % ALIGN == 0 and size == p.weight_bytes * 9 // 16, p.name


def model_regions() -> dict[str, tuple[int, int]]:
    """The whole model's regions: a block's four weight-bearing projections per layer (qkv, o, gate_up, down — the
    patch embed is shared, one region) then the shared patch embed at the end. The layer-0 region is the block's
    layout; every layer repeats it region by region (a run of one layer's four regions is a layer's weight stream)."""
    block = MossImage()
    out: dict[str, tuple[int, int]] = {}
    off = 0
    for layer in range(P.LAYERS):
        for name in ("qkv", "o", "gate_up", "down"):
            size = dict(block.regions)[name][1]
            out[f"L{layer}.{name}"] = (off, size)
            off = _align(off + size)
    out["patch_embed"] = (off, dict(block.regions)["patch_embed"][1])
    return out


def model_bytes() -> int:
    """The whole image's bytes (the last region's end, unpadded)."""
    regions = model_regions()
    off, size = regions["patch_embed"]
    return off + size
