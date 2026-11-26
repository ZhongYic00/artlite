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
from ml_dtypes import bfloat16 as mlbf

from . import moss_plan as P

TILE_BYTES = 16 * P.KC * 2  # (a BFP16 tile: 16 rows of a K chunk)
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
            size = p.weight_bytes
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
                col = np.asarray(img[c * p.n_per_col:(c + 1) * p.n_per_col]).astype(mlbf)
                cb = col.view(np.uint8)
                for rt in range(p.row_tiles):
                    rows = cb[16 * rt:16 * rt + 16]
                    for kc in range(p.k_chunks):
                        # (cb is the byte view: a K chunk is KC bf16 columns = 2 KC bytes)
                        out += np.ascontiguousarray(rows[:, 2 * kc * P.KC:2 * (kc + 1) * P.KC]).tobytes()
            out += b"\x00" * (_align(len(out)) - len(out))
        return bytes(out)

    def verify(self) -> None:
        """The image's regions and the GEMMs' limits (`moss_plan`)."""
        for p in self.projections:
            assert p.fits_one_gemm, p.name
            off, size = self.regions[p.name]
            assert off % ALIGN == 0 and size == p.weight_bytes, p.name
