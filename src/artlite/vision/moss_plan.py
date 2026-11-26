"""The DiT's projections as the prefill overlay's GEMMs: the placement math, and what it demands of the shapes.

The prefill GEMMs (`gemm_q` / `gemm_qd`) stream the columns' weight tiles: 16-row BFP16 tiles, 8 columns, a pass of
64 rows a column, K chunks of `kc` columns (`gemm_q`: "tiles of 1024 columns", the Llama / Qwen images), at most
`MAX_CHAIN_BDS` chained shim BDs of fill (a run of blocks), at most `MAX_PASSES` passes a GEMM (the array's BD
iteration limit). This module is the DiT's side of that contract — a pure plan (no weights, no image): the projections
and the derived numbers a `MossImage` has to meet.
"""

from dataclasses import dataclass

COLS = 8  # (the array's columns)
KC = 1024  # (a K chunk: the Llama / Qwen images' kc)
ROWT = 16  # (a BFP16 row tile)
PASS = 64  # (a row tile's passes: 64 rows a column a pass)
MAX_CHAIN_BDS = 16  # (a GEMM's chained fill: one shim BD per K chunk and block)
MAX_PASSES = 64  # (a GEMM's BD iterations)

D_MODEL, D_PAD = 3072, 3200
F_MODEL, F_PAD = 8192, 8240


def _pad(v: int, m: int) -> int:
    return -(-v // m) * m


@dataclass(frozen=True)
class Projection:
    """One of the DiT's linears as a prefill GEMM: its K and N (the model's), and what the overlay's tiling makes of
    them. `N` and `K` are the *padded* numbers the image has to carry (a column's rows a pass, a K chunk's columns)."""

    name: str
    K: int
    N: int

    def __post_init__(self) -> None:
        assert self.K > 0 and self.N > 0

    @property
    def k_chunks(self) -> int:
        return -(-self.K // KC)

    @property
    def k_padded(self) -> int:
        """The K the image carries: whole `kc` chunks (the patch embed's 128 pads to one)."""
        return self.k_chunks * KC

    @property
    def n_per_col(self) -> int:
        return -(-self.N // COLS)

    @property
    def n_padded(self) -> int:
        """The N the image carries: whole passes of 64 rows a column (`COLS * PASS` = 512 rows a projection)."""
        return _pad(self.n_per_col, PASS) * COLS

    @property
    def row_tiles(self) -> int:
        return self.n_per_col // ROWT

    @property
    def passes_per_col(self) -> int:
        return self.n_per_col // PASS

    @property
    def chain_bds(self) -> int:
        """A chained fill's shim BDs: one per K chunk and block (a projection of more runs than MAX_CHAIN_BDS splits
        over `k_part`s)."""
        return self.k_chunks

    @property
    def fits_one_gemm(self) -> bool:
        return self.chain_bds <= MAX_CHAIN_BDS and self.passes_per_col <= MAX_PASSES

    @property
    def weight_bytes(self) -> int:
        """The bf16 bytes the image carries (the padding's zeros included)."""
        return self.k_padded * self.n_padded * 2


# (the DiT's projections: the minimum slice's two, then the block's others)
PATCH_EMBED = Projection("patch_embed", 128, D_MODEL)
QKV = Projection("qkv", D_MODEL, 3 * D_MODEL)
O_PROJ = Projection("o", D_MODEL, D_MODEL)
GATE_UP = Projection("gate_up", D_MODEL, 2 * F_MODEL)
DOWN = Projection("down", F_MODEL, D_MODEL)
PROJECTIONS = (PATCH_EMBED, QKV, O_PROJ, GATE_UP, DOWN)
