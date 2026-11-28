"""The DiT block's attention in the prefill form (`prefill.attn`): the chunk's 512 tokens, all of it one dispatch.

The block's attention is MHA-24 over its chunk: head_dim 128, 64 rotated pairs, every row every key (non-causal). The
decode form (`moss_attn.BlockAttention`) runs it as 4-row passes of the decode design: 128 passes, the chunk's cache
(K / V records) read once per pass. Here the prefill overlay's operators run it as 64-query passes of the chunk's cache:
one `PrepOperator` builds the chunk's K / V records and the Q panels, three `AttnOperator`s (one per head of a column)
attend with 2 row blocks of 8 queries per core and pass, and all four designs dispatch once (`FusedOperator`).

Geometry (the array's 8 columns, 24 query = 24 KV heads): a column of the prep holds its 3 heads (q heads 3 c ..,
the qkv GEMM's C row q | k | v of the model's 9 216, a column's slice 3 heads at 3 c hd — `Layout(pitch, off, stride)`);
the column's 3 KV heads are the cache's heads 3 c .. (MHA: head 3 c + k of the column's k-th query head). A cache
object (`Shape.a_bytes`) is 64 positions of one head: a K object of 8 records (8 positions each) of the ND = 16
d-blocks' single bfp16 panels, 9 216 B, and the V object likewise (a group of 64 positions = 2 objects, 18 432 B);
the chunk is 8 groups, so a head's cache is 147 456 B and the array's 24 heads 3.5 MB. The attention's passes:
`pq` = 32 qb = 64 queries (qb 2 from L1: 30 272 B of a core) over the four cores of a design, `m` = pg / pq = 1 pass
per cache group, 8 passes per design. Each design's one column carries head 3 c + k: its Q units are the prep's
head k of each token group (`qs_heads` 3, `qs_head` k), its KV heads the cache's `kv_head0` k + c `kv_head_step` 3,
its A panels head `a_head0` k + c `a_head_step` 3 of the o GEMM's 24-head row.

The cores see the chunk's whole cache in the non-causal mode (`AttnMode`'s `Kind.NONCAUSAL` with the chunk's length
as the state: every row every key, no mask, no skip — the SEG argument's lo 0 / hi 512 for every row), so the eight
passes stream the head's 8 groups from the cache every time: 8 passes × 147 456 B × 8 columns × 3 designs ≈ 28 MB of
DDR reads per chunk, against the decode form's 128 × 3.5 MB ≈ 450 MB.

Scale: the DiT's softmax is q k / sqrt(hd) over the per-head RMS-normed, rotate-half operands; the prep's Q panels
carry q / sqrt(hd) / log2 (its `Shape.scale`: scores in log2 units) and its K records the normed / rotated k, its V
records the raw v. The per-head norm is `adaln.head_rms`'s (eps 1e-6; the host's reference 1e-6) and the rotate-half
the DiT's (`adaln.rope_rot`: pairs (i, i + 64)), its angles the chunk's (`adaln.rope_angles`; the CS argument's rows
are the tokens' [cos 64 | sin 64] fp32).

The block has no output gate. `o` comes back as the o GEMM's A: bfp16 panels of the 24 heads' 128 dims per token.
"""

from __future__ import annotations

import time

import numpy as np
from ml_dtypes import bfloat16

from ..operators import bfp16
from ..operators.fused.operator import FusedOperator
from ..prefill import attn as PA
from ..prefill.gemm import Layout
from . import adaln
from .moss_attn import norm_pair

DM, HEADS, HD, ROT = 3072, 24, 128, 64
COLS = 8
HPC = HEADS // COLS  # (a column's heads: 3, one KV head each)
A_BYTES = 9216  # (a cache object: 64 positions of one head's K or V, single bfp16 panels)
TOKENS = 512
PG = 64  # (a cache group's positions: pages of a head's cache, `Shape.pg`)
EPS = 1e-6


def layout() -> Layout:
    """The qkv GEMM's C as the prep reads it: per column the model's 3 heads at 3 c hd of the row q | k | v."""
    return Layout(3 * HD, {"q": 0, "k": DM, "v": 2 * DM}, stride=3 * DM)


def shape() -> PA.Shape:
    """The prep's shape: a column's 3 q heads and its 3 KV heads (MHA), single bfp16 K and V records."""
    return PA.Shape(hd=HD, qh=HPC, kp=1, a_bytes=A_BYTES, hpc=HPC)


def attn_shape() -> PA.Shape:
    """A head's attention: one column's one query head, one KV head (the 24-head cache's slice, `kv_heads`)."""
    return PA.Shape(hd=HD, qh=1, kp=1, a_bytes=A_BYTES)


def cs_rows(angles: np.ndarray) -> np.ndarray:
    """The chunk's CS argument: (tokens, 2 * hd) bf16 words of the tokens' [cos rot | sin rot] fp32 rows."""
    c, s = np.cos(angles[:, :ROT]), np.sin(angles[:, :ROT])
    return np.concatenate([c, s], 1).astype(np.float32)


class ChunkAttention:
    """The block's attention of a chunk of ``tokens`` (64-query passes over the chunk's cache): the prep and the
    three heads' attentions, one dispatch. The DiT's joint sequence is one chunk (the video rows then the text's)."""

    def __init__(self, tokens: int = TOKENS) -> None:
        s, s1 = shape(), attn_shape()
        assert tokens % s.pg == 0 and s.pg == PG
        self.tokens = tokens
        self.groups = tokens // s.pg
        self.passes = tokens // PG  # (64 queries a pass)
        self.kv_bytes = self.groups * s.group  # (one head's cache)
        self.prep = PA.PrepOperator(T=tokens, shape=s, layout=layout(), kv_bytes=self.kv_bytes, cs_positions=tokens,
                                    norm=True, eps=EPS)
        self.attns = [PA.AttnOperator(T=tokens, shape=s1, kv_bytes=self.kv_bytes, causal=False, qs_heads=HPC,
                                     qs_head=k, kv_heads=HEADS, kv_head0=k, kv_head_step=HPC, a_heads=HEADS,
                                     a_head0=k, a_head_step=HPC) for k in range(HPC)]
        self.n_a = self.attns[0].n_a
        self.n_qs = self.prep.n_qs
        self.n_kv = self.attns[0].n_kv
        self.n_seg = self.attns[0].n_seg
        runlist = [(self.prep, "G", "CS", "QS", "KV", "NW")] + [(a, "QS", "KV", "A", "SEG") for a in self.attns]
        self.fused = FusedOperator(name=f"moss_attn_chunk{tokens}", runlist=runlist,
                                   input_args=["G", "CS", "NW", "SEG"], output_args=["A"]).compile()
        self.ms: list[tuple[float, float]] = []  # (step, dispatch)
        self.o = np.zeros((tokens, DM), np.float32)

    # ---- one chunk

    def run(self, q3: np.ndarray, q_norm: np.ndarray, angles: np.ndarray, valid: int | None = None, *, timing: int = 0,
            rows: bool = True) -> dict:
        """The chunk's attention: ``q3`` the qkv rows (tokens, 3 * d_model: q | k | v, raw: the prep norms and rotates
        q and k and scales q), ``q_norm`` the heads' norm weight (hd, one for both, or the (2, hd) pair [q | k]: the
        prep's NW object's two halves) and the chunk's ``angles`` (tokens, rot). ``timing``: measured dispatches after
        a warm-up; ``rows``: decode the A panels back to rows (its values; a chain hands the panels straight to the o
        GEMM). Returns the o rows (or the last one's), the A panels and the ms: ``ms`` (the ELF call alone) and
        ``step_ms`` (the hand-off + the call + the read-back)."""
        f = self.fused
        q = np.asarray(q3).reshape(self.tokens, 3 * DM)
        q3 = (np.ascontiguousarray(q) if q.dtype == bfloat16 else
              np.ascontiguousarray(np.asarray(q, np.float32).astype(bfloat16)))
        cs = np.ascontiguousarray(cs_rows(np.asarray(angles, np.float32)))
        nw = np.zeros(self.prep.nw_bytes(HD) // 4, np.float32)
        qg, kg = norm_pair(q_norm)
        nw[:HD] = qg.reshape(-1)
        nw[HD:2 * HD] = kg.reshape(-1)
        valid = self.tokens if valid is None else int(valid)
        assert 0 < valid <= self.tokens, (valid, self.tokens)
        self.ms = []
        a, o = None, None
        for k in range(1 + timing):
            record = bool(timing) and k > 0
            t0 = time.perf_counter()
            f.get_buffer("G")[:] = q3.reshape(-1)
            f.get_buffer("CS").view(np.uint8)[:] = cs.view(np.uint8).reshape(-1)
            f.get_buffer("NW").view(np.uint8)[:] = nw.view(np.uint8)
            f.get_buffer("SEG").view(np.uint8)[:] = self.attns[0].set_seg((valid,))
            f.sync_inputs()
            f.set_params(self.prep.params(0) | self.attns[0].set_params((valid,)))
            t1 = time.perf_counter()
            f()
            t2 = time.perf_counter()
            f.sync_outputs()
            a = np.ascontiguousarray(f.get_buffer("A")[:self.n_a])
            t3 = time.perf_counter()
            if record:
                self.ms.append((t3 - t0, t2 - t1))
            if k == 0 and rows:
                o = np.asarray(bfp16.from_panels(a, self.tokens, DM), np.float32).reshape(self.tokens, DM)
                self.o = o
        return {"o": o if o is not None else self.o, "a": a, "passes": self.passes,
                "ms": float(np.median([m[1] for m in self.ms]) * 1e3) if self.ms else 0.0,
                "step_ms": float(np.median([m[0] for m in self.ms]) * 1e3) if self.ms else 0.0}


def ref(q3: np.ndarray, q_norm: np.ndarray, angles: np.ndarray, tokens: int = TOKENS) -> np.ndarray:
    """The block's attention on the host (`dit_chain`'s arithmetic) of the same qkv rows: the per-head norm, the
    rotate-half, softmax(q k / sqrt(hd)) v, non-causal — the device's reference."""
    from . import dit_chain as C

    q3 = np.asarray(q3, np.float32).reshape(tokens, 3 * DM)
    qg, kg = (adaln.bf(g) for g in norm_pair(q_norm))
    q = C.head_prep(q3[:, :DM], angles, qg)[:, :DM]
    k = C.head_prep(q3[:, DM:2 * DM], angles, kg)[:, :DM]
    return C.attn(q, k, q3[:, 2 * DM:])[:, :DM]
