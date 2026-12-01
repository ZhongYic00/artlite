"""a3-4: the DiT block's attention of a 1024 x 1024 frame's joint chunk (4096 video rows + 64 text rows) on the prefill
overlay's attention (`moss_attn_chunk`): a chunk of 4160 rows, past an attention design's 4096 (64-query passes), as
two parts (2048 + 2112), the prep in chunks of at most 2048 (its G fill's chained BDs take a shim tile's 16) — 2048,
2048 and the text's 64 — one `Library` ELF, a dispatch a piece (a prep chunk, a part's three attentions).

Gates: the o against `dit_chain`'s non-causal attention of the same qkv rows (rel-L2 <= 2e-2, cos >= 0.999), and the
single-chunk 4096-row form's for the block's time at 1024 x 1024's key count (the text's 64 rows alone past it).
"""

from __future__ import annotations

import time

import numpy as np
import pytest
import torch
from ml_dtypes import bfloat16

from artlite.operators import bfp16
from artlite.operators.fused import Library
from models.moss_image import moss_attn as MA
from models.moss_image import moss_attn_chunk as CA
from models.moss_image import moss_stream as ST

from ..numerics import rel_native

pytestmark = pytest.mark.slow

T, VIDEO, TEXT = 4160, 4096, 64  # (1024 x 1024: (1024 / 16) ** 2 video rows, the text's padded to 64)
PARTS = CA.parts(T, VIDEO)  # (the chunk's parts: 2048, 2048, the text's 64 -- the prep's ceiling)


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    a, b = (np.asarray(x, np.float64).ravel() for x in (a, b))
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def _report(name: str, got: np.ndarray, ref: np.ndarray, *, gate: float = 2e-2, cos_gate: float = 0.999) -> float:
    rel = rel_native(torch.from_numpy(np.ascontiguousarray(got, np.float32)),
                     torch.from_numpy(np.ascontiguousarray(ref, np.float32)))
    cos = _cos(got, ref)
    print(f"  {name:12s} rel-L2 {rel:.3e}  cos {cos:.6f}")
    assert rel <= gate, (name, rel)
    assert cos >= cos_gate, (name, cos)
    return rel


def _synthetic(seed: int = 11, tokens: int = T, video: int = VIDEO, text: int = TEXT) -> tuple[np.ndarray, np.ndarray]:
    """The chunk's qkv rows (bf16, the qkv GEMM's C), the heads' [q | k] norm weights and the rows' angles."""
    rng = np.random.default_rng(seed)
    angles = ST.joint_angles(64, 64, text, tokens)
    assert len(angles) == tokens
    qkn = np.stack([(1 + rng.normal(0, 0.1, CA.HD)), (1 + rng.normal(0, 0.1, CA.HD))]).astype(np.float32)
    q3 = np.asarray(np.asarray(rng.normal(0, 0.5, (tokens, 3 * CA.DM)), np.float32), bfloat16).astype(np.float32)
    return q3, qkn, angles


class Chunk:
    """The chunk's attention through a ``Library`` (one ELF, a piece a prep chunk or a part's three attentions)."""

    def __init__(self, tokens: int = T, parts: tuple[int, ...] = PARTS) -> None:
        import artlite

        self.tokens = tokens
        self.ca = CA.ChunkAttention(tokens, parts=parts)
        self.lib = Library(f"moss_attn_1024_{tokens}", self.ca.ops)
        t0 = time.perf_counter()
        self.lib.compile()
        self.compile_s = time.perf_counter() - t0
        self.lib.load()
        dev = self.lib.device
        self.b = {n: artlite.empty((max(nb // 2, 1),), dtype=bfloat16, device=dev)
                  for n, nb in self.ca.sizes().items()}
        self.items = self.lib.items(self.ca.items(), self.b)
        self.ms: list[float] = []

    def _write(self, name: str, data: np.ndarray, *, raw: bool = False) -> None:
        a = np.ascontiguousarray(data)
        if not raw and a.dtype not in (np.uint8, bfloat16):
            a = a.astype(bfloat16)
        a = a.view(np.uint8)
        self.b[name]._raw.map()[:a.size] = a.reshape(-1)
        self.b[name]._raw.sync_to_device()

    def _read(self, name: str) -> np.ndarray:
        self.b[name]._raw.sync_from_device()
        return self.b[name]._raw.map().view(bfloat16)[:self.b[name].numel()].copy()

    def run(self, q3: np.ndarray, q_norm: np.ndarray, angles: np.ndarray, valid: int | None = None, *,
            timing: int = 0) -> dict:
        """The chunk's attention, dispatching the library's pieces (``parts``' prep chunks, then their attentions)."""
        valid = self.tokens if valid is None else int(valid)
        q = np.asarray(q3, np.float32).reshape(self.tokens, 3 * CA.DM)
        q3b = np.ascontiguousarray(q.astype(bfloat16))
        self._write("G", q3b)
        self._write("CS", CA.cs_rows(np.asarray(angles, np.float32)), raw=True)
        nw = np.zeros(self.ca.prep.nw_bytes(CA.HD) // 4, np.float32)
        qg, kg = MA.norm_pair(q_norm)
        nw[:CA.HD] = qg.reshape(-1)
        nw[CA.HD:2 * CA.HD] = kg.reshape(-1)
        self._write("NW", nw, raw=True)
        self._write("SEG", self.ca.seg(valid), raw=True)
        self.lib.set_params(self.ca.params(valid))
        bufs = [b._raw for b in self.b.values()]
        self.ms = []
        for k in range(1 + timing):
            t0 = time.perf_counter()
            dispatches = self.lib.run(self.items, splits=self.ca.splits, bufs=bufs)
            if k:
                self.ms.append((time.perf_counter() - t0, dispatches))
        a = np.ascontiguousarray(self._read("A")[:self.ca.n_a])
        o = np.asarray(bfp16.from_panels(a, self.tokens, CA.DM), np.float32).reshape(self.tokens, CA.DM)
        out = {"o": o, "a": a, "dispatches": self.ca.splits[-1] if self.ca.splits else 0}
        if self.ms:
            out["ms"] = float(np.median([m[0] for m in self.ms]) * 1e3)
            out["dispatches"] = int(self.ms[0][1])
        return out


def test_a_small_two_part_chunk_matches_the_host() -> None:
    """The mechanism at 128 rows (two parts of 64): the slab offsets, the two preps' cache groups and the attentions'
    keys before the 1024 x 1024 sizes."""
    tokens, parts = 128, (64, 64)
    q3, qkn, angles = _synthetic(tokens=tokens, video=64, text=64)
    want = CA.ref(q3, qkn, angles, tokens)
    ch = Chunk(tokens, parts)
    r = ch.run(q3, qkn, angles, timing=1)
    _report("128 two", r["o"], want)
    print(f"  {r['dispatches']} dispatches; {r['ms']:.3f} ms")


def test_the_two_part_chunk_matches_the_host() -> None:
    """The 4160-row chunk (the parts ``parts(4160, 4096)``) against `dit_chain` of the same qkv rows; its ms, and single
    chunk 4096's and 1088's (512 x 512) in the same session for the key count's price."""
    q3, qkn, angles = _synthetic()
    want = CA.ref(q3, qkn, angles, T)

    two = Chunk(T, PARTS)
    r2 = two.run(q3, qkn, angles, timing=3)
    _report("two-part", r2["o"], want)
    print(f"  compiled {two.compile_s:.1f}s; {r2['dispatches']} dispatches; {r2['ms']:.3f} ms a chunk")

    one = Chunk(4096, CA.parts(4096, 4096))
    q4, kn4, ang4 = _synthetic(tokens=4096, text=0)
    want4 = CA.ref(q4, kn4, ang4, 4096)
    r1 = one.run(q4, kn4, ang4, timing=3)
    _report("4096", r1["o"], want4)
    print(f"  compiled {one.compile_s:.1f}s; {r1['dispatches']} dispatches; {r1['ms']:.3f} ms a chunk")

    small = Chunk(1088, (1088,))
    q5, kn5, ang5 = _synthetic(tokens=1088, video=1024, text=64)
    want5 = CA.ref(q5, kn5, ang5, 1088)
    r5 = small.run(q5, kn5, ang5, timing=3)
    _report("1088", r5["o"], want5)
    print(f"  compiled {small.compile_s:.1f}s; {r5['dispatches']} dispatches; {r5['ms']:.3f} ms a chunk")
    print(f"  (the block's attention at 1024 x 1024: the parts {CA.parts(T, VIDEO)}; a prep a part)")
