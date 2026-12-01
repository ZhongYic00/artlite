"""a3-3: the block's attention in the prefill form (`moss_attn_chunk`: the chunk's 512 tokens as 64-query passes of the
prefill overlay's attention cores, one dispatch), its gate against the host's arithmetic, and the block's numbers
against the decode form in the same session.

The decode form (`test_moss_c`'s a3-1/a3-2) runs the block's attention as 128 passes of 4 rows of the decode design,
each pass reading the chunk's cache: 149-536 ms a block at the clock states measured, 92-96% of it. The chunk form
reads each head's cache once a pass and has 8 passes a design (3 designs, a column's head each) plus the prep's cache
build, all of 4 designs in one dispatch: an order of magnitude fewer bytes (28 MB a chunk against ~450 MB).

Gates: the attention's o against `dit_chain`'s non-causal attention of the *same* qkv rows — rel-L2 <= 2e-2, cos >=
0.999; the block's output (the chain of seven segments with the chunk attention) against the host chain, cos >= 0.999.
The ms: the attention's step (hand-off + dispatch + read-back) and the block's, the decode form's first then the chunk
form's in one session (the clock's 2-4x swings between sessions make the same-session pair the only comparable one).
"""

from __future__ import annotations

import gc
import time

import numpy as np
import pytest
import torch
from ml_dtypes import bfloat16

from artlite.vision import adaln
from models.moss_image import moss_attn as MA
from models.moss_image import moss_attn_chunk as CA
from models.moss_image import moss_chain as MC
from models.moss_image import moss_plan as P

from ..numerics import rel_native

pytestmark = pytest.mark.slow

T = MC.TOKENS
LAYERS = 42  # (MOSS-Image's DiT depth, a3-3's projection)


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


def _synthetic(seed: int = 11) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The chunk's qkv rows (bf16, the qkv GEMM's C), the heads' norm weight and the tokens' angles."""
    rng = np.random.default_rng(seed)
    angles = adaln.rope_angles(2, 240, 32)
    qkn = (1 + rng.normal(0, 0.1, CA.HD)).astype(np.float32)
    q3 = np.asarray(np.asarray(rng.normal(0, 0.5, (T, 3 * CA.DM)), np.float32), bfloat16).astype(np.float32)
    return q3, qkn, angles


def test_the_attention_s_two_forms() -> None:
    """The chunk form against `dit_chain` of the same qkv rows, then the two forms' ms in one session (the decode form's
    step first: the cache's build and 128 passes; the chunk's: one dispatch of the prep and three attentions)."""
    q3, qkn, angles = _synthetic()
    want = CA.ref(q3, qkn, angles)

    chunk = CA.ChunkAttention(T)
    r = chunk.run(q3, qkn, angles)
    rel = _report("chunk", r["o"], want)

    dec = MA.BlockAttention(T)
    dec.cache(q3[:, CA.DM:2 * CA.DM], q3[:, 2 * CA.DM:], qkn, angles)
    rd = dec.run(q3, qkn, angles)
    _report("decode", rd["o"], want)
    print(f"  (the chunk's o is within {rel:.3e} of the host's attention of the same rows)")

    steps_c, steps_d, disp_c = [], [], []
    for _ in range(5):
        rc = chunk.run(q3, qkn, angles, timing=1)
        steps_c.append(rc["step_ms"])
        disp_c.append(rc["ms"])
        t = time.perf_counter()
        dec.cache(q3[:, CA.DM:2 * CA.DM], q3[:, 2 * CA.DM:], qkn, angles)
        dec.run(q3, qkn, angles)
        steps_d.append((time.perf_counter() - t) * 1e3)
    print("\nthe attention's ms (median of five; step: hand-off + dispatches + read-back)")
    print(f"  decode form: step {np.median(steps_d):8.1f} ms (the cache's build + {rd['passes']} passes)")
    print(f"  chunk form : step {np.median(steps_c):8.1f} ms of which the one dispatch {np.median(disp_c):.3f} ms")
    print(f"  the attention is {np.median(steps_d) / np.median(steps_c):.0f}x the chunk form's")
    assert np.median(steps_c) < np.median(steps_d)


def test_the_block_with_the_chunk_attention() -> None:
    """a3-1's block with the chunk attention: every segment against `dit_chain` on its own input, the block's output
    against the whole host chain, then the segments' ms — the decode form's block and the chunk's in one session."""
    from .test_moss_c import _host_chain

    chain = MC.Chain(attention="chunk")
    dev = chain.run()
    w, side = chain.model["w"], chain.side
    g = lambda row: np.asarray(side[row, :P.D_MODEL], np.float32)
    rows = lambda buf, cols: np.asarray(dev[buf], np.float32).reshape(T, cols)
    h1 = rows("H1", P.D_MODEL)
    h2 = MC.values(dev["H2"], P.D_MODEL)
    q3 = rows("Q3", 3 * P.D_MODEL)
    q3b = MC.values(dev["Q3b"], P.D_MODEL)
    h3 = rows("H3", P.D_MODEL)
    h4 = MC.values(dev["H4"], P.D_MODEL)
    gu = MC.values(dev["GU"], P.F_MODEL)
    h5 = rows("H5", P.D_MODEL)

    print("\nthe block's segments with the chunk attention (rel-L2 / cos against dit_chain on the segment's own input)")
    from models.moss_image import dit_chain as C
    x = np.zeros((T, MC.KC), np.float32)
    x[:, :128] = chain.model["x128"]
    _report("patch_embed", h1, C.linear(np.pad(w["patch_embed"], [(0, 0), (0, MC.KC - P.PATCH_EMBED.K)]), x))
    _report("norm1", h2, C.norm(h1, g(1), g(0)))
    _report("qkv", q3, C.linear(w["qkv"], h2))
    _report("attention", chain.o_rows, chain.attention(np.asarray(q3, np.float32)))
    _report("o", h3, adaln.gate_res(g(2), C.linear(w["o"], q3b), h1))
    _report("norm2", h4, C.norm(h3, g(4), g(3)))
    gu_ref = C.linear(w["gate_up"], h4)
    gate, up = MC.deinterleave(gu_ref, P.F_MODEL)
    _report("gate_up", gu, adaln.bf(C.situ(gate, up)))
    _report("down", h5, adaln.gate_res(g(5), C.linear(w["down"], gu), h3))

    ref = _host_chain(chain)
    _report("block(out)", h5, ref["out"])
    cos_out = _cos(h5, ref["out"])
    print(f"  cos {cos_out:.6f}")

    timed = chain.run(timing=5)
    ms = timed["ms"]
    total = sum(ms[n]["step"] for n in chain.SEGMENTS)
    attn = ms["attention"]["step"]
    print("\nthe block's ms (median of five passes; the dispatch: the ELF call)")
    for name in chain.SEGMENTS:
        print(f"  {name:12s} dispatch {ms[name]['dispatch']:8.3f} ms  step {ms[name]['step']:8.3f} ms")
    print(f"  {'total':12s} step {total:.3f} ms (8 dispatches + the attention); the attention {attn:.3f} ms"
          f" ({100 * attn / total:.0f}% of it)")
    print(f"  a3-3 at this block ({LAYERS} blocks): {LAYERS * total / 1e3:.3f} s per forward (attention"
          f" {LAYERS * attn / 1e3:.3f} s of it)")

    # the decode form's block, the same session (the chunk's chain first: its contexts released for the second's)
    del chain
    gc.collect()
    dec = MC.Chain(attention="decode")
    dec.run()
    dt = dec.run(timing=5)["ms"]
    dtotal = sum(dt[n]["step"] for n in dec.SEGMENTS)
    dattn = dt["attention"]["step"]
    print("\nA/B in one session (the decode form's block first, then the chunk form's)")
    print(f"  decode: block step {dtotal:8.1f} ms, the attention {dattn:8.1f} ms ({100 * dattn / dtotal:.0f}%)")
    print(f"  chunk : block step {total:8.3f} ms, the attention {attn:8.3f} ms ({100 * attn / total:.0f}%)")
    print(f"  the block {dtotal / total:.1f}x faster; a3-3 {LAYERS * dtotal / 1e3:.2f} s -> {LAYERS * total / 1e3:.2f} s"
          f" per forward")
    assert cos_out >= 0.999
    assert total < dtotal
