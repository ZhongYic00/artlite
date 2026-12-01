"""C: the DiT block's seven segments on the NPU, each one dispatch, chained host-side, with the block's own attention
(the real MHA-24 decode design between qkv and o).

The chain is `moss_driver.chain`'s / `moss_chain`'s: patch_embed -> norm1 (+ shift) -> qkv -> attention (the MHA-24
decode design driven past the chunk's cache, `moss_attn`) -> o (+ gate, + res) -> norm2 (+ shift) -> gate_up (+ SiTU) ->
down (+ gate, + res). Each segment is checked against `dit_chain`'s arithmetic on the chain's *own* input to that
segment (the device's previous C), so the table is the segment's own error, not the chain's; the attention's row is the
device's o against `dit_chain`'s non-causal attention of the device's qkv rows. Then the block's output (the down plus
its residual) against the whole host chain from the same latents — a3-1's block with the attention the device's. Gates:
every segment rel-L2 <= 2e-2, the block output's cos >= 0.999 (the DiT's bf16 chain). The timings are the per-segment
dispatch (the ELF call alone) and the step (hand-off + dispatch + read-back), and the attention's step (the cache's
build + its 128 passes), median of five passes.

a3-2 chains two blocks: the second's input is the first's output plus the step's position / time embedding (a synthetic
3072-row embedding, the DiT's `x + emb`), and its cos / ms are the same measurement one block deeper. a3-3 (42 blocks)
is the projection of that block's ms (printed, no device work).

Synthetic weights (no MOSS-Image checkpoint here): `moss_chain.weights`, packed as the model's 232 MB image.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
import torch

from artlite.vision import adaln
from models.moss_image import dit_chain as C
from models.moss_image import moss_chain as MC
from models.moss_image import moss_plan as P

from ..numerics import rel_native

pytestmark = pytest.mark.slow

T = MC.TOKENS
LAYERS = 42  # (MOSS-Image's DiT depth, a3-3's projection)


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    a, b = (np.asarray(x, np.float64).ravel() for x in (a, b))
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def _rel(a: np.ndarray, b: np.ndarray) -> float:
    return rel_native(torch.from_numpy(np.ascontiguousarray(a, np.float32)),
                      torch.from_numpy(np.ascontiguousarray(b, np.float32)))


def _report(name: str, got: np.ndarray, ref: np.ndarray, *, gate: float = 2e-2) -> float:
    rel, cos = _rel(got, ref), _cos(got, ref)
    print(f"  {name:12s} rel-L2 {rel:.3e}  cos {cos:.6f}")
    assert rel <= gate, (name, rel)
    assert cos >= 0.999, (name, cos)
    return rel


def _host_block(chain: MC.Chain, h1: np.ndarray, g: Callable[[int], np.ndarray]) -> dict[str, np.ndarray]:
    """a3-2 / a3-1's host chain on a residual stream ``h1``: `dit_chain`'s arithmetic segment by segment, the attention
    the host's (the operator's own reference: the per-head norm of the 128, the DiT's rotate-half, softmax over bfp16
    operands)."""
    w = chain.model["w"]
    y1 = C.norm(h1, g(1), g(0))
    qkv = C.linear(w["qkv"], y1)
    q3b = chain.attention(np.asarray(qkv, np.float32))
    h3 = adaln.gate_res(g(2), C.linear(w["o"], q3b), h1)
    y2 = C.norm(h3, g(4), g(3))
    gu = C.linear(w["gate_up"], y2)
    gate, up = MC.deinterleave(gu, P.F_MODEL)
    h = adaln.bf(C.situ(gate, up))
    out = adaln.gate_res(g(5), C.linear(w["down"], h), h3)
    return {"H1": h1, "norm1": y1, "qkv": qkv, "Q3b": q3b, "o": h3, "norm2": y2, "gate_up": h, "out": out}


def _latents(chain: MC.Chain, x: np.ndarray | None = None) -> np.ndarray:
    """The patch embed's A as the host chain reads it: the latents' 128 channels in the kc chunk's front, zero after."""
    out = np.zeros((T, MC.KC), np.float32)
    out[:, :128] = chain.model["x128"] if x is None else x
    return out


def _host_chain(chain: MC.Chain, x: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """The whole host chain from the latents: the patch embed, then `_host_block`."""
    w = chain.model["w"]
    h1 = C.linear(np.pad(w["patch_embed"], [(0, 0), (0, MC.KC - P.PATCH_EMBED.K)]), _latents(chain, x))
    return _host_block(chain, h1, lambda row: np.asarray(chain.side[row, :P.D_MODEL], np.float32))


def test_the_block_s_segments_and_attn() -> None:
    """Dispatch the block (the device attention included), check each against `dit_chain` on the device's own input,
    then the block's output against the host chain; time every segment."""
    chain = MC.Chain()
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

    print("\nC: the segments (one dispatch each; rel-L2 / cos against dit_chain on the segment's own input)")
    rels = {}
    rels["patch_embed"] = _report("patch_embed", h1, C.linear(np.pad(w["patch_embed"], [(0, 0), (0, MC.KC
                                                                                           - P.PATCH_EMBED.K)]),
                                                             _latents(chain)))
    rels["norm1"] = _report("norm1", h2, C.norm(h1, g(1), g(0)))
    rels["qkv"] = _report("qkv", q3, C.linear(w["qkv"], h2))
    rels["attention"] = _report("attention", chain.o_rows, chain.attention(np.asarray(q3, np.float32)))
    rels["o"] = _report("o", h3, adaln.gate_res(g(2), C.linear(w["o"], q3b), h1))
    rels["norm2"] = _report("norm2", h4, C.norm(h3, g(4), g(3)))
    gu_ref = C.linear(w["gate_up"], h4)
    gate, up = MC.deinterleave(gu_ref, P.F_MODEL)
    rels["gate_up"] = _report("gate_up", gu, adaln.bf(C.situ(gate, up)))
    rels["down"] = _report("down", h5, adaln.gate_res(g(5), C.linear(w["down"], gu), h3))

    print("\nC: the block's output (the down plus its residual, the whole host chain from the same latents)")
    ref = _host_chain(chain)
    rels["block"] = _report("block(out)", h5, ref["out"])
    cos_out = _cos(h5, ref["out"])
    assert cos_out >= 0.999, cos_out

    timed = chain.run(timing=5)
    ms = timed["ms"]
    total_step = sum(ms[n]["step"] for n in chain.SEGMENTS)
    total_dispatch = sum(ms[n]["dispatch"] for n in chain.SEGMENTS)
    print("\nC: the segments' ms (median of five passes; dispatch: the ELF call, step: + hand-off + read-back)")
    for name in chain.SEGMENTS:
        print(f"  {name:12s} dispatch {ms[name]['dispatch']:.3f} ms  step {ms[name]['step']:.3f} ms")
    print(f"  {'total':12s} dispatch {total_dispatch:.3f} ms  step {total_step:.3f} ms"
          f"  (8 dispatches; the attention's step is its 128 passes)")
    attn = ms["attention"]["step"]
    print(f"\nC: a3-3's projection at this block ({LAYERS} blocks, attention {attn:.1f} ms of {total_step:.1f} ms):"
          f" {LAYERS} * {total_step:.1f} = {LAYERS * total_step / 1e3:.3f} s per forward"
          f" (attention {LAYERS * attn / 1e3:.3f} s of it)")


def test_two_blocks_chained() -> None:
    """a3-2: the second block on the first's output plus the step's position / time embedding, against the host chain
    run twice; the cos / ms of the deeper pass."""
    chain = MC.Chain()
    rng = np.random.default_rng(23)
    emb = adaln.bf(rng.normal(0, 0.5, (T, P.D_MODEL)))  # (the step's position / time embedding, synthetic)
    g = lambda row: np.asarray(chain.side[row, :P.D_MODEL], np.float32)

    first = chain.run()
    stream = np.asarray(first["H5"], np.float32).reshape(T, P.D_MODEL) + emb
    second = chain.run(stream=stream, timing=5)

    ref1 = _host_chain(chain)
    ref2 = _host_block(chain, adaln.bf(ref1["out"] + emb), g)
    print("\nC: a3-2 (two blocks: the second's input = the first's output + the step's embedding)")
    _report("block1", np.asarray(first["H5"], np.float32).reshape(T, P.D_MODEL), ref1["out"])
    _report("block2", np.asarray(second["H5"], np.float32).reshape(T, P.D_MODEL), ref2["out"])

    ms = second["ms"]
    one = sum(ms[n]["step"] for n in chain.SEGMENTS if n in ms)
    attn = ms["attention"]["step"]
    print(f"  the second block's step: {one:.3f} ms over {len(ms)} dispatches (the patch embed is skipped: the stream;"
          f" the attention {attn:.1f} ms of it)")
    print(f"  a3-3 ({LAYERS} blocks) at this block: {LAYERS * one / 1e3:.3f} s per forward")
