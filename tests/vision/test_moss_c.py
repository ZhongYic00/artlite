"""C: the DiT block's seven segments on the NPU, each one dispatch, chained host-side (the attention an input).

The chain is `moss_driver.chain`'s / `moss_chain`'s: patch_embed -> norm1 (+ shift) -> qkv -> [attention] -> o (+ gate,
+ res) -> norm2 (+ shift) -> gate_up (+ SiTU) -> down (+ gate, + res). Each segment is checked against `dit_chain`'s
arithmetic on the chain's *own* input to that segment (the device's previous C), so the table is the segment's own
error, not the chain's; then the block's output (the down plus its residual) against the whole host chain from the
same latents — a3-1's block, the attention the input port. Gates: every segment rel-L2 <= 2e-2, the block output's
cos >= 0.999 (the DiT's bf16 chain). The timings are the per-segment dispatch (the ELF call alone) and the step
(hand-off + dispatch + read-back), median of five passes; the chain's host attention is outside them.

Synthetic weights (no MOSS-Image checkpoint here): `moss_chain.weights`, packed as the model's 232 MB image.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from artlite.vision import adaln
from artlite.vision import dit_chain as C
from artlite.vision import moss_chain as MC
from artlite.vision import moss_plan as P

from ..numerics import rel_native

pytestmark = pytest.mark.slow

T = MC.TOKENS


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


def _reference(chain: MC.Chain) -> dict[str, np.ndarray]:
    """a3-1's host chain at the device's shapes: the same weights, the same side buffer's fold, `dit_chain`'s
    arithmetic segment by segment; the attention the input port's C."""
    w, side = chain.model["w"], chain.side
    g = lambda row: np.asarray(side[row, :P.D_MODEL], np.float32)
    x = np.zeros((T, MC.KC), np.float32)
    x[:, :128] = chain.model["x128"]
    h1 = C.linear(np.pad(w["patch_embed"], [(0, 0), (0, MC.KC - P.PATCH_EMBED.K)]), x)
    y1 = C.norm(h1, g(1), g(0))
    qkv = C.linear(w["qkv"], y1)
    q3b = MC.values(chain.q3b, P.D_MODEL)
    h3 = adaln.gate_res(g(2), C.linear(w["o"], q3b), h1)
    y2 = C.norm(h3, g(4), g(3))
    gu = C.linear(w["gate_up"], y2)
    gate, up = MC.deinterleave(gu, P.F_MODEL)
    h = adaln.bf(C.situ(gate, up))
    out = adaln.gate_res(g(5), C.linear(w["down"], h), h3)
    return {"patch_embed": h1, "norm1": y1, "qkv": qkv, "o": h3, "norm2": y2, "gate_up": h, "out": out}


def test_the_block_s_seven_segments() -> None:
    """Dispatch the seven segments, check each against `dit_chain` on the device's own input, then the block's output
    against the host chain; time every segment."""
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

    ref = _reference(chain)
    print("\nC: the seven segments (one dispatch each; rel-L2 / cos against dit_chain on the segment's own input)")
    rels = {}
    rels["patch_embed"] = _report("patch_embed", h1, ref["patch_embed"])
    rels["norm1"] = _report("norm1", h2, C.norm(h1, g(1), g(0)))
    rels["qkv"] = _report("qkv", q3, C.linear(w["qkv"], h2))
    rels["o"] = _report("o", h3, adaln.gate_res(g(2), C.linear(w["o"], q3b), h1))
    rels["norm2"] = _report("norm2", h4, C.norm(h3, g(4), g(3)))
    gu_ref = C.linear(w["gate_up"], h4)
    gate, up = MC.deinterleave(gu_ref, P.F_MODEL)
    rels["gate_up"] = _report("gate_up", gu, adaln.bf(C.situ(gate, up)))
    rels["down"] = _report("down", h5, adaln.gate_res(g(5), C.linear(w["down"], gu), h3))

    print("\nC: the block's output (the down plus its residual, the whole host chain from the same latents)")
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
          f"  (7 dispatches; the attention an input: the host's own time is outside)")
