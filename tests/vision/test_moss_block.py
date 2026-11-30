"""M2a: the DiT block as one library ELF (``vision.moss_block``): its operators, its program, and (slow) one dispatch
against the eight-segment host-dispatch chain.

The offline part needs no device and no checkpoint; the slow part is the same gate as ``test_moss_real_chain``'s layer 0,
with the block's own ``H5`` compared to the chain's, byte for byte (the same kernels, the same buffers: the chain's host
copies are the block's aliased addresses, and its three host steps the block's ``AddRowsOperator``).
"""
from __future__ import annotations

import numpy as np
import pytest

from artlite.vision import moss_block as MB
from artlite.vision import moss_plan as P


def test_the_block_is_twelve_designs_over_fourteen_items() -> None:
    """The block's operators (one entry per library entry) and its program: 14 items over 12 entries; the buffer
    aliases are the chain's host copies (A of qkv = C of norm1, G of the prep = C of qkv, A of o = the attention's A,
    A of gate_up = C of norm2, A of down = C of gate_up)."""
    blk = MB.Block(build=False)
    assert len(blk.ops) == 12, len(blk.ops)
    rl = blk.runlist()
    assert len(rl) == 14, len(rl)
    assert sum(1 for op, *_ in rl if op is blk.group["add"][0]) == 3
    names = [n for _, *ns in rl for n in ns]
    for x in ("H2", "A", "H4", "GU", "Q3", "H3", "H5"):
        assert x in names, x
    # (the add's inputs / norm's outputs share the buffers the chain copied into)
    assert ("H2", "H2") == (rl[2][-1], rl[3][1])
    assert ("Q3", "Q3") == (rl[3][-1], rl[4][1])
    assert ("A", "A") == (rl[7][3], rl[8][1])
    assert ("H4", "H4") == (rl[10][-1], rl[11][1])
    assert ("GU", "GU") == (rl[11][-1], rl[12][1])


def test_the_block_buffers_hold_the_chain_s_layout() -> None:
    """The block's argument sizes are `moss_chain.fused`'s (so a buffer is never smaller than what an entry reads)."""
    blk = MB.Block(build=False)
    # (the norm's panel output and the GEMM's A are one size, as are gate_up's C and down's A)
    assert blk.group["norm1"][0].get_arg_spec()[3].nbytes == blk.group["qkv"][0].get_arg_spec()[0].nbytes
    assert blk.group["gate_up"][0].get_arg_spec()[2].nbytes == blk.group["down"][0].get_arg_spec()[0].nbytes
    assert blk.group["attention"][1].get_arg_spec()[2].nbytes == blk.group["o"][0].get_arg_spec()[0].nbytes


def test_the_gemms_token_rows_are_whole_chunks() -> None:
    """The GEMMs run `rows_padded` token rows (whole 256-row chunks: 1088 -> 1280, 5 weight reads); the sequence's
    operators stay at its T (the attention's ceiling), and `pad=False` is the divisibility-chosen baseline."""
    assert MB.rows_padded(1088) == 1280 and MB.rows_padded(4160) == 4352
    blk = MB.Block(1088, build=False)
    assert blk.rows == 1280 and blk.tokens == 1088
    for name in ("patch_embed", "qkv", "o", "gate_up", "down"):
        op = blk.group[name][0]
        assert (op.geo.m, op.geo.mc) == (64, 5), (name, op.geo.m, op.geo.mc)
    # (the GEMMs' A / C are the padded rows; the norms' output and the attention's T are the sequence's)
    assert blk.group["qkv"][0].get_arg_spec()[0].nbytes == 1280 * P.D_MODEL * 9 // 8
    assert blk.group["norm1"][0].get_arg_spec()[3].nbytes == 1088 * P.D_MODEL * 9 // 8
    assert blk.group["attention"][1].get_arg_spec()[2].nbytes == 1088 * P.D_MODEL * 9 // 8
    base = MB.Block(1088, build=False, pad=False)
    assert base.rows == 1088 and base.group["qkv"][0].geo.mc == 17


@pytest.mark.slow
def test_the_block_one_dispatch_equals_the_chain() -> None:
    """The block's one dispatch against the chain's eight on the checkpoint's layer 0 (the gate is the block's own
    output against the vendored torch block, cos >= 0.999, and every buffer equal to the chain's)."""
    from . import test_moss_real_chain as T

    path = T._checkpoint()
    blk = MB.Block.from_checkpoint(path, 0)
    x = blk.x
    res = blk.run(x, timing=2)
    ch = MB.MC.Chain.from_checkpoint(path, 0, attention="chunk")
    dev = ch.run(x=x, timing=2)
    h1 = np.asarray(res["H1b"], np.float32).reshape(T.T, P.D_MODEL)
    h5 = np.asarray(res["H5"], np.float32).reshape(T.T, P.D_MODEL)
    ref = T._Reference(T._state(path), MB.MC.real_weights(path, 0, timestep=0.5)["mod"])
    T._report("block(out)", h5, ref.block_out(h1))
    assert np.array_equal(np.asarray(dev["H1"], np.float32).ravel(), h1.ravel())  # (the chain's own H1: the biased C)
    for mine, theirs in (("H1b", "H1"), ("H3", "H3"), ("H5", "H5")):
        assert np.array_equal(np.asarray(res[mine]).astype(np.float32).ravel(),
                              np.asarray(dev[theirs]).astype(np.float32).ravel()), mine
    t_chain = sum(dev["ms"][n]["step"] for n in ch.SEGMENTS)
    print(f"\n  one dispatch {res['ms']:.3f} ms, the chain {t_chain:.3f} ms "
          f"({100 * (1 - res['ms'] / t_chain):+.1f}%)")
    assert res["ms"] < t_chain, (res["ms"], t_chain)
