"""M2a: the DiT block as one library ELF (``models.moss_image.moss_block``): its operators, its program, and (slow) one dispatch
against the eight-segment host-dispatch chain.

The offline part needs no device and no checkpoint; the slow part is the same gate as ``test_moss_real_chain``'s layer 0,
with the block's own ``H5`` compared to the chain's, byte for byte (the same kernels, the same buffers: the chain's host
copies are the block's aliased addresses, and its three host steps the block's ``AddRowsOperator``).
"""
from __future__ import annotations

import numpy as np
import pytest

from models.moss_image import moss_block as MB
from models.moss_image import moss_plan as P


def test_the_block_is_twelve_designs_over_thirteen_items() -> None:
    """The block's operators (one entry per library entry) and its program: 13 items over 12 entries -- norm 2 is
    ``add=True`` (the o's residual add and the norm in one item, its sum H3 the down's residual); the buffer aliases
    are the chain's host copies (A of qkv = C of norm1, G of the prep = C of qkv, A of o = the attention's A panels,
    A of gate_up = C of norm2, A of down = C of gate_up)."""
    blk = MB.Block(build=False)
    assert len(blk.ops) == 12, len(blk.ops)
    rl = blk.runlist()
    assert len(rl) == 13, len(rl)
    assert sum(1 for op, *_ in rl if op is blk.group["add"][0]) == 2, "the bias and the down's residual adds"
    assert blk.group["norm2"][0].add, "norm 2 carries the o's residual add"
    names = [n for _, *ns in rl for n in ns]
    for x in ("H2", "A", "H4", "GU", "Q3", "H3", "H5"):
        assert x in names, x
    # (the add's inputs / norm's outputs share the buffers the chain copied into)
    assert ("H2", "H2") == (rl[2][-1], rl[3][1])
    assert ("Q3", "Q3") == (rl[3][-1], rl[4][1])
    assert ("A", "A") == (rl[7][3], rl[8][1])
    assert ("H4", "H4") == (rl[9][-1], rl[10][1])  # (norm 2's panels -> gate_up's A)
    assert ("H3", "H3") == (rl[9][-2], rl[12][2])  # (norm 2's sum -> the down's residual add)
    assert ("GU", "GU") == (rl[10][-1], rl[11][1])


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


def test_a_forced_token_chunk() -> None:
    """A forced token chunk (`Block(chunk=)`, `moss_chain.CHUNK_PLANS`): the GEMMs' M is whole chunks of it, m the
    largest whose A strip stays in the memtile, and every core's L1 layout is pinned; the default 256-row chunk (the
    shipped path) is unchanged."""
    assert MB.rows_padded(1088, 384) == 1152 and MB.rows_padded(4160, 448) == 4480
    assert MB.rows_padded(4160, 512) == 4608
    for chunk, tokens, rows, m, mc in ((384, 1088, 1152, 96, 3), (448, 4160, 4480, 112, 10)):
        blk = MB.Block(tokens, build=False, chunk=chunk)
        assert (blk.rows, blk.gemm_chunk, blk.tokens) == (rows, chunk, tokens)
        for name in ("patch_embed", "qkv", "o", "gate_up", "down"):
            op = blk.group[name][0]
            assert (op.geo.m, op.geo.mc, op.geo.n) == (m, mc, 64), (name, op.geo.m, op.geo.mc, op.geo.n)
            assert op.flow.a_res or name == "down", name  # (down's 8192-K strip never fits the 448 KB cap)
            assert op._l1_bytes(op.geo, op.plan) <= 62 * 1024
            assert op._l1_layout() is not None, name  # (every core's streams in their own bank regions)
    # (512 rows: 9 reads, but qkv / o halve the pass width to keep their strips resident: the chunk-count floor)
    blk = MB.Block(4160, build=False, chunk=512)
    assert (blk.rows, blk.group["qkv"][0].geo.m, blk.group["qkv"][0].geo.mc, blk.group["qkv"][0].geo.n) == (4608, 128, 9, 32)
    assert blk.group["qkv"][0].flow.a_res and blk.group["o"][0].flow.a_res
    # (the default: the divisibility-chosen m 64, 5 reads at 1088)
    base = MB.Block(1088, build=False)
    assert base.gemm_chunk == 256 and base.rows == 1280 and base.group["qkv"][0].geo.mc == 5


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
