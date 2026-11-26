"""`artlite.vision.moss_proto`: the a3 prototype's segments and their byte accounting (host only)."""
from __future__ import annotations

from artlite.vision import dit_chain as C
from artlite.vision import moss_plan as P
from artlite.vision import moss_proto as M


def test_the_prototype_s_segments_and_bytes() -> None:
    """The five segments' A / B / out bytes at 512 queries and 512 keys: the weights are `moss_plan`'s, the A the
    tokens' padded rows, the KV a key's 24 heads of 128 (K and V) shared by the columns."""
    segs = M.plan(512, 512)
    assert [s.name for s in segs] == ["patch_embed", "norm1", "qkv", "qk_rope", "attention"]
    assert segs[0].b_bytes == P.PATCH_EMBED.weight_bytes == 6_291_456
    assert segs[2].b_bytes == P.QKV.weight_bytes == 56_623_104
    assert segs[0].a_bytes == 512 * 1024 * 2 and segs[1].a_bytes == M.tok(512)
    assert segs[2].out_bytes == M.tok(512) + 2 * M.tok(512)
    b = M.transaction_bytes(512, 512)
    assert b["kv"] == 512 * 8 * C.HEADS * C.HD * 2 * 2 == 50_331_648
    assert b["mod"] == P.MOD_SLOTS * P.DP * 2 == 38_400
    # (the whole transaction at this size: the weights dominate, the KV and the activations next)
    assert b["b"] > b["kv"] > b["a"] > 0
    assert b["total"] == b["a"] + b["b"] + b["out"] + b["commands"] + b["mod"] + b["gate"] + b["kv"]
