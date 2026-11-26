"""The a3 1-dispatch prototype's host description: the minimal chain's segments and their byte accounting.

The prototype runs patch_embed -> norm1 (the fold from the step's side buffer) -> qkv -> the q / k preparation ->
attention, all on the prefill overlay (plan A: one design, one dispatch a block). This module describes that chain
from the host side — each segment's A and B bytes (from `moss_plan`'s projections and `dit_chain`'s shapes), the
step's side buffers and the commands' bytes — so the transaction's size is known before a window is spent on it.
"""

from dataclasses import dataclass

from . import dit_chain as C
from . import moss_plan as P

CMD_BYTES = 40  # (a command's words: the B stream's packet)


def tok(n: int) -> int:
    """A token's padded row (bfp16: DP channels)."""
    return n * P.DP * 2


@dataclass(frozen=True)
class Segment:
    """One segment of the chain: what it reads (A), its weight (B), what it writes (out), its commands, and whether
    its KV comes from the sequence's cache (the attention) rather than a weight."""

    name: str
    a_bytes: int
    b_bytes: int
    out_bytes: int
    commands: int
    attention: bool = False

    @property
    def total(self) -> int:
        return self.a_bytes + self.b_bytes + self.out_bytes + self.commands * CMD_BYTES


def plan(tokens: int, keys: int) -> list[Segment]:
    """The prototype's segments at `tokens` queries and `keys` of the joint sequence."""
    qk = 2 * tok(keys)  # (the qkv GEMM also writes the keys' k and v)
    return [
        Segment("patch_embed", tokens * 1024 * 2, P.PATCH_EMBED.weight_bytes, tok(tokens), tokens // P.PASS + 1),
        Segment("norm1", tok(tokens), P.COLS * 2 * P.DP * 2, tok(tokens), tokens // P.PASS + 1),
        Segment("qkv", tok(tokens), P.QKV.weight_bytes, tok(tokens) + qk, 2),
        Segment("qk_rope", tok(tokens) + qk, P.KC * 2 * 2, tok(tokens) + qk, 2),
        Segment("attention", tok(tokens) + qk, 0, tok(tokens), 2, attention=True),
    ]


def transaction_bytes(tokens: int, keys: int) -> dict[str, int]:
    """The chain's bytes by kind (A, B, out, commands, the step's side buffers, and the KV the attention streams)."""
    segs = plan(tokens, keys)
    kv = keys * P.COLS * C.HEADS * C.HD * 2 * 2  # (K and V: a key's 24 heads of 128, shared by the 8 columns)
    side = P.MOD_SLOTS * P.DP * 2
    gate = 2 * P.DP * 2
    return {"a": sum(s.a_bytes for s in segs), "b": sum(s.b_bytes for s in segs),
            "out": sum(s.out_bytes for s in segs), "commands": sum(s.commands for s in segs) * CMD_BYTES,
            "mod": side, "gate": gate, "kv": kv,
            "total": sum(s.total for s in segs) + side + gate + kv}
