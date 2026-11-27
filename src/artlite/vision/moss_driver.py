"""The DiT block's dispatch arguments, hand-computed from `MossImage`'s regions (no `plan_phase`, no `TileImage`).

`plan_phase` derives an operator's `w_off` from the weight image's tensor stack — the DiT's synthetic image has no
such stack, so the driver computes each operator's runtime arguments directly: the W argument's byte offset in the
image (a region's offset plus its column's), the A and C buffers' offsets within the token stream, and the command
count. Assertions keep every address inside the image or the buffers it names.
"""

from dataclasses import dataclass

from . import moss_image as MI
from . import moss_plan as P


@dataclass(frozen=True)
class OpArgs:
    """One operator's dispatch arguments: its weight's byte range in the image, its A and C byte ranges in the
    token stream's buffers, and its commands."""

    name: str
    w_off: int
    w_bytes: int
    a_off: int
    a_bytes: int
    c_off: int
    c_bytes: int
    commands: int

    def check(self, image_bytes: int, stream_bytes: int) -> None:
        assert 0 <= self.w_off and self.w_off + self.w_bytes <= image_bytes, self.name
        assert 0 <= self.a_off and self.a_off + self.a_bytes <= stream_bytes, self.name
        assert 0 <= self.c_off and self.c_off + self.c_bytes <= stream_bytes, self.name


def patch_embed(image: MI.MossImage, tokens: int) -> OpArgs:
    """The patch embed's arguments: the model's shared region (last in the image), the latents' A, the model's C."""
    off, size = MI.model_regions()["patch_embed"]
    a_bytes = tokens * 1024 * 2  # (the latent's 128 channels padded to a kc chunk)
    c_bytes = tokens * P.DP * 2
    return OpArgs("patch_embed", off, size, 0, a_bytes, 0, c_bytes, tokens // P.PASS + 1)


def block(image: MI.MossImage, tokens: int, layer: int = 0) -> list[OpArgs]:
    """The block's weight-bearing projections' arguments (layer `layer`): each region's offset, its A and C in the
    stream — the norm's weight is the step's side buffer (the fold), not a region, so it has no W argument."""
    regions = MI.model_regions()
    tok = tokens * P.DP * 2
    off = lambda name: regions[f"L{layer}.{name}"][0]
    size = lambda name: regions[f"L{layer}.{name}"][1]
    return [
        OpArgs("qkv", off("qkv"), size("qkv"), 0, tok, 0, tok + 2 * tok, 2),
        OpArgs("o", off("o"), size("o"), tok + 2 * tok, tok, 0, tok, 2),
        OpArgs("gate_up", off("gate_up"), size("gate_up"), tok, tok, 0, 2 * tok, 2),
        OpArgs("down", off("down"), size("down"), 2 * tok, 2 * tok, 0, tok, 2),
    ]


@dataclass(frozen=True)
class NormArgs:
    """A norm's dispatch arguments: its A and C in the token stream and the step's side buffer's halves — the fold's
    gamma' (the operator's weight argument) and its post-norm shift (#9)."""

    name: str
    a_off: int
    a_bytes: int
    c_off: int
    c_bytes: int
    gamma_off: int
    shift_off: int

    def check(self, stream_bytes: int, side_bytes: int = P.MOD_SLOTS * P.DP * 2) -> None:
        for o, b in ((self.a_off, self.a_bytes), (self.c_off, self.c_bytes)):
            assert 0 <= o and o + b <= stream_bytes, self.name
        for o in (self.gamma_off, self.shift_off):
            assert 0 <= o and o + P.DP * 2 <= side_bytes, self.name


def side_buffer() -> int:
    """The step's side buffer's bytes (`moss_plan.mod_pack`'s): MOD_SLOTS rows of the padded width."""
    return P.MOD_SLOTS * P.DP * 2


def norm_args(name: str, tokens: int, a_off: int, c_off: int, *, which: int) -> NormArgs:
    """`which` 0: norm 1's slots (row 0 the shift, row 1 the scale folded into gamma); 3: norm 2's."""
    assert which in (0, 3), which
    tok = tokens * P.DP * 2
    return NormArgs(name, a_off, tok, c_off, tok, (which + 1) * P.DP * 2, which * P.DP * 2)  # (gamma, shift)


def stream_layout(tokens: int) -> dict[str, int]:
    """The token stream's buffers, in the order the chain writes them: X (the latents), H1 (the patch embed's C),
    H2 (norm 1's), Q3 (the qkv's: q | k v), Q3b (the attention's output), H3 (o's), H4 (norm 2's), GU (the gate up's),
    H5 (the down's: the block's residual output)."""
    tok = tokens * P.DP * 2
    return {"X": 0, "H1": tok, "H2": 2 * tok, "Q3": 3 * tok, "Q3b": 6 * tok, "H3": 7 * tok, "H4": 8 * tok,
            "GU": 9 * tok, "H5": 11 * tok, "end": 12 * tok}


def attention_args(tokens: int, keys: int, stream: dict[str, int]) -> OpArgs:
    """The attention reads Q3's q (and the keys' k / v of the joint sequence) and writes Q3b; its KV is the sequence's
    own cache, not an image region."""
    tok = tokens * P.DP * 2
    kv = keys * P.COLS * 2 * P.DP * 2
    return OpArgs("attention", 0, kv, stream["Q3"], 3 * tok, stream["Q3b"], tok, 2)
