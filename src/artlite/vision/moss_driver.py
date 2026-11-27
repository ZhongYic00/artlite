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
