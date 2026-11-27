"""`artlite.vision.moss_driver`: the block's dispatch arguments from the image's regions (host only)."""
from __future__ import annotations

from artlite.vision import moss_driver as DR
from artlite.vision import moss_image as MI
from artlite.vision import moss_plan as P


def test_the_patch_embed_s_arguments_check_against_the_image() -> None:
    image = MI.MossImage()
    total = MI.model_bytes()
    args = DR.patch_embed(image, 512)
    args.check(total, 4 * 512 * P.DP * 2)
    assert args.w_off == MI.model_regions()["patch_embed"][0]  # (the shared region sits last in the model image)
    assert args.a_bytes == 512 * 1024 * 2 and args.c_bytes == 512 * P.DP * 2


def test_the_block_s_four_weight_bearing_arguments() -> None:
    image = MI.MossImage()
    total = MI.model_bytes()
    args = DR.block(image, 512, layer=0)
    assert [a.name for a in args] == ["qkv", "o", "gate_up", "down"]
    for a in args:
        a.check(total, 4 * 512 * P.DP * 2)
    assert all(a.w_bytes == P.QKV.weight_bytes * 9 // 16 for a in args[:1])  # (the region: the image packs 9/16)


def test_the_norms_attention_and_the_stream() -> None:
    """The two norms' A / C in the stream and their fold halves in the side buffer; the attention's Q3 -> Q3b; and the
    stream's buffers' non-overlap."""
    tokens, keys = 512, 512
    stream = DR.stream_layout(tokens)
    assert stream["X"] == 0 and stream["H1"] == 512 * P.DP * 2 and stream["end"] == 12 * 512 * P.DP * 2
    sizes = {"X": 1, "H1": 1, "H2": 1, "Q3": 3, "Q3b": 1, "H3": 1, "H4": 1, "GU": 2, "H5": 1}
    spans = sorted((stream[k], stream[k] + sizes[k] * 512 * P.DP * 2) for k in sizes if k != "X")
    for a, b in zip(spans, spans[1:]):
        assert a[1] <= b[0], (a, b)  # (no overlap: the buffers follow one another)
    n1 = DR.norm_args("norm1", tokens, stream["H1"], stream["H2"], which=0)
    n2 = DR.norm_args("norm2", tokens, stream["H3"], stream["H4"], which=3)
    for n in (n1, n2):
        n.check(stream["end"])
    assert n1.gamma_off == P.DP * 2 and n1.shift_off == 0
    assert n2.gamma_off == 4 * P.DP * 2 and n2.shift_off == 3 * P.DP * 2
    at = DR.attention_args(tokens, keys, stream)
    at.check(MI.model_bytes(), stream["end"])
