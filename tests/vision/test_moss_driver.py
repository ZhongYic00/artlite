"""`models.moss_image.moss_driver`: the block's dispatch arguments from the image's regions (host only).

The chain's seven segments, their spans in the token stream (bf16 element offsets: the latents' panels, the patch
embed's C, the norms' panels, the qkv's q | k | v rows, the attention's panels, the o's rows and residual, the gate
up's panels, the down's rows), the side buffer (38 400 B: the fold's shift and gamma' and the gate of each sub-block),
and each projection's W against the image's regions.
"""
from __future__ import annotations

from models.moss_image import moss_driver as DR
from models.moss_image import moss_image as MI
from models.moss_image import moss_plan as P

T = 512


def test_the_stream_s_buffers_and_the_side_buffer() -> None:
    """The chain's buffers, bf16 elements per token, follow one another; the side buffer is the 6 DP rows."""
    lay = DR.stream_layout(T)
    assert DR.STRIDE["X"] == 576 and DR.STRIDE["GU"] == P.F_MODEL * 9 // 16  # (the gate up's C: the down's K)
    assert lay["H1"] == T * DR.STRIDE["X"] and lay["Q3"] - lay["H2"] == T * DR.STRIDE["H2"]
    assert lay["end"] == T * sum(DR.STRIDE.values())
    assert DR.side_buffer() == 38_400  # (6 rows of the padded 3 200 channels: the fold's shift, gamma', gate)
    n1 = DR.norm_args("norm1", T, lay["H1"] * 2, lay["H2"] * 2, which=0)
    n2 = DR.norm_args("norm2", T, lay["H3"] * 2, lay["H4"] * 2, which=3)
    for n in (n1, n2):
        n.check(lay["end"] * 2)
    assert n1.gamma_off == P.DP * 2 and n1.shift_off == 0  # (row 1 the scale folded into gamma, row 0 the shift)
    assert n2.gamma_off == 4 * P.DP * 2 and n2.shift_off == 3 * P.DP * 2


def test_the_seven_segments_arguments() -> None:
    """Each segment's A / C spans inside the stream, its W the image's region, its side buffer slots, its residual."""
    image = MI.MossImage()
    steps = DR.chain(T, image)
    assert [s.name for s in steps] == ["patch_embed", "norm1", "qkv", "o", "norm2", "gate_up", "down"]
    image_bytes, stream_bytes, side_bytes = image.size, DR.stream_layout(T)["end"] * 2, DR.side_buffer()
    for s in steps:
        s.check(image_bytes, stream_bytes, side_bytes)
    pe, nm1, qkv, opj, nm2, gu, dn = steps
    assert pe.a_off == 0 and pe.a_bytes == T * 576 * 2  # (the latents' panels)
    assert pe.c_off == DR.stream_layout(T)["H1"] * 2 and pe.w_bytes == image.at("patch_embed")[1]
    assert nm1.gamma_off == P.DP * 2 and nm1.shift_off == 0 and nm1.kind == "norm"
    assert qkv.c_bytes == 3 * T * P.D_MODEL * 2  # (q | k | v)
    assert (opj.gate_off, opj.res_off) == (DR.GATE_SLOT["o"], DR.stream_layout(T)["H1"] * 2)
    assert (dn.gate_off, dn.res_off) == (DR.GATE_SLOT["down"], DR.stream_layout(T)["H3"] * 2)
    assert nm2.gamma_off == 4 * P.DP * 2 and nm2.shift_off == 3 * P.DP * 2
    assert gu.w_bytes == image.at("gate_up")[1] and gu.c_bytes == T * 2 * P.F_MODEL * 9 // 16
    # (the projections' passes: a column's 64-row passes; the gate up's C is 8 192 channels, its W 2 F rows)
    assert [s.passes for s in steps if s.kind == "gemm"] == [P.PATCH_EMBED.passes_per_col, P.QKV.passes_per_col,
                                                             P.O_PROJ.passes_per_col, DR.PASSES["gate_up"],
                                                             P.DOWN.passes_per_col]


def test_the_whole_model_s_regions_agree_with_the_block_s() -> None:
    """The single-block image's regions are the model image's layer-0 ones (the same projections, another order)."""
    block = MI.MossImage()
    regions = MI.model_regions()
    for name in ("qkv", "o", "gate_up", "down"):
        assert block.at(name)[1] == regions[f"L0.{name}"][1], name
    args = DR.block(block, T, layer=0)
    for a in args:
        a.check(MI.model_bytes(), DR.stream_layout(T)["end"] * 2)
    assert DR.patch_embed(block, T).c_off == DR.stream_layout(T)["H1"] * 2
    at = DR.attention_args(T, T, DR.stream_layout(T))
    at.check(MI.model_bytes(), DR.stream_layout(T)["end"] * 2)
