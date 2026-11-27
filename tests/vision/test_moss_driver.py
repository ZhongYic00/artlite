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
    assert all(a.w_bytes == P.QKV.weight_bytes for a in args[:1])  # (the qkv's region: its padded bytes)
