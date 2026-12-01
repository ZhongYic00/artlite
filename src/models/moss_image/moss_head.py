"""The DiT's head on the NPU: ``final_norm_video``, the step's ``video_head_modulation`` and ``final_linear_video``
(3072 -> 128) as **one** fused item, over the video rows only.

The official head (`moss_stream.Head`, the host's: the reference `tests/vision/test_moss_stream.py` judges the official
modules by) is three ops on the video rows: the final RMSNorm's gamma, the step's modulation (``x * (1 + scale) + shift``,
both 3072) and the Linear into the latents' 128 channels. Here those are the two operators the block already dispatches:
``PrefillNormOperator(add=False, shift=True)`` is the norm with the scale folded into its weight and the shift as its
``t`` row (``adaln.fold``: ``gamma * (1 + scale)`` and the shift, bf16, the step's side buffer's arithmetic), and
``GemmQOperator`` is the 3072 -> 128 GEMM on BFP16 tiles — a pass of two 8-row tiles per column (``tiles=2``: the
MMUL's 16 output columns a column of cores, 8 columns of 16 channels = the 128) so the image carries the model's 128
rows, no pass padding.

One item, not two: the norm's bfp16 output panels are the GEMM's A in the same dispatch (the chain's norm1 -> qkv
hand-off, on one design), so a forward's head is one dispatch of two ops.

The rows are the video ones, and the m2 block's stream (``moss_block.Block``'s ``H5``, the last layer's output) lies on
the device where the head wants it: the fused ELF's A argument is an **external** buffer at the block's ``H5`` BO, so
the head reads the stream in place — no read-back, no fp32 conversion (a 1024 x 1024 forward's 25 MB of host traffic
a head) and the CFG merge's second branch is the same BO at its branch's byte offset. The chain path's stream is the
host's: the head's own A buffer is written (the video rows; the rows past them, when the frame's row count is not a
whole 64-row group, zero).

The numbers — and why this is **not** the pipeline's head: the device's BFP16 operands (the norm's panels at 9/16, the
weights likewise) and its bf16 C tile round every k-tile are not the host's fp32 product of bf16 operands. The head's
rows come out at cos 0.99994 / 1.04% relative (measured; the error budget: A's panels 0.48%, W's image 0.44%, their sum
0.65%, the C's bf16 roundings every 64-k tile 0.80% — the head's own final bf16 rounding 0.17%), and the sampling loop
**amplifies** a forward's 1.04% into 30% at the latents (8 steps, CFG 3: the measured latents are cos 0.955 / an image
19.7 dB against the host head's). So the item is here as a measurement and as the shape the real fix needs: a bf16-
operand, fp32-accumulate GEMM (`gemm`'s replacement — the host's operands are bf16 exactly, so fp32 accumulation
matches it to the summation order, ~1e-6, which the loop's ~27x amplification leaves at cos 0.9999). The pipeline's
``head="npu"`` builds this item and reads the stream in place; the default is the host's arithmetic.

The weights' image is the block's (a ``MossImage`` region of its own layout, 8 columns of 2 row tiles): `image` packs it,
`load` writes it.
"""

from __future__ import annotations

import numpy as np
from ml_dtypes import bfloat16 as mlbf

from artlite.gemm.gemm_q import GemmQOperator
from artlite.operators import bfp16
from artlite.operators.fused.operator import FusedOperator
from artlite.prefill.norm.prefill_norm import PrefillNormOperator
from artlite.vision import adaln

from . import moss_chain as MC
from . import moss_image as MIM
from . import moss_plan as P
from . import moss_stream as ST

COLS = P.COLS  # (the GEMM's columns of cores: one 16-channel slice a column)
ROWT = P.ROWT  # (a BFP16 tile's 8 rows)
CHANNELS = ST.LATENT_CHANNELS  # (128: the latents' channels, the head's N)
PER_COL = CHANNELS // COLS  # (16: output channels a column, two row tiles of 8)
GROUP = 4 * 16  # (the GEMM's M is a whole token chunk's multiple: nrows 4 x the smallest m 16)
NAME = "moss_head"


def rows(video: int) -> int:
    """The head's token rows: the video rows padded to whole ``GROUP``-row groups (the GEMM's M; the padding rows are
    zero and their C is dropped)."""
    return -(-video // GROUP) * GROUP


def col_bytes(K: int = P.D_MODEL, kc: int = P.KC) -> int:
    """A column's weight bytes: its two row tiles, each its K chunks' tiles (the image's walk)."""
    return (PER_COL // ROWT) * (-(-K // kc)) * MIM.TILE_BYTES


def image_bytes(w: np.ndarray, *, K: int = P.D_MODEL) -> bytes:
    """The (CHANNELS, K) Linear as the GEMM's image: per column its row tiles, its K chunks (``MossImage.pack``'s
    walk, at a 16-row column: 442 368 B at K 3072)."""
    w = np.asarray(w, np.float32)
    assert w.shape == (CHANNELS, K), w.shape
    out = bytearray()
    for c in range(COLS):
        for rt in range(PER_COL // ROWT):
            for kc in range(-(-K // P.KC)):
                tile = w[c * PER_COL + ROWT * rt:c * PER_COL + ROWT * rt + ROWT, kc * P.KC:(kc + 1) * P.KC]
                out += np.asarray(bfp16.to_panels(tile)).tobytes()
    return bytes(out)


def gemm(rows: int, *, K: int = P.D_MODEL, nrows: int = 4, c_l2: int = 2) -> GemmQOperator:
    """The 3072 -> 128 GEMM at ``rows`` token rows: one pass a column, its 16 output columns at 16 c (a plain bf16 C,
    the C argument (rows, 128))."""
    return GemmQOperator(fmt="BFP16", rows=ROWT, M=rows, K=K, N=CHANNELS, tile_bytes=MIM.TILE_BYTES,
                         col_bytes=col_bytes(K), passes=1, out_cols=[[PER_COL * c] for c in range(COLS)],
                         kc=P.KC, tiles=PER_COL // ROWT, nrows=nrows, c_l2=c_l2)


class Head:
    """The video rows' head on the device: the norm (the folded gamma and the step's shift) and the 3072 -> 128 GEMM, in
    one fused ELF and one dispatch.

    ``stream``: (device BO, byte offset) of the rows in place (the m2 block's ``H5``: the head's A argument is an
    external buffer of that BO, re-pointed per run: ``run(offset=...)``); None: the head writes its own A from the host
    (``run(x_rows)``: the chain path)."""

    def __init__(self, path: str, video: int, *, stream: tuple[object, int] | None = None,
                 head: ST.Head | None = None) -> None:
        """``path``: the DiT checkpoint (the head's gamma and its Linear; ``head``: an `ST.Head` already read); ``video``
        the video rows a forward's head reads."""
        self.video = video
        self.rows = rows(video)
        h = ST.Head(path) if head is None else head
        self.gamma = np.asarray(h.gamma, np.float32)
        self.w = np.asarray(h.w, np.float32)
        self.norm = PrefillNormOperator(T=self.rows, add=False, E=P.D_MODEL, eps=MC.EPS, cols=COLS, shift=True)
        self.gemm = gemm(self.rows)
        self.stream = stream
        input_args = ["G", "T", "W"] if stream is not None else ["A", "G", "T", "W"]
        sizes = {"A": self.rows * P.D_MODEL * 2} if stream is not None else None
        self.fused = FusedOperator(name=NAME, runlist=[(self.norm, "A", "G", "T", "HA"),
                                                      (self.gemm, "HA", "W", "Y")],
                                   input_args=input_args, output_args=["Y"], buffer_sizes=sizes,
                                   external_buffers={"A": stream} if stream is not None else None)
        self.fused.compile()
        self.fused.load()
        self.load()

    # ---- the weights and the step's modulation

    def load(self) -> None:
        """The Linear's image into the W argument (the head's bytes: 442 368 at K 3072)."""
        img = image_bytes(self.w)
        dst = self.fused.get_buffer("W")
        assert dst.size * 2 == len(img), (dst.size, len(img))
        dst[:] = np.frombuffer(img, np.uint8).view(mlbf)

    def set_mod(self, mod: np.ndarray) -> None:
        """The step's head modulation (2, D_MODEL; ``moss_chain.head_modulation``) into the norm's arguments: the scale
        folded into the weight (``gamma * (1 + scale)``) and the shift (`adaln.fold`, bf16 as the side buffer)."""
        m = np.asarray(mod, np.float32).reshape(2, P.D_MODEL)
        g, t = adaln.fold(self.gamma, np.zeros(P.D_MODEL), m[1], m[0])
        self.fused.get_buffer("G")[:] = np.asarray(g, mlbf)
        self.fused.get_buffer("T")[:] = np.asarray(t, mlbf)

    # ---- one dispatch

    def run(self, x_rows: np.ndarray | None = None, *, offset: int | None = None) -> np.ndarray:
        """The head on a forward's video rows — the (video, 128) latents as bf16 values in fp32 (``ST.Head``'s output's
        dtype): ``x_rows`` (video, D_MODEL) into the head's own A (no stream), or ``offset`` the byte offset of the rows
        in the stream BO. The rows past ``video`` (a frame's rows not a whole group) are zero and dropped."""
        f = self.fused
        if self.stream is not None:
            assert x_rows is None, "a stream head reads its rows in place (offset=)"
            f.repoint("A", self.stream[0], self.stream[1] + (0 if offset is None else offset))
        else:
            assert x_rows is not None and offset is None, "the head's own A: x_rows="
            a = f.get_buffer("A")
            a[:self.video * P.D_MODEL] = np.asarray(x_rows, mlbf).reshape(-1)
            if self.rows > self.video:
                a[self.video * P.D_MODEL:] = 0
        f.sync_inputs()
        f()
        f.sync_outputs()
        y = f.get_buffer("Y")[:self.video * CHANNELS].reshape(self.video, CHANNELS)
        return np.asarray(y, np.float32)

    def __call__(self, x_rows: np.ndarray | None = None, *, offset: int | None = None) -> np.ndarray:
        return self.run(x_rows, offset=offset)
