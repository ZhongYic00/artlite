"""The DiT's head on the NPU (`models.moss_image.moss_head`): the image's walk, the one item's arithmetic against the host
head (`moss_stream.Head`), and the prompt's modulations read once (`moss_chain.modulations`).

The host head is the official arithmetic (bf16 operands, fp32 accumulate, one bf16 rounding: `test_moss_stream` judges it
against the checkpoint's own modules); the device's is the block's GEMM and norm, so its BFP16 operands and its bf16 C
tile rounding per k-tile are not the host's product: the gate here is cos >= 0.9999 / rel <= 2e-2 on the head's rows
(the full-npu test's latents gate, eight Euler updates downstream).
"""
from __future__ import annotations

import numpy as np
import pytest
from ml_dtypes import bfloat16 as mlbf

from artlite.operators import bfp16
from artlite.vision import adaln
from models.moss_image import moss_chain as MC
from models.moss_image import moss_head as MH
from models.moss_image import moss_image as MIM
from models.moss_image import moss_pipeline as MP
from models.moss_image import moss_plan as P
from models.moss_image import moss_stream as ST

from .test_moss_stream import _checkpoint


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    a, b = (np.asarray(x, np.float64).ravel() for x in (a, b))
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def test_the_rows_are_whole_token_chunks() -> None:
    """The GEMM's M: the video rows padded to whole 64-row groups (``nrows`` 4 x the smallest m 16); a frame whose rows
    are already whole, and one that is not (the padding rows are zero, their C dropped)."""
    assert MH.rows(1024) == 1024 and MH.rows(4096) == 4096  # (512 x 512 and 1024 x 1024)
    assert MH.rows(900) == 960 and MH.rows(1) == 64


def test_the_image_is_the_gemm_s_walk() -> None:
    """The Linear's image: 8 columns of 2 row tiles over 3 K chunks (442 368 B at K 3072), each tile the bfp16 panels of
    the model's 8 rows (the block's ``MossImage`` walk at a 16-channel column)."""
    rng = np.random.default_rng(5)
    w = rng.normal(0, 0.02, (MH.CHANNELS, P.D_MODEL)).astype(np.float32)
    data = MH.image_bytes(w)
    n_chunks = P.D_MODEL // P.KC
    assert len(data) == MH.col_bytes() * MH.COLS == 442_368 == MH.COLS * (MH.PER_COL // MH.ROWT) * n_chunks * MIM.TILE_BYTES
    for c, rt, kc in ((0, 0, 0), (3, 1, 2), (7, 1, 1)):
        i = ((c * (MH.PER_COL // MH.ROWT) + rt) * n_chunks + kc) * MIM.TILE_BYTES
        tile = np.frombuffer(data[i:i + MIM.TILE_BYTES], np.uint8).view(mlbf)
        got = np.asarray(bfp16.from_panels(tile, MH.ROWT, P.KC), np.float32)
        want = np.asarray(w[c * MH.PER_COL + MH.ROWT * rt:c * MH.PER_COL + MH.ROWT * rt + MH.ROWT,
                            kc * P.KC:(kc + 1) * P.KC]).astype(mlbf).astype(np.float32)
        assert np.allclose(got, want, atol=2e-2), (c, rt, kc)  # (bfp16's 8-bit mantissa)


def test_the_geometry_is_one_pass_a_column() -> None:
    """The GEMM's geometry: 16 output channels a column (2 row tiles: the MMUL's ``n`` 16), one pass, a plain bf16 C —
    the 8 columns' 128 channels of the model's Linear, no pass padding; the A argument is the norm's panel buffer."""
    op = MH.gemm(1024)
    assert op.geo.n == 16 and op.geo.n_out == 16 and op.geo.passes == 1 and op.geo.m == 64 and op.geo.nrows == 4
    assert op.c_elems == 1024 * MH.CHANNELS  # (the C argument: a plain (M, 128) bf16)
    assert op.get_arg_spec()[0].nbytes == 1024 * P.D_MODEL * 9 // 16 * 2  # (the norm's bfp16 panels)
    assert op.get_arg_spec()[1].nbytes == 442_368  # (the image, the W argument)


@pytest.mark.slow
def test_the_npu_head_matches_the_host_head() -> None:
    """The device head against the host's (`moss_stream.Head`): the checkpoint's gamma and Linear and a step's
    modulation, at both image sizes' video rows; one item of two ops (the norm then the GEMM on its panels); the stream
    (external A) form is the own-A form bit for bit, and the CFG branch's offset reads the same rows as them."""
    path = _checkpoint()
    head = ST.Head(path)
    mod = MC.head_modulation(path, 500.0)
    rng = np.random.default_rng(7)
    for video, branch in ((1024, 1088), (4096, 4160)):
        x = adaln.bf(rng.normal(0, 1.0, (video, P.D_MODEL)))
        h = MH.Head(path, video, head=head)
        assert len(h.fused.runlist) == 2 and list(h.fused.input_args) == ["A", "G", "T", "W"]  # (one item, one A)
        h.set_mod(mod)
        own = h.run(x)
        assert _cos(own, head(x, mod)) >= 0.9999
        # (the stream form: the rows in place in a BO, a second branch's copy 1088 / 4160 rows on)
        import artlite
        tokens = 2 * branch
        bo = artlite.empty((tokens * P.D_MODEL,), dtype=mlbf, device=artlite.Device())
        raw = bo._raw
        buf = np.frombuffer(raw.map(), np.uint8)
        rows = np.frombuffer(np.asarray(x, mlbf).tobytes(), np.uint8)
        buf[:video * P.D_MODEL * 2] = rows
        off = branch * P.D_MODEL * 2
        buf[off:off + video * P.D_MODEL * 2] = rows
        raw.sync_to_device()
        s = MH.Head(path, video, stream=(raw, 0), head=head)
        s.set_mod(mod)
        s.run()  # (the first dispatch wakes the context)
        stream, second = s.run(), s.run(offset=off)
        want = head(x, mod)
        cos, rel = _cos(stream, want), np.linalg.norm(np.asarray(stream, np.float64) - np.asarray(want, np.float64)) / np.linalg.norm(want)
        print(f"\n  video {video}: own-A vs stream cos {_cos(own, stream):.9f}, the branch's offset "
              f"{_cos(own, second):.9f}; vs the host cos {cos:.7f}, rel {rel:.4g}")
        assert np.array_equal(own, stream) and np.array_equal(own, second)  # (the same rows, byte for byte)
        assert cos >= 0.9999 and rel <= 2e-2, (cos, rel)


@pytest.mark.slow
def test_a_prompt_s_modulations_are_the_per_step_ones() -> None:
    """`moss_chain.modulations`: one read of the checkpoint, a ``time`` a step — the same values as `step_modulation` and
    `head_modulation` per timestep, bit for bit (the sink the pipeline's sampling loop reads instead of 132 MB a step)."""
    path = _checkpoint()
    times = MP.timesteps(MP.sigmas(8))
    mods, heads = MC.modulations(path, times)
    assert len(mods) == len(heads) == len(times) == 8
    assert mods[0].shape == (P.MOD_SLOTS, P.D_MODEL) and heads[0].shape == (2, P.D_MODEL)
    for i in (0, 3, 7):
        assert np.array_equal(mods[i], MC.step_modulation(path, float(times[i])), i)  # (bit for bit)
        assert np.array_equal(heads[i], MC.head_modulation(path, float(times[i])), i)
    print("\n  8 steps' modulations: one read, == step_modulation / head_modulation per step, bit for bit")
