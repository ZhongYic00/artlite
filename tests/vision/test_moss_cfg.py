"""The CFG merge: the two branches of the guidance in **one** chunk (``moss_block.Block(branches=2)``), against the
one-branch block's own passes, branch by branch, to the byte.

The branches share every weight (they differ only in their text rows and the prompt's latents, which is the same), so
one chunk of ``2 * 1088`` rows runs the block's five projections and two norms once (one weight read for both
branches, one dispatch a layer) and the attention as one item set per branch of the same designs, each branch its own
cache, QS, A and SEG byte ranges (``Block.set_chunk``). The gate is the arithmetic of the one-branch path, per
branch: the panels' 8-token groups and the attention's 64-row passes fall inside the branches (1088 is a 64-row
multiple), and a row's dot products do not depend on the chunk they run in.

``test_moss_full_npu`` runs the pipeline with ``MOSS_IMAGE_BLOCK=cfg``: the merged path's latents against the m2
path's, bit for bit (or cos >= 0.9999), and its PNG >= 40 dB.
"""
from __future__ import annotations

import numpy as np
import pytest

from models.moss_image import moss_block as MB
from models.moss_image import moss_chain as MC
from models.moss_image import moss_image as MI
from models.moss_image import moss_plan as P
from models.moss_image import moss_stream as ST

from .test_moss_real_chain import _checkpoint

pytestmark = pytest.mark.slow
VIDEO, TEXT = 1024, 64
CHUNK = VIDEO + TEXT
H, W = 512, 512
PANELS = {"H2": P.D_MODEL, "A": P.D_MODEL, "H4": P.D_MODEL, "GU": P.F_MODEL}  # (bfp16 panels: their value grid's cols)


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    a, b = (np.asarray(x, np.float64).ravel() for x in (a, b))
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def test_the_merged_block_s_one_dispatch_a_layer() -> None:
    """The two-branch block's whole-block dispatch (H1 .. H5) against the one-branch block's, one branch at a time.

    Both blocks run the layer's own image (the checkpoint's layer 0): the merged chunk's rows are the video rows twice
    and the text rows zero (their value enters through ``write_stream`` in the pipeline; here the branches differ in
    their real row counts, so their SEG key windows and their cos / sin rows differ)."""
    path = _checkpoint()
    model, image = MC.real_weights(path, 0, 0.5), MI.from_file(path, 0)
    one = MB.Block(CHUNK, model=model, image=image)
    two = MB.Block(2 * CHUNK, model=model, image=image, branches=2)
    one.set_step(model["mod"])
    two.set_step(model["mod"])

    x = np.random.default_rng(7).normal(0, 1, (VIDEO, P.PATCH_EMBED.K)).astype(np.float32)  # (the frame's rows: both)
    valids = (VIDEO + 24, VIDEO + 8)  # (the branches' real rows differ: their SEG windows and their cos / sin rows)
    angles = [ST.joint_angles(H, W, v - VIDEO, CHUNK) for v in valids]
    x128 = np.zeros((CHUNK, P.PATCH_EMBED.K), np.float32)
    x128[:VIDEO] = x
    xx = np.zeros((2 * CHUNK, P.PATCH_EMBED.K), np.float32)
    xx[:VIDEO] = x
    xx[CHUNK:CHUNK + VIDEO] = x

    merged = None
    for b in range(2):
        one.set_branch(valids[b], angles[b])
        ref = one.run(x=MC.x_panels(x128))
        if b == 0:
            two.set_chunk(valids, np.concatenate(angles))
            merged = two.run(x=MC.x_panels(xx), timing=1)
        worst = 0.0
        for name in MB.Block.OUTPUTS:  # (the row buffers as they are, the panel ones back to the rows they carry)
            if name in PANELS:
                cols = PANELS[name]
                a = np.asarray(MC.values(np.asarray(ref[name]), cols, CHUNK), np.float32)
                panels = np.asarray(merged[name])
                step = panels.size // 2  # (a branch's panel elements: 9 bits a value, not a row)
                got = np.asarray(MC.values(panels[b * step:(b + 1) * step], cols, CHUNK), np.float32)
            else:
                a = np.asarray(ref[name], np.float32)
                got = np.asarray(merged[name], np.float32)[b * a.size:(b + 1) * a.size]
            d = float(np.abs(a - got).max())
            worst = max(worst, d)
            print(f"  branch {b} {name:4s}: max|d| {d:.3e} cos {_cos(a, got):.7f}")
            assert d == 0.0, (b, name, d)
        print(f"  branch {b}: worst max|d| {worst:.3e}")
    assert np.isfinite(np.asarray(merged["H5"], np.float32)).all()
    print(f"  the two-branch block's one dispatch: {merged['ms']:.2f} ms (a layer's whole block)")
