"""The 42 layers preloaded into the weight segments' BOs: a layer's swap re-addresses its transfers, not its bytes.

The chain's own W buffers hold one layer's image at a time; `Chain.preload_sharded` puts every layer's image into five
BOs (``Preloaded.SHARDS``: 5.5 GB, the gate up's two of 21 layers each so that no BO and no layer offset leaves the
AIE's 32-bit windows) and the four weight-bearing segments take their W argument from them
(``FusedOperator.external_buffers``). `Chain.load_layer` then re-points the segments at a layer's byte offset
(``FusedOperator.repoint``: the BDs' 48-bit address words and their cache lines; note the address words may straddle
two lines), which is thousands of times cheaper than copying the layer's 130 MB.

The test is the checkpoint's own bytes, so a re-addressing that lands anywhere but the layer's image shows as a
mismatch: layers 15 / 16 / 17 (whose offsets cross a 4 GB boundary of the BOs' addresses), the 42-block walk's
finiteness, and the swap's cost against the copy path's.
"""
from __future__ import annotations

import time

import numpy as np
import pytest

from models.moss_image import moss_chain as MC
from models.moss_image import moss_image as MI
from models.moss_image import moss_plan as P
from models.moss_image import moss_stream as ST

from .test_moss_real_chain import _checkpoint

pytestmark = pytest.mark.slow
TOKENS = 1088  # (the pipeline's joint chunk: 1024 video rows and 64 text rows)
VIDEO, TEXT = 1024, 64


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    a, b = (np.asarray(x, np.float64).ravel() for x in (a, b))
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def test_the_sharded_preload_is_the_copy_path() -> None:
    """The sharded path against the chain's own W buffers: layers 15 / 16 / 17 bit-identical (their offsets straddle
    the 4 GB boundaries of the BOs' addresses), the 42 blocks' walk finite, and the swap's cost."""
    path = _checkpoint()
    chain = MC.Chain(TOKENS, attention="chunk", model=MC.real_weights(path, 0, 0.5), image=MI.from_file(path, 0))
    chain.valid = VIDEO + 24
    chain.angles = ST.joint_angles(512, 512, 24, TOKENS)
    x128 = np.zeros((TOKENS, P.PATCH_EMBED.K), np.float32)
    x128[:VIDEO] = np.random.default_rng(7).normal(0, 1, (VIDEO, P.PATCH_EMBED.K))
    h1 = chain.embed(MC.x_panels(x128))
    h1[VIDEO:] = 0.0
    ref: dict[int, np.ndarray] = {}
    copies: dict[int, float] = {}
    for layer in (15, 16, 17):
        t0 = time.perf_counter()
        chain.load_layer(layer, path)
        copies[layer] = time.perf_counter() - t0
        ref[layer] = np.asarray(chain._pass(None, stream=h1)["H5"], np.float32).copy()
        assert np.isfinite(ref[layer]).all()
    pre = chain.preload_sharded(path)
    print(f"\n  preload: {pre.bytes / 2**30:.2f} GiB in {len(pre.bos)} BOs, {pre.table()}")
    swaps, cos = [], {}
    for layer in (15, 16, 17):
        t0 = time.perf_counter()
        chain.load_layer(layer)
        swaps.append(time.perf_counter() - t0)
        got = np.asarray(chain._pass(None, stream=h1)["H5"], np.float32)
        cos[layer] = _cos(got, ref[layer])
        print(f"  layer {layer}: copy {copies[layer] * 1e3:.0f} ms -> swap {swaps[-1] * 1e6:.0f} us, "
              f"|H5| {np.abs(got).mean():.4f}, cos {cos[layer]:.7f}, equal {np.array_equal(got, ref[layer])}")
        assert np.array_equal(got, ref[layer]), layer
    # (the 42-block walk: finite through the layers whose images the BOs hold)
    stream = h1
    t0 = time.perf_counter()
    for layer in range(P.LAYERS):
        chain.load_layer(layer)
        stream = np.asarray(chain._pass(None, stream=stream)["H5"], np.float32).reshape(TOKENS, P.D_MODEL)
    walk = time.perf_counter() - t0
    assert np.isfinite(stream).all()
    swaps_all = 0.0
    t0 = time.perf_counter()
    for layer in range(1, P.LAYERS):
        chain.load_layer(layer)
    swaps_all = time.perf_counter() - t0
    print(f"  42 layers @ {TOKENS} tokens: {walk * 1e3:.0f} ms ({walk * 1e3 / P.LAYERS:.1f} ms a block, the swaps in "
          f"{(swaps_all + walk) * 1e3:.0f} ms); 41 swaps {swaps_all * 1e3:.1f} ms ({swaps_all * 1e6 / 41:.0f} us a "
          f"layer) against the copy path's {np.median(list(copies.values())) * 1e3:.0f} ms")
