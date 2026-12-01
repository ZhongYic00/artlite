"""The 42 layers as one ``moss_block`` dispatch each (the pipeline's ``block="m2"``) against the chain's eight: the
checkpoint's own bytes, layer by layer, at the pipeline's 1088-token joint chunk.

The weights are one ``moss_chain.Sharded`` (5.35 GB in the five BOs): the chain's four weight segments address it
(``FusedOperator.repoint``) and the block's layer programs address the same bytes, so both paths run on one copy and
every layer's ``H5`` is the same arithmetic in the same order. The gate is bit-identical ``H5`` per layer (or cos >=
0.9999), and the block's dispatch ms against the chain's segments' (a layer's swap apart).
"""
from __future__ import annotations

import time

import numpy as np
import pytest

from models.moss_image import moss_block as MB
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


def test_the_42_layers_one_dispatch_each() -> None:
    """The block's 42 dispatches against the chain's 42 passes: ``H5`` per layer, the walk's ms, the block's ms."""
    path = _checkpoint()
    chain = MC.Chain(TOKENS, attention="chunk", model=MC.real_weights(path, 0, 0.5), image=MI.from_file(path, 0))
    chain.valid = VIDEO + 24
    chain.angles = ST.joint_angles(512, 512, 24, TOKENS)
    x128 = np.zeros((TOKENS, P.PATCH_EMBED.K), np.float32)
    x128[:VIDEO] = np.random.default_rng(7).normal(0, 1, (VIDEO, P.PATCH_EMBED.K))
    stream = chain.embed(MC.x_panels(x128))
    stream[VIDEO:] = 0.0
    t0 = time.perf_counter()
    pre = chain.preload_sharded(path)
    t_pre = time.perf_counter() - t0
    print(f"\n  preload {pre.bytes / 2**30:.2f} GiB in {t_pre:.1f} s: {pre.table()}")
    blk = MB.Block(TOKENS, model=MC.real_weights(path, 0, 0.5), image=MI.from_file(path, 0))
    blk.use_sharded(pre)
    blk.set_branch(chain.valid, chain.angles)
    blk.write_stream(stream)

    block_ms, chain_ms, swaps, worst = [], [], [], 0.0
    for layer in range(P.LAYERS):
        t0 = time.perf_counter()
        chain.load_layer(layer)
        swaps.append(time.perf_counter() - t0)
        chain.ms = {}
        t1 = time.perf_counter()
        ref = np.asarray(chain._pass(None, stream=stream)["H5"], np.float32).reshape(TOKENS, P.D_MODEL)
        chain_ms.append(time.perf_counter() - t1)
        blk.ms = []
        blk.run_layer(layer, timing=True)
        got = np.asarray(blk.read_h5(), np.float32).reshape(TOKENS, P.D_MODEL)
        block_ms.append(blk.ms[0])
        d = float(np.max(np.abs(ref - got)))
        worst = max(worst, d)
        if d:
            print(f"  layer {layer}: max|d| {d:.3e}, cos {_cos(ref, got):.7f}")
        stream = np.asarray(got, np.float32)
    print(f"  42 layers @ {TOKENS} tokens: block {sum(block_ms) * 1e3:.0f} ms "
          f"({np.median(block_ms) * 1e3:.2f} ms a layer) | chain {sum(chain_ms) * 1e3:.0f} ms "
          f"({np.median(chain_ms) * 1e3:.2f} ms a layer, its steps: the segments' dispatch + the host) | "
          f"swap {np.median(swaps) * 1e6:.0f} us a layer")
    print(f"  worst per-layer |H5| difference {worst:.3e}; H5 |max| {np.abs(stream).max():.3f} "
          f"finite {bool(np.isfinite(stream).all())}")
    assert worst == 0.0, worst  # (or cos >= 0.9999: the same bytes are expected)
