"""B2: the block's seven segments and the chunk attention on the *real* MOSS-Image layer-0 weights, each segment
against the vendored torch block (`moss_ref._Block` with the checkpoint's bf16 tensors), and then the 42 blocks'
forward with the host only swapping a layer's image bytes.

The chain is 512 tokens (its T: the compiled GEMMs' M and the chunk attention's chunk); the reference is the same rows
— the torch block's own forward on the exact stream the device sees, so a segment's row is the device's own error, not
the chain's. The patch embed's bias is the host's (`Chain.biased`: the official `video_embedder` is a Linear with one,
the block's four `proj` Linears are not).

The checkpoint is the exported transformer directory (``model_path("OpenMOSS-Team/MOSS-Image-SFT/transformer")``,
MOSS_IMAGE_CKPT): the tests skip when it is absent. Gates: every segment rel-L2 <= 2e-2, cos >= 0.999; the block's
output cos >= 0.999; the 42-block forward finite. The ms of the block's segments (the ELF call alone and the step:
hand-off + dispatch + read-back) and of the 42-block walk (one pass a layer, the host's weight swap measured
separately).

The image bytes are the bfp16 image of the model's own matrices (b2's byte check), so the arithmetic is the model's
and the error the quantisation's: the device's operands are bfp16, its C's bf16 (the gate up's situ C bfp16 panels).
"""
from __future__ import annotations

import hashlib
import os
import time

import numpy as np
import pytest
import torch

from artlite.model_config import model_path
from models.moss_image import moss_chain as MC
from models.moss_image import moss_plan as P

from ..numerics import rel_native
from . import moss_ref as R

pytestmark = pytest.mark.slow

T = MC.TOKENS
LAYERS = P.LAYERS
CKPT = "MOSS_IMAGE_CKPT"  # (the environment override of the exported transformer directory)
DEFAULT_CKPT = model_path("OpenMOSS-Team/MOSS-Image-SFT/transformer")
SHARDS = tuple(f"diffusion_pytorch_model-0000{i}-of-00003.safetensors" for i in (1, 2, 3))
LAYER = "layers.0.proj."
BLOCK_NAMES = tuple(LAYER + n for n in ("q.weight", "k.weight", "v.weight", "o.weight", "ffn_up_gate.weight",
                                        "ffn_down.weight")) + tuple(LAYER.removesuffix("proj.") + n for n in
                                                                 ("norm1.weight", "norm2.weight", "q_norm.weight",
                                                                  "k_norm.weight"))
SYNTHETIC_SHA = "fdf566ff43baba14ad2f2bd9a4e3f2d74a6d858dca06425d8b540df0197f316b"  # (ab5dd05's seed-11 blob)


def _checkpoint() -> str:
    """The exported transformer directory, with its three shards (skip: not downloaded here)."""
    path = os.path.expanduser(os.environ.get(CKPT, DEFAULT_CKPT))
    if not os.path.isdir(path):
        pytest.skip(f"no MOSS-Image DiT checkpoint at {path}")
    missing = [s for s in SHARDS if not os.path.isfile(os.path.join(path, s))]
    if missing:
        pytest.skip(f"checkpoint shards not finished: {', '.join(missing)} (.incomplete?)")
    return path


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    a, b = (np.asarray(x, np.float64).ravel() for x in (a, b))
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def _report(name: str, got: np.ndarray, ref: np.ndarray, *, gate: float = 2e-2, cos_gate: float = 0.999) -> float:
    rel = rel_native(torch.from_numpy(np.ascontiguousarray(got, np.float32)),
                     torch.from_numpy(np.ascontiguousarray(ref, np.float32)))
    cos = _cos(got, ref)
    print(f"  {name:12s} rel-L2 {rel:.3e}  cos {cos:.6f}")
    assert rel <= gate, (name, rel)
    assert cos >= cos_gate, (name, cos)
    return rel


def _bf(x: np.ndarray) -> torch.Tensor:
    """A device buffer's values (float32, bf16-exact) as the torch block's operand."""
    return torch.from_numpy(np.ascontiguousarray(x, np.float32)).to(torch.bfloat16)


def _state(path: str) -> dict[str, torch.Tensor]:
    """Layer 0's block tensors (bf16), the video embedder's, and the step modulation's."""
    names = BLOCK_NAMES + ("video_embedder.weight", "video_embedder.bias", "time_embedding.0.weight",
                           "time_embedding.0.bias", "time_embedding.2.weight", "time_embedding.2.bias",
                           "shared_block_modulation.weight", "shared_block_modulation.bias")
    return R.read_checkpoint(path, names=names)


class _Reference:
    """The official torch block's segments on the device's own stream: the exact input the device's segment saw."""

    def __init__(self, state: dict[str, torch.Tensor], mod: np.ndarray) -> None:
        self.block = R._Block(P.D_MODEL, P.F_MODEL, 24).to(torch.bfloat16).eval()
        self.block.load_state_dict({n.removeprefix("layers.0."): t for n, t in state.items() if n in BLOCK_NAMES},
                                   strict=True)
        self.ve = torch.nn.Linear(P.PATCH_EMBED.K, P.D_MODEL, bias=True).to(torch.bfloat16)
        self.ve.load_state_dict({"weight": state["video_embedder.weight"], "bias": state["video_embedder.bias"]})
        self.rope = R._RoPE(P.D_MODEL // 24, 1e4)(2, 240, 32, torch.device("cpu")).to(torch.bfloat16)
        self.mod = torch.from_numpy(np.ascontiguousarray(mod.reshape(1, P.MOD_SLOTS, P.D_MODEL))).to(torch.bfloat16)

    def patch_embed(self, x: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return np.asarray(self.ve(_bf(x).reshape(-1, P.PATCH_EMBED.K).reshape(1, T, -1)).float().numpy()[0],
                              np.float32)

    def norm1(self, h1: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            y = self.block.norm1(_bf(h1).reshape(1, T, P.D_MODEL)) * (1 + self.mod[:, 1, None]) + self.mod[:, 0, None]
            return np.asarray(y.float().numpy()[0], np.float32)

    def qkv(self, h2: np.ndarray) -> np.ndarray:
        y = _bf(h2).reshape(1, T, P.D_MODEL)
        with torch.no_grad():
            return np.asarray(torch.cat([self.block.proj[n](y) for n in ("q", "k", "v")], -1).float().numpy()[0],
                              np.float32)

    def attention(self, q3: np.ndarray) -> np.ndarray:
        q3 = _bf(q3).reshape(1, T, 3 * P.D_MODEL)
        with torch.no_grad():
            q, k, v = q3.chunk(3, -1)
            q = self.block.q_norm(q.unflatten(-1, (24, -1))).flatten(2)
            k = self.block.k_norm(k.unflatten(-1, (24, -1))).flatten(2)
            o = R._attention(q, k, v, self.rope, 24)
            return np.asarray(o.float().numpy()[0], np.float32)

    def o(self, a: np.ndarray, h1: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            d = self.block.proj["o"](_bf(a).reshape(1, T, P.D_MODEL)) * self.mod[:, 2, None]
            return np.asarray((_bf(h1).reshape(1, T, P.D_MODEL) + d).float().numpy()[0], np.float32)

    def norm2(self, h3: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            y = self.block.norm2(_bf(h3).reshape(1, T, P.D_MODEL)) * (1 + self.mod[:, 4, None]) + self.mod[:, 3, None]
            return np.asarray(y.float().numpy()[0], np.float32)

    def gate_up(self, h4: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            hidden, gate = self.block.proj["ffn_up_gate"](_bf(h4).reshape(1, T, P.D_MODEL)).chunk(2, -1)
            return np.asarray(R._situ(hidden, gate).float().numpy()[0], np.float32)

    def down(self, gu: np.ndarray, h3: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            d = self.block.proj["ffn_down"](_bf(gu).reshape(1, T, P.F_MODEL)) * self.mod[:, 5, None]
            return np.asarray((_bf(h3).reshape(1, T, P.D_MODEL) + d).float().numpy()[0], np.float32)

    def block_out(self, h1: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return np.asarray(self.block(_bf(h1).reshape(1, T, P.D_MODEL), self.rope, self.mod)[0].float().numpy(),
                              np.float32)


def _latents(seed: int = 11) -> np.ndarray:
    """The chain's synthetic latents (512 rows of the model's 128 latent channels)."""
    return np.random.default_rng(seed).normal(0, 1, (T, P.PATCH_EMBED.K)).astype(np.float32)


def _rows(buf: np.ndarray, cols: int) -> np.ndarray:
    return np.asarray(buf, np.float32).reshape(T, cols)


# ---- the mapping, the modulation and the untouched synthetic path (host: no NPU) --------------------------------------

def test_the_real_weights_are_the_chain_s_model() -> None:
    """`moss_chain.real_weights` against the checkpoint: the five projections equal the vendored block's matrices, the
    four gammas by name, the video embedder's bias, and the step's modulation equal to the vendored model's own
    modules (the sinusoid, the time MLP with SiLU, `shared_block_modulation`; bf16 as the official forward's)."""
    path = _checkpoint()
    state = _state(path)
    model = MC.real_weights(path, 0, timestep=0.5)
    w = model["w"]
    matrices = R.block_matrices(state, 0)
    for name in ("patch_embed", "qkv", "o", "gate_up", "down"):
        assert w[name].shape == tuple(matrices[name].shape), name
        assert np.array_equal(w[name], matrices[name].float().numpy()), name
    for src, dst in (("layers.0.norm1.weight", "n1"), ("layers.0.norm2.weight", "n2"),
                     ("layers.0.q_norm.weight", "qkn"), ("layers.0.k_norm.weight", "knn")):
        assert np.array_equal(w[dst], state[src].float().numpy()), dst
    assert np.array_equal(model["bias"], state["video_embedder.bias"].float().numpy())
    assert not np.array_equal(w["qkn"], w["knn"])  # (the checkpoint's two gammas differ: the pair matters)

    with torch.device("meta"):
        time_mlp = torch.nn.Sequential(torch.nn.Linear(256, P.D_MODEL), torch.nn.SiLU(),
                                       torch.nn.Linear(P.D_MODEL, P.D_MODEL))
        shared = torch.nn.Linear(P.D_MODEL, P.MOD_SLOTS * P.D_MODEL)
    time_mlp.load_state_dict({f"0.{k}": state[f"time_embedding.0.{k}"] for k in ("weight", "bias")}
                             | {f"2.{k}": state[f"time_embedding.2.{k}"] for k in ("weight", "bias")}, assign=True)
    shared.load_state_dict({k: state[f"shared_block_modulation.{k}"] for k in ("weight", "bias")}, assign=True)
    freq = 10000 ** (-torch.arange(128, dtype=torch.float64) / 128)
    phase = torch.tensor([0.5], dtype=torch.float64)[:, None] * freq
    emb = torch.cat((phase.cos(), phase.sin()), -1).float().to(torch.bfloat16)
    with torch.no_grad():
        time_t = time_mlp(emb).float().to(torch.bfloat16)
        mod_t = shared(time_t).reshape(1, P.MOD_SLOTS, P.D_MODEL)
    delta = float(np.abs(model["mod"] - mod_t[0].float().numpy()).max())  # (fp32 accumulation order: sub-ULP)
    assert delta <= 1e-3, delta
    assert _cos(model["mod"], mod_t[0].float().numpy()) >= 0.99999
    print(f"  real_weights: five projections/norm gammas/bias equal the checkpoint, [q|k] distinct,"
          f" modulation max|delta| {delta:.2e} (|mod| mean {np.abs(model['mod']).mean():.3f})")


def test_the_synthetic_default_path_is_unchanged() -> None:
    """The synthetic default path is untouched: `MossImage.pack`'s blob at seed 11 keeps ab5dd05's sha256 (the real
    loader and the chain's additions changed no byte), and its weights dict carries no bias."""
    _, blob = MC.pack(MC.weights(11)["w"])
    assert len(blob) == 130_940_928
    assert hashlib.sha256(blob).hexdigest() == SYNTHETIC_SHA
    assert "bias" not in MC.weights(11)
    print(f"  synthetic seed-11 image: {len(blob):,} B, sha256 {SYNTHETIC_SHA[:16]} (unchanged)")


# ---- layer 0 on the NPU: the seven segments + the chunk attention -----------------------------------------------

def test_the_real_layer_zero_segments_and_the_chunk_attention() -> None:
    """The real layer-0 block on the device (chunk attention): each segment against the torch block on the device's
    own input stream (rel-L2 <= 2e-2, cos >= 0.999), the block's output against the block's own forward, then the
    segments' ms (dispatch and step, medians of five passes)."""
    path = _checkpoint()
    state = _state(path)
    model = MC.real_weights(path, 0, timestep=0.5)
    ref = _Reference(state, model["mod"])
    x = _latents()

    chain = MC.Chain.from_checkpoint(path, 0, attention="chunk")
    dev = chain.run(x=MC.x_panels(x))
    h1 = _rows(dev["H1"], P.D_MODEL)
    h2 = MC.values(dev["H2"], P.D_MODEL)
    q3 = _rows(dev["Q3"], 3 * P.D_MODEL)
    q3b = MC.values(dev["Q3b"], P.D_MODEL)
    h3 = _rows(dev["H3"], P.D_MODEL)
    h4 = MC.values(dev["H4"], P.D_MODEL)
    gu = MC.values(dev["GU"], P.F_MODEL)
    h5 = _rows(dev["H5"], P.D_MODEL)

    print("\nB2: the real layer-0 segments (rel-L2 / cos against the torch block on the segment's own input)")
    _report("patch_embed", h1, ref.patch_embed(x))
    _report("norm1", h2, ref.norm1(h1))
    _report("qkv", q3, ref.qkv(h2))
    _report("attention", chain.o_rows, ref.attention(q3))
    _report("o", h3, ref.o(q3b, h1))
    _report("norm2", h4, ref.norm2(h3))
    _report("gate_up", gu, ref.gate_up(h4))
    _report("down", h5, ref.down(gu, h3))
    print("\nB2: the block's output (the whole torch block forward on the device's stream)")
    _report("block(out)", h5, ref.block_out(h1))
    assert np.isfinite(h5).all()

    timed = chain.run(x=MC.x_panels(x), timing=5)
    ms = timed["ms"]
    total = sum(ms[n]["step"] for n in chain.SEGMENTS)
    print("\nB2: the block's ms (median of five passes; dispatch: the ELF call, step: + hand-off + read-back)")
    for name in chain.SEGMENTS:
        print(f"  {name:12s} dispatch {ms[name]['dispatch']:8.3f} ms  step {ms[name]['step']:8.3f} ms")
    print(f"  {'total':12s} step {total:.3f} ms (8 dispatches; the attention {ms['attention']['step']:.3f} ms)")
    print(f"  ({LAYERS} blocks at this block: {LAYERS * total / 1e3:.3f} s per forward)")


# ---- the 42 blocks on the real weights -----------------------------------------------------------------------------

def test_the_real_forty_two_layers_forward() -> None:
    """The 42 blocks with the checkpoint's own weights, the host only swapping each layer's image bytes and its four
    gammas (`Chain.set_layer`): one forward of a synthetic 512-token chunk, the stream finite, and the pass's total ms
    (the chain's own per-segment timers summed over the 42 passes; the host's weight swaps measured separately)."""
    path = _checkpoint()
    x = _latents()
    chain = MC.Chain.from_checkpoint(path, 0, attention="chunk")

    def pass_ms(ch: MC.Chain) -> float:
        steps = [r[0] for runs in ch.ms.values() for r in runs] + [r[0] for r in ch.attn_ms]
        return float(sum(steps) * 1e3)

    out = chain.run(x=MC.x_panels(x), record=True)  # (layer 0's image was loaded with the build)
    total = pass_ms(chain)
    stream = _rows(out["H5"], P.D_MODEL)
    print("\nB2: the 42 real blocks' one forward (the pass's segments; the swap is the host's)")
    print(f"  layer  0: pass {total:7.3f} ms  |stream| max {np.abs(stream).max():7.3f}")
    assert np.isfinite(stream).all(), "layer 0's stream"
    loads = []
    for layer in range(1, LAYERS):
        t0 = time.perf_counter()
        chain.set_layer(layer, path)
        loads.append(time.perf_counter() - t0)
        out = chain.run(stream=stream, record=True)
        one = pass_ms(chain)
        total += one
        stream = _rows(out["H5"], P.D_MODEL)
        print(f"  layer {layer:2d}: pass {one:7.3f} ms, the swap {loads[-1] * 1e3:7.1f} ms,"
              f" |stream| max {np.abs(stream).max():7.3f}")
        assert np.isfinite(stream).all(), f"layer {layer}'s stream"
    print(f"  total: {total:.3f} ms over {LAYERS} passes ({total / LAYERS:.3f} ms a layer);"
          f" the host's 41 swaps {np.sum(loads) * 1e3:.0f} ms; out finite")
