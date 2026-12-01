"""The real MOSS-Image DiT against the vendored torch reference (`moss_ref`): the checkpoint's tensors -> the block's
padded BFP16 image byte for byte (an independent reader + packer as the reference), the official block's situ order
checked on real weights, and the full 42-block model's small forward (2 x 2 latents, 8 text tokens).

The checkpoint is the exported transformer directory (``model_path("OpenMOSS-Team/MOSS-Image-SFT/transformer")``,
override with MOSS_IMAGE_CKPT): the slow tests skip when it is absent. The synthetic default path's bytes are pinned,
so any change of `MossImage`'s layout breaks that test rather than passing silently.
"""
from __future__ import annotations

import hashlib
import os

import numpy as np
import pytest
import torch
from ml_dtypes import bfloat16 as mlbf

from artlite.model_config import model_path
from artlite.operators import bfp16
from artlite.vision import adaln
from models.moss_image import dit_chain as C
from models.moss_image import moss_chain as MC
from models.moss_image import moss_image as MI
from models.moss_image import moss_plan as P

from . import moss_ref as R

CKPT = os.environ.get("MOSS_IMAGE_CKPT", model_path("OpenMOSS-Team/MOSS-Image-SFT/transformer"))
SHARDS = tuple(f"diffusion_pytorch_model-0000{i}-of-00003.safetensors" for i in (1, 2, 3))
LAYER = "layers.0.proj."
WEIGHT_NAMES = ("video_embedder.weight", LAYER + "q.weight", LAYER + "k.weight", LAYER + "v.weight",
                LAYER + "o.weight", LAYER + "ffn_up_gate.weight", LAYER + "ffn_down.weight")
BLOCK_NAMES = tuple(LAYER + n for n in ("q.weight", "k.weight", "v.weight", "o.weight", "ffn_up_gate.weight",
                                        "ffn_down.weight")) + tuple(LAYER.removesuffix("proj.") + n for n in
                                                                 ("norm1.weight", "norm2.weight", "q_norm.weight",
                                                                  "k_norm.weight"))


def _checkpoint() -> str:
    """The exported transformer directory, with its three shards (skip: not downloaded here)."""
    if not os.path.isdir(CKPT):
        pytest.skip(f"no MOSS-Image DiT checkpoint at {CKPT}")
    missing = [s for s in SHARDS if not os.path.isfile(os.path.join(CKPT, s))]
    if missing:
        pytest.skip(f"checkpoint shards not finished: {', '.join(missing)} (.incomplete?)")
    return CKPT


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    a, b = (np.asarray(x, np.float64).ravel() for x in (a, b))
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def _tile(blob: bytes, img: MI.MossImage, p: P.Projection, c: int, rt: int, kc: int) -> np.ndarray:
    """The image's tile (column c, 8-row tile rt, K chunk kc) decoded back to (8, KC) float32."""
    off, _ = img.at(p.name)
    at = off + ((c * p.row_tiles + rt) * p.k_chunks + kc) * MI.TILE_BYTES
    tile = np.frombuffer(blob[at:at + MI.TILE_BYTES], np.uint8).view(mlbf)
    return np.asarray(bfp16.from_panels(tile, P.ROWT, P.KC), np.float32)


def _tile_want(m: np.ndarray, p: P.Projection, c: int, rt: int, kc: int) -> np.ndarray:
    """The model's (8, KC) slice the tile stands for (the padding zero)."""
    out = np.zeros((P.ROWT, P.KC), np.float32)
    rows = slice(c * p.n_per_col + P.ROWT * rt, c * p.n_per_col + P.ROWT * (rt + 1))
    cols = slice(kc * P.KC, min((kc + 1) * P.KC, p.K))
    out[:, :cols.stop - cols.start] = np.asarray(m[rows, cols], np.float32)
    return out


# ---- the synthetic default path (a pin of the bytes) -----------------------------------------------------------------

def test_the_synthetic_image_bytes_are_unchanged() -> None:
    """`moss_chain`'s synthetic block at seed 11 packed by `MossImage`: the exact blob (sha256) of ab5dd05's packer
    (the real loader added no change to the layout: the same 130 940 928 bytes)."""
    img, blob = MC.pack(MC.weights(11)["w"])
    assert img.size == len(blob) == 130_940_928
    assert hashlib.sha256(blob).hexdigest() == "fdf566ff43baba14ad2f2bd9a4e3f2d74a6d858dca06425d8b540df0197f316b"


# ---- the mapping and the image format --------------------------------------------------------------------------------

def test_the_mapping_reassembles_the_official_halves() -> None:
    """`moss_ref.block_matrices`' row orders: qkv = q | k | v, gate_up = the official fused Linear's first half
    (hidden) in the odd 8-row blocks and its second half (gate) in the even ones (the GEMM's situ epilogue reads the
    first block as g)."""
    dim, ffn = 64, 64
    torch.manual_seed(0)
    state = {
        "video_embedder.weight": torch.randn(dim, 8),
        LAYER + "q.weight": torch.randn(dim, dim),
        LAYER + "k.weight": torch.randn(dim, dim),
        LAYER + "v.weight": torch.randn(dim, dim),
        LAYER + "o.weight": torch.randn(dim, dim),
        LAYER + "ffn_up_gate.weight": torch.randn(2 * ffn, dim),
        LAYER + "ffn_down.weight": torch.randn(dim, ffn),
    }
    m = R.block_matrices(state, 0, dim=dim, ffn=ffn)
    want_qkv = torch.cat([state[LAYER + n + ".weight"] for n in ("q", "k", "v")], 0)
    assert torch.equal(m["qkv"], want_qkv)
    fused = state[LAYER + "ffn_up_gate.weight"]
    hidden, gate = fused[:ffn], fused[ffn:]
    blocks = ffn // P.ROWT
    pairs = m["gate_up"].view(blocks, 2, P.ROWT, dim)
    assert torch.equal(pairs[:, 0], gate.view(blocks, P.ROWT, dim))
    assert torch.equal(pairs[:, 1], hidden.view(blocks, P.ROWT, dim))
    assert torch.equal(m["o"], state[LAYER + "o.weight"])
    assert torch.equal(m["down"], state[LAYER + "ffn_down.weight"])
    assert torch.equal(m["patch_embed"], state["video_embedder.weight"])


def test_the_reference_packer_is_the_image_format() -> None:
    """`moss_ref._tile_bytes` (the independent BFP16 encoder) on random, wide-exponent and zero tiles equals
    `artlite.operators.bfp16.to_panels`: 8-row 1024-column panels of 9-byte blocks."""
    rng = np.random.default_rng(3)
    tiles = [rng.normal(0, 0.02, (P.ROWT, P.KC)).astype(np.float32),
             (rng.normal(0, 0.02, (P.ROWT, P.KC)) * np.logspace(0, -8, P.KC)[None, :]).astype(np.float32),
             np.zeros((P.ROWT, P.KC), np.float32)]
    for tile in tiles:
        assert R._tile_bytes(tile) == np.asarray(bfp16.to_panels(tile)).tobytes()


# ---- the vendored torch model: a small forward ----------------------------------------------------------------------

def _small_model() -> R.MOSSImageTransformer:
    torch.manual_seed(7)
    model = R.MOSSImageTransformer(dim=64, ffn_dim=128, num_heads=8, num_layers=2, text_dim=32, freq_dim=16,
                                   latent_channels=8)
    return model.to(torch.bfloat16).eval()


def test_the_torch_reference_small_forward_and_the_mask() -> None:
    """The vendored model's forward on 2 x 2 latents (4 video tokens + text): the output shape/dtype, and that a batch's
    per-sample mask (a shorter second prompt, padded) leaves the rows equal to each sample's own forward."""
    model = _small_model()
    hidden = torch.randn(2, 8, 2, 2).to(torch.bfloat16)
    text = torch.randn(2, 6, 32).to(torch.bfloat16)
    mask = torch.zeros(2, 6, dtype=torch.bool)
    mask[0, :6] = mask[1, :4] = True
    with torch.no_grad():
        batched = model(hidden, torch.tensor(0.5), text, mask).sample
        one = model(hidden[:1], torch.tensor(0.5), text[:1, :6]).sample
        two = model(hidden[1:], torch.tensor(0.5), text[1:, :4]).sample
    assert batched.shape == (2, 8, 2, 2) and torch.isfinite(batched).all()
    assert torch.equal(batched[0], one[0]) and torch.equal(batched[1], two[0])
    print(f"  torch reference: 2 layers, dim 64 -> {tuple(batched.shape)} {batched.dtype}, mask-equal True")


# ---- the real checkpoint: the image, byte for byte -------------------------------------------------------------------

@pytest.mark.slow
def test_the_real_checkpoint_packs_to_the_reference_image() -> None:
    """The checkpoint's layer 0 -> `MossImage.from_file`'s bytes against a torch-derived, independently packed image:
    the matrices element-equal (bf16 -> fp32 exact, no rounding), the whole 130 940 928-byte blob byte-equal, and per
    projection the sampled tiles' BFP16 quantisation of the bf16 weights (cos, max |delta|)."""
    path = _checkpoint()
    state = R.read_checkpoint(path, names=WEIGHT_NAMES)
    ref = {k: v.float().numpy() for k, v in R.block_matrices(state, 0).items()}
    w = MI.block_weights(path, 0)
    shapes = {p.name: (p.N, p.K) for p in P.PROJECTIONS}
    for name in w:
        assert w[name].shape == ref[name].shape == shapes[name], name
        assert np.array_equal(w[name], ref[name]), name
    blob_ref = R.image_bytes(ref)
    img, blob = MI.from_file(path, 0)
    assert img.size == len(blob) == len(blob_ref) == MI.MossImage().size == 130_940_928
    assert blob == blob_ref  # (byte for byte; a mismatch reports the first offset)
    samples = ((0, 0, 0), (P.COLS // 2, 24, 0))
    print(f"  image bytes equal: {len(blob):,} (region offsets/sizes {img.regions})")
    for p in P.PROJECTIONS:
        off, size = img.at(p.name)
        picks = samples + ((P.COLS - 1, p.row_tiles - 1, p.k_chunks - 1),)
        worst = 1.0
        delta = 0.0
        for c, rt, kc in picks:
            got, want = _tile(blob, img, p, c, rt, kc), _tile_want(ref[p.name], p, c, rt, kc)
            assert np.array_equal(blob[off:off + size], blob_ref[off:off + size]), p.name
            worst = min(worst, _cos(got, want))
            delta = max(delta, float(np.abs(got - want).max()))
        print(f"  {p.name:11s} off {off:>9d} size {size:>9d} tiles {P.COLS * p.row_tiles * p.k_chunks:>4d} "
              f"bytes-eq True  cos(min {len(picks)} tiles) {worst:.6f}  max|delta| {delta:.2e}")


@pytest.mark.slow
def test_the_real_weights_situ_order() -> None:
    """The official block (torch, bf16) against the host chain on the image's gate_up: the loader's even = gate order
    reaches cos 0.999+; the swapped order (even = hidden) falls to the ~0.6 the a3 chain's synthetic notes measured —
    this is what pins the interleave's direction."""
    path = _checkpoint()
    state = R.read_checkpoint(path, names=BLOCK_NAMES)
    block = R._Block(P.D_MODEL, P.F_MODEL, 24).to(torch.bfloat16).eval()
    block.load_state_dict({name.removeprefix(LAYER.removesuffix("proj.")): t for name, t in state.items()},
                          strict=True)
    torch.manual_seed(0)
    tokens, text_len = 12, 8
    x = torch.randn(1, tokens, P.D_MODEL).to(torch.bfloat16)
    mod = torch.randn(1, P.MOD_SLOTS, P.D_MODEL) * 0.2
    rope = R._RoPE(P.D_MODEL // 24, 1e4)(2, 2, text_len, torch.device("cpu")).to(torch.bfloat16)
    with torch.no_grad():
        want = block(x, rope, mod)[0].float().numpy()
    w = MI.block_weights(path, 0)
    fused = np.asarray(state[LAYER + "ffn_up_gate.weight"].float().numpy(), np.float32)
    hidden, gate = fused[:P.F_MODEL], fused[P.F_MODEL:]
    swapped = np.empty_like(fused)
    for i in range(P.F_MODEL // P.ROWT):
        swapped[2 * P.ROWT * i:2 * P.ROWT * i + P.ROWT] = hidden[P.ROWT * i:P.ROWT * (i + 1)]
        swapped[(2 * i + 1) * P.ROWT:(2 * i + 2) * P.ROWT] = gate[P.ROWT * i:P.ROWT * (i + 1)]
    mod_np = mod[0].float().numpy()
    cos = {}
    for tag, gate_up in (("even=gate", w["gate_up"]), ("even=hidden", swapped)):
        cos[tag] = _cos(_host_block(dict(w, gate_up=gate_up), x, mod_np, state), want)
    print(f"  official block vs the host chain: even=gate cos {cos['even=gate']:.6f}; "
          f"even=hidden cos {cos['even=hidden']:.6f}")
    assert cos["even=gate"] >= 0.999
    assert cos["even=hidden"] < 0.9


def _host_block(weights: dict[str, np.ndarray], x: torch.Tensor, mod: np.ndarray,
                state: dict[str, torch.Tensor]) -> np.ndarray:
    """`dit_chain`'s block on the image's matrices (the device's arithmetic: BFP16 operands, bf16 out): norm 1 with
    the folded modulation, qkv -> the per-head norm + rotate-half attention -> o (+ gate + res), norm 2, gate_up,
    down (+ gate + res)."""
    name = LAYER.removesuffix("proj.")
    xf = np.asarray(x[0].float().numpy(), np.float32)
    gamma = [np.asarray(state[name + n].float().numpy(), np.float32) for n in ("norm1.weight", "norm2.weight")]
    qkn = np.asarray(state[name + "q_norm.weight"].float().numpy(), np.float32)
    angles = adaln.rope_angles(2, 2, len(x[0]) - 4)
    g1, b1 = adaln.fold(gamma[0], np.zeros(P.D_MODEL, np.float32), mod[1], mod[0])
    g2, b2 = adaln.fold(gamma[1], np.zeros(P.D_MODEL, np.float32), mod[4], mod[3])
    y1 = C.norm(xf, g1, b1)
    qkv = C.linear(weights["qkv"], y1)
    qp = C.head_prep(qkv[:, :P.D_MODEL], angles, qkn)[:, :P.D_MODEL]
    kp = C.head_prep(qkv[:, P.D_MODEL:2 * P.D_MODEL], angles, qkn)[:, :P.D_MODEL]
    o = C.attn(qp, kp, qkv[:, 2 * P.D_MODEL:])[:, :P.D_MODEL]
    h3 = adaln.gate_res(mod[2], C.linear(weights["o"], o), xf)
    y2 = C.norm(h3, g2, b2)
    gate, up = MC.deinterleave(C.linear(weights["gate_up"], y2), P.F_MODEL)  # (the deinterleave names are the a3 chain's)
    h = adaln.bf(C.situ(gate, up))  # (C.situ(hidden, gate): with the image's even = gate, this is the official situ)
    return adaln.gate_res(mod[5], C.linear(weights["down"], h), h3)


# ---- the real model: the full 42 blocks, small -----------------------------------------------------------------------

@pytest.mark.slow
def test_the_real_model_small_forward() -> None:
    """The official 42-block model with the checkpoint's bf16 tensors (torch CPU): a 2 x 2 latent patch and 8 text
    tokens -> (1, 128, 2, 2) finite (the shapes and the stack's math on real weights)."""
    path = _checkpoint()
    model = R.load_transformer(path)
    torch.manual_seed(0)
    hidden = torch.randn(1, 128, 2, 2).to(torch.bfloat16)
    text = torch.randn(1, 8, 4096).to(torch.bfloat16)
    with torch.no_grad():
        out = model(hidden, torch.tensor(0.5), text).sample
    assert out.shape == (1, 128, 2, 2) and out.dtype == torch.bfloat16
    assert torch.isfinite(out).all()
    print(f"  real 42 blocks -> {tuple(out.shape)} {out.dtype}, |out| mean {float(out.abs().mean()):.4f}")
