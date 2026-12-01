"""`models.moss_image.moss_stream` and `moss_pipeline`'s host parts: the text projection and the head against the
checkpoint's own torch modules (bf16, the official arithmetic), the step's modulations, and the scheduler's sigmas.

The checkpoint is the exported transformer directory (``model_path("OpenMOSS-Team/MOSS-Image-SFT/transformer")``,
MOSS_IMAGE_CKPT): the checkpoint tests skip when it is absent. The scheduler's numbers are pinned (the official
``MOSSImageScheduler`` -> ``FlowMatchEulerDiscreteScheduler`` on the snapped training grid; a change of the snap or
the order breaks the pin rather than passing silently).
"""
from __future__ import annotations

import os

import numpy as np
import pytest
import torch

from artlite.model_config import model_path
from artlite.vision import adaln
from models.moss_image import moss_chain as MC
from models.moss_image import moss_pipeline as MP
from models.moss_image import moss_plan as P
from models.moss_image import moss_stream as ST

from . import moss_ref as R

CKPT = os.environ.get("MOSS_IMAGE_CKPT", model_path("OpenMOSS-Team/MOSS-Image-SFT/transformer"))
SHARDS = tuple(f"diffusion_pytorch_model-0000{i}-of-00003.safetensors" for i in (1, 2, 3))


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


@pytest.mark.slow
def test_the_text_projection_is_the_official_one() -> None:
    """The text projection (4096 -> 3072 and the two blocks) against the vendored ``_TextProjection`` with the
    checkpoint's tensors: 23 text rows of the real last hidden's magnitudes, the joint rope's text slice."""
    path = _checkpoint()
    state = R.read_checkpoint(path, names=ST.TEXT_NAMES + ST.BLOCK_NAMES)
    ref = R._TextProjection(ST.TEXT_DIM, P.D_MODEL, ST.TEXT_FFN, ST.HEADS).to(torch.bfloat16).eval()
    ref.load_state_dict({k.removeprefix("text_embedder."): v for k, v in state.items()}, strict=True)
    for p in ref.parameters():
        p.requires_grad_(False)
    rows = 23
    hidden = adaln.bf(np.random.default_rng(3).normal(0, 1.4, (rows, ST.TEXT_DIM)))
    angles = adaln.rope_angles(2, 2, rows)[4:]  # (a 2 x 2 frame's rope: the text rows' 64 phases)
    rope = R._RoPE(ST.HD, 1e4)(2, 2, rows, torch.device("cpu"))[:, 4:]
    with torch.no_grad():
        want = ref(torch.from_numpy(hidden).to(torch.bfloat16)[None], rope.to(torch.bfloat16))
    got = ST.TextProjection(path)(hidden, angles)
    cos = _cos(got, want[0].float().numpy())
    print(f"  text projection: cos {cos:.6f}, max|d| {float(np.abs(got - want[0].float().numpy()).max()):.3f}")
    assert got.shape == (rows, P.D_MODEL)
    assert cos >= 0.9995, cos


@pytest.mark.slow
def test_the_head_is_the_official_one() -> None:
    """The head (the final RMSNorm, the step's head modulation and the 3072 -> 128 Linear) against the official
    modules with the checkpoint's tensors, at a timestep of the sampling loop."""
    path = _checkpoint()
    head = ST.Head(path)
    t = MC.head_modulation(path, 500.0)
    gamma = R.read_checkpoint(path, names=("final_norm_video.weight",))["final_norm_video.weight"]
    lin = torch.nn.Linear(P.D_MODEL, ST.LATENT_CHANNELS, bias=False).to(torch.bfloat16)
    lin.load_state_dict({"weight": R.read_checkpoint(path, names=("final_linear_video.weight",))[
        "final_linear_video.weight"]})
    norm = R._RMSNorm(P.D_MODEL).to(torch.bfloat16)
    norm.load_state_dict({"weight": gamma})
    rows = 16
    x = adaln.bf(np.random.default_rng(5).normal(0, 1, (rows, P.D_MODEL)))
    hm = torch.from_numpy(np.ascontiguousarray(t)).to(torch.bfloat16)
    with torch.no_grad():
        y = norm(torch.from_numpy(x).to(torch.bfloat16))
        y = y * (1 + hm[1][None]) + hm[0][None]
        want = lin(y)
    got = head(x, t)
    cos = _cos(got, want.float().numpy())
    print(f"  head: cos {cos:.6f} (latents {tuple(got.shape)})")
    assert got.shape == (rows, ST.LATENT_CHANNELS)
    assert cos >= 0.9999, cos


@pytest.mark.slow
def test_the_step_modulations_are_the_officials() -> None:
    """``step_modulation`` and ``head_modulation``: the time MLP of the checkpoint then its two Linears, as the
    vendored model's own modules compute the step's ``mod`` and ``head`` (bf16)."""
    path = _checkpoint()
    state = R.read_checkpoint(path, names=("time_embedding.0.weight", "time_embedding.0.bias",
                                           "time_embedding.2.weight", "time_embedding.2.bias",
                                           "shared_block_modulation.weight", "shared_block_modulation.bias",
                                           "video_head_modulation.weight", "video_head_modulation.bias"))
    with torch.device("meta"):
        time_mlp = torch.nn.Sequential(torch.nn.Linear(256, P.D_MODEL), torch.nn.SiLU(),
                                       torch.nn.Linear(P.D_MODEL, P.D_MODEL))
        shared = torch.nn.Linear(P.D_MODEL, P.MOD_SLOTS * P.D_MODEL)
        vhead = torch.nn.Linear(P.D_MODEL, 2 * P.D_MODEL)
    time_mlp.load_state_dict({f"0.{k}": state[f"time_embedding.0.{k}"] for k in ("weight", "bias")}
                             | {f"2.{k}": state[f"time_embedding.2.{k}"] for k in ("weight", "bias")}, assign=True)
    shared.load_state_dict({k: state[f"shared_block_modulation.{k}"] for k in ("weight", "bias")}, assign=True)
    vhead.load_state_dict({k: state[f"video_head_modulation.{k}"] for k in ("weight", "bias")}, assign=True)
    for m in (time_mlp, shared, vhead):
        m.to(torch.bfloat16)
    freq = 10000 ** (-torch.arange(128, dtype=torch.float64) / 128)
    phase = torch.tensor([500.0], dtype=torch.float64)[:, None] * freq
    emb = torch.cat((phase.cos(), phase.sin()), -1).float().to(torch.bfloat16)
    with torch.no_grad():
        time = time_mlp(emb).float().to(torch.bfloat16)
        mod_t = shared(time).reshape(P.MOD_SLOTS, P.D_MODEL)
        head_t = vhead(time).reshape(2, P.D_MODEL)
    mod = MC.step_modulation(path, 500.0)
    head = MC.head_modulation(path, 500.0)
    print(f"  modulation cos {_cos(mod, mod_t.float().numpy()):.6f}, head cos "
          f"{_cos(head, head_t.float().numpy()):.6f}")
    assert _cos(mod, mod_t.float().numpy()) >= 0.99999
    assert _cos(head, head_t.float().numpy()) >= 0.99999


def test_the_scheduler_sigmas_are_the_official_ones() -> None:
    """The snapped sigmas and timesteps, pinned (the official ``MOSSImageScheduler``: shift 5, the training grid's
    nearest values in order, then the terminal 0), and the Euler step's arithmetic."""
    want = {1: [1.0, 0.0],
            4: [1.0, 0.91, 0.717, 0.024, 0.0],
            8: [1.0, 0.968, 0.926, 0.871, 0.791, 0.671, 0.463, 0.024, 0.0]}
    for steps, values in want.items():
        sig = MP.sigmas(steps)
        assert sig.shape == (steps + 1,)
        assert np.allclose(sig, values, atol=5e-4), (steps, sig)
        times = MP.timesteps(sig)
        assert np.allclose(times, np.asarray(values[:-1]) * 1000, rtol=0, atol=0.5), (steps, times)
        assert sig[0] == 1.0 and sig[-1] == 0.0
    # (the denoising order is descending: a sorted schedule would lift the noise again)
    assert (np.diff(MP.sigmas(8)) < 0).all()
    lat = np.random.default_rng(0).standard_normal((1, 4, 2, 2)).astype(np.float32)
    v = np.ones_like(lat)
    sig = MP.sigmas(4)
    assert np.allclose(MP.euler(lat, v, float(sig[0]), float(sig[1])), lat + (sig[1] - sig[0]) * v)
    print(f"  sigmas pinned: 1 {MP.sigmas(1)}; 4 {MP.sigmas(4)}; 8 {MP.sigmas(8)}")


def test_the_joint_angles_are_the_official_rope_rows() -> None:
    """The joint sequence's phases: the video rows turn on (f = the text length, h, w) and the text rows on f alone;
    the padded text rows continue the f axis (their queries and keys are masked)."""
    angles = ST.joint_angles(512, 512, 24, 1088)
    assert angles.shape == (1088, 64)
    ref = adaln.rope_angles(32, 32, 24)  # (the same frame with the text's 24 rows)
    assert np.array_equal(angles[:1024 + 24], ref)
    # (the two schemes: the video rows' f slot is the text length; a text row's is its index)
    assert np.allclose(angles[1024:1048, 16:32], np.arange(24)[:, None] * (1.0 / 1e4 ** (np.arange(16) / 16)))
    assert np.allclose(angles[:1024, 16:32], angles[0, 16:32])  # (every video row the same f = 24)
    assert np.allclose(angles[1024 + 24:, :16], 0.0) and np.allclose(angles[1024 + 24:, 32:], 0.0)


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
