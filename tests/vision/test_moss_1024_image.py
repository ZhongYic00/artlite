"""MOSS-Image's first 1024 x 1024 image: the DiT's 42 blocks (CFG Euler) and the VAE decoder's 1024 levels in one
process, the image of the same prompt / seed / steps as the 512 px one (``test_moss_full_npu``), its PSNR against the
CPU decoder's.

The joint chunk is 4096 video rows + 64 text rows (`T` 4160): the DiT's attention runs it as its parts
(``moss_attn_chunk.parts``: 2048, 2048, 64). The device runs one context for the DiT's segments and one for the VAE
(``VisionDevice``); the DiT is released before the VAE's build (its 5 GiB of weights and the 1024 decoder's 7.8 GiB
of DDR images do not both fit one process: ``ImagePipeline.release_dit``).

    MOSS_IMAGE_TEXT   a directory with text_pos.npy / text_neg.npy (the text encoder's output rows)
    MOSS_IMAGE_OUT    the directory the latents, the image and the report are written to
    MOSS_IMAGE_REF    a CPU decode (.npy) of the same latents (the PSNR gate; made out of process, see below)
    MOSS_IMAGE_VAE    a python with torch and diffusers (tests/vision/moss_vae.py): the CPU decode at 1024 x 1024,
                      made here when MOSS_IMAGE_REF is not given
    MOSS_IMAGE_STEPS  the sampling steps (default 8)
    MOSS_IMAGE_BLOCK  the DiT's path: "m2" (the default, ``moss_block``'s one dispatch a layer) or "chain"
    MOSS_IMAGE_TEXT_S the text encoder's seconds (the rows are another process': the report carries them)

It skips when the checkpoint, the text rows or the VAE's directory are absent; the PSNR is skipped (the image's run
still is not) when neither MOSS_IMAGE_REF nor MOSS_IMAGE_VAE is given. Slow: the preload (135 s), the 8 steps (two
branches each, 138 s), the VAE's build and decode, and the CPU reference.
"""
from __future__ import annotations

import json
import os
import subprocess
import time

import numpy as np
import pytest

from artlite.model_config import model_path
from models.moss_image import moss_pipeline as MP

from .test_moss_stream import _checkpoint

pytestmark = pytest.mark.slow

SIZE = 1024
TEXT_PAD = 64
VAE_DIR = model_path("OpenMOSS-Team/MOSS-Image-SFT/vae")
PROMPT = "A red apple on a wooden table, soft daylight, photorealistic"


def _env(name: str) -> str:
    return os.path.expanduser(os.environ.get(name, ""))


def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return float("inf") if mse == 0.0 else float(10 * np.log10(1.0 / mse))


def test_the_1024_image() -> None:
    """The DiT's 8 steps at 1024 x 1024, the DiT released, then the NPU's VAE at 1024: the PNG, the seconds per part,
    and PSNR >= 35 dB against the CPU decoder's when its decode is at hand."""
    path = _checkpoint()
    text = _env("MOSS_IMAGE_TEXT")
    out = _env("MOSS_IMAGE_OUT")
    ref_npy = _env("MOSS_IMAGE_REF")
    vae_python = _env("MOSS_IMAGE_VAE")
    if not text or not os.path.isdir(text):
        pytest.skip("MOSS_IMAGE_TEXT: no text encoder rows (text_pos.npy / text_neg.npy)")
    if not out:
        pytest.skip("MOSS_IMAGE_OUT: no output directory")
    if not os.path.isdir(VAE_DIR):
        pytest.skip(f"{VAE_DIR}: the VAE's directory is absent")
    steps = int(os.environ.get("MOSS_IMAGE_STEPS", "8"))
    block = os.environ.get("MOSS_IMAGE_BLOCK", "m2")
    text_s = float(os.environ.get("MOSS_IMAGE_TEXT_S", "0"))
    pos = np.load(os.path.join(text, "text_pos.npy"))
    neg = np.load(os.path.join(text, "text_neg.npy"))
    print(f"\n1024 x 1024: {steps} steps, CFG {MP.GUIDANCE}, negative skips {MP.SKIP_LAYERS}; block {block}; "
          f"text rows {pos.shape} / {neg.shape}")
    t0 = time.perf_counter()
    pipe = MP.ImagePipeline(path, height=SIZE, width=SIZE, steps=steps, text_pad=TEXT_PAD, vae="npu",
                            vae_dir=VAE_DIR, block=block)
    t_pre = time.perf_counter() - t0
    print(f"  pipeline: {t_pre:.1f} s (preloaded {pipe.preload_bytes() / 2**30:.2f} GiB), joint {pipe.tokens} tokens "
          f"as the attention's parts {pipe.parts}")
    t0 = time.perf_counter()
    latents, timings = pipe.sample(pos, neg, seed=42)
    t_sample = time.perf_counter() - t0
    assert np.isfinite(latents).all()
    per_step = ("cfg",) if block == "cfg" else ("cond", "uncond")
    forwards = [timings[f"step{i}.{b}_ms"] for i in range(steps) for b in per_step]
    os.makedirs(out, exist_ok=True)
    latents_file = os.path.join(out, "latents_1024.npy")
    np.save(latents_file, latents)
    print(f"  sampling: {t_sample:.2f} s ({steps} steps x {len(per_step)} forward(s)); a forward "
          f"{np.median(forwards):.1f} ms")
    if block in ("m2", "cfg"):
        print(f"  m2: a forward's layers {pipe._last_layers:.1f} ms of its {pipe._last_ms:.1f}")
    pipe.release_dit()  # (the DiT's weights out before the VAE's 7.8 GiB of images: one scope holds one of them)
    t_vae_load = pipe.load_vae()
    image = pipe.decode(latents, out_png=os.path.join(out, "first.png"))
    t_vae = pipe.timings["vae_decode"]
    print(f"  VAE: build {t_vae_load:.1f} s; decode {t_vae * 1e3:.1f} ms; NPU device {type(pipe.npu).__name__}")
    assert image.shape == (1, 3, SIZE, SIZE), image.shape
    psnr = None
    if ref_npy:
        ref = np.load(ref_npy).astype(np.float32)
    elif vae_python and os.path.isfile(vae_python):
        ref_file = os.path.join(out, "first_cpu.npy")
        subprocess.run([vae_python, os.path.join(os.path.dirname(__file__), "moss_vae.py"), latents_file,
                        os.path.join(out, "first_cpu.png"), "--height", str(SIZE), "--width", str(SIZE),
                        "--npz", ref_file], check=True)
        ref = np.load(ref_file).astype(np.float32)
    else:
        ref = None
        print("  PSNR: MOSS_IMAGE_REF / MOSS_IMAGE_VAE absent (the decode's gate skipped)")
    if ref is not None:
        assert ref.shape == image.shape, (ref.shape, image.shape)
        psnr = _psnr(image, ref)
        print(f"  PSNR vs the CPU decoder: {psnr:.2f} dB")
        assert psnr >= 35.0, psnr
    report = {"prompt": PROMPT, "size": SIZE, "steps": steps, "seed": 42, "block": block,
              "preload_s": t_pre, "sampling_s": t_sample, "forward_ms": float(np.median(forwards)),
              "vae_build_s": t_vae_load, "vae_s": t_vae, "text_s": text_s,
              "per_image_s": t_sample + t_vae, "psnr_db": psnr,
              "latents": latents_file, "png": os.path.join(out, "first.png")}
    with open(os.path.join(out, "first.json"), "w") as f:
        json.dump(report, f, indent=1)
    print(f"  one image: {t_sample + t_vae:.2f} s + text {text_s:.2f}; the preload once {t_pre:.1f} s; "
          f"PNG {report['png']}")
