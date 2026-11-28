"""MOSS-Image's full-NPU image: the joint DiT's 42 blocks (CFG Euler) and the VAE decoder of ``models.moss.vae`` in
one process, the image of the same prompt / seed / steps as the first image, its PSNR against the CPU decoder's.

The text rows are `test_moss_first_image`'s (``MOSS_IMAGE_TEXT``: text_pos.npy / text_neg.npy); the device runs one
context for the DiT's segments and one for the VAE (``VisionDevice``), the VAE's decode timed apart from its build.

    MOSS_IMAGE_TEXT   a directory with text_pos.npy / text_neg.npy
    MOSS_IMAGE_OUT    the directory the latents, the image and the report are written to
    MOSS_IMAGE_VAE    a python with torch and diffusers (tests/vision/moss_vae.py), for the CPU reference
    MOSS_IMAGE_REF    a CPU decode (.npy) of the same latents instead of running it (the first image's first8.npy)
    MOSS_IMAGE_STEPS  the sampling steps (default 8)

It skips when the checkpoint, the text rows or the VAE's directory are absent. Slow: the preload (112 s), the 8 steps
(2 branches each) and the CPU reference.
"""
from __future__ import annotations

import json
import os
import subprocess
import time

import numpy as np
import pytest

from artlite.vision import moss_pipeline as MP

from .test_moss_stream import _checkpoint

pytestmark = pytest.mark.slow

SIZE = 512
TEXT_PAD = 64
PROMPT = "A red apple on a wooden table, soft daylight, photorealistic"


def _env(name: str) -> str:
    return os.path.expanduser(os.environ.get(name, ""))


def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    return float(10 * np.log10(1.0 / np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)))


def test_the_full_npu_image() -> None:
    """The DiT's 8 steps then the NPU's VAE: the PNG, the seconds per part, and PSNR >= 35 dB against the CPU's."""
    path = _checkpoint()
    text = _env("MOSS_IMAGE_TEXT")
    out = _env("MOSS_IMAGE_OUT")
    ref_npy = _env("MOSS_IMAGE_REF")
    vae_python = _env("MOSS_IMAGE_VAE")
    if not text or not os.path.isdir(text):
        pytest.skip("MOSS_IMAGE_TEXT: no text encoder rows (text_pos.npy / text_neg.npy)")
    if not out:
        pytest.skip("MOSS_IMAGE_OUT: no output directory")
    if not os.path.isdir(MP.VAE_DIR):
        pytest.skip(f"{MP.VAE_DIR}: the VAE's directory is absent")
    if not ref_npy and not (vae_python and os.path.isfile(vae_python)):
        pytest.skip("MOSS_IMAGE_VAE: no python with torch / diffusers, and MOSS_IMAGE_REF: no CPU decode")
    steps = int(os.environ.get("MOSS_IMAGE_STEPS", "8"))
    pos = np.load(os.path.join(text, "text_pos.npy"))
    neg = np.load(os.path.join(text, "text_neg.npy"))
    print(f"\nfull NPU: {SIZE} x {SIZE}, {steps} steps, CFG {MP.GUIDANCE}, negative skips {MP.SKIP_LAYERS}; "
          f"text rows {pos.shape} / {neg.shape}")
    t0 = time.perf_counter()
    pipe = MP.ImagePipeline(path, height=SIZE, width=SIZE, steps=steps, text_pad=TEXT_PAD, vae="npu")
    t_pre = time.perf_counter() - t0
    print(f"  pipeline: {t_pre:.1f} s (preloaded {pipe.chain.blobs.bytes / 2**30:.2f} GiB), joint {pipe.tokens} tokens")
    t0 = time.perf_counter()
    latents, timings = pipe.sample(pos, neg, seed=42)
    t_sample = time.perf_counter() - t0
    forwards = [timings[f"step{i}.{b}_ms"] for i in range(steps) for b in ("cond", "uncond")]
    os.makedirs(out, exist_ok=True)
    np.save(os.path.join(out, "latents_full_npu.npy"), latents)
    print(f"  sampling: {t_sample:.2f} s ({steps} steps x 2 branches); a forward {np.median(forwards):.1f} ms")
    t_vae_load = pipe.load_vae()
    image = pipe.decode(latents, out_png=os.path.join(out, "full_npu.png"))
    t_vae = pipe.timings["vae_decode"]
    print(f"  VAE: load {t_vae_load:.1f} s; decode {t_vae * 1e3:.1f} ms; NPU device {type(pipe.npu).__name__}")
    if ref_npy:
        ref = np.load(ref_npy).astype(np.float32)
    else:
        ref_file = os.path.join(out, "full_npu_cpu.npy")
        subprocess.run([vae_python, os.path.join(os.path.dirname(__file__), "moss_vae.py"),
                        os.path.join(out, "latents_full_npu.npy"), os.path.join(out, "full_npu_cpu.png"),
                        "--height", str(SIZE), "--width", str(SIZE), "--npz", ref_file], check=True)
        ref = np.load(ref_file).astype(np.float32)
    psnr = _psnr(image, ref)
    print(f"  PSNR vs the CPU decoder: {psnr:.2f} dB")
    assert psnr >= 35.0, psnr
    report = {"prompt": PROMPT, "size": SIZE, "steps": steps, "seed": 42, "preload_s": t_pre,
              "sampling_s": t_sample, "forward_ms": float(np.median(forwards)), "vae_load_s": t_vae_load,
              "vae_s": t_vae, "text_s": float(os.environ.get("MOSS_IMAGE_TEXT_S", "0")),
              "per_image_s": t_sample + t_vae, "psnr_db": psnr,
              "png": os.path.join(out, "full_npu.png")}
    with open(os.path.join(out, "full_npu.json"), "w") as f:
        json.dump(report, f, indent=1)
    print(f"  one image: {t_sample + t_vae:.2f} s + text; the preload once {t_pre:.1f} s; "
          f"PNG {report['png']}")
