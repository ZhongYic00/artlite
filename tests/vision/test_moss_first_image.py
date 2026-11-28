"""The first real image: the joint DiT on the checkpoint's 42 blocks, CFG Euler at the official schedule, the VAE.

The text encoder is `models.qwen35`'s (the 9B GGUF on the NPU: `Qwen.outputs` gives the prompt's output-normed rows):
this test takes its rows from the environment, so that the image's run is one process per device context.

    MOSS_IMAGE_TEXT  a directory with text_pos.npy (S, 4096) and text_neg.npy, the two CFG branches' rows
    MOSS_IMAGE_OUT   the directory the latents, the image's array and the report are written to
    MOSS_IMAGE_VAE   a python with torch and diffusers (``tests/vision/moss_vae.py``; see its docstring)
    MOSS_IMAGE_STEPS the sampling steps (default 4; the official's default is 50, its snap to the training grid
                     leaves 4 steps a coarse schedule)

It skips when the checkpoint, the rows, or the VAE's environment are absent. The measured seconds per part (the
preload's, each forward's, the sampling's and the VAE's) are printed as the report.
"""
from __future__ import annotations

import json
import os
import subprocess
import time

import numpy as np
import pytest

from artlite.vision import moss_image as MI
from artlite.vision import moss_pipeline as MP

from .test_moss_stream import _checkpoint

pytestmark = pytest.mark.slow

SIZE = 512  # (1024 x 1024 needs 4096 video rows: the attention's design holds a chunk of 4096 tokens, text included)
TEXT_PAD = 64


def _env(name: str) -> str:
    return os.path.expanduser(os.environ.get(name, ""))


def test_the_first_image() -> None:
    """The pipeline's one image: the text rows -> the 42 blocks per step and branch -> the latents -> the VAE -> PNG."""
    path = _checkpoint()
    text = _env("MOSS_IMAGE_TEXT")
    out = _env("MOSS_IMAGE_OUT")
    vae_python = _env("MOSS_IMAGE_VAE")
    if not text or not os.path.isdir(text):
        pytest.skip("MOSS_IMAGE_TEXT: no text encoder rows (a directory with text_pos.npy / text_neg.npy)")
    if not out:
        pytest.skip("MOSS_IMAGE_OUT: no output directory")
    if not vae_python or not os.path.isfile(vae_python):
        pytest.skip("MOSS_IMAGE_VAE: no python with torch and diffusers for the VAE")
    steps = int(os.environ.get("MOSS_IMAGE_STEPS", "4"))
    pos = np.load(os.path.join(text, "text_pos.npy"))
    neg = np.load(os.path.join(text, "text_neg.npy"))
    print(f"\nfirst image: {SIZE} x {SIZE}, {steps} steps, CFG {MP.GUIDANCE}, negative skips {MP.SKIP_LAYERS}; "
          f"text rows {pos.shape} / {neg.shape}")
    t0 = time.perf_counter()
    pipe = MP.ImagePipeline(path, height=SIZE, width=SIZE, steps=steps, text_pad=TEXT_PAD)
    t_pre = time.perf_counter() - t0
    bytes_ = pipe.chain.blobs.bytes if pipe.chain.blobs is not None else 0
    print(f"  pipeline: {t_pre:.1f} s (preloaded {bytes_ / 2**30:.2f} GiB of images), joint {pipe.tokens} tokens "
          f"({pipe.video} video + {TEXT_PAD} text)")
    t0 = time.perf_counter()
    latents, timings = pipe.sample(pos, neg, seed=42)
    t_sample = time.perf_counter() - t0
    assert np.isfinite(latents).all()
    os.makedirs(out, exist_ok=True)
    np.save(os.path.join(out, "latents.npy"), latents)
    forwards = [timings[f"step{i}.{b}_ms"] for i in range(steps) for b in ("cond", "uncond")]
    print(f"  sampling: {t_sample:.2f} s ({steps} steps x 2 branches); a forward "
          f"{np.median(forwards):.1f} ms (42 blocks, the attention included)")
    t0 = time.perf_counter()
    image = os.path.join(out, "first.png")
    subprocess.run([vae_python, os.path.join(os.path.dirname(__file__), "moss_vae.py"),
                    os.path.join(out, "latents.npy"), image, "--height", str(SIZE), "--width", str(SIZE),
                    "--npz", os.path.join(out, "first.npy")], check=True)
    t_vae = time.perf_counter() - t0
    report = {"size": SIZE, "steps": steps, "text_rows": [list(pos.shape), list(neg.shape)],
              "preload_s": t_pre, "sampling_s": t_sample, "forward_ms": float(np.median(forwards)),
              "vae_s": t_vae, "per_image_s": t_pre + t_sample + t_vae, "png": image}
    with open(os.path.join(out, "report.json"), "w") as f:
        json.dump(report, f, indent=1)
    print(f"  VAE: {t_vae:.2f} s; one image in {report['per_image_s']:.1f} s (the preload once, "
          f"{t_sample + t_vae:.1f} s with it held); PNG {image}")
    print(f"  latents {latents.shape}, |latents| mean {np.abs(latents).mean():.4f}, "
          f"the head's 128 channels' rows {MI.model_bytes() / 2**30:.2f} GiB of weights streamed")
