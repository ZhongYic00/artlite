"""MOSS-Image's VAE decoder (``models.moss_image.vae``) on the NPU: the design's layouts (host side), the whole decode
against the official CPU decoder and the timings.

The decode's reference is the official one: ``tests/vision/moss_vae.py`` -- diffusers' ``AutoencoderKLFlux2`` in an
environment that has torch and diffusers (``MOSS_IMAGE_VAE``: the python of that environment; see that file's
docstring). It is the same reference the pipeline's first image is gated with, so the NPU's image is compared with
diffusers' fp32 decode of the same latents, not with a second implementation of the decoder.

Slow (it builds the dispatch): ``pytest tests/vision/test_moss_vae_npu.py``.
"""

from __future__ import annotations

import os
import subprocess
import tempfile
import time

import numpy as np
import pytest
from ml_dtypes import bfloat16

from artlite.model_config import model_path
from artlite.operators.design import COLS
from artlite.vision import layout as L
from artlite.vision.device import VisionDevice
from artlite.vision.layers import DTensor
from models.moss_image import vae

VAE_DIR = model_path("OpenMOSS-Team/MOSS-Image-SFT/vae")


def _env(name: str) -> str:
    return os.environ.get(name, "")


def _dir() -> str:
    path = str(VAE_DIR)
    if not os.path.isfile(os.path.join(path, vae.FILE)):
        pytest.skip(f"{path}: not present")
    return path


def test_layouts() -> None:
    """The C tiles' packers: every level's stored layout carries the decoder's channels (the 96-channel level's zeros
    dropped) through ``dtensor_bytes`` / ``read_model``'s inverse within bf16's rounding."""
    for C, H in ((384, 64), (384, 128), (384, 256), (192, 256), (192, 512), (96, 512), (3, 512)):
        lv, ch = vae.LEVELS[H], vae.chans(C)
        t, P, ct = DTensor(lv, ch.P, "x"), ch.P, L.ct_bytes(64)
        x = np.random.default_rng(1).standard_normal((1, C, H, H)).astype(np.float32)
        raw = vae.dtensor_bytes(t, x, ch).reshape(lv.nb, COLS, P // 80, lv.ntile, ct)
        v = np.ascontiguousarray(raw[..., :64 * 160]).view(bfloat16)
        y = v.reshape(lv.nb, COLS, P // 80, lv.ntile, 8, 10, 8, 8).transpose(1, 0, 3, 4, 6, 2, 5, 7)
        vals = y.astype(np.float32).reshape(COLS, -1, P)
        want = ch.pad(np.asarray(vae.tokens(x, lv), np.float32).transpose(2, 0, 1)).transpose(1, 2, 0).reshape(COLS, -1, P)
        err = np.linalg.norm(vals.astype(np.float32) - want) / np.linalg.norm(want)
        assert err < 4e-3, (C, H, err)  # (bf16's rounding of the C tiles)
        r = np.flatnonzero(ch.model >= 0)
        got = vae.from_tokens(vals[..., ch.phys()[r]], lv)
        ref = vae.from_tokens(np.asarray(vae.tokens(x, lv), np.float32), lv)
        err = np.linalg.norm(got - ref) / np.linalg.norm(ref)
        assert err < 4e-3, (C, H, err)


@pytest.fixture(scope="module")
def npu() -> VisionDevice:
    dev = VisionDevice()
    dev.warm()
    return dev


@pytest.fixture(scope="module")
def decoder(npu: VisionDevice) -> vae.NpuVae:
    return vae.NpuVae(_dir(), npu)


def test_decode(decoder: vae.NpuVae, npu: VisionDevice) -> None:
    """One decode of the pipeline's latents against the official CPU decoder: rel-L2 < 2e-2 / PSNR >= 35 dB  (the
    decoder runs bf16 / bfp16: ``force_upcast``'s fp32 is the CPU's), and the same again (no state leaks); the
    per-image milliseconds."""
    vae_python = _env("MOSS_IMAGE_VAE")
    if not (vae_python and os.path.isfile(vae_python)):
        pytest.skip("MOSS_IMAGE_VAE: a python with torch and diffusers (tests/vision/moss_vae.py's docstring)")
    lat = np.random.default_rng(0).standard_normal((1, 128, 32, 32)).astype(np.float32)
    with tempfile.TemporaryDirectory() as tmp:
        np.save(os.path.join(tmp, "lat.npy"), lat)
        subprocess.run([vae_python, "tests/vision/moss_vae.py", os.path.join(tmp, "lat.npy"),
                        os.path.join(tmp, "ref.png"), "--height", "512", "--width", "512",
                        "--npz", os.path.join(tmp, "ref.npy")], check=True)
        ref = np.load(os.path.join(tmp, "ref.npy")).astype(np.float64)
    out = decoder(lat)
    err = float(np.linalg.norm(out - ref) / np.linalg.norm(ref))
    psnr = float(10 * np.log10(1.0 / np.mean((out - ref) ** 2)))
    np.testing.assert_array_equal(decoder(lat), out)  # (the same again: no state leaks)
    print(f"\nrel-L2 {err:.3e}  PSNR {psnr:.1f} dB")
    assert err < 2e-2 or psnr >= 35, (err, psnr)


def test_timing(decoder: vae.NpuVae) -> None:
    """One dispatch's milliseconds (512 x 512), median of 7."""
    lat = np.random.default_rng(2).standard_normal((1, 128, 32, 32)).astype(np.float32)
    decoder(lat)
    times = []
    for _ in range(7):
        t0 = time.perf_counter()
        decoder(lat)
        times.append(time.perf_counter() - t0)
    med = float(np.median(times)) * 1e3
    print(f"\n{med:.1f} ms / image (512 x 512): {', '.join(f'{t * 1e3:.1f}' for t in times)}")
    assert med < 2000
