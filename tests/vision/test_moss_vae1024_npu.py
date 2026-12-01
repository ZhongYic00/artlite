"""MOSS-Image's VAE decoder at 1024 x 1024 (``models.moss_image.vae``: the levels' chain 128 / 256 / 512 / 1024): the host
side's layouts, the whole decode against the official CPU decoder, the timings.

Slow (it builds the dispatch, ~7.8 GiB of DDR images): ``pytest tests/vision/test_moss_vae1024_npu.py --run-slow``; the
reference is the same as the 512 px test's (``tests/vision/moss_vae.py``, diffusers' ``AutoencoderKLFlux2`` fp32 in
``MOSS_IMAGE_VAE``'s python).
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
pytestmark = pytest.mark.slow  # (--run-slow; a whole build and a decode)


def _env(name: str) -> str:
    return os.environ.get(name, "")


def _dir() -> str:
    path = str(VAE_DIR)
    if not os.path.isfile(os.path.join(path, vae.FILE)):
        pytest.skip(f"{path}: not present")
    return path


def test_layouts_1024() -> None:
    """The 1024 level's packers: every stored layout carries the decoder's channels through ``dtensor_bytes`` /
``read_model``'s inverse within bf16's rounding (the level's bands, 512 of a quarter row, 4 tiles of 64)."""
    for C, H in ((96, 1024), (3, 1024)):
        lv, ch = vae.LEVELS[H], vae.chans(C)
        t, P, ct = DTensor(lv, ch.P, "x"), ch.P, L.ct_bytes(64)
        x = np.random.default_rng(1).standard_normal((1, C, H, H)).astype(np.float32)
        raw = vae.dtensor_bytes(t, x, ch).reshape(lv.nb, COLS, P // 80, lv.ntile, ct)
        v = np.ascontiguousarray(raw[..., :64 * 160]).view(bfloat16)
        y = v.reshape(lv.nb, COLS, P // 80, lv.ntile, 8, 10, 8, 8).transpose(1, 0, 3, 4, 6, 2, 5, 7)
        vals = y.astype(np.float32).reshape(COLS, -1, P)
        want = ch.pad(np.asarray(vae.tokens(x, lv), np.float32).transpose(2, 0, 1)).transpose(1, 2, 0).reshape(COLS, -1, P)
        err = np.linalg.norm(vals - want) / np.linalg.norm(want)
        assert err < 4e-3, (C, H, err)  # (bf16's rounding of the C tiles)
        r = np.flatnonzero(ch.m() >= 0)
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
    return vae.NpuVae(_dir(), npu, height=1024)


def test_decode(decoder: vae.NpuVae, npu: VisionDevice) -> None:
    """One 1024 x 1024 decode against the official CPU decoder: rel-L2 < 2e-2 / PSNR >= 35 dB, the same again (no state
    leaks), the program's size, the milliseconds."""
    vae_python = _env("MOSS_IMAGE_VAE")
    if not (vae_python and os.path.isfile(vae_python)):
        pytest.skip("MOSS_IMAGE_VAE: a python with torch and diffusers (tests/vision/moss_vae.py's docstring)")
    lat = np.random.default_rng(0).standard_normal((1, 128, 64, 64)).astype(np.float32)
    with tempfile.TemporaryDirectory() as tmp:
        np.save(os.path.join(tmp, "lat.npy"), lat)
        subprocess.run([vae_python, "tests/vision/moss_vae.py", os.path.join(tmp, "lat.npy"),
                        os.path.join(tmp, "ref.png"), "--height", "1024", "--width", "1024",
                        "--npz", os.path.join(tmp, "ref.npy")], check=True)
        ref = np.load(os.path.join(tmp, "ref.npy")).astype(np.float64)
    t0 = time.perf_counter()
    out = decoder(lat)
    t = time.perf_counter() - t0
    err = float(np.linalg.norm(out - ref) / np.linalg.norm(ref))
    psnr = float(10 * np.log10(1.0 / np.mean((out - ref) ** 2)))
    np.testing.assert_array_equal(decoder(lat), out)  # (the same again: no state leaks)
    print(f"\nrel-L2 {err:.3e}  PSNR {psnr:.1f} dB  first decode {t * 1e3:.0f} ms")
    if decoder.dec is not None:
        ddr = sum(n for _, n in npu.layout()["buffers"])
        print(f"program {decoder.dec.program.words.nbytes / 1e6:.1f} MB words, {len(npu.names())} DDR images, "
              f"{ddr / 2**30:.2f} GiB")
    assert err < 2e-2 or psnr >= 35, (err, psnr)


def test_timing(decoder: vae.NpuVae) -> None:
    """One dispatch's milliseconds (1024 x 1024), median of 5."""
    lat = np.random.default_rng(2).standard_normal((1, 128, 64, 64)).astype(np.float32)
    decoder(lat)
    times = []
    for _ in range(5):
        t0 = time.perf_counter()
        decoder(lat)
        times.append(time.perf_counter() - t0)
    med = float(np.median(times)) * 1e3
    print(f"\n{med:.1f} ms / image (1024 x 1024): {', '.join(f'{t * 1e3:.1f}' for t in times)}")
    assert med < 5000
