"""The DiT's weights as the standard pipeline loads them: the virtual GGUF, the images' ``WeightBuffer`` contract and
the packed bytes against `moss_image.from_file`'s (the checkpoint's real shards).

The non-slow tests are the image's arithmetic (no checkpoint): the blob's layout, the images' sizes and the packer's
row maps (the qkv's ``q | k | v`` rows, the gate up's 8-row ``[gate | hidden]`` interleave). The slow ones are the real
checkpoint's bytes: every layer's image against `from_file`'s (sha256, the same 130 940 928 B) and the blob's read-back
into the BOs.
"""
from __future__ import annotations

import gc
import hashlib
import os
import time

import numpy as np
import pytest

from artlite import hf_model
from artlite.model_config import model_path
from models.moss_image import moss_image as MI
from models.moss_image import moss_pipeline as MP
from models.moss_image import moss_plan as P
from models.moss_image import moss_weights as MW

CKPT = "MOSS_IMAGE_CKPT"
DEFAULT_CKPT = model_path("OpenMOSS-Team/MOSS-Image-SFT/transformer")


def _checkpoint() -> str:
    """The exported transformer directory (skip: not downloaded here)."""
    path = os.path.expanduser(os.environ.get(CKPT, DEFAULT_CKPT))
    if not os.path.isdir(path):
        pytest.skip(f"no MOSS-Image DiT checkpoint at {path}")
    return path


def _image_bytes(w: MW.PackedWeights, layer: int) -> np.ndarray:
    """A layer's single-image bytes (the `from_file` layout) from the segment BOs and the patch embed."""
    img = MI.MossImage()
    out = np.zeros(img.size, np.uint8)
    for name in MW.SEGMENTS:
        bo, off = w.at(name, layer)
        at, size = img.at(name)
        out[at:at + size] = bo.map()[off:off + size]
    at, size = img.at("patch_embed")
    out[at:at + size] = w.patch
    return out


# ---- the image's arithmetic (no checkpoint) --------------------------------------------------------------------------


def test_the_blob_layout_is_the_images_bytes() -> None:
    """The blob's segments and patch embed: the image's bytes in order, the header alone more, and the images'
    ``nbytes`` (the ``WeightBuffer`` contract)."""
    img = MI.MossImage()
    img.verify()
    assert img.nbytes == img.size == 130_940_928
    patch = MI.MossImage().at("patch_embed")[1]
    assert patch == 3_538_944
    offsets, patch_at, total = MW._layout(img, P.LAYERS)
    assert total == MW.HEADER + MI.model_bytes() == MW.HEADER + 5_354_422_272
    at = MW.HEADER
    for name, shards in MW.SHARDS:
        per = -(-P.LAYERS // shards)
        for shard in range(shards):
            n = min(P.LAYERS, (shard + 1) * per) - shard * per
            assert offsets[(name, shard)] == (at, n * img.at(name)[1])
            at += n * img.at(name)[1]
    assert patch_at == (at, patch) and at + patch == total


@pytest.mark.skipif(not os.path.isdir(os.path.expanduser(os.environ.get(CKPT, DEFAULT_CKPT))),
                    reason="no MOSS-Image DiT checkpoint")
def test_the_checkpoint_opens_as_the_moss_image_gguf() -> None:
    """``open_weights`` on the DiT directory: architecture ``moss_image``, the 463 tensors at their GGUF names, the
    image's projections bf16."""
    path = _checkpoint()
    assert hf_model.architecture(path) == MI.GGUF_ARCH
    gguf = MI.open_checkpoint(path)
    assert len(gguf.tensor_info) == 463
    for name in ("layers.0.proj.q.weight", "video_embedder.weight", "layers.41.proj.ffn_down.weight"):
        g = gguf.tensor(MI.gguf_name(name))
        assert g.qtype == "BF16" and g.raw.dtype == np.uint16 and g.raw.shape == (g.rows, g.cols)
    assert gguf.meta[f"{MI.GGUF_ARCH}.block_count"] == P.LAYERS
    cp = MW.Checkpoint(path)
    assert cp.layers == P.LAYERS


# ---- the checkpoint's bytes (slow) -----------------------------------------------------------------------------------


@pytest.mark.slow
def test_the_packed_image_is_the_from_file_bytes() -> None:
    """The new pipeline's bytes against `from_file`'s, every layer: sha256 equal, 130 940 928 B a layer (the qkv, o,
    gate up and down segments and the patch embed), and the pack's seconds."""
    path = _checkpoint()
    t0 = time.perf_counter()
    w = MW.PackedWeights(path, cache_blob=False)
    w.join()
    pack = time.perf_counter() - t0
    shas = []
    for layer in range(P.LAYERS):
        new = _image_bytes(w, layer)
        assert new.size == 130_940_928
        shas.append(hashlib.sha256(new).hexdigest())
    del w, new  # (the BOs go before the old arm's f32 matrices take their peak)
    gc.collect()
    for layer in range(P.LAYERS):
        _, old = MI.from_file(path, layer)
        assert len(old) == 130_940_928
        assert hashlib.sha256(np.frombuffer(old, np.uint8)).hexdigest() == shas[layer], layer
        del old
    print(f"\n  42 layers: pack {pack:.2f} s, 4.98 GiB, sha256 equal a layer ({shas[0][:16]} ... {shas[-1][:16]})")


@pytest.mark.slow
def test_the_blob_is_read_back_into_the_bos() -> None:
    """The first pack writes the blob; a later load reads it into the same BOs: the same bytes, and the blob's read
    seconds against the pack's."""
    path = _checkpoint()
    t0 = time.perf_counter()
    w = MW.PackedWeights(path, cache_blob=True)
    w.join()
    first = time.perf_counter() - t0
    assert w.blob is not None and os.path.isfile(w.blob.file)
    sha = [hashlib.sha256(_image_bytes(w, layer)).hexdigest() for layer in (0, 21, 41)]
    file = w.blob.file
    del w  # (a second pack's BOs would hold 10.7 GB)
    gc.collect()
    t0 = time.perf_counter()
    r = MW.PackedWeights(path, cache_blob=True)
    r.wait()
    hit = time.perf_counter() - t0
    assert r.blob is not None and r.blob.valid
    assert [hashlib.sha256(_image_bytes(r, layer)).hexdigest() for layer in (0, 21, 41)] == sha
    print(f"\n  pack + blob write {first:.2f} s; blob hit {hit:.2f} s (read_file's 5.35 GB + the BOs' flush): "
          f"{os.path.getsize(file):,} B")


@pytest.mark.slow
def test_the_pipeline_loads_through_the_pack() -> None:
    """The pipeline's default chain path on the pack: its preloaded bytes are the weight segments' BOs, and one
    sampling step's two branches (the chain on the sharded BOs) is finite."""
    path = _checkpoint()
    pipe = MP.ImagePipeline(path, height=512, width=512, steps=1, vae="cpu")
    assert pipe.chain is not None and pipe.chain.sharded_pre is not None
    assert pipe.preload_bytes() == P.LAYERS * sum(MI.MossImage().at(n)[1] for n in MW.SEGMENTS)
    pos = np.random.default_rng(1).normal(0, 1, (8, 4096)).astype(np.float32)
    neg = np.random.default_rng(2).normal(0, 1, (8, 4096)).astype(np.float32)
    t0 = time.perf_counter()
    latents, timings = pipe.sample(pos, neg, seed=3)
    dt = time.perf_counter() - t0
    assert latents.shape == (1, 128, 32, 32) and np.isfinite(latents).all()
    print(f"\n  pipeline: {pipe.preload_bytes() / 1e9:.2f} GB in the BOs; one step x 2 branches {dt:.2f} s "
          f"(a forward {timings['step0.cond_ms']:.0f} / {timings['step0.uncond_ms']:.0f} ms)")
    pipe.release_dit()
