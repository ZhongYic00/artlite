"""MOSS-Image's pipeline (``models.moss_image.pipeline``): the registration in ``models.PIPELINES``, the request's
sizes, and ``MossImage.txt2img``'s glue around the three networks — a fake backend's, since the real one's is a 5.3 GB
text encoder and a 4.98 GiB DiT on the NPU (the slow gates: tests/vision/test_moss_*.py)."""

import io
import os
from collections.abc import Callable

import numpy as np
import pytest
from PIL import Image

from artlite.model_config import moss_image_dir
from models import PIPELINES, pipeline_class
from models.moss_image.pipeline import MossImage, png


def _model_dir() -> str:
    path = moss_image_dir()
    if not os.path.isfile(os.path.join(path, "model_index.json")):
        pytest.skip(f"{path}: the checkpoint is absent")
    return path


class Backend:
    """The three networks without the NPU: fixed rows, zero latents, a gradient image in [0, 1]."""

    def __init__(self) -> None:
        self.calls: list[tuple[object, ...]] = []

    def encode(self, prompt: str, negative_prompt: str) -> tuple[np.ndarray, np.ndarray]:
        self.calls.append(("encode", prompt, negative_prompt))
        return np.zeros((3, 4096), np.float32), np.ones((1, 4096), np.float32)

    def sample(self, positive: np.ndarray, negative: np.ndarray, *, steps: int, guidance: float, seed: int,
               width: int, height: int, progress: Callable[[int, int], None] | None = None) -> tuple[np.ndarray, float]:
        self.calls.append(("sample", steps, guidance, seed, width, height))
        if progress is not None:
            for i in range(steps):
                progress(i + 1, steps)
        return np.zeros((1, 128, height // 16, width // 16), np.float32), 0.5

    def decode(self, latents: np.ndarray, *, width: int, height: int) -> np.ndarray:
        self.calls.append(("decode", width, height))
        x, y = np.meshgrid(np.linspace(0, 1, width, dtype=np.float32), np.linspace(0, 1, height, dtype=np.float32))
        return np.stack([x, y, np.full_like(x, 0.5)])[np.newaxis]


def test_the_pipeline_is_registered() -> None:
    assert PIPELINES["MOSSImagePipeline"] == ("models.moss_image.pipeline", "MossImage")
    assert pipeline_class(_model_dir()) is MossImage


def test_the_request_is_a_512_or_1024_square() -> None:
    assert MossImage.sizes == (512, 1024)
    MossImage.check_request(width=512, height=512, steps=1)
    MossImage.check_request(width=1024, height=1024, steps=50)
    for width, height in ((768, 768), (512, 1024)):
        with pytest.raises(ValueError, match="only square"):
            MossImage.check_request(width=width, height=height, steps=8)
    with pytest.raises(ValueError, match="at least one"):
        MossImage.check_request(width=512, height=512, steps=0)


def test_txt2img_is_the_three_networks_and_the_png() -> None:
    backend, steps = Backend(), []
    sd = MossImage(_model_dir(), backend=backend)
    out = sd.txt2img("a red apple", negative_prompt="", steps=2, cfg_scale=3.0, sampler="euler", seed=42, width=512,
                     height=512, progress=lambda step, n: steps.append((step, n)))
    assert steps == [(1, 2), (2, 2)]
    assert backend.calls == [("encode", "a red apple", ""), ("sample", 2, 3.0, 42, 512, 512), ("decode", 512, 512)]
    assert out.pixels.shape == (512, 512, 3) and out.pixels.dtype == np.uint8
    assert out.pixels.min() == 0 and out.pixels.max() == 255
    assert out.latents.shape == (1, 128, 32, 32)
    assert out.png == png(out.pixels)
    assert np.array_equal(np.asarray(Image.open(io.BytesIO(out.png))), out.pixels)
    assert out.t_steps == 0.5 and out.t_text >= 0 and out.t_vae >= 0
