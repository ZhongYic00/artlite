"""MOSS-Image's sampling on the NPU: the joint sequence's 42-block pass, the CFG branches, and the official Euler.

The official pipeline (`pipeline_moss_image.py`) draws one sample per prompt: text encoder -> text projection ->
`cat(video, text)` -> 42 blocks -> head -> the latents, denoised by `MOSSImageScheduler` at CFG 3.0 with the negative
branch's block 22 skipped (two forwards a step), the initial noise fp32, the Euler update fp32, the VAE fp32.

Here the pass is `Chain`'s: the video rows (the patch embed's C, the video embedder's bias added) and the text rows
(`moss_stream.TextProjection`) are one token stream of ``T`` rows, the attention one chunk over all of it with the
branch's real rows as ``valid`` (the text padded to a 64-row multiple, whose rows are masked keys and dropped
outputs); every layer's weights go into the chain's W buffers before its pass (`Chain.preload`'s bytes), the step's
modulation into its side buffer. The head reads the video rows only.

The DiT's path is a switch: ``block="chain"`` (the default) is `Chain`'s seven segments and the attention host-dispatched
per layer; ``block="m2"`` is `moss_block.Block`'s one dispatch a layer, the stream and the intermediate buffers staying on
the device and every layer's weights a byte offset of the preloaded BOs. The numbers of both are the same arithmetic in
the same order (the m2a and walk gates compare them byte for byte).

The sequence is the model's: one chunk of ``H/16 * W/16`` video rows plus the text's — the attention's cache is the
whole chunk; its designs hold 64-query passes, 64 of them (4096 rows), and its prep's G fill takes a shim tile's 16
BDs at 2048 rows: a 1024 x 1024 frame's 4096 video rows and the text's 64 run as two attention parts, 2048 and 2112
(``moss_attn_chunk.parts``), and the prep in three chunks, 2048, 2048 and the text's 64 (``prep_chunks``), each a
dispatch of the block's program. This pipeline draws 512 x 512 (`T` 1088 with 64 text rows) and 1024 x 1024 (`T` 4160),
whose latents the NPU decoder does not decode yet (its levels end at 512: ``vae="cpu"`` there).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from . import moss_attn_chunk as CA
from . import moss_block as MB
from . import moss_chain as MC
from . import moss_image as MI
from . import moss_plan as P
from . import moss_stream as ST

Progress = Callable[[int, dict[str, float]], None]  # (a sampling step's index and the timings so far)

STEPS = 4  # (the official's bar for a few-step run; 50 is its default)
GUIDANCE = 3.0
SKIP_LAYERS = (22,)  # (the negative branch's skipped block, zero-based)
SHIFT = 5.0  # (the scheduler config's shift)
TRAINING_SHIFT = 1.0
TOTAL_TIMESTEPS = 1000
VAE_DIR = str(Path.home() / ".artlite/models/OpenMOSS-Team/MOSS-Image-SFT/vae")


# ---- the scheduler (the official MOSSImageScheduler -> FlowMatchEulerDiscreteScheduler, fp32 numpy) ----------------

def sigma_grid(count: int, shift: float, total: int = TOTAL_TIMESTEPS) -> np.ndarray:
    """``grid``: the shifted, evenly spaced training-time sigmas (the training project's V2 schedule)."""
    lower = shift / (total + shift - 1)
    values = np.linspace(1.0, lower, count, dtype=np.float64)
    return shift * values / (1.0 + (shift - 1.0) * values)


def sigmas(steps: int, shift: float = SHIFT, training_shift: float = TRAINING_SHIFT,
           total: int = TOTAL_TIMESTEPS) -> np.ndarray:
    """The scheduler's sigmas for ``steps`` (`MOSSImageScheduler.set_timesteps`): the requested grid snapped to the
    training grid's nearest values, consecutive duplicates dropped, then the Euler's last sigma 0."""
    want = sigma_grid(steps, shift)
    training = sigma_grid(total, training_shift)[::-1]  # (ascending: 0 .. 1)
    upper = np.clip(np.searchsorted(training, want), 0, total - 1)
    lower = np.maximum(upper - 1, 0)
    nearest = np.where(np.abs(want - training[lower]) <= np.abs(training[upper] - want), lower, upper)
    snapped = training[nearest]
    keep = np.r_[True, snapped[1:] != snapped[:-1]]  # (``unique_consecutive``: the order kept, as the scheduler's)
    return np.concatenate((snapped[keep], [0.0]))


def timesteps(sigmas_: np.ndarray, total: int = TOTAL_TIMESTEPS) -> np.ndarray:
    """The scheduler's timesteps (the sigmas without the last, times the training steps)."""
    return sigmas_[:-1] * total


def euler(latents: np.ndarray, velocity: np.ndarray, sigma: float, sigma_next: float) -> np.ndarray:
    """One Euler step of the flow: ``x + (sigma_next - sigma) v``, fp32."""
    return latents + (sigma_next - sigma) * velocity


# ---- the frame and the latents ---------------------------------------------------------------------------------------

def patchify(latents: np.ndarray, height: int, width: int) -> np.ndarray:
    """The DiT's input rows: a frame's latent (1, 128, H, W) -> (H*W, 128), the model's flatten(2).transpose(1, 2)."""
    c = latents.shape[1]
    assert latents.shape == (1, c, height // ST.LATENT, width // ST.LATENT), latents.shape
    return np.ascontiguousarray(latents[0].reshape(c, -1).T)


def unpatchify(rows: np.ndarray, height: int, width: int) -> np.ndarray:
    """The head's rows back to the VAE's latent: (H*W, 128) -> (1, 128, H, W) (the model's sample transpose/reshape)."""
    h, w = height // ST.LATENT, width // ST.LATENT
    return rows.T.reshape(1, -1, h, w)


# ---- the pipeline ----------------------------------------------------------------------------------------------------

class ImagePipeline:
    """The DiT's joint pass and the sampling loop: text rows in, the latents out; ``vae``: what decodes them.

    ``vae="cpu"`` (the default) leaves the latents to the official CPU decoder (``tests/vision/moss_vae.py`` in an
    environment with torch, as the first image's run did); ``vae="npu"`` decodes them in this process with
    ``models.moss.vae.NpuVae`` on a ``VisionDevice`` (the pipeline's own, shared by every decode; the DiT's segments
    run on their ``artlite.Device`` contexts, so this is a second context)."""

    def __init__(self, path: str, *, height: int = 512, width: int = 512, steps: int = STEPS,
                 guidance: float = GUIDANCE, skip_layers: tuple[int, ...] = SKIP_LAYERS, text_pad: int = 64,
                 timestep: float = 0.5, preload: bool = True, vae: str = "cpu", vae_dir: str | None = None,
                 block: str = "chain", npu: object | None = None) -> None:
        """``text_pad``: the text rows the joint sequence carries (a 64-row multiple, the attention's cache group); a
        longer prompt needs a rebuild. ``preload``: every layer's bytes (``block="chain"``: in host memory, 5.5 GB;
        ``block="m2"``: in the weight segments' BOs, 5.35 GB). ``block``: the DiT's path: "chain" (the seven segments'
        host-dispatched chain, the default) or "m2" (``moss_block``'s one dispatch a layer). ``vae``: "cpu"
        (the latents are decoded out of process, the reference) or "npu" (``load_vae`` / ``decode``). ``npu``: a device
        the decoder runs on instead of the pipeline's own (tests restore one)."""
        self.path = path
        self.height, self.width = height, width
        self.video = ST.image_tokens(height, width)
        assert text_pad % 64 == 0 and text_pad > 0, text_pad
        self.text_pad = text_pad
        self.tokens = self.video + text_pad  # (the joint sequence's rows)
        self.parts = CA.parts(self.tokens, self.video)  # (the attention's: 4096 rows a design, the prep's 2048 a chunk)
        assert sum(self.parts) == self.tokens and all(p <= CA.PREP_TOKENS for p in self.parts), self.parts
        self.steps, self.guidance, self.skip_layers = steps, guidance, tuple(skip_layers)
        assert vae in ("cpu", "npu"), vae
        self.vae = vae
        self.vae_dir = vae_dir or VAE_DIR
        self.npu = npu  # (the VAE's VisionDevice: made at the first ``load_vae`` unless given)
        self._decoder = None  # (models.moss.vae.NpuVae)
        self.model = MC.real_weights(path, 0, timestep)
        self.text = ST.TextProjection(path)
        self.head = ST.Head(path)
        assert block in ("chain", "m2"), block
        self.block = block
        self.m2 = None  # (``moss_block.Block`` when block="m2")
        self.chain = None  # (``moss_chain.Chain`` when block="chain")
        if block == "m2":
            self.m2 = MB.Block(self.tokens, model=self.model, image=MI.from_file(path, 0), parts=self.parts)
            if preload:
                self.m2.preload_sharded(path)
        else:
            assert self.tokens <= CA.PREP_TOKENS, (  # (the chain's attention is one chunk, one dispatch)
                self.tokens, "block='chain': the chunk attention's one-dispatch path holds 2048 rows; 'm2' does more")
            self.chain = MC.Chain(self.tokens, attention="chunk", model=self.model,
                                  image=MI.from_file(path, 0))
            if preload:
                self.chain.preload(path)
        self.timings: dict[str, float] = {}
        self._last_ms = 0.0  # (the m2 forward's wall ms)
        self._last_layers = 0.0  # (its layers' dispatches' sum)

    # ---- one branch's forward

    def forward(self, latents: np.ndarray, text_rows: np.ndarray, valid: int, mod: np.ndarray,
                head_mod: np.ndarray, *, skip_layers: tuple[int, ...] = (), record: bool = True) -> np.ndarray:
        """One forward of the whole DiT on the current latents (1, 128, H, W) and the branch's text rows (``valid``
        real rows of the joint stream): the velocity, bf16 values as (H*W, 128) fp32. ``mod`` (6, D_MODEL) and
        ``head_mod`` (2, D_MODEL) the step's modulation."""
        if self.m2 is not None:
            return self._forward_m2(latents, text_rows, valid, mod, head_mod, skip_layers=skip_layers, record=record)
        chain = self.chain
        chain.set_step(mod)
        chain.valid = valid
        chain.angles = ST.joint_angles(self.height, self.width, valid - self.video, self.tokens)
        chain._record = record
        chain.ms = {}
        chain.attn_ms = []
        x128 = np.zeros((self.tokens, P.PATCH_EMBED.K), np.float32)  # (the video rows' latents; the text's are no input)
        x128[:self.video] = patchify(latents, self.height, self.width)
        stream = chain.embed(MC.x_panels(x128))
        stream[self.video:] = text_rows[:self.tokens - self.video]  # (the text rows; the padding zero)
        for layer in range(P.LAYERS):
            chain.load_layer(layer)
            if layer in skip_layers:
                continue
            out = chain._pass(None, stream=stream)
            stream = np.asarray(out["H5"], np.float32).reshape(self.tokens, P.D_MODEL)
        return self.head(stream[:self.video], head_mod)

    def _forward_m2(self, latents: np.ndarray, text_rows: np.ndarray, valid: int, mod: np.ndarray,
                    head_mod: np.ndarray, *, skip_layers: tuple[int, ...], record: bool) -> np.ndarray:
        """One forward on ``moss_block``'s path: the patch embed, then each layer's one dispatch (the stream stays in
        the device's ``H5`` / ``H1b`` buffers; nothing is copied between a layer's segments), the head on the host."""
        blk = self.m2
        t0 = time.perf_counter()
        blk.set_step(mod)  # (the norms' folds and the gates for every layer)
        blk.set_branch(valid, ST.joint_angles(self.height, self.width, valid - self.video, self.tokens))
        x128 = np.zeros((self.tokens, P.PATCH_EMBED.K), np.float32)  # (the video rows' latents; the text's are no input)
        x128[:self.video] = patchify(latents, self.height, self.width)
        stream = blk.embed(MC.x_panels(x128))
        stream[self.video:] = text_rows[:self.tokens - self.video]  # (the text rows; the padding zero)
        blk.write_stream(stream)
        blk.ms = []
        for layer in range(P.LAYERS):
            if layer in skip_layers:
                continue
            blk.run_layer(layer, timing=record)
        rows = np.asarray(blk.read_h5(), np.float32).reshape(self.tokens, P.D_MODEL)
        velocity = self.head(rows[:self.video], head_mod)
        self._last_ms = (time.perf_counter() - t0) * 1e3
        self._last_layers = float(sum(blk.ms) * 1e3)
        return velocity

    # ---- the sampling loop

    def sample(self, positive: np.ndarray, negative: np.ndarray, *, seed: int = 0, latents: np.ndarray | None = None,
               progress: Progress | None = None) -> tuple[np.ndarray, dict[str, float]]:
        """The images' latents: ``positive`` / ``negative`` the text encoder's rows (S, 4096, bf16 values) of the two
        CFG branches. Returns the VAE's latent (1, 128, H, W) fp32 and the measured seconds per part."""
        h, w = self.height // ST.LATENT, self.width // ST.LATENT
        pos_len, neg_len = len(positive), len(negative)
        assert max(pos_len, neg_len) <= self.text_pad, (pos_len, neg_len, self.text_pad)
        pos_rows = self._text_rows(positive, pos_len)
        neg_rows = self._text_rows(negative, neg_len)
        sigmas_ = sigmas(self.steps)
        times = timesteps(sigmas_)
        if latents is None:
            latents = np.random.default_rng(seed).standard_normal((1, ST.LATENT_CHANNELS, h, w)).astype(np.float32)
        t = {}
        t0 = time.perf_counter()
        for i, timestep in enumerate(times):
            ts = time.perf_counter()
            mod = MC.step_modulation(self.path, float(timestep))
            head_mod = MC.head_modulation(self.path, float(timestep))
            cond = self.forward(latents, pos_rows, self.video + pos_len, mod, head_mod)
            t[f"step{i}.cond_ms"] = self.pass_ms()
            uncond = self.forward(latents, neg_rows, self.video + neg_len, mod, head_mod,
                                  skip_layers=self.skip_layers)
            t[f"step{i}.uncond_ms"] = self.pass_ms()
            # (the CFG combination fp32, as the official: the positive and negative predictions, then the Euler)
            velocity = unpatchify(uncond + self.guidance * (cond - uncond), self.height, self.width)
            latents = euler(latents, velocity, float(sigmas_[i]), float(sigmas_[i + 1]))
            t[f"step{i}"] = time.perf_counter() - ts
            if progress is not None:
                progress(i, t)
        t["sampling"] = time.perf_counter() - t0
        return latents, t

    def _text_rows(self, hidden: np.ndarray, length: int) -> np.ndarray:
        """The branch's text rows (``text_pad``, D_MODEL): the text projection of its ``length`` real rows, then zeros."""
        rows = np.zeros((self.text_pad, P.D_MODEL), np.float32)
        if length:
            angles = ST.joint_angles(self.height, self.width, length, self.video + length)[self.video:]
            rows[:length] = self.text(np.asarray(hidden, np.float32)[:length], angles[:length])
        return rows

    # ---- the VAE

    def load_vae(self) -> float:
        """The NPU decoder on the pipeline's ``VisionDevice`` (one device for every decode; made here unless the
        constructor was given one): its build and weights' load, in seconds."""
        if self.vae != "npu":
            raise RuntimeError(f"vae={self.vae!r}: the CPU decoder is the reference out of process "
                               f"(tests/vision/moss_vae.py); build the pipeline with vae='npu'")
        t0 = time.perf_counter()
        if self._decoder is None:
            from models.moss import vae as V

            if self.npu is None:
                from .device import VisionDevice

                self.npu = VisionDevice()
                self.npu.warm()
            self._decoder = V.NpuVae(self.vae_dir, self.npu)
        dt = time.perf_counter() - t0
        self.timings["vae_load"] = dt
        return dt

    def decode(self, latents: np.ndarray, *, out_png: str | None = None) -> np.ndarray:
        """The pipeline's latents (1, 128, H / 16, W / 16) -> the image (1, 3, H, W) fp32 in [0, 1] on the NPU (one
        dispatch of ``models.moss.vae``: the BatchNorm undone and the 2 x 2 patch unpacked by its host side); the PNG
        written at ``out_png``, and the decode's seconds in ``timings["vae_decode"]``."""
        if self.vae != "npu":
            raise RuntimeError(f"vae={self.vae!r}: the CPU decoder is the reference out of process "
                               f"(tests/vision/moss_vae.py); build the pipeline with vae='npu'")
        self.load_vae()
        t0 = time.perf_counter()
        image = self._decoder(np.asarray(latents, np.float32))
        dt = time.perf_counter() - t0
        self.timings["vae_decode"] = dt
        if out_png:
            from PIL import Image

            pixels = (image[0].transpose(1, 2, 0) * 255.0).round().astype(np.uint8)
            Image.fromarray(pixels).save(out_png)
        return image

    # ---- the measured pass

    def pass_ms(self) -> float:
        """The last forward's ms: its segments' step times summed (chain), or the wall time of ``_forward_m2``."""
        if self.m2 is not None:
            return self._last_ms
        steps = [r[0] for runs in self.chain.ms.values() for r in runs] + [r[0] for r in self.chain.attn_ms]
        return float(sum(steps) * 1e3)

    def preload_bytes(self) -> int:
        """Every layer's bytes as the pipeline holds them (host memory: chain; the weight segments' BOs: m2, whose
        ``Sharded.bytes`` is their sum)."""
        if self.m2 is not None:
            return self.m2.pre.bytes if self.m2.pre is not None else 0
        return self.chain.blobs.bytes if self.chain.blobs is not None else 0
