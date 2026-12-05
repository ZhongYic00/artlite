"""LFM3's sliding-window caches as rings (``LfmOverlay(wrap=)``, ``decode.attn_overlay.CacheKind.wrap``) against
linear ones, bit for bit (only the caches' addresses differ):

- decode steps of 1 .. 4 slots on the sliding-window layers across the ring's wraps (a ring of 8 groups: 512 positions,
  two chunks of 256 tokens; the window's 4 groups before a position), and a snapshot's restore after them;
- two sequences on one device (``sequences=2``: each sequence a ring of its own), alternated, and the KV buffer's bytes;
- the whole model (slow): a prompt through the prefill whose chunks start at the ring's slot 0 (the guard a copy of its
  last groups: ``mirror``) and its middle, steps across a wrap, a continuation whose window reaches back over the wrap,
  a checkpoint's restore.
"""

import numpy as np
import pytest

from artlite.gguf_model import GGUFFile
from artlite.model_config import LfmConfig, lfm3_gguf
from models.lfm.lfm import NpuLfm
from models.lfm.overlay import LfmOverlay
from models.sampling import Sampling
from models.tokenizer import BpeTokenizer

from ..common import essay
from ..model_files import require

VOCAB = 2048
WRAP = 8  # (groups: 512 positions, two chunks of 256 tokens; the sliding window's 4 groups before a position)
STEPS = (1, 4, 3, 2, 4, 4, 1, 3, 3, 2, 1, 4)  # (step sizes: every alignment to the records and their pairs)


@pytest.fixture(scope="module")
def gguf() -> GGUFFile:
    path = lfm3_gguf()
    require(path)
    return GGUFFile(path)


def _swa(g: GGUFFile) -> list[int]:
    """The file's sliding-window layers."""
    return [L for L, k in enumerate(LfmConfig.from_gguf(g).kinds) if k == "swa"]


def _run(ov: LfmOverlay, x: np.ndarray, steps: tuple[int, ...] = STEPS, p0: int = 0) -> np.ndarray:
    """The logits of every position of x, in steps of the given sizes (repeated) from p0."""
    out = np.zeros((x.shape[0], ov.vocab), np.float32)
    p, i = 0, 0
    while p < x.shape[0]:
        n = min(steps[i % len(steps)], x.shape[0] - p)
        i += 1
        out[p:p + n] = np.asarray(ov.step(x[p:p + n], p0 + p), np.float32)
        p += n
    return out


def test_lfm_ring_steps(gguf: GGUFFile) -> None:
    """Decode steps across the ring's wraps: the logits of a linear cache's, bit for bit; a snapshot taken inside the
    second turn and restored after the third's start gives them again."""
    layers = _swa(gguf)[:2]
    ids = BpeTokenizer(gguf).encode(essay("apple.txt"))[:1400]
    x = np.asarray(gguf.rows("token_embd.weight", np.asarray(ids)), np.float32)
    out = {}
    for wrap in (0, WRAP):
        ov = LfmOverlay(gguf, layers=layers, vocab=VOCAB, max_positions=2048, wrap=wrap)
        ov.load()
        out[wrap] = _run(ov, x)
        if wrap:  # (a snapshot inside the second turn, restored after the third's start)
            ov.reset()
            _run(ov, x[:600])
            snap = ov.snapshot(600)
            for p in range(600, 1100, 4):
                ov.step(x[p:p + 4], p, logits=False)
            ov.restore(snap)
            again = np.stack([np.asarray(ov.step(x[p:p + 1], p), np.float32)[0] for p in range(600, 700)])
            assert np.array_equal(again, out[wrap][600:700])
        del ov
    assert np.array_equal(out[WRAP], out[0])


def test_lfm_ring_sequences(gguf: GGUFFile) -> None:
    """Two sequences on one device (each a ring of its own, ``sequences=2``): each one's steps alone give the linear
    cache's logits, bit for bit; the ring's sliding-window caches are 8 groups a KV head, the linear ones 16."""
    layers = _swa(gguf)[:2]
    ids = BpeTokenizer(gguf).encode(essay("apple.txt"))[:700]
    x = np.asarray(gguf.rows("token_embd.weight", np.asarray(ids)), np.float32)
    xs = (x[:400], x[300:700])
    out, sizes = {}, {}
    for wrap in (0, WRAP):
        ov = LfmOverlay(gguf, layers=layers, vocab=VOCAB, max_positions=1024, sequences=2, wrap=wrap)
        sizes[wrap] = ov.sizes["KV"]
        ov.load()
        got = []
        for s in range(2):
            ov.select(s)
            ov.reset()
            got.append(_run(ov, xs[s]))
        out[wrap] = np.stack(got)
        del ov
    assert np.array_equal(out[WRAP], out[0])
    assert sizes[WRAP] < sizes[0], (sizes, "the ring's KV buffer")


@pytest.mark.slow
def test_lfm_ring_prefill(gguf: GGUFFile) -> None:
    """The whole model with chunks whose slots are the ring's: a 512-token chunk at slot 0 and one past the wrap, 40
    tokens generated, a continuation from slot 6 whose window reaches back over the wrap (slot 1: the guard), a
    checkpoint's restore -- the linear cache's tokens, bit for bit."""
    tk = BpeTokenizer(gguf)
    text = tk.encode(essay("apple.txt"))
    first, more = text[:900], text[900:1300]
    out = {}
    for wrap in (0, WRAP):
        m = NpuLfm(gguf, capacity=1536, sizes=(64, 128, 256, 512), wrap=wrap)
        m.reset()
        lg = [np.asarray(m.forward(first), np.float32).copy()]
        gen = list(m.generate(lg[0], 40, Sampling(greedy=True), first))
        lg.append(np.asarray(m.forward(more), np.float32).copy())
        p, cp = m.position, m.checkpoint()
        after = list(m.generate(lg[1], 20, Sampling(greedy=True), more))
        m.restore(p, cp)
        assert list(m.generate(lg[1], 20, Sampling(greedy=True), more)) == after
        out[wrap] = (lg, gen, after)
        del m
    (la, ga, aa), (lb, gb, ab) = out[0], out[WRAP]
    assert ga == gb and aa == ab
    assert all(np.array_equal(a, b) for a, b in zip(la, lb, strict=True))
