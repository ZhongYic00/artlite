"""The unified decode-only gate of the KV caches' K precision (``kv_k``): "single" (one bfp16 block per 8 dims) against
"hilo" (hi + lo blocks, the default of Qwen3 / MOSS), both against the exact fp32 CPU model of the same file
(``tests.llama.cpu.LlamaCpu``: the gate of ``tests/llama/test_npu.py``, ``KL(same) < 0.006`` and argmax agreement
``>= 0.9``). Decode-only: the context (320, 1000 or 4096 positions of the shared essay corpus) runs through decode
steps, not the prefill (``prefill=False``; ``forced_logits``: the model's 4-token steps, one token per dispatch on the
measured positions), so the numbers are the decode kernels' alone.

The essay corpus is the prefix of ``tests/common.essays()`` (fetch it with ``tests/datasets/fetch_datasets.py``); the
same tokens for both arms and all tiers. Three architectures:

- Qwen3-0.6B Q4_1 (Qwen3's decode handler, ``NpuLlama(path, kv_k=)``), and MOSS's decoder the same way;
- MOSS-Transcribe-Diarize's decoder (a Qwen3-0.6B-shaped checkpoint, architecture ``moss``: its decode overlay is
  Qwen3's, so it takes ``kv_k`` too; the text-only gate loads ``NpuLlama`` directly, without the audio tower that
  ``Moss`` builds for a transcription; its weights are BF16, so the reference is effectively the bf16 model in fp32);
- Qwen3.5-9B Q4_K_M is not here: its handler has no ``kv_k`` option (``ValueError``: Qwen3.5 has no option kv_k) and
  its attention design (``artlite.decode.attn256``) is already K-single by construction - there is no hilo arm to
  compare, so the 9B's K precision is not a choice (``tests/qwen35/test_npu.py`` gates that one format against
  llama.cpp).

The gate is enforced on the default (hilo) arm at every tier. The single arm is a **measurement** of an opt-in format
that this gate does not pass on Qwen3 at 320 / 4096 (and not on MOSS at any tier): a measured failure is reported as
``pytest.xfail`` (the decision is documented, not silently dropped); an unexpected pass passes.

Slow: GGUF/checkpoint models, the CPU references and thousands of dispatches: run with ``--run-slow``.
"""

import os

import pytest
import torch

from artlite.hf_model import open_weights
from artlite.model_config import checkpoint
from models.llama.llama import NpuLlama
from models.tokenizer import BpeTokenizer

from ..common import cached_ref, essays
from ..model_files import llama_path, require
from ..numerics import kl_agree, kl_rows
from .cpu import LlamaCpu

pytestmark = pytest.mark.slow

CAPACITY = 4160  # positions (the 4096 tier's 32 continuation tokens included)
CONT = 32  # teacher-forced positions after the context (the prompt's last token predicts the first continuation)
TIERS = (320, 1000, 4096)  # cached positions before the measured continuation
GATE_KL, GATE_AGREE = 0.006, 0.9
CASES = [("qwen3-0.6b-q4_1", "qwen3:0.6B"), ("moss", "moss")]


def _path(case: str, size: str) -> str:
    path = checkpoint("moss-transcribe-diarize") if case == "moss" else llama_path("Q4_1", size)
    require(path)
    return path


def _identity(path: str) -> tuple[str, int]:
    """The file's (or checkpoint directory's) identity in the reference cache's key: name and bytes."""
    if os.path.isdir(path):
        return os.path.basename(path), sum(os.path.getsize(os.path.join(path, n)) for n in os.listdir(path))
    return os.path.basename(path), os.path.getsize(path)


def _tokens(path: str) -> list[int]:
    """The shared corpus' token ids (skipped without the corpus, as the essay tests)."""
    ids = BpeTokenizer(open_weights(path)).encode(essays())
    assert len(ids) > max(TIERS) + CONT, len(ids)
    return ids


def _cpu_logits(path: str, seq: list[int], first: int) -> torch.Tensor:
    """The exact fp32 CPU logits of positions first .. (cached in tests/refs)."""
    def compute():
        return LlamaCpu(open_weights(path)).logits(seq, slice(first, None))

    return cached_ref(path, "cpu_logits_kv_single_gate",
                      (_identity(path), [int(x) for x in seq], first), compute,
                      sources=[os.path.abspath(__file__), os.path.join(os.path.dirname(__file__), "cpu.py")])


@pytest.mark.parametrize(("case", "size"), CASES)
@pytest.mark.parametrize("kv_k", ["hilo", "single"])
@pytest.mark.parametrize("tier", TIERS)
def test_decode_kv_gate(case: str, size: str, kv_k: str, tier: int) -> None:
    path = _path(case, size)
    ids = _tokens(path)
    seq = ids[:tier + CONT]
    first = tier - 1  # (the context's last token's logits predict the first continuation token)
    want = _cpu_logits(path, seq, first)
    npu = NpuLlama(open_weights(path), capacity=CAPACITY, kv_k=kv_k, prefill=False)
    got = npu.forced_logits(seq, first, batch=1)
    kl, agree = kl_agree(want, got)
    rows = kl_rows(want, got)
    print(f"{case} {kv_k} at {tier}: KL(same) {kl:.5f} (per-position max {float(rows.max()):.5f}), "
          f"argmax agreement {agree:.3f} over {len(rows)} positions (gate: KL < {GATE_KL}, agreement >= {GATE_AGREE})")
    passed = kl < GATE_KL and agree >= GATE_AGREE
    if kv_k == "hilo":
        assert passed, f"{case} hilo at {tier}: KL {kl:.5f}, agreement {agree:.3f} (the default format's gate)"
    elif not passed:
        pytest.xfail(f"single at {tier}: KL {kl:.5f}, agreement {agree:.3f}: opt-in format, the default stays hilo")
