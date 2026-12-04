"""Gemma 4's prefill attention on a sliding-window cache that is a ring (``gemma4/attn_prefill.py``), host side: the
prep's write and the attention's window read address the cache's slots from its parameters, the guard's groups before
the ring's slot 0 (``decode.attn_overlay.CacheKind.wrap``), so a chunk of any turn of it writes and reads the groups a
linear cache's would at the same positions. No NPU: a synthetic E4B config, no model file.
"""

import pytest

from artlite.model_config import GemmaConfig
from artlite.prefill.gemm import Layout
from models.gemma4 import attn_prefill as AP
from models.gemma4 import overlay as OV

WRAP = 128  # (groups: two of the prefill's largest chunks, ``overlay.WRAP``)
PG = 32  # (positions per group of a sliding-window cache, head_dim 256)
GROUP = 3 * AP.OBJ  # (kp + 1 objects of the decode's cache layout)


@pytest.fixture(scope="module")
def e4b() -> GemmaConfig:
    """E4B's shapes: 8 query heads, 2 KV heads, head dims 256 / 512, a window of 512 positions, 32 per-layer dims."""
    return GemmaConfig(vocab_size=262144, hidden_size=2048, intermediate_size=8192, num_hidden_layers=2,
                       num_attention_heads=8, kv_heads=(2, 2), swa=(True, False), head_dim_full=512, head_dim_swa=256,
                       sliding_window=512, shared_kv_layers=0, per_layer_dim=256, rms_norm_eps=1e-6,
                       rope_base_full=1e6, rope_base_swa=10000.0,
                       rope_freq_factors=tuple([1.0] * 64 + [1e30] * 192), final_logit_softcapping=0.0,
                       max_position_embeddings=32768, eos_token_ids=(1,))


def _kv_bytes(groups: int) -> int:
    """A KV head's cache of ``groups`` groups (the guard included), 4 bf16 objects a group's 3 bf16... 2 per object."""
    return groups * GROUP


def test_prep_params(e4b: GemmaConfig) -> None:
    """The prep writes the chunk's first group at its slot past the guard: position 0's, a turn's slot 0, and one past
    it; linear, at the position's group."""
    kvb = _kv_bytes(OV.GUARD + WRAP)
    ring = AP.GemmaPrepOperator(T=288, cfg=e4b, hd=256, layout=Layout(pitch=2048, off={"q": 0, "kv": 0}),
                                kv_bytes=kvb, cs_positions=e4b.max_position_embeddings, wrap=WRAP)
    linear = AP.GemmaPrepOperator(T=288, cfg=e4b, hd=256, layout=Layout(pitch=2048, off={"q": 0, "kv": 0}),
                                  kv_bytes=kvb, cs_positions=e4b.max_position_embeddings)
    for p0, slot in ((0, 0), (WRAP * PG, 0), ((WRAP + 5) * PG, 5), ((WRAP + WRAP - 9) * PG, WRAP - 9)):
        assert ring.params(p0, OV.GUARD)[AP.QA_KV[256]] == GROUP // 2 * (OV.GUARD + slot), p0
        assert linear.params(p0, OV.GUARD)[AP.QA_KV[256]] == GROUP // 2 * (OV.GUARD + p0 // PG), p0
    assert ring.params(WRAP * PG, OV.GUARD)[AP.QA_CS[256]] == 4 * 128 * WRAP * PG  # (the cos / sin table: absolute)


def test_attn_params(e4b: GemmaConfig) -> None:
    """The attention's window read starts at the chunk's slot (its guard the slots before slot 0) and its masks count
    from the absolute position; the full layers' parameters are the linear cache's."""
    kvb = _kv_bytes(OV.GUARD + WRAP)
    swa = AP.GemmaAttnOperator(T=2016, cfg=e4b, hd=256, kv_bytes=kvb, kv_pad=1024, wrap=WRAP)
    full = AP.GemmaAttnOperator(T=2016, cfg=e4b, hd=512, kv_bytes=_kv_bytes(300), kv_pad=1024)
    for p0, slot in ((0, 0), (WRAP * PG, 0), ((WRAP + 5) * PG, 5)):
        p = swa.params(p0)
        assert p[AP.QA_SW] == GROUP // 2 * slot and p[AP.QA_P32] == p0 // PG, p0
    assert full.params(96)[AP.QA_FO] == GROUP // 2 * (96 // 16 + 2)  # (unchanged: the full cache is linear)


def test_design_unchanged(e4b: GemmaConfig) -> None:
    """The ring is parameters only: the prep's and the attention's MLIR design and kernel source are the same with it
    (any ring) and without (the kernel reads the window from ``QA_SW`` / the fills, not the ring)."""
    kvb = _kv_bytes(OV.GUARD + WRAP)
    prep = AP.GemmaPrepOperator(T=288, cfg=e4b, hd=256, layout=Layout(pitch=2048, off={"q": 0, "kv": 0}),
                                kv_bytes=kvb, cs_positions=e4b.max_position_embeddings, wrap=0)
    attn = AP.GemmaAttnOperator(T=2016, cfg=e4b, hd=256, kv_bytes=kvb, kv_pad=1024, wrap=0)
    designs = {0: (str(prep.get_mlir_artifact()), prep.get_kernel_src()),
               1: (str(attn.get_mlir_artifact()), attn.get_kernel_src())}
    for wrap in (OV.GUARD + 2, WRAP):
        p2 = AP.GemmaPrepOperator(T=288, cfg=e4b, hd=256, layout=Layout(pitch=2048, off={"q": 0, "kv": 0}),
                                  kv_bytes=kvb, cs_positions=e4b.max_position_embeddings, wrap=wrap)
        a2 = AP.GemmaAttnOperator(T=2016, cfg=e4b, hd=256, kv_bytes=kvb, kv_pad=1024, wrap=wrap)
        assert (str(p2.get_mlir_artifact()), p2.get_kernel_src()) == designs[0], wrap
        assert (str(a2.get_mlir_artifact()), a2.get_kernel_src()) == designs[1], wrap


def test_chunk_across_the_ring(e4b: GemmaConfig) -> None:
    """A chunk that crosses the ring's wrap is refused (its own writes would overwrite the window its first pass
    reads); the one that ends exactly on it is not."""
    kvb = _kv_bytes(OV.GUARD + WRAP)
    swa = AP.GemmaAttnOperator(T=2016, cfg=e4b, hd=256, kv_bytes=kvb, kv_pad=1024, wrap=WRAP)
    swa.params((WRAP - 63) * PG)  # (63 groups of 2016 tokens: slot 65, slot + 63 = wrap)
    with pytest.raises(AssertionError):
        swa.params((WRAP - 63 + 1) * PG)
    with pytest.raises(AssertionError):
        AP.GemmaPrepOperator(T=288, cfg=e4b, hd=256, layout=Layout(pitch=2048, off={"q": 0, "kv": 0}),
                             kv_bytes=kvb, cs_positions=e4b.max_position_embeddings, wrap=WRAP).params(
            (WRAP - 8) * PG, OV.GUARD)  # (9 groups of 288 tokens: slot 120, 120 + 9 > wrap)
