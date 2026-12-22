"""The expert pool's host side (``artlite.moe.pool``), without the NPU: the LRU of the decode's misses
(``ExpertPool.serve``), a prefill chunk's experts through the ring and the slots after it (``chunk``, ``route``,
``finish``), the cuts' reading and rewriting of the routing's control packets (``Cuts``: the packets
``route.packet_words`` builds, as the helper core writes them) and, with Qwen4's file, an expert packed into a slot and
into the ring byte for byte the resident image's run."""

import itertools
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from artlite import _native
from artlite.decode.image import _pack_tiles
from artlite.gguf_model import GGUFFile
from artlite.model_config import QwenConfig, qwen4_gguf
from artlite.moe import pool as P
from artlite.moe import route as MR
from artlite.operators.design import COLS
from models.qwen35.image import QwenImage

from ..model_files import require

STRIDE = 4096  # (a half's bytes)
BASE = 0x1_2340_0000  # (the image's device address: above 4 GB, the BDs' high words used)


class Recorded(P.ExpertPool):
    """A pool of a stand-in image (``layers`` of E experts, C slots each, the ring of two layers' E - C runs after them)
    whose packs and copies are recorded, not made."""

    def __init__(self, *, C: int, E: int, layers: tuple[int, ...] = (0, 3)):
        slabs = [SimpleNamespace(layer=L, cols=2 * E, offset=i * 2 * C * STRIDE, col_stride=STRIDE,
                                 blocks=[SimpleNamespace(tensors=(f"blk.{L}.ffn_gate_up_exps.weight",))])
                 for i, L in enumerate(layers)]
        regions = {("exp_gu", L): SimpleNamespace(n_rt=3, n_kc=1) for L in layers} \
            | {("exp_down", L): SimpleNamespace(n_rt=2, n_kc=1) for L in layers}
        image = SimpleNamespace(pool=C, slabs=slabs, staging=2 * (E - C), staging_at=len(layers) * 2 * C * STRIDE,
                                run_bytes=2 * STRIDE, _index={},
                                region=lambda L, name: regions[(name, L)])
        super().__init__(image, GGUFFile.__new__(GGUFFile), np.zeros(0, np.uint8), BASE)
        self.done: list[tuple[int, list[tuple[int, int]]]] = []
        self.copied: list[list[tuple[int, int, int]]] = []

    def pack(self, L: int, experts: list[tuple[int, int]], *, few: bool = True, release: bool = True) -> float:
        if experts:  # (as ``ExpertPool.pack``: nothing to pack, nothing done)
            self.done.append((L, list(experts)))
        return 0.0

    def _copy(self, runs: list[tuple[int, int, int]]) -> float:
        self.copied.append(list(runs))
        return 0.0


def test_serve() -> None:
    """A step's misses go to the empty slots, then to the least recently used ones that the step does not use; each
    layer has its own slots; the packs are the misses at their slots' runs."""
    pool = Recorded(C=4, E=16)
    at = [pool.slot_at(0, s) for s in range(4)]
    assert list(pool.serve(0, np.array([1, 2]))) == [0, 1]
    assert pool.done == [(0, [(1, at[0]), (2, at[1])])]
    assert list(pool.serve(0, np.array([2, 3, 4]))) == [1, 2, 3]
    assert list(pool.serve(0, np.array([5]))) == [0]  # (expert 1's slot: the least recent)
    assert pool.slot[0][1] == -1 and pool.expert[0][0] == 5
    pool.done.clear()
    assert list(pool.serve(0, np.array([1, 5]))) == [1, 0]  # (5 kept; 2, 3, 4 last used together: the first slot)
    assert pool.done == [(0, [(1, at[1])])] and pool.slot[0][2] == -1
    assert list(pool.serve(0, np.array([1, 5]))) == [1, 0] and len(pool.done) == 1  # (all hits: no pack)
    assert list(pool.serve(3, np.array([1]))) == [0]  # (another layer's slots)
    assert pool.done[-1] == (3, [(1, pool.slot_at(3, 0))])
    assert (pool.uses, pool.misses) == (11, 7)
    with pytest.raises(_native.Error, match="slots"):  # (more experts than slots: the overlay refuses such a pool)
        pool.serve(0, np.arange(6, 11))


def test_ring() -> None:
    """A chunk's visits pack every expert the slots do not hold into the ring's half of the visit (in id order; a layer
    never filled: its empty slots take the lowest ids first), two visits ahead of the routing; once a visit's experts
    have run, its slots take its C most used (ties: the resident ones first, then the lower id), copied from the ring
    into the slots of no wanted expert (empty ones first, then the least recently used), and their clocks follow the
    counts, so that the decode's first miss replaces the least used."""
    E, C = 16, 4
    pool = Recorded(C=C, E=E)
    pool.serve(0, np.array([1, 2]))  # (layer 0: 1 in slot 0, 2 in slot 1; layer 3 empty)
    pool.done.clear()
    run = {L: [pool.slot_at(L, s) for s in range(C)] for L in (0, 3)}
    ring = [[pool.img.staging_at + (h * (E - C) + i) * pool.img.run_bytes for i in range(E - C)] for h in (0, 1)]
    pool.chunk([0, 3], 4096)
    pool.settle()
    rest0 = [e for e in range(E) if e not in (1, 2, 0, 3)]
    assert pool.done == [(0, [(0, run[0][2]), (3, run[0][3]), *zip(rest0, ring[0])]),
                         (3, [*((e, run[3][e]) for e in range(C)), *zip(range(C, E), ring[1])])]
    counts = np.zeros(E, np.int64)
    counts[[3, 1, 7, 2, 9, 10]] = [5, 3, 3, 1, 1, 1]
    at = pool.route(0, counts)
    pool.ready()
    assert list(at[[1, 2, 0, 3]]) == run[0] and list(at[rest0]) == ring[0]
    assert pool.copied == []  # (visit 0's experts have not run yet)
    c3 = np.zeros(E, np.int64)
    c3[[5, 6]] = [2, 1]
    at3 = pool.route(3, c3)  # (visit 0 settles: 7 takes expert 0's slot, the one wanted expert not resident)
    assert list(at3[:C]) == run[3] and at3[5] == ring[1][1]
    pool.finish()  # (visit 1 settles: 5 and 6 take the slots of the lowest clocks, 0 and 1)
    pool.settle()
    n = 2 * STRIDE
    assert pool.copied == [[(run[0][2], ring[0][rest0.index(7)], n)], [(run[3][0], ring[1][1], n),
                                                                        (run[3][1], ring[1][2], n)]]
    assert [pool.slot[0][e] for e in (3, 1, 7, 2)] == [3, 0, 2, 1] and pool.slot[0][0] == -1
    assert [pool.slot[3][e] for e in (5, 6)] == [0, 1] and pool.slot[3][2] == 2
    pool.done.clear()
    pool.chunk([0, 3], 4096)  # (the next chunk's ring: what the slots now leave out)
    pool.settle()
    assert pool.done[0] == (0, list(zip([e for e in range(E) if e not in (1, 2, 7, 3)], ring[0])))
    pool.route(0, counts)
    pool.route(3, c3)
    pool.finish()
    pool.done.clear()
    assert list(pool.serve(0, np.array([11]))) == [1]  # (expert 2's slot: the least used of the chunk's four)
    assert pool.done == [(0, [(11, run[0][1])])]


def test_ring_routed(monkeypatch: pytest.MonkeyPatch) -> None:
    """A visit's packs ahead run in batches: a job that starts once the visit's routing is known takes all that are
    left, only the experts it uses besides the empty slots' fills; one that starts before packs its batch."""
    monkeypatch.setattr(P, "STAGE_BATCH", 4)
    E, C = 16, 4
    pool = Recorded(C=C, E=E)
    pool.serve(0, np.array([1, 2]))  # (layer 0: 1 in slot 0, 2 in slot 1, slots 2 and 3 empty; layer 3 empty)
    pool.done.clear()
    gate = threading.Event()
    pool._submit(lambda: gate.wait() and 0.0)  # (the worker held until the routing is known)
    pool.chunk([0, 3], 4096)
    counts = np.zeros(E, np.int64)
    counts[[1, 5, 9, 15]] = 1
    at = pool.route(0, counts)
    gate.set()
    pool.settle()
    rest0 = [e for e in range(E) if e not in (1, 2, 0, 3)]
    ring = [pool.img.staging_at + i * pool.img.run_bytes for i in range(E - C)]
    assert list(at[rest0]) == ring
    assert pool.done[0] == (0, [(0, pool.slot_at(0, 2)), (3, pool.slot_at(0, 3)), (5, ring[1]),
                                (9, ring[rest0.index(9)]), (15, ring[-1])])
    assert [(L, len(p)) for L, p in pool.done[1:]] == [(3, 4)] * 4  # (visit 1: not routed yet)
    assert pool.staged == 3 + E - C
    pool.route(3, counts)
    pool.finish()
    pool.settle()


def test_ring_short() -> None:
    """A short chunk packs each visit's experts at its routing, only those it uses: the empty slots take them first,
    the others go to the ring; its slots settle as a long chunk's."""
    E, C = 16, 4
    pool = Recorded(C=C, E=E)
    pool.serve(0, np.array([1, 2]))  # (layer 0: 1 in slot 0, 2 in slot 1, slots 2 and 3 empty; layer 3 empty)
    pool.done.clear()
    pool.chunk([0, 3], P.AHEAD_TOKENS - 1)
    pool.settle()
    assert pool.done == []
    counts = np.zeros(E, np.int64)
    counts[[1, 5, 9, 15]] = 1
    at = pool.route(0, counts)
    pool.ready()
    rest0 = [e for e in range(E) if e not in (1, 2, 5, 9)]
    ring = [pool.img.staging_at + i * pool.img.run_bytes for i in range(E - C)]
    assert pool.done == [(0, [(5, pool.slot_at(0, 2)), (9, pool.slot_at(0, 3)), (15, ring[rest0.index(15)])])]
    assert at[15] == ring[rest0.index(15)] and pool.staged == 1
    c3 = np.zeros(E, np.int64)
    c3[[5, 6]] = [2, 1]
    pool.route(3, c3)  # (visit 0 settles: 15 takes expert 2's slot)
    pool.ready()
    assert pool.done[1] == (3, [(5, pool.slot_at(3, 0)), (6, pool.slot_at(3, 1))])
    pool.finish()
    pool.settle()
    assert pool.copied == [[(pool.slot_at(0, 1), ring[rest0.index(15)], 2 * STRIDE)]]
    assert [pool.slot[0][e] for e in (1, 15, 5, 9)] == [0, 1, 2, 3] and pool.expert[3][2] == -1


def packets(items: list[list[tuple[int, int, int]]], *, base: int, slots: int) -> np.ndarray:
    """Every column's control packets (uint32, ``packet_words``; a stream's packet bits in the address words)."""
    return [MR.packet_words(c, base=base, stride=STRIDE, a_packet=3, slots=slots) for c in items]


@pytest.mark.parametrize("slots", [4, 8])
def test_cuts(slots: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """A cut waits until every column's packets are in memory (``begin`` zeroed a header word of each line), makes the
    layer's experts resident (in id order) and rewrites each BD's address to its expert's slot: the packets
    ``packet_words`` builds for the slots in place of the experts. An address outside the layer's experts, or a run
    across two experts, raises; so do packets never written."""
    E, C = 64, 24
    pool = Recorded(C=C, E=E, layers=(0, 3))
    pitch = 640 if slots == 8 else 320
    cp = {0: 1024, 3: 1024 + 2 * COLS * pitch, 5: 0}  # (layer 5: no layer of the pool)
    dev = SimpleNamespace(act=np.zeros(4 * COLS * pitch + 1024, np.uint8))
    dev.view = lambda name: dev.act
    dev.flush_lines = lambda name, offsets: None
    cuts = P.Cuts(pool, dev, cp, pitch, slots)
    assert cuts.layers == [0, 3]
    words = dev.act.view(np.uint32)
    U = [40, 3, 17, 60, 8, 21, 33, 50, 12]  # (COLS + 1 experts: one each, the last one's halves on columns 0 and 1)
    items = [[(U[c], 0, 1)] for c in range(COLS)]
    items[0].append((U[-1], 0, 0))
    items[1].append((U[-1], 1, 1))
    if slots == 8:  # (column 2: a second chain)
        items[2] += [(e, 0, 1) for e in (1, 2, 4, 5, 6)]
    used = sorted({e for c in items for e, _, _ in c})

    def write(L: int, ps: list[np.ndarray]) -> None:
        for c, p in enumerate(ps):
            at = (cp[L] + c * pitch) // 4
            words[at:at + len(p)] = p

    base = BASE + pool.first[3].offset
    write(3, packets(items, base=base, slots=slots))  # (the step before's)
    cuts.begin()
    assert not words[cuts.probe[3]].any()
    write(3, packets(items, base=base, slots=slots))
    cuts.cut(1)
    slot = {e: s for s, e in enumerate(used)}
    want = packets([[(slot[e], h0, h1) for e, h0, h1 in c] for c in items], base=base, slots=slots)
    for c in range(COLS):
        at = (cp[3] + c * pitch) // 4
        assert np.array_equal(words[at:at + len(want[c])], want[c]), c
    assert pool.done == [(3, [(e, pool.slot_at(3, slot[e])) for e in used])]

    bad = [list(c) for c in items]
    bad[4][0] = (E, 0, 1)  # (past the layer's experts)
    cuts.begin()
    write(0, packets(bad, base=BASE, slots=slots))
    with pytest.raises(RuntimeError, match="halves"):
        cuts.cut(0)
    bad[4][0] = (U[4], 1, 2)  # (expert U[4]'s second half and the next one's first)
    cuts.begin()
    write(0, packets(bad, base=BASE, slots=slots))
    with pytest.raises(RuntimeError, match="halves"):
        cuts.cut(0)
    monkeypatch.setattr(P, "POLL_S", 0.01)
    cuts.begin()
    write(0, packets(items[:COLS - 1], base=BASE, slots=slots))  # (the last column's packets never written)
    with pytest.raises(RuntimeError, match="not written"):
        cuts.cut(0)


def test_place() -> None:
    """Qwen4's experts packed into slots and into the ring of a pooled image (``ExpertPool.pack``) are the resident
    image's runs of them, byte for byte, and touch nothing around; the pooled image is the resident one less E - C
    experts' runs a layer, plus the ring of 2 (E - C) runs."""
    path = qwen4_gguf()
    require(path)
    g = GGUFFile(path)
    cfg = QwenConfig.from_gguf(g)
    full, pooled = QwenImage(g, cfg, mtp=False), QwenImage(g, cfg, mtp=False, pool=128)
    E, C = cfg.n_experts, 128
    runs = [2 * r.col_stride for r in full.slabs if r is next(s for s in full.slabs if s.layer == r.layer)]
    assert pooled.run_bytes == max(runs) and pooled.staging == 2 * (E - C)
    assert full.nbytes - pooled.nbytes == (E - C) * sum(runs) - 2 * (E - C) * pooled.run_bytes
    out = np.zeros(pooled.nbytes, np.uint8)  # (lazily allocated: the packs touch a few MB)
    pool = P.ExpertPool(pooled, g, out, 0)
    for L in (pool.layers[0], pool.layers[-1]):
        first = next(r for r in full.slabs if r.layer == L)
        lo = first.offset
        hi = max(r.offset + r.cols * r.col_stride for r in full.slabs if r.layer == L)
        blocks = [(*x[:8], x[8] - lo, *x[9:]) for r in full.slabs if r.layer == L for b in r.blocks
                  for x in full._native_blocks(r, b)]
        resident = np.zeros(hi - lo, np.uint8)
        _pack_tiles(resident, blocks)
        n = 2 * first.col_stride
        staging = pooled.staging_at + 5 * pooled.run_bytes
        places = [(17, pool.slot_at(L, 3)), (200, pool.slot_at(L, C - 1)), (9, staging)]
        pool.pack(L, places[:1])
        pool.pack(L, places[1:], few=False)
        for e, at in places:
            assert np.array_equal(out[at:at + n], resident[e * n:(e + 1) * n]), (L, e)
            assert out[at:at + n].any()
            assert not out[at - 64:at].any() and not out[at + n:at + n + 64].any()


def test_willneed(monkeypatch: pytest.MonkeyPatch) -> None:
    """A layer's predicted experts' source rows are hinted to the kernel (MADV_WILLNEED) as one range per contiguous
    run of rows of each tensor (a gate / up pair's two tensors and the down; padding rows skipped); the hint touches
    no slot and counts in the pool's counters."""
    E, C = 16, 8
    pool = Recorded(C=C, E=E, layers=(0, 3))
    gate, up, down = (f"blk.3.ffn_{n}_exps.weight" for n in ("gate", "up", "down"))
    # (the image's slabs for layer 3: a gate / up block of 2 tensors and a down block, with 2 rows a half and padding)
    x_gu = [None] * 12
    x_gu[10] = [np.zeros((64, 4), np.uint8), np.zeros((64, 4), np.uint8)]
    x_gu[11] = np.array([[*np.arange(2 * k, 2 * k + 2), *(64 + np.arange(2 * k, 2 * k + 2)), -1]
                         for k in range(2 * E)], np.int64)
    x_down = [None] * 12
    x_down[10] = [np.zeros((64, 4), np.uint8)]
    x_down[11] = np.array([[*np.arange(2 * k, 2 * k + 2), -1] for k in range(2 * E)], np.int64)
    slabs = [SimpleNamespace(layer=3, blocks=[SimpleNamespace(tensors=(gate, up)),
                                              SimpleNamespace(tensors=(down,))])]
    pool.img.slabs = slabs
    blocks = [(SimpleNamespace(name="exp_gu"), tuple(x_gu)), (SimpleNamespace(name="exp_down"), tuple(x_down))]
    pool.img.expert_blocks = lambda L: blocks if L == 3 else []
    base = {gate: 100, up: 1000, down: 2000}
    pool.gguf._mapped = lambda name: (np.zeros(10000, np.uint8), base[name], 1000)
    calls: list[str] = []
    def hint(data: np.ndarray, kind: str, off: int, nbytes: int) -> None:
        assert kind == "willneed" and int(off) >= 0 and int(off) + int(nbytes) <= len(data)
        calls.append(f"{off}:{nbytes}")
    monkeypatch.setattr(P, "_hint", hint)
    pool.willneed(3, np.array([5, 2]))
    assert pool.wn_experts == 2 and pool.wn_ranges == 6 and pool.wn_bytes == 6 * 16
    want = sorted(f"{base[name] + row * 4}:16" for name in (gate, up, down) for row in (8, 20))
    assert sorted(calls) == want
    assert pool.slot[3].tolist() == [-1] * E and pool.done == []  # (a hint: nothing packed, no slot changed)
    calls.clear()
    pool.willneed(3, np.array([], np.int64))
    assert calls == [] and pool.wn_experts == 2


def test_prefetch_willneed(monkeypatch: pytest.MonkeyPatch) -> None:
    """A cut's lookahead hints the predicted experts' rows before it submits their pack to the pool's worker; a hint
    failure leaves the prefetch job in place."""
    E, C = 16, 8
    pool = Recorded(C=C, E=E, layers=(0, 3))
    pool.img.cfg = None
    pitch = 320
    cp = {0: 1024, 3: 1024 + 2 * COLS * pitch}
    off, K = 64, 16
    dev = SimpleNamespace(act=np.zeros(off + 2 * 4 * K + 4 * COLS * pitch + 2048, np.uint8))
    dev.view = lambda name: dev.act
    dev.flush_lines = lambda name, offsets: None
    dev.fetch = lambda name, o, n: None
    seen: list[tuple[int, list[int]]] = []
    monkeypatch.setattr(pool, "willneed", lambda L, ids: seen.append((L, np.asarray(ids).tolist())) or 0.0)
    cuts = P.Cuts(pool, dev, cp, pitch, 4, moe_in={0: (off, K), 3: (off, K)}, prefetch=2, willneed=True)
    x = np.zeros((1, K), np.float32); x[0, 0] = 1.0
    from artlite.decode.protocol import interleave
    dev.act[off:off + 2 * 4 * K] = interleave(x, 4).view(np.uint8).reshape(-1)
    w = np.zeros((E, K), np.float32); w[2, 0] = 5; w[5, 0] = 4; w[7, 0] = 1
    cuts._router_w[3] = w
    cuts.S = 1
    cuts._start_prefetch(0)
    assert seen == [(3, [2, 5])]
    fut = cuts._jobs.pop(3, None)
    assert fut is not None
    fut.result()
    # (a failing hint does not stop the pack's job)
    def bad(L: int, ids: np.ndarray) -> float:
        raise OSError("madvise failed")
    monkeypatch.setattr(pool, "willneed", bad)
    cuts._jobs.clear()
    cuts._start_prefetch(0)
    fut = cuts._jobs.pop(3, None)
    assert fut is not None
    fut.result()
    assert pool.slot[3][2] >= 0


def test_prefetch(monkeypatch: pytest.MonkeyPatch) -> None:
    """A cut predicts the next MoE layer's experts from its router input x and the next layer's router weights and
    packs them on the pool's worker while the NPU runs the next part; a demand that finds them resident packs nothing."""
    E, C = 16, 8
    pool = Recorded(C=C, E=E, layers=(0, 3))
    pool.img.cfg = None
    pitch = 320
    cp = {0: 1024, 3: 1024 + 2 * COLS * pitch}
    off, K = 64, 16
    dev = SimpleNamespace(act=np.zeros(off + 2 * 4 * K + 4 * COLS * pitch + 2048, np.uint8))
    dev.view = lambda name: dev.act
    dev.flush_lines = lambda name, offsets: None
    dev.fetch = lambda name, o, n: None
    cuts = P.Cuts(pool, dev, cp, pitch, 4, moe_in={0: (off, K), 3: (off, K)}, prefetch=2)
    x = np.zeros((1, K), np.float32); x[0, 0] = 1.0
    from artlite.decode.protocol import interleave
    dev.act[off:off + 2 * 4 * K] = interleave(x, 4).view(np.uint8).reshape(-1)
    w = np.zeros((E, K), np.float32); w[2, 0] = 5; w[5, 0] = 4; w[7, 0] = 1
    cuts._router_w[3] = w
    cuts.S = 1
    cuts._start_prefetch(0)
    fut = cuts._jobs.pop(3, None)
    assert fut is not None
    fut.result()
    assert pool.slot[3][2] >= 0 and pool.slot[3][5] >= 0
    pool.done.clear()
    pool.serve(3, np.array([2, 5]))
    assert pool.done == []


def test_prefetch_read_x() -> None:
    """The router input x is read from the layer's ``moe_in`` region in the layout of a packed design's S slots
    (``packed_slots(S)``): S = 1 and 8 slots of a design of 8."""
    from artlite.decode.protocol import interleave, packed_slots
    from artlite.moe.pool import Cuts

    E, C, K, off = 16, 8, 16, 128
    pool = Recorded(C=C, E=E, layers=(0, 3))
    dev = SimpleNamespace(act=np.zeros(off + 2 * 8 * K + 1024, np.uint8))
    dev.view = lambda name: dev.act
    dev.fetch = lambda name, o, n: None
    cuts = Cuts(pool, dev, {0: 1024, 3: 2048}, 320, 8, moe_in={0: (off, K)}, packed=True, prefetch=2)
    x = np.arange(8 * K, dtype=np.float32).reshape(8, K) * 0.01
    for S in (1, 8):
        sp = packed_slots(S)
        dev.act[off:off + 2 * 8 * K] = 0
        dev.act[off:off + 2 * sp * K] = interleave(x[:S], sp).view(np.uint8).reshape(-1)
        cuts.S = S
        got = cuts._read_x(0)
        assert got.shape == (S, K) and np.allclose(got, x[:S].astype(np.float32), atol=0.02)  # (bf16's rounding)


def test_prewarm() -> None:
    """Hot experts (a ranked list) fill the layer's slots at load in that order, earlier ones more recent, and are
    packed once; other layers and unknown ids are ignored."""
    E, C = 16, 4
    pool = Recorded(C=C, E=E, layers=(0, 3))
    pool.prewarm({0: [5, 3, 5, 99, 7], 3: [1]})
    assert list(pool.expert[0]) == [5, 3, 7, -1]
    assert [pool.slot[0][e] for e in (5, 3, 7)] == [0, 1, 2]
    assert pool.last[0][0] > pool.last[0][1] > pool.last[0][2] and pool.last[0][3] == 0
    assert pool.done[0][0] == 0 and [e for e, _ in pool.done[0][1]] == [5, 3, 7]
    assert list(pool.expert[3])[:1] == [1] and pool.slot[3][1] == 0
    assert pool.prewarmed == 4
    pool.done.clear()
    pool.serve(0, np.array([5, 3, 7]))
    assert pool.done == []  # (all hot: no pack)


def test_per_layer_slots() -> None:
    """A per-layer slot count (``image.pool_of``): each layer's LRU has its own C, the ring holds the largest layer's
    missing experts, and the miss buffer holds the largest C's misses."""
    E = 16
    slabs = [SimpleNamespace(layer=L, cols=2 * E, offset=i * 2 * C * STRIDE, col_stride=STRIDE,
                             blocks=[SimpleNamespace(tensors=(f"blk.{L}.ffn_gate_up_exps.weight",))])
             for i, (L, C) in enumerate([(0, 4), (3, 2)])]
    image = SimpleNamespace(pool=4, slabs=slabs, staging=2 * (E - 2), staging_at=len(slabs) * 2 * 4 * STRIDE,
                            run_bytes=2 * STRIDE, pool_of=lambda L: {0: 4, 3: 2}[L])
    pool = P.ExpertPool(image, GGUFFile.__new__(GGUFFile), np.zeros(0, np.uint8), BASE)
    assert pool.layer_C == {0: 4, 3: 2} and pool.E == E and pool.ring == E - 2
    assert pool.expert[0].shape == (4,) and pool.expert[3].shape == (2,) and pool.slot[3].shape == (E,)
    pool.clock += 1
    miss = np.empty((2, 2), np.int64)
    with pytest.raises(_native.Error, match="slots"):  # (3 experts for 2 slots: the overlay refuses such a step)
        _native.moe_pool_serve(np.array([1, 2, 3], np.int64), pool.slot[3], pool.expert[3], pool.last[3],
                               pool.clock, miss)
    m = _native.moe_pool_serve(np.array([1, 2], np.int64), pool.slot[3], pool.expert[3], pool.last[3],
                               pool.clock, miss)
    assert m == 2 and sorted(pool.expert[3].tolist()) == [1, 2]


def test_trace_file(tmp_path: object) -> None:
    """A cut appends the layer's served experts to the route trace; ``moe_order.read_trace`` reads it back."""
    from models.moe_order import layer_plan, read_trace
    E, C = 8, 8
    pool = Recorded(C=C, E=E, layers=(0, 3))
    pitch = 320
    cp = {0: 1024, 3: 1024 + 2 * COLS * pitch}
    dev = SimpleNamespace(act=np.zeros(4 * COLS * pitch + 1024, np.uint8))
    dev.view = lambda name: dev.act
    dev.flush_lines = lambda name, offsets: None
    trace = str(tmp_path) + "/routes.jsonl"
    cuts = P.Cuts(pool, dev, cp, pitch, 4, trace=trace)
    words = dev.act.view(np.uint32)
    U = [3, 1, 2, 6, 4, 5, 7, 0, 1]
    items = [[(U[c], 0, 1)] for c in range(COLS)]
    for c, items_c in enumerate(packets(items, base=BASE + pool.first[3].offset, slots=4)):
        at = (cp[3] + c * pitch) // 4
        words[at:at + len(items_c)] = items_c
    # (no prefetch: the cut serves the union of the packets' items)
    cuts.begin()
    for c, items_c in enumerate(packets(items, base=BASE + pool.first[3].offset, slots=4)):
        at = (cp[3] + c * pitch) // 4
        words[at:at + len(items_c)] = items_c
    cuts.cut(1)
    tr = read_trace(trace)
    assert set(tr) == {3} and sorted(tr[3][0]) == sorted(set(U))
    plan = layer_plan(tr[3], E)
    assert plan["hot_head"] >= 1


def test_prefetch_is_a_hint() -> None:
    """A prefetch work failure doesn't stop the demand: ``_wait`` records the error and ``cut`` continues."""
    E, C = 8, 8
    pool = Recorded(C=C, E=E, layers=(0, 3))
    pitch = 320
    cp = {0: 1024, 3: 1024 + 2 * COLS * pitch}
    dev = SimpleNamespace(act=np.zeros(4 * COLS * pitch + 1024, np.uint8))
    dev.view = lambda name: dev.act
    from artlite.moe.pool import Cuts
    cuts = Cuts(pool, dev, cp, pitch, 4)
    from concurrent.futures import Future
    f: Future = Future()
    f.set_exception(OSError("disk gone"))
    cuts._jobs[3] = f
    cuts._wait(3)
    assert cuts._prefetch_error and "disk gone" in cuts._prefetch_error and 3 not in cuts._jobs


def test_prefetch_slots_never_evict_demand() -> None:
    """With prefetch_slots K > 0, prefetch() puts predicted experts only in the K extra slots (C .. C+K-1); the
    demand experts already in slots 0 .. C-1 are never evicted by a lookahead, and an over-long union is capped
    at the K slots by the caller's ranking."""
    pool = Recorded(C=6, E=16, layers=(0,))
    pool.prefetch_slots = 2
    pool.demand_C = {0: 4}
    pool.serve(0, np.array([1, 2, 3]))  # (demand slots 0..2)
    pool.done.clear()
    before = pool.expert[0][:4].copy()
    pool.prefetch(0, np.array([10, 11, 12, 13], np.int64))
    assert np.array_equal(pool.expert[0][:4], before)  # demand slots untouched
    assert pool.slot[0][10] >= 4 and pool.slot[0][11] >= 4  # (the first K of the caller's ranking)
    assert pool.slot[0][12] == -1 and pool.slot[0][13] == -1  # (the extra ids never packed)
    assert pool.prefetched == 2 and len(pool.done) == 1 and len(pool.done[0][1]) == 2
    assert len(set(pool.last[0][4:].tolist())) == 2  # (distinct LRU stamps, not the same clock)


def test_prefetch_ranks_and_caps_l0_union() -> None:
    """The L0 LUT begin prefetch ranks the token top-8 union by votes and caps it to K before the pool sees it."""
    E, C, K, off = 16, 6, 2, 64
    pool = Recorded(C=C, E=E, layers=(0,))
    pool.prefetch_slots = 2
    pool.demand_C = {0: 4}
    pitch = 320
    cp = {0: 1024}
    dev = SimpleNamespace(act=np.zeros(off + 2 * 4 * 16 + 4 * COLS * pitch + 2048, np.uint8))
    dev.view = lambda name: dev.act
    dev.flush_lines = lambda name, offsets: None
    cuts = P.Cuts(pool, dev, cp, pitch, 4, moe_in={0: (off, 16)}, prefetch=K)

    def tag(tok: int) -> int:
        return ((int(tok) * 2654435761) & 0xFFFFFFFF) >> 20 & 4095

    cuts._l0_lut[tag(1)] = (1, np.array([10, 11, 12, 13], np.int64))
    cuts._l0_lut[tag(2)] = (2, np.array([10, 11, 12, 14], np.int64))
    cuts.tokens = [1, 2]
    cuts.begin()
    cuts._drain()
    assert np.array_equal(cuts._predicted_ids[0], np.array([10, 11], np.int64))
    assert pool.slot[0][10] >= 4 and pool.slot[0][11] >= 4
    assert pool.slot[0][12] == -1 and pool.slot[0][13] == -1 and pool.slot[0][14] == -1


def test_prefetch_caps_after_skipping_resident() -> None:
    """A resident expert in the ranking does not consume one of the K new prefetch slots."""
    E, C = 16, 6
    pool = Recorded(C=C, E=E, layers=(0,))
    pool.prefetch_slots = 2
    pool.demand_C = {0: 4}
    pool.serve(0, np.array([2]))
    pool.done.clear()
    pool.prefetch(0, np.array([2, 10, 11, 12], np.int64))
    assert pool.slot[0][10] >= 4 and pool.slot[0][11] >= 4
    assert pool.slot[0][12] == -1
    assert pool.prefetched == 2


def test_prefetch_preserves_caller_ranking() -> None:
    """A descending predicted ranking is not sorted before the K cap."""
    pool = Recorded(C=6, E=16, layers=(0,))
    pool.prefetch_slots = 2
    pool.demand_C = {0: 4}
    pool.prefetch(0, np.array([13, 12, 11, 10], np.int64))
    assert pool.slot[0][13] >= 4 and pool.slot[0][12] >= 4
    assert pool.slot[0][11] == -1 and pool.slot[0][10] == -1


def test_prefetch_without_reserved_slots() -> None:
    """The cap is only for K > 0; the no-extra-slots path keeps its old behavior."""
    pool = Recorded(C=6, E=16, layers=(0,))
    pool.prefetch(0, np.array([10, 11, 12, 13], np.int64))
    assert pool.prefetched == 4
    assert all(pool.slot[0][e] >= 0 for e in (10, 11, 12, 13))


def test_prefetch_lru_rotates_between_calls() -> None:
    """Distinct stamps in one lookahead make the next lookahead evict the oldest slot, not always slot C."""
    pool = Recorded(C=6, E=16, layers=(0,))
    pool.prefetch_slots = 2
    pool.demand_C = {0: 4}
    pool.prefetch(0, np.array([10, 11], np.int64))
    pool.prefetch(0, np.array([12], np.int64))
    assert pool.slot[0][10] == -1 and pool.slot[0][11] >= 4 and pool.slot[0][12] >= 4


def test_prefetch_skips_last_layer(monkeypatch: pytest.MonkeyPatch) -> None:
    """The last MoE layer has no next layer in its step: no x read and no empty prediction job."""
    E, C, off = 16, 8, 64
    pool = Recorded(C=C, E=E, layers=(0, 3))
    pitch = 320
    cp = {0: 1024, 3: 1024 + 2 * COLS * pitch}
    dev = SimpleNamespace(act=np.zeros(off + 2 * 4 * 16 + 4 * COLS * pitch + 2048, np.uint8))
    dev.view = lambda name: dev.act
    dev.flush_lines = lambda name, offsets: None
    dev.fetch = lambda name, o, n: None
    cuts = P.Cuts(pool, dev, cp, pitch, 4, moe_in={0: (off, 16), 3: (off, 16)}, prefetch=2)
    monkeypatch.setattr(cuts, "_read_x", lambda L: pytest.fail("the last layer must not read x"))
    cuts._schedule_prefetch(1)  # (the second and last MoE layer)
    assert cuts._pf_fut == {} and pool.cut_pred_n == 0


def test_prewarm_pinned_through_prefill_settle() -> None:
    """A prewarmed hot set stays pinned through a prefill settle: a visit that uses other experts leaves the
    prewarmed slots alone (the ring served its misses); the decode's misses still evict by LRU."""
    E, C = 16, 4
    pool = Recorded(C=C, E=E, layers=(0,))
    pool.prewarm({0: [5, 3, 7]})
    assert pool.prewarm_pinned == {0}
    # (a prefill visit with experts that the slots do not hold: _settle must not replace the pinned hot set)
    pool.prefill_s = 0
    pool.expert_pinned = pool.expert[0].copy()
    # emulate a routing of expert 1 (counts) with a pending _Visit: set slots via _settle's expectation
    # (done through serve: the prewarm is pinned, so a miss goes into a non-pinned slot? pinned blocks _settle only)
    pool.serve(0, np.array([1]))
    assert 1 in pool.expert[0]  # (serve evicts the least recent slot: one prewarmed slot holds 1 now)
    # the prefill settle test: pinned layers' _settle returns without change
    from artlite.moe.pool import _Visit
    v = _Visit(L=0, at=np.zeros(E, np.int64), counts=np.zeros(E, np.int64), packs=[], fills=0)
    v.counts[2] = 1
    pool._pending[0] = v
    before = pool.expert[0].copy()
    pool._settle(0)
    assert np.array_equal(pool.expert[0], before)  # (unchanged by the pinned settle)


@pytest.mark.parametrize("slots", [4, 8])
def test_cuts_les(slots: int) -> None:
    """LES's cuts: the routing cut serves the layer's experts and splits the routing's items into the resident and the
    missing pass (each pass's metadata: its items in the routing's order, M_NT / M_NTH, M_LES 1 and 2; the resident
    pass's packets in the routing's objects, the missing pass's in the layer's LES region; every BD's address the
    expert's slot's run); the pack cut packs the misses into their slots. A pass of no items is its sentinel."""
    from artlite.decode import protocol as M
    from artlite.moe import steps

    E, C = 64, 24
    pool = Recorded(C=C, E=E, layers=(0, 3))
    pitch = steps.cp_bytes(slots) + 4352  # (a column's routing objects and expert object: the overlay's pitch)
    base_at = 4096
    cp = {L: base_at + i * (COLS * pitch + COLS * 4352 + 1024) for i, L in enumerate(pool.layers)}
    les = {L: cp[L] + COLS * pitch for L in pool.layers}
    size = cp[3] + COLS * pitch + COLS * 4352 + 1024
    act = np.zeros(size, np.uint8)
    dev = SimpleNamespace(act=act)
    dev.view = lambda name: act
    dev.flush_lines = lambda name, offs: None
    dev.fetch = lambda name, *a: None
    cuts = P.Cuts(pool, dev, cp, pitch, slots, les=les, a_chain=4 if slots == 8 else 1, a_packet=3)
    words = act.view(np.uint32)
    U = [40, 3, 17, 60, 8, 21, 33, 50, 12]
    items = [[(U[c], 0, 1)] for c in range(COLS)]
    items[0].append((U[-1], 0, 0))
    items[1].append((U[-1], 1, 1))
    if slots == 8:
        items[2] += [(e, 0, 1) for e in (1, 2, 4, 5, 6)]
    used = sorted({e for c in items for e, _, _ in c})
    pbm, mw = steps.MR.rbuf_meta(slots), steps.MR.les_meta_words(slots)
    ia, iw, ta = steps.MR.item_at(slots), steps.MR.item_words(slots), steps.MR.tpl_at(slots)

    mw = steps.MR.les_meta_words(slots)

    def em_of(c: int, L: int) -> np.ndarray:
        m = np.zeros(mw, np.int32)
        m[0], m[1], m[24] = 1 << 5 | 1 << 21, C, len(items[c])  # (F_MAIN | F_EXPERT, M_NS, M_NITEM)
        m[M.M_RTGU], m[M.M_RTDN] = 3, 2  # (per = 5 A objects an item's half)
        for i, (e, h0, h1) in enumerate(items[c]):
            m[ia + iw * i] = e | h0 << 8 | h1 << 9
            for s in range(min(4, slots)):
                m[ia + iw * i + 1 + s] = np.float32(0.5).view(np.int32)
        m[M.M_NT] = sum((h1 - h0 + 1) * 5 for _, h0, h1 in items[c])
        m[M.M_NTH] = 0
        return m

    # (the place of the expert object's metadata in a column's routing objects: cp + XB + 4 * rbuf_meta)
    def em_at(L: int, c: int) -> int:
        return (cut_at(L, c) + 4 * pbm) // 4

    def cut_at(L: int, c: int) -> int:
        return cp[L] + c * pitch

    # (the routing's metadata, written where the NPU's drain put it; the LES region's templates: the host's)
    for L in pool.layers:
        for c in range(COLS):
            a = (cut_at(L, c) + 4 * pbm) // 4
            words[a:a + mw] = em_of(c, L)
            la = (les[L] + c * 4352) // 4
            words[la:la + mw] = 0
            words[la + ta:la + ta + 2 * steps.META] = 7  # (the host's template words: kept)
    L = 3
    base = BASE + pool.first[L].offset
    items_all = [a for a in items]
    # (the pool before the cut: the first used[-2] experts resident (their slots, id order), the last two missing)
    slot = {e: s for s, e in enumerate(used)}
    resident = set(used[:-2])
    for e in resident:
        pool.slot[L][e] = slot[e]
        pool.expert[L][slot[e]] = e
        pool.last[L][slot[e]] = 1
    pool.clock = 1
    cuts.begin()  # (the probe words zeroed, as before a step)
    for c in range(COLS):
        pk = MR.packet_words(items_all[c], base=base, stride=STRIDE, a_packet=3, slots=slots)
        at = cut_at(L, c) // 4
        words[at:at + pk.size] = pk
    cuts.cut(2)  # (cut 2 k = the routing cut of layer k, cut 2 k + 1 its pack cut: layers [0, 3])
    assert cuts._events == [("routing", L)]
    assert pool.done == [] and pool.misses == len(used) - len(resident) and pool.uses == len(used)
    assert all(pool.slot[L][e] == slot[e] for e in used)
    per = 5
    for c in range(COLS):
        a = em_at(L, c)
        res = words[a:a + mw].astype(np.int32)
        la = (les[L] + c * 4352) // 4
        mis = words[la:la + mw].astype(np.int32)
        ritems = [it for it in items_all[c] if it[0] in resident]
        mitems = [it for it in items_all[c] if it[0] not in resident]
        assert res[M.M_LES] == 1 and mis[M.M_LES] == (2 if ritems else 0), c
        assert res[M.M_NITEM] == len(ritems) and mis[M.M_NITEM] == len(mitems), c
        assert res[M.M_NT] == sum((h1 - h0 + 1) * per for _, h0, h1 in ritems)
        assert mis[M.M_NT] == sum((h1 - h0 + 1) * per for _, h0, h1 in mitems)
        assert words[la + ta:la + ta + 2 * steps.META].view(np.int32).tolist() == [7] * (2 * steps.META)
        for k, (e, h0, h1) in enumerate(ritems):
            assert res[ia + iw * k] == e | h0 << 8 | h1 << 9
            assert res[ia + iw * k + 1:ia + iw * k + 1 + min(4, slots)].view(np.float32).tolist() == [0.5] * min(4, slots)
        for k, (e, h0, h1) in enumerate(mitems):
            assert mis[ia + iw * k] & 255 == e
        # (the packets: the resident pass's in the routing region, the missing pass's in the LES region)
        want_r = MR.packet_words([(slot[e], h0, h1) for e, h0, h1 in ritems], base=base, stride=STRIDE, a_packet=3,
                                 slots=slots) if ritems else MR.les_empty(slots)
        want_m = MR.packet_words([(slot[e], h0, h1) for e, h0, h1 in mitems], base=base, stride=STRIDE, a_packet=3,
                                 slots=slots) if mitems else MR.les_empty(slots)
        pk = (cut_at(L, c)) // 4
        assert np.array_equal(words[pk:pk + want_r.size], want_r), c
        pklen = steps.MR.les_pk_len(slots)
        assert np.array_equal(words[la + steps.MR.les_pk_word(slots):la + steps.MR.les_pk_word(slots) + pklen],
                              want_m[:pklen]), c
    assert pool.done == []
    cuts.cut(3)  # (the pack cut of layer 3: the misses packed into their slots)
    assert cuts._events[-1] == ("pack", L)
    assert pool.done == [(L, [(e, pool.slot_at(L, slot[e])) for e in used if e not in resident])]  # (the misses in id order)


def test_cuts_les_all_resident() -> None:
    """LES's routing cut with every expert resident and one with none: the passes' sentinels."""
    E, C = 16, 16
    pool = Recorded(C=C, E=E, layers=(0,))
    slots = 4
    from artlite.decode import protocol as M
    from artlite.moe import steps

    pitch = steps.cp_bytes(slots) + 4352
    cp = {0: 4096}
    les = {0: cp[0] + COLS * pitch}
    act = np.zeros(les[0] + COLS * 4352 + 1024, np.uint8)
    dev = SimpleNamespace(act=act)
    dev.view = lambda name: act
    dev.flush_lines = lambda name, offs: None
    dev.fetch = lambda name, *a: None
    cuts = P.Cuts(pool, dev, cp, pitch, slots, les=les)
    # (every expert resident: prewarm the slots with the experts the routing uses)
    ids = list(range(8))
    pool.slot[0][:] = -1
    pool.expert[0][:] = -1
    pool.slot[0][ids] = np.arange(len(ids))
    pool.expert[0][np.arange(len(ids))] = ids
    words = act.view(np.uint32)
    pbm, ia = steps.MR.rbuf_meta(slots), steps.MR.item_at(slots)
    mw = steps.MR.les_meta_words(slots)
    items = [[(ids[c], 0, 1)] for c in range(COLS)]
    cuts.begin()
    for c in range(COLS):
        a = (cp[0] + c * pitch + 4 * pbm) // 4
        m = np.zeros(mw, np.int32)
        m[0], m[1], m[24] = 1 << 5 | 1 << 21, C, 1
        m[M.M_RTGU], m[M.M_RTDN] = 3, 2
        m[ia] = ids[c] | 1 << 9
        m[M.M_NT] = 2 * 5
        words[a:a + mw] = m
        pk = MR.packet_words(items[c], base=BASE, stride=STRIDE, a_packet=3, slots=slots)
        words[(cp[0] + c * pitch) // 4:(cp[0] + c * pitch) // 4 + pk.size] = pk
    cuts.cut(0)  # (the routing cut: every item resident)
    la = (les[0] + 0) // 4
    assert words[la + M.M_LES] == 2 and words[la + M.M_NITEM] == 0
    assert np.array_equal(words[la + steps.MR.les_pk_word(slots):la + steps.MR.les_pk_word(slots) + steps.MR.les_pk_len(slots)],
                          MR.les_empty(slots))
    a = (cp[0] + 0 * pitch + 4 * pbm) // 4
    assert words[a + M.M_LES] == 1 and words[a + M.M_NITEM] == 1
    assert sorted(pool.done) == [] and pool.misses == 0
    cuts.cut(1)
    assert pool.done == []


def test_cuts_les_async_pack_waits() -> None:
    """LES async: the routing cut submits the misses' pack (the shared buffer copied: the next cut's serve overwrites
    it), the pack cut waits for it (the missing pass is dispatched after: the run's output is then deterministic). A
    fake executor runs the job only at the future's ``result()``: nothing is packed at the routing cut, everything at
    the pack cut."""
    E, C = 16, 16
    pool = Recorded(C=C, E=E, layers=(0,))
    slots = 4
    from artlite.decode import protocol as M
    from artlite.moe import steps

    pitch = steps.cp_bytes(slots) + 4352
    cp = {0: 4096}
    les = {0: cp[0] + COLS * pitch}
    act = np.zeros(les[0] + COLS * 4352 + 1024, np.uint8)
    dev = SimpleNamespace(act=act)
    dev.view = lambda name: act
    dev.flush_lines = lambda name, offs: None
    dev.fetch = lambda name, *a: None
    cuts = P.Cuts(pool, dev, cp, pitch, slots, les=les)
    cuts._les_async = True  # (the sidecar path's: forced here; the fake executor below is the worker)

    from collections.abc import Callable

    class Fut:
        def __init__(self, fn: Callable[[], object]) -> None:
            self.fn, self.ran, self.val = fn, False, None

        def result(self):
            if not self.ran:
                self.val = self.fn()
                self.ran = True
            return self.val

    class Deferred:
        """An executor whose job runs in ``result()`` (never at ``submit``)."""

        def __init__(self) -> None:
            self.jobs = []

        def submit(self, fn: Callable[[], object]) -> Fut:
            fut = Fut(fn)
            self.jobs.append(fut)
            return fut

    cuts._pack_exec = Deferred()
    words = act.view(np.uint32)
    pbm, ia = steps.MR.rbuf_meta(slots), steps.MR.item_at(slots)
    mw = steps.MR.les_meta_words(slots)
    items = [[(0, 0, 1)] for _ in range(COLS)]  # (expert 0: the miss; serve puts it into a slot)
    cuts.begin()
    for c in range(COLS):
        a = (cp[0] + c * pitch + 4 * pbm) // 4
        m = np.zeros(mw, np.int32)
        m[0], m[1], m[24] = 1 << 5 | 1 << 21, C, 1
        m[M.M_RTGU], m[M.M_RTDN] = 3, 2
        m[ia] = 0 | 1 << 9
        m[M.M_NT] = 2 * 5
        words[a:a + mw] = m
        pk = MR.packet_words(items[c], base=BASE, stride=STRIDE, a_packet=3, slots=slots)
        words[(cp[0] + c * pitch) // 4:(cp[0] + c * pitch) // 4 + pk.size] = pk
    cuts.cut(0)  # (the routing cut: the miss submitted, not packed)
    assert pool.done == [] and len(cuts._pack_exec.jobs) == 1 and cuts._pack_fut is not None
    assert cuts.les_m[0] == 1
    pool.missed[:] = -1  # (the next likely cut's serve would overwrite the shared buffer; ours was copied)
    cuts.cut(1)  # (the pack cut: the job run and waited for before returning)
    assert cuts._pack_fut is None and cuts._pack_exec.jobs[0].ran
    slot = int(pool.slot[0][0])
    assert pool.done == [(0, [(0, pool.slot_at(0, slot))])]
    assert pool.misses == 1 and pool.uses == 1


def test_wait_counters_in_stats() -> None:
    """The pool's report names the cut waits (prediction / prefetch job, their counts and seconds) and the prediction
    jobs' worker/queue/xread times (the ``_wait`` split of the LES trace's setup)."""
    pool = Recorded(C=8, E=16, layers=(0, 3))
    pool.cut_wait_pf_s = 0.004; pool.cut_wait_pf_n = 2
    pool.cut_wait_job_s = 0.010; pool.cut_wait_job_n = 4
    pool.cut_pred_n = 4; pool.cut_pred_work_s = 0.010; pool.cut_pred_queue_s = 0.0005; pool.cut_xread_s = 0.0002
    s = pool.stats()
    assert "cut waits: prediction 2 x 0.004 ms" in s or "cut waits: prediction 2 x" in s, s
    assert "prefetch job 4 x" in s and "pred jobs 4" in s, s


class Priced(Recorded):
    """A pool whose packs take 20 ms each (``decode_s``): ``Cuts``' step pack seconds."""

    def pack(self, L: int, experts: list[tuple[int, int]], *, few: bool = True, release: bool = True) -> float:
        super().pack(L, experts, few=few, release=release)
        return 0.020


def test_note_step() -> None:
    """``ExpertPool.note_step`` keeps a per-S EWMA of a verify step's demand misses and of the pack seconds its wall
    paid (warm-up: 1 / n until ``STEP_EWMA``) and ``pack_per_miss`` the seconds a demand miss cost; ``step_pack(S)``
    returns the measured EWMA of S, for an unmeasured S ``pack_per_miss`` times the misses' interpolated shape, 0
    before any step; ``stats`` reports it."""
    pool = Recorded(C=4, E=16)
    assert pool.step_pack(1) == 0.0 and pool.step_pack(4) == 0.0 and "step demand packs" not in pool.stats()
    pool.note_step(4, 5, 0.080)
    assert pool.step_pack(4) == pytest.approx(0.080) and pool.step_misses[4] == 5.0 and pool.step_count[4] == 1
    assert pool.pack_per_miss == pytest.approx(0.080 / 5)
    pool.note_step(4, 1, 0.020)
    assert pool.step_pack(4) == pytest.approx(0.5 * 0.080 + 0.5 * 0.020)  # (n=2: the warm-up's 0.5, not 0.2)
    assert pool.step_misses[4] == pytest.approx(0.5 * 5 + 0.5 * 1) and pool.step_count[4] == 2
    assert pool.pack_per_miss == pytest.approx(0.5 * 0.016 + 0.5 * 0.020)
    assert pool.step_pack(8) == pytest.approx(pool.pack_per_miss * 3.0 * 8 / 4)  # (misses interpolated, then scaled)
    assert pool.step_pack(1) == pytest.approx(pool.pack_per_miss * 3.0 / 4)
    assert "step demand packs" in pool.stats() and "S=4" in pool.stats() and "ms a miss" in pool.stats()


def test_step_pack_monotone() -> None:
    """An unmeasured S is interpolated between its measured neighbours (``pack_per_miss`` times the misses' shape), and
    ``step_pack`` is monotone non-decreasing in S: a measured pair of packs that falls (another state) is read as the
    running maximum for the wider step."""
    pool = Recorded(C=4, E=16)
    pool.note_step(1, 1, 0.002)  # (2 ms a miss)
    pool.note_step(4, 9, 0.018)
    assert pool.pack_per_miss == pytest.approx(0.002)
    P = [pool.step_pack(S) for S in range(1, 5)]
    assert P[1] == pytest.approx(0.002 * (1 + (9 - 1) / 3))  # (the misses interpolated: 1 .. 9)
    assert P[2] == pytest.approx(0.002 * (1 + (9 - 1) * 2 / 3))
    assert P[0] == pytest.approx(0.002) and P[3] == pytest.approx(0.018)
    assert all(b >= a for a, b in itertools.pairwise(P))
    q = Recorded(C=4, E=16)
    q.note_step(2, 3, 0.006)
    q.note_step(3, 4, 0.004)  # (measured in another state: a fall)
    Q = [q.step_pack(S) for S in range(1, 5)]
    assert q.step_pack(3) == pytest.approx(q.step_pack(2))  # (the running maximum)
    assert Q[4 - 1] >= Q[3 - 1] >= Q[2 - 1] >= Q[1 - 1] >= 0.0


def test_cuts_note_step() -> None:
    """The cuts' demand packs are the seconds a step's wall paid (``Cuts.step_pack``: the served packs of the cut);
    the next ``begin`` notes the step's S, misses and pack seconds into the pool (``note_step``)."""
    E, C = 64, 24
    pool = Priced(C=C, E=E, layers=(0, 3))
    pitch = 320
    cp = {0: 1024, 3: 1024 + 2 * COLS * pitch}
    dev = SimpleNamespace(act=np.zeros(4 * COLS * pitch + 1024, np.uint8))
    dev.view = lambda name: dev.act
    dev.flush_lines = lambda name, offsets: None
    cuts = P.Cuts(pool, dev, cp, pitch, 4)
    cuts.S = 2  # (a verify step of two slots)
    words = dev.act.view(np.uint32)
    U = [40, 3, 17, 60, 8, 21, 33, 50, 12]
    items = [[(U[c], 0, 1)] for c in range(COLS)]
    items[0].append((U[-1], 0, 0))
    items[1].append((U[-1], 1, 1))
    used = sorted({e for c in items for e, _, _ in c})

    def write(L: int) -> None:
        base = BASE + pool.first[L].offset
        for c, p in enumerate(packets(items, base=base, slots=4)):
            at = (cp[L] + c * pitch) // 4
            words[at:at + len(p)] = p

    cuts.begin()  # (snapshots S=2, pool.misses)
    assert cuts.step_pack() == 0.0
    write(0)
    cuts.cut(0)
    assert cuts.step_pack() == pytest.approx(0.020) and pool.step_count == {}
    cuts.step_done()  # (the step's end: noted now)
    assert pool.step_count == {2: 1} and pool.step_pack(2) == pytest.approx(0.020)
    assert pool.step_misses[2] == len(used) and cuts.step_pack() == 0.0
    cuts.begin()  # (the next step: no second note of the same step)
    assert pool.step_count == {2: 1}


def test_cuts_step_pack_les() -> None:
    """A LES layer's pack seconds are the ones its wall pays: the sync ``demand_pack``'s seconds, or the async job's
    wait (the pack itself overlapped the resident pass) — ``Cuts.step_pack`` sums them."""
    E, C = 64, 24
    pool = Recorded(C=C, E=E, layers=(0, 3))
    pitch = 320
    cp = {0: 1024, 3: 1024 + 2 * COLS * pitch}
    dev = SimpleNamespace(act=np.zeros(4 * COLS * pitch + 1024, np.uint8))
    dev.view = lambda name: dev.act
    dev.flush_lines = lambda name, offsets: None
    cuts = P.Cuts(pool, dev, cp, pitch, 4, les={0: 4096, 3: 8192}, a_chain=1)
    cuts.S = 2
    cuts.begin()
    cuts.pack_les(0)  # (no misses: nothing packed)
    assert cuts.step_pack() == 0.0
    calls: list[int] = []

    def slow(L: int, misses: np.ndarray) -> None:
        calls.append(len(misses))
        time.sleep(0.004)

    pool.demand_pack = slow
    cuts.les_m[0] = 1
    cuts.pack_les(0)  # (a sync pack: ``demand_pack``'s seconds)
    assert calls == [1] and cuts.step_pack() > 0.003
    # (an async job: the wait, the pack's work on another thread)
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(1) as ex:
        cuts._pack_fut = ex.submit(time.sleep, 0.005)
        cuts.pack_les(0)
    assert cuts._pack_fut is None and cuts.step_pack() > 0.007
