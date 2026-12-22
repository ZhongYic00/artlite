"""An exact expert pool: an MoE model whose weight image holds C of each layer's E experts (``decode.image``'s ``pool``)
and packs the others from the model file when a token routes to them. Every routed expert runs, from its slot, so the
outputs are the resident image's bit for bit; the image takes C / E of the experts' memory (Qwen4-35B-A3B UD-IQ4_XS at
128 of 256 slots: 11.24 GB instead of 20.13).

The decode (``Cuts``): a step's transaction is cut after each MoE layer's routing (``moe.steps``: the part ends once the
routing's objects are in DDR, with nothing in flight; the next one pushes the shared expert's down, then the routing's
control packets). While the part ends, the host reads the layer's control packets in DDR (each column's: ``probes``, a
header word of each of their 64-byte lines, zeroed before the step, all nonzero once the drain wrote them), takes the
experts from their addresses (the helper core computes expert e's half h at the layer's slab base + (2 e + h) stride
as if every expert were resident), makes them resident (``ExpertPool.serve``: a per-layer LRU over the slots, a missing
expert packed from the file into the least recently used slot that the step does not use), rewrites the addresses to
their slots, and queues the next part (``_native.moe_pool_cut``: ~2 us without a miss). The NPU waits for it: a layer
whose experts are all resident costs ~80 us on Strix Halo, a miss its pack besides (~0.21 ms from the page cache).

The prefill (``moe.prefill``): a chunk's MoE layers are visited in its program's order, and the experts that the slots
do not hold pass through a ring of two layers' runs (the image's staging area). A worker thread packs visit k's E - C
non-resident experts into the ring's half k % 2 ahead (``chunk``: the first two visits, before the program starts;
``route``: visit k + 1, once visit k - 1's experts have run), all of them since a chunk's routing is known only at its
router and a chunk of 4096 tokens uses nearly every expert, in batches of ``STAGE_BATCH``: a batch that starts once the
visit's routing is known packs only the experts the chunk uses. A chunk of fewer than ``AHEAD_TOKENS`` valid tokens,
whose layers take a few ms and which uses few experts that the slots do not hold, packs each visit's at its routing,
only those it uses. The host waits for them only before the experts' GEMMs (``ready``), so that the packs run while
the NPU computes the layers before, or the layer's shared expert. Once a visit's experts have run (at the next visit's
routing, or after the program: ``finish``), its slots take the C experts the chunk used most (on ties the resident
ones), copied from the ring into the slots of the least used (``_settle``): after a prompt the slots hold its last
chunk's most used experts. A pool never filled takes the lowest ids into its empty slots at its first visit (a short
chunk's: the experts it uses). The decode waits for the worker's last job before its first step (``settle``).

A pack reads the tensors' rows through the file's mapping (from the page cache, else the disk) and gives the layer's
tensors' pages back after (``GGUFFile.release``: whole tensors, as a page fault maps the pages around the expert's too):
the process's RSS does not grow with the experts it read. From the page cache an expert packs in ~0.12 ms in a chunk's
batch and ~0.21 ms alone in a decode step, from the disk in ~1.4 ms (scattered reads of 0.6 MB, ~1.3 GB/s on Strix
Halo's SSD).

The sidecar (``--moe-sidecar``, built offline by ``models.moe_sidecar``): the hot experts packed as slot runs in one
binary file, each 4096-byte aligned with a CRC32. A pack serves the experts the sidecar has from it (buffered
``pread`` into the slot, or with ``--moe-direct`` ``O_DIRECT`` through a 4096-byte aligned staging buffer, then a
copy), the others by the original path (the GGUF mapping, ``_pack_tiles``); the file's pages are given back only for
the fallback packs. The manifest is checked against the image and the GGUF at the pool's creation
(``load_sidecar``: layout, slots, ``run_bytes``, slab regions, model files)."""

import json
import os
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np
from ml_dtypes import bfloat16

from .. import _native, portable, settings, txn
from ..decode.image import _pack_tiles
from ..decode.protocol import M_FLAGS, M_LES, M_NITEM, M_NT, M_NTH, XB, packed_slots
from ..gguf_model import GGUFFile, _hint
from ..operators.design import COLS
from . import route as MR
from .sidecar import Sidecar, SidecarReader, load_sidecar

# a miss's pack: one expert's tiles (1.78 MB of UD-IQ4_XS) in items of 64 rows on up to 12 threads, one a core
# (Strix Halo: ~0.17 ms from the page cache; 8 threads of 128 rows ~0.22)
PACK_THREADS, PACK_ROWS = max(1, min(12, (os.cpu_count() or 2) // 2)), 64
STAGE_BATCH = 16  # (a prefill visit's packs ahead in batches of 16 experts, 28 MB of UD-IQ4_XS: ~2 ms on Strix Halo)
AHEAD_TOKENS = 320  # (a chunk of fewer valid tokens packs a visit's experts at its routing, only those it uses:
# faster below ~320 tokens on Strix Halo, as a short chunk uses few experts that the slots do not hold)
POLL_S = 2.0  # (a cut's wait for its packets at most: the driver's hang detection)
STEP_EWMA = 0.2  # (``ExpertPool.note_step``: a step's demand misses and pack seconds, the EWMA's weight; fresher
# than the planner's step times, whose EWMA is 0.05)


@dataclass(slots=True)
class _Visit:
    """A prefill visit's experts: its layer, their runs (``at``), its routing's counts once known (``route``), the
    packs (the first ``fills``: empty slots'), how many of them the worker took (``_stage``), its last job."""

    L: int
    at: np.ndarray
    counts: np.ndarray | None
    packs: list[tuple[int, int]]
    fills: int
    done: int = 0
    job: Future | None = None


def _step_interp(table: dict[int, float], S: int) -> float:
    """An S's value from a per-S EWMA table (``step_misses``, ``step_pack_s``): its own, else linear between the
    measured neighbours (from the nearest one, scaled, at the ends)."""
    if S in table:
        return table[S]
    ks = sorted(table)
    lo = [k for k in ks if k < S]
    hi = [k for k in ks if k > S]
    if lo and hi:
        a, b = lo[-1], hi[0]
        return table[a] + (table[b] - table[a]) * (S - a) / (b - a)
    x = lo[-1] if lo else hi[0]
    return table[x] * S / x


class ExpertPool:
    """The slots of a pooled image (``image.pool`` C per MoE layer) in its buffer ``out`` (uint8; ``base``: its device
    address): which expert each slot holds, an LRU clock per slot, the packs."""

    def __init__(self, image: Any, gguf: GGUFFile, out: np.ndarray, base: int, *, threads: int = 0,
                 sidecar: str | Sidecar | None = None, direct: bool = False, drop: bool = False, merge: int = 4,
                 prefetch: int = 0, verify: bool = True):
        assert image.pool > 0 and image.slabs, "an image of an expert pool"
        self.img, self.gguf, self.out, self.base = image, gguf, out, base
        self.merge = int(merge)
        # (the sidecar manifest checked against this image and this GGUF, and its reader; None: no sidecar)
        self.sidecar: Sidecar | None = None
        self.sidecar_reader: SidecarReader | None = None
        if sidecar is not None:
            if isinstance(sidecar, Sidecar):  # (a manifest loaded for another image: checked against this one)
                sidecar.check_image(image)
                self.sidecar = sidecar
            else:
                self.sidecar = load_sidecar(sidecar, image=image, gguf=gguf)
            self.sidecar_reader = self.sidecar.reader(direct=direct, drop=drop, verify=verify)
            self.direct = bool(direct)
        else:
            self.direct = False
        # (the packs' experts served by the sidecar, those packed by the original path; the sidecar's seconds, the
        # fallback packs' seconds)
        self.sidecar_s = 0.0
        self.sidecar_hits = self.sidecar_fallback = 0
        self.fallback_s = 0.0
        self.E = image.slabs[0].cols // 2
        self.layers = list(dict.fromkeys(r.layer for r in image.slabs))
        self.layer_C = {L: (image.pool_of(L) if hasattr(image, "pool_of") else image.pool) for L in self.layers}
        self.C = max(self.layer_C.values())  # (the largest layer's slots: the shared miss buffer)
        self.prefetch_slots = max(0, int(prefetch))  # (the last K slots of each layer: the lookahead's, never demand's)
        self._sidecar_pool: ThreadPoolExecutor | None = None
        self._demand_cond = threading.Condition()
        self._demand_active = 0
        self._demand_waits = 0
        self.cut_wait_pf_s = 0.0  # (``Cuts._wait``: seconds and counts, the prediction / prefetch-job futures waited for)
        self.cut_wait_pf_n = 0
        self.cut_wait_job_s = 0.0
        self.cut_wait_job_n = 0
        self.cut_pred_n = 0  # (prediction jobs submitted)
        self.cut_pred_work_s = 0.0  # (their worker time)
        self.cut_pred_queue_s = 0.0  # (the worker's start after the submit)
        self.cut_xread_s = 0.0  # (the router input read on the cut thread)
        self.demand_wait_s = 0.0  # (a prefetch job's wait for the demand's pack: ``_demand_active``)
        self.prefetch_skipped = 0  # (``MOE_PREFETCH_DECOUPLE``: a not-yet-packing prefetch job dropped at a cut)
        self._pf_state: dict[int, str] = {}  # (a prefetch job's phase per layer: packing; the cancel/start handshake)
        self._pf_state_lock = threading.Lock()
        self.demand_C = {L: max(1, self.layer_C[L] - self.prefetch_slots) for L in self.layers}
        self.prewarm_pinned: set[int] = set()  # (layers whose prewarmed hot set stays pinned through prefill settle)
        # (a decode step's S: its demand misses and the seconds its wall paid for their packs; ``note_step``'s EWMAs:
        # the planner's ``SpeculativeMixin._moe_step_extra``)
        self.step_misses: dict[int, float] = {}
        self.step_pack_s: dict[int, float] = {}
        self.step_count: dict[int, int] = {}
        self.pack_per_miss = 0.0  # (seconds a demand miss cost: the EWMA of ``pack_s / misses`` for an unmeasured S)
        self._pmp_n = 0
        self.ring = max(self.E - c for c in self.layer_C.values())  # (a ring half: the most experts a visit packs)
        self.first = {L: next(r for r in image.slabs if r.layer == L) for L in self.layers}  # (a layer's slab base)
        self.expert = {L: np.full(self.layer_C[L], -1, np.int64) for L in self.layers}  # (a slot's expert, -1: empty)
        self.slot = {L: np.full(self.E, -1, np.int64) for L in self.layers}  # (each expert's slot, -1: not resident)
        self.last = {L: np.zeros(self.layer_C[L], np.int64) for L in self.layers}  # (a slot's last use: ``clock``)
        self.clock = 0
        self.missed = np.empty((self.C, 2), np.int64)  # (a step's misses: expert, slot)
        self.threads = threads or PACK_THREADS
        self._blocks: dict[int, list] = {}
        self._mapped: set[int] = set()  # (layers whose packs left the file's pages mapped: ``release``)
        self._pages_lock = threading.Lock()
        self._tensors = {L: sorted({t for r in image.slabs if r.layer == L for b in r.blocks for t in b.tensors})
                         for L in self.layers}
        # (the decode's expert uses, those missed, its packs' seconds; the prefill's experts packed into the ring, into
        # slots, the worker's seconds, the host's waits for it)
        self.uses = self.misses = self.staged = self.slotted = 0
        self.decode_s = self.prefill_s = self.wait_s = 0.0
        self.prefetched = self.prefetch_misses = 0  # (the decode's lookahead: experts predicted, misses packed)
        self.prefetch_evicted_demand = 0  # (with prefetch slots: never >0, for tests)
        self.demand_slot_boundary = self.demand_C
        self.prefetch_s = 0.0
        self.prefetch_reused = 0  # (predicted experts that a demand found resident)
        self.prefetch_hits = 0  # (predicted experts actually packed by prefetch and later used by demand)
        self._pf_packed: dict[int, set[int]] = {}
        self.momentum_applied = 0  # (lookahead predictions with a logit-residual momentum term)
        self.wn_experts = self.wn_ranges = self.wn_bytes = 0  # (the lookahead's MADV_WILLNEED hints)
        self.wn_s = 0.0
        self._parts_cache: dict[int, list] = {}
        self.prewarmed = 0
        self.layer_uses = dict.fromkeys(self.layers, 0)
        self.layer_misses = dict.fromkeys(self.layers, 0)
        self.layer_prefetch = dict.fromkeys(self.layers, 0)
        self.layer_prefetch_misses = dict.fromkeys(self.layers, 0)
        # (the prefill: the chunk's visits (layers), the next one to route, whether they are packed ahead, the visits
        # packed and not settled; the worker thread, its last job)
        self._visits: list[int] = []
        self._k, self._early = 0, True
        self._pending: dict[int, _Visit] = {}
        self._worker: ThreadPoolExecutor | None = None
        self._last: Future | None = None

    def slot_at(self, L: int, s: int) -> int:
        """Slot s's run in the image (byte offset)."""
        r = self.first[L]
        return r.offset + 2 * s * r.col_stride

    def stride(self, L: int) -> int:
        """A half's bytes of layer L's experts (the slab regions' column stride)."""
        return self.first[L].col_stride

    # ------------------------------------------------------------------
    # Packing
    # ------------------------------------------------------------------

    def pack(self, L: int, experts: list[tuple[int, int]], *, few: bool = True, release: bool = True) -> float:
        """Pack layer L's experts (e, at) into the runs at byte ``at`` of the image (``few``: in ``threads`` threads and
        items of ``PACK_ROWS``, else one thread a core), then give the file's pages they were read from back (module
        docstring; ``release`` False: at the next ``release``). Returns its seconds."""
        if not experts:
            return 0.0
        t0 = time.perf_counter()
        rest: list[tuple[int, int]] = experts
        if self.sidecar_reader is not None:
            hit = [(e, at) for e, at in experts if (L, e) in self.sidecar.entries]
            rest = [(e, at) for e, at in experts if (L, e) not in self.sidecar.entries]
            if hit:  # (the sidecar's entries: buffered pread or O_DIRECT into an aligned staging buffer, then a copy)
                t1 = time.perf_counter()
                items = [(self.sidecar.entries[(L, e)], self.out[at:at + self.sidecar.entries[(L, e)].nbytes])
                         for e, at in hit]
                r = self.sidecar_reader
                if (len(items) > 1 and getattr(r, "direct", False)
                        and (r._direct_slot_ok is not False)):
                    # (direct-to-slot: one native FileReads batch straight into the slots, then one sfence; the
                    # Python IO pool only when the batch cannot take the slots, e.g. unaligned runs)
                    batch = getattr(r, "read_batch", None) if settings.MOE_NATIVE_BATCH.get() else None
                    if not (batch is not None and batch(items, self.out)):
                        if self._sidecar_pool is None:
                            self._sidecar_pool = ThreadPoolExecutor(max_workers=max(1, min(8, self.threads)))
                        futs = [self._sidecar_pool.submit(r.read_into_direct, en, dst) for en, dst in items]
                        for f in futs:
                            f.result()
                elif hasattr(r, "read_many"):
                    r.read_many(items, merge=self.merge)
                else:
                    for en, dst in items:
                        r.read_into(en, dst)
                self.sidecar_s += time.perf_counter() - t1
            self.sidecar_hits += len(hit)
            self.sidecar_fallback += len(experts) - len(hit)
        if rest:  # (the experts the sidecar does not hold: the original path, from the GGUF mapping)
            t1 = time.perf_counter()
            if L not in self._blocks:
                self._blocks[L] = self.img.expert_blocks(L)
            kw = {"threads": self.threads, "item_rows": PACK_ROWS} if few else {}
            _pack_tiles(self.out, self.img.place(self._blocks[L], rest), **kw)
            with self._pages_lock:
                self._mapped.add(L)
            self.fallback_s += time.perf_counter() - t1
        if release:
            self.release()
        return time.perf_counter() - t0

    def close(self) -> None:
        """Close the sidecar reader's descriptors (and the parallel read pool, if any)."""
        if self._sidecar_pool is not None:
            self._sidecar_pool.shutdown(wait=False)
            self._sidecar_pool = None
        if self.sidecar_reader is not None:
            self.sidecar_reader.close()

    def release(self) -> None:
        """Give the file's pages that packs read back (whole tensors: the page faults map the pages around an
        expert's too)."""
        with self._pages_lock:
            mapped, self._mapped = self._mapped, set()
        for L in mapped:
            for name in self._tensors[L]:
                self.gguf.release(name)

    # ------------------------------------------------------------------
    # The decode's lookahead prefetch (the host side, ``Cuts``)
    # ------------------------------------------------------------------

    def _hint_parts(self, L: int, blocks: list[tuple]) -> list[tuple[tuple[str, ...], list[np.ndarray], np.ndarray]]:
        """``expert_blocks``' parts for the hint: per part its tensor names, the packer's raw rows (``x[10]``) and its
        ``x[11]`` rows (2 E, n: the halves' rows in the part's tensor stack, -1 padding). The wire order is
        ``expert_blocks``': a slab region's block per part of ``Block.parts`` (one for a gate / up pair, one for a
        down)."""
        if L not in self._parts_cache:
            out, xs = [], iter(blocks)
            for r in self.img.slabs:
                if r.layer != L:
                    continue
                for b in r.blocks:
                    ps = (b.parts(self.img.tensor(b.tensors[0]).rows) if hasattr(b, "parts")
                          else [(None, 0, 0, b.tensors, None)])
                    for _fmt, _R, _rt, names, _rows in ps:
                        _, x = next(xs)
                        assert len(names) == len(x[10]), (r.name, names, len(x[10]))
                        out.append((tuple(names), x[10], np.asarray(x[11], np.int64)))
            self._parts_cache[L] = out
        return self._parts_cache[L]

    def willneed(self, L: int, experts: np.ndarray) -> float:
        """Ask the kernel to read into the file cache, now, the pages of layer L's ``experts`` rows (MADV_WILLNEED: per
        tensor, the experts' rows coalesced into contiguous runs); returns its seconds. The hint only reads ahead: the
        pack's reads, the slots and the counters are as without it."""
        ids = np.unique(np.asarray(experts, np.int64))
        if ids.size == 0:
            return 0.0
        t0 = time.perf_counter()
        if L not in self._blocks:
            self._blocks[L] = self.img.expert_blocks(L)
        runs: list[tuple[np.ndarray, int, int]] = []  # (file mapping, file offset, bytes); adjacent ranges merged
        ix = (2 * ids[:, None] + np.arange(2)).ravel()
        for names, raws, rows in self._hint_parts(L, self._blocks[L]):
            sel = rows[ix]  # (a part's halves: rows[2 e], rows[2 e + 1]; padding -1)
            sel = sel[sel >= 0]
            if sel.size == 0:
                continue
            if len(names) > 1:  # (each name's rows in the part's stack: its own tensor's rows, k0 .. k1)
                cuts = np.cumsum([0, *(raw.shape[0] for raw in raws)])
                parts = [(n, raw, int(k0), int(k1)) for n, raw, k0, k1 in zip(names, raws, cuts[:-1], cuts[1:])]
            else:
                parts = [(names[0], raws[0], 0, int(raws[0].shape[0]))]
            for name, raw, k0, k1 in parts:
                rsel = sel[(sel >= k0) & (sel < k1)]
                if rsel.size == 0:
                    continue
                rsel = np.sort(rsel) - k0
                rsel = rsel[np.r_[True, rsel[1:] != rsel[:-1]]] if rsel.size > 1 else rsel
                m = self.gguf._mapped(name)
                if m is None:
                    continue
                data, off, size = m
                stride, width = int(raw.strides[0]), int(raw.shape[1])
                d = np.flatnonzero(np.diff(rsel) != 1)
                starts, ends = rsel[np.r_[0, d + 1]], rsel[np.r_[d, rsel.size - 1]] + 1
                a = starts * stride + off
                b = (ends - 1) * stride + width + off
                ok = b <= off + size
                for lo, hi in zip(a[ok].tolist(), b[ok].tolist(), strict=True):
                    n = hi - lo
                    if runs and runs[-1][0] is data and runs[-1][1] + runs[-1][2] == lo:
                        runs[-1] = (data, runs[-1][1], runs[-1][2] + n)
                    else:
                        runs.append((data, lo, n))
        for data, lo, nbytes in runs:
            _hint(data, "willneed", lo, nbytes)
        self.wn_experts += len(ids)
        self.wn_ranges += len(runs)
        self.wn_bytes += sum(n for _, _, n in runs)
        self.wn_s += time.perf_counter() - t0
        return self.wn_s

    def prefetch(self, L: int, experts: np.ndarray, cancel: Any = None) -> float:
        """Pack layer L's predicted experts (distinct ids) into its slots, as ``serve`` does for the demand but without
        counting as a use; a later demand that finds them resident does not pack them again. With ``prefetch_slots``
        K > 0 the predicted experts go only into the layer's K extra slots (C .. C+K-1), so a lookahead never evicts a
        demand expert; the demand's ``serve`` sees them as residents. ``cancel`` (``MOE_PREFETCH_DECOUPLE``): a
        ``threading.Event``; a job still waiting for the demand's pack can be dropped before it changes the slot table."""
        if len(experts) == 0 or (cancel is not None and cancel.is_set()):
            return 0.0
        if self._demand_active:  # (MobiInfer demand priority: background prefetch waits for the demand's pack)
            t_w = time.perf_counter()
            with self._demand_cond:
                self._demand_waits += 1
                while self._demand_active and not (cancel is not None and cancel.is_set()):
                    self._demand_cond.wait()
                if cancel is not None and cancel.is_set():
                    return 0.0
            self.demand_wait_s += time.perf_counter() - t_w
        if cancel is not None:
            with self._pf_state_lock:
                if cancel.is_set():
                    return 0.0
                self._pf_state[L] = "packing"
        t0 = time.perf_counter()
        self.clock += 1
        if self.prefetch_slots > 0:
            slot, expert, last = self.slot[L], self.expert[L], self.last[L]
            C = self.demand_C[L]
            K = self.layer_C[L] - C
            # (a lookahead covers at most its K slots: keep the caller's ranking, skip the experts already resident
            #  before capping, and pack the new experts in file order)
            ids = np.asarray(experts, np.int64)
            ids = ids[(ids >= 0) & (ids < self.E)]
            # (distinct ids in the caller's order)
            _, first = np.unique(ids, return_index=True)
            ids = ids[np.sort(first)]
            ids = ids[slot[ids] < 0]
            if ids.size > K:
                ids = ids[:K]
            ids.sort()
            miss: list[tuple[int, int]] = []
            for e in ids:
                e = int(e)
                rel = np.arange(C, C + K, dtype=np.int64)
                empty = rel[expert[rel] < 0]
                if empty.size:
                    j = int(empty[0])
                else:
                    j = int(rel[np.argmin(last[rel])])
                old = int(expert[j])
                if old >= 0:
                    slot[old] = -1
                # (a clock per new expert: every slot in one lookahead must have a distinct LRU timestamp)
                self.clock += 1
                slot[e], expert[j], last[j] = j, e, self.clock
                miss.append((e, j))
            self.prefetched += len(ids)
            self.layer_prefetch[L] += len(ids)
            if miss:
                self.prefetch_misses += len(miss)
                self.layer_prefetch_misses[L] += len(miss)
                self._pf_packed.setdefault(L, set()).update(int(e) for e, _ in miss)
                self.prefetch_s += self.pack(L, [(e, self.slot_at(L, s)) for e, s in miss], release=False)
            return time.perf_counter() - t0
        experts = np.sort(np.asarray(experts, np.int64))  # (ascending: a layer's rows of a tensor read in file order)
        miss = np.empty((self.layer_C[L], 2), np.int64)  # (a local buffer: ``serve``'s is the demand's)
        m = _native.moe_pool_serve(np.ascontiguousarray(experts, np.int64), self.slot[L], self.expert[L], self.last[L],
                                   self.clock, miss)
        self.prefetched += len(experts)
        self.layer_prefetch[L] += len(experts)
        if m:
            self.prefetch_misses += m
            self.layer_prefetch_misses[L] += m
            self.prefetch_s += self.pack(L, [(int(e), self.slot_at(L, int(s))) for e, s in miss[:m]], release=False)
        return time.perf_counter() - t0

    def submit_prefetch(self, L: int, experts: np.ndarray, cancel: Any = None) -> Future:
        """A prefetch job on the pool's worker (``settle`` waits for it)."""
        return self._submit(self.prefetch, L, experts, cancel)

    def prewarm(self, orders: dict[int, list[int]]) -> None:
        """Fill layer L's slots with its hot experts (a ranked list from a route trace: ``--moe-prewarm``), packing
        them at load; the earlier an expert, the more recent its slot's LRU clock."""
        t0 = time.perf_counter()
        for L, ids in orders.items():
            if L not in self.first:
                continue
            seen: list[int] = []
            for e in ids:
                e = int(e)
                if 0 <= e < self.E and e not in seen:
                    seen.append(e)
            if not seen:
                continue
            n = min(len(seen), self.demand_C[L])
            self.slot[L][:] = -1
            self.expert[L][:] = -1
            self.expert[L][:n] = seen[:n]
            self.slot[L][seen[:n]] = np.arange(n, dtype=np.int64)
            self.clock += n
            self.last[L][:n] = self.clock - np.arange(n, dtype=np.int64)
            self.last[L][n:] = 0
            self.pack(L, [(e, self.slot_at(L, s)) for s, e in enumerate(seen[:n])], release=False)
            self.prewarmed += n
            self.prewarm_pinned.add(L)
        self.prefill_s += time.perf_counter() - t0

    # ------------------------------------------------------------------
    # The decode: experts made resident for a step
    # ------------------------------------------------------------------

    def serve(self, L: int, experts: np.ndarray) -> np.ndarray:
        """The slots of layer L's ``experts`` (distinct ids) for a step (``_native.moe_pool_serve``: the resident ones',
        the others packed into the least recently used slots that hold none of them; ``Cuts``' native cut serves its
        experts so). Their slots' clocks advance."""
        self.clock += 1
        m = _native.moe_pool_serve(np.ascontiguousarray(experts, np.int64), self.slot[L], self.expert[L], self.last[L],
                                   self.clock, self.missed)
        self.served(L, len(experts), m)
        return self.slot[L][experts]

    def count(self, L: int, n: int, m: int) -> None:
        """A step's n experts of layer L served, m of them missed (``missed``' first m (expert, slot) pairs): their
        counters (``served``' without the packs: the LES decode's cut that splits a layer's experts packs its misses
        in the next cut, ``Cuts.cut``)."""
        self.uses += n
        self.layer_uses[L] += n
        if m:
            self.misses += m
            self.layer_misses[L] += m

    def served(self, L: int, n: int, m: int) -> None:
        """A step's n experts of layer L served, m of them missed (``missed``' first m (expert, slot) pairs): their
        packs in ``threads`` threads, the file's pages given back at the next ``release`` (``Cuts``': while the NPU
        runs)."""
        self.count(L, n, m)
        if m:
            with self._demand_cond:
                self._demand_active += 1
                self._demand_cond.notify_all()
            try:
                self.decode_s += self.pack(L, [(int(e), self.slot_at(L, int(f))) for e, f in self.missed[:m]],
                                           release=False)
            finally:
                with self._demand_cond:
                    self._demand_active -= 1
                    self._demand_cond.notify_all()

    def demand_pack(self, L: int, misses: np.ndarray) -> None:
        """Pack the (expert, slot) pairs of a LES layer's misses (``Cuts``' cut after the resident pass, while the NPU
        computes the resident experts), the file's pages given back at the next ``release``."""
        if not len(misses):
            return
        with self._demand_cond:
            self._demand_active += 1
            self._demand_cond.notify_all()
        try:
            self.decode_s += self.pack(L, [(int(e), self.slot_at(L, int(f))) for e, f in misses], release=False)
        finally:
            with self._demand_cond:
                self._demand_active -= 1
                self._demand_cond.notify_all()

    def note_step(self, S: int, misses: int, pack_s: float) -> None:
        """A decode step of S slots: its demand misses and the seconds of its demand packs that the step's wall paid
        (``Cuts``: at the step's end; LES' async pack: the wait, not the work overlapped with the resident pass).
        The EWMAs (``step_misses``, ``step_pack_s``; ``1 / n`` until ``STEP_EWMA``'s weight) are what the planner's
        ``_moe_step_extra`` reads; ``pack_per_miss`` the seconds a demand miss cost (for an unmeasured S)."""
        n = self.step_count.get(S, 0) + 1
        self.step_count[S] = n
        w = 1.0 if n == 1 else max(STEP_EWMA, 1.0 / n)
        m = float(misses)
        self.step_misses[S] = m if n == 1 else (1.0 - w) * self.step_misses[S] + w * m
        self.step_pack_s[S] = pack_s if n == 1 else (1.0 - w) * self.step_pack_s[S] + w * pack_s
        if m > 0:
            self._pmp_n += 1
            r = pack_s / m
            wp = 1.0 if self._pmp_n == 1 else max(STEP_EWMA, 1.0 / self._pmp_n)
            self.pack_per_miss = r if self._pmp_n == 1 else (1.0 - wp) * self.pack_per_miss + wp * r

    def step_pack(self, S: int) -> float:
        """The seconds a verify step of S slots is expected to pay for its demand packs at the recent pool state: its
        measured EWMA; an unmeasured S: ``pack_per_miss`` times the misses' interpolated shape (else the packs
        interpolated); and monotone non-decreasing in S (a wider step pays at least a narrower one's packs). 0 before
        any ``note_step``."""
        if not self.step_pack_s:
            return 0.0

        def raw(k: int) -> float:
            if k in self.step_pack_s:
                return self.step_pack_s[k]
            if self.pack_per_miss and self.step_misses:
                return self.pack_per_miss * _step_interp(self.step_misses, k)
            return _step_interp(self.step_pack_s, k)

        return max(raw(k) for k in range(1, S + 1))

    # ------------------------------------------------------------------
    # The prefill: a chunk's experts through the ring
    # ------------------------------------------------------------------

    def chunk(self, layers: list[int], tokens: int) -> None:
        """A prefill chunk's MoE layers, in the order its program visits them (each once), for ``tokens`` valid tokens:
        its first two visits' experts packed ahead, or at a short chunk's routing (module docstring)."""
        assert len(layers) >= 2 and len(set(layers)) == len(layers), layers  # (visit k + 1 packed ahead of visit k's
        # settling: a layer's next visit at least two visits later)
        if self._visits:  # (a chunk that did not end: its packs and settling waited for, nothing of it kept)
            self.settle()
            self._pending.clear()
        self._visits, self._k, self._early = list(layers), 0, tokens >= AHEAD_TOKENS
        if self._early:
            for k in range(2):
                self._pack_visit(k)

    def route(self, L: int, counts: np.ndarray) -> np.ndarray:
        """Visit k's routing (layer L's experts used counts[e] times): its experts' runs (byte offsets in the image:
        each expert's slot, or its run in the ring's half k % 2), packed now in a short chunk; visit k - 1's experts have
        run (its piece ended before this visit's router), so its slots settle, and in a long chunk visit k + 1's experts
        are packed ahead into that half."""
        k = self._k
        assert self._visits and self._visits[k] == L, (L, self._visits, k)
        if k not in self._pending:
            self._pack_visit(k, counts)
        self._pending[k].counts = counts
        if k:
            self._settle(k - 1)
        if self._early and k + 1 < len(self._visits) and k + 1 not in self._pending:
            self._pack_visit(k + 1)
        self._k += 1
        return self._pending[k].at

    def ready(self) -> None:
        """Before the experts' GEMMs of the visit routed last: its packs done (the host waits for them)."""
        t0 = time.perf_counter()
        self._pending[self._k - 1].job.result()
        self.wait_s += time.perf_counter() - t0

    def finish(self) -> None:
        """After a chunk's program: its last visit's slots settle (the worker's job: ``settle`` waits for it)."""
        assert self._k == len(self._visits), (self._k, self._visits)
        self._settle(self._k - 1)
        self._visits = []

    def settle(self) -> None:
        """Wait for the worker's jobs (before the decode's first step)."""
        if self._last is not None:
            self._last.result()
            self._last = None

    def _pack_visit(self, k: int, counts: np.ndarray | None = None) -> None:
        """Visit k's experts that the slots do not hold (in id order; a layer never filled: its empty slots take the
        lowest ids first) packed into the ring's half k % 2 by the worker (``counts``: the visit's routing known, only
        the experts it uses, into the empty slots first), in batches of ``STAGE_BATCH`` while its routing is not known
        (``_stage``)."""
        L = self._visits[k]
        slot, expert = self.slot[L], self.expert[L]
        empty, fill = np.flatnonzero(expert < 0), np.flatnonzero(slot < 0)
        if counts is not None:  # (the routing known: only experts it uses fill the empty slots)
            fill = fill[counts[fill] > 0]
        fill = fill[:len(empty)]
        empty = empty[:len(fill)]
        expert[empty], slot[fill] = fill, empty
        rest = np.flatnonzero(slot < 0)
        at = np.empty(self.E, np.int64)
        held = np.flatnonzero(slot >= 0)
        at[held] = self.slot_at(L, 0) + 2 * slot[held] * self.stride(L)
        at[rest] = self.img.staging_at + ((k % 2) * self.ring + np.arange(len(rest))) * self.img.run_bytes
        v = self._pending[k] = _Visit(L=L, at=at, counts=counts, packs=[(int(e), int(at[e])) for e in (*fill, *rest)],
                                    fills=len(fill))
        self.slotted += len(fill)
        jobs = 1 if counts is not None else -(-len(v.packs) // STAGE_BATCH)
        for _ in range(jobs):
            v.job = self._submit(self._stage, v)

    def _stage(self, v: _Visit) -> float:
        """The worker's job of a visit's packs: the next ``STAGE_BATCH``, or once the visit's routing is known, all
        that are left, only the experts it uses (and the empty slots' fills), the file's pages given back after each
        (a visit's at once: 0.2-0.4 GB more RSS)."""
        t0 = time.perf_counter()
        counts = v.counts  # (``route`` sets it: read once)
        i0 = v.done
        v.done = i1 = len(v.packs) if counts is not None else min(len(v.packs), i0 + STAGE_BATCH)
        rest = [p for p in v.packs[max(i0, v.fills):i1] if counts is None or counts[p[0]]]
        self.staged += len(rest)
        self.pack(v.L, v.packs[i0:min(i1, v.fills)] + rest, few=False)
        return time.perf_counter() - t0

    def _settle(self, k: int) -> None:
        """Visit k's experts have run: layer L's slots take its C most used (ties: resident first, then the lower id),
        each new one copied by the worker from its run in the ring into the slot of no wanted expert (empty ones first,
        then the least recently used); the slots' clocks follow the counts (the most used, the most recent)."""
        v = self._pending.pop(k)
        L, at, counts = v.L, v.at, v.counts
        if L in self.prewarm_pinned:  # (a prewarmed hot set stays pinned through prefill; the ring serves the misses)
            return
        slot, expert, last = self.slot[L], self.expert[L], self.last[L]
        C = self.demand_C[L] if self.prefetch_slots > 0 else len(expert)
        used = np.flatnonzero(counts > 0)
        # (the C most used fill the demand slots C; the K extra prefetch slots are never prefill's to evict)
        want = used[np.lexsort((slot[used] < 0, -counts[used]))][:C]  # (stable: equal keys keep the id order)
        new = want[slot[want] < 0]
        cand = np.flatnonzero(~np.isin(expert[:C], want))  # (demand slots of no wanted expert)
        if len(cand) < len(new):
            cand = np.concatenate([cand, np.arange(C, len(expert), dtype=np.int64)])
        free = cand[np.argsort(np.where(expert[cand] >= 0, last[cand], -1), kind="stable")][:len(new)]
        old = expert[free]
        slot[old[old >= 0]] = -1
        expert[free], slot[new] = new, free
        last[slot[want[::-1]]] = self.clock + 1 + np.arange(len(want))  # (the least used first)
        self.clock += 1 + len(want)
        self.slotted += len(new)
        if len(new):
            n = 2 * self.stride(L)
            self._submit(self._copy, [(self.slot_at(L, int(s)), int(at[e]), n) for e, s in zip(new, free)])

    def _copy(self, runs: list[tuple[int, int, int]]) -> float:
        """Copy runs (to, from, bytes) of the image straight into DRAM; returns its seconds."""
        t0 = time.perf_counter()
        _native.stream_copy(self.out, [(to, self.out[at:at + n]) for to, at, n in runs])
        return time.perf_counter() - t0

    def _submit(self, fn: Any, *args: Any, **kw: Any) -> Future:
        """A job of the worker (one thread: the jobs run in order; started on the process's CPUs, as the first job may
        come from a hook on the CPU of the NPU's interrupts); its seconds into ``prefill_s``."""
        if self._worker is None:
            self._worker = ThreadPoolExecutor(1, thread_name_prefix="expert-pool", initializer=portable.start_cpus)

        def job() -> None:
            self.prefill_s += fn(*args, **kw)

        self._last = self._worker.submit(job)
        return self._last

    def stats(self) -> str:
        """The counters, for a report: the decode's hits and packs, the prefill's packs and copies (the worker's
        seconds) and its waits for them."""
        hit = 1 - self.misses / max(self.uses, 1)
        out = (f"experts in {self.C} slots of {self.E}: decode {hit:.1%} of {self.uses} uses resident, "
               f"{self.misses} packed in {self.decode_s:.2f} s; prefill {self.staged} staged and {self.slotted} into "
               f"slots in {self.prefill_s:.2f} s, waited for {self.wait_s:.2f} s")
        if self.prefetched:
            out += (f"; lookahead {self.prefetched} predicted, {self.prefetch_misses} packed, "
                    f"{self.prefetch_reused} reused by demand, {self.prefetch_hits} packed hits in "
                    f"{self.prefetch_s:.2f} s")
        if self.momentum_applied:
            out += f"; momentum {self.momentum_applied} lookahead residuals"
        if self._demand_waits:
            out += f"; demand-priority waits {self._demand_waits}"
        if self.step_count:
            out += "; step demand packs " + ", ".join(
                f"S={S}: {self.step_pack_s[S] * 1e3:.2f} ms ({self.step_misses[S]:.1f} misses, {self.step_count[S]} steps)"
                for S in sorted(self.step_count))
            if self.pack_per_miss:
                out += f" ({self.pack_per_miss * 1e3:.3f} ms a miss)"
        if self.cut_wait_pf_n or self.cut_wait_job_n:
            out += (f"; cut waits: prediction {self.cut_wait_pf_n} x {self.cut_wait_pf_s / max(1, self.cut_wait_pf_n) * 1e3:.3f} ms"
                    f" ({self.cut_wait_pf_s:.2f} s), prefetch job {self.cut_wait_job_n} x "
                    f"{self.cut_wait_job_s / max(1, self.cut_wait_job_n) * 1e3:.3f} ms ({self.cut_wait_job_s:.2f} s)")
        if self.cut_pred_n:
            out += (f", pred jobs {self.cut_pred_n}: worker {self.cut_pred_work_s:.2f} s, queue "
                    f"{self.cut_pred_queue_s:.2f} s, xread {self.cut_xread_s:.2f} s")
        if self.demand_wait_s:
            out += f", prefetch demand-wait {self.demand_wait_s:.2f} s"
        if self.wn_experts:
            out += (f"; willneed {self.wn_experts} experts in {self.wn_ranges} ranges "
                    f"({self.wn_bytes / 1e6:.1f} MB) in {self.wn_s:.2f} s")
        if self.sidecar_reader is not None:
            r = self.sidecar_reader
            if self.sidecar is not None and getattr(self.sidecar, "warnings", None):
                out += f"; sidecar provenance warnings: {len(self.sidecar.warnings)} (model file moved/copied?)"
            out += (f"; sidecar {self.sidecar_hits} of {self.sidecar_hits + self.sidecar_fallback} packs: "
                    f"{r.bytes / 1e6:.1f} MB in {self.sidecar_s:.2f} s "
                    f"({r.bytes / 1e6 / max(self.sidecar_s, 1e-9):.0f} MB/s), fallback {self.sidecar_fallback} "
                    f"packs in {self.fallback_s:.2f} s, {r.crc_checked} CRC checked"
                    + ("" if r.verify else " (CRC off)"))
            if getattr(r, "merged_runs", 0):
                out += f", {r.merged_runs} merged reads"
            if r.want_direct:
                if r.direct:
                    out += (f"; O_DIRECT {r.dio_reads} reads ({r.dio_bytes / 1e6:.1f} MB), buffered "
                            f"{r.buffered_reads} ({r.buffered_bytes / 1e6:.1f} MB)")
                    if getattr(r, "direct_to_slot", 0):
                        out += f", direct-to-slot {r.direct_to_slot}"
                    if getattr(r, "native_batches", 0):
                        out += (f" (native batches {r.native_batches}, {r.native_bytes / 1e6:.1f} MB, "
                                f"sync {r.native_sync_batches})")
                else:
                    out += f"; O_DIRECT fallback to buffered ({r.direct_reason})"
            if r.drop or r.dropped:
                out += f"; page cache dropped {r.dropped}"
        return out


class Cuts:
    """The decode step's host side at its cuts (``overlay.OverlayDevice.cuts``): before the step the probe words of
    every MoE layer's control packets zeroed (``begin``), at cut k layer ``layers[k]``'s packets read, its experts made
    resident and the packets' addresses rewritten (``cut``: ``_native.moe_pool_cut``, then the misses' packs). ``cp``:
    per layer the ACT buffer's offset of column 0's routing objects (a column's ``pitch`` bytes apart); ``slots``: the
    design's."""

    def __init__(self, pool: ExpertPool, dev: Any, cp: dict[int, int], pitch: int, slots: int, *,
                 moe_in: dict[int, tuple[int, int]] | None = None, packed: bool = False, prefetch: int = 0,
                 horizon: int = 1, trace: str | None = None, willneed: bool = False,
                 les: dict[int, int] | None = None, a_chain: int = 1, a_packet: int | None = None):
        self.pool, self.dev = pool, dev
        self._slots = slots
        self.les = les  # (LES: per MoE layer its column 0's LES region in ACT, XB bytes a column; None: off)
        # (LES async: the sidecar path packs the missing pass on its own thread, submitted at the routing cut and waited
        # for at the next cut (before the missing pass is dispatched); the GGUF mapping path packs synchronously)
        self._les_async = les is not None and getattr(pool, "sidecar_reader", None) is not None
        self._pack_exec: ThreadPoolExecutor | None = None
        self._pack_fut: Future | None = None  # (the routing cut's job: waited at the pack cut)
        self._les_trace = settings.LES_TRACE.get()
        self._les_diag = bool(self._les_trace)
        self._les_file: Any = None  # (the trace's open file: opened at the first event)
        self._a_chain = a_chain  # (the columns whose chains take the first column's A stream: the design's a_chain)
        self._a_packet = a_packet  # (the A stream's packet id where packet-switched: the design's PACKET.get("A"))
        self.moe_in = moe_in or {}
        self.packed = packed
        self.prefetch = prefetch
        self.horizon = horizon
        self.willneed = willneed  # (MADV_WILLNEED the predicted experts' rows into the file cache before the pack)
        self._pf_ema_hit = 0.5  # (adaptive lookahead: per-layer demand hit-rate EMA; prefetch only on low hit/early steps)
        self._pf_steps = 0
        self._pf_paused = False
        self.S = 1
        # (the last step's S and demand misses at its begin: ``_close_step`` notes them into ``ExpertPool.note_step``;
        # ``_step_pack_s``: the seconds this step's wall has paid for its demand packs)
        self._step: tuple[int, int] | None = None
        self._step_pack_s = 0.0
        self._trace_path = trace
        self._predicted_ids: dict[int, np.ndarray] = {}
        self._pred_z: dict[int, np.ndarray] = {}  # (raw predicted router logits of the last lookahead per layer)
        self.tokens: list[int] = []  # (the current step's tokens, from OverlayModel.steps: the L0 LUT key)
        self._l0_lut: dict[int, tuple[int, np.ndarray]] = {}  # (direct-mapped 4096-entry token->L0 top8 LUT: (tag, experts))
        self._l0_layer: int | None = None
        self._residual: dict[int, np.ndarray] = {}  # (z_true - z_pred of the previous step; MobiInfer momentum)
        self._jobs: dict[int, Future] = {}
        self._pf_exec: ThreadPoolExecutor | None = None  # (lookahead prediction/read on its own thread)
        self._pf_fut: dict[int, Future] = {}
        self._pf_cancel: dict[int, Any] = {}  # (the per-target cancellation events of the decoupled prefetch)
        self._router_w: dict[int, np.ndarray] = {}
        self._prefetch_error: str | None = None
        self.layers = [L for L in cp if L in pool.first]
        self.words = dev.view("ACT").view(np.uint32)
        chains = 2 if slots == 8 else 1
        task = [k * MR.TASK2_AT for k in range(chains)]
        n = task[-1] + MR.PACKET_WORDS
        heads = sorted({b + i for b in task for i in _HEADERS})  # (every write's header words: nonzero)
        probe = sorted({next(h for h in heads if h // 16 == ln) for ln in {h // 16 for h in heads}})
        assert all(cp[L] % 64 == 0 for L in cp) and pitch % 64 == 0 and len(probe) == -(-n // 16), probe
        col = np.arange(COLS, dtype=np.int64) * pitch
        self.at = {L: ((cp[L] + col) // 4).reshape(COLS, 1) for L in self.layers}  # (word index of each column's first word)
        self.probe = {L: (self.at[L] + np.array(probe)).ravel() for L in self.layers}
        bd = np.array([b + 12 * i for b in task for i in range(MR.MAX_ITEMS)], np.int64)  # (each BD's first word)
        self.len_w = {L: (self.at[L] + bd + 2).ravel() for L in self.layers}  # (each column's BDs' length words)
        self.zero = np.concatenate([self.probe[L] for L in self.layers])
        self.base = {L: pool.base + pool.first[L].offset for L in self.layers}  # (device address of slot 0)
        # (LES: the routing objects' metadata's first word: per layer the expert object's metadata in the column's
        # routing objects (cp + c * pitch + 4 * rbuf_meta), the items at item_at, the templates at tpl_at; the missing
        # pass's region: the column's les at c * XB)
        self.les_at: dict[int, np.ndarray] = {}
        self.les_pk: dict[int, np.ndarray] = {}
        self.les_miss: dict[int, int] = {}  # (the LES layer whose cut packs its misses next: the routing cut set it)
        self.les_m: dict[int, int] = {}  # (its misses' count: ``pool.missed``' first m pairs)
        self._pred_begin_s = 0.0  # (``_start_prefetch``: the worker's start time of its current job, perf_counter)
        self._pred_submit_s = 0.0  # (``_schedule_prefetch``: when it submitted the prediction job)
        self._pred_read_s = 0.0  # (``_schedule_prefetch``: the router input read on the cut's thread, seconds)
        self._pred_work_s = 0.0  # (``_start_prefetch``: the prediction's own time (weights matmul, ids, willneed, submit), seconds)
        self._wait_pf_s = 0.0  # (``_wait``: the prediction future's wait, seconds and count)
        self._wait_np = 0
        self._wait_job_s = 0.0  # (``_wait``: the prefetch job future's wait, seconds and count)
        self._wait_nj = 0
        self._events: list[tuple[str, int]] = []  # (the cuts' kinds, for tests: ("cut", L) / ("routing", L) / ("pack", L) / ("local", L))
        # (LES: the per-half A objects of a layer's expert: the gate / up and down tiles a half has)
        self.les_per: dict[int, int] = {}
        if les is not None:
            fmt = np.int64
            colb = np.arange(COLS, dtype=fmt)
            for L in self.layers:
                gu, dn = pool.img.region(L, "exp_gu"), pool.img.region(L, "exp_down")
                hr = int((L, "exp_rot") in pool.img._index)
                self.les_per[L] = gu.n_rt * gu.n_kc + hr + dn.n_rt * dn.n_kc
                self.les_at[L] = (cp[L] + colb * pitch + 4 * MR.rbuf_meta(slots)) // 4  # (word of metadata block 0)
                self.les_pk[L] = (les[L] + colb * XB) // 4  # (word of the column's LES region)

    def warm_router(self) -> None:
        """Dequantise every MoE layer's router weights now (the load/prefill, not the first decode step's cut): the
        first lookahead prediction would otherwise pay the GGUF dequant in its worker (~2 ms a layer)."""
        if self.prefetch <= 0:
            return
        for L in self.layers:
            try:
                self._weight(L)
            except (KeyError, AttributeError, ValueError, TypeError):
                pass

    def begin(self) -> None:
        """Before a step: the last step's demand misses and pack seconds noted (``_close_step``), the prefill's last
        jobs done (``ExpertPool.settle``), every layer's probe words zeroed in DDR."""
        self._close_step()
        self._step = (self.S, self.pool.misses)
        self._step_pack_s = 0.0
        self._drain()
        self.pool.settle()
        if self._pack_fut is not None:  # (a routing cut's job left: the step ended at its last cut anyway)
            self._pack_fut.result()
            self._pack_fut = None
        self.words[self.zero] = 0
        self.dev.flush_lines("ACT", self.zero * 4)
        if self.prefetch > 0 and self.tokens and self.layers and self._l0_lut:
            L0 = self.layers[0]
            hits = []
            for t in self.tokens:
                e = self._l0_lut.get(((int(t) * 2654435761) & 0xFFFFFFFF) >> 20 & 4095)
                if e is not None and e[0] == int(t):
                    hits.append(e[1])
            if hits:
                ids, votes = np.unique(np.concatenate(hits), return_counts=True)
                # (the L0 union can be wider than K tokens × top-8: rank by votes, then id, and keep K)
                ids = ids[np.lexsort((ids, -votes))][:self.prefetch]
            else:
                ids = np.empty(0, np.int64)
            if ids.size:
                self._predicted_ids[L0] = ids.astype(np.int64)
                if L0 not in self._jobs:
                    self._jobs[L0] = self.pool.submit_prefetch(L0, ids.astype(np.int64))

    def _close_step(self) -> None:
        """Note the open step's stats (``ExpertPool.note_step``: its S, demand misses and the pack seconds its wall
        paid) and close it."""
        if self._step is not None:
            S, misses0 = self._step
            self.pool.note_step(S, self.pool.misses - misses0, self._step_pack_s)
            self._step = None
            self._step_pack_s = 0.0

    def step_done(self) -> None:
        """A step's cuts are done (``SpeculativeMixin.generate``, right after its ``_verify``): note its stats now so
        the next round's planner reads them (``begin`` closes a step too, for one that ended without this)."""
        self._close_step()

    def step_pack(self) -> float:
        """The demand pack seconds the current step's wall has paid so far (``SpeculativeMixin.generate``: excluded from
        the planner's step and round times; the planner adds the pool's predicted packs back, ``_moe_step_extra``)."""
        return self._step_pack_s

    def cut(self, k: int) -> None:
        """At cut k: layer ``layers[k]``'s packets once in DDR (polled), their experts resident, their addresses
        rewritten (and flushed). LES: cuts come in pairs per layer: the routing cut (``cut_les(L)``) and then the pack
        cut (``pack_les(L)``, the layer's misses packed while the NPU runs the resident pass)."""
        if self.les is not None:
            layer, kind = divmod(k, 2)
            if kind == 0:
                self.cut_les(self.layers[layer], k)
            else:
                self.pack_les(self.layers[layer])
            return
        self._events.append(("cut", self.layers[k]))
        L, pool = self.layers[k], self.pool
        self._wait(L)
        pool.release()  # (the last cut's packs: the NPU runs the layer meanwhile)
        pool.clock += 1
        clock = pool.clock
        try:
            m, n = _native.moe_pool_cut(self.words, self.probe[L], self.len_w[L], self.base[L], pool.stride(L),
                                        pool.slot[L], pool.expert[L], pool.last[L], clock, pool.missed, POLL_S)
        except _native.Error as e:  # (never pushed: an address outside the image would fault or hang the dispatch)
            raise RuntimeError(f"layer {L}: {e}") from None
        self._schedule_prefetch(k)  # (start the prediction while the demand's misses pack)
        d0 = pool.decode_s
        pool.served(L, n, m)
        self._step_pack_s += pool.decode_s - d0
        # (adaptive lookahead: stop prefetching when the slots already hold the step's experts; resume on misses)
        hit = 1.0 - m / max(n, 1)
        self._pf_ema_hit = 0.8 * self._pf_ema_hit + 0.2 * hit
        self._pf_steps += 1
        if self._pf_steps >= 3:
            if self._pf_ema_hit >= 0.90:
                self._pf_paused = True
            elif self._pf_ema_hit < 0.80:
                self._pf_paused = False
        used = pool.expert[L][pool.last[L] == clock]  # (the experts this cut served: the slots at its clock)
        if self.layers and L == self.layers[0] and self.tokens:
            # (MobiInfer L0 LUT: token -> the token's L0 top-8 experts from its router logits, not the union of slots)
            l0 = None
            try:
                w0, x0 = self._weight(L), self._read_x(L)
                if w0 is not None and x0 is not None and x0.shape[0] == len(self.tokens):
                    k0 = min(8, w0.shape[0])
                    part = np.argpartition(-(x0 @ w0.T), k0 - 1, axis=1)[:, :k0]
                    l0 = part
            except (AttributeError, KeyError, ValueError, TypeError):
                l0 = None
            for i, tok in enumerate(self.tokens):
                idx = ((int(tok) * 2654435761) & 0xFFFFFFFF) >> 20 & 4095
                self._l0_lut[idx] = (int(tok), np.asarray(l0[i], np.int64).copy() if l0 is not None
                                     else np.asarray(used, np.int64).copy())
        if (packed := pool._pf_packed.pop(L, None)) is not None and packed:
            pool.prefetch_hits += len(packed & {int(e) for e in used})
        if (pred := self._predicted_ids.pop(L, None)) is not None and pred.size:
            pool.prefetch_reused += int(np.isin(used, pred).sum())
        if self._trace_path:
            # (an append per cut, closed at once: the trace is small and the file's descriptor stays clean)
            with open(self._trace_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"layer": L, "experts": [used.tolist()]}) + "\n")

    def cut_les(self, L: int, k: int) -> None:
        """The LES routing cut of layer L (cut 2 k): the routing's control packets and metadata awaited in DDR (the
        probe words; ``_native.moe_pool_cut_les``): the routed experts served (the misses' slots allocated, nothing
        packed yet), the items split into the resident and the missing pass, both passes' metadata and control packets
        written (the resident pass's over the routing's objects, the missing pass's into the layer's LES region), the
        lines flushed. The misses are packed at the next cut (``pack_les``: while the NPU runs the resident pass)."""
        pool, S = self.pool, self._slots
        assert self.les is not None, "LES: the LES regions"
        self._events.append(("routing", L))
        self._wait(L)
        pool.release()  # (the last layer's packs: the NPU runs the layer meanwhile)
        pool.clock += 1
        clock = pool.clock
        mi, item_w, meta_w = MR.max_items(S), MR.item_words(S), MR.les_meta_words(S)
        tpl, empty = MR.les_templates(S)
        em_at = (self.at[L] + MR.rbuf_meta(S)).ravel().astype(np.int64)
        les_at = self.les_pk[L].ravel().astype(np.int64)  # (word of the column's LES region)
        pk_at = self.at[L].ravel().astype(np.int64)  # (word of the column's packets)
        a_pkt = self._a_packet
        times = np.zeros(2, np.float64)
        try:
            mctr, nexp = _native.moe_pool_cut_les(self.words, self.probe[L], em_at, les_at, pk_at, self.base[L],
                                            pool.stride(L), pool.slot[L], pool.expert[L], pool.last[L], clock,
                                            pool.missed, meta_w, MR.item_at(S), item_w, mi, M_FLAGS, M_NITEM, M_NT,
                                            M_NTH, M_LES, 0, MR.tpl_at(S), tpl, empty, MR.les_pk_word(S), mi,
                                            MR.TASK2_AT if S == 8 else 0, self._a_chain, self.les_per[L],
                                            0 if a_pkt is None else txn.bd_packet_bits(a_pkt),
                                            np.asarray(MR.EXPERT_BDS, np.int64),
                                            txn.BD_USE_NEXT, txn.BD_VALID, txn.BD_BURST_512B, txn.BD_AXCACHE,
                                            txn.shim_lock_bits(release=(MR.LOCK_CH, 1)),
                                            MR._ctl(txn.QUEUE[txn.MM2S][0], 1), MR._ctl(txn.SHIM_LOCK0 + 16 * MR.LOCK_DONE, 1),
                                            MR._ctl(txn.SHIM_LOCK0 + 16 * MR.LOCK_CP, 1), POLL_S, times)
        except _native.Error as e:  # (never pushed: an address outside the image would fault or hang the dispatch)
            raise RuntimeError(f"layer {L}: {e}") from None
        pool.count(L, int(nexp), int(mctr))
        self._schedule_prefetch(self.layers.index(L))  # (overlap the prediction with the miss pack/resident pass)
        self.les_miss[L] = self.les_m[L] = int(mctr)
        hit = 1.0 - mctr / max(int(nexp), 1)
        self._pf_ema_hit = 0.8 * self._pf_ema_hit + 0.2 * hit
        self._pf_steps += 1
        if self._pf_steps >= 3:
            if self._pf_ema_hit >= 0.90:
                self._pf_paused = True
            elif self._pf_ema_hit < 0.80:
                self._pf_paused = False
        # (the changed lines: the metadata (both passes), the packets (both passes))
        lines = []
        pk_word = MR.les_pk_word(S)
        for c in range(COLS):
            a, la = int(em_at[c]), int(les_at[c])
            pa = int(pk_at[c])
            lines += [np.arange(x * 4, (x + nn) * 4, 64) for x, nn in
                      ((a, meta_w), (la, MR.tpl_at(S)), (pa, tpl.size), (la + pk_word, tpl.size))]
        self.dev.flush_lines("ACT", np.concatenate(lines))
        self._les_event("routing", layer=L, poll_s=float(times[0]), work_s=float(times[1]), m=int(mctr), n=int(nexp))
        if mctr and self._les_async:
            # (the missing pass's packs from the routing cut on: the misses copied, the next cut's serve overwrites the
            # shared buffer; on the pack executor, not the lookahead prefetch's worker)
            if self._pack_exec is None:
                self._pack_exec = ThreadPoolExecutor(1, thread_name_prefix="les-pack")
            misses = pool.missed[:int(mctr)].copy()

            def job(L: int = L, misses: np.ndarray = misses) -> None:
                t0 = time.perf_counter()
                self.pool.demand_pack(L, misses)
                self._les_event("pack_done", layer=L, s=time.perf_counter() - t0)

            self._pack_fut = self._pack_exec.submit(job)
            self._les_event("pack_submit", layer=L, m=int(mctr))
        # (the counters' rest: the serve/bookkeeping as ``cut``)
        used = pool.expert[L][pool.last[L] == clock]
        if self.layers and L == self.layers[0] and self.tokens:
            l0 = None
            try:
                w0, x0 = self._weight(L), self._read_x(L)
                if w0 is not None and x0 is not None and x0.shape[0] == len(self.tokens):
                    k0 = min(8, w0.shape[0])
                    l0 = np.argpartition(-(x0 @ w0.T), k0 - 1, axis=1)[:, :k0]
            except (AttributeError, KeyError, ValueError, TypeError):
                l0 = None
            for i, tok in enumerate(self.tokens):
                idx = ((int(tok) * 2654435761) & 0xFFFFFFFF) >> 20 & 4095
                self._l0_lut[idx] = (int(tok), np.asarray(l0[i], np.int64).copy() if l0 is not None
                                     else np.asarray(used, np.int64).copy())
        if (packed := pool._pf_packed.pop(L, None)) is not None and packed:
            pool.prefetch_hits += len(packed & {int(e) for e in used})
        if (pred := self._predicted_ids.pop(L, None)) is not None and pred.size:
            pool.prefetch_reused += int(np.isin(used, pred).sum())
        if self._trace_path:
            with open(self._trace_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"layer": L, "experts": [used.tolist()]}) + "\n")

    def pack_les(self, L: int) -> None:
        """The LES pack cut of layer L: its misses (the ``pool.missed``' first m pairs of the routing cut) packed into
        their slots while the NPU runs the resident pass; the file's pages given back at the next cut; the step's
        counters (``pool.served``' without the slots' changes)."""
        self._events.append(("pack", L))
        fut, self._pack_fut = self._pack_fut, None
        m = self.les_m.pop(L, 0)
        if fut is not None:  # (the async job of the routing cut: waited for before the missing pass is dispatched)
            t0 = time.perf_counter()
            fut.result()
            self._step_pack_s += time.perf_counter() - t0  # (the wait: what the step's wall paid; the work overlapped)
            self._les_event("pack_wait", layer=L, s=time.perf_counter() - t0)
            return
        if m:
            t0 = time.perf_counter()
            self.pool.demand_pack(L, self.pool.missed[:m])
            self._step_pack_s += time.perf_counter() - t0  # (the sync pack on the step's thread: all in its wall)
            self._les_event("pack_sync", layer=L, s=time.perf_counter() - t0, m=int(m))

    def _les_event(self, event: str, **fields: Any) -> None:
        """One line of the LES phase trace (``ARTLITE_LES_TRACE``: a JSONL file; t = perf_counter)."""
        if not self._les_diag:
            return
        rec = {"t": time.perf_counter(), "e": event}
        rec.update(fields)
        if self._les_file is None:
            self._les_file = open(self._les_trace, "a", encoding="utf-8", buffering=65536)  # noqa: SIM115 (kept open)  
        self._les_file.write(json.dumps(rec, default=float) + "\n")

    def close(self) -> None:
        """The LES pack executor and the trace file given back (the overlay's close)."""
        if self._pack_fut is not None:
            self._pack_fut.result()
            self._pack_fut = None
        if self._pack_exec is not None:
            self._pack_exec.shutdown(wait=True)
            self._pack_exec = None
        if self._pf_exec is not None:
            self._pf_exec.shutdown(wait=True)
            self._pf_exec = None
        if self._les_file is not None:
            self._les_file.close()
            self._les_file = None

    def _wait(self, L: int) -> None:
        """Wait for the prefetch job of layer L (another layer's runs on meanwhile)."""
        pf = self._pf_fut.pop(L, None)
        if pf is not None:  # (its prediction submits the prefetch job, so wait it first)
            t0 = time.perf_counter()
            try:
                pf.result()
            except (OSError, RuntimeError, ValueError, _native.Error) as e:  # (prediction is a hint)
                self._prefetch_error = f"{type(e).__name__}: {e}"
            dt = time.perf_counter() - t0
            self._wait_pf_s += dt
            self._wait_np += 1
            self.pool.cut_wait_pf_s += dt
            self.pool.cut_wait_pf_n += 1
            self._les_event("wait_pf", layer=L, s=dt)
        fut = self._jobs.pop(L, None)
        if fut is not None:
            t0 = time.perf_counter()
            skipped = False
            ev = self._pf_cancel.pop(L, None)
            if settings.MOE_PREFETCH_DECOUPLE.get() and not fut.done():
                # (a job still waiting for the demand's pack has not touched the slot table: drop it; one that is
                # already packing must be waited for. The state lock orders this cancel with ``prefetch``'s check.)
                with self.pool._pf_state_lock:
                    packing = self.pool._pf_state.get(L) == "packing"
                    if not packing and ev is not None:
                        ev.set()
                        fut.cancel()
                        skipped = True
                        self.pool._pf_state.pop(L, None)
            if skipped:
                with self.pool._pf_state_lock:
                    self.pool._pf_state.pop(L, None)
                self.pool.prefetch_skipped += 1
            else:
                try:
                    fut.result()
                except (OSError, RuntimeError, ValueError, _native.Error) as e:  # (prefetch is a hint: demand serves again)
                    self._prefetch_error = f"{type(e).__name__}: {e}"
                with self.pool._pf_state_lock:
                    self.pool._pf_state.pop(L, None)
            dt = time.perf_counter() - t0
            self._wait_job_s += dt
            self._wait_nj += 1
            self.pool.cut_wait_job_s += dt
            self.pool.cut_wait_job_n += 1
            self._les_event("wait_job", layer=L, s=dt, skipped=1 if skipped else 0)

    def _drain(self) -> None:
        for L in tuple(self._pf_fut):
            self._wait(L)
        for L in tuple(self._jobs):
            self._wait(L)

    def _read_x(self, L: int) -> np.ndarray | None:
        """The layer's router input x (S, K) in fp32 from its ``moe_in`` input region, or None (no prefetch data)."""
        if L not in self.moe_in:
            return None
        off, K = self.moe_in[L]
        S = max(1, min(self.S, self._slots))
        sp = packed_slots(S) if self.packed else self._slots
        nbytes = 2 * sp * K
        self.dev.fetch("ACT", off, nbytes)
        raw = self.dev.view("ACT")[off:off + nbytes].view(np.uint16).reshape(K // 8, sp, 8)[:, :S, :]
        rows = np.ascontiguousarray(raw.transpose(1, 0, 2)).reshape(S, K).view(bfloat16).astype(np.float32)
        return rows

    def _weight(self, L: int) -> np.ndarray | None:
        """The layer's router weights (E, H) fp32, raw for hyper-connections (the router's planes as the file's) or
        scaled by the FFN norm's ratio for the other MoE models (``moe.image``'s ``scaled_planes``)."""
        if L in self._router_w:
            return self._router_w[L]
        g = self.pool.gguf
        try:
            t = g.tensor(f"blk.{L}.ffn_gate_inp.weight")
        except KeyError:
            return None
        w = np.asarray(t.dequantize(), np.float32).reshape(t.rows, t.cols)
        cfg = getattr(self.pool.img, "cfg", None)
        if cfg is not None and not getattr(cfg, "hc", False):
            n = np.asarray(g.tensor(f"blk.{L}.post_attention_norm.weight").dequantize(), np.float32).reshape(-1)
            nb = n.astype(bfloat16).astype(np.float32)
            w = w * np.where(nb != 0, n / np.where(nb != 0, nb, 1), 1).astype(np.float32)[None, :]
        self._router_w[L] = w
        return w

    @staticmethod
    def _predicted(logits: np.ndarray, depth: int) -> list[int]:
        """Top-depth experts (by votes over the slots, then their best logit) of predicted logits (S, E)."""
        k = min(depth, logits.shape[1])
        if k <= 0:
            return []
        part = np.argpartition(-logits, k - 1, axis=1)[:, :k]
        vals = np.take_along_axis(logits, part, axis=1)
        flat, fvals = part.ravel(), vals.ravel()
        uniq, inv = np.unique(flat, return_inverse=True)
        votes = np.bincount(inv).astype(np.float32)
        best = np.full(len(uniq), -np.inf, np.float32)
        np.maximum.at(best, inv, fvals)
        order = np.lexsort((-best, -votes))
        return uniq[order][:k].tolist()

    def _schedule_prefetch(self, k: int) -> None:
        """Queue the lookahead prediction on its own thread. Read the layer's router input x here (the NPU's next part
        may overwrite the ACT region; the x copy is safe for the worker), then let the worker do the matmul/prediction
        and submit the prefetch job; the next cut waits in ``_wait``."""
        if self.prefetch <= 0 or not self.moe_in or self._pf_paused:
            return
        if not self.layers:
            return
        i = k % len(self.layers)
        if i + 1 >= len(self.layers):  # (no next MoE layer in this step: do not read x for an empty prediction)
            return
        L_next = self.layers[i + 1]
        if L_next in self._pf_fut:
            return
        t0 = time.perf_counter()
        x = self._read_x(self.layers[i])
        if x is None:
            return
        rd = time.perf_counter() - t0
        self._pred_read_s += rd
        self.pool.cut_xread_s += rd
        if self._pf_exec is None:
            self._pf_exec = ThreadPoolExecutor(1, thread_name_prefix="moe-prefetch-pred", initializer=portable.start_cpus)
        self._pred_submit_s = time.perf_counter()
        self.pool.cut_pred_n += 1
        self._pf_fut[L_next] = self._pf_exec.submit(self._start_prefetch, i, x)

    def _start_prefetch(self, k: int, x: np.ndarray | None = None) -> None:
        """Predict the next MoE layer's experts from this layer's router input x and the next layer's router weights,
        and pack them on the pool's worker while the NPU runs the next part."""
        if self.prefetch <= 0 or not self.moe_in or self._pf_paused:
            return
        L = self.layers[k]
        i = self.layers.index(L)
        targets = self.layers[i + 1:i + 1 + self.horizon]
        self._pred_begin_s = time.perf_counter()
        self.pool.cut_pred_queue_s += self._pred_begin_s - self._pred_submit_s
        self._les_event("pred_begin", layer=L, queued=(self._pred_begin_s - self._pred_submit_s) * 1e3)
        if not targets:
            return
        if x is None:
            x = self._read_x(L)
        if x is None:
            return
        # (logit-residual momentum, MobiInfer's lookahead: z_adj = z_pred + gamma * (z_true(t-1) - z_pred(t-1));
        # here z_true is the current layer's router logits computed from its MoE input x and router weights)
        try:
            wl = self._weight(L)  # (cached after the first step; never a pack, only the router weight)
        except (AttributeError, KeyError, ValueError, TypeError):
            wl = None
        if wl is not None:
            z_true = x @ wl.T
            zp = self._pred_z.get(L)
            if zp is not None and zp.shape == z_true.shape:
                self._residual[L] = (z_true - zp).astype(np.float32)
        for t in targets:
            if t in self._jobs:
                continue
            w = self._weight(t)
            if w is None:
                continue
            raw = x @ w.T
            self._pred_z[t] = raw
            logits = raw
            res = self._residual.get(t)
            if res is not None and res.shape == raw.shape:
                logits = raw + 0.5 * res  # (gamma: half, between GDN 0.5 and full-attn 0.75)
                self.pool.momentum_applied += 1
            ids = self._predicted(logits, self.prefetch)
            if not ids:
                continue
            arr = np.asarray(ids, np.int64)
            self._predicted_ids[t] = arr
            if self.willneed:  # (the hint first: the pack's page faults then find the rows cached or in flight; sync)
                try:
                    self.pool.willneed(t, arr)
                except (OSError, RuntimeError, ValueError, _native.Error):
                    pass  # (a hint: a failure does not stop the demand, as ``_wait``'s)
            ev = threading.Event() if settings.MOE_PREFETCH_DECOUPLE.get() else None
            self._jobs[t] = self.pool.submit_prefetch(t, arr, ev)
            if ev is not None:
                self._pf_cancel[t] = ev
        wk = time.perf_counter() - self._pred_begin_s
        self._pred_work_s += wk
        self.pool.cut_pred_work_s += wk
        self._les_event("pred_end", layer=L, work_s=wk)


# the header words of a control task's writes (``route.packet_words``: per BD two writes of a stream header and a
# control header, then the push's and the lock's)
_HEADERS = tuple(sorted({12 * i + j for i in range(MR.MAX_ITEMS) for j in (0, 1, 6, 7)} | {60, 61, 63, 64}))
assert max(_HEADERS) < MR.PACKET_WORDS
