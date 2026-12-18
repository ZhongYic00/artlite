"""Offline packed MoE expert sidecar: a binary file of packed experts (one contiguous, 4096-aligned entry per
(layer, expert) the pool's slot layout would hold) plus a JSON manifest, for the O_DIRECT expert read path.

For each (layer L, expert e) in the chosen hot set the entry is *exactly* what ``ExpertPool.pack`` writes into a slot
of layer L's pooled image: ``TileImage.place(img.expert_blocks(L), [(e, 0)])`` packed by ``_pack_tiles`` into a
buffer of ``img.run_bytes`` bytes (the image's slot stride, two halves: exp_gu then exp_down). The entry's internal
layout is therefore the slot layout byte for byte (the same 890880-byte halves, the same padding past the last tile),
so a runtime can read one entry into a 4096-aligned staging buffer and copy ``run_bytes`` to its slot.

Only the hot experts are baked (``--experts-file``: the ``--moe-prewarm`` JSON ``{layer: [expert ids]}``, the same
ranking the pool's prewarm takes; a layer not listed bakes none, at most slots[L] experts, ids ranked, deduped and
checked). Other experts stay on the original pack-from-GGUF path. The manifest ties the sidecar to its model files
(names, sizes, inode, mtime in ns, split count) and to the slot layout (slots or the per-layer slot plan, per-layer
``run_bytes``, slab names/offsets/strides/bytes); entries are 4096-aligned, each with a CRC32 (zlib.crc32 over its
``run_bytes`` bytes; the gaps between entries are zero padding, not covered). A per-layer entry_bytes override is
for tests only (the default is the layer's ``run_bytes``, a whole slot run).

No runtime reads this yet: this module only builds the sidecar and inspects/verifies it (no NPU, no
``ExpertPool`` changes).::

    python -m models.moe_sidecar build -m Qwen4-...-00001-of-00002.gguf --slots 128 --out sidecar.bin \
        --manifest sidecar.json [--experts-file prewarm.json] [--n-experts 256] [--threads 8] [--force]
    python -m models.moe_sidecar inspect --manifest sidecar.json
    python -m models.moe_sidecar verify --manifest sidecar.json [--full] [--experts L:e,...] [--threads 8]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np

from artlite.decode.image import _pack_tiles
from artlite.gguf_model import GGUFFile
from artlite.moe.pool import PACK_ROWS

MAGIC = "ALMOESIDECAR"
VERSION = 1
ALIGN = 4096  # (every expert entry's offset, and its record's alignment in the manifest)


def _align_up(n: int, a: int = ALIGN) -> int:
    return -(-n // a) * a


def _load_json(path: str) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _parse_int_map(obj: Any, what: str) -> dict[int, int]:
    if not isinstance(obj, dict):
        raise TypeError(f"{what}: a JSON object is expected")
    out: dict[int, int] = {}
    for k, v in obj.items():
        try:
            out[int(k)] = int(v)
        except (TypeError, ValueError):
            raise ValueError(f"{what}: {k!r}: {v!r} is not an integer map entry") from None
    return out


def _parse_expert_lists(obj: Any, what: str) -> dict[int, list[int]]:
    if not isinstance(obj, dict):
        raise TypeError(f"{what}: a JSON object {{layer: [expert ids]}} is expected")
    out: dict[int, list[int]] = {}
    for k, v in obj.items():
        if not isinstance(v, list):
            raise TypeError(f"{what}: layer {k!r}: a list of expert ids is expected")
        out[int(k)] = [int(e) for e in v]
    return out


@dataclass(frozen=True)
class SlotLayout:
    """The slot layout of a pooled image (per layer): slots, the slot run's bytes, slab offsets and strides."""

    layers: list[int]
    slots: dict[int, int]
    run_bytes: dict[int, int]
    slab_offsets: dict[int, list[int]]
    slab_names: dict[int, list[str]]
    slab_strides: dict[int, list[int]]
    slab_bytes: dict[int, list[int]]

    def layer_dict(self, L: int) -> dict[str, Any]:
        return {"slots": self.slots[L], "run_bytes": self.run_bytes[L], "slabs": [
            {"name": n, "offset": o, "stride": s, "bytes": b}
            for n, o, s, b in zip(self.slab_names[L], self.slab_offsets[L], self.slab_strides[L],
                                  self.slab_bytes[L], strict=True)]}


def layout_of_image(image: Any) -> SlotLayout:
    """The per-layer slot layout of a ``TileImage``/``QwenImage``-like object (``slabs`` with ``layer``, ``cols``,
    ``offset``, ``col_stride``, ``col_bytes``, ``name``; ``pool_of(L)`` or ``pool``)."""
    layers: list[int] = []
    for r in image.slabs:
        if r.layer not in layers:
            layers.append(r.layer)
    names: dict[int, list[str]] = {}
    offsets: dict[int, list[int]] = {}
    strides: dict[int, list[int]] = {}
    nbytes: dict[int, list[int]] = {}
    slots: dict[int, int] = {}
    run_bytes: dict[int, int] = {}
    for L in layers:
        rs = [r for r in image.slabs if r.layer == L]
        names[L] = [getattr(r, "name", f"slab{i}") for i, r in enumerate(rs)]
        offsets[L] = [int(r.offset) for r in rs]
        strides[L] = [int(r.col_stride) for r in rs]
        nbytes[L] = [int(r.col_bytes) for r in rs]
        slots[L] = int(image.pool_of(L) if hasattr(image, "pool_of") else image.pool)
        assert all(r.cols == rs[0].cols for r in rs), f"layer {L}: slab regions disagree on cols"
        # A slot's run: slot s is at region.col_stride's first slab offset + 2 s col_stride; half = sum of the
        # layer's slab regions' col_bytes (all slabs share the same col_stride = half).
        half = sum(int(r.col_bytes) for r in rs)
        assert all(int(r.col_stride) == half for r in rs), (L, [int(r.col_stride) for r in rs], half)
        run_bytes[L] = 2 * half
    return SlotLayout(layers=layers, slots=slots, run_bytes=run_bytes, slab_offsets=offsets, slab_names=names,
                      slab_strides=strides, slab_bytes=nbytes)


def model_files(gguf: GGUFFile, extra: list[str] | None = None) -> list[dict[str, Any]]:
    """The model's files as the manifest records them: path, name, size, inode, mtime (ns), and split count. The
    list is the GGUF's shards (``GGUFFile.shards``: the split files llama.cpp's gguf-split wrote), in order; any
    ``extra`` paths given with ``-d`` are appended (unchecked beyond their stat)."""
    paths = [p for p, _ in gguf.shards] + list(extra or [])
    out: list[dict[str, Any]] = []
    for p in paths:
        st = os.stat(p)
        out.append({"path": p, "name": os.path.basename(p), "size": int(st.st_size), "inode": int(st.st_ino),
                    "mtime_ns": int(st.st_mtime_ns)})
    return out


def check_model_files(gguf: GGUFFile, files: list[dict[str, Any]]) -> None:
    """Raise ``ValueError`` unless the GGUF's shards match the manifest's file records: the same names (in order),
    sizes, mtimes (ns) and inodes; a moved or copied model file is refused too (rebuild the manifest or pass the
    original path)."""
    shards = [os.path.basename(p) for p, _ in gguf.shards]
    names = [f["name"] for f in files[:len(shards)]]
    if shards != names:
        raise ValueError(f"model files {shards} do not match the manifest's {names}")
    for p, f in zip((p for p, _ in gguf.shards), files[:len(shards)], strict=True):
        st = os.stat(p)
        if int(st.st_size) != f["size"]:
            raise ValueError(f"{p}: size {st.st_size} != manifest {f['size']}")
        if "mtime_ns" in f and int(st.st_mtime_ns) != f["mtime_ns"]:
            raise ValueError(f"{p}: mtime_ns {st.st_mtime_ns} != manifest {f['mtime_ns']} (model file changed?)")
        if "inode" in f and int(st.st_ino) != f["inode"]:
            raise ValueError(f"{p}: inode {st.st_ino} != manifest {f['inode']} (model file replaced?)")


def _entries_payload(entries: list[dict[str, Any]]) -> bytes:
    return json.dumps(entries, sort_keys=True, separators=(",", ":")).encode()


def manifest_digest(manifest: dict[str, Any]) -> str:
    """A digest of the manifest's entries (the list as written), for a quick consistency check."""
    return f"{zlib.crc32(_entries_payload(manifest['entries'])) & 0xffffffff:08x}"


def _pack_expert(image: Any, blocks: list[Any], L: int, e: int, nbytes: int, threads: int = 0) -> np.ndarray:
    """One expert's slot bytes: a zeroed ``nbytes`` buffer packed with ``place(blocks, [(e, 0)])``."""
    buf = np.zeros(int(nbytes), np.uint8)
    _pack_tiles(buf, image.place(blocks, [(e, 0)]), threads=threads, item_rows=PACK_ROWS)
    return buf


def _write_sidecar(
    image: Any,
    lay: SlotLayout,
    plans: dict[int, list[int]],
    *,
    out: str,
    manifest: str,
    files: list[dict[str, Any]],
    n_experts: int,
    slots: int,
    slot_plan: dict[int, int] | None,
    threads: int = 0,
    force: bool = False,
    progress: Any = None,
    release: Any = None,
    model_path: str = "",
    general_name: str = "",
    split_count: int = 1,
    entry_bytes: dict[int, int] | None = None,
) -> dict[str, Any]:
    """Write the sidecar binary and manifest for ``plans`` (validated ``{layer: [expert ids]}``) of a slot layout.
    ``entry_bytes``: per layer the entry's bytes (default: the layout's ``run_bytes``: the slot-shaped run)."""
    if os.path.exists(out) and not force:
        raise FileExistsError(f"{out}: exists (use --force to overwrite)")
    if os.path.exists(manifest) and not force:
        raise FileExistsError(f"{manifest}: exists (use --force to overwrite)")
    layers = lay.layers
    entries: list[dict[str, Any]] = []
    os.makedirs(os.path.dirname(os.path.abspath(out)) or ".", exist_ok=True)
    tmp = out + f".tmp.{os.getpid()}"
    blocks_of = {L: image.expert_blocks(L) for L in layers if plans.get(L)}
    try:
        with open(tmp, "wb") as fh:
            for L in layers:
                n = int((entry_bytes or lay.run_bytes)[L])
                for e in plans.get(L, []):
                    buf = _pack_expert(image, blocks_of[L], L, e, n, threads)
                    off = fh.tell()
                    if off % ALIGN:
                        raise AssertionError(f"{out}: entry offset {off} is not {ALIGN}-aligned")
                    fh.write(memoryview(buf).cast("B"))
                    if pad := _align_up(n) - n:
                        fh.write(b"\0" * pad)
                    entries.append({"layer": int(L), "expert": int(e), "offset": int(off), "nbytes": int(n),
                                    "crc32": zlib.crc32(buf) & 0xffffffff})
                    if progress is not None:
                        progress(L, e, n, off)
                if release is not None and plans.get(L):
                    release(L, blocks_of[L])
        os.replace(tmp, out)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    man: dict[str, Any] = {
        "magic": MAGIC, "version": VERSION, "align": ALIGN,
        "sidecar": os.path.abspath(out),
        "model": {"files": files, "split_count": int(split_count), "path": model_path,
                  "general.name": general_name},
        "layout": {"kind": "pool-slots",
                   "slots": (int(slots) if slots else None),
                   "slot_plan": ({str(L): int(c) for L, c in slot_plan.items()} if slot_plan else None),
                   "run_bytes": {str(L): int(n) for L, n in lay.run_bytes.items()},
                   "layers": {str(L): lay.layer_dict(L) for L in layers}},
        "n_experts": int(n_experts), "layers": [int(L) for L in layers],
        "count": len(entries), "entries_bytes": int(os.path.getsize(out)),
        "entries": entries,
    }
    man["digest"] = manifest_digest(man)
    mtmp = manifest + f".tmp.{os.getpid()}"
    try:
        with open(mtmp, "w", encoding="utf-8") as fh:
            json.dump(man, fh, indent=1)
            fh.write("\n")
        os.replace(mtmp, manifest)
    except BaseException:
        try:
            os.unlink(mtmp)
        except OSError:
            pass
        raise
    return man


def build(
    model: str,
    *,
    out: str,
    manifest: str,
    slots: int = 0,
    slot_plan: dict[int, int] | None = None,
    experts: dict[int, list[int]] | None = None,
    n_experts: int | None = None,
    threads: int = 0,
    extra_d: list[str] | None = None,
    force: bool = False,
    progress: Any = None,
) -> dict[str, Any]:
    """Bake the sidecar: the hot experts of every MoE layer (``experts``: ``{layer: [expert ids]}``, ranked, deduped
    and valid ids only, at most the layer's slots; ``None``: the first ``slots`` experts of every layer) into ``out``
    (a binary file, entries 4096-aligned, each followed by zero padding) and write its JSON manifest. Refuses to
    overwrite an existing sidecar (or manifest) unless ``force``. Returns the manifest (a dict)."""
    if os.path.exists(out) and not force:
        raise FileExistsError(f"{out}: exists (use --force to overwrite)")
    if os.path.exists(manifest) and not force:
        raise FileExistsError(f"{manifest}: exists (use --force to overwrite)")
    if bool(slots) == bool(slot_plan):
        raise ValueError("one of --slots or a per-layer slot plan is required")
    from artlite.model_config import QwenConfig
    from models.qwen35.image import QwenImage
    gguf = GGUFFile(model)

    cfg = QwenConfig.from_gguf(gguf)
    if not cfg.moe:
        raise ValueError(f"{model}: not an MoE model (no experts)")
    E = int(cfg.n_experts)
    if n_experts is not None and n_experts != E:
        raise ValueError(f"--n-experts {n_experts} != the model's {E}")
    pool_opt: int | dict[int, int] = int(slots) if slots else {int(L): int(c) for L, c in (slot_plan or {}).items()}
    image = QwenImage(gguf, cfg, mtp=False, pool=pool_opt)
    lay = layout_of_image(image)
    # (the layers the pool covers: those with slab regions)
    layers = lay.layers
    if slot_plan and set(slot_plan) != set(layers):
        raise ValueError(f"--slot-plan must list every MoE layer {layers}, got {sorted(slot_plan)}")
    for L in layers:
        c = lay.slots[L]
        if not 0 < c < E:
            raise ValueError(f"layer {L}: slots {c} must be in 1 .. {E - 1} (an expert pool)")
    # (the hot set per layer: ranked, deduped, valid ids, at most slots[L])
    plans: dict[int, list[int]] = {}
    if experts is None:
        for L in layers:
            plans[L] = list(range(min(E, lay.slots[L])))
    else:
        for L, ids in experts.items():
            if L not in lay.slots:
                raise ValueError(f"--experts-file: layer {L} is not an MoE layer ({layers[0]}..{layers[-1]})")
            seen: list[int] = []
            for e in ids:
                if 0 <= e < E and e not in seen:
                    seen.append(e)
            if len(seen) > lay.slots[L]:
                raise ValueError(f"--experts-file: layer {L}: {len(seen)} experts > {lay.slots[L]} slots "
                                 f"(drop experts or raise the slots)")
            plans[L] = seen
        for L in layers:  # (layers the file does not mention: no hot experts, nothing baked)
            plans.setdefault(L, [])
    # (bake: each expert is packed into a fresh slot-shaped buffer by the C++ packer (``threads``), then written;
    # the layer's pages are given back after its experts)
    files_ = model_files(gguf, extra_d)

    def release(L: int, blocks: list[Any]) -> None:
        gguf.release()

    return _write_sidecar(image, lay, plans, out=out, manifest=manifest, files=files_, n_experts=E, slots=int(slots),
                          slot_plan={int(L): int(c) for L, c in slot_plan.items()} if slot_plan else None,
                          threads=threads, force=force, progress=progress, release=release, model_path=model,
                          general_name=str(gguf.meta.get("general.name", "")),
                          split_count=int(gguf.meta.get("split.count", 1)))


def load_manifest(path: str) -> dict[str, Any]:
    """Read and validate a manifest's structure (not its sidecar's bytes)."""
    m = _load_json(path)
    if not isinstance(m, dict):
        raise TypeError(f"{path}: not a JSON object")
    if m.get("magic") != MAGIC:
        raise ValueError(f"{path}: magic {m.get('magic')!r} != {MAGIC!r}")
    if int(m.get("version", -1)) != VERSION:
        raise ValueError(f"{path}: version {m.get('version')!r} != {VERSION}")
    if int(m.get("align", 0)) != ALIGN:
        raise ValueError(f"{path}: align {m.get('align')!r} != {ALIGN}")
    if not isinstance(m.get("model"), dict) or not isinstance(m["model"].get("files"), list) \
            or not isinstance(m.get("layout"), dict):
        raise TypeError(f"{path}: model files or layout missing")
    for f in m["model"]["files"]:
        if not isinstance(f, dict) or not {"name", "size"} <= set(f):
            raise TypeError(f"{path}: model file record {f!r} incomplete")
    run_bytes = m["layout"].get("run_bytes")
    if not isinstance(run_bytes, dict):
        raise TypeError(f"{path}: layout.run_bytes missing")
    entries = m.get("entries")
    if not isinstance(entries, list):
        raise TypeError(f"{path}: no entries list")
    seen: set[tuple[int, int]] = set()
    seen_layers: dict[int, int] = {}
    for i, en in enumerate(entries):
        try:
            L, e, off, n, crc = int(en["layer"]), int(en["expert"]), int(en["offset"]), int(en["nbytes"]), int(
                en["crc32"])
        except (KeyError, TypeError, ValueError) as ex:
            raise ValueError(f"{path}: entry {i}: {ex}") from None
        if off % ALIGN:
            raise ValueError(f"{path}: entry {i} ({L}:{e}): offset {off} not {ALIGN}-aligned")
        if not 0 < n <= (1 << 30):
            raise ValueError(f"{path}: entry {i} ({L}:{e}): nbytes {n} out of range")
        if not 0 <= crc <= 0xffffffff:
            raise ValueError(f"{path}: entry {i} ({L}:{e}): crc32 {crc} out of range")
        if str(L) not in run_bytes or int(run_bytes[str(L)]) != n:
            raise ValueError(f"{path}: entry {i} ({L}:{e}): nbytes {n} != the layer's run_bytes")
        key = (L, e)
        if key in seen:
            raise ValueError(f"{path}: duplicate entry {L}:{e}")
        seen.add(key)
        seen_layers[L] = seen_layers.get(L, 0) + 1
    if m.get("layers") is not None and any(L not in [int(x) for x in m["layers"]] for L in seen_layers):
        # (the MoE layers laid out; a layer with no hot experts may have no entry)
        raise ValueError(f"{path}: entries in layers {sorted(seen_layers)} not in the image's {m['layers']}")
    if m["layout"].get("slot_plan") is not None:
        for L, c in m["layout"]["slot_plan"].items():
            if L in {str(x) for x in seen_layers} and seen_layers[int(L)] > int(c):
                raise ValueError(f"{path}: layer {L}: more entries than slots {c}")
    if m["layout"].get("slots") and any(n > int(m["layout"]["slots"]) for n in seen_layers.values()):
        raise ValueError(f"{path}: more entries in a layer than slots {m['layout']['slots']}")
    if int(m.get("count", len(entries))) != len(entries):
        raise ValueError(f"{path}: count {m.get('count')} != {len(entries)} entries")
    if "digest" in m and m["digest"] != manifest_digest(m):
        raise ValueError(f"{path}: digest mismatch (entries edited?)")
    return m


def _spot_pairs(m: dict[str, Any], n: int, seed: int = 0) -> list[tuple[int, int]]:
    rng = np.random.default_rng(seed)
    entries = m["entries"]
    if not entries:
        return []
    k = min(n, len(entries))
    if k == len(entries):
        return [(int(e["layer"]), int(e["expert"])) for e in entries]
    # (one per layer first, then random: a spot check covers every layer)
    first: list[tuple[int, int]] = []
    seen: set[int] = set()
    for e in entries:
        if int(e["layer"]) not in seen:
            seen.add(int(e["layer"]))
            first.append((int(e["layer"]), int(e["expert"])))
    if len(first) >= k:
        return first[:k]
    rest = [e for e in entries if (int(e["layer"]), int(e["expert"])) not in set(first)]
    pick = rng.choice(len(rest), size=k - len(first), replace=False)
    return first + [(int(rest[int(i)]["layer"]), int(rest[int(i)]["expert"])) for i in pick]


def verify(
    manifest_path: str,
    *,
    full: bool = False,
    spot: int = 0,
    experts: list[tuple[int, int]] | None = None,
    threads: int = 0,
    sidecar: str | None = None,
    check_model: bool = False,
    model: str | None = None,
) -> dict[str, Any]:
    """Verify a manifest's sidecar: every entry's offset alignment, in-bounds, and CRC32 over its ``nbytes`` bytes
    (``full``: every entry; else ``spot`` random entries, or the given (layer, expert) pairs; default: the first
    entry of each layer). With ``check_model`` (and the model path, or the manifest's ``model.path`` when it exists)
    also check the model files' names/sizes/inodes/mtimes against the manifest. Returns a report dict; raises
    ``ValueError`` on a mismatch. Without ``full``/``spot``/``experts``: the first entry of every layer."""
    m = load_manifest(manifest_path)
    path = sidecar or m.get("sidecar")
    if path is None:
        raise ValueError(f"{manifest_path}: no 'sidecar' field; give --sidecar")
    if not os.path.exists(path) and not os.path.isabs(path):
        cand = os.path.join(os.path.dirname(os.path.abspath(manifest_path)), path)
        if os.path.exists(cand):
            path = cand
    if check_model:
        mp = model or m["model"]["path"]
        gguf = GGUFFile(mp)
        check_model_files(gguf, m["model"]["files"])
    entries = m["entries"]
    by_key = {(int(en["layer"]), int(en["expert"])): en for en in entries}
    size = os.path.getsize(path)
    for en in entries:
        if int(en["offset"]) + int(en["nbytes"]) > size:
            raise ValueError(f"{path}: entry {en['layer']}:{en['expert']} runs past the file "
                             f"({en['offset']}+{en['nbytes']} > {size})")
    if full:
        todo = entries
    elif experts:
        todo = []
        for key in experts:
            if key not in by_key:
                raise ValueError(f"{manifest_path}: no entry for layer {key[0]} expert {key[1]}")
            todo.append(by_key[key])
    elif spot:
        todo = [by_key[k] for k in _spot_pairs(m, spot)]
    else:
        todo = [next(en for en in entries if int(en["layer"]) == L) for L in m.get("layers", []) if any(
            int(en["layer"]) == L for en in entries)]
    # (read in threads: pread per entry into a scratch buffer, CRC in the same thread; no O_DIRECT here: verify is
    # an offline check, the runtime's O_DIRECT path is separate)
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_CLOEXEC", 0))
    bad: list[tuple[int, int, int, int]] = []

    def check(en: dict[str, Any]) -> tuple[int, int, int, int]:
        n = int(en["nbytes"])
        buf = np.empty(n, np.uint8)
        mv = memoryview(buf).cast("B")
        got = 0
        while got < n:
            r = os.preadv(fd, [mv[got:]], int(en["offset"]) + got)
            if r <= 0:
                raise ValueError(f"{path}: short read at {en['offset'] + got}")
            got += r
        crc = zlib.crc32(buf) & 0xffffffff
        return int(en["layer"]), int(en["expert"]), int(en["crc32"]), crc

    try:
        if threads and len(todo) > 1:
            with ThreadPoolExecutor(int(threads)) as ex:
                results = list(ex.map(check, todo))
        else:
            results = [check(en) for en in todo]
    finally:
        os.close(fd)
    for L, e, want, got in results:
        if want != got:
            bad.append((L, e, want, got))
    if bad:
        raise ValueError(f"{path}: CRC32 mismatch in {len(bad)} entries, first {bad[0]}")
    return {"manifest": manifest_path, "sidecar": path, "checked": len(todo), "total": len(entries),
            "full": full, "ok": True, "size": size, "bytes": int(sum(int(en["nbytes"]) for en in todo))}


def inspect(manifest_path: str) -> dict[str, Any]:
    """A manifest's summary (structure validated)."""
    m = load_manifest(manifest_path)
    entries = m["entries"]
    per_layer: dict[str, int] = {}
    for en in entries:
        per_layer[str(en["layer"])] = per_layer.get(str(en["layer"]), 0) + 1
    return {"manifest": manifest_path, "magic": m["magic"], "version": m["version"], "align": m["align"],
            "model": m["model"]["files"][0]["name"] if m["model"].get("files") else None,
            "split_count": m["model"].get("split_count"), "n_experts": m.get("n_experts"),
            "slots": m["layout"].get("slots"), "slot_plan": m["layout"].get("slot_plan"),
            "run_bytes": m["layout"].get("run_bytes"), "layers": m.get("layers"),
            "count": len(entries), "entries_bytes": m.get("entries_bytes"),
            "per_layer": per_layer,
            "expert_bytes": {L: int(m["layout"]["run_bytes"][str(L)]) for L in m.get("layers", [])},
            "sample_entries": entries[:3]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="artlite-moe-sidecar", description="Offline packed MoE expert sidecar")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="bake the sidecar and its manifest")
    b.add_argument("-m", "--model", required=True, help="the model's first GGUF file (of a split one)")
    b.add_argument("-d", "--extra", action="append", default=[], help="more model files (appended to the manifest)")
    b.add_argument("--slots", type=int, default=0, help="experts per layer in the pool's slots")
    b.add_argument("--slot-plan", help="JSON {layer: slots} (like --moe-slot-plan)")
    b.add_argument("--out", required=True, help="the sidecar binary")
    b.add_argument("--manifest", required=True, help="the sidecar's JSON manifest")
    b.add_argument("--experts-file", help="JSON {layer: [expert ids]} (hot experts, --moe-prewarm's shape)")
    b.add_argument("--n-experts", type=int, help="the model's experts (checked against the GGUF)")
    b.add_argument("--threads", type=int, default=0, help="pack threads (0: the packer's default)")
    b.add_argument("--force", action="store_true", help="overwrite an existing sidecar/manifest")
    i = sub.add_parser("inspect", help="print a manifest's summary")
    i.add_argument("--manifest", required=True)
    v = sub.add_parser("verify", help="check the sidecar's entries against the manifest (CRC32)")
    v.add_argument("--manifest", required=True)
    v.add_argument("--sidecar", help="the binary (default: the manifest's sidecar, or the manifest with .bin)")
    v.add_argument("--full", action="store_true", help="check every entry")
    v.add_argument("--spot", type=int, default=0, help="check N random entries")
    v.add_argument("--experts", help="comma-separated L:e pairs to check")
    v.add_argument("--threads", type=int, default=0)
    v.add_argument("--check-model", action="store_true", help="also check the model files against the manifest")
    v.add_argument("-m", "--model", help="the model's first file for --check-model")
    a = ap.parse_args(argv)
    if a.cmd == "build":
        try:
            experts = _parse_expert_lists(_load_json(a.experts_file), "--experts-file") if a.experts_file else None
            plan = _parse_int_map(_load_json(a.slot_plan), "--slot-plan") if a.slot_plan else None
        except (OSError, ValueError, TypeError) as e:
            print(f"build: {e}", file=sys.stderr)
            return 1

        def done(L: int, e: int, n: int, off: int) -> None:
            print(f"  layer {L} expert {e}: {n} B at {off}", file=sys.stderr)

        m = build(a.model, out=a.out, manifest=a.manifest, slots=a.slots, slot_plan=plan, experts=experts,
                  n_experts=a.n_experts, threads=a.threads, extra_d=a.extra, force=a.force,
                  progress=done if sys.stderr.isatty() else None)
        print(f"built {a.manifest}: {m['count']} entries, {m['entries_bytes']} bytes", file=sys.stderr)
        return 0
    if a.cmd == "inspect":
        print(json.dumps(inspect(a.manifest), indent=1))
        return 0
    pairs = None
    if a.experts:
        pairs = []
        for part in a.experts.split(","):
            L, _, e = part.partition(":")
            if not _ or not L.strip().isdigit() or not e.strip().isdigit():
                ap.error(f"--experts: {part!r}: expected L:e")
            pairs.append((int(L), int(e)))
    try:
        r = verify(a.manifest, full=a.full, spot=a.spot, experts=pairs, threads=a.threads, sidecar=a.sidecar,
                   check_model=a.check_model, model=a.model)
    except (ValueError, OSError) as e:
        print(f"verify: {e}", file=sys.stderr)
        return 1
    print(json.dumps(r, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
