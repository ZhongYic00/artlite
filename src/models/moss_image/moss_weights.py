"""The DiT's weights as the standard pipeline loads them: the checkpoint's virtual GGUF into the image, packed by the
native packer in a background thread, and the packed blob's disk cache.

The three pieces `decode.image.TileImage` gives a model's weights are here per image:

- ``nbytes``: the buffer's bytes;
- ``pack(out, threads=0) -> bool``: pack the image into ``out`` (a user BO's map), the native packer
  (``_native.pack_tiles``: the BFP16/BF16 tiles' C++ packer, threads over work items of 2048 rows, non-temporal
  stores), and return whether bytes went through the CPU caches (a buffer the caller must flush: ``overlay.
  WeightBuffer``'s contract);
- the source: the checkpoint's tensors, read in place from the shards' memory maps (``Checkpoint``), never copied.

The images' layouts are `moss_image`'s: a segment's shard of the 42 layers puts layer L's region at ``L * size``
(``PackedWeights``: the five BOs `moss_chain.Sharded` gives the weight segments, so no BO and no layer offset leaves
the AIE's 32-bit windows) — the source of the four weight segments and the shared patch embed.

``PackedWeights`` allocates the five BOs and starts the packing from construction: the caller's Chain / Block
construction, its designs' compile and the text / head / VAE loads run meanwhile (the packer releases the GIL). Its
``wait`` is what a dispatch needs; `moss_chain.Chain` and `moss_block.Block` call it themselves.

The packed blob (``~/.cache/artlite/common/moss-image/<key>.packed``, 5.35 GB) is the five segments' bytes then the
patch embed's, written after the first pack; a later load reads it with ``Buffer.read_file`` (parallel reads,
non-temporal stores) into the same BOs and flushes them. The key is the checkpoint's files (name, size, modification
time: ``vision.state``'s rule) under the format's version: a replaced checkpoint packs again.

Every byte is the one `moss_image`'s packer writes (the same BFP16 tiles, the same row orders): the gate up's 8-row
``[gate | hidden]`` interleave and the qkv's ``q | k | v`` rows are the packer's ``rows`` (a row index map over the
stacked checkpoint tensors), the patch embed's K pads to one 1024-column chunk in memory.
"""

from __future__ import annotations

import hashlib
import os
import struct
import threading

import numpy as np

from artlite import cache, parallel_compile, settings
from artlite.operators import bfp16

from . import moss_image as MI
from . import moss_plan as P

SEGMENTS = ("qkv", "o", "gate_up", "down")  # (the weight segments' image regions, a layer's order)
SHARDS = (("qkv", 1), ("o", 1), ("gate_up", 2), ("down", 1))  # (a segment's BOs: the gate up's two, 21 layers each)
FORMAT = 1  # (the packed blob's layout: the images' layout and the packer's bytes)
MAGIC = b"MOSSIMG1"
HEADER = 24  # (the blob's ``<8sIIQ``: magic, format, layers, the file's bytes)
NSB = P.KC // 256  # (a tile's super-blocks: 1024 columns)


class Checkpoint:
    """A MOSS-Image DiT checkpoint and its packer: the tensors by their GGUF names (``MI.open_checkpoint``), each one's
    rows as a view of the shard's memory map, and the packer's blocks for a projection of a layer."""

    def __init__(self, path: str) -> None:
        self.path = os.path.expanduser(path)
        self.gguf = MI.open_checkpoint(self.path)
        self.image = MI.MossImage()
        self.image.verify()
        self.layers = int(self.gguf.meta[f"{MI.GGUF_ARCH}.block_count"])

    @property
    def files(self) -> list[tuple[str, np.ndarray]]:
        """The shards and their mappings (``pack_tiles``' ``files``: read ahead through its own views)."""
        return self.gguf.files

    def rows(self, hf_name: str) -> np.ndarray:
        """A tensor's rows as (N, row bytes) uint8, a view of the shard's memory map (a computed tensor: in memory)."""
        t = self.gguf.tensor(MI.gguf_name(hf_name))
        if t.qtype != "BF16":
            raise ValueError(f"{hf_name}: {t.qtype}, a bf16 matrix (the image's BFP16 tiles round to 9 bits)")
        raw = t.raw if t.raw.dtype == np.uint8 else t.raw.view(np.uint8)
        raw = np.ascontiguousarray(raw) if not raw.flags.c_contiguous else raw
        return raw.reshape(raw.shape[0], -1)

    def block(self, projection: str, layer: int, offset: int) -> tuple:
        """``pack_tiles``' block of a layer's projection at the image's byte ``offset``: the checkpoint's stacked
        tensors (q, k, v; the gate up's hidden then gate; else the one), the output row map (`_tile_block`), the
        image's column walk."""
        p = _projection(projection)
        prefix = f"layers.{layer}.proj."
        if projection == "qkv":
            tensors = [self.rows(prefix + n + ".weight") for n in ("q", "k", "v")]
            perm = np.arange(p.N)
        elif projection == "gate_up":
            hidden = self.rows(prefix + "ffn_up_gate.weight")  # (one tensor: its two halves stack)
            f = P.F_MODEL
            tensors = [hidden[:f], hidden[f:]]
            i, j = np.arange(p.N) // 16, np.arange(p.N) % 16
            perm = np.where(j < 8, f + 8 * i + j, 8 * i + (j - 8))  # ([8 gate | 8 hidden] a pair; gate = even)
        else:
            tensors = [self.rows(prefix + ("ffn_down" if projection == "down" else "o") + ".weight")]
            perm = np.arange(p.N)
        return _tile_block(p, offset, tensors, perm)

    def patch_embed(self) -> np.ndarray:
        """The shared video embedder's region bytes (3 538 944 B): (3072, 128) bf16 -> the image's zero-padded
        (3072, 1024) chunk, bfp16 panels (the one projection the K pads, packed here)."""
        w = self.rows("video_embedder.weight").view(np.uint16)
        x = np.zeros((P.D_MODEL, P.KC), np.float32)
        x[:, :P.PATCH_EMBED.K] = (w.astype(np.uint32) << 16).view(np.float32)
        return np.asarray(bfp16.to_panels(x)).view(np.uint8).reshape(-1)


def _projection(name: str) -> P.Projection:
    return next(p for p in P.PROJECTIONS if p.name == name)


def _tile_block(p: P.Projection, offset: int, tensors: list[np.ndarray], perm: np.ndarray) -> tuple:
    """``pack_tiles``' block of projection ``p`` at ``offset``: the stacked ``tensors`` (bf16 rows), the output row
    ``perm`` (a row's stacked index), the image's columns of row tiles over the K chunks."""
    n, row_tiles, k_chunks = p.n_per_col, p.row_tiles, p.k_chunks
    col_stride = row_tiles * k_chunks * MI.TILE_BYTES
    rows = np.stack([perm[c * n:(c + 1) * n].astype(np.int64) for c in range(P.COLS)])
    assert rows.shape == (P.COLS, n) and rows.max(initial=0) < sum(t.shape[0] for t in tensors), (p.name, rows.shape)
    return ("BFP16/BF16", P.ROWT, MI.TILE_BYTES, NSB, k_chunks, k_chunks, row_tiles, 0, offset, col_stride,
            tensors, rows, p.K // 256, 1)


def _pack(blocks: list[tuple], out: np.ndarray, files: list[tuple[str, np.ndarray]], threads: int) -> None:
    from artlite import _native

    _native.pack_tiles(out, blocks, threads=threads, files=files)


class SegmentImage:
    """One weight segment's image for a BO (the ``WeightBuffer`` contract): the layers' regions, a layer's at
    ``layer * size`` in ``shard``'s slice of the layers (the gate up's two BOs of 21 layers each keep every offset
    inside the AIE's 32-bit windows)."""

    def __init__(self, cp: Checkpoint, name: str, shard: int = 0, shards: int = 1, layers: int = P.LAYERS):
        self.cp, self.name = cp, name
        self.layers, self.shards, self.shard = layers, shards, shard
        self.size = MI.MossImage().at(name)[1]
        self.per = -(-layers // shards)
        self.first, self.last = shard * self.per, min(layers, (shard + 1) * self.per)

    @property
    def nbytes(self) -> int:
        return (self.last - self.first) * self.size

    def pack(self, out: np.ndarray, *, threads: int = 0) -> bool:
        """Pack the shard's layers into ``out`` (``nbytes``): the native packer (non-temporal stores: no CPU caches to
        flush, False)."""
        blocks = [self.cp.block(self.name, layer, (layer - self.first) * self.size) for layer in range(self.first, self.last)]
        _pack(blocks, out[:self.nbytes], self.cp.files, threads)
        return False


class PatchImage:
    """The shared patch embed's image (the one projection whose K pads, packed on the host)."""

    def __init__(self, cp: Checkpoint) -> None:
        self.cp = cp
        self.size = MI.MossImage().at("patch_embed")[1]

    @property
    def nbytes(self) -> int:
        return self.size

    def pack(self, out: np.ndarray, *, threads: int = 0) -> bool:
        """The region's bytes into ``out`` (bfp16 panels; CPU stores: the caller flushes)."""
        out[:self.size] = self.cp.patch_embed()
        return True


class ModelImage:
    """The whole model's image in one buffer (the ``WeightBuffer`` contract): the 42 layers' four projections at
    ``moss_image.model_regions``' offsets, then the shared patch embed. `moss_chain.Blobs` packs it in a thread."""

    def __init__(self, cp: Checkpoint, layers: int = P.LAYERS) -> None:
        self.cp, self.layers = cp, layers
        self.layout = MI.model_regions()
        self.patch_at = self.layout["patch_embed"][0]

    @property
    def nbytes(self) -> int:
        return MI.model_bytes()

    def pack(self, out: np.ndarray, *, threads: int = 0) -> bool:
        """Every layer then the patch embed (the tiles by the native packer; the patch embed's bytes by the host)."""
        blocks = [self.cp.block(name, layer, self.layout[f"L{layer}.{name}"][0])
                  for layer in range(self.layers) for name in SEGMENTS]
        _pack(blocks, out[:self.patch_at], self.cp.files, threads)
        out[self.patch_at:self.patch_at + self.cp.image.at("patch_embed")[1]] = self.cp.patch_embed()
        return True  # (the patch embed's region: CPU stores)


def pack_layer(path: str, layer: int = 0) -> tuple[MI.MossImage, np.ndarray]:
    """A layer's image and its bytes (the same bytes `moss_image.from_file` writes, by the native packer): the
    single-layer layout (the patch embed, then qkv, o, gate up, down). A checkpoint's one layer, for
    ``Chain.from_checkpoint`` / ``Block.from_checkpoint`` (a single ``.safetensors`` file: `from_file`'s read)."""
    if not os.path.isdir(os.path.expanduser(path)):
        return MI.from_file(path, layer)
    cp = Checkpoint(path)
    img = MI.MossImage()
    img.verify()
    if not 0 <= layer < P.LAYERS:
        raise ValueError(f"layer {layer} out of [0, P.LAYERS)")
    out = np.zeros(img.size, np.uint8)
    _pack([cp.block(name, layer, img.at(name)[0]) for name in SEGMENTS], out, cp.files, 0)
    at, size = img.at("patch_embed")
    out[at:at + size] = cp.patch_embed()
    return img, out


# ---- the packed blob's disk cache ------------------------------------------------------------------------------------


def blob_key(path: str) -> str:
    """The packed blob's key: the checkpoint's files (name, size, modification time: ``vision.state``'s rule) and the
    format's version (no absolute path: a moved checkpoint keeps its blob)."""
    from artlite import hf_model

    h = hashlib.sha256(f"{MI.GGUF_ARCH} v{FORMAT}".encode())
    for f in hf_model.model_files(path):
        st = os.stat(f)
        h.update(f"{os.path.basename(f)} {st.st_size} {st.st_mtime_ns}\n".encode())
    return h.hexdigest()


def _layout(image: MI.MossImage, layers: int) -> tuple[dict[tuple[str, int], tuple[int, int]], tuple[int, int], int]:
    """The blob's segments' (file offset, bytes) and the patch embed's, after the header: the segments in the BOs'
    order, each shard's bytes consecutive."""
    offsets: dict[tuple[str, int], tuple[int, int]] = {}
    at = HEADER
    for name, shards in SHARDS:
        per = -(-layers // shards)
        for shard in range(shards):
            n = min(layers, (shard + 1) * per) - shard * per
            offsets[(name, shard)] = (at, n * image.at(name)[1])
            at += n * image.at(name)[1]
    patch = (at, image.at("patch_embed")[1])
    at += patch[1]
    return offsets, patch, at


class Blob:
    """A checkpoint's packed blob: its file, the segments' and the patch embed's (offset, bytes), and whether the file
    holds this layout (its size and header)."""

    def __init__(self, path: str, image: MI.MossImage, layers: int = P.LAYERS, *, cache_dir: str | None = None):
        self.key = blob_key(path)
        self.file = os.path.join(cache_dir or cache.common("moss-image"), f"{self.key}.packed")
        self.offsets, self.patch, self.total = _layout(image, layers)
        self.layers = layers
        self.valid = self._check()

    def _check(self) -> bool:
        try:
            if os.path.getsize(self.file) != self.total:
                return False
            with open(self.file, "rb") as f:
                head = f.read(HEADER)
        except OSError:
            return False
        magic, version, layers, total = struct.unpack("<8sIIQ", head)
        return magic == MAGIC and version == FORMAT and layers == self.layers and total == self.total

    def write(self, bos: dict[str, list[object]], patch: np.ndarray) -> None:
        """Write the BOs' bytes (the header, the segments in the layout's order, then the patch embed) through a
        temporary file renamed into place (a killed writer leaves only its ``.tmp``)."""
        tmp = f"{self.file}.{os.getpid()}.{threading.get_ident()}.tmp"
        try:
            os.makedirs(os.path.dirname(self.file), exist_ok=True)
            with open(tmp, "wb") as f:
                f.write(struct.pack("<8sIIQ", MAGIC, FORMAT, self.layers, self.total))
                f.writelines(bos[name][shard].map() for name, shard in self.offsets)
                f.write(patch)
            os.replace(tmp, self.file)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise


# ---- the five weight segments' BOs -----------------------------------------------------------------------------------


class PackedWeights:
    """The checkpoint's image in the weight segments' BOs, packed in a background thread (or read from the blob), and
    the layer norms: what `moss_chain.Sharded` hands the chain's and the block's layer programs (``at``: a layer's
    (BO, byte offset))."""

    SHARDS = SHARDS

    def __init__(self, path: str, image: MI.MossImage | None = None, layers: int = P.LAYERS, *, threads: int = 0,
                 cache_blob: bool | None = None) -> None:
        """``threads``: the packer's (0: one per physical core); ``cache_blob``: the disk cache (None: the
        ``ARTLITE_MOSS_PACK_CACHE`` switch)."""
        import artlite

        self.path = os.path.expanduser(path)
        self.cp = Checkpoint(self.path)
        self.image = image or self.cp.image
        self.layers = layers
        self.sizes = {name: self.image.at(name)[1] for name in SEGMENTS}
        self.per = {name: -(-layers // n) for name, n in SHARDS}
        dev = artlite.Device()
        self.bos = {name: [dev.alloc_user_buffer(self.per[name] * self.sizes[name]) for _ in range(n)]
                    for name, n in SHARDS}
        self.gammas = [MI.layer_norms(self.path, layer) for layer in range(layers)]
        self.threads = threads
        on = settings.MOSS_PACK_CACHE.get() if cache_blob is None else cache_blob
        self.blob = Blob(self.path, self.image, layers) if on else None
        self._patch: np.ndarray | None = None
        self._error: BaseException | None = None
        self._ready = threading.Event()  # (the patch embed and the segments are in their BOs)
        self._patch_ready = threading.Event()
        self._thread = threading.Thread(target=self._run, name="moss-weights", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            parallel_compile.no_device()  # (planning mode: PlanStop, raised by Device())
            if self.blob is not None and self.blob.valid:
                self._read_blob()
                return
            patch = PatchImage(self.cp)
            out = np.zeros(patch.nbytes, np.uint8)
            patch.pack(out)
            self._patch = out
            self._patch_ready.set()
            for name, n in SHARDS:
                for shard in range(n):
                    image = SegmentImage(self.cp, name, shard, n, self.layers)
                    image.pack(self.bos[name][shard].map(), threads=self.threads)
            self._ready.set()
            if self.blob is not None:
                try:
                    self.blob.write(self.bos, self._patch)
                except OSError:  # (a full or read-only cache: the pack stands)
                    pass
        except BaseException as e:  # noqa: BLE001 (raised by wait() and patch())
            self._error = e
        finally:
            self._ready.set()
            self._patch_ready.set()

    def _read_blob(self) -> None:
        """The blob into the BOs (``read_file``: parallel reads, non-temporal stores) and the patch embed's bytes."""
        patch_at = self.blob.patch[0]
        self._patch = np.fromfile(self.blob.file, np.uint8, count=self.blob.patch[1], offset=patch_at)
        self._patch_ready.set()
        for name, n in SHARDS:
            for shard in range(n):
                off, nbytes = self.blob.offsets[(name, shard)]
                bo = self.bos[name][shard]
                bo.read_file(self.blob.file, 0, off, nbytes)
                bo.sync_to_device()
        self._ready.set()

    @property
    def patch(self) -> np.ndarray:
        """The shared patch embed's region bytes (the first thing the packer writes)."""
        self._patch_ready.wait()
        if self._error is not None:
            raise self._error
        assert self._patch is not None
        return self._patch

    def at(self, name: str, layer: int) -> tuple[object, int]:
        """The (BO, byte offset) of a layer's segment: its BO's layer slot."""
        per = self.per[name]
        return self.bos[name][layer // per], (layer % per) * self.sizes[name]

    def wait(self) -> None:
        """Until every layer's image is in its BO (the blob's write may still run)."""
        self._ready.wait()
        if self._error is not None:
            raise self._error

    def join(self) -> None:
        """Until the thread is done (the pack, and the blob's write when it wrote one)."""
        self._thread.join()
        if self._error is not None:
            raise self._error

    @property
    def bytes(self) -> int:
        """The BOs' bytes (5.35 GB for the model's 42 layers)."""
        return sum(self.per[name] * self.sizes[name] * n for name, n in SHARDS)

    def table(self) -> list[tuple[str, int, int, int]]:
        """(segment, BO bytes, layers per BO, the largest layer offset): the block table a paging runtime's context
        switch wants."""
        return [(name, self.per[name] * self.sizes[name], self.per[name], (self.per[name] - 1) * self.sizes[name])
                for name, n in SHARDS for _ in range(n)]
