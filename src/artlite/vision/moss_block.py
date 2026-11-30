"""The DiT block as **one** device program: the seven segments and the chunk attention, and the three host steps the
chain does between them (the video embedder's bias and the two residuals), in one library ELF
(``operators.fused.Library``) and one dispatch.

The chain (`moss_chain.Chain`) runs eight ELFs (`patch_embed`, `norm1`, `qkv`, the chunk attention, `o`, `norm2`,
`gate_up`, `down`) and, between two of them, the host: it reads the previous C back, copies it into the next A, adds
the video embedder's bias, and adds the two residuals (one bf16 rounding each). One dispatch cannot do that, so this
module puts those three host steps on the device as a plain bf16 add (``AddRowsOperator``: ``c = bf16(a + b)``, the
same one rounding ``adaln.bf`` does) and hands every segment the *device address* of the previous one's buffer: the
block's buffers are one set of host BOs, aliased exactly where the chain's copies were byte copies (A of ``qkv`` = C
of ``norm1``, G of the attention's prep = C of ``qkv``, A of ``o`` = the attention's A panels, A of ``gate_up`` = C of
``norm2``, A of ``down`` = C of ``gate_up``).

The library compiles each distinct operator design once (the shared kernels - the five GEMMs' ``gq_mm / gq_dq /
gq_zero``, the two norms' ``pn`` translation unit - are one copy in the ELF, ``kernel_source.translation_unit``), and
the host assembles one program: consecutive items of one design share its configuration, the piece is a single
dispatch.

Buffer map (bytes; the layout the chain's own buffers have, `moss_chain.fused`; T = 512, D = 3072):

| item | operator | arguments |
|---|---|---|
| 0 | patch_embed | X (589 824) -> H1 (3 145 728, rows) |
| 1 | add | H1 + BIAS -> H1b |
| 2 | norm1 | H1b, G1, T1 -> H2 (1 769 472, panels) |
| 3 | qkv | H2 -> Q3 (9 437 184, rows) |
| 4 | attn prep | Q3, CS, NW -> QS, KV |
| 5-7 | attn 0..2 | QS, KV -> A (1 769 472, panels) |
| 8 | o | A, GATE_O -> H3o (3 145 728) |
| 9 | add | H3o + H1b -> H3 |
| 10 | norm2 | H3, G2, T2 -> H4 (1 769 472, panels) |
| 11 | gate_up | H4 -> GU (4 718 592, bfp16 panels) |
| 12 | down | GU, GATE_D -> H5o (3 145 728) |
| 13 | add | H5o + H3 -> H5 |

The weights are one BO (the layer's image, `moss_image`), each GEMM's W argument a slice of it at its region (the same
bytes `moss_chain.load` copied into the per-ELF buffers). The gates and the norms' gamma / shift are the step's side
buffer's rows; the attention's NW / CS / SEG are the chunk's, as ``moss_attn_chunk.ChunkAttention.run`` writes them.

The five GEMMs' token rows are the sequence's padded to whole 256-row chunks (`rows_padded`: 1088 -> 1280, 4160 ->
4352). A GEMM's weight stream is per token chunk (``gemm_q``: ``nrows`` 4 x m 64, the largest m the L1 plan takes),
and the m chooser only takes an m that divides the prompt: at 1088 it falls to m = 16 (64-token chunks, 1088 = 17 x 64),
so the layer's 127 MB of weights is read 17 times (2.23 GB). Whole 256-row chunks read it 5 times (0.65 GB at 1088; 17
instead of 65 at 4160). The pad rows are all-zero A rows: their C lands past the sequence's rows and is dropped, and
the norms, the attention and the adds keep the sequence's T, so the attention's chunk ceiling and the head's rows are
unchanged. The padding costs the GEMMs' MAC work for those rows (192 rows of the 1280 at 1088, +17.6%) and nothing
else; ``pad=False`` is the experiment's baseline (the m the divisibility chooses). The 3072-K GEMMs' A strips stay in
the memtile at m 64 (108 KB); down's 8192-K strip does not (36 KB K-chunk objects, refetched per pass).

The pipeline's walk (`moss_pipeline.ImagePipeline(block="m2")`) keeps the weights out of this module's own BO: every
layer's image lies in the four segments' BOs (`moss_chain.Sharded`) and a layer's program addresses its byte offsets, so
the swap is the next program's items (no host copy); the norms' gammas / shifts and the two gates are rows of a
per-layer side BO written once a sampling step (`set_step`), the prep's per-head gammas per-layer rows of one NW BO
(`_stage_nw`), and the stream stays on the device (the first layer reads ``H1b``, the next ones the previous layer's
``H5``, so a layer's dispatch is the only host work between two layers). The patch embed and its bias are a two-item
dispatch a forward (`embed`); the branch's cos / sin rows and token count (`set_branch`) are the chunk's.
"""

from __future__ import annotations

import time

import numpy as np
from aie.ir import Module
from aie.iron import Kernel, ObjectFifo, Program, Runtime, TaskGroup, Worker
from aie.iron.controlflow import range_
from aie.iron.device import NPU2, Tile
from ml_dtypes import bfloat16

from ..operators import templating
from ..operators.base import ArgSpec, ArtcOperator
from ..operators.design import COLS, linear_tap
from ..operators.fused import Library
from . import adaln
from . import moss_attn_chunk as CA
from . import moss_chain as MC
from . import moss_image as MI
from . import moss_plan as P

TOKENS = MC.TOKENS
D_MODEL = P.D_MODEL
ARRAY = TOKENS * D_MODEL  # (bf16 of a token buffer: H1 / H3 / H5 -> 3 145 728 bytes)
WEIGHT_BOS = ("qkv", "o", "gate_up", "down")  # (the segments whose W the layer BOs hold; the patch embed is one image)
CHUNK = 4 * 64  # (a GEMM's token chunk: nrows 4 x m 64, the largest m the L1 plan takes; the weights stream once
# a chunk, so the chunk is the weight-read granularity: 1088 tokens = 17 chunks of 64 at m 16 (the divisibility the m
# chooser falls to), 5 chunks of 256 when the GEMMs' M is padded to whole chunks)

_ADD = templating.JINJA_ENV.from_string(r"""
extern "C"
void {{ name }}(const bfloat16 *__restrict a, const bfloat16 *__restrict b, bfloat16 *__restrict c)
{
    aie::set_rounding(aie::rounding_mode::conv_even);
    const aie::vector<bfloat16, 32> ones = aie::broadcast<bfloat16, 32>((bfloat16)1.0f);
    for (int i = 0; i < {{ ts }}; i += 32) {
        aie::accum<accfloat, 32> acc(aie::load_v<32>(a + i));
        aie::store_v(c + i, aie::mac(acc, ones, aie::load_v<32>(b + i)).template to_vector<bfloat16>());
    }
}
""")


def vec(n: int, dtype: object) -> type[np.ndarray]:
    """The IRON type of a buffer of ``n`` elements."""
    return np.ndarray[(n,), np.dtype[np.dtype(dtype).type]]


class AddRowsOperator(ArtcOperator):
    """``c = bf16(a + b)`` over two bf16 buffers of ``size`` elements, ``cols`` cores, tiles of ``tile``: the block's
    bias and residual adds (``Chain.biased`` / ``adaln.bf``: the sum in fp32, one bf16 rounding)."""

    def __init__(self, *, size: int = ARRAY, cols: int = COLS, tile: int = 2048):
        self.size, self.cols, self.tile = size, cols, tile
        assert size % (cols * tile) == 0, (size, cols, tile)
        super().__init__()

    @property
    def kernel_name(self) -> str:
        return f"moss_add_bf16_{self.tile}"

    def get_kernel_src(self) -> str:
        return _ADD.render(name=self.kernel_name, ts=self.tile)

    def get_arg_spec(self) -> list[ArgSpec]:
        return [ArgSpec("in", (self.size,), bfloat16), ArgSpec("in", (self.size,), bfloat16),
                ArgSpec("out", (self.size,), bfloat16)]

    def get_mlir_artifact(self) -> Module:
        n, cores, tile = self.size, self.cols, self.tile
        chunk = n // cores
        kinds = (bfloat16, bfloat16, bfloat16)
        fifos = [[ObjectFifo(vec(tile, dt), name=f"{nm}_{c:02d}", depth=2) for c in range(cores)]
                 for nm, dt in zip(("in0", "in1", "out0"), kinds)]
        kern = Kernel(self.kernel_name, "kernel.o", [vec(tile, dt) for dt in kinds])

        def core(*args: object) -> None:
            *handles, k = args
            for _ in range_(chunk // tile):
                k(*[h.acquire(1) for h in handles])
                for h in handles:
                    h.release(1)

        workers = [Worker(core, [*(f[c].cons() for f in fifos[:2]), fifos[2][c].prod(), kern], tile=Tile(c, 2))
                   for c in range(cores)]
        fills = [[f[c].prod() for c in range(cores)] for f in fifos[:2]]
        drains = [[f[c].cons() for c in range(cores)] for f in fifos[2:]]
        taps = [linear_tap(n, c * chunk, chunk) for c in range(cores)]

        def seq(*args: object) -> None:
            bufs = args[:3]
            tg = TaskGroup()
            for c in range(cores):
                for k, hs in enumerate(fills):
                    hs[c].fill(bufs[k], taps[c], group=tg)
            for c in range(cores):
                drains[0][c].drain(bufs[2], taps[c], wait=True, group=tg)
            tg.finish()

        rt = Runtime(seq, [*(vec(n, dt) for dt in kinds), [*fills, *drains]])
        return Program(NPU2(), rt, workers=workers).resolve_program()


def rows_padded(tokens: int) -> int:
    """The GEMMs' token rows: ``tokens`` padded to whole ``CHUNK``-row chunks (the weight groups). The GEMMs' M is
    the only thing that grows: a padded row is an all-zero A row of its own (the padding rows' C is dropped), and the
    block's other operators keep ``tokens`` (the attention's chunk ceiling, the head's rows)."""
    return -(-tokens // CHUNK) * CHUNK


def operators(tokens: int = TOKENS, rows: int = 0) -> tuple[dict[str, list], CA.ChunkAttention]:
    """The block's operator objects, one entry each: the five GEMMs and the two norms (`moss_chain.operators`), the
    chunk attention's prep and its three heads' attentions (`moss_attn_chunk`), and the add (one object: three
    items, one design). ``rows``: the GEMMs' M (`rows_padded`; default ``tokens``: one chunk-exact sequence)."""
    ops = MC.operators(tokens)
    rows = rows or tokens
    if rows != tokens:
        ops.update(MC.gemms(rows))  # (the GEMMs' M: whole chunks; the norms' T stays the sequence's)
    attn = CA.ChunkAttention(tokens)
    return {
        "patch_embed": [ops["patch_embed"]],
        "add": [AddRowsOperator(size=tokens * D_MODEL)],
        "norm1": [ops["norm1"]],
        "qkv": [ops["qkv"]],
        "attention": [attn.prep, *attn.attns],
        "o": [ops["o"]],
        "norm2": [ops["norm2"]],
        "gate_up": [ops["gate_up"]],
        "down": [ops["down"]],
    }, attn


class Block:
    """The block in one library ELF: the operators, the host BOs (the token buffers, the attention's QS / KV / CS / NW /
    SEG, the two gates), the whole block's program (``run``) and, with the weights preloaded (``preload_sharded``), a
    layer's program (``run_layer``: every layer's byte offsets, the side rows and the stream's device buffer)."""

    NAME = "moss_block_paged"

    def __init__(self, tokens: int = TOKENS, *, model: dict | None = None,
                 image: tuple[MI.MossImage, bytes] | None = None, seed: int = 11, build: bool = True,
                 pad: bool = True) -> None:
        """``model``: the weights dict of `moss_chain` (default: the synthetic seed-11 model); ``image``: the (image,
        bytes) pair (default: the synthetic model's pack). ``pad``: the GEMMs' M is `rows_padded(tokens)` (whole
        token chunks: the weight reads once a chunk; default) or ``tokens`` (the divisibility-chosen m, the
        experiment's baseline: same arithmetic, 17 chunks at 1088 instead of 5)."""
        self.tokens = tokens
        self.pad = pad
        self.rows = rows_padded(tokens) if pad else tokens
        self.array = tokens * D_MODEL  # (bf16 elements of a token buffer: H1b / H3 / H5 ...)
        self.model = MC.weights(seed) if model is None else model
        self.img, self.blob = MC.pack(self.model["w"]) if image is None else image
        self.group, self.attn = operators(tokens, self.rows)
        self.ops = [op for group in self.group.values() for op in group]
        self.lib = Library(self.NAME, self.ops)
        self.b: dict[str, object] = {}
        self.items_: list | None = None
        self.ms: list[float] = []
        self.pre = None  # (the 42 layers' weights in the segment BOs, `preload_sharded`)
        self.layers = 0
        self.layer_items: list[list] = []  # (a layer's program: the items of its weights' addresses)
        self.refs: list = []  # (the data BOs the layer programs address)
        self.wbase: dict[tuple[str, int], str] = {}  # (segment, BO index) -> the item's buffer name
        self.embed_items: list | None = None
        if build:
            self.lib.compile()
            self.lib.load()
            self.bind()

    @classmethod
    def from_checkpoint(cls, path: str, layer: int = 0, timestep: float = 0.5, tokens: int = TOKENS) -> Block:
        """The block on the checkpoint's real layer weights (``moss_chain.real_weights`` / ``moss_image.from_file``)."""
        return cls(tokens, model=MC.real_weights(path, layer, timestep), image=MI.from_file(path, layer))

    # ---- the host BOs

    def _buf(self, name: str, nbytes: int) -> object:
        import artlite

        b = self.b[name] = artlite.empty((max(nbytes // 2, 1),), dtype=bfloat16, device=self.lib.device)
        return b

    def _write(self, name: str, data: np.ndarray, *, raw: bool = False) -> None:
        """Write a buffer into its host BO and push it to the device. ``raw``: the argument is the buffer's own bytes
        (the attention's NW / CS fp32 words, SEG's int16 words); else the values are rounded to bf16 first (the norms'
        gamma / shift, the bias, the gates: the chain writes them the same way)."""
        if data is None:
            raise ValueError(f"{self.name}: {name}: no data")
        a = np.ascontiguousarray(data)
        if not raw and a.dtype not in (np.uint8, bfloat16):
            a = a.astype(bfloat16)
        a = a.view(np.uint8)
        self.b[name]._raw.map()[:a.size] = a.reshape(-1)
        self.b[name]._raw.sync_to_device()

    def _read(self, name: str) -> np.ndarray:
        b = self.b[name]
        b._raw.sync_from_device()
        return b._raw.map().view(bfloat16)[:b.numel()].copy()

    def _zero_pad(self, name: str) -> None:
        """Zero a padded buffer's tail (the rows past the sequence): a padded A row all zeros, the pads' C dropped."""
        b, used = self.b[name], self.used[name]
        if used < b.numel():
            b._raw.map().view(np.uint8)[used * 2:] = 0
            b._raw.sync_to_device()

    def bind(self) -> None:
        """Allocate the BOs and write the step's static contents: the layer's image, the two gates, the two norms'
        gamma / shift, the attention's NW / CS / SEG, the video embedder's bias (broadcast per token) and the
        model's latents — the same contents `moss_chain.Chain` puts into its per-ELF buffers."""
        prep = self.group["attention"][0]
        pe, qkv, o, gu, dn = (self.group[n][0] for n in ("patch_embed", "qkv", "o", "gate_up", "down"))
        # (the five GEMMs' A / C buffers hold the GEMMs' M (`self.rows`: whole chunks); every other operator's
        # buffers the sequence's `self.tokens` rows. A GEMM's C pad rows and its A pad rows are never read by
        # anything but the padded rows' own arithmetic: they are dropped, the A pads zeroed once (`_zero_pad`).)
        self._buf("X", pe.get_arg_spec()[0].nbytes)
        self._buf("IMG", len(self.blob))
        for name in ("H1b", "BIAS", "H3", "H5"):
            self._buf(name, self.array * 2)
        self._buf("H1", pe.get_arg_spec()[2].nbytes)
        self._buf("H2", qkv.get_arg_spec()[0].nbytes)
        self._buf("Q3", qkv.get_arg_spec()[2].nbytes)
        self._buf("QS", prep.get_arg_spec()[2].nbytes)
        self._buf("KV", prep.get_arg_spec()[3].nbytes)
        self._buf("NW", prep.get_arg_spec()[4].nbytes)
        self._buf("CS", prep.get_arg_spec()[1].nbytes)
        self.seg = self.group["attention"][1].set_seg((self.tokens,))
        self._buf("SEG", self.seg.size)
        self._buf("A", o.get_arg_spec()[0].nbytes)
        self._buf("GATE_O", o.get_arg_spec()[3].nbytes)
        self._buf("GATE_D", dn.get_arg_spec()[3].nbytes)
        for name in ("G1", "T1", "G2", "T2"):
            self._buf(name, self.group["norm1"][0].get_arg_spec()[1].nbytes)
        self._buf("H4", gu.get_arg_spec()[0].nbytes)
        self._buf("GU", gu.get_arg_spec()[2].nbytes)
        self._buf("H3o", o.get_arg_spec()[2].nbytes)
        self._buf("H5o", dn.get_arg_spec()[2].nbytes)
        # (the sequence's own argument sizes: the GEMMs' buffers hold the padded rows, every other operator the
        # sequence's; a buffer's used values are the sequence-sized operator's, the rest is pad)
        seq = MC.operators(self.tokens)
        spec = {"X": ("patch_embed", 0), "H1": ("patch_embed", 2), "H2": ("qkv", 0), "Q3": ("qkv", 2),
                "A": ("o", 0), "H3o": ("o", 2), "H4": ("gate_up", 0), "GU": ("gate_up", 2), "H5o": ("down", 2)}
        self.used = {name: (seq[n].get_arg_spec()[i].nbytes // 2 if name in spec else b.numel())
                     for name, b in self.b.items() for n, i in [spec.get(name, (None, 0))]}
        for name in ("X", "H1", "H2", "A", "H4"):
            self._zero_pad(name)
        self.side = MC.side_buffer(self.model["mod"], self.model["w"]["n1"], self.model["w"]["n2"])
        for name in ("G1", "G2"):
            row = {"G1": 0, "G2": 3}[name]
            self._write(name, self.side[row + 1, :D_MODEL])
            self._write("T" + name[1:], self.side[row, :D_MODEL])
        self._write("GATE_O", MC.gate_arg(o, self.side[2, :D_MODEL]))
        self._write("GATE_D", MC.gate_arg(dn, self.side[5, :D_MODEL]))
        self._write("IMG", np.frombuffer(self.blob, np.uint8))
        bias = self.model.get("bias")
        self._write("BIAS", np.zeros(self.array) if bias is None else
                    np.tile(np.asarray(bias, np.float32), (self.tokens, 1)))
        self._head_norms()
        self.angles = adaln.rope_angles(2, 240, 32)  # (the joint sequence's phases: 512 tokens)
        self._write("CS", CA.cs_rows(np.asarray(self.angles, np.float32)), raw=True)
        self._write("SEG", self.seg, raw=True)
        self.x = MC.x_panels(self.model["x128"]) if "x128" in self.model else self.latents(self.tokens)
        self.items_ = None

    @staticmethod
    def latents(tokens: int = TOKENS, seed: int = 11) -> np.ndarray:
        """The block's default latents (the chain's own: rng seed 11, (T, 128)) as patch-embed panels."""
        x = np.random.default_rng(seed).normal(0, 1, (tokens, P.PATCH_EMBED.K)).astype(np.float32)
        return MC.x_panels(x)

    def _head_norms(self) -> None:
        """The prep's NW object (the two per-head gammas) from the model's q / k gammas (`moss_attn.norm_pair`)."""
        prep = self.group["attention"][0]
        w = self.model["w"]
        pair = np.asarray(w["qkn"], np.float32) if "knn" not in w else np.stack(
            [np.asarray(w["qkn"], np.float32), np.asarray(w["knn"], np.float32)])
        qg, kg = CA.norm_pair(pair)
        self.nw = np.zeros(prep.nw_bytes(CA.HD) // 4, np.float32)
        self.nw[:CA.HD] = qg.reshape(-1)
        self.nw[CA.HD:2 * CA.HD] = kg.reshape(-1)
        self._write("NW", self.nw, raw=True)

    # ---- one dispatch

    def runlist(self) -> list:
        """The program's items' operators and buffer names (``Library.items`` resolves them to device addresses)."""
        pe, qkv, o, gu, dn = (self.img.at(n) for n in ("patch_embed", "qkv", "o", "gate_up", "down"))
        prep, *attns = self.group["attention"]
        add = self.group["add"][0]
        sl = lambda x: f"IMG[{x[0]}:{x[0] + x[1]}]"
        return [(self.group["patch_embed"][0], "X", sl(pe), "H1"),
                (add, "H1", "BIAS", "H1b"),
                (self.group["norm1"][0], "H1b", "G1", "T1", "H2"),
                (self.group["qkv"][0], "H2", sl(qkv), "Q3"),
                (prep, "Q3", "CS", "QS", "KV", "NW"),
                *[(a, "QS", "KV", "A", "SEG") for a in attns],
                (self.group["o"][0], "A", sl(o), "H3o", "GATE_O"),
                (add, "H3o", "H1b", "H3"),
                (self.group["norm2"][0], "H3", "G2", "T2", "H4"),
                (self.group["gate_up"][0], "H4", sl(gu), "GU"),
                (self.group["down"][0], "GU", sl(dn), "H5o", "GATE_D"),
                (add, "H5o", "H3", "H5")]

    OUTPUTS = ("H1", "H1b", "H2", "Q3", "A", "H3o", "H3", "H4", "GU", "H5o", "H5")

    def run(self, x: np.ndarray | None = None, *, timing: int = 0) -> dict:
        """One dispatch of the whole block: ``x`` the patch embed's A panels (default the model's latents). Returns
        the device's buffers (``H1`` .. ``H5``) and, with ``timing``, the dispatch's ms (median after a warm-up)."""
        x = (self.x if self.x is not None else self.latents(self.tokens)) if x is None else x
        if self.items_ is None:
            self.items_ = self.lib.items(self.runlist(), self.b)
        prep, attn0 = self.group["attention"][0], self.group["attention"][1]
        self.lib.set_params(prep.params(0) | attn0.set_params((self.tokens,)))
        self._write("X", x)
        raw = [b._raw for b in self.b.values()]
        self.ms = []
        for k in range(1 + timing):
            t0 = time.perf_counter()
            self.lib.run(self.items_, bufs=raw)
            if k:
                self.ms.append(time.perf_counter() - t0)
        out = {name: self._read(name)[:self.used[name]] for name in self.OUTPUTS}
        if timing:
            out["ms"] = float(np.median(self.ms) * 1e3)
        return out

    # ---- the 42-block walk

    def set_layer(self, layer: int, path: str) -> None:
        """Swap a layer's four projections' image bytes and its two norms' gammas / the two gates (the patch embed is
        the model's shared video embedder: it stays)."""
        img, blob = MI.from_file(path, layer)
        for name in ("qkv", "o", "gate_up", "down"):
            dst, size = self.img.at(name)
            self.b["IMG"]._raw.map()[dst:dst + size] = np.frombuffer(blob, np.uint8, size, img.at(name)[0])
        self.b["IMG"]._raw.sync_to_device()
        st = MC.layer_norms(path, layer)
        prefix = f"layers.{layer}."
        self.model["w"]["n1"], self.model["w"]["n2"] = st[prefix + "norm1.weight"], st[prefix + "norm2.weight"]
        self.model["w"]["qkn"], self.model["w"]["knn"] = st[prefix + "q_norm.weight"], st[prefix + "k_norm.weight"]
        self.side = MC.side_buffer(self.model["mod"], self.model["w"]["n1"], self.model["w"]["n2"])
        for name in ("G1", "G2"):
            row = {"G1": 0, "G2": 3}[name]
            self._write(name, self.side[row + 1, :D_MODEL])
            self._write("T" + name[1:], self.side[row, :D_MODEL])
        o, dn = self.group["o"][0], self.group["down"][0]
        self._write("GATE_O", MC.gate_arg(o, self.side[2, :D_MODEL]))
        self._write("GATE_D", MC.gate_arg(dn, self.side[5, :D_MODEL]))
        self._head_norms()

    # ---- the pipeline's walk: every layer preloaded, one dispatch a layer, no host traffic between layers

    def preload_sharded(self, path: str, layers: int = P.LAYERS) -> MC.Sharded:
        """Every layer's image into the four weight segments' BOs (`moss_chain.Sharded`; the patch embed is the model's
        one shared image, in ``IMG``) and the layer programs on them (`use_sharded`)."""
        return self.use_sharded(MC.Sharded(path, self.img, layers))

    def use_sharded(self, pre: MC.Sharded) -> MC.Sharded:
        """The layer programs on a `moss_chain.Sharded` (every layer's per-head gammas into the layers' rows of the NW
        object too): one copy of the weights when the chain's own BOs are beside this block's."""
        self.pre = pre
        self.layers = pre.layers
        self.wbase = {(name, i): f"W{name.upper()}{i}" for name, n in MC.Sharded.SHARDS for i in range(n)}
        self.arow = self.group["norm1"][0].get_arg_spec()[1].nbytes  # (a gamma / shift row's bf16 bytes)
        self.gate = self.group["o"][0].get_arg_spec()[3].nbytes  # (a gated GEMM's gate argument)
        self.sidestep = 4 * self.arow + 2 * self.gate  # (a layer's shift1, gamma1, shift2, gamma2, gate_o, gate_d)
        self.nwstep = self.group["attention"][0].get_arg_spec()[4].nbytes  # (a layer's NW object)
        self._buf("SIDE", self.layers * self.sidestep)
        self._buf("NWL", self.layers * self.nwstep)
        self._stage_nw()
        self._bind_layers()
        self.set_step(self.model["mod"])
        return self.pre

    def _stage_nw(self) -> None:
        """Every layer's NW object (the prep's [q | k] per-head gammas) at its row: the bytes `Chain._head_norms`
        writes per layer."""
        out = np.zeros((self.layers, self.nwstep), np.uint8)
        for layer in range(self.layers):
            st, prefix = self.pre.gammas[layer], f"layers.{layer}."
            qg, kg = CA.norm_pair(np.stack([np.asarray(st[prefix + "q_norm.weight"], np.float32),
                                            np.asarray(st[prefix + "k_norm.weight"], np.float32)]))
            nw = np.zeros(self.nwstep // 4, np.float32)
            nw[:CA.HD] = qg.reshape(-1)
            nw[CA.HD:2 * CA.HD] = kg.reshape(-1)
            out[layer] = nw.view(np.uint8)
        self.b["NWL"]._raw.map()[:out.size] = out.reshape(-1)
        self.b["NWL"]._raw.sync_to_device()

    def _bind_layers(self) -> None:
        """A layer's items (the addresses of its weights and its side / NW rows) and the BO list its dispatch pins."""
        buffers: dict[str, object] = {base: self.pre.bos[name][i] for (name, i), base in self.wbase.items()}
        buffers |= dict(self.b.items())
        self.layer_items = [self.lib.items(self._layer_runlist(layer), buffers) for layer in range(self.layers)]
        self.refs = [b._raw for b in self.b.values()] + [bo for name, _ in MC.Sharded.SHARDS for bo in self.pre.bos[name]]

    def _layer_runlist(self, layer: int) -> list:
        """A layer's twelve items: its weights at the layer's byte offsets, the norms' gamma / shift and the gates at
        its side rows, its NW object, and the stream (``H1b`` the first layer's, else the previous layer's ``H5``)."""
        stream = "H1b" if layer == 0 else "H5"
        s0, n0 = layer * self.sidestep, layer * self.nwstep
        t1, g1 = s0, s0 + self.arow  # (`Chain._side`: rows 0 / 1 are the shift and gamma)
        t2, g2 = s0 + 2 * self.arow, s0 + 3 * self.arow
        go, gd = s0 + 4 * self.arow, s0 + 4 * self.arow + self.gate

        def span(start: int, size: int) -> str:
            return f"SIDE[{start}:{start + size}]"

        w = {}
        for name in WEIGHT_BOS:
            _, off = self.pre.at(name, layer)
            w[name] = f"{self.wbase[name, layer // self.pre.per[name]]}[{off}:{off + self.pre.sizes[name]}]"
        prep, *attns = self.group["attention"]
        add = self.group["add"][0]
        return [(self.group["norm1"][0], stream, span(g1, self.arow), span(t1, self.arow), "H2"),
                (self.group["qkv"][0], "H2", w["qkv"], "Q3"),
                (prep, "Q3", "CS", "QS", "KV", f"NWL[{n0}:{n0 + self.nwstep}]"),
                *[(a, "QS", "KV", "A", "SEG") for a in attns],
                (self.group["o"][0], "A", w["o"], "H3o", span(go, self.gate)),
                (add, "H3o", stream, "H3"),
                (self.group["norm2"][0], "H3", span(g2, self.arow), span(t2, self.arow), "H4"),
                (self.group["gate_up"][0], "H4", w["gate_up"], "GU"),
                (self.group["down"][0], "GU", w["down"], "H5o", span(gd, self.gate)),
                (add, "H5o", "H3", "H5")]

    def set_step(self, mod: np.ndarray) -> None:
        """A sampling step's modulation for every layer: the norms' folds and the gates (`Chain.set_step`'s per-layer
        writes into the layers' side rows, one BO sync)."""
        self.model["mod"] = np.asarray(mod, np.float32).reshape(P.MOD_SLOTS, P.D_MODEL)
        o, dn = self.group["o"][0], self.group["down"][0]
        if self.pre is None:  # (one layer's own buffers: the probe's block)
            self.side = MC.side_buffer(self.model["mod"], self.model["w"]["n1"], self.model["w"]["n2"])
            for name in ("G1", "G2"):
                row = {"G1": 0, "G2": 3}[name]
                self._write(name, self.side[row + 1, :D_MODEL])
                self._write("T" + name[1:], self.side[row, :D_MODEL])
            self._write("GATE_O", MC.gate_arg(o, self.side[2, :D_MODEL]))
            self._write("GATE_D", MC.gate_arg(dn, self.side[5, :D_MODEL]))
            return
        sides = np.zeros(self.layers * self.sidestep, np.uint8)
        for layer in range(self.layers):
            st, prefix = self.pre.gammas[layer], f"layers.{layer}."
            side = MC.side_buffer(self.model["mod"], st[prefix + "norm1.weight"], st[prefix + "norm2.weight"])
            base = layer * self.sidestep
            for k, row in enumerate((0, 1, 3, 4)):
                sides[base + k * self.arow:base + (k + 1) * self.arow] = side[row, :D_MODEL].view(np.uint8)
            sides[base + 4 * self.arow:base + 4 * self.arow + self.gate] = MC.gate_arg(o, side[2, :D_MODEL]).view(np.uint8)
            sides[base + 4 * self.arow + self.gate:base + self.sidestep] = MC.gate_arg(dn, side[5, :D_MODEL]).view(np.uint8)
        self.b["SIDE"]._raw.map()[:sides.size] = sides
        self.b["SIDE"]._raw.sync_to_device()

    def set_branch(self, valid: int, angles: np.ndarray) -> None:
        """A branch's chunk: its cos / sin rows (CS) and token count (`SEG`, the attention's parameters) - the writes
        `moss_attn_chunk.ChunkAttention.run` makes per call."""
        prep, attn0 = self.group["attention"][0], self.group["attention"][1]
        self._write("CS", CA.cs_rows(np.asarray(angles, np.float32)), raw=True)
        self._write("SEG", attn0.set_seg((int(valid),)), raw=True)
        self.lib.set_params(prep.params(0) | attn0.set_params((int(valid),)))

    def embed(self, x: np.ndarray | None = None) -> np.ndarray:
        """The joint stream's video rows: the patch embed and the video embedder's bias as one dispatch of two items,
        the (tokens, D_MODEL) bf16 rows (the chain's ``embed``)."""
        x = (self.x if self.x is not None else self.latents(self.tokens)) if x is None else x
        if self.embed_items is None:
            self._embed_list = self.runlist()[:2]
            self.embed_items = self.lib.items(self._embed_list, self.b)
        self._write("X", x)
        self.lib.run(self.embed_items, bufs=[b._raw for b in self.b.values()])
        return self._read("H1b").reshape(self.tokens, D_MODEL)

    def write_stream(self, rows: np.ndarray) -> None:
        """The joint sequence into ``H1b`` (the first layer's input): the video rows' patch-embed C and the text's."""
        self._write("H1b", np.asarray(rows, np.float32).reshape(self.tokens, D_MODEL))

    def run_layer(self, layer: int, *, timing: bool = False) -> None:
        """One layer's dispatch (its weights' addresses, nothing written by the host before it): the dispatch's ms."""
        t0 = time.perf_counter()
        self.lib.run(self.layer_items[layer], bufs=self.refs)
        if timing:
            self.ms.append(time.perf_counter() - t0)

    def read_h5(self) -> np.ndarray:
        """The last layer's ``H5`` (the stream the head reads), bf16 rows."""
        return self._read("H5")
