# MoE expert I/O on the NPU

The MoE models (Qwen4-35B-A3B, Qwen3.6-35B-A3B, Qwen3.6-35B-A3B/Occamy and the other `artlite.moe` models)
keep a pool of C experts per layer in the image; experts that are not resident are packed from the model file (or
from an offline-packed **sidecar**) between a decode step's layers. This page describes the pool's I/O path, its
lookahead prefetch and LES (lookahead expert scheduling), the native batch reads, and where the ideas came from.
The command-line flags are in [artlite-cli](cli.md#text); the settings are in
[Development](development.md#environment-variables).

## Expert pool and sidecar

`--moe-slots N` (or `--moe-slot-plan FILE`) allocates C slots per MoE layer. The image holds C of the layer's
experts; a routed expert with no slot is packed into the least recently used slot while the NPU runs the step's
parts. `--moe-prefetch K` adds K extra slots per layer for predicted experts (see below); they never evict demand
experts. `--moe-prewarm FILE` fills the slots with a JSON `{layer: [expert ids]}` hot list at load, and
`--moe-slot-plan`/`models.moe_order` derive per-layer slot counts and hot sets from a route trace
(`--moe-route-trace FILE` appends every cut's `{layer, experts}` as JSONL).

The **sidecar** (`--moe-sidecar MANIFEST`) is an optional offline-packed binary that holds slot runs for the experts
the image's slots can hold (or a selected set; `models.moe_sidecar build --coverage all` bakes every expert). Every
entry is 4096-byte aligned, has its layer's `run_bytes` and a CRC32; the manifest records the slot layout, the
model files (name, size, mtime, inode, split count), `pack_digest`, and each entry's `{layer, expert, offset,
nbytes, crc32}`. The manifest is checked against the image and the GGUF at load; an entry outside the file, a short
read or a CRC mismatch is an error (the slot is left alone). `pack_digest` hashes the tile bytes, slab layout and
the format packers, so a sidecar built by another image/packer is refused rather than silently misread.

Read paths, in order of preference:

- **native batch direct-to-slot** (`ARTLITE_MOE_NATIVE_BATCH`, default on): one `_native.FileReads.read_batch` call
  reads each entry with O_DIRECT directly into its aligned slot BO, checks each entry's CRC once, then one
  `sfence`; no staging buffer or per-entry Python syscall. `--moe-sidecar-nocrc` skips the CRC for an offline-verified
  sidecar (`models.moe_sidecar verify --full`).
- **O_DIRECT direct-to-slot** / staging: if the batch path is off or unavailable, `SidecarReader.read_into_direct`
  and `read_into` use an aligned O_DIRECT descriptor, with a staging buffer and copy where the slot is not aligned
  or the runtime cannot read directly. O_DIRECT is probed at first open/read; a filesystem that refuses it latches
  the buffered path (counted in `stats`).
- **buffered `pread`** (`--moe-sidecar-drop`: `POSIX_FADV_DONTNEED` after each buffered entry): fallback when
  O_DIRECT is refused, or when the sidecar is not used. Adjacent entries can be merged into one `preadv`
  (`MERGE_MAX_EXPERTS`, default 4) when the path is not direct-to-slot.
- Experts the sidecar does not hold fall back to packing from the GGUF mapping; `--moe-willneed` hints the
  predicted experts' rows into the file cache before packing.

`--moe-direct` asks for O_DIRECT; the sidecar's file pages are not mapped. The pool's stats report sidecar entries,
bytes, MB/s, direct/buffered reads, fallback packs, CRCs checked and O_DIRECT fallbacks.

Bake and inspect a sidecar:

```bash
python -m models.moe_sidecar build -m Qwen4-...-00001-of-00002.gguf --slots 128 \
    --out sidecar.bin --manifest sidecar.json --experts-file prewarm.json [--threads 8]
python -m models.moe_sidecar inspect --manifest sidecar.json
python -m models.moe_sidecar verify --manifest sidecar.json [--full | --spot N | --experts L:e,...]
```

Qwen4-35B-A3B UD-IQ4_XS has 40 layers × 256 experts; an entry is 1,781,760 bytes, so a full-coverage sidecar is
about 18 GB (128 slots per layer: about 9.1 GB). Use `--moe-sidecar-nocrc` only after an offline verify.

## Lookahead expert prefetch

`--moe-prefetch K` reserves K extra slots per layer and predicts the next MoE layer's top-K experts from the current
layer's router input x and the next layer's router weights (`x @ W_next.T`, K experts with the strongest votes/best
logits across the step's slots). The prediction and packing run while the NPU executes the current layer, so a
later demand that finds a predicted expert resident does not pack it again (stats: `prefetched`, `prefetch_reuse`,
`prefetch_hits`). `--moe-willneed` adds an `MADV_WILLNEED` hint for the predicted rows.

The implementation follows the lookahead ideas of MobiInfer:

- **L0 token-ID LUT**: a direct-mapped 4096-entry table maps the L0 token's id to its top-8 experts (using the L0
  router logits, not the union of slots) to predict L0's hot set across steps;
- **logit-residual momentum**: `z_adj = z_pred + 0.5 * (z_true(t-1) - z_pred(t-1))`, where `z_true` is the current
  layer's router logits computed from its MoE input; the 0.5 factor lies between MobiInfer's GDN (0.5) and
  full-attention (0.75) settings;
- **adaptive gate**: the prefetch pauses when the demand hit rate's EMA is high (≥ 0.90) and resumes below 0.80;
- **demand-priority**: a prefetch job waits while a demand pack is active;
- **prefetch-only slots** never evict a demand expert.

Our additions on the host side (not in MobiInfer):

- prediction runs on its own thread (`moe-prefetch-pred`) and is scheduled after the routing cut but **before** the
  demand's miss pack, so its matmul/prediction overlaps that pack;
- `Cuts.warm_router()` dequantises the router weights at load, taking the first-step 36–88 ms router dequant off the
  decode's first cut;
- `ARTLITE_MOE_PREFETCH_DECOUPLE=1` makes the prefetch best-effort: a job that has not started packing at the
  layer's cut is cancelled and demand serves the layer (only a hint is lost). Default off;
- `pool.stats()` reports the cut wait split (prediction vs prefetch job), prediction worker/queue/xread seconds and
  the demand-wait seconds.

## LES: two-pass expert decode

`--moe-les` (with an expert pool, an 8-slot design) splits a MoE layer's decode into two passes. The **resident
pass** runs on the NPU over the experts already in slots while the **missing pass** (the experts packed from the
sidecar/GGUF) is prepared and packed; the missing pass is then dispatched after the resident pass. The native split
is `moe_pool_cut_les`; with the sidecar the missing pack runs on its own `les-pack` thread, submitted at the routing
cut and waited at the pack cut. On the GGUF-mapping path the pack is synchronous. The outputs are the same as the
single-pass decode (the resident and missing passes are summed in the same order; outputs were bit-identical in
tests), and `--moe-les` is off by default.

LES needs the MoE design's 8-slot layout; it is an opt-in experiment for the miss-heavy regimes (and can be slower
when the slots already hold most of the step's experts). `ARTLITE_LES_TRACE=FILE` writes a JSONL phase trace
(routing, pack_submit/done/wait, dispatch, final wait); `ARTLITE_LES_SERIAL=1` makes the parts wait one by one for
diagnosis (not for timing).

## Native batch reads and settings

`csrc/artlite/file_reads.{h,cpp}` provides `_native.FileReads`: direct reads into caller-provided numpy buffers, in
parallel, with an optional `read_sync` path (no worker wake-up) for small batches. `FileReads.read_batch` is the
sidecar's one-call direct-to-slot path (`ARTLITE_MOE_NATIVE_BATCH=0` restores the Python per-entry direct pool).
On Qwen4-35B-A3B's sidecar the sync path was 50–70% slower on decode packs (the worker threads overlap an expert's
1 MB pieces), so `ARTLITE_MOE_NATIVE_SYNC_MB` defaults to 0 (off) and is kept for experiments.

See [Development: environment variables](development.md#environment-variables) for the full list:
`ARTLITE_MOE_NATIVE_BATCH`, `ARTLITE_MOE_NATIVE_SYNC_MB`, `ARTLITE_MOE_PREFETCH_DECOUPLE`, `ARTLITE_LES_TRACE`,
`ARTLITE_LES_SERIAL`.

## Measurements (branch `feat/moe-pool-prefetch`, 2026-12)

On Strix Halo, Qwen4-35B-A3B UD-IQ4_XS, MTP drafter, `--moe-slots 80 --moe-prefetch 8 --moe-prewarm` with the
full-coverage 18 GB sidecar, `--moe-direct --moe-sidecar-nocrc`, `-n 16` greedy:

- 32K prompt: about **18.5–18.7 tokens/s** (7 dispatches of ~112–113 ms; ~86% decode hit rate, ~558 packed experts
  per run), with async lookahead prediction and `warm_router` enabled;
- short "Explain what a hash table is." prompt: about **25–28 tokens/s** in the same configuration (noisy; the
  short-context baseline depends on the load/step acceptance).

These are measurements of this branch, not a controlled comparison against another runtime; the same CLI/config
must be used when comparing. `--moe-prefetch` K was also swept (0/4/8/16): on 32K C80 the K8 run showed a wider
variance (15.05–18.64 t/s) than K0 (17.93/17.98) and K4 (17.54), so K is a tuning knob, not a guaranteed win.
LES was measured to help most in the high-miss regime (+10–20% with a cold pool, +3–5% at low miss); after the
async-prefetch changes, C80 K8 LES and base are within run-to-run noise at 32K.

## Attribution

The lookahead prefetch, L0 token-ID LUT, logit-residual momentum, read-merging and prewarm/demand priority ideas
are adapted from **MobiInfer** (`ipads-sai/mobiinfer-android`, commit `e57f43b5`, 2026-12-18; paper
"[MobiInfer: Accelerating On-Device GUI Agents with Workload-Aware Inference](https://arxiv.org/abs/2611.08496)",
arXiv:2611.08496, 2026). MobiInfer is Apache-2.0 with additional commercial terms, while artlite is
LGPL-2.1-or-later; only mechanisms were reimplemented here, no MobiInfer code was copied. The sidecar format,
direct-to-slot native batch, the LES two-pass schedule, the async prediction/warm-router path and the cut-wait
instrumentation are artlite-specific work.
