"""The DiT block's 3 code pages, from the real kernels: the page split, its bytes and the packet tax.

Offline only (no device, no compile): it reads the *library* build's ``kernel.o`` (the one design that carries all
seven segments' and the attention's kernels: ``vision.moss_block``), sorts the sections into the ABI's three pages
(`2026-11-28-paging-dit-callgraph-abi.md` §4.2, Plan A: the shared gq core resident), and prints each page's code
bytes, its packet stream (``operators.paging.Pager.slots`` at the page's own code: the ring right-sized, no filler)
and the tax per layer and per 42-block forward (the measured model ``t = 25 + 0.4585 cycles/B`` of
`2026-11-28-paging-packet-overhead.md`).

    ~/Github/artlite/.venv/bin/python /tmp/dit-run.py scripts/paging_dit_pages.py [--resident 2872]

The stub bytes (an op whose GEMM core is resident: its entry only fills the ctx and calls the core) are the ABI note's
256 B estimate, printed separately so the page sums can be read both ways.
"""

from __future__ import annotations

import argparse
import glob
import os
import subprocess

import numpy as np

from artlite.operators import paging

PLAN = 0.4585  # cycles/B (single large page, `paging-packet-overhead` §5.4)
T0 = 25  # cycles
CLOCK = 1.8e9  # (cycles/s: the same note's forward extrapolation)
LAYERS = 42
STUB = 256  # (the ABI's per-entry stub budget: `moss_chain`'s qkv / o / gu / dn entry when the gq core is resident)
RESIDENT = 2872  # (M0 dispatcher + ABI stub + the gq core: 1520 B of gq_mm / gq_dq / gq_zero + 1 352 B)


def library_object() -> tuple[str, str]:
    """The newest ``moss_block_paged`` build's (work_dir, kernel.o)."""
    pats = [os.path.expanduser("~/.cache/artlite/*/fused_*/moss_block_paged.elf"),
            os.path.expanduser("~/.cache/artlite/fused_*/moss_block_paged.elf")]
    hits = [p for p in glob.glob(pats[0]) + glob.glob(pats[1])]
    if not hits:
        raise SystemExit("no moss_block_paged build: run `scripts/probe_moss_block.py --dry` first")
    newest = max(hits, key=os.path.getmtime)
    d = os.path.dirname(newest)
    return d, os.path.join(d, "kernel.o")


def symbols(obj: str) -> dict[str, tuple[int, str]]:
    """name -> (bytes, 'T' entry | 't' local helper), from the object's ``llvm-nm -S``."""
    from artlite.operators import toolchain

    out = subprocess.run([toolchain.peano_tool("llvm-nm"), "-S", "--defined-only", obj], check=True,
                         capture_output=True, text=True).stdout
    syms = {}
    for line in out.splitlines():
        f = line.split()
        if len(f) != 4 or f[2] not in ("T", "t") or f[1] == "00000000":
            continue
        name = f[3]
        # (the entries are C names (gq_mm_...), the helpers this translation unit's C++ statics:
        # _ZN12_GLOBAL__N_115pap_qh_86d2e88aE...)
        base = next((b for b in ("gq_", "pn_", "pap_", "paa_", "moss_add") if name.startswith(b)), None)
        if base is None and any(b in name for b in ("pap_", "paa_", "pn_", "gq_")):
            base = "local"
        if base is None:
            continue
        syms[name] = (int(f[1], 16), f[2], base)
    return syms


def groups(syms: dict[str, tuple[int, str, str]]) -> dict[str, int]:
    """The code blocks the pages are cut from (the ABI's §3 table); the helpers a page needs travel with it."""
    def total(prefixes: tuple[str, ...]) -> int:
        return sum(n for name, (n, _, base) in syms.items()
                   if name.startswith(prefixes) or any(p in name for p in prefixes))
    return {
        "gq core (resident)": total(("gq_mm", "gq_dq", "gq_zero")),
        "gq epilogue (gres/gcopy/situ)": total(("gq_gres", "gq_gcopy", "gq_situ")),
        "pn (norm TU: 10 entries + pn_inv)": total(("pn_",)),
        "pap (attention prep + helpers)": total(("pap_",)),
        "paa (attention main + helpers)": total(("paa_",)),
        "add (the host's bias/residual steps)": total(("moss_add",)),
    }


def page_stream(nbytes: int, slot: int = 0x2f0) -> int:
    """The packet stream of a page of ``nbytes`` code in its own right-sized ring (``Pager.slots``, one slot)."""
    code = np.zeros(-(-nbytes // 4), np.uint32)
    pg = paging.Pager(slot, state=0, wake=0, stream_id=paging.LOOP_ID,
                      pages={"p": paging.Page(code, (slot,))})
    pk = pg.stream("p")
    words = -(-pk.size // 1)  # (one slot: the smallest whole-packet ring that holds the stream)
    while True:
        try:
            ring = pg.slots("p", words=words, n=1)
        except paging.PagingError:
            words += 1
            continue
        return int(ring.size) * 4  # (the ring is words)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--resident", type=int, default=RESIDENT)
    args = ap.parse_args()
    _, obj = library_object()
    syms = symbols(obj)
    g = groups(syms)
    print(f"object: {obj}")
    print("code blocks (the library's deduped translation unit):")
    for k, v in g.items():
        print(f"  {k:44s} {v:6d} B")
    pages = {  # (code B, the stubs whose gq core is resident: the ABI's 256 B each)
        "P1 nm1 + prep + qkv": (g["pn (norm TU: 10 entries + pn_inv)"] + g["pap (attention prep + helpers)"], 1),
        "P2 attn main": (g["paa (attention main + helpers)"], 0),
        "P3 o + nm2 + gu + dn": (g["pn (norm TU: 10 entries + pn_inv)"] + g["gq epilogue (gres/gcopy/situ)"], 3),
    }
    print("\n3 pages (Plan A: the gq core resident; the pn TU is carried by P1 and P3, the paper's plan):")
    total = 0
    tax = 0.0
    for name, (base, k) in pages.items():
        code = base + STUB * k
        stream = page_stream(code)
        cyc = T0 + PLAN * stream
        tax += cyc
        total += stream
        print(f"  {name:28s} code {base:6d} + {k} stub(s) {STUB * k:4d} = {code:6d} B"
              f" | stream {stream:6d} B | {cyc:8.0f} cy = {cyc / CLOCK * 1e6:5.2f} µs")
    print(f"  resident: {args.resident} B (gq core {g['gq core (resident)']} + the dispatcher / pager / ABI) -> "
          f"capacity {16384 - args.resident} B")
    print(f"\nper layer: {tax / CLOCK * 1e6:.2f} µs ({total:,} B of stream); "
          f"per forward ({LAYERS} blocks): {tax * LAYERS / CLOCK * 1e3:.3f} ms")
    print("no-paging alternative (7 ELFs + PDI): 0.56-0.63 ms/block, 23.5-26.5 ms/forward "
          "(+ 7 host dispatches: 70-73 ms)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
