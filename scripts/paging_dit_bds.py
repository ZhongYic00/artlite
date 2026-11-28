"""The seven segments' DMA budget per configuration, for M2b: can one dispatch hold all seven data flows at once?

Each segment's compiled design (a ``FusedOperator``) has one configuration: ``cdo_op0_<Op>/*_aie_cdo_{init,enable,elfs}.bin``
(``operators.cdo``'s parser, the per-op directory rather than ``cdo_main``). What it writes to the shim DMA (BDs 0..15,
channels), the memory tiles (BDs 0..47 by channel parity, channels) and the cores (BDs, channels) is what a single
dispatch would have to keep alive for every segment at once; the physical limits are 16 shim BDs / shim, 48 memory-tile
BDs (24 by parity) and 16 BDs per core (``txn``'s ``SHIM_BDS``, ``MEM_BDS``, ``npu_regs``).
"""

import glob
import os
import struct
from collections import Counter

from artlite.npu_regs import MEM_TILE, SHIM_TILE, tile_map
from artlite.txn import _SHIM_CONTROLS, BD_BYTES, MEM_BD0, SHIM_BD0, SHIM_BDS, address_row

SEGMENTS = (("patch_embed", "moss_pe"), ("norm1", "moss_nm1"), ("qkv", "moss_qkv"),
            ("attention", "moss_attn_chunk512"), ("o", "moss_o"), ("norm2", "moss_nm2"),
            ("gate_up", "moss_gu"), ("down", "moss_dn"))


def find(name: str) -> str:
    pats = (os.path.expanduser(f"~/.cache/artlite/*/fused_*/{name}.elf"),
            os.path.expanduser(f"~/.cache/artlite/fused_*/{name}.elf"))
    hits = glob.glob(pats[0]) + glob.glob(pats[1])
    if not hits:
        raise SystemExit(f"{name}: no build")
    return os.path.dirname(max(hits, key=os.path.getmtime))


def cdo_values(path: str) -> dict[int, int]:
    """``cdo.values``'s parse of one CDO directory's three blobs."""
    out: dict[int, int] = {}
    for p in sorted(glob.glob(os.path.join(path, "*_aie_cdo_*.bin"))):
        with open(p, "rb") as f:
            b = f.read()
        w = struct.unpack(f"<{len(b) // 4}I", b[:len(b) // 4 * 4])
        i = 5
        while i < len(w):
            api, n = w[i] & 0xFF, (w[i] >> 16) & 0xFF
            i += 1
            if n == 0xFF:
                n, i = w[i], i + 1
            q = w[i:i + n]
            if api in (5, 7, 8):
                a = q[0] << 32 | q[1]
                if api == 7:
                    out[a] = out.get(a, 0) & ~q[2] | q[3] & q[2]
                elif api == 5:
                    out.update({a + 4 * k: q[2 + k] for k in range(n - 2)})
                else:
                    out[a] = q[-1]
            i += n
    return out


def budget(work: str) -> dict[str, set]:
    prj = os.path.join(work, "design.mlir.prj")
    vals = {}
    for d in sorted(glob.glob(os.path.join(prj, "cdo_op0_*"))):
        vals |= cdo_values(d)
    if not vals:
        vals = cdo_values(os.path.join(prj, "cdo_main"))
    acc = {k: set() for k in ("shim_bd", "shim_ch", "mem_bd", "mem_ch", "core_bd", "core_ch", "locks")}
    for a, v in vals.items():
        row, col, reg = address_row(a), (a >> 25) & 0x7F, a & 0xFFFFF
        if row == 0:
            if SHIM_BD0 <= reg < SHIM_BD0 + SHIM_BDS * BD_BYTES:
                acc["shim_bd"].add((col, (reg - SHIM_BD0) // BD_BYTES))
            elif reg in _SHIM_CONTROLS and v & 1:
                acc["shim_ch"].add((col, *_SHIM_CONTROLS[reg]))
        elif row == 1:
            if MEM_TILE.bds and MEM_TILE.bds[0] <= reg < MEM_TILE.bds[1]:
                acc["mem_bd"].add((col, (reg - MEM_BD0) // BD_BYTES))
            elif MEM_TILE.dma and MEM_TILE.dma[0] <= reg < MEM_TILE.dma[1]:
                acc["mem_ch"].add((col, (reg - MEM_TILE.dma[0]) // 8))  # (any channel register touched: control or queue)
        else:
            t = tile_map(row)
            if t.bds and t.bds[0] <= reg < t.bds[1]:
                acc["core_bd"].add((col, row, (reg - t.bds[0]) // BD_BYTES))
            elif t.dma and t.dma[0] <= reg < t.dma[1]:
                acc["core_ch"].add((col, row, (reg - t.dma[0]) // 8))
        if SHIM_TILE.locks and row == 0 and SHIM_TILE.locks[0] <= reg < SHIM_TILE.locks[1]:
            acc["locks"].add((col, (reg - SHIM_TILE.locks[0]) // 16))
    return acc


def main() -> int:
    hdr = f"{'segment':12s}{'shimBD':>7s}{'shimCH':>7s}{'memBD':>6s}{'memCH':>6s}{'coreBD':>7s}{'coreCH':>7s}{'shimLk':>7s}"
    print(hdr)
    tot = Counter()
    per_col_bd = Counter()
    for seg, elf in SEGMENTS:
        w = find(elf)
        b = budget(w)
        print(f"{seg:12s}{len(b['shim_bd']):7d}{len(b['shim_ch']):7d}{len(b['mem_bd']):6d}{len(b['mem_ch']):6d}"
              f"{len(b['core_bd']):7d}{len(b['core_ch']):7d}{len(b['locks']):7d}   {w.split('/')[-1]}")
        for k in ("shim_bd", "shim_ch", "mem_bd", "mem_ch", "core_bd", "core_ch", "locks"):
            tot[k] += len(b[k])
        for c, bd in b["shim_bd"]:
            per_col_bd[c] += 1
    print(f"{'union':12s}{tot['shim_bd']:7d}{tot['shim_ch']:7d}{tot['mem_bd']:6d}{tot['mem_ch']:6d}"
          f"{tot['core_bd']:7d}{tot['core_ch']:7d}{tot['locks']:7d}")
    print(f"\nlimits per tile: shim {SHIM_BDS} BDs / 16 channels; memory tile 48 BDs (24 a parity) / 16 channels;"
          f" core 8 BDs / 4 channels")
    print(f"shim BD demand per column (all segments at once): {per_col_bd.most_common()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
