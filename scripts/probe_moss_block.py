"""M2a: the DiT block in one library ELF / one dispatch, against the eight-segment host-dispatch chain (T=512, layer 0).

    --dry      build the one-dispatch library (no device)
    --prepare  compile+load both paths, no dispatch
    --check    the block's output against the vendored torch block
    --chain    run the chain on the same input and compare, buffer by buffer (+ the block's ms, both paths)
    --timing N measured passes per round; --rounds R interleaved block/chain rounds (clock-drift A/B)
"""
import argparse
import json
import os
import time

import numpy as np

COMPARE = ("H1b", "H2", "Q3", "A", "H3", "H4", "GU", "H5")  # (the chain's own names: H1, Q3, Q3b, H3, ...)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--chain", action="store_true")
    ap.add_argument("--timing", type=int, default=3)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--json", default="")
    args = ap.parse_args()
    from artlite.vision import moss_block as MB

    path = os.path.expanduser(os.environ.get("MOSS_IMAGE_CKPT",
        "~/.artlite/models/OpenMOSS-Team/MOSS-Image-SFT/transformer"))
    t0 = time.perf_counter()
    blk = MB.Block.from_checkpoint(path, 0)
    print(f"one-dispatch library: built+loaded in {time.perf_counter() - t0:.1f} s; "
          f"{len(blk.ops)} entries, {len(blk.runlist())} items", flush=True)
    if args.dry or args.prepare:
        if args.prepare:
            from artlite.vision import moss_chain as MC
            t = time.perf_counter()
            MC.Chain.from_checkpoint(path, 0, attention="chunk")
            print(f"chain compiled+loaded in {time.perf_counter() - t:.1f} s", flush=True)
        return 0
    x = blk.x  # (patch-embed panels: what the chain's `run(x=...)` also takes)
    out = blk.run(x, timing=0)
    h5 = np.asarray(out["H5"], np.float32).reshape(512, 3072)
    print(f"  H1 |max| {np.abs(np.asarray(out['H1'], np.float32)).max():.3f}  "
          f"H5 |max| {np.abs(h5).max():.3f}  finite {bool(np.isfinite(h5).all())}", flush=True)
    res = {"n_items": len(blk.runlist()), "finite": bool(np.isfinite(h5).all()), "h5_max": float(np.abs(h5).max())}
    if args.chain:
        from artlite.vision import moss_chain as MC
        ch = MC.Chain.from_checkpoint(path, 0, attention="chunk")
        rounds = {"block": [], "chain": []}
        for r in range(args.rounds):
            b = blk.run(x, timing=args.timing)
            rounds["block"].append(b["ms"])
            dev = ch.run(x=x, timing=args.timing)
            seg = dev["ms"]
            rounds["chain"].append(sum(seg[n]["step"] for n in ch.SEGMENTS))
            rounds["chain_dispatch"] = sum(seg[n]["dispatch"] for n in ch.SEGMENTS)
            print(f"  round {r}: block {b['ms']:.3f} ms | chain {rounds['chain'][-1]:.3f} ms "
                  f"(dispatch {rounds['chain_dispatch']:.3f}, attention {seg['attention']['step']:.3f})", flush=True)
            if r == 0:
                pairs = [("H1b", "H1"), ("H2", "H2"), ("Q3", "Q3"), ("A", "Q3b"), ("H3", "H3"), ("H4", "H4"),
                         ("GU", "GU"), ("H5", "H5")]
                worst = 0.0
                for mine, theirs in pairs:
                    ab = np.asarray(out[mine]).view(np.uint8).ravel()
                    cb = np.asarray(dev[theirs]).view(np.uint8).ravel()
                    a = np.asarray(out[mine]).astype(np.float32).ravel()
                    c = np.asarray(dev[theirs]).astype(np.float32).ravel()
                    # (bfp16 panels carry padding bytes: the value comparison is nan-aware, the byte count shows them)
                    d = float(np.nanmax(np.abs(a - c))) if a.size == c.size and np.isfinite(a).any() else float("inf")
                    same = bool(ab.size == cb.size and np.array_equal(ab, cb))
                    nbytes = int((ab != cb).sum()) if ab.size == cb.size else -1
                    worst = max(worst, d)
                    print(f"    {mine:4s} vs chain {theirs:4s}: nan-aware max|d| {d:.3e}  bytes differ {nbytes}"
                          f"  exact {same}", flush=True)
                res |= {"max_diff_vs_chain": worst, "exact_vs_chain": bool(worst == 0.0)}
        t_block = float(np.median(rounds["block"]))
        t_chain = float(np.median(rounds["chain"]))
        res |= {"block_ms": t_block, "chain_ms": t_chain, "chain_dispatch_ms": rounds["chain_dispatch"],
                "speedup_ms": t_chain - t_block, "speedup_pct": 100.0 * (1 - t_block / t_chain),
                "block_rounds": rounds["block"], "chain_rounds": rounds["chain"]}
        print(f"  median: block {t_block:.3f} ms | chain {t_chain:.3f} ms | saved {t_chain - t_block:+.3f} ms "
              f"({100 * (1 - t_block / t_chain):+.1f}%)", flush=True)
    if args.check:
        import sys
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        if root not in sys.path:
            sys.path.insert(0, root)  # (the vendored torch block's gates live in tests/vision)
        from tests.vision import test_moss_real_chain as T
        state = T._state(path)
        model = MB.MC.real_weights(path, 0, timestep=0.5)
        ref = T._Reference(state, model["mod"])
        h1 = np.asarray(out["H1b"], np.float32).reshape(512, 3072)
        res["rel_l2_torch"] = float(T._report("block(out)", h5, ref.block_out(h1)))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(res, f, indent=1)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
