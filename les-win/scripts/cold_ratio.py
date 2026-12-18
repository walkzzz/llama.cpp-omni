#!/usr/bin/env python
"""Cold/warm ratio per cell: the one number that says whether the disk, not the CPU, is the limit.

Warm t/s alone cannot be compared with a phone, because page cache hides the IO. The ratio
cold/warm is portable-ish: it says how much of the compute time the storage is stealing.
On the old SATA HDD it was ~0.14-0.18 (0.80 t/s cold vs 4.5-5.9 warm); on this NVMe attention
paid to cache state gives ~0.85-0.95.

Cold is produced the only way Windows allows: write 20 GiB through the file cache and fsync,
which evicts the standby list. Same trick as run_coldhot_deep.py, so numbers stay comparable.

Usage: python cold_ratio.py [--reps 2] [--flush-gib 20] [--n 24]
"""
import argparse
import json
import os
import re
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import acceptance as A  # noqa: E402

OUT = r"D:\les\runs\cold_ratio"
CELLS = [("c32-nopf", 32, 0), ("c48-nopf", 48, 0), ("c32-pf16", 32, 16), ("c48-pf16", 48, 16)]


def flush(gib):
    path = r"D:\les\runs\_flush.tmp"
    chunk = b"\x00" * (16 << 20)
    t0 = time.time()
    with open(path, "wb", buffering=0) as f:
        for _ in range(gib * 64):
            f.write(chunk)
        os.fsync(f.fileno())
    os.remove(path)
    return round(time.time() - t0, 1)


def run_cell(cap, pf, n, tag):
    env = {"LLAMA_MOE_LOG_EVERY_STEP": "1",
           "LLAMA_MOE_DECODE_WINDOW": str(cap),
           "LLAMA_MOE_LOOKAHEAD_PREFETCH": "1" if pf else "0",
           "LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH": "16"}
    text = A.generate(A.LES, ["--moe-slot-bank", str(cap + pf), "-n", str(n)], env, n, tag, 512)
    raw = open(os.path.join(A.OUT, tag + ".log"), encoding="utf-8").read()
    gen = re.search(r"Generation:\s*([0-9.]+) t/s", raw)
    return {"tps": float(gen.group(1)) if gen else 0.0,
            "sha": __import__("hashlib").sha256(text.encode("utf-8")).hexdigest()[:16],
            "chars": len(text)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--flush-gib", type=int, default=20)
    ap.add_argument("--n", type=int, default=24)
    a = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    rows = []
    t0 = time.time()
    for rep in range(1, a.reps + 1):
        seq = CELLS if rep % 2 else list(reversed(CELLS))
        for name, cap, pf in seq:
            warm = run_cell(cap, pf, a.n, "cr_%s_r%d_warm" % (name, rep))
            fsec = flush(a.flush_gib)
            cold = run_cell(cap, pf, a.n, "cr_%s_r%d_cold" % (name, rep))
            rows.append({"cell": name, "rep": rep, "warm": warm["tps"], "cold": cold["tps"],
                         "flush_s": fsec, "sha_warm": warm["sha"], "sha_cold": cold["sha"]})
            print("%-10s rep%d  warm=%5.2f  cold=%5.2f  ratio=%.3f  flush=%4.1fs  sha %s/%s"
                  % (name, rep, warm["tps"], cold["tps"],
                     cold["tps"] / warm["tps"] if warm["tps"] else 0.0, fsec,
                     warm["sha"], cold["sha"]), flush=True)

    summary = {}
    for name, _, _ in CELLS:
        w = [r["warm"] for r in rows if r["cell"] == name]
        c = [r["cold"] for r in rows if r["cell"] == name]
        summary[name] = {"warm": statistics.median(w), "cold": statistics.median(c),
                         "ratio": round(statistics.median(c) / statistics.median(w), 3)
                         if statistics.median(w) else 0.0}
    shas = {r["sha_warm"] for r in rows} | {r["sha_cold"] for r in rows}
    rep = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"),
           "wall_seconds": round(time.time() - t0, 1),
           "n": a.n, "flush_gib": a.flush_gib,
           "rows": rows, "summary": summary,
           "text_sha_count": len(shas), "text_shas": sorted(shas)}
    path = os.path.join(OUT, "cold_ratio_%s.json" % time.strftime("%Y%m%d_%H%M%S"))
    json.dump(rep, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("\n%-10s %8s %8s %7s" % ("cell", "warm", "cold", "ratio"))
    for name, v in summary.items():
        print("%-10s %8.2f %8.2f %7.3f" % (name, v["warm"], v["cold"], v["ratio"]))
    print("text_sha_count=%d -> %s" % (len(shas), path))
    return 0 if len(shas) == 1 else 2


if __name__ == "__main__":
    sys.exit(main())
