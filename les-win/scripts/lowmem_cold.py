#!/usr/bin/env python
"""Cold/warm ratio under a memory hold: the closest local stand-in for a phone.

On this machine the expert set (7.64 GiB) fits in page cache, so warm numbers never touch the
disk. Holding RAM in the parent process removes that luxury, which is the端侧 condition. The
question is not "how fast" but "whose limit": if the cold/warm ratio collapses towards the HDD
value, the device belongs to the storage-bound class and R4 must say so.

    python lowmem_cold.py --hold-gib 12 --flush-gib 16
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lowmem_probe as L  # noqa: E402

CELLS = [("c48-nopf", 48, 0), ("c32-pf16", 32, 16)]
OUT = r"D:\les\runs\lowmem"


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hold-gib", type=int, default=12)
    ap.add_argument("--flush-gib", type=int, default=16)
    ap.add_argument("--n", type=int, default=24)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    print("holding %d GiB ..." % a.hold_gib, flush=True)
    t0 = time.time()
    chunks = L.hold(a.hold_gib)
    print("held in %.1fs" % (time.time() - t0), flush=True)
    rows = []
    try:
        for name, cap, pf in CELLS:
            w = L.run(cap, pf, a.n, "lcold_%s_warm" % name)
            fs = flush(a.flush_gib)
            c = L.run(cap, pf, a.n, "lcold_%s_cold" % name)
            ratio = c["gen"] / w["gen"] if w["gen"] else 0.0
            rows.append((name, w, c, ratio, fs))
            print("%-10s warm=%5.2f (%6.1f ms/tok)  cold=%5.2f (%6.1f ms/tok)  ratio=%.3f  flush=%4.1fs"
                  % (name, w["gen"], w["pread_ms"], c["gen"], c["pread_ms"], ratio, fs), flush=True)
    finally:
        del chunks

    print("\n%-10s %8s %8s %7s %10s" % ("cell", "warm", "cold", "ratio", "pread w/c"))
    for name, w, c, ratio, _ in rows:
        print("%-10s %8.2f %8.2f %7.3f %6.0f/%4.0f ms"
              % (name, w["gen"], c["gen"], ratio, w["pread_ms"], c["pread_ms"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
