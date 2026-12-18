#!/usr/bin/env python
"""Does the prefetch rule survive the cell it was never tested in: tight memory on a fast disk?

The rule says "on" whenever the read time is less than 10x the compute time, regardless of
memory, because the measured 274 MiB/s contention case still gained +10%. That leaves one cell
untested: fast disk + memory so tight the expert set cannot stay cached. If prefetch hurts
there, the rule is wrong where it matters most (a phone).

Same cap on both sides, ABBA order, so the only variable is the prefetch knob.

    python prefetch_hold.py --hold-gib 12 --n 8 --reps 2
"""
import argparse
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lowmem_probe as L  # noqa: E402

CAP = 48
CELLS = [("c48-nopf", 0), ("c48-pf16", 16)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hold-gib", type=int, default=12)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--reps", type=int, default=2)
    a = ap.parse_args()
    os.makedirs(L.OUT, exist_ok=True)

    print("holding %d GiB ..." % a.hold_gib, flush=True)
    chunks = L.hold(a.hold_gib)
    got = {name: [] for name, _ in CELLS}
    try:
        for rep in range(a.reps):
            seq = CELLS if rep % 2 == 0 else list(reversed(CELLS))
            for name, pf in seq:
                r = L.run(CAP, pf, a.n, "pfhold_%s_r%d" % (name, rep))
                got[name].append(r)
                print("%-10s rep%d  gen=%5.2f t/s  pread=%7.0f ms/tok  steps=%d"
                      % (name, rep, r["gen"], r["pread_ms"], r["steps"]), flush=True)
    finally:
        del chunks

    print("\n%-10s %8s %8s %8s" % ("cell", "median", "pread", "reps"))
    med = {}
    for name, _ in CELLS:
        xs = [r["gen"] for r in got[name]]
        med[name] = statistics.median(xs) if xs else 0.0
        print("%-10s %8.2f %8.0f %8s" % (name, med[name],
                                         statistics.median([r["pread_ms"] for r in got[name]]),
                                         "/".join("%.2f" % v for v in xs)))
    if med["c48-nopf"]:
        gain = med["c48-pf16"] / med["c48-nopf"] - 1
        print("\nprefetch gain with tight memory = %+.1f%%  (%s than the rule's prediction of 'on')"
              % (gain * 100, "consistent" if gain > -0.05 else "contradicts"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
