#!/usr/bin/env python
"""Reproducibility gate: pin the build artifact, run the consistency matrix, emit a JSON record.

Chapter 8 of the notes found that simply recompiling moved the resident baseline's output
(1089 -> 1106 chars). So a consistency claim is only checkable if the binary it was measured
on is recorded. This script stamps SHA256 of llama-cli.exe plus the model sizes into every
report, so a later run can prove it used the same artifact.

    python gate.py                  # full matrix + PPL
    python gate.py --quick          # matrix only
    python gate.py --n 256          # longer generation

Exit code 0 when every configuration is identical to the resident baseline, 2 otherwise.
"""
import argparse
import hashlib
import json
import os
import platform
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import acceptance as A  # noqa: E402  (reuse the pinned invocation + log stripping)

GATE_DIR = r"D:\les\runs\gates"


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def artifact(path):
    st = os.stat(path)
    d = {"path": path, "size": st.st_size,
         "mtime": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime))}
    # The binary is small; hash it. The 8.5 GB models are identified by size+mtime only.
    if os.path.getsize(path) < 256 << 20:
        d["sha256"] = sha256_of(path)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--quick", action="store_true", help="skip the PPL leg")
    a = ap.parse_args()

    os.makedirs(A.OUT, exist_ok=True)
    os.makedirs(GATE_DIR, exist_ok=True)

    configs = [
        ("c48-nopf", 48, 0),
        ("c48-pf16", 48, 16),
        ("c32-pf16", 32, 16),
        ("c96-nopf", 96, 0),
    ]

    print("artifact : %s" % A.CLI)
    print("sha256   : %s" % sha256_of(A.CLI))
    print("n        : %d tokens, batch %d, threads 6, greedy, seed 42" % (a.n, a.batch))
    print("")

    base = A.generate(A.RES, [], {}, a.n, "gate_baseline", a.batch)
    print("baseline : %d chars" % len(base))
    print("")

    rows = []
    for name, cache, depth in configs:
        env = {"LLAMA_MOE_LOG_EVERY_STEP": "1",
               "LLAMA_MOE_DECODE_WINDOW": str(cache),
               "LLAMA_MOE_LOOKAHEAD_PREFETCH": "1" if depth else "0",
               "LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH": str(depth or 16)}
        les = A.generate(A.LES, ["--moe-slot-bank", str(cache + depth)], env,
                         a.n, "gate_" + name, a.batch)
        common = 0
        for x, y in zip(base, les):
            if x != y:
                break
            common += 1
        ok = bool(base) and base == les
        rows.append({"name": name, "cache": cache, "prefetch": depth,
                     "bank": cache + depth, "chars": len(les),
                     "common": common, "verdict": "IDENTICAL" if ok else "DIVERGED"})
        print("%-10s cache=%-3d pf=%-3d bank=%-4d chars=%-5d %s"
              % (name, cache, depth, cache + depth, len(les),
                 "IDENTICAL" if ok else "DIVERGED (common %d)" % common))

    ppl_gap = None
    pb = pl = None
    if not a.quick:
        env48 = {"LLAMA_MOE_LOG_EVERY_STEP": "1", "LLAMA_MOE_DECODE_WINDOW": "48",
                 "LLAMA_MOE_LOOKAHEAD_PREFETCH": "0", "LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH": "16"}
        pb = A.ppl(A.RES, [], {}, "gate_baseline")
        pl = A.ppl(A.LES, ["--moe-slot-bank", "48"], env48, "gate_les")
        if pb and pl:
            ppl_gap = (pl - pb) / pb * 100
            print("")
            print("ppl(b=32): baseline %.4f | les %.4f | gap %+.3f%%" % (pb, pl, ppl_gap))

    passed = all(r["verdict"] == "IDENTICAL" for r in rows)
    report = {
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "host": platform.node(),
        "artifacts": {"cli": artifact(A.CLI), "ppl": artifact(A.PPL),
                      "model_resident": artifact(A.RES), "model_les": artifact(A.LES)},
        "pinned": {"prompt": "The sky is", "greedy": True, "seed": 42, "threads": 6,
                   "batch": a.batch, "n_predict": a.n, "no_repack": True,
                   "ctx": 1024},
        "configs": rows,
        "ppl": {"baseline": pb if not a.quick else None,
                "les": pl if not a.quick else None, "gap_pct": ppl_gap},
        "verdict": "PASS" if passed else "FAIL",
    }
    path = os.path.join(GATE_DIR, "gate_%s_n%d.json" % (time.strftime("%Y%m%d_%H%M%S"), a.n))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print("")
    print("report   : %s" % path)
    print("verdict  : %s" % report["verdict"])
    return 0 if passed else 2


if __name__ == "__main__":
    sys.exit(main())
