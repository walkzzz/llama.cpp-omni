#!/usr/bin/env python
"""Approximate a memory-constrained device by holding RAM in user space.

The whole warm table is suspect: 32 GiB of RAM holds the 7.64 GiB expert set, so every "miss"
still hits the page cache and the disk never matters. A phone does not have that luxury. Here
we allocate N GiB in the parent process and touch every page, which forces Windows to evict
standby pages; whatever is left over is what the streaming path has to work with.

    python lowmem_probe.py --hold-gib 16 --cache 48 --prefetch 16
    python lowmem_probe.py --hold-gib 22 --cache 48 --prefetch 16

Compare the pread/token with the unrestricted run: if the hold actually bit, pread should climb
towards the HDD number (12-14 s/token in the coldest case) instead of the sub-second warm value.
"""
import argparse
import os
import re
import subprocess
import sys
import time

CLI = r"D:\les\build\bin\llama-cli.exe"
LES = r"D:\les\models\MiniCPM5-15B-A2.5B-Q4_K_M-les.gguf"
OUT = r"D:\les\runs\lowmem"

AVG = re.compile(r"\[ Prompt:\s*([0-9.]+) t/s \| Generation:\s*([0-9.]+) t/s \]")
TOT = re.compile(r"total\[final\]: miss=(\d+) bytes=([0-9.]+) MiB pread=(\d+)ms")
STEPS = re.compile(r"miss/layer \(avg over (\d+) steps\)")


def hold(gib):
    """Commit `gib` GiB and touch one byte per page so the pages are resident, not reserved."""
    chunks = []
    for _ in range(gib):
        c = bytearray(1 << 30)
        for i in range(0, len(c), 4096):
            c[i] = 1
        chunks.append(c)
    return chunks


def run(cache, depth, n, tag):
    env = dict(os.environ)
    env.update({"LLAMA_MOE_LOG_EVERY_STEP": "1",
                "LLAMA_MOE_DECODE_WINDOW": str(cache),
                "LLAMA_MOE_LOOKAHEAD_PREFETCH": "1" if depth else "0",
                "LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH": str(depth or 16)})
    cmd = [CLI, "-m", LES, "-p", "The sky is", "-c", "1024", "--temp", "0", "--seed", "42",
           "--no-warmup", "--no-jinja", "--chat-template", "chatml", "-t", "6",
           "-b", "512", "-n", str(n), "--ignore-eos", "--no-repack",
           "--moe-slot-bank", str(cache + depth)]
    t0 = time.time()
    p = subprocess.run(cmd, input="/exit\n", capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env=env)
    wall = time.time() - t0
    log = (p.stdout or "") + (p.stderr or "")
    open(os.path.join(OUT, tag + ".log"), "w", encoding="utf-8").write(log)

    m, t, s = AVG.search(log), TOT.search(log), STEPS.search(log)
    gen = float(m.group(2)) if m else 0.0
    steps = int(s.group(1)) if s else 0
    mib = float(t.group(2)) if t else 0.0
    pread = int(t.group(3)) if t else 0
    return {"gen": gen, "steps": steps, "mib": mib,
            "per_tok": mib / steps if steps else 0.0,
            "pread_ms": pread / steps if steps else 0.0,
            "wall": wall, "ok": "[ Prompt:" in log}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hold-gib", type=int, default=16)
    ap.add_argument("--cache", type=int, default=48)
    ap.add_argument("--prefetch", type=int, default=16)
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--reps", type=int, default=2)
    a = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    print("holding %d GiB ..." % a.hold_gib, flush=True)
    t0 = time.time()
    chunks = hold(a.hold_gib)
    print("held in %.1fs" % (time.time() - t0), flush=True)

    try:
        for i in range(a.reps):
            r = run(a.cache, a.prefetch, a.n, "hold%d_%s_r%d"
                    % (a.hold_gib, "c%d%s" % (a.cache, "pf%d" % a.prefetch if a.prefetch else ""), i))
            print("rep%d  gen=%-6.2f t/s  MiB/tok=%-7.1f  pread/tok=%-8.1f ms  steps=%d  wall=%.0fs"
                  % (i, r["gen"], r["per_tok"], r["pread_ms"], r["steps"], r["wall"]),
                  flush=True)
    finally:
        del chunks


if __name__ == "__main__":
    sys.exit(main())
