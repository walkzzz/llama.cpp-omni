#!/usr/bin/env python
"""Same-exam pair, arbitrary text: does R3's equality survive a *non-degenerate* exam?

The default acceptance text is one sentence repeated until it fills the file. That is fine as a
determinism probe but a terrible exam: PPL collapses to ~1.0 once the model has locked onto the
repetition, so its absolute value says nothing. This script runs the same pair on any text file
so the equality can be checked on prose the model has to actually predict.
"""
import argparse
import os
import re
import subprocess
import sys
import time

PPL = r"D:\les\build\bin\llama-perplexity.exe"
RES = r"D:\les\models\MiniCPM5-15B-A2.5B-Q4_K_M.gguf"
LES = r"D:\les\models\MiniCPM5-15B-A2.5B-Q4_K_M-les.gguf"
OUT = r"D:\les\runs\ppl_ctx"


def run(model, text, ctx, extra, tag, env):
    cmd = [PPL, "-m", model, "-f", text, "-c", str(ctx), "-b", "32",
           "--chunks", "1", "-t", "6", "--no-repack"] + extra
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                       errors="replace", env=env)
    log = (p.stdout or "") + (p.stderr or "")
    open(os.path.join(OUT, tag + ".log"), "w", encoding="utf-8").write(log)
    m = re.findall(r"Final estimate: PPL = ([0-9.]+)", log)
    tok = re.search(r"tokenizes to only (\d+) tokens", log)
    if not m:
        err = [l for l in log.splitlines() if l.strip().startswith("perplexity:")]
        print("%-16s n/a  %s" % (tag, " | ".join(err[-2:])[:150]), flush=True)
        return None
    print("%-16s ppl=%-9s %5.1fs" % (tag, m[-1], time.time() - t0), flush=True)
    return float(m[-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", required=True)
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    env = dict(os.environ)
    env["PATH"] = r"D:\les\toolchain\mingw64\bin;" + env.get("PATH", "")
    pre = "%s_c%d" % (a.tag or os.path.splitext(os.path.basename(a.text))[0], a.ctx)
    r = run(RES, a.text, a.ctx, [], "res_" + pre, env)
    l = run(LES, a.text, a.ctx, ["--moe-slot-bank", "48"], "les48_" + pre, env)
    if r and l:
        print("\n%-16s resident=%.4f  les48=%.4f  gap=%+.3f%%  equal=%s"
              % (pre, r, l, (l - r) / r * 100, abs(l - r) <= 0.001 * r))
    return 0 if (r and l and abs(l - r) <= 0.001 * r) else 2


if __name__ == "__main__":
    sys.exit(main())
