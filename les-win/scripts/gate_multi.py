#!/usr/bin/env python
"""Token-identity check across prompts, not just one English sentence.

Everything in chapter 8 so far used `The sky is`. A reproducibility claim that only holds for
one prompt is not worth much: Chinese tokenises differently (more tokens per character), code
routes to different experts, and a longer generation walks further into the batch/temperature
regime. This runs the same pinned comparison for several prompts.

    python gate_multi.py                # default prompt set, n=128
    python gate_multi.py --n 256

Exit code 0 when every (prompt, config) pair is identical to the resident baseline.
"""
import argparse
import os
import re
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from acceptance import strip_les_noise  # noqa: E402

CLI = r"D:\les\build\bin\llama-cli.exe"
RES = r"D:\les\models\MiniCPM5-15B-A2.5B-Q4_K_M.gguf"
LES = r"D:\les\models\MiniCPM5-15B-A2.5B-Q4_K_M-les.gguf"
OUT = r"D:\les\runs\multiprompt"

PROMPTS = [
    ("en", "The sky is"),
    ("zh", "\u4e2d\u56fd\u7684\u9996\u90fd\u662f"),
    ("code", "def quicksort(arr):"),
]

CONFIGS = [("c48-nopf", 48, 0), ("c48-pf16", 48, 16), ("c32-pf16", 32, 16)]


def run(model, prompt, extra, env_extra, n, batch, tag):
    # Non-ASCII prompts cannot go through argv on Windows: MinGW's main() converts the wide
    # command line to the ANSI code page, so 中国的首都是 arrives as replacement characters.
    # Passing the prompt as a UTF-8 file keeps the bytes intact.
    pfile = os.path.join(OUT, "prompt_%s.txt" % tag.split("_")[0])
    with open(pfile, "w", encoding="utf-8", newline="") as f:
        f.write(prompt)
    env = dict(os.environ)
    env.update(env_extra)
    cmd = [CLI, "-m", model, "-f", pfile,
           "-c", "1024", "--temp", "0", "--seed", "42", "--no-warmup",
           "--no-jinja", "--chat-template", "chatml", "-t", "6",
           "-b", str(batch), "-n", str(n), "--no-repack"] + extra
    p = subprocess.run(cmd, input="/exit\n", capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env=env)
    log = (p.stdout or "") + (p.stderr or "")
    open(os.path.join(OUT, tag + ".log"), "w", encoding="utf-8").write(log)
    return strip_les_noise(log)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--batch", type=int, default=512)
    a = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    print("%-6s %-14s %-10s %-10s %-10s %s" %
          ("lang", "config", "base chars", "les chars", "common", "verdict"))
    print("-" * 74, flush=True)

    failures = 0
    for lang, prompt in PROMPTS:
        base = run(RES, prompt, [], {}, a.n, a.batch, "%s_baseline" % lang)
        for name, cache, depth in CONFIGS:
            env = {"LLAMA_MOE_LOG_EVERY_STEP": "1",
                   "LLAMA_MOE_DECODE_WINDOW": str(cache),
                   "LLAMA_MOE_LOOKAHEAD_PREFETCH": "1" if depth else "0",
                   "LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH": str(depth or 16)}
            les = run(LES, prompt, ["--moe-slot-bank", str(cache + depth)], env,
                      a.n, a.batch, "%s_%s" % (lang, name))
            common = 0
            for x, y in zip(base, les):
                if x != y:
                    break
                common += 1
            ok = bool(base) and base == les
            if not ok:
                failures += 1
            print("%-6s %-14s %-10d %-10d %-10d %s"
                  % (lang, name, len(base), len(les), common,
                     "IDENTICAL" if ok else "DIVERGED"), flush=True)

    print("")
    print("summary : %d/%d identical" % (len(PROMPTS) * len(CONFIGS) - failures,
                                         len(PROMPTS) * len(CONFIGS)))
    return 0 if failures == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
