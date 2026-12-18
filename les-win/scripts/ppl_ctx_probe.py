#!/usr/bin/env python
"""PPL exam-swap probe: same file, two context widths, both paths.

R3 asserts the streamed and resident paths agree. That claim must hold for any exam, but the
*score* is not comparable across exams: --chunks 1 with -c 512 scores the first 512 tokens,
with -c 1024 the first 1024. So the question this answers is not "what is PPL", but
"does the equality survive when the exam changes?" If it does, R3 is a property of the code;
if it does not, R3 was a property of one paragraph.
"""
import os
import re
import subprocess
import sys
import time

PPL = r"D:\les\build\bin\llama-perplexity.exe"
RES = r"D:\les\models\MiniCPM5-15B-A2.5B-Q4_K_M.gguf"
LES = r"D:\les\models\MiniCPM5-15B-A2.5B-Q4_K_M-les.gguf"
TXT1 = r"D:\les\runs\acceptance\ppl_text.txt"
TXT2 = r"D:\les\runs\acceptance\ppl_text2.txt"
OUT = r"D:\les\runs\ppl_ctx"

ROWS = [("resident", RES, 512, []), ("les48", LES, 512, ["--moe-slot-bank", "48"]),
        ("resident", RES, 1024, []), ("les48", LES, 1024, ["--moe-slot-bank", "48"])]


def main():
    if not os.path.exists(TXT2):                       # 2x the text so -c 1024 has >= 2048 tokens
        body = open(TXT1, encoding="utf-8").read()
        open(TXT2, "w", encoding="utf-8").write(body + "\n" + body)
    os.makedirs(OUT, exist_ok=True)
    env = dict(os.environ)
    env["PATH"] = r"D:\les\toolchain\mingw64\bin;" + env.get("PATH", "")
    got = {}
    for name, model, ctx, extra in ROWS:
        tag = "%s_c%d" % (name, ctx)
        cmd = [PPL, "-m", model, "-f", TXT2, "-c", str(ctx), "-b", "32",
               "--chunks", "1", "-t", "6", "--no-repack"] + extra
        t0 = time.time()
        p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                           errors="replace", env=env)
        log = (p.stdout or "") + (p.stderr or "")
        open(os.path.join(OUT, tag + ".log"), "w", encoding="utf-8").write(log)
        m = re.findall(r"Final estimate: PPL = ([0-9.]+)", log)
        got[tag] = m[-1] if m else None
        print("%-14s ppl=%-8s %5.1fs" % (tag, got[tag], time.time() - t0), flush=True)

    print("\n%-10s %8s %8s %8s" % ("exam", "resident", "les48", "gap"))
    for ctx in (512, 1024):
        r, l = got["resident_c%d" % ctx], got["les48_c%d" % ctx]
        if r and l:
            gap = (float(l) - float(r)) / float(r)
            print("%-10s %8s %8s %7.3f%%" % ("-c %d" % ctx, r, l, gap * 100))
        else:
            print("%-10s %8s %8s   n/a" % ("-c %d" % ctx, r, l))
    return 0


if __name__ == "__main__":
    sys.exit(main())
