#!/usr/bin/env python
"""Test-system gate for the LES streaming path.

Applies the test-system theory (TS = <O, R, M, G, F, theta>) to the measurements we
actually run, instead of treating them as a pile of experiments:

  O  object      binary sha256 + model size/mtime + host + pinned prompt/seed/threads
  R  rules       two rules: (R1) every cell must emit byte-identical text, (R2) a cell's
                 own repeatability must be inside theta before its throughput is quoted
  M  measurement gen t/s, MiB/token, pread ms/token, text sha256 -- per cell, per rep
  G  gate        PASS / FAIL / UNCERTAIN, exit 0 / 2 / 3
  F  feedback    on FAIL/UNCERTAIN the report carries the next action, so the loop closes
                 instead of the number being quietly kept

Why UNCERTAIN is a separate verdict: three separate conclusions in this project were
retracted because a single-run number was treated as a measurement (cap32>cap48, the
+113% prefetch gain, the cold -70%). A measurement system that cannot tell "the effect
is small" from "the instrument is noisy" is the failure the theory calls 噪声淹没.

    python gate_ts.py                 # 4 cells x 2 reps, ABBA order, warm
    python gate_ts.py --reps 3 --n 24
    python gate_ts.py --tolerance 0.25

Exit: 0 PASS, 2 FAIL (consistency), 3 UNCERTAIN (repeatability outside tolerance).
"""
import argparse
import hashlib
import json
import os
import re
import statistics
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import acceptance as A  # noqa: E402  (pinned invocation + log stripping)

OUT = r"D:\les\runs\ts_gate"
RESIDENT = r"D:\les\models\MiniCPM5-15B-A2.5B-Q4_K_M.gguf"
PPL = r"D:\les\build\bin\llama-perplexity.exe"
CLI = r"D:\les\build\bin\llama-cli.exe"
TXT = r"D:\les\runs\acceptance\ppl_text.txt"
PROMPT = "The sky is"
MINGW = r"D:\les\toolchain\mingw64\bin"
EMPTY_SHA = "e3b0c44298fc1c14"   # sha256 of b"", first 16 hex: a run that produced nothing
RESIDENT_GIB = 8.48              # resident model + LES slot table; the cache must hold this much

# The instrument needs its DLLs. A fresh shell without this on PATH makes every CLI call
# die instantly, which used to look like "all cells identical, spread 0" -> false PASS.
if MINGW.lower() not in os.environ.get("PATH", "").lower():
    os.environ["PATH"] = MINGW + ";" + os.environ.get("PATH", "")

CELLS = [
    ("c32-nopf", 32, 0),
    ("c48-nopf", 48, 0),
    ("c32-pf16", 32, 16),
    ("c48-pf16", 48, 16),
]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(b):
    return hashlib.sha256(b.encode("utf-8")).hexdigest()[:16]


def artifact(path):
    st = os.stat(path)
    d = {"path": path, "size": st.st_size,
         "mtime": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime))}
    if st.st_size < 256 << 20:
        d["sha256"] = sha256_file(path)
    return d


def stamp_object(n, reps):
    st = os.stat(A.CLI)
    return {
        "cli": {"path": A.CLI, "sha256": sha256_file(A.CLI), "size": st.st_size,
                "mtime": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime))},
        "les_model": artifact(A.LES),
        "resident_model": artifact(RESIDENT),
        "pinned": {"prompt": PROMPT, "greedy": True, "seed": 42, "threads": 6,
                   "batch": 512, "n_predict": n, "no_repack": True, "ctx": 1024},
        "host": {"platform": sys.platform, "cpu_count": os.cpu_count(),
                 "load_pct": host_load()},
        "reps": reps,
    }


def host_load():
    """Coarse host occupancy: the thing that moved cold throughput by 40% between sessions."""
    try:
        import subprocess
        out = subprocess.run(["powershell", "-NoProfile", "-Command",
                              "(Get-CimInstance Win32_Processor | Measure-Object -Property LoadPercentage -Average).Average"],
                             capture_output=True, text=True, timeout=20)
        return float(out.stdout.strip())
    except Exception:
        return None


def abba(cells, reps):
    """A B C D | D C B A | A B C D ...  so every cell sits once per half-cycle."""
    order = []
    for r in range(reps):
        seq = cells if r % 2 == 0 else list(reversed(cells))
        order.extend((name, cap, pf) for name, cap, pf in seq)
    return order


def flush_cache(gib):
    """Evict the standby list the only way Windows permits: write through it, then fsync."""
    path = r"D:\les\runs\_flush.tmp"
    chunk = b"\x00" * (16 << 20)
    t0 = time.time()
    with open(path, "wb", buffering=0) as f:
        for _ in range(gib * 64):
            f.write(chunk)
        os.fsync(f.fileno())
    os.remove(path)
    return round(time.time() - t0, 1)


def cold_leg(name, n, gib):
    """R4: warm then cold on one cell. The ratio says whose limit we are measuring.

    Warm t/s is a CPU number; cold t/s is a disk number. Only the ratio between them is
    quotable across machines, because it cancels the compute speed and keeps the IO penalty.

    The ratio presumes two *stable* states. Under heavy memory pressure they stop being states:
    measured at a 20 GiB hold the same cell gave 0.54 and 3.75, because "warm" and "cold" turn
    into two points on a continuous paging process. So the leg records available RAM and is
    marked invalid when the cache cannot hold the resident set.
    """
    cap, pf = [(c, p) for nm, c, p in CELLS if nm == name][0]
    warm = run_cell(cap, pf, n, "cold_warm_%s" % name)
    fs = flush_cache(gib)
    cold = run_cell(cap, pf, n, "cold_meas_%s" % name)
    ratio = cold["tps"] / warm["tps"] if warm["tps"] else 0.0
    avail = available_gib()
    valid = avail is None or avail >= 1.5 * RESIDENT_GIB
    return {"cell": name, "warm": warm["tps"], "cold": cold["tps"],
            "ratio": round(ratio, 3), "flush_s": fs,
            "sha_warm": warm["text_sha"], "sha_cold": cold["text_sha"],
            "same_text": warm["text_sha"] == cold["text_sha"],
            "available_gib": avail, "resident_gib": RESIDENT_GIB, "valid": valid,
            "reason": None if valid else
                      "可用内存 %.1f GiB < 1.5 × 常驻 %.1f GiB：冷暖不是两个稳定状态，比值不可判"
                      % (avail, RESIDENT_GIB)}


def available_gib():
    """Free physical memory, the quantity that decides whether page cache can hold the expert set."""
    try:
        import ctypes

        class MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        st = MS()
        st.dwLength = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
        return round(st.ullAvailPhys / float(1 << 30), 1)
    except Exception:                                        # noqa: BLE001
        return None


def preflight():
    """R0: the instrument has to start before any measurement means anything."""
    try:
        p = subprocess.run([CLI, "--version"], capture_output=True, text=True,
                           timeout=60, env=dict(os.environ))
        out = ((p.stdout or "") + (p.stderr or "")).strip()
        ok = p.returncode == 0 and len(out) > 0
        return {"ok": ok, "rc": p.returncode, "head": out.splitlines()[0] if out else ""}
    except Exception as e:                                   # noqa: BLE001
        return {"ok": False, "rc": None, "head": "%s: %s" % (type(e).__name__, e)}


def run_cell(cap, pf, n, tag):
    env = {"LLAMA_MOE_LOG_EVERY_STEP": "1",
           "LLAMA_MOE_DECODE_WINDOW": str(cap),
           "LLAMA_MOE_LOOKAHEAD_PREFETCH": "1" if pf else "0",
           "LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH": "16"}
    text = A.generate(A.LES, ["--moe-slot-bank", str(cap + pf), "-n", str(n)], env, n, tag, 512)
    raw = open(os.path.join(A.OUT, tag + ".log"), encoding="utf-8").read()
    gen = re.search(r"Generation:\s*([0-9.]+) t/s", raw)
    tot = re.search(r"total\[final\]: miss=\d+ bytes=([0-9.]+) MiB pread=(\d+)ms", raw)
    steps = re.search(r"miss/layer \(avg over (\d+) steps\)", raw)
    s = int(steps.group(1)) if steps else 0
    sha = sha256_bytes(text)
    # A cell that produced no text and no t/s is not a fast cell, it is a broken run.
    ok = bool(gen) and s > 0 and not sha.startswith(EMPTY_SHA)
    return {"tps": float(gen.group(1)) if gen else 0.0,
            "mib_per_tok": round(float(tot.group(1)) / s, 1) if s else 0.0,
            "pread_ms_per_tok": round(int(tot.group(2)) / s, 1) if s else 0.0,
            "text_sha": sha,
            "chars": len(text),
            "ok": ok}


def run_ppl(model, extra, env_extra, tag, text=None):
    """Teacher-forcing PPL: the quantitative half. Does not amplify a one-LSB divergence."""
    env = dict(os.environ)
    env.update(env_extra)
    cmd = [PPL, "-m", model, "-f", text or TXT, "-c", "512", "-b", "32", "--chunks", "1",
           "-t", "6", "--no-repack"] + extra
    p = subprocess.run(cmd, input="", capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env=env)
    log = (p.stdout or "") + (p.stderr or "")
    open(os.path.join(OUT, tag + "_ppl.log"), "w", encoding="utf-8").write(log)
    m = re.findall(r"Final estimate: PPL = ([0-9.]+)", log)
    # R3 only means something when both legs were run with the same observation settings,
    # so every leg records what it actually used: batch, threads, and the effective ubatch.
    mb = re.search(r"batch_size=(\d+)", log)
    mt = re.search(r"n_threads = (\d+)", log)
    mu = re.search(r"n_ubatch (\d+) -> (\d+)", log)
    cfg = {"batch": int(mb.group(1)) if mb else None,
           "threads": int(mt.group(1)) if mt else None,
           "ubatch": int(mu.group(2)) if mu else (int(mb.group(1)) if mb else None),
           "clamped": bool(mu)}
    return {"ppl": float(m[0]) if m else None, "cfg": cfg}


def _spread(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return 0.0
    med = statistics.median(xs)
    return (max(xs) - min(xs)) / med if med else 0.0


def _rep_medians(runs):
    """Median t/s per repetition index: shows whether rep 1 still carries a cold-start penalty."""
    by_rep = {}
    for r in runs:
        by_rep.setdefault(r.get("rep"), []).append(r["tps"])
    return {str(k): round(statistics.median(v), 2) for k, v in sorted(by_rep.items(), key=lambda kv: (kv[0] is None, kv[0]))}


def ppl_legs(reps=2, cells=None, text=None):
    """R3: every streamed cell must score the same as the resident path.

    Each leg is repeated, because a single pair can agree by luck. Direction alternates per
    rep so a drifting host cannot favour one side. The resident path is batch-sensitive
    (1.8184 at -b 32 vs 1.8439 at -b 512) and the streamed path clamps ubatch to 3, so the
    config each leg actually used is recorded and compared instead of assumed.

    Coverage matters as much as the threshold: one bank proves one bank. The default is all
    four throughput cells, so the claim "quantisation is equivalent" is not a single-point claim.
    """
    cells = CELLS if cells is None else cells
    res_runs = []
    les_runs = {name: [] for name, _, _ in cells}
    for i in range(max(1, reps)):
        seq = cells if i % 2 == 0 else list(reversed(cells))
        for name, cap, pf in seq:
            res_runs.append(run_ppl(RESIDENT, [], {}, "ts_resident_r%d" % (i + 1), text))
            les_runs[name].append(run_ppl(
                A.LES, ["--moe-slot-bank", str(cap + pf)],
                {"LLAMA_MOE_DECODE_WINDOW": str(cap),
                 "LLAMA_MOE_LOOKAHEAD_PREFETCH": "1" if pf else "0",
                 "LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH": "16"},
                "ts_les_%s_r%d" % (name, i + 1), text))

    rv = [r["ppl"] for r in res_runs if r["ppl"] is not None]
    res = statistics.median(rv) if rv else None
    per_cell, gaps, cfg = {}, {}, {}
    for name, _, _ in cells:
        vals = [r["ppl"] for r in les_runs[name] if r["ppl"] is not None]
        med = statistics.median(vals) if vals else None
        per_cell[name] = {"median": med, "values": vals, "spread": round(_spread(vals), 6)}
        gaps[name] = None if (res is None or med is None) else (med - res) / res
        cfg[name] = les_runs[name][0]["cfg"] if les_runs[name] else {}

    known = {k: v for k, v in gaps.items() if v is not None}
    worst = max(known, key=lambda k: abs(known[k])) if known else None
    gap = known[worst] if worst else None
    rc = res_runs[0]["cfg"] if res_runs else {}
    aligned = all((c.get("batch") == rc.get("batch")) and (c.get("threads") == rc.get("threads"))
                  for c in cfg.values()) if cfg else True
    return {"resident": res, "les_c48": per_cell.get("c48-nopf", {}).get("median"),
            "les": {k: v["median"] for k, v in per_cell.items()},
            "gaps": {k: (None if v is None else round(v, 6)) for k, v in gaps.items()},
            "worst_cell": worst,
            "gap": None if gap is None else round(gap, 6),
            "reps": len(rv), "resident_values": rv,
            "resident_spread": round(_spread(rv), 6),
            "per_cell": per_cell,
            "spread_resident": round(_spread(rv), 6),
            "spread_les": round(max([v["spread"] for v in per_cell.values()] or [0.0]), 6),
            "cfg": {"resident": rc, "les": cfg}, "cfg_aligned": aligned}


def aggregate(runs, tolerance, ppl=None, tol_ppl=0.001, cold=None, tol_cold=0.35):
    """Fold measurements into (cells, state vector, verdict, feedback). No side effects."""
    cells = {}
    # Warm-up passes are measured but never quoted: they exist to absorb the first-run
    # penalty (page cache filling, write-back draining), which is an order effect, not a cell trait.
    measured = [r for r in runs if not r.get("warmup")]
    for name, _, _ in CELLS:
        xs = [r for r in measured if r["cell"] == name]
        tps = [r["tps"] for r in xs]
        med = statistics.median(tps) if tps else 0.0
        lo, hi = (min(tps), max(tps)) if tps else (0.0, 0.0)
        spread = (hi - lo) / med if med else 0.0
        cells[name] = {"tps": tps, "median": round(med, 2), "min": lo, "max": hi,
                       "spread": round(spread, 3),
                       "mib_per_tok": xs[0]["mib_per_tok"] if xs else 0.0,
                       "text_sha": sorted({r["text_sha"] for r in xs}),
                       "repeatable": spread <= tolerance}

    shas = {r["text_sha"] for r in runs}     # warm-up runs must match too
    R0 = all(r.get("ok", True) for r in runs) if runs else False
    R1 = len(shas) == 1                      # every cell, every rep, warm-up included: one text
    bad = [k for k, v in cells.items() if not v["repeatable"]]
    R2 = not bad

    # R3: teacher-forcing PPL of the streamed path must equal the resident path.
    # Its own repeatability matters: if the leg is noisy, a matching pair proves nothing.
    ppl = ppl or {}
    gap = ppl.get("gap")
    R3 = None if gap is None else abs(gap) <= tol_ppl
    ppl_spread = max(ppl.get("spread_resident") or 0.0, ppl.get("spread_les") or 0.0)
    ppl_noisy = ppl_spread > tol_ppl
    cfg_aligned = ppl.get("cfg_aligned", True)

    # R4: the same cell, run once warm and once after evicting the page cache, must produce
    # the same text. If it does not, the output is a function of cache state and every other
    # equality in this report is an accident of what happened to be in RAM.
    cold = cold or {}
    R4_text = cold.get("same_text")
    cold_valid = cold.get("valid", True) if cold else None
    # A ratio computed where the cache cannot hold the resident set measures a paging process,
    # not two states, so it is reported but carries no verdict.
    storage_bound = None if (not cold or not cold_valid) else cold.get("ratio", 1.0) < tol_cold

    if not R0:
        bad_runs = [r["cell"] for r in runs if not r.get("ok", True)]
        verdict = "FAIL"
        action = ("测量装置没跑起来（%d 次运行没有输出或没有 t/s）：先查 PATH 里的 mingw64、"
                  "二进制与被测文件是否就位。空输出会让所有格子'完全一致'，这才是最危险的假绿。"
                  % len(bad_runs))
    elif R1 is False:
        verdict = "FAIL"
        action = "输出分叉优先于吞吐：先定位哪一对 cell 的 text_sha 不同，再谈性能。"
    elif R4_text is False:
        verdict = "FAIL"
        action = ("同一格暖态与冷态输出不同（%s vs %s）：输出成了缓存状态的函数，"
                  "前面所有等价都是'刚好在内存里'的巧合。先修这一条，别的结论全部作废。"
                  % (cold.get("sha_warm"), cold.get("sha_cold")))
    elif R3 is False and not cfg_aligned:
        verdict = "FAIL"
        action = ("两腿观测条件不同（batch/threads 不一致），这个 gap 不能当量化结论："
                  "先把两条腿的参数钉成同一组再重跑。")
    elif R3 is False:
        verdict = "FAIL"
        action = ("PPL 偏离 %.3f%%（阈 %.3f%%），最差的是 %s：先查该格的 repack 是否被打开、"
                  "slot bank 是否与非流式一致，再查浮点归约是否换了路径。"
                  % (gap * 100, tol_ppl * 100, ppl.get("worst_cell") or "?"))
    elif ppl_noisy:
        verdict = "UNCERTAIN"
        action = ("PPL 腿自身极差 %.3f%% 已超过阈 %.3f%%：这一对 median 相等是噪声，不是等价，"
                  "加 reps 或换独占机器后重跑。" % (ppl_spread * 100, tol_ppl * 100))
    elif not R2:
        verdict = "UNCERTAIN"
        action = ("提高 reps 或换独占机器后重跑：%s 的自重复性超出 ±%d%%。"
                  "在此之前这些格子的 t/s 只能报区间，不能进结论。"
                  % (", ".join(bad), int(tolerance * 100)))
    elif R3 is None:
        verdict = "PARTIAL"
        action = ("只跑了生成腿（--no-ppl）：R1/R2 通过，但量化等价没有验，"
                  "这个 PASS 不能当'正确性已闭环'引用。")
    else:
        verdict = "PASS"
        action = "R1/R2/R3 均通过，本轮的 t/s、MiB/token 与 PPL 可以作为同产物证据引用。"
        if storage_bound:
            action += (" 但冷/暖比 %.3f 低于阈 %.2f：--cold 这一趟量的是'盘受限'这个另一个对象，"
                       "它的 t/s 不能与常驻口径并排引用，引用时必须成对给出 warm/cold。"
                       % (cold.get("ratio"), tol_cold))
        if cold_valid is False:
            action += (" R4 比值 %.3f 不作判据：%s。此工况下只能报 pread ms/token 与等效带宽，"
                       "冷/暖二分请勿引用。" % (cold.get("ratio"), cold.get("reason")))

    S = {"instrument_ok": R0,
         "identical_text": R1, "text_sha": sorted(shas),
         "cells_repeatable": R2, "cells_out_of_tolerance": bad,
         "warmup_passes": len([r for r in runs if r.get("warmup")]),
         "rep_medians": _rep_medians(measured),
         "ppl_gap": gap, "ppl_equal": R3,
         "ppl_spread": ppl_spread, "ppl_cfg_aligned": cfg_aligned,
         "ppl_reps": ppl.get("reps"),
         "ppl": {"resident": ppl.get("resident"), "les_c48": ppl.get("les_c48"),
                 "les_all_cells": ppl.get("les"), "gaps": ppl.get("gaps"),
                 "worst_cell": ppl.get("worst_cell")},
         "ppl_cfg": ppl.get("cfg"),
         "cold_ratio": cold.get("ratio"), "cold_warm": cold.get("warm"),
         "cold_cold": cold.get("cold"), "cold_cell": cold.get("cell"),
         "cold_same_text": R4_text, "storage_bound": storage_bound,
         "cold_valid": cold_valid,
         "cold_available_gib": cold.get("available_gib"), "cold_reason": cold.get("reason"),
         "tps_by_cell": {k: v["median"] for k, v in cells.items()},
         "worst_spread": max([v["spread"] for v in cells.values()] or [0.0])}
    return cells, S, verdict, action


def selftest(tolerance, tol_ppl=0.001):
    """Feed synthetic runs through the verdict logic: the gate needs its own regression cases."""
    def mk(sha, tps_by_cell):
        out = []
        for name, _, _ in CELLS:
            for v in tps_by_cell[name]:
                out.append({"cell": name, "tps": v, "mib_per_tok": 0.0,
                            "text_sha": sha, "rep": 1})
        return out

    clean = {"c32-nopf": [5.0, 5.1], "c48-nopf": [5.2, 5.2],
             "c32-pf16": [5.3, 5.4], "c48-pf16": [6.0, 6.1]}
    noisy = {"c32-nopf": [1.9, 5.6], "c48-nopf": [4.0, 4.1],
             "c32-pf16": [3.0, 3.1], "c48-pf16": [4.3, 4.4]}

    cases = [
        ("clean", "aaaa", clean, {"resident": 1.8184, "les_c48": 1.8184, "gap": 0.0}, "PASS"),
        ("noisy", "aaaa", noisy, {"resident": 1.8184, "les_c48": 1.8184, "gap": 0.0}, "UNCERTAIN"),
        ("diverged", "aaaa", clean, {"resident": 1.8184, "les_c48": 1.8184, "gap": 0.0}, "FAIL"),
        ("ppl-drift", "aaaa", clean,
         {"resident": 1.8184, "les_c48": 1.8419, "gap": 0.0129}, "FAIL"),
        # a matching pair whose own repeats disagree proves nothing
        ("ppl-noisy", "aaaa", clean,
         {"resident": 1.8184, "les_c48": 1.8184, "gap": 0.0,
          "spread_resident": 0.0, "spread_les": 0.004}, "UNCERTAIN"),
        # gap caused by running the two legs with different batch
        ("ppl-cfg", "aaaa", clean,
         {"resident": 1.8184, "les_c48": 1.8439, "gap": 0.0140,
          "cfg_aligned": False}, "FAIL"),
        # a dead instrument looks perfectly repeatable: empty text in, same sha out
        ("dead", "e3b0c44298fc1c14", clean, {"resident": 1.8184, "les_c48": 1.8184,
                                             "gap": 0.0}, "FAIL"),
        # generation leg only: nothing quantised was checked
        ("half", "aaaa", clean, None, "PARTIAL"),
    ]
    ok = True
    for label, sha, tps, ppl, want in cases:
        runs = mk(sha, tps)
        if label == "diverged":
            runs[-1]["text_sha"] = "bbbb"
        if label == "dead":
            for r in runs:
                r["ok"] = False
        _, S, verdict, _ = aggregate(runs, tolerance, ppl, tol_ppl)
        mark = "ok" if verdict == want else "MISMATCH"
        ok = ok and verdict == want
        print("selftest %-10s -> %-9s (want %-9s) %s" % (label, verdict, want, mark))

    # R4 cases: a cache-dependent output outranks everything; a low ratio only switches口径.
    cold_ok = {"cell": "c48-nopf", "warm": 6.4, "cold": 4.4, "ratio": 0.688,
               "sha_warm": "aaaa", "sha_cold": "aaaa", "same_text": True, "valid": True}
    cold_slow = dict(cold_ok, cold=1.0, ratio=0.16)          # mimics the SATA HDD
    cold_diff = dict(cold_ok, sha_cold="bbbb", same_text=False)
    # memory pressure: "warm" and "cold" stop being states, so the ratio must not decide anything
    cold_thrash = dict(cold_ok, cold=2.4, ratio=3.75, valid=False,
                       available_gib=6.2, reason="可用内存 6.2 GiB < 1.5 × 常驻 8.5 GiB")
    for label, cold, want, want_sb in [
            ("cold-ok", cold_ok, "PASS", False),
            ("cold-slow", cold_slow, "PASS", True),
            ("cold-flip", cold_diff, "FAIL", None),
            ("cold-thrash", cold_thrash, "PASS", None)]:
        runs = mk("aaaa", clean)
        _, S, verdict, act = aggregate(runs, tolerance,
                                       {"resident": 1.8184, "les_c48": 1.8184, "gap": 0.0},
                                       tol_ppl, cold=cold)
        good = verdict == want and (want_sb is None or S["storage_bound"] == want_sb)
        ok = ok and good
        print("selftest %-10s -> %-9s (want %-9s) storage_bound=%s %s"
              % (label, verdict, want, S["storage_bound"], "ok" if good else "MISMATCH"))
    return 0 if ok else 4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--warmup", type=int, default=1,
                    help="discarded warm-up pass per cell before the measured reps (default 1)")
    ap.add_argument("--tolerance", type=float, default=0.25,
                    help="max (max-min)/median of a cell's own t/s before 噪声淹没")
    ap.add_argument("--selftest", action="store_true",
                    help="exercise the verdict logic on synthetic runs, no CLI calls")
    ap.add_argument("--no-ppl", action="store_true",
                    help="skip the teacher-forcing leg (R3); verdict then loses its quantitative half")
    ap.add_argument("--ppl-tol", type=float, default=0.001,
                    help="allowed relative PPL gap between streamed and resident, default 0.1%%")
    ap.add_argument("--ppl-reps", type=int, default=2,
                    help="repeats per PPL leg; each leg reports median plus its own spread")
    ap.add_argument("--ppl-cells", default="",
                    help="comma list of cells for the PPL leg (default: all four); fewer cells = faster, narrower claim")
    ap.add_argument("--ppl-text", default="",
                    help="evaluation text for R3; empty = the legacy repeated-sentence file "
                         "(a degenerate exam: PPL collapses to 1.0 once repetition is learned)")
    ap.add_argument("--cold", default="",
                    help="cell name for an extra R4 warm/cold pair (e.g. c48-nopf); empty = skip")
    ap.add_argument("--cold-flush-gib", type=int, default=20,
                    help="bytes written through the file cache to evict the standby list")
    ap.add_argument("--cold-tol", type=float, default=0.35,
                    help="cold/warm ratio below which the run is storage-bound (default 0.35)")
    a = ap.parse_args()

    if a.selftest:
        return selftest(a.tolerance, a.ppl_tol)

    os.makedirs(OUT, exist_ok=True)
    os.makedirs(A.OUT, exist_ok=True)
    os.environ["PATH"] = MINGW + ";" + os.environ.get("PATH", "")
    pre = preflight()
    if not pre["ok"]:
        print("preflight FAILED: %s -> %s" % (pre["rc"], pre["head"]))
        print("不写报告：装置没起来时任何数字都是假的。")
        return 5
    print("preflight ok: %s" % pre["head"], flush=True)
    O = stamp_object(a.n, a.reps)
    O["preflight"] = pre

    runs = []
    t0 = time.time()
    # A discarded warm-up pass per cell: the first run of a session pays page-cache filling
    # and write-back draining. Its text still has to match (R1), its t/s never gets quoted.
    for k in range(max(0, a.warmup)):
        for name, cap, pf in abba(CELLS, 1):
            m = run_cell(cap, pf, a.n, "ts_warm%d_%s" % (k + 1, name))
            m.update({"cell": name, "cap": cap, "pf": pf, "rep": 0, "warmup": True})
            runs.append(m)
            print("warmup   %-10s tps=%5.2f  sha=%s" % (name, m["tps"], m["text_sha"]), flush=True)

    for i, (name, cap, pf) in enumerate(abba(CELLS, a.reps)):
        tag = "ts_%s_r%d" % (name, i // len(CELLS) + 1)
        m = run_cell(cap, pf, a.n, tag)
        m.update({"cell": name, "cap": cap, "pf": pf, "rep": i // len(CELLS) + 1})
        runs.append(m)
        print("%-10s rep%d  tps=%5.2f  MiB/tok=%6.1f  sha=%s" %
              (name, m["rep"], m["tps"], m["mib_per_tok"], m["text_sha"]), flush=True)

    cells_sel = CELLS
    if a.ppl_cells:
        want = [s.strip() for s in a.ppl_cells.split(",") if s.strip()]
        cells_sel = [c for c in CELLS if c[0] in want]
        if not cells_sel:
            print("--ppl-cells 里没有一个名字能对上：%s" % want)
            return 6
        print("PPL 覆盖：%s（共 %d 格）" % ([c[0] for c in cells_sel], len(cells_sel)), flush=True)
    ppl = None if a.no_ppl else ppl_legs(a.ppl_reps, cells_sel, a.ppl_text)
    if ppl:
        ppl["coverage"] = [c[0] for c in cells_sel]
        ppl["coverage_full"] = len(cells_sel) == len(CELLS)
        print("PPL  resident=%s  legs=%s" % (ppl["resident"], json.dumps(ppl["les"])), flush=True)
        print("     gaps=%s  worst=%s  reps=%d  spread=%.3f%%  cfg_aligned=%s" %
              (json.dumps({k: None if v is None else round(v * 100, 4)
                           for k, v in ppl["gaps"].items()}),
               ppl["worst_cell"], ppl["reps"],
               max(ppl["spread_resident"], ppl["spread_les"]) * 100, ppl["cfg_aligned"]), flush=True)

    cold = None
    if a.cold:
        names = [c[0] for c in CELLS]
        if a.cold not in names:
            print("--cold 的名字对不上：%s（可选 %s）" % (a.cold, names))
            return 6
        cold = cold_leg(a.cold, a.n, a.cold_flush_gib)
        print("R4 %-10s warm=%5.2f cold=%5.2f ratio=%.3f flush=%4.1fs same_text=%s" %
              (cold["cell"], cold["warm"], cold["cold"], cold["ratio"],
               cold["flush_s"], cold["same_text"]), flush=True)

    cells, S, verdict, action = aggregate(runs, a.tolerance, ppl, a.ppl_tol, cold, a.cold_tol)

    rep = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"),
           "wall_seconds": round(time.time() - t0, 1),
           "theta": {"tolerance_spread": a.tolerance,
                     "tolerance_ppl_gap": a.ppl_tol,
                     "tolerance_cold_ratio": a.cold_tol,
                     "rules": ["R1 identical text across all cells",
                               "R2 per-cell spread <= theta",
                               "R3 |median PPL_les - median PPL_resident| / median <= theta_ppl",
                               "R3b each PPL leg's own spread <= theta_ppl, else UNCERTAIN",
                               "R3c both legs must share batch/threads, else FAIL is not a quantitative claim",
                               "R4 same cell warm vs post-flush must emit the same text; ratio < theta_cold marks the run storage-bound"]},
           "O_object": O, "M_measurements": runs, "M_ppl": ppl, "M_cold": cold, "S_state": S,
           "G_verdict": verdict, "F_feedback": action}

    path = os.path.join(OUT, "ts_gate_%s.json" % time.strftime("%Y%m%d_%H%M%S"))
    json.dump(rep, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    print("\nS = %s" % json.dumps(S, ensure_ascii=False))
    print("verdict: %s  -> %s" % (verdict, path))
    print("F: %s" % action)
    return {"PASS": 0, "FAIL": 2, "UNCERTAIN": 3, "PARTIAL": 4}[verdict]


if __name__ == "__main__":
    sys.exit(main())

