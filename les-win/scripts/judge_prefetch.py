#!/usr/bin/env python
"""The adaptive-prefetch criterion, as code, checked against every condition we measured.

Chapter 5 of the proposal states the rule in prose:

    t_io  = bytes_per_token / anchor_bandwidth     (random 2 MiB, QD = pread threads)
    ratio = t_io / (1 / resident_tps)
    if ratio > 10 and available_mem < 1.5 * resident_bytes:  prefetch off
    elif ratio > 10:                                          prefetch on  (small gain)
    else:                                                     prefetch on  (tighter memory, wider gain)

A rule that only exists in prose cannot be regression-tested, so this file is the rule and the
table of conditions it was checked against. Each row carries what was actually measured, so a
future change to the rule breaks the table instead of the argument.

Usage: python judge_prefetch.py                     # verify against the recorded conditions
       python judge_prefetch.py --bw 414 --bytes 520 --resident-tps 7.5 --available 20
"""
import argparse

RESIDENT_GIB = 8.48                       # resident model + LES slot table
RATIO_KNEE = 10.0                         # conservative; ends measured at 5.5x and 45x

# name, MiB/token, anchor MiB/s, resident t/s, available GiB, measured prefetch outcome
CONDITIONS = [
    ("HDD 111MB/s 冷", 644.0, 111.0, 7.5, 20.0, "0.80 vs 0.80：中性（不是负收益）"),
    ("HDD 111MB/s + hold12", 644.0, 111.0, 7.5, 7.0, "0.50→0.20（−60%）：该关"),
    ("NVMe 热 cap48", 520.3, 895.0, 7.5, 20.0, "+1%（cap48 上消失）"),
    ("NVMe 热 cap32", 643.7, 895.0, 7.5, 20.0, "+28%"),
    ("NVMe 争抢 50%", 643.7, 1024.0, 7.5, 20.0, "+113%（单扫，ABBA 未复测）"),
    ("NVMe 争抢 100%", 643.7, 274.0, 7.5, 20.0, "+10%（ABBA：2.5/2.0→1.8/1.9）"),
    ("NVMe 冷态", 643.7, 414.0, 7.5, 20.0, "不显著（3.8 对 4.0）"),
    ("NVMe + hold12（cap48，同宽度对照）", 520.3, 1145.0, 7.5, 7.0,
     "中位 −34%，且预取臂 1.5~4.9 t/s（极差 131%）→ 不稳定，该关"),
]


def decide(bytes_per_tok, bw_MiBps, resident_tps, available_gib, resident_gib=RESIDENT_GIB):
    t_io = bytes_per_tok / bw_MiBps
    t_compute = 1.0 / resident_tps
    ratio = t_io / t_compute
    tight = available_gib < 1.5 * resident_gib
    # Memory is the gate, bandwidth only the second opinion. This ordering is an amendment:
    # the first version let a fast disk keep prefetch on under memory pressure, and that cell
    # (NVMe + hold 12 GiB, same cap on both sides) measured -34% median with the prefetch arm
    # swinging 1.5~4.9 t/s. Extra reads cannot be cashed in when the cache cannot hold them.
    if tight:
        return ratio, "off", ("内存紧（可用 %.1f < 1.5×常驻 %.1f GiB）：关预取，只留 LRU 窗口；"
                              "读盘仅 %.1f× 计算也不改变这条" % (available_gib, resident_gib, ratio))
    if ratio > RATIO_KNEE:
        return ratio, "on", "读盘 %.1f× 计算但内存够：开预取，收益 +10%% 量级" % ratio
    return ratio, "on", "读盘仅 %.1f× 计算、内存够：开预取；窗口越窄收益越大" % ratio


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bytes", type=float, default=None, help="MiB read per token")
    ap.add_argument("--bw", type=float, default=None, help="anchor MiB/s")
    ap.add_argument("--resident-tps", type=float, default=7.5)
    ap.add_argument("--available", type=float, default=20.0)
    a = ap.parse_args()

    if a.bytes and a.bw:
        ratio, act, why = decide(a.bytes, a.bw, a.resident_tps, a.available)
        print("ratio=%.1f  action=%s\n%s" % (ratio, act, why))
        return 0

    print("%-22s %7s %6s %-5s %-6s %s" % ("condition", "ratio", "knob", "tight", "decide", "measured"))
    bad = 0
    for name, byt, bw, tps, avail, meas in CONDITIONS:
        ratio, act, why = decide(byt, bw, tps, avail)
        tight = avail < 1.5 * RESIDENT_GIB
        # the rule can only be wrong in one direction: it says "off" where the device measured a gain
        wrong = act == "off" and ("+" in meas and "−" not in meas)
        bad += wrong
        print("%-22s %7.1f %6s %-5s %-6s %s%s"
              % (name, ratio, "%.0fx" % (ratio / RATIO_KNEE), "yes" if tight else "no",
                 act, meas, "  <-- MISMATCH" if wrong else ""))
    print("\nmismatches=%d/%d" % (bad, len(CONDITIONS)))
    return 0 if bad == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
