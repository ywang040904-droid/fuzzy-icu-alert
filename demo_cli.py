#!/usr/bin/env python3
"""
LIVE DEMO for the 1-minute YouTube video
========================================
Single-patient, fully explainable fuzzy inference:
    HR / SpO2  ->  fuzzification  ->  9 IF-THEN rules  ->  centroid
    ->  No Alert / Warning / Critical  ->  compare with hard-threshold monitor

This file reuses the EXACT functions of fuzzy_icu_alert.py (loaded from its
source, without running the 1000-patient experiment or regenerating figures),
so every number shown on screen matches results.json / the PPT report.

Usage
-----
  python demo_cli.py                      # interactive, defaults HR=100 SpO2=88
  python demo_cli.py --hr 100 --sp 88    # one-shot, best for screen recording
  python demo_cli.py --cases             # 4 scripted cases, good for a 60 s demo

Recommended recording flow (60 s):
  0-08 s  python demo_cli.py --hr 100 --sp 88   (LN05 p.17 worked example)
  08-30 s read the fired rule + centroid score 1.649 -> Critical
  30-45 s python demo_cli.py --hr 78 --sp 91        (smooth border case)
  45-58 s show fig4_performance.png and state the two headline numbers
  58-60 s point to the links on the last PPT slide
"""
import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SRC = (HERE / "fuzzy_icu_alert.py").read_text(encoding="utf-8")
# Load only the model definitions; skip the cohort / experiment / plotting part.
core = SRC[SRC.index("def left_shoulder"):SRC.index("# 2. Synthetic simulated cohort")]
ns = {"np": np, "product": product}
exec(compile(core, "fuzzy_icu_alert_core", "exec"), ns)

fuzzy_scores = ns["fuzzy_scores"]
decide = ns["decide"]
crisp_baseline = ns["crisp_baseline"]
hr_memberships = ns["hr_memberships"]
sp_memberships = ns["sp_memberships"]
RULES = ns["RULES"]
RULE_PAIRS = ns["RULE_PAIRS"]
HR_SETS, SP_SETS, OUT_SETS = ns["HR_SETS"], ns["SP_SETS"], ns["OUT_SETS"]

CFG = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
T1, T2 = CFG["calibration"]["t1"], CFG["calibration"]["t2"]

LINE = "=" * 68


def run_case(hr, sp, verbose=True):
    print(LINE)
    print(" FUZZY LOGIC AUTO-ALERT  |  single-patient live inference")
    print(" BME6145 Final Project   |  Mamdani min/max + centroid")
    print(LINE)
    print(f" INPUT     HR = {hr:.0f} bpm    SpO2 = {sp:.0f} %")

    mh = hr_memberships(np.array([hr]))[0]
    ms = sp_memberships(np.array([sp]))[0]
    print("\n [1] FUZZIFICATION  (membership degree, 0 to 1)")
    print("     HR    " + "  ".join(f"{lab}={v:.3f}" for lab, v in zip(HR_SETS, mh)))
    print("     SpO2  " + "  ".join(f"{lab}={v:.3f}" for lab, v in zip(SP_SETS, ms)))

    score, agg, fire = fuzzy_scores(hr, sp, return_detail=True)
    score = float(score[0])
    fired = [(f"R{i+1}", p, RULES[p], float(w))
             for i, (p, w) in enumerate(zip(RULE_PAIRS, fire[0])) if w > 1e-6]

    print("\n [2] RULE BASE  (9 IF-THEN rules, Mamdani min-AND)")
    for i, (p, w) in enumerate(zip(RULE_PAIRS, fire[0])):
        mark = "  <== FIRED" if w > 1e-6 else ""
        print(f"     R{i+1}  IF HR={p[0]:<6} AND SpO2={p[1]:<6} "
              f"-> {RULES[p]:<9} w={w:.4f}{mark}")

    level = OUT_SETS[int(decide(np.array([score]), T1, T2)[0])]
    print("\n [3] DEFUZZIFICATION  (centroid of the aggregated fuzzy set)")
    print(f"     alert score = {score:.3f}   "
          f"(0 = No Alert, 1 = Warning, 2 = Critical)")
    print(f"     calibrated decision thresholds: t1 = {T1}, t2 = {T2}")

    print("\n [4] AUTOMATED OUTPUT  ->  nurse dashboard + event log")
    print(f"     >>> {level.upper()} ALERT")
    if fired:
        print("     traceable to: " + ", ".join(
            f"{r} (HR={p[0]}+SpO2={p[1]}, w={w:.3f}) -> {o}"
            for r, p, o, w in fired))
    else:
        print("     traceable to: no rule fired (score defaults to 1.0)")

    base = int(crisp_baseline(np.array([hr]), np.array([sp]))[0])
    print("\n [5] EXISTING HARD-THRESHOLD MONITOR  (for comparison)")
    print("     crisp cut-offs: SpO2<90 or HR>120 or HR<50 -> Critical")
    print(f"     >>> {OUT_SETS[base].upper()}")
    if verbose:
        print("\n     Fuzzy grades severity in DEGREES at the borders;")
        print("     the crisp monitor only sees a binary yes/no.\n")
    return level


def main():
    ap = argparse.ArgumentParser(description="Fuzzy ICU auto-alert live demo")
    ap.add_argument("--hr", type=float, default=None, help="heart rate in bpm")
    ap.add_argument("--sp", type=float, default=None, help="SpO2 in percent")
    ap.add_argument("--cases", action="store_true",
                    help="run 4 scripted cases back to back")
    a = ap.parse_args()

    if a.cases:
        for hr, sp in [(100, 88), (78, 91), (72, 97), (126, 86)]:
            run_case(hr, sp, verbose=False)
        return

    if a.hr is not None and a.sp is not None:
        run_case(a.hr, a.sp)
        return

    print("Press ENTER to accept the LN05 p.17 worked example (HR=100, SpO2=88).")
    try:
        hr = float(input(" HR (bpm) [100]: ").strip() or 100)
        sp = float(input(" SpO2 (%)  [88]: ").strip() or 88)
    except (EOFError, ValueError):
        hr, sp = 100.0, 88.0
    run_case(hr, sp)


if __name__ == "__main__":
    main()
