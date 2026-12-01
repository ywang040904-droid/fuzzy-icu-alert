# ============================================================
# Fuzzy ICU Auto-Alert  |  Colab ONE-CELL demo (self-contained)
# Paste ALL of this into ONE cell, then press Shift+Enter.
# No files to upload, no pip install beyond numpy (Colab has it).
# Numbers are identical to the PPT report / results.json.
# ============================================================
import numpy as np
from itertools import product

T1, T2 = 0.95, 1.2          # calibrated on 300 cases, from results.json

def left_shoulder(x, b, c):
    """1 for x <= b, linearly falls to 0 at x = c."""
    x = np.asarray(x, dtype=float)
    return np.where(x <= b, 1.0, np.where(x >= c, 0.0, (c - x) / (c - b)))


def right_shoulder(x, a, b):
    """0 for x <= a, linearly rises to 1 at x = b, saturates afterwards."""
    x = np.asarray(x, dtype=float)
    return np.where(x <= a, 0.0, np.where(x >= b, 1.0, (x - a) / (b - a)))


def triangle(x, a, b, c):
    """Triangular membership, peak at b, zero at a and c."""
    x = np.asarray(x, dtype=float)
    return np.maximum(0.0, np.minimum((x - a) / (b - a), (c - x) / (c - b)))


HR_SETS = ["Low", "Normal", "High"]
SP_SETS = ["Low", "Medium", "High"]
OUT_SETS = ["No Alert", "Warning", "Critical"]


def hr_memberships(hr):
    # Extended from LN05 p.17 (Low peak 50, Normal peak 75, High peak 110):
    # shoulder functions are widened so that adjacent sets overlap and the
    # universe is fully covered (no "all memberships = 0" dead zone).
    return np.stack([left_shoulder(hr, 50, 65),
                     triangle(hr, 55, 75, 95),
                     right_shoulder(hr, 85, 110)], axis=-1)


def sp_memberships(sp):
    # Extended from LN05 p.17 (Low peak 85, Medium peak 92, High peak 98).
    return np.stack([left_shoulder(sp, 85, 92),
                     triangle(sp, 88, 93, 97),
                     right_shoulder(sp, 94, 99)], axis=-1)


S_GRID = np.linspace(0.0, 2.0, 401)          # universe of the alert score
OUT_MF = np.stack([left_shoulder(S_GRID, 0.25, 0.85),
                   triangle(S_GRID, 0.45, 1.00, 1.55),
                   right_shoulder(S_GRID, 1.15, 1.70)], axis=0)  # (3, 401)

# 9 rules: (HR set, SpO2 set) -> consequent alert level
RULES = {
    ("Low",    "Low"):    "Critical",
    ("Low",    "Medium"): "Warning",
    ("Low",    "High"):   "Warning",
    ("Normal", "Low"):    "Critical",
    ("Normal", "Medium"): "Warning",
    ("Normal", "High"):   "No Alert",
    ("High",   "Low"):    "Critical",
    ("High",   "Medium"): "Critical",
    ("High",   "High"):   "Warning",
}
RULE_PAIRS = [(HR_SETS[i], SP_SETS[j]) for i, j in product(range(3), range(3))]
RULE_OUT_IDX = np.array([OUT_SETS.index(RULES[p]) for p in RULE_PAIRS])


def fuzzy_scores(hr, sp, return_detail=False):
    """Mamdani min-AND / max-OR / centroid. Works on scalars or arrays."""
    hr = np.atleast_1d(np.asarray(hr, dtype=float))
    sp = np.atleast_1d(np.asarray(sp, dtype=float))
    n = hr.size
    scores = np.empty(n)
    agg_all, fire_all = [], []
    for start in range(0, n, 512):          # chunked to keep memory small
        h = hr[start:start + 512]
        s = sp[start:start + 512]
        mh = hr_memberships(h)             # (m,3)
        ms = sp_memberships(s)             # (m,3)
        w = np.minimum(mh[:, :, None], ms[:, None, :]).reshape(-1, 9)  # (m,9)
        clipped = np.minimum(w[:, :, None],
                             OUT_MF[RULE_OUT_IDX][None, :, :])         # (m,9,401)
        agg = clipped.max(axis=1)                                       # (m,401)
        denom = agg.sum(axis=1)
        scores[start:start + 512] = np.divide(
            agg @ S_GRID, denom, out=np.full(denom.shape, 1.0),
            where=denom > 1e-12)
        if return_detail:
            agg_all.append(agg)
            fire_all.append(w)
    if return_detail:
        return scores, np.concatenate(agg_all, axis=0), np.concatenate(fire_all, axis=0)
    return scores


def decide(score, t1, t2):
    return np.digitize(score, [t1, t2]).astype(int)   # 0 / 1 / 2


def crisp_baseline(hr, sp):
    """Conventional hard-threshold monitor (the existing practice)."""
    hr = np.asarray(hr, dtype=float)
    sp = np.asarray(sp, dtype=float)
    out = np.zeros(hr.shape, dtype=int)
    out[(sp < 95) | (hr > 100) | (hr < 60)] = 1
    out[(sp < 90) | (hr > 120) | (hr < 50)] = 2
    return out


# ----------------------------------------------------------------------------

LINE = "=" * 68

def run_case(hr, sp):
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
    print(f"     alert score = {score:.3f}   (0 = No Alert, 1 = Warning, 2 = Critical)")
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
    print("\n     Fuzzy grades severity in DEGREES at the borders;")
    print("     the crisp monitor only sees a binary yes/no.\n")

# ---- Change these two lines for the second case in the video ----
print("### CASE 1  (worked case, PPT 03.1) ###")
run_case(100, 88)
print("### CASE 2  (border case) ###")
run_case(78, 91)
