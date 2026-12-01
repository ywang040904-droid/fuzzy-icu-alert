#!/usr/bin/env python3
"""
Fuzzy-Logic Automated ICU Patient Monitoring & Alerting
=======================================================
Course project: BME6145 Applied Artificial Intelligence for Biomedical
                and Healthcare Applications (CityUHK)
Selected algorithm (1 of 5 course tutorials): FUZZY LOGIC (LN04 + LN05,
Book Ch.4 + Ch.5). Automation target: replace manual, threshold-based
vital-sign watching with an explainable, always-on alert engine.

Pipeline
    Sensors -> preprocessing -> fuzzification -> 9-rule Mamdani base
    -> min/max inference -> centroid defuzzification -> 3-level auto alert

Everything runs on synthetic simulated vital signs only (no clinical data).
Run:  python fuzzy_icu_alert.py
Outputs: results.json + 5 PNG figures in the same folder.
"""

import json
from pathlib import Path
from itertools import product

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parent
SEED = 6145
rng = np.random.default_rng(SEED)

# ----------------------------------------------------------------------------
# 1. Membership functions (triangular / shoulder, per LN04 Ch.2 & LN05 p.17)
# ----------------------------------------------------------------------------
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
# 2. Synthetic simulated cohort + smooth clinical reference (ground truth)
# ----------------------------------------------------------------------------
def make_cohort(n, seed):
    r = np.random.default_rng(seed)
    hr = r.uniform(45, 135, n)
    sp = r.uniform(82, 100, n)
    # smooth latent deterioration: deviation from normal HR and O2 deficit
    hr_risk = np.clip((np.abs(hr - 75) - 15) / 30, 0, 1.5)
    o2_risk = np.clip((96 - sp) / 6, 0, 1.5)
    latent = 0.85 * hr_risk + 1.15 * o2_risk + r.normal(0, 0.06, n)
    truth = np.digitize(latent, [0.55, 1.15]).astype(int)  # 0/1/2 panel label
    return hr, sp, truth


def metrics(y_true, y_pred, positive=2):
    tp = int(np.sum((y_true == positive) & (y_pred == positive)))
    tn = int(np.sum((y_true != positive) & (y_pred != positive)))
    fp = int(np.sum((y_true != positive) & (y_pred == positive)))
    fn = int(np.sum((y_true == positive) & (y_pred != positive)))
    acc = (tp + tn) / max(1, tp + tn + fp + fn)
    sens = tp / max(1, tp + fn)
    spec = tn / max(1, tn + fp)
    prec = tp / max(1, tp + fp)
    f1 = 2 * prec * sens / max(1e-12, prec + sens)
    return dict(accuracy=acc, sensitivity=sens, specificity=spec,
                precision=prec, f1=f1, TP=tp, TN=tn, FP=fp, FN=fn)


# ----------------------------------------------------------------------------
# 3. Experiments
# ----------------------------------------------------------------------------
hr_all, sp_all, y_all = make_cohort(1000, SEED)
perm = rng.permutation(len(y_all))
cal_idx, tst_idx = perm[:300], perm[300:]
hr_cal, sp_cal, y_cal = hr_all[cal_idx], sp_all[cal_idx], y_all[cal_idx]
hr_tst, sp_tst, y_tst = hr_all[tst_idx], sp_all[tst_idx], y_all[tst_idx]
s_cal = fuzzy_scores(hr_cal, sp_cal)
s_tst = fuzzy_scores(hr_tst, sp_tst)

best = (-1, None, None)
for t1 in np.arange(0.45, 0.96, 0.05):
    for t2 in np.arange(1.05, 1.61, 0.05):
        a = np.mean(decide(s_cal, t1, t2) == y_cal)
        if a > best[0]:
            best = (a, round(float(t1), 2), round(float(t2), 2))
cal_acc, T1, T2 = best

pred_fuzzy = decide(s_tst, T1, T2)
pred_crisp = crisp_baseline(hr_tst, sp_tst)
m_fuzzy = metrics(y_tst, pred_fuzzy)
m_crisp = metrics(y_tst, pred_crisp)

boundary = ((sp_tst >= 90) & (sp_tst <= 95)) | ((hr_tst >= 95) & (hr_tst <= 105))
b_fuzzy = float(np.mean(pred_fuzzy[boundary] == y_tst[boundary]))
b_crisp = float(np.mean(pred_crisp[boundary] == y_tst[boundary]))
fa_fuzzy = float(np.mean((pred_fuzzy > 0) & (y_tst == 0)))
fa_crisp = float(np.mean((pred_crisp > 0) & (y_tst == 0)))
miss_fuzzy = float(np.mean((pred_fuzzy < 2) & (y_tst == 2)))
miss_crisp = float(np.mean((pred_crisp < 2) & (y_tst == 2)))

# Worked example taken directly from LN05 p.17: HR=100 bpm, SpO2=88%
ex_hr, ex_sp = 100.0, 88.0
ex_score, ex_agg, ex_fire = fuzzy_scores(ex_hr, ex_sp, return_detail=True)
ex_score = float(ex_score[0])
ex_level = OUT_SETS[int(decide(np.array([ex_score]), T1, T2)[0])]

# Alert decision surface
hr_axis = np.linspace(40, 140, 121)
sp_axis = np.linspace(80, 100, 121)
HH, SS = np.meshgrid(hr_axis, sp_axis)
surf = fuzzy_scores(HH.ravel(), SS.ravel()).reshape(HH.shape)
surf_level = decide(surf.ravel(), T1, T2).reshape(HH.shape)

results = {
    "algorithm": "Fuzzy Logic (Mamdani, centroid defuzzification)",
    "application": "Automated ICU patient monitoring & 3-level alerting",
    "selected_from": ["Neural Networks", "Fuzzy Logic", "Simulated Annealing",
                      "Genetic Algorithms", "Swarm Intelligence"],
    "cohort": {"total_n": 1000, "calibration_n": 300, "test_n": 700, "seed": SEED,
               "note": "Synthetic simulated vital signs; NOT clinical data."},
    "calibration": {"accuracy": float(cal_acc), "t1": T1, "t2": T2},
    "test_fuzzy": m_fuzzy, "test_crisp_baseline": m_crisp,
    "boundary_band": {"n": int(boundary.sum()),
                      "accuracy_fuzzy": b_fuzzy, "accuracy_crisp": b_crisp},
    "false_alarm_rate": {"fuzzy": fa_fuzzy, "crisp": fa_crisp},
    "critical_miss_rate": {"fuzzy": miss_fuzzy, "crisp": miss_crisp},
    "worked_example_LN05_p17": {"HR_bpm": ex_hr, "SpO2_pct": ex_sp,
                                "alert_score": ex_score, "alert_level": ex_level,
                                "rule_firing_strengths":
                                    {f"{p[0]}+{p[1]}": round(float(v), 4)
                                     for p, v in zip(RULE_PAIRS, ex_fire[0])}},
    "improvement_accuracy_pp": round(100 * (m_fuzzy["accuracy"] - m_crisp["accuracy"]), 2),
    "improvement_boundary_pp": round(100 * (b_fuzzy - b_crisp), 2),
}
(OUT / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

# ----------------------------------------------------------------------------
# 4. Figures
# ----------------------------------------------------------------------------
plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 150,
                     "font.family": "DejaVu Sans"})
# CityU maroon palette: three shades of red keep the three fuzzy sets distinct
# while the whole deck stays in one red tone.
C = ["#6B0F2A", "#BA1B4D", "#E8849F"]
RED_CMAP = LinearSegmentedColormap.from_list(
    "CityURed",
    ["#FFF7F8", "#F7D9E1", "#EEA8BE", "#D4547A", "#BA1B4D", "#7A1030", "#4A0E22"],
)

# (a) membership functions
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
x = np.linspace(40, 140, 400)
for k, lab in enumerate(HR_SETS):
    ax[0].plot(x, hr_memberships(x)[:, k], lw=2, color=C[k], label=lab)
ax[0].set(title="Input 1: Heart Rate (bpm)", xlabel="HR (bpm)", ylabel="membership")
x = np.linspace(80, 100, 400)
for k, lab in enumerate(SP_SETS):
    ax[1].plot(x, sp_memberships(x)[:, k], lw=2, color=C[k], label=lab)
ax[1].set(title="Input 2: SpO2 (%)", xlabel="SpO2 (%)", ylabel="membership")
for a in ax:
    a.legend(frameon=False); a.set_ylim(0, 1.05); a.grid(alpha=.25)
fig.suptitle("Fuzzification: triangular / shoulder membership functions (LN04 Ch.2)", y=1.02)
fig.tight_layout(); fig.savefig(OUT / "fig1_membership.png", bbox_inches="tight"); plt.close(fig)

# (b) alert decision surface
fig, ax = plt.subplots(figsize=(7.2, 4.6))
im = ax.contourf(HH, SS, surf, levels=24, cmap=RED_CMAP, alpha=.92)
ax.contour(HH, SS, surf_level, levels=[0.5, 1.5], colors=["#ffffff", "#ffffff"],
           linewidths=1.6, linestyles="--")
cb = fig.colorbar(im, ax=ax); cb.set_label("defuzzified alert score (0-2)")
ax.scatter([ex_hr], [ex_sp], marker="*", s=190, c="#FFFFFF",
           edgecolors="#4A0E22", linewidths=1.0, zorder=5)
ax.text(92, 80.6, "worked example HR=100, SpO2=88%",
        color="#FFFFFF", fontsize=8.5, weight="bold")
ax.set(xlabel="Heart Rate (bpm)", ylabel="SpO2 (%)",
       title="Automated alert surface: smooth transitions instead of hard cut-offs")
fig.tight_layout(); fig.savefig(OUT / "fig2_alert_surface.png", bbox_inches="tight"); plt.close(fig)

# (c) worked example: rule firing + centroid
fig, ax = plt.subplots(1, 2, figsize=(10.6, 3.7))
labels = [f"{p[0][:3]}/{p[1][:3]}" for p in RULE_PAIRS]
ax[0].bar(range(9), ex_fire[0], color=[C[0] if OUT_SETS[i] == "Critical" else
                                      C[1] if OUT_SETS[i] == "Warning" else C[2]
                                      for i in RULE_OUT_IDX])
ax[0].set(xticks=range(9), xticklabels=labels, ylim=(0, 1),
          ylabel="firing strength w = min(mu_HR, mu_SpO2)",
          title="9-rule inference (LN05 p.17 case)")
ax[0].tick_params(axis="x", rotation=45, labelsize=7); ax[0].grid(axis="y", alpha=.25)
for k, lab in enumerate(OUT_SETS):
    ax[1].plot(S_GRID, OUT_MF[k], lw=1.2, ls="--", color=C[k], label=lab)
ax[1].fill_between(S_GRID, 0, ex_agg[0], color="#BA1B4D", alpha=.30,
                   label="aggregated fuzzy set")
ax[1].axvline(ex_score, color="#6B0F2A", lw=2,
              label=f"centroid = {ex_score:.3f} -> {ex_level}")
ax[1].set(xlabel="alert score", ylabel="membership", xlim=(0, 2),
          title="Max aggregation + centroid defuzzification")
ax[1].legend(frameon=False, fontsize=7.5)
fig.tight_layout(); fig.savefig(OUT / "fig3_worked_example.png", bbox_inches="tight"); plt.close(fig)

# (d) performance comparison
keys = ["accuracy", "sensitivity", "specificity", "f1"]
names = ["Accuracy", "Sensitivity\n(Critical)", "Specificity", "F1 (Critical)"]
fv = [100 * m_fuzzy[k] for k in keys]
cv = [100 * m_crisp[k] for k in keys]
fig, ax = plt.subplots(1, 2, figsize=(10.6, 3.9), gridspec_kw={"width_ratios": [1.5, 1]})
xi = np.arange(4); w = .36
ax[0].bar(xi - w/2, cv, w, label="Hard-threshold baseline", color="#C9B6BB")
ax[0].bar(xi + w/2, fv, w, label="Fuzzy auto-alert", color="#BA1B4D")
ax[0].set(xticks=xi, xticklabels=names, ylim=(0, 105), ylabel="%",
          title="Test set (n=700): fuzzy vs existing hard thresholds")
ax[0].legend(frameon=False, fontsize=8); ax[0].grid(axis="y", alpha=.25)
for i, (a, b) in enumerate(zip(cv, fv)):
    ax[0].text(i - w/2, a + 1.5, f"{a:.1f}", ha="center", fontsize=7.5)
    ax[0].text(i + w/2, b + 1.5, f"{b:.1f}", ha="center", fontsize=7.5, color="#6B0F2A")
pairs = [("Boundary\naccuracy", 100*b_crisp, 100*b_fuzzy),
         ("False alarms", 100*fa_crisp, 100*fa_fuzzy),
         ("Critical\nmisses", 100*miss_crisp, 100*miss_fuzzy)]
xi = np.arange(3)
ax[1].bar(xi - w/2, [p[1] for p in pairs], w, color="#C9B6BB", label="crisp")
ax[1].bar(xi + w/2, [p[2] for p in pairs], w, color="#BA1B4D", label="fuzzy")
ax[1].set(xticks=xi, xticklabels=[p[0] for p in pairs], ylim=(0, 85), ylabel="%",
          title="Boundary band & safety")
ax[1].legend(frameon=False, fontsize=8); ax[1].grid(axis="y", alpha=.25)
fig.tight_layout(); fig.savefig(OUT / "fig4_performance.png", bbox_inches="tight"); plt.close(fig)

# (e) system architecture
fig, ax = plt.subplots(figsize=(11, 3.0))
ax.set_xlim(0, 11); ax.set_ylim(0, 3); ax.axis("off")
boxes = [("Bedside sensors\nHR / SpO2", "#FBEFF2"),
         ("Pre-processing\nrange check + 1 s window", "#F7DCE3"),
         ("Fuzzification\n3 + 3 membership sets", "#F0C4D1"),
         ("Rule base\n9 IF-THEN rules", "#E5A2B8"),
         ("Inference\nmin / max (Mamdani)", "#D4708F"),
         ("Defuzzification\ncentroid -> score", "#BA1B4D"),
         ("Auto alert\nNo / Warning / Critical", "#7A1030")]
xs = np.linspace(0.15, 9.55, 7)
for i, (txt, col) in enumerate(boxes):
    ax.add_patch(FancyBboxPatch((xs[i], 1.05), 1.25, 0.95,
                                boxstyle="round,pad=0.02,rounding_size=0.06",
                                facecolor=col, edgecolor="#6B0F2A", lw=1.1))
    ax.text(xs[i] + .625, 1.525, txt, ha="center", va="center", fontsize=7.4,
            color="#4A0E22" if i < 5 else "#FFFFFF")
    if i < 6:
        ax.annotate("", xy=(xs[i+1] - .04, 1.525), xytext=(xs[i] + 1.29, 1.525),
                    arrowprops=dict(arrowstyle="->", color="#BA1B4D", lw=1.4))
ax.text(5.4, 2.45, "Explainable, always-on automation loop (no manual threshold watching)",
        ha="center", fontsize=10.5, weight="bold", color="#6B0F2A")
ax.text(5.4, 0.45, "Output -> nurse dashboard + event log; every alert traceable to fired rules",
        ha="center", fontsize=8.5, color="#8A4A5C")
fig.tight_layout(); fig.savefig(OUT / "fig5_architecture.png", bbox_inches="tight"); plt.close(fig)

print(json.dumps(results, indent=2))
print("\nFigures written to:", OUT)
