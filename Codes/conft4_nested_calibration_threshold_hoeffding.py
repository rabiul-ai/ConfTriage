"""
Md Rabiul Islam, ECEN, TAMU
conft4_nested_calibration_threshold_hoeffding.py

Same analysis as triage4_nested_calibration_threshold_hoeffding.py, now on the
merged Certain_Net + Gemini predictions (Certain_Gemin_GeminiPlatt_preds.xlsx)
with PATIENT-WISE folds.

Folds: the 'platt_fold' column of the input file (patient-wise 5-fold CV,
StratifiedGroupKFold, random_state = 63). These are the same patient-wise
folds used for Certain_Net training, so no patient appears in two folds.

For every outer iteration i (test fold = i, calibration fold = (i+1) mod 5):
    1. Fit Platt (A, B) on the calibration fold only (raw Gemini probability).
    2. Apply (A, B) to the calibration fold and to the test fold.
    3. Sweep tau on the CALIBRATION fold only and select tau_i by the
       pre-registered rule:
           tau_i = min { tau : F1_cal(tau) >= max_tau F1_cal(tau) - EPS }
       (smallest tau = largest LLM coverage within EPS of the best F1).
    4. Apply (A, B, tau_i) once to the TEST fold -> final metrics.
    5. Hoeffding bound on the test fold. Because tau_i and (A, B) never
       see the test fold, the fixed-threshold bound of Theorem 1 is valid.

Extra analyses produced:
    - per-fold tau_i (stability of the threshold)
    - EPS sensitivity (0.005, 0.01, 0.02)
    - raw verbalized confidence vs Platt (same nested protocol)
    - pooled descriptive tau sweep (NOT used for selection)
    - Clopper-Pearson CIs for error and false-negative rate (clinical view)

Input : Certain_Gemin_GeminiPlatt_preds.xlsx (output of conft3)
Output: code outputs/conft4_nested_calibration_threshold_hoeffding, all files start with 'nested_'.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from scipy.stats import beta
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, f1_score, recall_score,
    confusion_matrix, roc_auc_score, brier_score_loss
)

# =====================================================
# CONFIG
# =====================================================

input_file = r"C:\Rabiul\1. PhD Research\14. Fall 2026\ConfTriage Coding and Paper\Code\code outputs\conft3_certain_gemini_platt\Certain_Gemin_GeminiPlatt_preds.xlsx"
output_folder = r"code outputs\conft4_nested_calibration_threshold_hoeffding"
os.makedirs(output_folder, exist_ok=True)

N_FOLDS = 5
RANDOM_STATE = 63                       # same patient-wise split as Certain_Net training
TAU_GRID = np.round(np.arange(0.00, 0.51, 0.01), 2)
EPS = 0.01                              # main, pre-registered tolerance
EPS_SENSITIVITY = [0.005, 0.01, 0.02]   # sensitivity analysis only
DELTA = 0.05                            # 95% confidence
ECE_BINS = 10
CLIP = 1e-15

# =====================================================
# LOAD DATA
# =====================================================

df = pd.read_excel(input_file)

needed = ["patient_id", "nodule_id", "true_class", "gemini_prob",
          "certainnet_prob", "certainnet_pred_class"]
missing = [c for c in needed if c not in df.columns]
assert not missing, f"Missing columns in input file: {missing}"

patient_ids = df["patient_id"].astype(str).values
nodule_ids = df["nodule_id"].values
y = df["true_class"].values.astype(int)
gemini_raw = df["gemini_prob"].values.astype(float)            # raw verbalized confidence
dl_prob = df["certainnet_prob"].values.astype(float)
dl_pred = df["certainnet_pred_class"].values.astype(int)
N = len(df)

# ---------------- patient-wise folds ----------------
if "platt_fold" in df.columns:
    # same patient-wise folds as Certain_Net training / conft3
    fold_col = df["platt_fold"].values.astype(int)
    folds = [np.where(fold_col == k + 1)[0] for k in range(N_FOLDS)]
else:
    kf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    folds = [test_idx for _, test_idx in kf.split(nodule_ids, y, groups=patient_ids)]

# sanity checks: every nodule in exactly one fold, no patient in two folds
assert sum(len(f) for f in folds) == N, "Folds do not cover all nodules."
for a in range(N_FOLDS):
    for b in range(a + 1, N_FOLDS):
        assert not set(patient_ids[folds[a]]) & set(patient_ids[folds[b]]), \
            f"Patient appears in fold {a+1} and fold {b+1}"
print(f"N = {N} nodules, {len(np.unique(patient_ids))} patients")
print("Patient-wise fold sizes:", [len(f) for f in folds])

# =====================================================
# HELPERS
# =====================================================

def to_logit(p):
    p = np.clip(p, CLIP, 1 - CLIP)
    return np.log(p / (1 - p))


def platt_fit(p, labels):
    lr = LogisticRegression(penalty=None, solver="lbfgs", max_iter=1000)
    lr.fit(to_logit(p).reshape(-1, 1), labels)
    return lr.coef_[0][0], lr.intercept_[0]


def platt_apply(p, A, B):
    return 1 / (1 + np.exp(-(A * to_logit(p) + B)))


def triage(prob_llm, tau, pred_dl, prob_dl):
    confident = np.abs(prob_llm - 0.5) >= tau
    pred_llm = (prob_llm >= 0.5).astype(int)
    final_pred = np.where(confident, pred_llm, pred_dl)
    final_prob = np.where(confident, prob_llm, prob_dl)
    return final_pred, final_prob, confident


def clopper_pearson(k, n, alpha=0.05):
    lo = 0.0 if k == 0 else beta.ppf(alpha / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - alpha / 2, k + 1, n - k)
    return lo, hi


def cp_upper_one_sided(k, n, delta=0.05):
    return 1.0 if k == n else beta.ppf(1 - delta, k + 1, n - k)


def ece_score(prob, labels, n_bins=ECE_BINS):
    edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (prob > lo) & (prob <= hi) if lo > 0 else (prob >= lo) & (prob <= hi)
        if m.any():
            ece += m.mean() * abs(prob[m].mean() - labels[m].mean())
    return ece


def metrics(labels, pred, prob, confident):
    tn, fp, fn, tp = confusion_matrix(labels, pred, labels=[0, 1]).ravel()
    n = len(labels)
    n_err = int(fp + fn)
    return {
        "n": n,
        "coverage": confident.mean(),
        "deferral_rate": 1 - confident.mean(),
        "accuracy": accuracy_score(labels, pred),
        "f1": f1_score(labels, pred, zero_division=0),
        "sensitivity": recall_score(labels, pred, zero_division=0),
        "specificity": tn / (tn + fp) if (tn + fp) > 0 else np.nan,
        "auc": roc_auc_score(labels, prob) if len(np.unique(labels)) == 2 else np.nan,
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
        "n_errors": n_err,
        "combined_error": n_err / n,
        "false_negative_rate": fn / (tp + fn) if (tp + fn) > 0 else np.nan,
    }


def sweep(prob_llm, labels, pred_dl, prob_dl):
    rows = []
    for tau in TAU_GRID:
        fp_, fpr_, conf_ = triage(prob_llm, tau, pred_dl, prob_dl)
        m = metrics(labels, fp_, fpr_, conf_)
        m["tau"] = tau
        rows.append(m)
    return pd.DataFrame(rows)


def select_tau(sweep_df, eps):
    """tau* = min { tau : F1(tau) >= max F1 - eps }"""
    f1_max = sweep_df["f1"].max()
    ok = sweep_df[sweep_df["f1"] >= f1_max - eps - 1e-12]
    return float(ok["tau"].min()), float(f1_max)


def hoeffding_slack(n, delta, k=1):
    """one-sided slack; k > 1 = union bound over k simultaneous statements"""
    return np.sqrt(np.log(k / delta) / (2 * n))


# =====================================================
# NESTED PIPELINE
# =====================================================

def run_nested(eps, use_platt=True):
    fold_rows, val_sweeps = [], []
    oof = pd.DataFrame({"patient_id": patient_ids, "nodule_id": nodule_ids, "true_label": y})
    oof["llm_prob_used"] = np.nan
    oof["test_fold"] = 0
    oof["tau_used"] = np.nan
    oof["kept_by_llm"] = False
    oof["final_pred"] = -1
    oof["final_prob"] = np.nan

    for i in range(N_FOLDS):
        cal_i = (i + 1) % N_FOLDS
        test_idx, cal_idx = folds[i], folds[cal_i]

        # 1-2. calibration on calibration fold only
        if use_platt:
            A, B = platt_fit(gemini_raw[cal_idx], y[cal_idx])
            p_cal = platt_apply(gemini_raw[cal_idx], A, B)
            p_test = platt_apply(gemini_raw[test_idx], A, B)
        else:
            A, B = np.nan, np.nan
            p_cal, p_test = gemini_raw[cal_idx], gemini_raw[test_idx]

        # 3. tau selection on calibration fold only
        sw = sweep(p_cal, y[cal_idx], dl_pred[cal_idx], dl_prob[cal_idx])
        tau_i, f1_max_cal = select_tau(sw, eps)
        sw.insert(0, "test_fold", i + 1)
        sw.insert(1, "calibration_fold", cal_i + 1)
        val_sweeps.append(sw)
        cal_row = sw[np.isclose(sw["tau"], tau_i)].iloc[0]

        # 4. single application to the test fold
        pred_t, prob_t, conf_t = triage(p_test, tau_i, dl_pred[test_idx], dl_prob[test_idx])
        m = metrics(y[test_idx], pred_t, prob_t, conf_t)

        # 5. Hoeffding (Theorem 1, fixed tau since tau_i is independent of test fold)
        n = m["n"]
        s1 = hoeffding_slack(n, DELTA, 1)
        s5 = hoeffding_slack(n, DELTA, N_FOLDS)
        m.update({
            "test_fold": i + 1, "calibration_fold": cal_i + 1,
            "A": A, "B": B, "tau_selected": tau_i,
            "cal_f1_max": f1_max_cal, "cal_f1_at_tau": cal_row["f1"],
            "cal_coverage_at_tau": cal_row["coverage"],
            "hoeffding_slack": s1,
            "hoeffding_bound": m["combined_error"] + s1,
            "hoeffding_slack_all5": s5,
            "hoeffding_bound_all5": m["combined_error"] + s5,
            "cp_upper_error_one_sided": cp_upper_one_sided(m["n_errors"], n, DELTA),
            "ece_test": ece_score(p_test, y[test_idx]),
        })
        fold_rows.append(m)

        oof.loc[test_idx, "llm_prob_used"] = p_test
        oof.loc[test_idx, "test_fold"] = i + 1
        oof.loc[test_idx, "tau_used"] = tau_i
        oof.loc[test_idx, "kept_by_llm"] = conf_t
        oof.loc[test_idx, "final_pred"] = pred_t
        oof.loc[test_idx, "final_prob"] = prob_t

    fold_df = pd.DataFrame(fold_rows)
    front = ["test_fold", "calibration_fold", "A", "B", "tau_selected",
             "cal_f1_max", "cal_f1_at_tau", "cal_coverage_at_tau"]
    fold_df = fold_df[front + [c for c in fold_df.columns if c not in front]]
    return fold_df, pd.concat(val_sweeps, ignore_index=True), oof


def pooled_summary(oof, label):
    lab = oof["true_label"].values
    m = metrics(lab, oof["final_pred"].values.astype(int),
                oof["final_prob"].values, oof["kept_by_llm"].values.astype(bool))
    p = oof["llm_prob_used"].values
    m["ece_llm"] = ece_score(p, lab)
    m["brier_llm"] = brier_score_loss(lab, p)
    m["setting"] = label
    return m


# =====================================================
# 1. MAIN RESULT (Platt + EPS = 0.01)
# =====================================================

fold_df, val_sweep_df, oof_df = run_nested(EPS, use_platt=True)
pooled = pooled_summary(oof_df, f"Platt, eps={EPS}")

# fold-wise mean +- SD (sample SD, ddof=1)
summary_cols = ["tau_selected", "coverage", "accuracy", "f1", "sensitivity",
                "specificity", "auc", "combined_error", "false_negative_rate",
                "hoeffding_bound", "hoeffding_bound_all5", "cp_upper_error_one_sided"]
foldwise_summary = pd.DataFrame({
    "metric": summary_cols,
    "mean": [fold_df[c].mean() for c in summary_cols],
    "sd": [fold_df[c].std(ddof=1) for c in summary_cols],
    "min": [fold_df[c].min() for c in summary_cols],
    "max": [fold_df[c].max() for c in summary_cols],
})

# pooled Hoeffding (n = 955). Each sample is scored by the classifier of its
# own fold; samples are independent, so the bound applies to the AVERAGE risk
# of the five fold-specific ConfTriage classifiers.
pooled_slack = hoeffding_slack(N, DELTA, 1)
pooled["hoeffding_slack_pooled"] = pooled_slack
pooled["hoeffding_bound_pooled"] = pooled["combined_error"] + pooled_slack
pooled["error_CI95_low"], pooled["error_CI95_high"] = clopper_pearson(pooled["n_errors"], N)
n_pos = pooled["tp"] + pooled["fn"]
pooled["FNR_CI95_low"], pooled["FNR_CI95_high"] = clopper_pearson(pooled["fn"], n_pos)
sens_lo, sens_hi = 1 - pooled["FNR_CI95_high"], 1 - pooled["FNR_CI95_low"]
pooled["sensitivity_CI95_low"], pooled["sensitivity_CI95_high"] = sens_lo, sens_hi

# =====================================================
# 2. EPS SENSITIVITY (threshold-rule robustness)
# =====================================================

eps_rows = []
for e in EPS_SENSITIVITY:
    f_df, _, o_df = run_nested(e, use_platt=True)
    s = pooled_summary(o_df, f"Platt, eps={e}")
    row = {"eps": e}
    for k in range(N_FOLDS):
        row[f"tau_fold{k+1}"] = f_df["tau_selected"].iloc[k]
    row.update({"tau_mean": f_df["tau_selected"].mean(),
                "tau_sd": f_df["tau_selected"].std(ddof=1),
                "pooled_coverage": s["coverage"], "pooled_f1": s["f1"],
                "pooled_auc": s["auc"], "pooled_sensitivity": s["sensitivity"],
                "pooled_error": s["combined_error"]})
    eps_rows.append(row)
eps_df = pd.DataFrame(eps_rows)

# =====================================================
# 3. RAW vs PLATT (same nested protocol, for Theorem 2 table)
# =====================================================

fold_raw, _, oof_raw = run_nested(EPS, use_platt=False)
calib_cmp = pd.DataFrame([
    {**pooled_summary(oof_raw, "Raw verbalized confidence"),
     "tau_mean": fold_raw["tau_selected"].mean(), "tau_sd": fold_raw["tau_selected"].std(ddof=1)},
    {**pooled_summary(oof_df, "Platt-scaled confidence"),
     "tau_mean": fold_df["tau_selected"].mean(), "tau_sd": fold_df["tau_selected"].std(ddof=1)},
])[["setting", "ece_llm", "brier_llm", "tau_mean", "tau_sd", "coverage", "f1", "auc",
    "sensitivity", "specificity", "combined_error"]]

# =====================================================
# 4. POOLED DESCRIPTIVE SWEEP (NOT used for selection)
# =====================================================

descriptive_sweep = sweep(oof_df["llm_prob_used"].values, y, dl_pred, dl_prob)

# =====================================================
# SAVE TABLES
# =====================================================

oof_df.to_excel(os.path.join(output_folder, "nested_oof_predictions.xlsx"), index=False)
val_sweep_df.to_excel(os.path.join(output_folder, "nested_calibration_fold_tau_sweeps.xlsx"), index=False)
descriptive_sweep.to_excel(os.path.join(output_folder, "nested_descriptive_pooled_tau_sweep.xlsx"), index=False)

with pd.ExcelWriter(os.path.join(output_folder, "nested_ConfTriage_results.xlsx")) as w:
    fold_df.to_excel(w, sheet_name="per_fold_test", index=False)
    foldwise_summary.to_excel(w, sheet_name="foldwise_mean_sd", index=False)
    pd.DataFrame([pooled]).to_excel(w, sheet_name="pooled_oof", index=False)
    eps_df.to_excel(w, sheet_name="eps_sensitivity", index=False)
    calib_cmp.to_excel(w, sheet_name="raw_vs_platt", index=False)

# =====================================================
# PLOTS
# =====================================================

colors = plt.cm.tab10(np.arange(N_FOLDS))

# Fig 1: tau selection on each calibration fold
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
for k in range(N_FOLDS):
    sw = val_sweep_df[val_sweep_df["test_fold"] == k + 1]
    t = fold_df["tau_selected"].iloc[k]
    sel = sw[np.isclose(sw["tau"], t)].iloc[0]
    lab = f"Fold {k+1} (τ={t:.2f})"
    axes[0].plot(sw["tau"], sw["f1"], color=colors[k], lw=1.2, label=lab)
    axes[0].scatter(t, sel["f1"], color=colors[k], s=60, marker="s", zorder=3)
    axes[1].plot(sw["tau"], sw["coverage"], color=colors[k], lw=1.2, label=lab)
    axes[1].scatter(t, sel["coverage"], color=colors[k], s=60, marker="s", zorder=3)
axes[0].set_xlabel("Deferral threshold τ"); axes[0].set_ylabel("F1 score (calibration fold)")
axes[1].set_xlabel("Deferral threshold τ"); axes[1].set_ylabel("LLM decision coverage (calibration fold)")
for ax in axes:
    ax.yaxis.set_major_formatter(PercentFormatter(1.0)); ax.grid(True, alpha=0.3)
axes[0].legend(fontsize=8)
# fig.suptitle(f"Threshold selection: τ* = min{{τ : F1(τ) ≥ F1_max − {EPS}}}", fontsize=10)
plt.tight_layout()
plt.savefig(os.path.join(output_folder, "nested_fig1_tau_selection_per_fold.png"), dpi=500, bbox_inches="tight")
plt.close()

# Fig 2: per-fold empirical error vs Hoeffding bound
fig, ax = plt.subplots(figsize=(6.5, 4))
xk = np.arange(1, N_FOLDS + 1)
ax.bar(xk - 0.2, fold_df["combined_error"], 0.4, label="Empirical combined error", color="tab:blue")
ax.bar(xk + 0.2, fold_df["hoeffding_bound"], 0.4, label=f"Hoeffding upper bound (δ={DELTA})", color="tab:gray")
ax.set_xticks(xk); ax.set_xticklabels([f"Fold {k}" for k in xk])
ax.yaxis.set_major_formatter(PercentFormatter(1.0)); ax.set_ylabel("Error rate")
ax.grid(True, axis="y", alpha=0.3); ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(output_folder, "nested_fig2_hoeffding_per_fold.png"), dpi=500, bbox_inches="tight")
plt.close()

# Fig 3: descriptive pooled coverage-F1 curve with nested operating point
d = descriptive_sweep.sort_values("coverage")
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(d["coverage"], d["f1"], color="red", marker="o", ms=3, lw=1.2, label="Pooled τ sweep (descriptive)")
end0 = descriptive_sweep[np.isclose(descriptive_sweep["tau"], 0.00)].iloc[0]
end5 = descriptive_sweep[np.isclose(descriptive_sweep["tau"], 0.50)].iloc[0]
ax.scatter(end0["coverage"], end0["f1"], color="blue", s=100, label="LLM only (τ=0.00)")
ax.scatter(end5["coverage"], end5["f1"], color="green", marker="^", s=100, label="Certain-Net only (τ=0.50)")
ax.scatter(pooled["coverage"], pooled["f1"], color="black", marker="s", s=120,
           label=f"ConfTriage, nested τ (mean {fold_df['tau_selected'].mean():.2f})")
ax.xaxis.set_major_formatter(PercentFormatter(1.0)); ax.yaxis.set_major_formatter(PercentFormatter(1.0))
ax.set_xlabel("LLM decision coverage"); ax.set_ylabel("F1 score")
ax.grid(True, alpha=0.3); ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(output_folder, "nested_fig3_coverage_f1_descriptive.png"), dpi=500, bbox_inches="tight")
plt.close()

# =====================================================
# TEXT REPORT (numbers ready for the paper)
# =====================================================

def pct(x):
    return f"{100 * x:.1f}%"

fs = foldwise_summary.set_index("metric")
taus = ", ".join(f"{t:.2f}" for t in fold_df["tau_selected"])
worst = fold_df.loc[fold_df["hoeffding_bound"].idxmax()]

lines = [
    "NESTED ConfTriage RESULTS",
    "=" * 70,
    f"Folds: {N_FOLDS} patient-wise (StratifiedGroupKFold, random_state={RANDOM_STATE}), "
    f"{N} nodules / {len(np.unique(patient_ids))} patients; test fold i, calibration fold (i+1) mod 5",
    f"Threshold rule: tau* = min{{tau : F1_cal(tau) >= max F1_cal - {EPS}}}, grid 0.00:0.01:0.50",
    f"Delta = {DELTA}",
    "",
    "PER-FOLD",
    "-" * 70,
]
for _, r in fold_df.iterrows():
    lines.append(
        f"Fold {int(r.test_fold)} (cal {int(r.calibration_fold)}): A={r.A:.4f}, B={r.B:.4f}, tau={r.tau_selected:.2f} | "
        f"test cov={pct(r.coverage)}, F1={pct(r.f1)}, AUC={r.auc:.3f}, Sens={pct(r.sensitivity)}, "
        f"err={pct(r.combined_error)}, Hoeffding UB={pct(r.hoeffding_bound)}"
    )
lines += [
    "",
    "FOLD-WISE MEAN +- SD",
    "-" * 70,
    f"tau: {fs.loc['tau_selected','mean']:.3f} +- {fs.loc['tau_selected','sd']:.3f} (values: {taus})",
    f"Coverage: {pct(fs.loc['coverage','mean'])} +- {pct(fs.loc['coverage','sd'])}",
    f"F1: {pct(fs.loc['f1','mean'])} +- {pct(fs.loc['f1','sd'])}",
    f"AUC: {fs.loc['auc','mean']:.3f} +- {fs.loc['auc','sd']:.3f}",
    f"Sensitivity: {pct(fs.loc['sensitivity','mean'])} +- {pct(fs.loc['sensitivity','sd'])}",
    f"Combined error: {pct(fs.loc['combined_error','mean'])} +- {pct(fs.loc['combined_error','sd'])}",
    f"Hoeffding slack per fold (n~{int(fold_df['n'].mean())}): {pct(fold_df['hoeffding_slack'].mean())}",
    f"Hoeffding UB: {pct(fs.loc['hoeffding_bound','mean'])} +- {pct(fs.loc['hoeffding_bound','sd'])}; "
    f"worst fold {int(worst.test_fold)}: err {pct(worst.combined_error)} -> UB {pct(worst.hoeffding_bound)}",
    f"Simultaneous over all 5 folds (union bound): worst UB {pct(fold_df['hoeffding_bound_all5'].max())}",
    "",
    "POOLED OUT-OF-FOLD (n = %d)" % N,
    "-" * 70,
    f"Coverage {pct(pooled['coverage'])}, F1 {pct(pooled['f1'])}, AUC {pooled['auc']:.3f}, "
    f"Acc {pct(pooled['accuracy'])}, Sens {pct(pooled['sensitivity'])}, Spec {pct(pooled['specificity'])}",
    f"Combined error {pct(pooled['combined_error'])} (95% CI {pct(pooled['error_CI95_low'])}-{pct(pooled['error_CI95_high'])})",
    f"Pooled Hoeffding UB {pct(pooled['hoeffding_bound_pooled'])} (slack {pct(pooled_slack)}; "
    "bound on the average risk of the five fold-specific classifiers)",
    f"False-negative rate {pct(pooled['false_negative_rate'])} ({pooled['fn']}/{n_pos} malignant missed; "
    f"95% CI {pct(pooled['FNR_CI95_low'])}-{pct(pooled['FNR_CI95_high'])})",
    f"LLM ECE {pooled['ece_llm']:.4f}, Brier {pooled['brier_llm']:.4f}",
    "",
    "EPS SENSITIVITY",
    "-" * 70,
]
for _, r in eps_df.iterrows():
    lines.append(f"eps={r.eps}: tau mean {r.tau_mean:.3f} +- {r.tau_sd:.3f}, coverage {pct(r.pooled_coverage)}, "
                 f"F1 {pct(r.pooled_f1)}, error {pct(r.pooled_error)}")
lines += ["", "RAW vs PLATT (same nested protocol)", "-" * 70]
for _, r in calib_cmp.iterrows():
    lines.append(f"{r.setting}: ECE {r.ece_llm:.4f}, Brier {r.brier_llm:.4f}, tau {r.tau_mean:.2f}+-{r.tau_sd:.2f}, "
                 f"coverage {pct(r.coverage)}, F1 {pct(r.f1)}")
lines += [
    "",
    "PAPER-READY TEXT (check and edit)",
    "-" * 70,
    f"For each outer split, the Platt parameters and the deferral threshold were selected on the calibration "
    f"fold only, using the pre-specified rule tau* = min{{tau : F1(tau) >= max_tau F1(tau) - {EPS}}}, and were "
    f"then applied once to the held-out test fold. The selected thresholds were {taus} "
    f"(mean {fs.loc['tau_selected','mean']:.2f} +- {fs.loc['tau_selected','sd']:.2f}). Under this protocol, "
    f"ConfTriage resolved {pct(pooled['coverage'])} of cases with the LLM and achieved an F1 score of "
    f"{pct(pooled['f1'])} and an AUC of {pooled['auc']:.2f} on the pooled out-of-fold predictions. "
    f"Because neither (A, B) nor tau used the test fold, Theorem 1 applies with a fixed threshold; the per-fold "
    f"one-sided 95% Hoeffding upper bounds on the combined error were "
    f"{pct(fs.loc['hoeffding_bound','mean'])} +- {pct(fs.loc['hoeffding_bound','sd'])} "
    f"(worst fold {pct(worst.hoeffding_bound)}). These are statistical upper confidence bounds, "
    f"not evidence of clinical safety.",
]

report = "\n".join(lines)
with open(os.path.join(output_folder, "nested_results_report.txt"), "w", encoding="utf-8") as f:
    f.write(report)

print(report)
print("\nSaved all outputs to:", os.path.abspath(output_folder))
