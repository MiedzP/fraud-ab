"""End-to-end run: data -> models -> evaluation -> cost decisions -> simulated A/B.

Usage: python run_pipeline.py [path/to/creditcard.csv]
Writes results/results.json and results/*.png
"""
import json
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_curve

from fraudab import costs, data, experiment, models

CSV = sys.argv[1] if len(sys.argv) > 1 else "data/creditcard.csv"
SEED = 0
C_MAIN = 5.0
C_SENS = [1.0, 5.0, 25.0]
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#666666"
rng = np.random.default_rng(SEED)
t0 = time.time()
out = {"seed": SEED, "c_main": C_MAIN}

# ---------- data ----------
df = data.load(CSV)
S = data.split_time(df)
out["splits"] = {k: {"rows": int(len(v)), "fraud": int(v.Class.sum()),
                     "t_start": float(v.Time.min()), "t_end": float(v.Time.max())} for k, v in S.items()}
print({k: (len(v), int(v.Class.sum())) for k, v in S.items()})
Xtr, ytr = S["train"][data.FEATURES], S["train"].Class.to_numpy()
Xca, yca = S["calib"][data.FEATURES], S["calib"].Class.to_numpy()
Xth, yth = S["thresh"][data.FEATURES], S["thresh"].Class.to_numpy()
Xte, yte = S["test"][data.FEATURES], S["test"].Class.to_numpy()
Ate = S["test"].Amount.to_numpy()

# ---------- imbalance handling: choose on the thresh window, never on test ----------
abl = {}
for scheme in ("none", "sqrt", "balanced"):
    m = models.fit_gb(Xtr, ytr, scheme)
    abl[scheme] = float(average_precision_score(yth, m.predict_proba(Xth)[:, 1]))
best_scheme = max(abl, key=abl.get)
out["imbalance_ablation_pr_auc_thresh_window"] = abl
out["chosen_weight_scheme"] = best_scheme
print("ablation", abl, "->", best_scheme)

lr = models.fit_logreg(Xtr, ytr)
gb = models.fit_gb(Xtr, ytr, best_scheme)
cal = {}
raw = {"LogReg": lr.predict_proba, "GradBoost": gb.predict_proba}
for name, fn in raw.items():
    cal[name] = models.PlattCalibrator().fit(fn(Xca)[:, 1], yca)
P_raw = {n: fn(Xte)[:, 1] for n, fn in raw.items()}
P = {n: cal[n].predict(P_raw[n]) for n in raw}

# ---------- discrimination + calibration on test ----------
def boot(stat, n=1000):
    N = len(yte)
    vals = []
    for _ in range(n):
        i = rng.integers(0, N, N)
        if yte[i].sum() == 0:
            continue
        vals.append(stat(i))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]

disc = {}
for n in P:
    ap = float(average_precision_score(yte, P[n]))
    ci = boot(lambda i, n=n: average_precision_score(yte[i], P[n][i]))
    brier = float(brier_score_loss(yte, P[n]))
    base = float(brier_score_loss(yte, np.full(len(yte), ytr.mean())))
    disc[n] = {"pr_auc": ap, "pr_auc_ci95": ci, "brier": brier,
               "brier_skill_vs_train_base_rate": 1 - brier / base}
out["test_discrimination"] = disc
out["test_base_rate"] = float(yte.mean())
print(json.dumps(disc, indent=1))

edges = [0, 1e-4, 1e-3, 1e-2, 0.1, 0.5, 0.9, 1.0000001]
rel = {}
for n in P:
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (P[n] >= lo) & (P[n] < hi)
        if m.sum():
            rows.append({"bin": f"[{lo:g},{min(hi,1):g})", "n": int(m.sum()),
                         "mean_pred": float(P[n][m].mean()), "obs_rate": float(yte[m].mean()),
                         "frauds": int(yte[m].sum())})
    rel[n] = rows
out["reliability_test"] = rel

# ---------- cost decisions (calibrated p, flag iff p*amount > c) ----------
Xfit = data.pd.concat([Xtr, Xca]); yfit = np.concatenate([ytr, yca])
Afit = np.concatenate([S["train"].Amount.to_numpy(), S["calib"].Amount.to_numpy()])
N = len(yte)
cost_tab = {}
vecs_main = {}
for c in C_SENS:
    rule = costs.best_single_feature_rule(Xfit, yfit, Afit, c, data.PCA_COLS)
    flags = {"No flags": np.zeros(N, bool), "Single-feature rule": costs.apply_rule(Xte, rule),
             "LogReg": costs.decide(P["LogReg"], Ate, c), "GradBoost": costs.decide(P["GradBoost"], Ate, c)}
    vec = {k: costs.cost_vector(f, yte, Ate, c) for k, f in flags.items()}
    tab = {}
    for k, v in vec.items():
        f = flags[k]
        tab[k] = {"cost_per_10k_txn": float(v.mean() * 1e4), "flag_rate": float(f.mean()),
                  "frauds_caught": int((f & (yte == 1)).sum()), "frauds_total": int(yte.sum())}
    # paired bootstrap of GB vs rule
    diffs = []
    for _ in range(1000):
        i = rng.integers(0, N, N)
        diffs.append((vec["Single-feature rule"][i].mean() - vec["GradBoost"][i].mean()) * 1e4)
    tab["rule_minus_gb_per_10k_ci95"] = [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]
    tab["rule"] = {"feature": rule[0], "direction": rule[1], "threshold": rule[2]}
    cost_tab[str(c)] = tab
    if c == C_MAIN:
        vecs_main = vec
out["cost_by_review_cost"] = cost_tab
print(json.dumps({k: {m: v for m, v in t.items() if m in ("rule_minus_gb_per_10k_ci95",)} for k, t in cost_tab.items()}))

# ---------- simulated A/B: control = incumbent rule, treatment = GradBoost ----------
def ab_block(ctrl_name, ctrl_vec, trt_vec, x):
    delta = float(ctrl_vec.mean() - trt_vec.mean())
    theta_c = np.cov(ctrl_vec, x, bias=True)[0, 1] / np.var(x)
    theta_t = np.cov(trt_vec, x, bias=True)[0, 1] / np.var(x)
    var_c, var_t = float(np.var(ctrl_vec)), float(np.var(trt_vec))
    res_c = ctrl_vec - theta_c * (x - x.mean())
    res_t = trt_vec - theta_t * (x - x.mean())
    var_cup = (float(np.var(res_c)) + float(np.var(res_t))) / 2
    var_raw = (var_c + var_t) / 2
    blk = {"control": ctrl_name, "true_effect_cost_per_txn": delta,
           "variance_reduction_cuped": 1 - var_cup / var_raw,
           "required_n_per_arm_raw": float(experiment.required_n_per_arm(var_raw, delta)),
           "required_n_per_arm_cuped": float(experiment.required_n_per_arm(var_cup, delta)),
           "pool_size": int(len(x))}
    grid = [10_000, 25_000, 50_000, 100_000, 200_000]
    blk["power_curve"] = [experiment.simulate(ctrl_vec, trt_vec, x, n, 300, rng) for n in grid]
    blk["aa_check"] = [experiment.simulate(ctrl_vec, trt_vec, x, n, 300, rng, aa=True) for n in (25_000, 100_000)]
    return blk

x_cov = P["GradBoost"] * Ate  # pre-treatment: depends only on features, not on assigned arm
ab = {"incumbent_rule": ab_block("Single-feature rule", vecs_main["Single-feature rule"], vecs_main["GradBoost"], x_cov),
      "incumbent_logreg": ab_block("LogReg", vecs_main["LogReg"], vecs_main["GradBoost"], x_cov)}
out["simulated_ab"] = ab
for k, b in ab.items():
    print(k, {m: b[m] for m in ("true_effect_cost_per_txn", "variance_reduction_cuped", "required_n_per_arm_raw", "required_n_per_arm_cuped")})
    for r in b["power_curve"]:
        print("  ", r["n_per_arm"], round(r["power_raw"], 2), round(r["power_cuped"], 2))
    for r in b["aa_check"]:
        print("   A/A", r["n_per_arm"], round(r["power_raw"], 3), round(r["power_cuped"], 3))

# ---------- figures ----------
def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(alpha=0.15)

fig, ax = plt.subplots(figsize=(6, 4.2))
for n, col in (("LogReg", ORANGE), ("GradBoost", BLUE)):
    p, r, _ = precision_recall_curve(yte, P[n])
    ax.plot(r, p, color=col, lw=2, label=f"{n} (PR-AUC {disc[n]['pr_auc']:.2f})")
ax.axhline(yte.mean(), color=GREY, lw=1, ls="--")
ax.text(0.02, yte.mean() + 0.02, f"base rate {yte.mean():.2%}", color=GREY, fontsize=9)
ax.set(xlabel="Recall", ylabel="Precision", title="Precision-recall on the held-out final window", ylim=(0, 1.02))
ax.legend(frameon=False); style(ax); fig.tight_layout(); fig.savefig("results/pr_curve.png", dpi=150); plt.close(fig)

fig, ax = plt.subplots(figsize=(5.2, 4.6))
for n, col in (("LogReg", ORANGE), ("GradBoost", BLUE)):
    rr = [r for r in rel[n] if r["frauds"] > 0 and r["mean_pred"] > 0]
    ax.plot([r["mean_pred"] for r in rr], [r["obs_rate"] for r in rr], "o-", color=col, lw=2, ms=6, mec="white", mew=1.5, label=n)
ax.plot([1e-5, 1], [1e-5, 1], color=GREY, lw=1, ls="--")
ax.set(xscale="log", yscale="log", xlabel="Mean predicted probability (bin)", ylabel="Observed fraud rate (bin)",
       title="Calibration on the held-out final window")
ax.legend(frameon=False); style(ax); fig.tight_layout(); fig.savefig("results/calibration.png", dpi=150); plt.close(fig)

fig, ax = plt.subplots(figsize=(6, 4.2))
pc = ab["incumbent_rule"]["power_curve"]
ax.plot([r["n_per_arm"] for r in pc], [r["power_raw"] for r in pc], "o-", color=ORANGE, lw=2, ms=6, mec="white", mew=1.5, label="Plain difference in means")
ax.plot([r["n_per_arm"] for r in pc], [r["power_cuped"] for r in pc], "o-", color=BLUE, lw=2, ms=6, mec="white", mew=1.5, label="With CUPED")
ax.axhline(0.8, color=GREY, lw=1, ls="--")
ax.set(xscale="log", xlabel="Transactions per arm", ylabel="Power (share of simulated tests significant)",
       title="Simulated A/B: GradBoost vs single-feature rule", ylim=(0, 1.02))
ax.legend(frameon=False, loc="lower right"); style(ax); fig.tight_layout(); fig.savefig("results/power_curve.png", dpi=150); plt.close(fig)

json.dump(out, open("results/results.json", "w"), indent=2)
print("done in", round(time.time() - t0), "s")
