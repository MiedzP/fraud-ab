"""Simulated A/B test: power analysis and CUPED variance reduction.

The unit is one transaction. Both arms' costs are known for every held-out
transaction (we can score each with either decision rule), so we can draw
random assignments and ask how often a real experiment of size n would detect
the effect. This simulates the *analysis*; it does not replace a live test.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

Z_ALPHA = stats.norm.ppf(0.975)
Z_BETA = stats.norm.ppf(0.80)


def cuped_adjust(y, x, theta: float, x_mean: float):
    return np.asarray(y) - theta * (np.asarray(x) - x_mean)


def analyze(y_c, y_t, x_c, x_t):
    """Return (raw_diff, raw_p, cuped_diff, cuped_p, theta). diff = control - treatment.

    Positive diff means the treatment lowers cost.
    """
    d = np.mean(y_c) - np.mean(y_t)
    p = stats.ttest_ind(y_c, y_t, equal_var=False).pvalue
    x_all = np.concatenate([x_c, x_t])
    y_all = np.concatenate([y_c, y_t])
    vx = np.var(x_all)
    theta = 0.0 if vx == 0 else float(np.cov(y_all, x_all, bias=True)[0, 1] / vx)
    m = x_all.mean()
    yc2, yt2 = cuped_adjust(y_c, x_c, theta, m), cuped_adjust(y_t, x_t, theta, m)
    d2 = np.mean(yc2) - np.mean(yt2)
    p2 = stats.ttest_ind(yc2, yt2, equal_var=False).pvalue
    return d, p, d2, p2, theta


def required_n_per_arm(var_y: float, delta: float) -> float:
    """n per arm for 80% power at alpha 0.05 (two-sided) to detect a mean difference delta."""
    return 2 * (Z_ALPHA + Z_BETA) ** 2 * var_y / delta**2


def simulate(cost_c, cost_t, x, n_per_arm: int, reps: int, rng, aa: bool = False):
    """Draw `reps` experiments of `n_per_arm` per arm from the held-out pool.

    cost_c / cost_t: per-transaction cost under the control / treatment rule.
    x: pre-treatment covariate (same for either arm).
    aa=True gives both arms the control rule (the false-positive check).
    Returns dict with rejection rates, mean estimates and variance reduction.
    """
    N = len(cost_c)
    rej_raw = rej_cup = 0
    d_raw, d_cup = [], []
    se_ratio = []
    for _ in range(reps):
        i_c = rng.integers(0, N, n_per_arm)
        i_t = rng.integers(0, N, n_per_arm)
        y_c = cost_c[i_c]
        y_t = (cost_c if aa else cost_t)[i_t]
        d, p, d2, p2, _ = analyze(y_c, y_t, x[i_c], x[i_t])
        rej_raw += p < 0.05
        rej_cup += p2 < 0.05
        d_raw.append(d)
        d_cup.append(d2)
    return {
        "n_per_arm": n_per_arm,
        "power_raw": rej_raw / reps,
        "power_cuped": rej_cup / reps,
        "mean_diff_raw": float(np.mean(d_raw)),
        "mean_diff_cuped": float(np.mean(d_cup)),
        "sd_diff_raw": float(np.std(d_raw)),
        "sd_diff_cuped": float(np.std(d_cup)),
    }
