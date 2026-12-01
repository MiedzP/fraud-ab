import numpy as np
import pandas as pd

from fraudab import costs, data, experiment, models


def _toy(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({f"V{i}": rng.normal(size=n) for i in range(1, 29)})
    df["Time"] = np.sort(rng.uniform(0, 172_800, n))
    df["Amount"] = rng.gamma(2.0, 40.0, n)
    df["Class"] = (rng.random(n) < 0.02).astype(int)
    df.loc[df.Class == 1, "V1"] += 3.0
    return data.add_features(df)


def test_split_is_time_ordered_and_disjoint():
    df = _toy()
    S = data.split_time(df)
    assert sum(len(v) for v in S.values()) == len(df)
    order = ["train", "calib", "thresh", "test"]
    for a, b in zip(order[:-1], order[1:]):
        assert S[a].Time.max() < S[b].Time.min()


def test_load_drops_exact_duplicates(tmp_path):
    df = _toy(50)[["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount", "Class"]]
    p = tmp_path / "x.csv"
    pd.concat([df, df.iloc[:5]]).to_csv(p, index=False)
    assert len(data.load(str(p))) == 50


def test_cost_accounting():
    y = np.array([1, 1, 0, 0])
    amt = np.array([100.0, 50.0, 10.0, 10.0])
    flag = np.array([True, False, True, False])
    # caught fraud: review only (5). missed fraud: 50. false positive: 5. true negative: 0.
    assert costs.cost_vector(flag, y, amt, 5.0).tolist() == [5.0, 50.0, 5.0, 0.0]


def test_decision_rule_is_amount_aware():
    p = np.array([0.1, 0.1])
    assert costs.decide(p, np.array([100.0, 10.0]), 5.0).tolist() == [True, False]


def test_models_beat_base_rate_and_calibrator_reduces_bias():
    from sklearn.metrics import average_precision_score
    df = _toy(6000)
    tr, te = df.iloc[:3000], df.iloc[3000:]
    gb = models.fit_gb(tr[data.FEATURES], tr.Class, "balanced")
    s = gb.predict_proba(te[data.FEATURES])[:, 1]
    assert average_precision_score(te.Class, s) > 3 * te.Class.mean()
    cal = models.PlattCalibrator().fit(s, te.Class)
    p = cal.predict(s)
    assert abs(p.mean() - te.Class.mean()) < abs(s.mean() - te.Class.mean())


def test_cuped_cuts_variance_and_keeps_aa_rate_near_alpha():
    rng = np.random.default_rng(1)
    x = rng.normal(size=20_000)
    y = 2.0 * x + rng.normal(size=20_000)
    rej_raw = rej_cup = 0
    for _ in range(300):
        i = rng.permutation(len(y))
        c, t = i[:10_000], i[10_000:]
        _, p, _, p2, theta = experiment.analyze(y[c], y[t], x[c], x[t])
        rej_raw += p < 0.05
        rej_cup += p2 < 0.05
    assert abs(theta - 2.0) < 0.1
    assert rej_raw / 300 < 0.10 and rej_cup / 300 < 0.10


def test_cuped_detects_effect_more_often_than_raw():
    rng = np.random.default_rng(2)
    x = rng.normal(size=5000)
    y_c = 2.0 * x + rng.normal(size=5000)
    y_t = y_c - 0.15  # true lift of 0.15 in cost
    out = experiment.simulate(y_c, y_t, x, n_per_arm=2000, reps=150, rng=rng)
    assert out["power_cuped"] > out["power_raw"]


def test_required_n_formula():
    # sd=1, delta=0.1 -> about 1570 per arm at 80% power, alpha .05
    assert 1500 < experiment.required_n_per_arm(1.0, 0.1) < 1650
