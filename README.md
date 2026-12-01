# fraud-ab: fraud detection with a time-ordered evaluation and a simulated A/B rollout

Can a gradient-boosted model beat the rule a team already runs, and how big would a live test have to be to prove it?

This repo trains fraud models on the public ULB credit-card dataset, evaluates them on a **later** time window than they were trained on, turns scores into **cost-based decisions**, and then simulates the A/B test you would run to roll the model out. It reports what held up and what did not.

![Precision-recall](results/pr_curve.png)

## Results (held-out final window: 91,309 transactions, 110 frauds, 0.12% base rate)

| | PR-AUC (95% bootstrap CI) | Brier skill vs base rate |
|---|---|---|
| Logistic regression | 0.670 (0.576-0.756) | 0.54 |
| Gradient boosting | 0.789 (0.711-0.860) | 0.68 |

Cost per 10,000 transactions. A flag costs `c` (review or friction); a missed fraud costs its amount; flag when `p x amount > c`.

| Review cost `c` | No flags | Single-feature rule | Logistic regression | Gradient boosting | Rule minus GB, 95% CI |
|---|---|---|---|---|---|
| $1 | $1,727 | $484 | **$288** | $388 | -$107 to +$361 |
| $5 | $1,727 | $751 | $472 | **$424** | +$163 to +$555 |
| $25 | $1,727 | $1,740 | $680 | **$624** | +$554 to +$1,789 |

**What held up**
- Gradient boosting beats the single-feature rule at $5 and $25 review cost, and the paired-bootstrap interval excludes zero.
- At $1 review cost the rule's advantage is not significant, and plain logistic regression is the cheapest option.

**What did not**
- Gradient boosting's cost advantage over logistic regression is not established. Its PR-AUC is higher, but the intervals overlap and the cost gap is small. As the incumbent, logistic regression would need roughly 14.8 million transactions per arm to detect GB's edge in a test.
- Probabilities are over-confident in the middle range (see below), which is why GB over-flags at $1.
- CUPED did not help here (see the A/B section).

## Simulated A/B rollout (control = incumbent rule, treatment = gradient boosting, $5 review cost)

![Power curve](results/power_curve.png)

- Effect in the held-out window: **$0.033 saved per transaction** ($327 per 10,000).
- Sample size for 80% power at alpha 0.05: **about 337,000 transactions per arm**. The held-out window has 91,309 in total.
- Simulated power at 10k / 25k / 50k / 100k / 200k per arm: 0.24 / 0.23 / 0.26 / 0.38 / 0.59. The cost metric is dominated by a few large missed frauds, so power is low and moves noisily.
- A/A check (both arms get the control rule): rejection rate 0.017 at 25k per arm and 0.043 at 100k per arm. The test is not inflating false positives; it is conservative on small samples.
- **CUPED removed essentially none of the variance (0.003%).** I tried four pre-treatment covariates (`p x amount`, amount, `p`, capped `p x amount`); each explained under 0.2% of cost variance. CUPED needs a pre-period outcome for the same unit, such as a customer's past fraud losses. This dataset has no customer ID, so the unit is one transaction and there is nothing to adjust on. In a real setting, randomize by customer and use their pre-period loss.

## Method

1. **Data.** 284,807 transactions over about 48 hours. 1,081 exact duplicate rows dropped before splitting, leaving 283,726.
2. **Time split, no shuffling.** Train (before t=90,000s): 147,952 rows, 276 frauds. Calibration (90,000-110,000s): 8,947 rows, 58 frauds. Threshold window (110,000-130,000s): 35,518 rows, 29 frauds. Test (after 130,000s): 91,309 rows, 110 frauds. Test is touched once.
3. **Imbalance.** Logistic regression uses balanced class weights. For boosting I compared no weighting, square-root weighting and fully balanced weighting on the threshold window and kept square-root (PR-AUC 0.686 vs 0.666 and 0.677). With 29 frauds in that window the choice is noisy.
4. **Calibration.** Platt scaling on logit(score), fit on the calibration window, so scores sit on a real probability scale before cost decisions.
5. **Incumbent.** One feature and one threshold, tuned on cost over train plus calibration data. It stands in for a hand-written rule, and it is a weak opponent by design.
6. **Intervals.** Bootstrap over transactions (1,000 resamples) for PR-AUC and for paired cost differences.
7. **A/B simulation.** Every held-out transaction is scored under both rules, so both outcomes are known. Random assignments are drawn with replacement from that pool at several sample sizes (300 simulations each), analyzed with a Welch t-test with and without CUPED.

![Calibration](results/calibration.png)

## Limitations

- **Drift.** The fraud rate was 0.19% in training, 0.65% in the calibration window and 0.12% in test. The calibrator learned the high calibration-window rate, so probabilities run too high in the middle range (for example, bin [0.001, 0.01): predicted 0.26%, observed 0.06% for GB). I did not re-fit on test. Two days of data cannot show longer-run drift.
- **Label delay.** Labels here are immediate. Real chargebacks arrive weeks later, so a live model trains on stale labels and a live test reads out late.
- **Small counts.** 110 test frauds. The cost effect and every interval rests on those, and the power curve resamples from the same window, so it inherits that uncertainty.
- **Cost model is assumed.** Review cost is a guess (hence the three values); missed-fraud cost is the transaction amount and ignores fees, customer churn and repeat fraud.
- **Features are anonymised PCA components**, so nothing here says which behaviors signal fraud.
- **Simulation, not experiment.** Both outcomes per transaction are known, which a live test never has, and transactions are treated as independent although one card's transactions are not.
- **Not tuned.** Fixed hyperparameters, one seed. A tuned model, or a different split point, could shift the ranking of the models.

## Run it

```bash
pip install -r requirements.txt
# put creditcard.csv in data/ (see data/README.md)
python run_pipeline.py        # about 90 seconds, writes results/
python -m pytest -q           # 8 tests
```

Layout: `fraudab/` (data, models, costs, experiment), `tests/`, `run_pipeline.py`, `results/` (JSON and charts).
