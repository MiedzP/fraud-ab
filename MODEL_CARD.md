# Model card: fraud-ab fraud scorers

Covers the two models in this repo, logistic regression and gradient boosting. Every number here comes from `results/results.json` and the README; nothing was re-run for this card.

## Model details

| | Logistic regression | Gradient boosting |
|---|---|---|
| Implementation | scikit-learn `LogisticRegression(C=0.1, class_weight="balanced")` after `StandardScaler` | scikit-learn `HistGradientBoostingClassifier` (300 iterations, learning rate 0.05, max depth 5, L2 1.0, seed 0) |
| Imbalance handling | balanced class weights | square-root positive weight, picked from three schemes on the threshold window (PR-AUC 0.686 vs 0.666 and 0.677) |
| Calibration | Platt scaling on logit(score), fit on a separate calibration window | same |
| Code | `fraudab/models.py` | `fraudab/models.py` |

Version: this repository's `main` branch. Fixed hyperparameters, one seed, no tuning.

## Intended use

- **In scope:** a research and portfolio exercise on how to evaluate a fraud model on a later time window, turn scores into cost-based decisions and size an A/B test.
- **Out of scope:** scoring real transactions, making decisions about real customers or cards, or use on any dataset other than the one below. Nothing here shows the models work outside this dataset.

## Data

- **Source:** ULB / Worldline credit-card fraud dataset, 284,807 European card transactions over two days in September 2013, 492 labeled frauds, features V1-V28 (anonymized PCA components), `Time`, `Amount`, `Class`. Database licence DbCL 1.0. The file is not in the repo.
- **Cleaning:** 1,081 exact duplicate rows dropped before splitting, leaving 283,726.
- **Splits by time, no shuffling:** train 147,952 rows (276 frauds); calibration 8,947 (58); threshold 35,518 (29); test 91,309 (110). The test window was used once.

## Metrics (test window, 0.12% base rate)

| | PR-AUC (95% bootstrap CI) | Brier skill vs training base rate |
|---|---|---|
| Logistic regression | 0.670 (0.576-0.756) | 0.54 |
| Gradient boosting | 0.789 (0.711-0.860) | 0.68 |

Cost per 10,000 transactions at a $5 review cost: no flags $1,727; single-feature rule $751; logistic regression $472; gradient boosting $424. Gradient boosting beats the rule by about $327 per 10,000 (95% CI $163-$555, paired bootstrap). Its edge over logistic regression is not established.

## Known weaknesses

- **Drift.** Fraud rate was 0.19% in training, 0.65% in the calibration window and 0.12% in test. The calibrator learned the high calibration-window rate, so probabilities run too high in the mid range (bin 0.001-0.01: predicted 0.26%, observed 0.06% for gradient boosting).
- **Small counts.** 110 test frauds; every interval rests on them.
- **Short window.** Two days of data cannot show longer-run drift.
- **Labels arrive instantly here.** Real chargebacks come weeks later.
- **Assumed costs.** Review cost is a guess; missed-fraud cost is the transaction amount only.
- **Not tuned.** A different split point or tuned model could change the ranking.

## Fairness and privacy

- **Not assessed.** Features are anonymized, and the dataset has no customer, demographic or location fields, so performance cannot be broken down by any group. That is a gap, not evidence of no bias.
- **Privacy.** The data is public and anonymized. The card holders are not identifiable from it, but no re-identification test was run.
- **Real use would need:** per-segment error rates, a review of whether the features proxy for protected traits, a human review path for flagged customers and a plan for label delay.

## Monitoring (for any real deployment)

Not implemented. A deployment would track the fraud rate, score distribution and calibration by week, and re-fit the calibrator when they shift.
