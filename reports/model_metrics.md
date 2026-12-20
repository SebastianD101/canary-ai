# Distress model: walk-forward results

Generated from data as of 2026-12-11. Target: a filtered distress 8-K (Item 1.03 / 2.04 / 3.01) within 365 days of a 10-K or 10-Q. Each fold tests one calendar year and trains only on filings at least 365 days before it. Hyperparameters are fixed (no tuning).

Read PR AUC and top-decile precision against the base rate (4.6% pooled): a random ranking scores a PR AUC and a top-10% precision equal to the base rate.

## Pooled out-of-fold

| model | rows | positives | base rate | ROC AUC | PR AUC | top-10% precision | top-10% recall |
|---|---|---|---|---|---|---|---|
| lgbm | 180497 | 8271 | 4.6% | 0.780 | 0.188 | 19.8% | 43.1% |
| logistic | 180497 | 8271 | 4.6% | 0.701 | 0.111 | 13.0% | 28.3% |

## Per fold

| test year | train rows | test rows | positives | base rate | LGBM ROC AUC | LGBM PR AUC | LGBM top-10% recall | logistic ROC AUC | logistic PR AUC |
|---|---|---|---|---|---|---|---|---|---|
| 2016 | 87588 | 20694 | 735 | 3.6% | 0.715 | 0.136 | 38.0% | 0.632 | 0.067 |
| 2017 | 110084 | 19679 | 653 | 3.3% | 0.708 | 0.100 | 34.8% | 0.651 | 0.063 |
| 2018 | 130778 | 18912 | 820 | 4.3% | 0.756 | 0.164 | 40.2% | 0.670 | 0.082 |
| 2019 | 150457 | 18057 | 857 | 4.7% | 0.762 | 0.184 | 39.8% | 0.670 | 0.091 |
| 2020 | 169369 | 17181 | 459 | 2.7% | 0.751 | 0.094 | 37.7% | 0.653 | 0.049 |
| 2021 | 187432 | 18598 | 706 | 3.8% | 0.733 | 0.107 | 33.0% | 0.653 | 0.069 |
| 2022 | 204607 | 18776 | 1548 | 8.2% | 0.821 | 0.319 | 42.4% | 0.750 | 0.219 |
| 2023 | 223205 | 17370 | 1201 | 6.9% | 0.837 | 0.332 | 47.1% | 0.755 | 0.199 |
| 2024 | 241981 | 16023 | 778 | 4.9% | 0.849 | 0.279 | 55.7% | 0.755 | 0.160 |
| 2025 | 259352 | 15207 | 514 | 3.4% | 0.775 | 0.145 | 44.7% | 0.707 | 0.083 |

## Labels

Raw (8-K, item) rows per item: 1.03: 1776, 2.04: 2897, 3.01: 19117. Kept after filters: 1.03: 1776, 2.04: 2481, 3.01: 11046. Distress events (8-Ks with a kept item): 14549 at 4279 companies.

| item | dropped because | rows |
|---|---|---|
| 2.04 | redemption | 274 |
| 2.04 | change_of_control | 142 |
| 3.01 | merger | 2469 |
| 3.01 | late_filing | 2121 |
| 3.01 | governance | 1553 |
| 3.01 | regained_compliance | 1185 |
| 3.01 | voluntary_delisting | 415 |
| 3.01 | exchange_transfer | 276 |
| 3.01 | spac_deadline | 52 |

## What drives the score (mean |SHAP|, final model)

| feature | mean abs SHAP |
|---|---|
| log_assets | 0.409 |
| roa | 0.266 |
| cfo_to_liab | 0.194 |
| current_ratio | 0.169 |
| interest_coverage | 0.107 |
| liab_to_assets | 0.096 |
| leverage_change | 0.081 |
| revenue_growth | 0.076 |
| cash_to_assets | 0.056 |
| filing_lag_days | 0.051 |
| debt_to_assets | 0.047 |
| severe_8k_12m | 0.035 |
| neg_equity | 0.035 |
| is_10k | 0.016 |
