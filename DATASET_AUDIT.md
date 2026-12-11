# Dataset Audit — Explainable Credit Risk Assessment System

**Dataset:** LendingClub accepted loans 2007–2018Q4 (`data/raw/accepted_2007_to_2018Q4.csv`)
**Audit date:** 2026-12-05 · **Scope:** investigation only (no preprocessing, no training, raw CSV untouched)
**Method:** one read-only chunked pass (200k rows/chunk, every value read as string for consistent statistics, ~3.5 min), followed by analysis of the aggregated statistics and of a 10 % random sample of resolved loans (134,319 rows) used only for descriptive checks. Scripts: `audit_work/`.

Companion files: `dataset_column_inventory.csv`, `loan_status_distribution.csv`, `audit_summary.json`. Supporting tables in `audit_work/` (`missing_pct_by_issue_year.csv`, `status_by_issue_year.csv`, `maturity_by_year_term.csv`, `matured_cohort_by_year.csv`, `loans_per_month.csv`, `univariate_auc_screen.csv`).

---

## 1. Executive summary

* **2,260,701 rows × 151 columns**, 1.56 GB on disk. 33 rows are not loans (summary footer lines such as `Total amount funded in policy code 1: …` in the `id` column) → **2,260,668 real loans**. No duplicated rows and no duplicated loan ids.
* **Target:** only 59.5 % of loans have a final outcome. 38.9 % are `Current` and 1.5 % are late or in grace period, which means unresolved. Recommended binary target: **1 = Charged Off + Default, 0 = Fully Paid**. Exclude all unresolved statuses. The 2,749 "Does not meet the credit policy" loans are excluded from the main set and used for sensitivity only.
* **Right-censoring is the biggest modelling risk.** For loans issued in 2016–2018, most are still open at the data snapshot (about March–April 2019). The resolved ones are biased toward early outcomes. Use **matured cohorts only**: 36-month loans issued ≤ 2015-12 (and 60-month loans ≤ 2013-12).
* **Leakage:** 39 columns are post-issuance. These cover payments, recoveries, last FICO, hardship and settlement. Some separate defaults almost perfectly: `last_fico_range_high` univariate AUC 0.94, `recoveries > 0` → 100 % default, `debt_settlement_flag = Y` → 99.97 % default. All 39 must be removed.
* **16 columns are "potentially unsafe".** The most important are `int_rate`, `grade`, `sub_grade` and `installment`. They are set by LendingClub's own risk model after review. They are legitimate at issuance but **not at application**, and they are the strongest non-leaking proxies (AUC ≈ 0.68–0.69). For the primary application-time model, exclude them.
* **Bureau fields are measured at application.** An empirical check confirms this: account-age fields match `issue_d` within ±2 months in 90 % of loans, versus 1 % for the last credit pull.
* **Feature availability changes over time.** 37 extended bureau fields are entirely missing before mid-2012. 14 more fields (`open_acc_6m`, `all_util`, …) exist only from 2016, which makes them unusable with matured cohorts.
* **Class imbalance is moderate:** 20 % default among all resolved loans, 14.9 % in matured cohorts (ratio 1:4 to 1:5.7). Class weighting is enough. Resampling is not needed.
* **Recommended temporal split (36-month, matured):** train 2012–2013 (143,892 loans), validation 2014 (162,570), test 2015 (283,026).
* **Hardware:** the full typed load is about 3.1 GB, so it is feasible on 16 GB. For modelling, read with `usecols` and downcast dtypes. Convert once to Parquet after approval.

---

## 2. Dataset overview

| Item | Value |
|---|---|
| File | `data/raw/accepted_2007_to_2018Q4.csv` (task text says project root, but the file is in `data/raw/`) |
| Size on disk | 1,675,133,810 bytes (1.56 GiB) |
| Rows (incl. footer lines) | 2,260,701 |
| Non-loan footer rows | 33 (text in `id`, all other columns empty) |
| Loan rows | 2,260,668 |
| Columns | 151 |
| Duplicate rows (all columns) | 0 |
| Duplicate rows ignoring `id/url/member_id` | 32 (these are the 33 identical empty footer rows; 0 among real loans) |
| Duplicate `id` | 0 |
| dtypes as pandas would infer | 113 `float64`, 38 `object/str` (`id` becomes object because of footer text; integers become float because of NaN) |
| Memory, default typed load | ≈ 3.1 GB (measured 273 MB per 200k rows with pandas 3 default dtypes) |
| Memory, everything read as string | 3.8 GB |
| Numeric block alone | 1.9 GB as float64, 0.95 GB as float32 |

Column groups (151): identifiers 3 · application (applicant + bureau) 97 · issuance (set by LendingClub) 12 · post-issuance 39. The full per-column inventory, with dtype, missing count and %, unique count, availability, leakage class, recommendation, rationale, first year with <50 % missing and univariate AUC, is in **`dataset_column_inventory.csv`**.

Notable data-quality observations (not fixed, just reported):
* `annual_inc` ranges 0 to 110,000,000. `dti` ranges −1 to 999. `revol_util` goes up to 892 %. These are outliers or sentinel values to handle in preprocessing.
* `policy_code` = 1 for every loan (constant). `member_id` is 100 % empty.
* `term` values have a leading space (`" 36 months"`).
* `home_ownership` has rare levels `ANY` (996), `OTHER` (182) and `NONE` (54).
* `fico_range_low` and `fico_range_high` are perfectly collinear (high = low + 4). Use one of them or their mean.

---

## 3. Target variable analysis (`loan_status`)

| status | count | % | resolved? | recommendation |
|---|---:|---:|---|---|
| Fully Paid | 1,076,751 | 47.63 | yes | **Negative (0)** |
| Current | 878,317 | 38.85 | **no** | **Exclude**: outcome not yet known |
| Charged Off | 268,559 | 11.88 | yes | **Positive (1)** |
| Late (31-120 days) | 21,467 | 0.95 | **no** | **Exclude** (sensitivity: positive) |
| In Grace Period | 8,436 | 0.37 | **no** | **Exclude** |
| Late (16-30 days) | 4,349 | 0.19 | **no** | **Exclude** |
| Does not meet the credit policy. Status:Fully Paid | 1,988 | 0.09 | yes | Exclude from main set (sensitivity: 0) |
| Does not meet the credit policy. Status:Charged Off | 761 | 0.03 | yes | Exclude from main set (sensitivity: 1) |
| Default | 40 | 0.002 | effectively yes | **Positive (1)** |
| (empty: footer rows) | 33 | 0.001 | — | Drop (not loans) |

Reasoning:
* **Fully Paid / Charged Off** are the only terminal outcomes with clear meaning. Charged Off means LendingClub wrote the loan off as a loss, which is the event we want to predict.
* **Default** means 121+ days past due and not yet charged off. LendingClub normally charges off soon after, so it is a credit loss in substance. There are only 40 rows, so the choice has no practical effect. They are grouped with positives.
* **Current, In Grace Period, Late (16-30), Late (31-120)** are *states of a still-open loan*, not outcomes. Labelling Current as 0 would add many future defaults as negatives. Labelling Late as 1 would add loans that later cure. Following the instruction, they are **not assigned to either class**. Late (31-120) is the most likely to end in charge-off, but the file has no roll-rate information that could confirm this. It is used only in a sensitivity definition (C below), never in the main target.
* **"Does not meet the credit policy"** loans (2007–2010 only) were issued under criteria that LendingClub later stopped using. They have resolved outcomes, but they come from a different population (default rate 27.7 %). They are excluded from the main training set because our model targets the current policy population. They can be added with the obvious mapping as a robustness check.
* **Distinction of tasks:** `loan_status` is a snapshot at about March 2019. It supports **default-by-end-of-term for the issued loan**, which is our application-time task. Current/Late statuses would instead support *"future delinquency of an existing loan"*. That is a different problem (behavioural scoring) that would legitimately use payment history. We do not pursue it.

---

## 4. Missing values analysis

Full table: `dataset_column_inventory.csv`. By-year table: `audit_work/missing_pct_by_issue_year.csv`.

**Summary:** 38 columns have no missing values (apart from the 33 footer rows). 38 columns are >90 % missing. 6 columns are 50–90 % missing.

**Excessive missingness (>90 %), recommend removal:**
* `member_id` (100 %), `desc` (94.4 %, only collected until about 2014, so it is a time proxy)
* Joint-application fields: `annual_inc_joint`, `dti_joint`, `verification_status_joint`, `revol_bal_joint` (≈95 %), and all 13 `sec_app_*` fields (95–98 %). They exist only for joint loans from late 2015/2017.
* All hardship fields (99.5 %) and settlement fields (98.5 %). These are leakage anyway.

**High missingness but informative ("structural" missing, keep with a missing-flag or sentinel):**
* `mths_since_last_delinq` (51 %), `mths_since_last_record` (84 %), `mths_since_last_major_derog` (74 %), `mths_since_recent_bc_dlq` (77 %), `mths_since_recent_revol_delinq` (67 %). Missing most likely means *the event never happened*. This interpretation is not stated in the documentation, so it is an assumption to verify. Default rates differ by missingness, but only slightly (missing-indicator AUC ≈ 0.50–0.51).

**Missingness that encodes time (vintage), a key finding:**

| group | columns | missing before | note |
|---|---|---|---|
| Extended bureau (37 cols) | `tot_cur_bal`, `tot_coll_amt`, `total_rev_hi_lim`, `avg_cur_bal`, `bc_util`, `bc_open_to_buy`, `mo_sin_*`, `mort_acc`, `num_*`, `pct_tl_nvr_dlq`, `percent_bc_gt_75`, `tot_hi_cred_lim`, `total_bal_ex_mort`, `total_bc_limit`, `total_il_high_credit_limit`, `mths_since_recent_bc/inq`, `acc_open_past_24mths` | 100 % missing 2007–2011, ~15–54 % in 2012, ≤5 % from 2013 | usable if training starts ≥ 2012 |
| 2016+ bureau (14 cols) | `open_acc_6m`, `open_act_il`, `open_il_12m/24m`, `mths_since_rcnt_il`, `total_bal_il`, `il_util`, `open_rv_12m/24m`, `max_bal_bc`, `all_util`, `inq_fi`, `total_cu_tl`, `inq_last_12m` | 100 % missing until 2015-11 (95 % in 2015) | **unusable** with matured cohorts (≤2015) |
| `desc` | | 0–3 % until 2009 → 100 % from 2015 | drop |

If these columns are imputed and the training window spans the introduction dates, the model can learn "missing ⇒ old vintage" instead of borrower risk.

Low missingness: `emp_title` 7.4 %, `emp_length` 6.5 % (rising over time), `dti` 0.08 %, `revol_util` 0.08 %, `mths_since_recent_inq` 13 % (2012+).

---

## 5. Data leakage investigation

Classification counts: **Safe 96 · Potentially unsafe 16 · Leakage 39** (per-column rationale is in the inventory).

### 5.1 Leakage: post-issuance information (39 columns, remove all)

| group | columns | why |
|---|---|---|
| Target | `loan_status` | the label itself |
| Payments / balances | `total_pymnt`, `total_pymnt_inv`, `total_rec_prncp`, `total_rec_int`, `total_rec_late_fee`, `out_prncp`, `out_prncp_inv`, `last_pymnt_d`, `last_pymnt_amnt`, `next_pymnt_d` | accumulate after issuance and directly reveal the repayment outcome |
| Recovery / collection | `recoveries`, `collection_recovery_fee` | exist only after a charge-off |
| Later credit pulls | `last_credit_pull_d`, `last_fico_range_high`, `last_fico_range_low` | the most recent pull by LendingClub during the loan's life; FICO collapses after default |
| Status-related | `pymnt_plan`, `hardship_flag` | payment-plan or hardship events after issuance |
| Hardship (14) | `hardship_type`, `hardship_reason`, `hardship_status`, `deferral_term`, `hardship_amount`, `hardship_start_date`, `hardship_end_date`, `payment_plan_start_date`, `hardship_length`, `hardship_dpd`, `hardship_loan_status`, `orig_projected_additional_accrued_interest`, `hardship_payoff_balance_amount`, `hardship_last_payment_amount` | hardship programme (dates 2017–2019) |
| Settlement (7) | `debt_settlement_flag`, `debt_settlement_flag_date`, `settlement_status`, `settlement_date`, `settlement_amount`, `settlement_percentage`, `settlement_term` | debt settlement after charge-off |

**Empirical evidence (10 % sample of resolved loans, n = 134,319):**

| check | result |
|---|---|
| `recoveries > 0` | 18,603 loans, **100 %** default (vs 7.3 % when = 0) |
| `total_pymnt < funded_amnt` | 25,217 loans, **100 %** default (vs 1.7 % otherwise) |
| `debt_settlement_flag = Y` | 3,317 loans, **99.97 %** default |
| FICO change (application → last pull), median | defaults −130 points, paid +5 points |
| Univariate AUC (single column, no model) | `last_fico_range_high` 0.938, `settlement_amount` 0.933, `total_rec_prncp` 0.875, `recoveries` 0.844, `collection_recovery_fee` 0.829, `last_pymnt_amnt` 0.819, `total_pymnt` 0.759, `last_credit_pull_d` 0.710 |

For comparison, the best legitimate application feature (`fico_range_low`) has AUC 0.594. A model reaching AUC > 0.9 on this data almost certainly has leakage.

### 5.2 Potentially unsafe (16 columns)

| column | stage | issue | recommendation |
|---|---|---|---|
| `int_rate`, `grade`, `sub_grade` | issuance | output of LendingClub's own credit model after review; not known when the applicant applies; strongest proxy (AUC 0.68–0.69) | exclude from application-time model; allow only in a separate "issuance-time" variant or as a benchmark |
| `installment` | issuance | deterministic function of amount, term and int_rate | same as int_rate |
| `funded_amnt` | issuance | can be reduced during review | use `loan_amnt` |
| `funded_amnt_inv` | issuance | depends on investor demand after listing | drop |
| `verification_status`, `verification_status_joint` | issuance | LendingClub verifies income *after* application; result known before issuance | issuance model only; borderline for application-time (decision needed) |
| `initial_list_status` | issuance | whole/fractional listing, platform policy changed over time | drop |
| `disbursement_method` | issuance | DirectPay introduced ~2017 (time proxy) | drop |
| `policy_code` | issuance | constant (1) | drop |
| `issue_d` | issuance | time axis; as a feature it encodes vintage effects | split/cohort only |
| `id`, `url`, `member_id` | identifier | `id` is monotone in time (AUC 0.54 = time proxy); `member_id` empty | drop |
| `desc` | application | collected only until 2014, so missingness is a time proxy | drop |

### 5.3 Indirect leakage and target proxies

* **Vintage proxies:** `id`, `issue_d`, `desc` missingness, `disbursement_method`, and the missingness pattern of the 2012+ and 2016+ bureau groups. They capture *when* a loan was issued, and default rates vary by year (13.7–36 % by year×term). Exclude them or handle them explicitly.
* **Right-censoring proxy (major):** in recent years only loans that resolved quickly are labelled. Their default rate is inflated for 2016–2017 (23 %) and deflated for 2018 (15.8 %). This is not a column, but a label-selection leak. Matured cohorts remove it.
* **LendingClub's model outputs** (`grade`, `int_rate`) as proxies: see 5.2.
* **Bureau timing check.** The question was whether bureau fields were refreshed after issuance. If so, they would be leakage. We compared the oldest-account age (max of `mo_sin_old_rev_tl_op`, `mo_sin_old_il_acct`) with months elapsed since `earliest_cr_line`:
  * up to `issue_d`: **89.98 %** within ±2 months, median difference 0
  * up to `last_credit_pull_d`: 1.09 % within ±2 months, median difference −35 months

  → Bureau attributes were captured at application/issuance time, not refreshed. This was verified directly only for the account-age fields and is inferred for the other bureau fields of the same pull.
* **Joint / sec_app fields** show AUC 0.59–0.66, but only on 1.4 % coverage, and they exist only in recent, unmatured vintages. They are not useful.
* **Fairness proxies:** `zip_code` and `addr_state` (geography) can act as proxies for protected attributes. `emp_title` is free text. Recommend excluding `zip_code` and `emp_title` from the baseline.

---

## 6. Feature availability

| stage | definition | columns |
|---|---|---|
| **Application-time** (97) | entered by applicant or pulled from credit bureau for the application | applicant: `loan_amnt`, `term`, `purpose`, `emp_title`, `emp_length`, `home_ownership`, `annual_inc`, `title`, `desc`, `zip_code`, `addr_state`, `dti`, `application_type`, `annual_inc_joint`, `dti_joint`; bureau: `fico_range_*`, `earliest_cr_line`, `delinq_2yrs`, `inq_last_6mths`, `open_acc`, `pub_rec`, `revol_bal`, `revol_util`, `total_acc`, … (all 37 extended + 14 2016+ bureau fields, 13 `sec_app_*`, `revol_bal_joint`) |
| **Loan-issuance** (12) | decided by LendingClub during review/funding | `int_rate`, `grade`, `sub_grade`, `installment`, `funded_amnt`, `funded_amnt_inv`, `verification_status`, `verification_status_joint`, `initial_list_status`, `policy_code`, `disbursement_method`, `issue_d` |
| **Post-issuance** (39) | observed during loan life | see §5.1 |
| Identifiers (3) | | `id`, `member_id`, `url` |

### Recommended safe feature set (primary: application-time, matured 36-month cohorts)

**Tier 1: available for all vintages (2007+), 26 columns:**
`loan_amnt, term*, purpose, emp_length, home_ownership, annual_inc, addr_state, dti, delinq_2yrs, earliest_cr_line, fico_range_low, fico_range_high, inq_last_6mths, mths_since_last_delinq, mths_since_last_record, open_acc, pub_rec, revol_bal, revol_util, total_acc, collections_12_mths_ex_med, acc_now_delinq, chargeoff_within_12_mths, delinq_amnt, pub_rec_bankruptcies, tax_liens`
(*`term` is constant if the model is restricted to 36-month loans. `earliest_cr_line` becomes useful only after conversion to credit-history length relative to `issue_d` in feature engineering.)

**Tier 2: extended bureau, available from mid-2012, 37 columns:**
`tot_coll_amt, tot_cur_bal, total_rev_hi_lim, acc_open_past_24mths, avg_cur_bal, bc_open_to_buy, bc_util, mo_sin_old_il_acct, mo_sin_old_rev_tl_op, mo_sin_rcnt_rev_tl_op, mo_sin_rcnt_tl, mort_acc, mths_since_recent_bc, mths_since_recent_bc_dlq, mths_since_recent_inq, mths_since_recent_revol_delinq, mths_since_last_major_derog, num_accts_ever_120_pd, num_actv_bc_tl, num_actv_rev_tl, num_bc_sats, num_bc_tl, num_il_tl, num_op_rev_tl, num_rev_accts, num_rev_tl_bal_gt_0, num_sats, num_tl_120dpd_2m, num_tl_30dpd, num_tl_90g_dpd_24m, num_tl_op_past_12m, pct_tl_nvr_dlq, percent_bc_gt_75, tot_hi_cred_lim, total_bal_ex_mort, total_bc_limit, total_il_high_credit_limit`

**Optional issuance-time variant** (not for a new-applicant model): + `int_rate, grade, sub_grade, installment, verification_status`.

**Excluded although not leakage:** `emp_title`, `title`, `desc`, `zip_code`, `application_type` (almost all "Individual" before late 2015), joint and `sec_app_*` fields, and the 2016+ bureau group.

---

## 7. Class imbalance

| definition | positives | negatives | default % | non-default % | ratio (neg:pos) |
|---|---:|---:|---:|---:|---:|
| A. Charged Off + Default vs Fully Paid (all years) | 268,599 | 1,076,751 | 19.96 | 80.04 | 4.01 |
| B. A + "does not meet policy" variants | 269,360 | 1,078,739 | 19.98 | 80.02 | 4.00 |
| C. B + Late (31-120) as default (sensitivity) | 290,827 | 1,078,739 | 21.23 | 78.77 | 3.71 |
| **D. B restricted to matured cohorts** (36m ≤ 2015-12, 60m ≤ 2013-12) | 100,546 | 575,756 | **14.87** | 85.13 | **5.73** |
| Proposed split, 36m only, 2012–2015 | 82,728 | 506,760 | 14.0 | 86.0 | ≈ 6.1 |

Definition A overstates the true default rate (20 % vs about 15 %) because of right-censoring. This shows clearly why cohort filtering matters.

**Recommendation:** the imbalance is moderate, not extreme. During model development, investigate **class weighting** first (`class_weight='balanced'`, XGBoost `scale_pos_weight ≈ 6`, CatBoost `auto_class_weights`). Resampling (SMOTE, undersampling) is not needed and distorts probability calibration, which matters for a PD/credit-risk system. Evaluate with ROC-AUC, PR-AUC, KS, Brier score and calibration curves, not accuracy. Choose the decision threshold on validation. No resampling was performed.

---

## 8. Temporal analysis

**Date ranges:**

| column | min | max |
|---|---|---|
| `issue_d` | 2007-06 | 2018-12 (139 months) |
| `earliest_cr_line` | 1933-03 | 2015-11 |
| `last_pymnt_d` | 2007-12 | 2019-03 |
| `last_credit_pull_d` | 2007-05 | 2019-04 |
| `next_pymnt_d` | 2008-01 | 2019-05 |
| hardship dates | 2017-01 | 2019-06 |
| `settlement_date` | 2009-03 | 2019-03 |

→ **Data snapshot ≈ March/April 2019** (inferred from the maximum payment and pull dates; LendingClub does not document it in this file).

**Loans per year and outcome status at snapshot:**

| issue year | loans | still open % | default rate among resolved % |
|---|---:|---:|---:|
| 2007 | 603 | 0 | 26.2 |
| 2008 | 2,393 | 0 | 20.7 |
| 2009 | 5,281 | 0 | 13.7 |
| 2010 | 12,537 | 0 | 14.0 |
| 2011 | 21,721 | 0 | 15.2 |
| 2012 | 53,367 | 0 | 16.2 |
| 2013 | 134,814 | 0.01 | 15.6 |
| 2014 | 235,629 | 5.3 | 18.5 |
| 2015 | 421,095 | 10.8 | 20.2 |
| 2016 | 434,407 | 32.5 | 23.3 |
| 2017 | 443,579 | 61.8 | 23.1 |
| 2018 | 495,242 | 88.6 | 15.8 |

Monthly volume grows from about 24–172 loans per month in 2007 to 33k–46k per month in 2018 (`audit_work/loans_per_month.csv`). There is strong growth until 2015, then a plateau.

**By term (36-month loans):** still-open share is 0 % up to 2014 and 0.05 % in 2015, then 28 % / 60 % / 88 % for 2016 / 2017 / 2018. **60-month loans** are already 17 % open for the 2014 cohort and 33 % for 2015, and their resolved default rates there (31–36 %) are inflated.

### Recommended temporal split

Population: **36-month loans**, statuses Fully Paid / Charged Off / Default, issued ≤ 2015-12. All of these cohorts are fully matured by the snapshot.

| set | issue_d | resolved loans | default % |
|---|---|---:|---:|
| Train | 2012-01 … 2013-12 | 143,892 | 12.7 |
| Validation | 2014-01 … 2014-12 | 162,570 | 13.7 |
| Test (out-of-time) | 2015-01 … 2015-12 | 283,026 | 14.9 |

* 2007–2011 (31,534 loans, including 2,749 "does not meet policy" loans) can be added to training only if the Tier-2 bureau features are dropped or flagged. Otherwise their 100 % missingness becomes a vintage signal.
* **Alternative** (if 60-month loans must be included): matured 60-month loans exist only up to 2013, so they could appear in training only. A "both terms" test set would require unmatured 2014+ 60-month loans and would be biased. That is why the 36-month restriction is recommended.
* **Not recommended:** a random split, or a split using 2016–2018 as test (censored labels).

### How to avoid temporal leakage

1. Split **by `issue_d` first**, before any statistic is computed (imputation values, scaling, encoders, WOE bins, feature selection, class weights). Fit everything on train only.
2. Do not use `issue_d`, `id` or other vintage proxies as features.
3. Use only cohorts whose outcome window (36 months) has fully elapsed. Do not label unresolved loans.
4. Hyper-parameter tuning: use the validation year, or time-ordered CV (expanding window), never shuffled K-fold across years.
5. Keep the test year untouched until the final evaluation.
6. Limitation: train labels for late-2013 loans became known only in 2016. A truly "as-of" deployment simulation would have a gap of about 3 years between training data and scoring date. This is standard for PD models with a fixed outcome window, and it should be stated in the presentation.

---

## 9. Hardware and performance

Machine: i5-13420H, 16 GB RAM (about 3 GB was free during the audit with other apps open), RTX 3050 Ti 6 GB, 512 GB SSD.

* **Feasibility:** yes. A full typed load is about 3.1 GB, with a peak of roughly 2× during parsing. The audit scan of all 2.26M rows with heavy per-column statistics took 3.5 minutes. A plain pandas read of 200k rows takes 0.8 s, so a full read takes about 10–20 s.
* **Reading strategy:** use `pd.read_csv(..., usecols=[~65 safe cols + loan_status + issue_d + term], dtype={...})` with explicit dtypes: `float32` for numeric columns and `category` for low-cardinality strings (`grade`, `purpose`, `home_ownership`, `addr_state`, `emp_length`, `term`, `loan_status`). Filter rows (status, term, cohort) immediately. The resulting modelling frame (about 590k rows × 65 cols) is about **0.2–0.4 GB**.
* **Chunking:** not required for the modelling subset. It is recommended for whole-file passes, such as a Parquet conversion (`chunksize` 200k–500k) or `pyarrow.csv` streaming. Close the browser and other heavy apps if loading all 151 columns.
* **Parquet (after approval, in phase 2):** convert once into `data/interim/` with explicit dtypes and zstd compression. Expected size is about 300–500 MB for all columns, or less for a usecols subset. Write only data; do not drop or modify columns there. Later reads take about 1–3 s and allow column projection. Leave the raw CSV untouched.
* **Sampling for first experiments:** a stratified 10–20 % sample of the training years (by year × target), about 15–30k rows, is enough to iterate on preprocessing and SHAP quickly. Do not sample the test set. SHAP TreeExplainer on 5–10k rows is fast on CPU.
* **GPU:** XGBoost (`device='cuda'`) and CatBoost (`task_type='GPU'`) fit easily into 6 GB VRAM at this data size. CPU training is also fine (minutes).
* No large intermediate files were created during this audit. `audit_work/` holds about 18 MB in total, mostly the 10 % sample in Parquet, which can be deleted once you approve.

---

## 10. Risks and recommendations

| # | risk | severity | recommendation |
|---|---|---|---|
| 1 | Post-issuance leakage (39 cols) | critical | drop all; add an automated check in the pipeline that fails if any leakage column is present |
| 2 | Right-censoring / unresolved statuses | critical | matured 36-month cohorts only; never label Current/Late |
| 3 | LendingClub grade/int_rate as features | high | exclude from application-time model; optional issuance-time comparison model |
| 4 | Vintage proxies via missingness / id / issue_d | high | train window ≥ 2012 with Tier-2, or drop Tier-2 when using 2007–2011 |
| 5 | Selection bias: only *accepted* loans | high (cannot be fixed with this file) | state explicitly: the model estimates PD for applicants LendingClub would have approved; reject inference needs the rejected-loans file, and even that lacks outcomes |
| 6 | Population drift 2012→2015 (volume ×5, credit policy changes) | medium | out-of-time test, monitor calibration by year |
| 7 | Outliers / sentinels (`dti` −1/999, `annual_inc` 0, `revol_util` > 100) | medium | handle in preprocessing (fit on train) |
| 8 | Fairness proxies (`zip_code`, `addr_state`, `emp_title`) | medium | exclude zip/emp_title; discuss addr_state in report |
| 9 | Column semantics from secondary copies of the data dictionary | low–medium | empirical timing test done; mark residual uncertainty in report |
| 10 | Modest RAM headroom with other apps open | low | usecols + dtypes; close apps for full-file passes |

---

## 11. Proposed next steps (awaiting approval; nothing started)

1. Approve decisions: (a) the target definition, (b) 36-month-only matured cohorts, (c) excluding `grade/int_rate/installment/verification_status`, (d) the train start year (2012 with Tier-2, or 2007 without).
2. Phase 2: build a reproducible loader (`src/`) with usecols, dtypes, row filters, and an explicit leakage blacklist plus an assertion; optionally create a one-time Parquet copy in `data/interim/`.
3. Preprocessing fit on train only: outliers, missing flags for structural NaNs, `earliest_cr_line` → credit-history months, categorical encoding.
4. Baselines: logistic regression (interpretable scorecard) → XGBoost/CatBoost with class weights; out-of-time evaluation (AUC, PR-AUC, KS, Brier, calibration).
5. Explainability: SHAP global and local explanations, and a check that no top feature is a vintage proxy.

---

## Appendix: sources and uncertainty

* Column meanings: public copies of LendingClub's `LCDataDictionary.xlsx` (LoanStats sheet), e.g. [rdocumentation creditmodel::lendingclub](https://www.rdocumentation.org/packages/creditmodel/versions/1.0/topics/lendingclub) and [a published data-cleaning write-up](https://daniellecrumley.github.io/LendingClubProject/Data-Cleaning.html). The official dictionary is not included in the project folder. `last_fico_*` is defined as the *last* FICO pulled, and `recoveries` as post-charge-off gross recovery, which matches the classification above.
* Inferred, not documented in the file: the snapshot date, "missing = event never happened" for the `mths_since_*` fields, and Default ≈ eventual charge-off.
* Univariate AUCs are a descriptive screen (rank statistic of one column vs the label on a 10 % sample, categorical columns via in-sample target rate). They are not a trained model.
