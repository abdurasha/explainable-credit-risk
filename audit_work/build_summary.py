"""Builds audit_summary.json from pass2 results + audit decisions."""
import json, pandas as pd
r = json.load(open("audit_work/pass2_results.json"))
inv = pd.read_csv("dataset_column_inventory.csv")
L = lambda cls: inv.loc[inv.leakage_classification == cls, "column_name"].tolist()
A = lambda st: inv.loc[inv.feature_availability == st, "column_name"].tolist()
tier1 = ("loan_amnt term purpose emp_length home_ownership annual_inc addr_state dti delinq_2yrs earliest_cr_line "
         "fico_range_low fico_range_high inq_last_6mths mths_since_last_delinq mths_since_last_record open_acc pub_rec "
         "revol_bal revol_util total_acc collections_12_mths_ex_med acc_now_delinq chargeoff_within_12_mths "
         "delinq_amnt pub_rec_bankruptcies tax_liens").split()
tier2 = ("tot_coll_amt tot_cur_bal total_rev_hi_lim acc_open_past_24mths avg_cur_bal bc_open_to_buy bc_util "
         "mo_sin_old_il_acct mo_sin_old_rev_tl_op mo_sin_rcnt_rev_tl_op mo_sin_rcnt_tl mort_acc mths_since_recent_bc "
         "mths_since_recent_bc_dlq mths_since_recent_inq mths_since_recent_revol_delinq mths_since_last_major_derog "
         "num_accts_ever_120_pd num_actv_bc_tl num_actv_rev_tl num_bc_sats num_bc_tl num_il_tl num_op_rev_tl "
         "num_rev_accts num_rev_tl_bal_gt_0 num_sats num_tl_120dpd_2m num_tl_30dpd num_tl_90g_dpd_24m "
         "num_tl_op_past_12m pct_tl_nvr_dlq percent_bc_gt_75 tot_hi_cred_lim total_bal_ex_mort total_bc_limit "
         "total_il_high_credit_limit").split()
assert all(c in set(inv.column_name) for c in tier1 + tier2)
summary = {
  "audit_date": "2026-12-05",
  "dataset": r["overview"] | {"snapshot_date_inferred": "2019-03/2019-04 (max last_pymnt_d 2019-03, max last_credit_pull_d 2019-04)"},
  "memory": r["memory"] | {"typed_full_load_estimate_gb": 3.1, "all_string_load_gb": r["overview"]["memory_all_as_string_gb"]},
  "loan_status_distribution": r["loan_status"],
  "target_recommendation": {
    "positive_class_1": ["Charged Off", "Default"],
    "negative_class_0": ["Fully Paid"],
    "excluded_unresolved": ["Current", "In Grace Period", "Late (16-30 days)", "Late (31-120 days)"],
    "excluded_by_default_sensitivity_only": ["Does not meet the credit policy. Status:Fully Paid",
                                              "Does not meet the credit policy. Status:Charged Off"],
    "excluded_non_loan_rows": 33,
    "cohort_filter": "Only matured cohorts: 36-month loans issued <= 2015-12 (and 60-month <= 2013-12 if 60m kept)",
  },
  "class_imbalance": r["class_imbalance"],
  "class_imbalance_recommendation": "Moderate imbalance (~1:4 to 1:6). Investigate class weighting (scale_pos_weight / class_weight) first; "
                                    "resampling not required. Evaluate with ROC-AUC, PR-AUC, Brier score and calibration, not accuracy.",
  "leakage": {"leakage_columns": L("Leakage"), "potentially_unsafe_columns": L("Potentially unsafe"),
              "safe_columns_count": len(L("Safe")), "evidence": r["leakage_evidence"],
              "bureau_timing_test": r["bureau_timing_test"],
              "top_univariate_auc": [{k: d[k] for k in ("column_name", "univariate_auc", "leakage_classification")}
                                     for d in r["top_univariate_auc"][:15]]},
  "feature_availability": {"application": A("application"), "issuance": A("issuance"),
                           "post_issuance": A("post_issuance"), "identifier": A("identifier")},
  "recommended_feature_set": {
    "tier1_application_available_2007_plus": tier1,
    "tier2_application_bureau_available_mid_2012_plus": tier2,
    "issuance_only_variant_not_for_application_model": ["int_rate", "grade", "sub_grade", "installment", "verification_status"],
    "excluded_safe_but_unusable": ["emp_title", "title", "desc", "zip_code", "annual_inc_joint", "dti_joint",
                                   "revol_bal_joint", "sec_app_*", "open_acc_6m group (2016+ only)"],
  },
  "missing_values": r["inventory_counts"],
  "temporal": {"date_min": r["temporal"]["date_min"], "date_max": r["temporal"]["date_max"],
               "loans_per_year": r["temporal"]["loans_per_year"],
               "by_issue_year": r["temporal"]["by_year"]},
  "temporal_split_recommendation": {
    "population": "36-month loans, resolved status, matured cohorts",
    "train": "issue_d 2012-01..2013-12 (optionally 2007-06..2013-12 with missing flags for tier-2 bureau fields)",
    "validation": "issue_d 2014-01..2014-12",
    "test": "issue_d 2015-01..2015-12",
    "counts_36m_resolved": {"2007_2011": 31534, "2012": 43470, "2013": 100422, "2014": 162570, "2015": 283026},
  },
  "hardware": {"full_dataset_processable_locally": True,
               "notes": "Full typed load ~3.1 GB (peak ~2x during parsing); with usecols (~65 safe cols + target/date), "
                        "float32 and category dtypes the modelling frame for matured 36m loans is ~0.3-0.5 GB."},
  "unresolved_issues": [
    "CSV is at data/raw/, not project root as written in the task.",
    "Only accepted loans are present: no rejected applications -> selection bias (reject inference not possible with this file).",
    "Official LendingClub data dictionary not in the project; column semantics taken from public copies of LCDataDictionary and verified empirically only for bureau timing.",
    "Decision needed: application-time model excludes grade/int_rate/verification_status; confirm or build issuance-time variant too.",
    "Decision needed: keep 60-month loans (only matured up to 2013) or model 36-month loans only.",
    "Tier-2 bureau fields missing for all 2007-2011 loans; open_acc_6m group exists only from 2016 (unusable with matured cohorts).",
    "Data-quality outliers: annual_inc 0..1.1e8, dti -1..999, revol_util up to 892.",
  ],
}
json.dump(summary, open("audit_summary.json", "w"), indent=2, default=str)
print("ok", len(L("Leakage")), len(L("Potentially unsafe")))
