"""Manual column catalog: availability stage, leakage class, rationale, recommendation.

Basis: LendingClub data dictionary (LCDataDictionary.xlsx, 'LoanStats' sheet) definitions,
plus empirical checks in pass2_analysis.py. Stages:
  application  - provided by applicant or pulled from credit bureau when applying
  issuance     - set by LendingClub during review/approval/funding, known at issue_d
  post_issuance- only observable after the loan is issued (payments, status, hardship...)
  identifier   - row identifiers / metadata
"""

S, P, L = "Safe", "Potentially unsafe", "Leakage"

CATALOG = {}


def add(cols, stage, leak, why, rec):
    for c in cols.split():
        CATALOG[c] = dict(feature_availability=stage, leakage_classification=leak,
                          rationale=why, recommendation=rec)


# ---------------- identifiers ----------------
add("id", "identifier", P, "Sequential loan id: no borrower information, monotone in time (proxy for issue date).",
    "Drop as feature; keep only as row key")
add("member_id", "identifier", P, "Borrower id; 100% missing in this release.", "Drop")
add("url", "identifier", P, "Listing URL containing the loan id; no information.", "Drop")

# ---------------- application: applicant-provided ----------------
add("loan_amnt term purpose home_ownership annual_inc addr_state application_type emp_length",
    "application", S, "Entered by the applicant on the application.", "Keep (core feature)")
add("dti", "application", S, "DTI computed from stated income and bureau debt at application (excludes the LC loan).",
    "Keep; clean negative / extreme values")
add("emp_title", "application", S, "Free-text job title from application; very high cardinality, inconsistent spelling.",
    "Exclude initially (or coarse text grouping later)")
add("title", "application", S, "Free-text loan title chosen by borrower; largely duplicates `purpose`.",
    "Drop (redundant with purpose)")
add("desc", "application", P, "Free-text description; collected only until ~2014, so missingness encodes vintage.",
    "Drop (missing >90%, time proxy)")
add("zip_code", "application", S, "First 3 digits of ZIP from application (masked 'xxx').",
    "Optional; high cardinality, fairness/proxy risk (geography)")
add("annual_inc_joint dti_joint", "application", S, "Joint-application income / DTI; only for joint loans (from ~2015-10).",
    "Keep only with explicit joint handling, else drop")

# ---------------- application: credit bureau at application ----------------
bureau = """delinq_2yrs earliest_cr_line fico_range_low fico_range_high inq_last_6mths mths_since_last_delinq
mths_since_last_record open_acc pub_rec revol_bal revol_util total_acc collections_12_mths_ex_med
mths_since_last_major_derog acc_now_delinq tot_coll_amt tot_cur_bal total_rev_hi_lim acc_open_past_24mths
avg_cur_bal bc_open_to_buy bc_util chargeoff_within_12_mths delinq_amnt mo_sin_old_il_acct mo_sin_old_rev_tl_op
mo_sin_rcnt_rev_tl_op mo_sin_rcnt_tl mort_acc mths_since_recent_bc mths_since_recent_bc_dlq mths_since_recent_inq
mths_since_recent_revol_delinq num_accts_ever_120_pd num_actv_bc_tl num_actv_rev_tl num_bc_sats num_bc_tl num_il_tl
num_op_rev_tl num_rev_accts num_rev_tl_bal_gt_0 num_sats num_tl_120dpd_2m num_tl_30dpd num_tl_90g_dpd_24m
num_tl_op_past_12m pct_tl_nvr_dlq percent_bc_gt_75 pub_rec_bankruptcies tax_liens tot_hi_cred_lim total_bal_ex_mort
total_bc_limit total_il_high_credit_limit"""
add(bureau, "application", S,
    "Credit-bureau attribute from the pull made for the application (dictionary wording has no 'last/current' qualifier; "
    "timing verified empirically via mo_sin_old_* vs earliest_cr_line/issue_d).",
    "Keep (check missingness by vintage)")
add("open_acc_6m open_act_il open_il_12m open_il_24m mths_since_rcnt_il total_bal_il il_util open_rv_12m open_rv_24m "
    "max_bal_bc all_util inq_fi total_cu_tl inq_last_12m", "application", S,
    "Bureau attribute added by LendingClub only from ~2015-12; earlier loans are structurally missing.",
    "Keep only if training window starts >= 2016, else drop or add missing flag (vintage proxy risk)")
add("revol_bal_joint sec_app_fico_range_low sec_app_fico_range_high sec_app_earliest_cr_line sec_app_inq_last_6mths "
    "sec_app_mort_acc sec_app_open_acc sec_app_revol_util sec_app_open_act_il sec_app_num_rev_accts "
    "sec_app_chargeoff_within_12_mths sec_app_collections_12_mths_ex_med sec_app_mths_since_last_major_derog",
    "application", S, "Co-borrower bureau data at application; only joint loans from ~2017-03.",
    "Drop for baseline (≈95% missing; joint loans rare)")

# ---------------- issuance: set by LendingClub ----------------
add("int_rate grade sub_grade", "issuance", P,
    "Assigned by LendingClub's own risk model after review: known at issuance but NOT at application; "
    "strong target proxy (it is another model's PD estimate).",
    "Exclude from application-time model; use only in an issuance-time variant / as benchmark")
add("installment", "issuance", P, "Derived from loan_amnt, term and int_rate -> inherits int_rate.",
    "Exclude from application-time model (issuance variant only)")
add("funded_amnt", "issuance", P, "Amount actually funded (can be below requested after review).",
    "Exclude; use loan_amnt")
add("funded_amnt_inv", "issuance", P, "Amount funded by investors: depends on investor demand during listing (after application).",
    "Drop")
add("verification_status", "issuance", P,
    "Income verification is done by LC during review, after application; outcome known before issuance.",
    "Keep for issuance-time model; for application-time treat with caution (known shortly after application)")
add("verification_status_joint", "issuance", P, "Joint income verification status, set during review.",
    "Drop for baseline")
add("initial_list_status", "issuance", P, "Whole/fractional listing chosen by LC at listing; policy changed over time.",
    "Exclude (platform/time artefact, not borrower risk)")
add("policy_code", "issuance", P, "Policy code; constant in this file.", "Drop (no variance)")
add("disbursement_method", "issuance", P, "Cash vs DirectPay; DirectPay introduced ~2017 (time proxy).", "Drop")
add("issue_d", "issuance", P, "Month the loan was issued; defines the time axis.",
    "Use only for temporal split / cohort filtering, not as model feature")

# ---------------- post-issuance: target & performance ----------------
add("loan_status", "post_issuance", L, "Target variable: current status at data snapshot.", "Use only to build target")
pay = ("out_prncp out_prncp_inv total_pymnt total_pymnt_inv total_rec_prncp total_rec_int total_rec_late_fee "
       "last_pymnt_d last_pymnt_amnt next_pymnt_d")
add(pay, "post_issuance", L, "Payment history / outstanding balance after issuance; directly reveals repayment outcome.", "Drop")
add("recoveries collection_recovery_fee", "post_issuance", L, "Post charge-off recoveries / fees: non-zero essentially only for defaults.", "Drop")
add("pymnt_plan", "post_issuance", L, "Payment plan put in place for a struggling borrower (post-issuance event).", "Drop")
add("last_credit_pull_d last_fico_range_high last_fico_range_low", "post_issuance", L,
    "Latest credit pull/FICO made by LC during loan life (up to the snapshot); FICO collapses after default.", "Drop")
add("hardship_flag hardship_type hardship_reason hardship_status deferral_term hardship_amount hardship_start_date "
    "hardship_end_date payment_plan_start_date hardship_length hardship_dpd hardship_loan_status "
    "orig_projected_additional_accrued_interest hardship_payoff_balance_amount hardship_last_payment_amount",
    "post_issuance", L, "Hardship programme data: borrower entered hardship after issuance (2017+ programme).", "Drop")
add("debt_settlement_flag debt_settlement_flag_date settlement_status settlement_date settlement_amount "
    "settlement_percentage settlement_term", "post_issuance", L,
    "Debt settlement after charge-off: exists only for defaulted loans -> direct target proxy.", "Drop")
