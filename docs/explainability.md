Explainability: local SHAP explanations (TASK 11)
Scope: local explanations of the frozen XGB A model (Scenario A, application-time features) for one application or a small batch. LR A explanations and global importance are out of scope for this version.

Nothing in this layer fits, refits, recalibrates or changes thresholds. Test 2015 is not used: the method needs no background data set.

Modules
File	Role
src/credit_risk/explain.py	ExplainingPredictor (subclass of CreditRiskPredictor, no overridden methods): exact TreeSHAP values for the 99 model columns, raw and calibrated spaces, per-row checks
src/credit_risk/feature_groups.py	build_feature_map: the 99 columns mapped to 66 groups of raw input fields; group_contributions
src/credit_risk/explain_report.py	build_local_report -> LocalReport (ranked groups, top-k, waterfall table, text); plot_waterfall (matplotlib, optional)
tests/test_explain.py, tests/test_explain_report.py	32 tests on the golden fixture (Val 2014)
Method
The application goes through the predictor's own path: validation -> build_features (with the dtype anchor) -> raw probability -> Platt once -> flag. The PD shown with an explanation is this predictor output. It is never reconstructed from SHAP values.
The same 99-column matrix is passed to XGBoost's native, exact, path-dependent TreeSHAP: booster.predict(DMatrix(X), pred_contribs=True, iteration_range=(0, 636)). Exactly the 636 trees used for prediction (best_iteration 635) are explained; the file holds 686 rounds, and using all of them would change the values (by up to about 0.1).
Path check per row: sigmoid(sum(phi_raw) + bias_raw) must equal the scored raw probability within 1e-5, otherwise ExplanationError.
Output spaces
Raw margin: phi_raw (99 values) + bias_raw add up to the XGB margin, the log-odds of the raw model probability. The raw probability is not a PD (the model was trained with scale_pos_weight), so raw values are not presented as PD effects.
Calibrated log-odds (default for display): Platt scaling is affine in log-odds, logit(PD) = a * margin + b with a = 0.97948, b = -1.84752. Therefore phi_cal = a * phi_raw and bias_cal = a * bias_raw + b add up to logit(PD). This is an exact rescaling, not an approximation.
Base value: bias_cal = -1.8354 log-odds (PD 13.8%). It is the model's cover-weighted expected margin mapped through Platt, a reference point of the model, not the observed default rate of any portfolio.

Additivity status per row
mapping_status	meaning	mapping_exact
exact	`	sum(phi_cal) + bias_cal - logit(PD)
clipped	raw probability was clipped to [1e-9, 1 - 1e-9] before Platt (margin above ~16.6 or below ~-20.7)	False
float32_precision	not clipped, but the float32 raw probability lost precision (only for margins above ~+5.5)	False
Rows that are not exact are flagged, not rejected. On Val 2014 all rows are exact (full set: max residual 4.5e-6; margin range -3.78 to 2.37).

From 99 columns to 66 groups
Every model column belongs to exactly one group, so group sums keep additivity.

kind	count	content
numeric	58	one raw numeric field (57 numeric + emp_length): its scaled column, plus its own missing indicator miss__<field> if it has one (15 fields). A missing value acts through both columns, so they are reported together.
derived	1	credit_history_months, computed from earliest_cr_line and reference_date
categorical	3	all one-hot columns of home_ownership (4, incl. infrequent_sklearn), verification_status (3), purpose (14)
missing_block	4	block indicators miss__block_tot_coll_amt_17cols, ..._acc_open_past_24mths_4cols, ..._mo_sin_old_rev_tl_op_2cols, ..._num_bc_sats_2cols. Set when ANY field of the block is missing; kept as one group (decision D8), not split over member fields. The members' own numeric columns stay in their own groups.
The map is read from the fitted preprocessor (numeric_, indicator_groups_, nominal_, one-hot feature names) and verified against the frozen 99-column order; all 62 raw fields plus reference_date are covered.

How to read a report
from credit_risk.explain import ExplainingPredictor
from credit_risk.feature_groups import build_feature_map
from credit_risk.explain_report import build_local_report, plot_waterfall

ep = ExplainingPredictor()                    # xgb_a only
fmap = build_feature_map(ep._prep)
ex = ep.explain_one(record)                   # record: field -> value, None for missing
rep = build_local_report(ex, fmap, inputs=record, top_k=8)
print(rep.to_text())
rep.top(); rep.waterfall(); plot_waterfall(rep)
Contributions are in calibrated log-odds of default. Positive values push the model's estimate up, negative values push it down.
They add up (with the base value) to logit(PD). They are not percentage-point changes in PD: the sigmoid is non-linear, so the PD change of one group depends on the others. PD is therefore shown only at the base value and at the final estimate.
"other (n groups)" collects the groups outside the top-k so the waterfall still adds up.
Contributions describe how the model arrived at its estimate for this input. They are not causes of default and not advice on what an applicant should change.
TreeSHAP (path-dependent) attributes along the tree structure; correlated fields can share or shift credit between each other. Read groups of related fields together.
The flag compares PD with the review threshold 0.1573 from models/thresholds_v1.json; it is a screening signal, not a credit decision.
Limits
Explanations cover XGB A only; LR A is not explained in this version.
No global importance in this version.
Batch explanations are limited to 10,000 rows per call (max_rows), processed in chunks.
Plotting needs matplotlib (already in requirements.txt); the report itself does not.
This is a research prototype and is not validated for production credit decisions.
Verification (ABDU's machine)
TASK 11.1 check on 2000 golden rows: PD identical to predict_batch and golden (0.0), residual max 3.4e-6, all exact, independent pred_contribs(636) identical, single = batch.
TASK 11.2 check: 66 groups, row sums equal per-column sums (1.8e-15).
TASK 11.4 check: 2000 reports, waterfall end vs logit(PD) max 3.4e-6.
pytest -m "not slow": all tests pass (TASK 10 + TASK 11).