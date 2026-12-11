"""Audit pass 2: analyse pass-1 statistics + 10% completed-loan sample. Writes deliverables
(dataset_column_inventory.csv, loan_status_distribution.csv, audit_summary.json) to project root
and supporting small tables to audit_work/. No model training: only descriptive statistics and
single-column rank AUCs (Mann-Whitney) as a leakage/proxy screen.
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from column_catalog import CATALOG  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
W = ROOT / "audit_work"
CSV = ROOT / "data" / "raw" / "accepted_2007_to_2018Q4.csv"
R = pickle.load(open(W / "pass1_stats.pkl", "rb"))
cols, n = R["cols"], R["n_rows"]
out = {}

# ---------------- overview ----------------
footer = R["footer_rows"]
n_footer = 0 if footer is None else len(footer)
n_loans = n - n_footer
out["overview"] = dict(
    file=str(CSV.relative_to(ROOT)), file_size_bytes=CSV.stat().st_size,
    file_size_gb=round(CSV.stat().st_size / 1024**3, 3),
    total_rows=n, non_loan_rows=n_footer, loan_rows=n_loans, total_columns=len(cols),
    duplicate_rows_full=R["dup_full"], duplicate_rows_excluding_ids=R["dup_noid"],
    duplicate_ids=R["dup_id"], scan_seconds=round(R["seconds"]),
    memory_all_as_string_gb=round(R["str_mem_bytes"] / 1024**3, 2),
)
if footer is not None:
    out["overview"]["non_loan_rows_example"] = footer.head(5).astype(str).values.tolist()


# ---------------- inventory ----------------
def pandas_dtype(c):
    nn = int(R["nonnull"][c])
    if nn == 0:
        return "float64"  # all-NaN column
    if R["nonnum"][c] == 0:
        if R["num_nonint"].get(c, 0) == 0 and nn == n:
            return "int64"
        return "float64"
    return "object"


rows = []
for c in cols:
    miss = n - int(R["nonnull"][c])
    cat = CATALOG[c]
    dt = pandas_dtype(c)
    rows.append(dict(
        column_name=c, dtype=dt,
        missing_count=miss, missing_percentage=round(100 * miss / n, 3),
        unique_count=R["unique_count"][c],
        feature_availability=cat["feature_availability"],
        leakage_classification=cat["leakage_classification"],
        recommendation=cat["recommendation"],
        rationale=cat["rationale"],
        min=R["num_min"].get(c) if dt != "object" else None,
        max=R["num_max"].get(c) if dt != "object" else None,
        mean=(R["num_sum"][c] / R["num_cnt"][c]) if dt != "object" and R["num_cnt"].get(c) else None,
    ))
inv = pd.DataFrame(rows)
missing_catalog = set(cols) - set(CATALOG)
assert not missing_catalog, missing_catalog

# memory estimate if loaded with inferred dtypes (numeric 8 bytes) vs optimised (float32 / category)
num_cols = inv.loc[inv.dtype != "object", "column_name"]
obj_cols = inv.loc[inv.dtype == "object", "column_name"]
out["memory"] = dict(
    numeric_columns=int(len(num_cols)), object_columns=int(len(obj_cols)),
    numeric_float64_gb=round(len(num_cols) * n * 8 / 1024**3, 2),
    numeric_float32_gb=round(len(num_cols) * n * 4 / 1024**3, 2),
)

# ---------------- missingness by year (feature introduction) ----------------
mby = R["miss_by_year"]
rby = pd.Series(R["rows_by_year"]).sort_index()
mby = mby.loc[[y for y in mby.index if y != -1]]
pct_by_year = (100 * mby.div(rby.loc[mby.index], axis=0)).round(1)
pct_by_year.T.to_csv(W / "missing_pct_by_issue_year.csv")
intro = {}
for c in cols:
    s = pct_by_year[c]
    avail = s[s < 50]
    intro[c] = int(avail.index.min()) if len(avail) else None
inv["first_year_missing_below_50pct"] = inv.column_name.map(intro)

# ---------------- target ----------------
sc = pd.Series(R["status_counts"]).sort_values(ascending=False)
dist = pd.DataFrame({"status": sc.index, "count": sc.values,
                     "percentage": (100 * sc.values / sc.sum()).round(4)})
dist.to_csv(ROOT / "loan_status_distribution.csv", index=False)
out["loan_status"] = dist.to_dict("records")

DNM_FP = "Does not meet the credit policy. Status:Fully Paid"
DNM_CO = "Does not meet the credit policy. Status:Charged Off"
defs = {
    "A_primary: pos={Charged Off, Default}, neg={Fully Paid}": (["Charged Off", "Default"], ["Fully Paid"]),
    "B_with_policy_loans: A + DNMCP variants": (["Charged Off", "Default", DNM_CO], ["Fully Paid", DNM_FP]),
    "C_sensitivity_late_as_default: B + Late(31-120) positive": (
        ["Charged Off", "Default", DNM_CO, "Late (31-120 days)"], ["Fully Paid", DNM_FP]),
}
imb = []
for k, (pos, neg) in defs.items():
    p = int(sc.reindex(pos).fillna(0).sum()); q = int(sc.reindex(neg).fillna(0).sum())
    imb.append(dict(definition=k, positives=p, negatives=q, total=p + q,
                    default_pct=round(100 * p / (p + q), 2), non_default_pct=round(100 * q / (p + q), 2),
                    imbalance_ratio_neg_to_pos=round(q / p, 2)))

# ---------------- temporal ----------------
ist = pd.Series(R["issue_status_term"])
ist.index = pd.MultiIndex.from_tuples(ist.index, names=["ym", "status", "term"])
ist = ist.reset_index(name="n")
ist = ist[ist.ym != "<NA>"]
ist["year"] = ist.ym.str[:4].astype(int)
ist.groupby("ym").n.sum().to_csv(W / "loans_per_month.csv")
by_year = ist.pivot_table(index="year", columns="status", values="n", aggfunc="sum", fill_value=0)
by_year.to_csv(W / "status_by_issue_year.csv")
POS = ["Charged Off", "Default", DNM_CO]; NEG = ["Fully Paid", DNM_FP]
ist["cls"] = np.where(ist.status.isin(POS), "pos", np.where(ist.status.isin(NEG), "neg", "open"))
yt = ist.pivot_table(index=["year", "term"], columns="cls", values="n", aggfunc="sum", fill_value=0)
yt["total"] = yt.sum(axis=1)
yt["open_pct"] = (100 * yt.get("open", 0) / yt.total).round(2)
yt["default_rate_resolved_pct"] = (100 * yt.pos / (yt.pos + yt.neg)).round(2)
yt.to_csv(W / "maturity_by_year_term.csv")
yy = ist.pivot_table(index="year", columns="cls", values="n", aggfunc="sum", fill_value=0)
yy["total"] = yy.sum(axis=1)
yy["open_pct"] = (100 * yy.get("open", 0) / yy.total).round(2)
yy["default_rate_resolved_pct"] = (100 * yy.pos / (yy.pos + yy.neg)).round(2)

# matured-cohort definition: 36m issued <= 2015-12, 60m issued <= 2013-12 (snapshot ~2019-03)
ist["ymd"] = pd.to_datetime(ist.ym)
mat = ist[((ist.term == "36 months") & (ist.ymd <= "2015-12-01")) |
          ((ist.term == "60 months") & (ist.ymd <= "2013-12-01"))]
mp = mat.groupby("cls").n.sum()
imb.append(dict(definition="D_matured_cohorts: B restricted to 36m<=2015-12 & 60m<=2013-12",
                positives=int(mp.get("pos", 0)), negatives=int(mp.get("neg", 0)),
                total=int(mp.get("pos", 0) + mp.get("neg", 0)),
                default_pct=round(100 * mp.get("pos", 0) / (mp.get("pos", 0) + mp.get("neg", 0)), 2),
                non_default_pct=round(100 * mp.get("neg", 0) / (mp.get("pos", 0) + mp.get("neg", 0)), 2),
                imbalance_ratio_neg_to_pos=round(mp.get("neg", 0) / mp.get("pos", 1), 2),
                still_open_excluded=int(mp.get("open", 0))))
out["class_imbalance"] = imb

# candidate split on matured cohorts, by year
my = mat.pivot_table(index="year", columns="cls", values="n", aggfunc="sum", fill_value=0)
my["resolved"] = my.get("pos", 0) + my.get("neg", 0)
my["default_rate_pct"] = (100 * my.pos / my.resolved).round(2)
my.to_csv(W / "matured_cohort_by_year.csv")

out["temporal"] = dict(
    date_min=R["date_min"], date_max=R["date_max"], date_unparsed=R["date_unparsed"],
    loans_per_year={int(k): int(v) for k, v in rby.items() if k != -1},
    by_year=yy.reset_index().to_dict("records"),
    matured_by_year=my.reset_index().to_dict("records"),
)

# ---------------- sample-based checks ----------------
smp = pd.read_parquet(W / "completed_sample.parquet")
smp = smp[smp.loan_status.isin(POS + NEG)].copy()
y = smp.loan_status.isin(POS).astype(int).to_numpy()
out["sample"] = dict(rows=int(len(smp)), positives=int(y.sum()))


def auc(x, y):
    m = ~np.isnan(x)
    x, yy_ = x[m], y[m]
    p = yy_.sum(); q = len(yy_) - p
    if p == 0 or q == 0:
        return np.nan
    r = pd.Series(x).rank().to_numpy()
    return (r[yy_ == 1].sum() - p * (p + 1) / 2) / (p * q)


aucs = []
for c in cols:
    if c == "loan_status":
        continue
    s = smp[c]
    num = pd.to_numeric(s, errors="coerce")
    if s.notna().sum() == 0:
        continue
    if num.notna().sum() >= 0.95 * s.notna().sum():
        a = auc(num.to_numpy(dtype=float), y)
        kind = "numeric"
    elif s.nunique() <= 300:
        # in-sample target-rate encoding (screen only)
        rate = pd.Series(y, index=s.index).groupby(s.fillna("<NA>")).mean()
        a = auc(s.fillna("<NA>").map(rate).to_numpy(dtype=float), y)
        kind = "categorical_rate"
    else:
        a = np.nan; kind = "high_card_text"
    miss = s.isna().to_numpy().astype(float)
    am = auc(miss, y) if 0 < miss.mean() < 1 else np.nan
    aucs.append(dict(column_name=c, kind=kind, coverage=round(s.notna().mean(), 4),
                     univariate_auc=None if np.isnan(a) else round(max(a, 1 - a), 4),
                     direction="higher->default" if (not np.isnan(a) and a >= 0.5) else "lower->default",
                     missing_indicator_auc=None if np.isnan(am) else round(max(am, 1 - am), 4)))
aucdf = pd.DataFrame(aucs).sort_values("univariate_auc", ascending=False)
aucdf = aucdf.merge(inv[["column_name", "leakage_classification", "feature_availability"]], on="column_name")
aucdf.to_csv(W / "univariate_auc_screen.csv", index=False)
inv = inv.merge(aucdf[["column_name", "univariate_auc", "missing_indicator_auc"]], on="column_name", how="left")

# timing test for bureau fields: oldest account age vs months from earliest_cr_line
ecl = pd.to_datetime(smp.earliest_cr_line, format="%b-%Y", errors="coerce")
iss = pd.to_datetime(smp.issue_d, format="%b-%Y", errors="coerce")
lcp = pd.to_datetime(smp.last_credit_pull_d, format="%b-%Y", errors="coerce")
months = lambda a, b: (b.dt.year - a.dt.year) * 12 + (b.dt.month - a.dt.month)
oldest = pd.concat([pd.to_numeric(smp.mo_sin_old_rev_tl_op, errors="coerce"),
                    pd.to_numeric(smp.mo_sin_old_il_acct, errors="coerce")], axis=1).max(axis=1)
d_iss = (oldest - months(ecl, iss)).dropna()
d_pull = (oldest - months(ecl, lcp)).dropna()
gap = months(iss, lcp).dropna()
out["bureau_timing_test"] = dict(
    n=int(len(d_iss)),
    pct_within_2m_of_issue=round(100 * (d_iss.abs() <= 2).mean(), 2),
    pct_within_2m_of_last_pull=round(100 * (d_pull.abs() <= 2).mean(), 2),
    median_diff_vs_issue=float(d_iss.median()), median_diff_vs_last_pull=float(d_pull.median()),
    median_months_issue_to_last_pull=float(gap.median()),
)

# direct leakage evidence on sample
def rate(mask):
    return dict(n=int(mask.sum()), default_rate_pct=round(100 * y[mask.to_numpy()].mean(), 2) if mask.sum() else None)

rec = pd.to_numeric(smp.recoveries, errors="coerce")
fico_last = pd.to_numeric(smp.last_fico_range_high, errors="coerce")
fico_app = pd.to_numeric(smp.fico_range_high, errors="coerce")
tp = pd.to_numeric(smp.total_pymnt, errors="coerce"); fa = pd.to_numeric(smp.funded_amnt, errors="coerce")
out["leakage_evidence"] = dict(
    recoveries_gt0=rate(rec > 0), recoveries_eq0=rate(rec == 0),
    debt_settlement_flag_Y=rate(smp.debt_settlement_flag == "Y"),
    hardship_flag_Y=rate(smp.hardship_flag == "Y"),
    total_pymnt_lt_funded=rate(tp < fa), total_pymnt_ge_funded=rate(tp >= fa),
    median_fico_drop_defaults=float((fico_app - fico_last)[y == 1].median()),
    median_fico_drop_paid=float((fico_app - fico_last)[y == 0].median()),
)
out["top_univariate_auc"] = aucdf.head(25).to_dict("records")

# ---------------- save ----------------
inv_out = inv[["column_name", "dtype", "missing_count", "missing_percentage", "unique_count",
               "feature_availability", "leakage_classification", "recommendation", "rationale",
               "first_year_missing_below_50pct", "univariate_auc", "missing_indicator_auc"]]
inv_out.to_csv(ROOT / "dataset_column_inventory.csv", index=False)
out["inventory_counts"] = dict(
    by_leakage=inv.leakage_classification.value_counts().to_dict(),
    by_availability=inv.feature_availability.value_counts().to_dict(),
    missing_gt_90=inv.loc[inv.missing_percentage > 90, "column_name"].tolist(),
    missing_50_90=inv.loc[(inv.missing_percentage > 50) & (inv.missing_percentage <= 90), "column_name"].tolist(),
    missing_0=int((inv.missing_count <= n_footer).sum()),
)
out["cat_counts_small"] = {c: v for c, v in R["cat_counts"].items() if len(v) <= 40}
json.dump(out, open(W / "pass2_results.json", "w"), indent=1, default=str)
print(json.dumps({k: out[k] for k in ["overview", "memory", "class_imbalance", "bureau_timing_test",
                                      "leakage_evidence", "inventory_counts"]}, indent=1, default=str))
