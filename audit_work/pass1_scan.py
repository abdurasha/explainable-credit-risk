"""Audit pass 1: single chunked read-only scan of the raw LendingClub CSV.

Reads every value as string (consistent hashing, no dtype drift between chunks),
accumulates per-column statistics and writes only small summary files to
audit_work/. The raw CSV is opened read-only and never modified.
"""
import pickle
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data" / "raw" / "accepted_2007_to_2018Q4.csv"
OUT = ROOT / "audit_work"
CHUNK = 200_000
SAMPLE_FRAC = 0.10
CAT_LIMIT = 200  # keep full value counts while cardinality <= this
COMPLETED = {
    "Fully Paid", "Charged Off", "Default",
    "Does not meet the credit policy. Status:Fully Paid",
    "Does not meet the credit policy. Status:Charged Off",
}
DATE_COLS = [
    "issue_d", "earliest_cr_line", "last_pymnt_d", "next_pymnt_d", "last_credit_pull_d",
    "sec_app_earliest_cr_line", "hardship_start_date", "hardship_end_date",
    "payment_plan_start_date", "debt_settlement_flag_date", "settlement_date",
]

rng = np.random.default_rng(42)
t0 = time.time()
cols = None
n_rows = 0
nonnull = None
uniq = {}
nonnum = None
num_min, num_max, num_sum, num_cnt, num_nonint = {}, {}, {}, {}, {}
cat_counts = {}
row_hashes, row_hashes_noid, id_hashes = [], [], []
status_counts = Counter()
issue_status_term = Counter()
miss_by_year = None
rows_by_year = Counter()
date_min, date_max = {}, {}
date_unparsed = Counter()
str_mem = 0
footer_rows = []
samples = []

reader = pd.read_csv(CSV, dtype=str, chunksize=CHUNK, keep_default_na=True)
for i, df in enumerate(reader):
    if cols is None:
        cols = list(df.columns)
        nonnull = pd.Series(0, index=cols, dtype="int64")
        nonnum = pd.Series(0, index=cols, dtype="int64")
        for c in cols:
            uniq[c] = np.empty(0, dtype=np.uint64)
            cat_counts[c] = Counter()
    n_rows += len(df)
    str_mem += int(df.memory_usage(deep=True).sum())
    nonnull += df.notna().sum()

    # rows that are not loans (e.g. summary/footer lines): loan_amnt missing
    bad = df[df["loan_amnt"].isna()]
    if len(bad):
        footer_rows.append(bad.iloc[:, :3].copy())

    # duplicates
    row_hashes.append(pd.util.hash_pandas_object(df, index=False).to_numpy())
    noid = df.drop(columns=["id", "url", "member_id"])
    row_hashes_noid.append(pd.util.hash_pandas_object(noid, index=False).to_numpy())
    id_hashes.append(pd.util.hash_pandas_object(df["id"].fillna("<NA>"), index=False).to_numpy())

    for c in cols:
        s = df[c].dropna()
        if s.empty:
            continue
        h = np.unique(pd.util.hash_pandas_object(s, index=False).to_numpy())
        uniq[c] = np.union1d(uniq[c], h)
        if cat_counts[c] is not None:
            cat_counts[c].update(s.value_counts().to_dict())
            if len(cat_counts[c]) > CAT_LIMIT:
                cat_counts[c] = None
        num = pd.to_numeric(s, errors="coerce")
        nonnum[c] += int(num.isna().sum())
        num = num.dropna()
        if len(num):
            num_min[c] = min(num_min.get(c, np.inf), float(num.min()))
            num_max[c] = max(num_max.get(c, -np.inf), float(num.max()))
            num_sum[c] = num_sum.get(c, 0.0) + float(num.sum())
            num_cnt[c] = num_cnt.get(c, 0) + int(len(num))
            num_nonint[c] = num_nonint.get(c, 0) + int((num % 1 != 0).sum())

    status_counts.update(df["loan_status"].fillna("<NA>").value_counts().to_dict())
    issue = pd.to_datetime(df["issue_d"], format="%b-%Y", errors="coerce")
    ym = issue.dt.strftime("%Y-%m").fillna("<NA>")
    key = pd.DataFrame({"ym": ym, "st": df["loan_status"].fillna("<NA>"),
                        "term": df["term"].fillna("<NA>").str.strip()})
    issue_status_term.update(key.value_counts().to_dict())
    yr = issue.dt.year.fillna(-1).astype(int)
    rows_by_year.update(yr.value_counts().to_dict())
    mby = df.isna().groupby(yr.values).sum()
    miss_by_year = mby if miss_by_year is None else miss_by_year.add(mby, fill_value=0)

    for c in DATE_COLS:
        s = df[c].dropna()
        if s.empty:
            continue
        d = pd.to_datetime(s, format="%b-%Y", errors="coerce")
        date_unparsed[c] += int(d.isna().sum())
        d = d.dropna()
        if len(d):
            date_min[c] = min(date_min.get(c, d.min()), d.min())
            date_max[c] = max(date_max.get(c, d.max()), d.max())

    # 10% random sample of completed loans for proxy / consistency analysis (kept in RAM only)
    comp = df[df["loan_status"].isin(COMPLETED)]
    samples.append(comp[rng.random(len(comp)) < SAMPLE_FRAC])

    print(f"chunk {i}: rows so far {n_rows:,}  {time.time()-t0:.0f}s", flush=True)

rh = np.concatenate(row_hashes)
rhn = np.concatenate(row_hashes_noid)
ih = np.concatenate(id_hashes)
res = dict(
    cols=cols, n_rows=n_rows, nonnull=nonnull, nonnum=nonnum,
    unique_count={c: int(len(u)) for c, u in uniq.items()},
    num_min=num_min, num_max=num_max, num_sum=num_sum, num_cnt=num_cnt, num_nonint=num_nonint,
    cat_counts={c: dict(v) for c, v in cat_counts.items() if v is not None},
    dup_full=int(len(rh) - len(np.unique(rh))),
    dup_noid=int(len(rhn) - len(np.unique(rhn))),
    dup_id=int(len(ih) - len(np.unique(ih))),
    status_counts=dict(status_counts),
    issue_status_term=dict(issue_status_term),
    miss_by_year=miss_by_year, rows_by_year=dict(rows_by_year),
    date_min={k: str(v.date()) for k, v in date_min.items()},
    date_max={k: str(v.date()) for k, v in date_max.items()},
    date_unparsed=dict(date_unparsed),
    str_mem_bytes=str_mem,
    footer_rows=pd.concat(footer_rows) if footer_rows else None,
    seconds=time.time() - t0,
)
with open(OUT / "pass1_stats.pkl", "wb") as f:
    pickle.dump(res, f)
pd.concat(samples).to_parquet(OUT / "completed_sample.parquet", compression="zstd")
print("done", n_rows, f"{time.time()-t0:.0f}s")
