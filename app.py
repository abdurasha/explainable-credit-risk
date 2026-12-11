"""Credit Risk Assessment System: Streamlit demo (TASK 12).

Run from the project root:
    streamlit run app.py

Pages: Home, Single Prediction (manual entry), Batch Prediction (CSV upload).
All scoring goes through the frozen inference package (src/credit_risk):
validation -> shared preprocessing (62 inputs -> 99 features) -> XGB A / LR A ->
Platt once -> frozen threshold, plus TreeSHAP explanations for XGB A.
Nothing is fitted, recalibrated or changed, and empty fields are never filled
with invented values: they are passed on as missing. Examples come from the
golden fixture (Validation 2014); Test 2015 is not used.
Research prototype: not for real credit decisions.
"""
from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from credit_risk import config, legacy  # noqa: E402
from credit_risk.app_support import (FIELDS, INDICATOR_SECTIONS, check_layout,  # noqa: E402
                                     missing_required, split_valid_rows)
from credit_risk.explain import ExplainingPredictor  # noqa: E402
from credit_risk.explain_report import DISCLAIMER, build_local_report, plot_waterfall  # noqa: E402
from credit_risk.feature_groups import build_feature_map  # noqa: E402
from credit_risk.predictor import CreditRiskPredictor  # noqa: E402
from credit_risk.validation import InputValidationError  # noqa: E402

EXAMPLES_CSV = ROOT / "tests" / "fixtures" / "golden_val2014.csv"
MAX_BATCH_ROWS = 100_000          # keeps RAM low; larger files: use predict_batch from Python
PREVIEW_ROWS = 1_000
REF = config.REFERENCE_DATE_FIELD
PAGES = ("Home", "Single Prediction", "Batch Prediction")
NO_EXAMPLE = "none (empty form)"
PROTOTYPE_NOTE = ("Research prototype trained on LendingClub loans 2007-2013. The PD is a model estimate and "
                  "the flag is a screening signal for manual review, not a credit decision.")


# --------------------------------------------------------------- resources
@st.cache_resource(show_spinner="Loading frozen models...")
def get_models() -> dict:
    xgb_ep = ExplainingPredictor()                 # XGB A: primary, predicts and explains
    lr = CreditRiskPredictor("lr_a")               # LR A: comparison
    check_layout(xgb_ep._schema)
    return {"xgb_a": xgb_ep, "lr_a": lr, "fmap": build_feature_map(xgb_ep._prep)}


@st.cache_data(show_spinner=False)
def load_examples() -> pd.DataFrame | None:
    if not EXAMPLES_CSV.is_file():
        return None
    g = pd.read_csv(EXAMPLES_CSV).set_index("source_row")
    return g.drop(columns=[c for c in g if c.startswith("pd_")]).rename(columns={"issue_d": REF})


def as_record(row: pd.Series) -> dict:
    return {k: (None if pd.isna(v) else v) for k, v in row.items()}


def flag_text(flag: bool) -> str:
    return "Flag (review)" if flag else "No flag"


def show_validation_error(err: InputValidationError) -> None:
    st.error(f"The input cannot be scored: {err.n_total} problem(s).")
    st.dataframe(pd.DataFrame(err.problems), hide_index=True)


def show_explanation(models: dict, explanation, inputs: dict | None, top_k: int = 8) -> None:
    rep = build_local_report(explanation, models["fmap"], 0, top_k=top_k, inputs=inputs)
    st.subheader("SHAP explanation (XGBoost)")
    st.caption(f"Base value: PD {rep.base_pd:.1%}. Each bar moves the estimate in calibrated log-odds of "
               f"default; red raises it, blue lowers it.")
    fig = plot_waterfall(rep)
    st.pyplot(fig)
    import matplotlib.pyplot as plt
    plt.close(fig)
    st.dataframe(rep.top().style.format({"contribution": "{:+.3f}"}), hide_index=True)
    if not rep.mapping_exact:
        st.warning(f"Mapping status '{rep.mapping_status}': contributions may not add up exactly to "
                   f"logit(PD) (residual {rep.additivity_residual:+.1e}).")
    with st.expander(f"All {len(rep.groups)} feature groups"):
        st.dataframe(rep.groups.style.format({"contribution": "{:+.4f}"}), hide_index=True)
    st.caption(DISCLAIMER)


def go(page: str) -> None:
    st.session_state["page"] = page


# -------------------------------------------------------------------- Home
def home_page(models: dict) -> None:
    st.title("Credit Risk Assessment System")
    st.caption("LOAN DEFAULT PREDICTION PLATFORM · Local demo")
    c1, c2 = st.columns(2)
    with c1.container(border=True):
        st.subheader("Single Application")
        st.write("Enter the borrower's parameters manually and get a prediction.")
        st.button("Open Single Prediction", on_click=go, args=("Single Prediction",), key="home_single")
    with c2.container(border=True):
        st.subheader("Batch Prediction")
        st.write("Upload a CSV file and score many applications at once.")
        st.button("Open Batch Prediction", on_click=go, args=("Batch Prediction",), key="home_batch")
    st.markdown("#### Main features\n"
                "- Probability of default (PD)\n"
                "- Classification result against a frozen threshold\n"
                "- Comparison of two ML models (XGBoost and Logistic Regression)\n"
                "- SHAP explanation of the factors behind the XGBoost estimate\n"
                "- Export of results (CSV)")
    st.markdown("#### Models")
    st.dataframe(pd.DataFrame([
        {"model": "XGBoost (primary)", "name": models["xgb_a"].display_name,
         "threshold": f"{models['xgb_a'].threshold:.1%}", "explained": "yes (SHAP)"},
        {"model": "Logistic Regression (comparison)", "name": models["lr_a"].display_name,
         "threshold": f"{models['lr_a'].threshold:.1%}", "explained": "no"},
    ]), hide_index=True)
    st.markdown(
        "- Inputs: 62 application-time fields plus a reference date; one shared preprocessor turns them "
        "into 99 model features for both models.\n"
        "- Empty optional fields are passed on as missing and handled by the trained preprocessor; "
        "unknown `verification_status` or `purpose` values are rejected.\n"
        "- The reference date replaces the issue date used in training; it is never filled in automatically.\n"
        "- SHAP values describe how the model reached its estimate, not causes of default.\n"
        "- Details: `docs/prediction_pipeline.md`, `docs/explainability.md`.")
    st.caption(PROTOTYPE_NOTE)


# ------------------------------------------------------- Single Prediction
def _select(label: str, options: list[str], value, key: str, help: str, required: bool = False):
    idx = options.index(value) if value in options else None
    return st.selectbox(label + (" *" if required else ""), options, index=idx, key=key, help=help,
                        placeholder="required" if required else "not specified")


def _number(field: str, value, key: str):
    info = FIELDS[field]
    return st.number_input(info.label, value=None if value is None else float(value), key=key,
                           help=info.help, format=info.fmt, step=1.0, placeholder="empty = missing")


def _to_date(value) -> dt.date | None:
    if value is None:
        return None
    ts = pd.to_datetime(value, format="%b-%Y", errors="coerce")
    if pd.isna(ts):
        ts = pd.to_datetime(value, errors="coerce")
    return None if pd.isna(ts) else ts.date()


def single_page(models: dict) -> None:
    st.title("Single Application")
    xgb_ep: ExplainingPredictor = models["xgb_a"]
    schema = xgb_ep._schema
    examples = load_examples()

    options = [NO_EXAMPLE]
    if examples is not None:
        options += [f"Val 2014 example #{i + 1} (row {idx})" for i, idx in enumerate(examples.index)]
    choice = st.selectbox("Fill from an example (optional)", options, index=0,
                          help="Rows of the golden fixture (Validation 2014). Fields stay editable.")
    pick = options.index(choice) - 1
    base = as_record(examples.iloc[pick]) if pick >= 0 else {}
    k = f"_{pick}"                                   # new widget keys per example -> fields reset
    st.caption("Fields marked * are required. Leave other fields empty if unknown: they are passed on as "
               "missing, never filled with invented values.")

    with st.form("single"):
        st.markdown("##### 1. Personal & Employment")
        c = st.columns(4)
        with c[0]:
            emp = _select("Employment length", list(legacy.EMP_MAP), base.get("emp_length"), "emp" + k,
                          "Years in current employment.")
        with c[1]:
            inc = _number("annual_inc", base.get("annual_inc"), "annual_inc" + k)
        with c[2]:
            home = _select("Home ownership", sorted(schema.nominal_known["home_ownership"]),
                           base.get("home_ownership"), "home" + k, "Housing status reported by the borrower.")
        with c[3]:
            ver = _select("Verification status", sorted(schema.nominal_known["verification_status"]),
                          base.get("verification_status"), "ver" + k, "Whether the income was verified.", True)

        st.markdown("##### 2. Loan Information")
        c = st.columns(4)
        with c[0]:
            amt = _number("loan_amnt", base.get("loan_amnt"), "loan_amnt" + k)
        with c[1]:
            purpose = _select("Purpose", sorted(schema.nominal_known["purpose"]), base.get("purpose"),
                              "purpose" + k, "Purpose of the loan stated by the borrower.", True)

        st.markdown("##### 3. Credit History")
        c = st.columns(4)
        with c[0]:
            ecl = st.text_input("Earliest credit line", base.get("earliest_cr_line") or "", key="ecl" + k,
                                placeholder="e.g. Jan-2008", help="Month the first credit line was opened (Mon-YYYY).")
        with c[1]:
            ref = st.date_input("Reference date *", value=_to_date(base.get(REF)), key="ref" + k,
                                min_value=dt.date(1990, 1, 1), max_value=dt.date(2100, 12, 31),
                                help="Date the application is assessed at; used for the length of credit history.")

        st.markdown("##### 4. Financial & Credit Indicators")
        values: dict = {"annual_inc": inc, "loan_amnt": amt}
        for i, (section, fields) in enumerate(INDICATOR_SECTIONS.items()):
            with st.expander(f"{section} ({len(fields)})", expanded=(i == 0)):
                cols = st.columns(3)
                for j, f in enumerate(fields):
                    with cols[j % 3]:
                        values[f] = _number(f, base.get(f), f + k)
        submitted = st.form_submit_button("Predict", type="primary")

    if not submitted:
        return
    record = {f: (None if v is None else float(v)) for f, v in values.items()}
    record.update({REF: ref, "earliest_cr_line": ecl.strip() or None, "emp_length": emp,
                   "home_ownership": home, "verification_status": ver, "purpose": purpose})
    missing = missing_required(record)
    if missing:
        st.warning("Please fill in the required field(s): " + ", ".join(missing))
        return
    try:
        ex = xgb_ep.explain_one(record)
        lr_res = models["lr_a"].predict_one(record)
    except InputValidationError as err:
        show_validation_error(err)
        return

    px = ex.predictions.iloc[0]
    st.subheader("Prediction")
    c1, c2 = st.columns(2)
    with c1.container(border=True):
        st.markdown("**XGBoost** (primary)")
        st.metric("PD", f"{px['pd_calibrated']:.1%}")
        st.write(f"{flag_text(bool(px['flag']))} · threshold {px['threshold']:.1%}")
    with c2.container(border=True):
        st.markdown("**Logistic Regression** (comparison)")
        st.metric("PD", f"{lr_res.pd_calibrated:.1%}")
        st.write(f"{flag_text(lr_res.flag)} · threshold {lr_res.threshold:.1%}")
    agree = bool(px["flag"]) == lr_res.flag
    st.caption("Both models agree on the flag." if agree else "The two models disagree on the flag.")
    n_miss = int(px["n_missing"])
    if n_miss:
        st.caption(f"{n_miss} input field(s) were empty and handled as missing by the trained preprocessor.")
    for note in ex.notes:
        st.caption(f"Note: {note}")
    show_explanation(models, ex, record)
    st.caption(PROTOTYPE_NOTE)


# -------------------------------------------------------- Batch Prediction
def batch_page(models: dict) -> None:
    st.title("Batch Prediction")
    st.markdown(f"Upload loan applications as CSV: the {config.N_RAW_FEATURES} input fields and `{REF}`, "
                f"at most {MAX_BATCH_ROWS:,} rows. Rows with invalid values are listed and skipped; "
                f"the others are scored.")
    up = st.file_uploader("Upload loan applications (CSV)", type=["csv"])
    if up is None:
        return
    df = pd.read_csv(up, nrows=MAX_BATCH_ROWS + 1, low_memory=False)
    if len(df) > MAX_BATCH_ROWS:
        st.error(f"More than {MAX_BATCH_ROWS:,} rows. Split the file or use predict_batch from Python.")
        return
    if REF not in df.columns:
        src = st.selectbox(f"The file has no `{REF}` column. Choose the column to use as reference date:",
                           ["-", *df.columns])
        if src == "-":
            return
        df = df.assign(**{REF: df[src]})
    id_opts = ["(row number)", *[c for c in df.columns if c != REF]]
    id_col = st.selectbox("Application ID column", id_opts,
                          index=id_opts.index("id") if "id" in id_opts else 0)

    with st.spinner("Validating rows..."):
        split = split_valid_rows(df, models["xgb_a"]._schema)
    if split.file_problems:
        st.error("The file cannot be scored:")
        st.dataframe(pd.DataFrame(split.file_problems), hide_index=True)
        return
    c1, c2, c3 = st.columns(3)
    c1.metric("Applications loaded", f"{len(df):,}")
    c2.metric("Valid rows", f"{len(split.valid):,}")
    c3.metric("Invalid rows", f"{len(split.invalid):,}{'+' if split.truncated else ''}")
    if len(split.invalid):
        with st.expander("Invalid rows (skipped)"):
            st.dataframe(split.invalid, hide_index=True)
            st.download_button("Download invalid rows (CSV)", split.invalid.to_csv(index=False).encode("utf-8"),
                               "invalid_rows.csv", "text/csv")
    if split.truncated:
        st.error("Too many invalid rows; scoring stopped. Fix the file and upload it again.")
        return
    if not len(split.valid):
        return

    with st.spinner("Scoring..."):
        out_x = models["xgb_a"].predict_batch(split.valid)
        out_l = models["lr_a"].predict_batch(split.valid)
    ids = split.valid.index if id_col == "(row number)" else split.valid[id_col]
    res = pd.DataFrame({
        "application": ids.to_numpy(),
        "pd_xgboost": out_x["pd_calibrated"].to_numpy(), "flag_xgboost": out_x["flag"].to_numpy(),
        "pd_logreg": out_l["pd_calibrated"].to_numpy(), "flag_logreg": out_l["flag"].to_numpy(),
        "n_missing": out_x["n_missing"].to_numpy(),
    })
    st.subheader("Prediction results")
    c1, c2, c3 = st.columns(3)
    c1.metric("Flagged by XGBoost", f"{int(res['flag_xgboost'].sum()):,} ({res['flag_xgboost'].mean():.1%})")
    c2.metric("Flagged by Logistic Regression", f"{int(res['flag_logreg'].sum()):,} ({res['flag_logreg'].mean():.1%})")
    c3.metric("Models agree", f"{(res['flag_xgboost'] == res['flag_logreg']).mean():.1%}")
    view = res.head(PREVIEW_ROWS).assign(
        flag_xgboost=lambda d: d["flag_xgboost"].map(flag_text), flag_logreg=lambda d: d["flag_logreg"].map(flag_text))
    st.dataframe(view.style.format({"pd_xgboost": "{:.1%}", "pd_logreg": "{:.1%}"}), hide_index=True,
                 width="stretch")
    if len(res) > PREVIEW_ROWS:
        st.caption(f"Showing the first {PREVIEW_ROWS:,} of {len(res):,} rows; the download has all of them.")
    st.download_button("Download predictions (CSV)", res.to_csv(index=False).encode("utf-8"),
                       "predictions.csv", "text/csv", type="primary")

    st.subheader("Explain one application (XGBoost)")
    pos = st.number_input("Position in the results table (0-based)", 0, len(res) - 1, 0, step=1)
    if st.button("Explain"):
        row = split.valid.iloc[[int(pos)]]
        st.write(f"Application **{res['application'].iloc[int(pos)]}**: "
                 f"PD {res['pd_xgboost'].iloc[int(pos)]:.1%}, {flag_text(bool(res['flag_xgboost'].iloc[int(pos)]))}")
        show_explanation(models, models["xgb_a"].explain_batch(row), as_record(row.iloc[0]))


def main() -> None:
    st.set_page_config(page_title="Credit Risk Assessment System", layout="wide")
    models = get_models()
    st.session_state.setdefault("page", PAGES[0])
    with st.sidebar:
        st.markdown("### Credit Risk Assessment")
        st.caption("Local demo")
        st.radio("Page", PAGES, key="page")
        st.caption(PROTOTYPE_NOTE)
    {"Home": home_page, "Single Prediction": single_page, "Batch Prediction": batch_page}[st.session_state["page"]](models)


main()