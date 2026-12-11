"""UI helpers for the Streamlit app (TASK 12): field labels / help / sections, and
row-level splitting of an uploaded batch into valid and invalid rows.

No model logic lives here: scoring always goes through CreditRiskPredictor /
ExplainingPredictor, validation through credit_risk.validation.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from . import config
from .validation import InputSchema, InputValidationError, validate_frame

REQUIRED_FIELDS = (config.REFERENCE_DATE_FIELD, "verification_status", "purpose")
MAX_INVALID_ROWS = 1_000          # stop listing invalid rows after this many (keeps the loop short)


@dataclass(frozen=True)
class FieldInfo:
    label: str
    help: str
    fmt: str = "%.2f"             # number_input format


_NEVER = " Leave empty if it never happened (the model treats missing as 'no such event')."
_EMPTY = " Leave empty if unknown."

FIELDS: dict[str, FieldInfo] = {
    # Personal & Employment / Loan
    "annual_inc": FieldInfo("Annual income ($)", "Self-reported annual income." + _EMPTY),
    "loan_amnt": FieldInfo("Loan amount ($)", "Amount of the loan applied for." + _EMPTY),
    # FICO & inquiries
    "fico_range_low": FieldInfo("FICO score, lower bound", "Lower boundary of the FICO range at application.", "%.0f"),
    "fico_range_high": FieldInfo("FICO score, upper bound", "Upper boundary of the FICO range at application.", "%.0f"),
    "inq_last_6mths": FieldInfo("Inquiries, last 6 months", "Credit inquiries in the past 6 months (excl. auto and mortgage).", "%.0f"),
    "mths_since_recent_inq": FieldInfo("Months since most recent inquiry", "Months since the most recent credit inquiry." + _NEVER, "%.0f"),
    # Debt & balances
    "dti": FieldInfo("Debt-to-income ratio (%)", "Monthly debt payments (excl. mortgage and this loan) / monthly income, in %."),
    "revol_bal": FieldInfo("Revolving balance ($)", "Total revolving credit balance."),
    "revol_util": FieldInfo("Revolving utilization (%)", "Revolving balance as % of revolving credit limit."),
    "tot_cur_bal": FieldInfo("Total current balance ($)", "Current balance of all accounts."),
    "avg_cur_bal": FieldInfo("Average current balance ($)", "Average current balance of all accounts."),
    "total_bal_ex_mort": FieldInfo("Total balance excl. mortgage ($)", "Total credit balance excluding mortgage."),
    "tot_hi_cred_lim": FieldInfo("Total high credit / limit ($)", "Total high credit or credit limit of all accounts."),
    "total_rev_hi_lim": FieldInfo("Revolving high credit / limit ($)", "Total revolving high credit or credit limit."),
    "total_bc_limit": FieldInfo("Bankcard credit limit ($)", "Total bankcard high credit or credit limit."),
    "total_il_high_credit_limit": FieldInfo("Installment high credit / limit ($)", "Total installment high credit or credit limit."),
    "bc_open_to_buy": FieldInfo("Bankcard open-to-buy ($)", "Total unused credit on revolving bankcards."),
    "bc_util": FieldInfo("Bankcard utilization (%)", "Balance as % of credit limit over all bankcard accounts."),
    "percent_bc_gt_75": FieldInfo("Bankcards above 75% of limit (%)", "Share of bankcard accounts using more than 75% of their limit."),
    # Credit lines
    "open_acc": FieldInfo("Open credit lines", "Number of open credit lines.", "%.0f"),
    "total_acc": FieldInfo("Total credit lines", "Total number of credit lines in the credit file.", "%.0f"),
    "acc_open_past_24mths": FieldInfo("Accounts opened, last 24 months", "Trades opened in the past 24 months.", "%.0f"),
    "num_tl_op_past_12m": FieldInfo("Accounts opened, last 12 months", "Accounts opened in the past 12 months.", "%.0f"),
    "mort_acc": FieldInfo("Mortgage accounts", "Number of mortgage accounts.", "%.0f"),
    "num_actv_bc_tl": FieldInfo("Active bankcard accounts", "Number of currently active bankcard accounts.", "%.0f"),
    "num_actv_rev_tl": FieldInfo("Active revolving trades", "Number of currently active revolving trades.", "%.0f"),
    "num_bc_sats": FieldInfo("Satisfactory bankcard accounts", "Number of bankcard accounts in good standing.", "%.0f"),
    "num_bc_tl": FieldInfo("Bankcard accounts", "Number of bankcard accounts.", "%.0f"),
    "num_il_tl": FieldInfo("Installment accounts", "Number of installment accounts.", "%.0f"),
    "num_op_rev_tl": FieldInfo("Open revolving accounts", "Number of open revolving accounts.", "%.0f"),
    "num_rev_accts": FieldInfo("Revolving accounts", "Number of revolving accounts.", "%.0f"),
    "num_rev_tl_bal_gt_0": FieldInfo("Revolving trades with balance", "Revolving trades with a balance above 0.", "%.0f"),
    "num_sats": FieldInfo("Satisfactory accounts", "Number of accounts in good standing.", "%.0f"),
    # Account age
    "mo_sin_old_il_acct": FieldInfo("Months since oldest installment account", "Months since the oldest bank installment account was opened." + _EMPTY, "%.0f"),
    "mo_sin_old_rev_tl_op": FieldInfo("Months since oldest revolving account", "Months since the oldest revolving account was opened." + _EMPTY, "%.0f"),
    "mo_sin_rcnt_rev_tl_op": FieldInfo("Months since newest revolving account", "Months since the most recent revolving account was opened." + _EMPTY, "%.0f"),
    "mo_sin_rcnt_tl": FieldInfo("Months since newest account", "Months since the most recent account was opened." + _EMPTY, "%.0f"),
    "mths_since_recent_bc": FieldInfo("Months since newest bankcard", "Months since the most recent bankcard account was opened." + _NEVER, "%.0f"),
    # Delinquencies & payments
    "delinq_2yrs": FieldInfo("Delinquencies, last 2 years", "30+ days past-due incidents in the past 2 years.", "%.0f"),
    "mths_since_last_delinq": FieldInfo("Months since last delinquency", "Months since the borrower's last delinquency." + _NEVER, "%.0f"),
    "mths_since_recent_bc_dlq": FieldInfo("Months since last bankcard delinquency", "Months since the most recent bankcard delinquency." + _NEVER, "%.0f"),
    "mths_since_recent_revol_delinq": FieldInfo("Months since last revolving delinquency", "Months since the most recent revolving delinquency." + _NEVER, "%.0f"),
    "acc_now_delinq": FieldInfo("Accounts now delinquent", "Number of accounts currently delinquent.", "%.0f"),
    "delinq_amnt": FieldInfo("Past-due amount ($)", "Past-due amount on accounts now delinquent."),
    "num_tl_30dpd": FieldInfo("Accounts 30 days past due", "Accounts currently 30 days past due (updated in past 2 months).", "%.0f"),
    "num_tl_120dpd_2m": FieldInfo("Accounts 120 days past due", "Accounts currently 120 days past due (updated in past 2 months).", "%.0f"),
    "num_tl_90g_dpd_24m": FieldInfo("Accounts 90+ days past due, 24 months", "Accounts 90 or more days past due in the last 24 months.", "%.0f"),
    "num_accts_ever_120_pd": FieldInfo("Accounts ever 120+ days past due", "Accounts ever 120 or more days past due.", "%.0f"),
    "pct_tl_nvr_dlq": FieldInfo("Trades never delinquent (%)", "Share of trades never delinquent."),
    "chargeoff_within_12_mths": FieldInfo("Charge-offs, last 12 months", "Charge-offs within the past 12 months.", "%.0f"),
    # Public records & collections
    "pub_rec": FieldInfo("Derogatory public records", "Number of derogatory public records.", "%.0f"),
    "pub_rec_bankruptcies": FieldInfo("Public record bankruptcies", "Number of public record bankruptcies.", "%.0f"),
    "tax_liens": FieldInfo("Tax liens", "Number of tax liens.", "%.0f"),
    "mths_since_last_record": FieldInfo("Months since last public record", "Months since the last public record." + _NEVER, "%.0f"),
    "mths_since_last_major_derog": FieldInfo("Months since last 90+ day rating", "Months since the most recent 90-day or worse rating." + _NEVER, "%.0f"),
    "collections_12_mths_ex_med": FieldInfo("Collections, last 12 months (excl. medical)", "Collections in the past 12 months, excluding medical.", "%.0f"),
    "tot_coll_amt": FieldInfo("Total collection amount ($)", "Total collection amounts ever owed."),
}

# Numeric fields of section 4, in display order
INDICATOR_SECTIONS: dict[str, tuple[str, ...]] = {
    "FICO & inquiries": ("fico_range_low", "fico_range_high", "inq_last_6mths", "mths_since_recent_inq"),
    "Debt & balances": ("dti", "revol_bal", "revol_util", "tot_cur_bal", "avg_cur_bal", "total_bal_ex_mort",
                        "tot_hi_cred_lim", "total_rev_hi_lim", "total_bc_limit", "total_il_high_credit_limit",
                        "bc_open_to_buy", "bc_util", "percent_bc_gt_75"),
    "Credit lines": ("open_acc", "total_acc", "acc_open_past_24mths", "num_tl_op_past_12m", "mort_acc",
                     "num_actv_bc_tl", "num_actv_rev_tl", "num_bc_sats", "num_bc_tl", "num_il_tl",
                     "num_op_rev_tl", "num_rev_accts", "num_rev_tl_bal_gt_0", "num_sats"),
    "Account age": ("mo_sin_old_il_acct", "mo_sin_old_rev_tl_op", "mo_sin_rcnt_rev_tl_op", "mo_sin_rcnt_tl",
                    "mths_since_recent_bc"),
    "Delinquencies & payments": ("delinq_2yrs", "mths_since_last_delinq", "mths_since_recent_bc_dlq",
                                 "mths_since_recent_revol_delinq", "acc_now_delinq", "delinq_amnt", "num_tl_30dpd",
                                 "num_tl_120dpd_2m", "num_tl_90g_dpd_24m", "num_accts_ever_120_pd",
                                 "pct_tl_nvr_dlq", "chargeoff_within_12_mths"),
    "Public records & collections": ("pub_rec", "pub_rec_bankruptcies", "tax_liens", "mths_since_last_record",
                                     "mths_since_last_major_derog", "collections_12_mths_ex_med", "tot_coll_amt"),
}
TOP_NUMERIC = ("annual_inc", "loan_amnt")          # shown in sections 1 and 2


def check_layout(schema: InputSchema) -> None:
    """Every numeric input field is shown exactly once and has a label."""
    shown = list(TOP_NUMERIC) + [f for fields in INDICATOR_SECTIONS.values() for f in fields]
    if sorted(shown) != sorted(schema.numeric) or len(shown) != len(set(shown)):
        raise RuntimeError("form layout does not cover the numeric input fields exactly once")
    if set(FIELDS) != set(schema.numeric):
        raise RuntimeError("field labels do not match the numeric input fields")


def missing_required(record: dict) -> list[str]:
    """Required fields that are empty in a single-application record."""
    return [f for f in REQUIRED_FIELDS if record.get(f) in (None, "")]


@dataclass(frozen=True)
class BatchSplit:
    valid: pd.DataFrame            # rows that pass validation (original index kept)
    invalid: pd.DataFrame          # one row per invalid input row: row, problems
    file_problems: list[dict]      # problems that concern the whole file (e.g. missing columns)
    truncated: bool                # True if listing stopped at MAX_INVALID_ROWS


def split_valid_rows(df: pd.DataFrame, schema: InputSchema,
                     max_invalid: int = MAX_INVALID_ROWS) -> BatchSplit:
    """Separate rows that fail validation from the rest, using the shared validator.

    Validation reports at most 50 problems per call, so invalid rows are removed in
    rounds until the remainder validates. File-level problems (missing columns,
    duplicate columns, no rows) stop the split: nothing can be scored then.
    """
    remaining = df
    reasons: dict = {}
    while len(remaining):
        try:
            validate_frame(remaining, schema)
            break
        except InputValidationError as err:
            file_level = [p for p in err.problems if p["row"] is None]
            if file_level:
                return BatchSplit(df.iloc[:0], pd.DataFrame(columns=["row", "problems"]), file_level, False)
            for p in err.problems:
                reasons.setdefault(p["row"], []).append(f"{p['column']}={p['value']!r}: {p['reason']}")
            remaining = remaining.drop(index=list({p["row"] for p in err.problems}))
            if len(reasons) >= max_invalid:
                invalid = pd.DataFrame({"row": list(reasons), "problems": ["; ".join(v) for v in reasons.values()]})
                return BatchSplit(df.iloc[:0], invalid, [], True)
    invalid = pd.DataFrame({"row": list(reasons), "problems": ["; ".join(v) for v in reasons.values()]})
    return BatchSplit(remaining, invalid, [], False)