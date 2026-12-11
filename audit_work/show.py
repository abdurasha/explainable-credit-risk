import json,pandas as pd
pd.set_option("display.width",250)
r=json.load(open("audit_work/pass2_results.json"))
print(pd.DataFrame(r["loan_status"]).to_string())
print(json.dumps(r["temporal"]["date_min"]),json.dumps(r["temporal"]["date_max"]),r["temporal"]["date_unparsed"])
print(pd.DataFrame(r["temporal"]["by_year"]).to_string())
print(pd.DataFrame(r["temporal"]["matured_by_year"]).to_string())
print(pd.read_csv("audit_work/maturity_by_year_term.csv").to_string())
a=pd.read_csv("audit_work/univariate_auc_screen.csv"); print(a.head(45).to_string())
for c in ["hardship_flag","pymnt_plan","policy_code","initial_list_status","disbursement_method","application_type","verification_status","term","debt_settlement_flag","home_ownership","emp_length"]:
    print(c, r["cat_counts_small"].get(c))
