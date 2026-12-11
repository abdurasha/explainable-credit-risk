import pandas as pd, json
inv=pd.read_csv("dataset_column_inventory.csv")
print(inv[inv.dtype=="object"].column_name.tolist())
s=json.load(open("audit_summary.json"))
print(len(s["recommended_feature_set"]["tier2_application_bureau_available_mid_2012_plus"]))
m=pd.read_csv("audit_work/missing_pct_by_issue_year.csv",index_col=0)
print(m.loc[["mths_since_last_major_derog","mths_since_recent_bc_dlq","mths_since_recent_revol_delinq","acc_open_past_24mths","mths_since_last_delinq"]].to_string())
