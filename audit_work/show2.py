import pandas as pd, pickle
pd.set_option("display.width",250); pd.set_option("display.max_rows",300)
inv=pd.read_csv("dataset_column_inventory.csv")
print(inv[["column_name","dtype","missing_percentage","unique_count","leakage_classification","first_year_missing_below_50pct","univariate_auc"]].to_string())
m=pd.read_csv("audit_work/missing_pct_by_issue_year.csv",index_col=0)
print(m.loc[["emp_title","emp_length","desc","revol_util","dti","tot_cur_bal","mths_since_recent_inq","open_acc_6m","all_util","il_util","bc_util","num_tl_120dpd_2m","mo_sin_old_il_acct","mort_acc","pct_tl_nvr_dlq","annual_inc_joint","sec_app_fico_range_low","title","disbursement_method","hardship_flag"]].to_string())
R=pickle.load(open("audit_work/pass1_stats.pkl","rb"))
for c in ["annual_inc","dti","loan_amnt","int_rate","revol_util","fico_range_low","installment","funded_amnt","funded_amnt_inv"]:
    print(c,R["num_min"][c],R["num_max"][c],R["num_sum"][c]/R["num_cnt"][c])
