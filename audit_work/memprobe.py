import pandas as pd, time
t=time.time()
df=pd.read_csv("data/raw/accepted_2007_to_2018Q4.csv",nrows=200_000,low_memory=False)
mu=df.memory_usage(deep=True); obj=[c for c in df.columns if df[c].dtype==object or str(df[c].dtype).startswith("str")]
print("read200k s",round(time.time()-t,1),"total MB",mu.sum()/2**20,"obj MB",mu[obj].sum()/2**20, "n obj",len(obj))
print(mu[obj].sort_values(ascending=False).head(10)/2**20)
print(df.dtypes.value_counts())
s=pd.read_csv("audit_work/status_by_issue_year.csv",index_col=0); print(s.to_string())
