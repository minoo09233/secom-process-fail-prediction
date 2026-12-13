import sys, numpy as np, pandas as pd, json
X = pd.read_csv(sys.argv[1], sep=r"\s+", header=None); X.columns=[f"S{i:03d}" for i in range(X.shape[1])]
lab = pd.read_csv(sys.argv[2], sep=" ", header=None, names=["y","dt"], quotechar='"')
y=(lab.y==1).astype(int).values; ts=pd.to_datetime(lab.dt, format="%d/%m/%Y %H:%M:%S")
o=np.argsort(ts.values); s=X["S059"].values[o]; yy=y[o]; t=ts.values[o]
# rolling std to locate change point
r=pd.Series(s).rolling(50,center=True).std()
print("rolling std at 100,300,450,500,700,1000:", [round(r[i],2) for i in [100,300,450,500,700,1000]])
# simple change point: minimize within-segment variance
best=min(range(100,1400), key=lambda k: np.nanvar(s[:k])*k + np.nanvar(s[k:])*(len(s)-k))
print("change point index", best, "time", pd.Timestamp(t[best]))
R={"change_idx":best,"change_time":str(pd.Timestamp(t[best])),
 "before":{"n":best,"fail_pct":round(100*yy[:best].mean(),1),"S059_std":round(np.nanstd(s[:best]),2),"S059_mean":round(np.nanmean(s[:best]),2)},
 "after":{"n":len(s)-best,"fail_pct":round(100*yy[best:].mean(),1),"S059_std":round(np.nanstd(s[best:]),2),"S059_mean":round(np.nanmean(s[best:]),2)}}
# SPC with baseline from stable after-shift pass data (first 300 after change)
b=s[best:best+300][yy[best:best+300]==0]; b=b[~np.isnan(b)]
mu,sd=b.mean(),b.std(); ucl,lcl=mu+3*sd,mu-3*sd
seg=slice(best,len(s)); ss=s[seg]; ys=yy[seg]; ok=~np.isnan(ss)
ooc=((ss>ucl)|(ss<lcl))&ok
R["spc_stable_baseline"]={"CL":round(mu,2),"UCL":round(ucl,2),"LCL":round(lcl,2),"ooc_points":int(ooc.sum()),
 "fail_pct_ooc":round(100*ys[ooc].mean(),1),"fail_pct_in":round(100*ys[(~ooc)&ok].mean(),1),
 "fails_caught":int(ys[ooc].sum()),"fails_total_after":int(ys.sum())}
# how many of the 104 fails are in the before segment
R["fails_before"]=int(yy[:best].sum()); R["fails_after"]=int(yy[best:].sum())
# fraction of sensors with a big variance change across the same point
ratios=[]
for c in X.columns:
    v=X[c].values[o]; a,bb=np.nanstd(v[:best]),np.nanstd(v[best:])
    if a>0 and bb>0: ratios.append(a/bb)
ratios=np.array(ratios); R["sensors_std_ratio_over_2_or_under_0.5"]=int(((ratios>2)|(ratios<0.5)).sum()); R["sensors_compared"]=len(ratios)
print(json.dumps(R,indent=1))
