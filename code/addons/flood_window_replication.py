"""Flood-window replication (2026-12-04): flood offset at fixed absorbed shortwave, estimated separately
for each flood window against the dry season of the same year (complete days, n_hh >= 40), with
7-day moving-block bootstrap (1000 replicates, seed 20261204). Input: results/tables/e0_daily_ecosystem.csv.
Run: python3 -I code/addons/flood_window_replication.py results/tables/e0_daily_ecosystem.csv
"""
import pandas as pd, numpy as np, sys
d=pd.read_csv(sys.argv[1],parse_dates=['date'])
d=d[d.n_hh>=40].copy()
W={'F2015':('2015-03-01','2015-06-30'),'D2015':('2015-07-01','2015-10-31'),
   'F2016':('2016-02-04','2016-06-20'),'D2016':('2016-06-21','2016-10-31'),
   'F2016b':('2016-11-18','2016-12-31'),'W1516':('2015-11-01','2016-02-03')}
def tag(t):
    for k,(a,b) in W.items():
        if pd.Timestamp(a)<=t<=pd.Timestamp(b): return k
d['w']=d.date.map(tag); d=d[d.w.notna()]
rng=np.random.default_rng(20261204)
def blocks(x,B=7):
    n=len(x); k=int(np.ceil(n/B)); st=rng.integers(0,max(n-B+1,1),k)
    idx=np.concatenate([np.arange(s,min(s+B,n)) for s in st])[:n]; return x.iloc[idx]
def fit(sub,y,flood):
    X=np.column_stack([np.ones(len(sub)),sub.absSW.values,(sub.w==flood).astype(float).values])
    return np.linalg.lstsq(X,sub[y].values,rcond=None)[0][2]
rows=[]
for F,D in [('F2015','D2015'),('F2016','D2016'),('F2016b','D2016'),('W1516','D2016')]:
    sub=d[d.w.isin([F,D])].sort_values('date')
    for y in ['sigma0','sigma1','EF','Bowen','GPP_gC','dT','albedo']:
        est=fit(sub,y,F); bs=[]
        for _ in range(1000):
            a=blocks(sub[sub.w==F]); b=blocks(sub[sub.w==D]); bs.append(fit(pd.concat([a,b]),y,F))
        lo,hi=np.percentile(bs,[2.5,97.5])
        rows.append((F,D,y,(sub.w==F).sum(),(sub.w==D).sum(),est,lo,hi,sub[sub.w==F][y].mean(),sub[sub.w==D][y].mean()))
o=pd.DataFrame(rows,columns=['flood','dry','var','nF','nD','offset_fixed_absSW','lo95','hi95','mean_F','mean_D'])
pd.set_option('display.width',250); print(o.round(4).to_string(index=False))
o.to_csv(sys.argv[2] if len(sys.argv)>2 else 'e5_flood_window_replication.csv',index=False)
