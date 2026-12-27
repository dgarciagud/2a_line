# E2: ¿FRED-MD (PCA McCracken-Ng, regímenes) sirve para mover los 13 temas? JKP 1963-2025, evaluación 1985-2025 fuera de muestra
import numpy as np, pandas as pd, glob, os, sys
from sklearn.cluster import KMeans
from concurrent.futures import ProcessPoolExecutor
S="/tmp/claude-0/s/340544219467/scratchpad/"
tc=dict(l.split() for l in open(S+"tc.txt")); X={}
for s,c in tc.items():
    d=pd.read_csv(f"{S}fred/{s}.csv",index_col=0,parse_dates=True,na_values="."); 
    if not len(d) or not isinstance(d.index,pd.DatetimeIndex): continue
    v=d.iloc[:,0].astype(float).groupby(d.index.to_period("M")).mean().dropna(); X[s]=v
rec=X.pop("USREC"); L=pd.DataFrame(X)
for a,b in (("TB3MS","FEDFUNDS"),("TB6MS","FEDFUNDS"),("GS1","FEDFUNDS"),("GS5","FEDFUNDS"),("GS10","FEDFUNDS"),("AAA","FEDFUNDS"),("BAA","FEDFUNDS"),("BAA","AAA")): L[a+"-"+b]=L[a]-L[b]; tc[a+"-"+b]="1"
def tr(v,c):
    c=int(c); l=np.log(v.where(v>0))
    return {1:v,2:v.diff(),4:l,5:l.diff(),6:l.diff().diff()}[c]
Z=pd.DataFrame({k:tr(L[k],tc[k]) for k in L}); Z=Z[Z.index>="1960-01"].shift(1)     # un mes de retraso extra: publicación
J=pd.read_parquet("/home/user/tfm_2a/data/processed/jkp_themes.parquet"); J.index=J.index.to_period("M"); J=J[(J.index>="1963-01")]
V=J.rolling(36).std().shift(1)*12**.5; Y=(J/V).loc["1966-01":]      # temas a igual riesgo
def feats(shift=0,n=8):
    z=Z.copy()
    if shift: z=pd.DataFrame(np.roll(z.values,shift,axis=0),index=z.index,columns=z.columns)
    out={}
    for y in range(1985,2026):
        h=z[z.index<f"{y}-01"]; ok=h.columns[h.notna().sum()>=120]; h=h[ok]; m,s=h.mean(),h.std(); f=lambda q:((q[ok]-m)/s).clip(-5,5).fillna(0)
        U,sv,Vt=np.linalg.svd(f(h).values,full_matrices=False); P=Vt[:n].T
        out[y]=(pd.DataFrame(f(h)@P,index=h.index)/ (sv[:n]/len(h)**.5), pd.DataFrame(f(z[(z.index>=f"{y}-01")&(z.index<f"{y+1}-01")]).values@P/(sv[:n]/len(h)**.5),index=z.index[(z.index>=f"{y}-01")&(z.index<f"{y+1}-01")]))
    return out
def corre(shift):
    F=feats(shift); W={k:[] for k in("EW","RIDGE","REG5","MOM12")}
    for y,(tr_,te) in F.items():
        # características en t (ya retrasadas) -> rentabilidad de t+1
        a=tr_.copy(); a.index=a.index+1; c=a.index.intersection(Y.index); c=c[c<f"{y}-01"]; A=a.loc[c].values; B=Y.loc[c].values; mu=B.mean(0)
        A1=A-A.mean(0); lam=len(c)*1.0; be=np.linalg.solve(A1.T@A1+lam*np.eye(A1.shape[1])*2,A1.T@(B-mu))
        q=pd.concat([tr_.iloc[[-1]],te]).iloc[:-1] if len(te) else te
        q=pd.concat([tr_.iloc[[-1]],te]); q.index=q.index+1; q=q[(q.index>=f"{y}-01")&(q.index<f"{y+1}-01")]
        km=KMeans(5,n_init=3,random_state=0).fit(A); lab=km.labels_
        mr=np.array([(B[lab==k].sum(0)+36*mu)/((lab==k).sum()+36) for k in range(5)])
        for t in q.index:
            if t not in Y.index: continue
            W["EW"].append((t,np.ones(13)/13))
            p=mu+(q.loc[t].values-A.mean(0))@be; w=np.clip(p,0,None); W["RIDGE"].append((t,w/w.sum() if w.sum()>0 else np.ones(13)/13))
            p=mr[km.predict(q.loc[[t]].values)[0]]; w=np.clip(p,0,None); W["REG5"].append((t,w/w.sum() if w.sum()>0 else np.ones(13)/13))
            m=Y[(Y.index<t)].iloc[-12:].mean().values; w=np.clip(m,0,None); W["MOM12"].append((t,w/w.sum() if w.sum()>0 else np.ones(13)/13))
            W.setdefault("MEDIA",[]).append((t,(lambda w:w/w.sum())(np.clip(mu,0,None))))
    R={k:pd.Series({t:w@Y.loc[t].values for t,w in v}) for k,v in W.items()}; T={k:np.mean([abs(v[i][1]-v[i-1][1]).sum()/2 for i in range(1,len(v))]) for k,v in W.items()}
    return pd.DataFrame(R),T
sh=lambda x:x.mean()/x.std()*12**.5
if __name__=="__main__":
    R,T=corre(0); print("series FRED",Z.shape[1]); tab=pd.DataFrame({f"{a}-{b}":R[(R.index>=f"{a}-01")&(R.index<=f"{b}-12")].apply(sh) for a,b in((1985,2025),(1985,2003),(2004,2011),(2012,2025))}); tab["rot"]=pd.Series(T); print(tab.round(2).to_string())
    with ProcessPoolExecutor(3) as ex: pl=[r[0].apply(sh) for r in ex.map(corre,range(40,700,17))]
    pl=pd.DataFrame(pl); print("placebo circular (n=%d): media / p95 / p"%len(pl)); print({k:(round(pl[k].mean(),2),round(pl[k].quantile(.95),2),round((1+(pl[k]>=sh(R[k])).sum())/(len(pl)+1),3)) for k in("RIDGE","REG5")})
    # descriptivo: régimen y temas (periodo completo, no operable)
    rr=rec.reindex(J.index); vix=None
    print("Sharpe multitema en recesión / expansión",round(sh(Y.mean(axis=1)[rr.reindex(Y.index)==1]),2),round(sh(Y.mean(axis=1)[rr.reindex(Y.index)==0]),2))
    R.to_pickle(S+"e2.pkl")
