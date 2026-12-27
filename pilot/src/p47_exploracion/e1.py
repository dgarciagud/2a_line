# E1 radiografía: qué patas, qué temas, qué riesgo, cuánto ruido por el día de ejecución
import sys; sys.path.insert(0,"/home/user/tfm_2a/pilot/src")
import numpy as np, pandas as pd, pickle, p46_velocidad as m
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
cv,v3,p39,p28=m.cv,m.v3,m.p39,m.p28
m.carga_b(); S=m.SG["TODOS"]; pickle.dump({b:m.SG[b] for b in m.BR},open("/tmp/claude-0/s/340544219467/scratchpad/mesesB.pkl","wb"))
sh=lambda x: x.mean()/x.std()*12**.5
# rutas del motor guardando pesos
def pesos(L):
    W=np.zeros(len(L[0]["r"])); out=[]
    for k,q in enumerate(L):
        a=q["act"]&np.isfinite(q["todo"]); t=cv.objetivo(q["todo"],q["sec"],q["b"],a,W); sel=t!=0
        op=sel&((abs(t-W)>.00125)|(k==0)); n=np.where(op,t,W); n[~sel]=0; n=v3.neutraliza(n,op,q["sec"],q["b"]); n/=max(abs(n).sum(),1)
        r=q["r"]; mk=r[a].mean(); L_,C_=n>0,n<0
        out.append(dict(mes=q["mes"],largo=(n[L_]*(r[L_]-mk)).sum(),corto=(n[C_]*(r[C_]-mk)).sum(),cl=(abs(n-W)[(n>0)|(W>0)]*q["bps"][(n>0)|(W>0)]).sum()/1e4,cc=(abs(n-W)[(n<0)|(W<0)]*q["bps"][(n<0)|(W<0)]).sum()/1e4,bruto=n@r,disp=r[a].std()))
        W=n*(1+r)/(1+n@r)
    return pd.DataFrame(out).set_index("mes")
D=pd.concat([pesos(L) for L in S]); print("PATAS (exceso sobre media del universo, sin costes)"); 
for c in ("largo","corto","bruto"): print(f"  {c}: ret {D[c].mean()*1200:.2f}% vol {D[c].std()*1200/12**.5:.2f}% Sharpe {sh(D[c]):.2f}")
print("  coste largo/corto %",D.cl.mean()*1200,D.cc.mean()*1200)
D.to_pickle("/tmp/claude-0/s/340544219467/scratchpad/patas.pkl")
R=pd.read_csv(m.RES/"p45_series_netas.csv",index_col=0); R.index=pd.PeriodIndex(R.index,freq="M")
FF=p39.ff_mensual(); print("ff",FF.columns.tolist())
# IC neutral por tema y tramo
P=pd.concat([pd.DataFrame({"mes":q["mes"],"i":np.flatnonzero(q["act"]),"r":q["r"][q["act"]],"sec":q["sec"][q["act"]],"b":q["b"][q["act"]],"todo":q["todo"][q["act"]],"lenta":q["lenta"][q["act"]],"rapida":q["rapida"][q["act"]]}) for L in S for q in L])
def ic(g):
    X=np.column_stack([pd.get_dummies(g.sec).values.astype(float),g.b]); r=g.r.values-X@np.linalg.lstsq(X,g.r.values,rcond=None)[0]; r=pd.Series(r)
    return pd.Series({c:pd.Series(g[c].values).corr(r,method="spearman") for c in("todo","lenta","rapida")})
I=P.groupby("mes").apply(ic); y=I.index.year
print("IC neutral por tramo\n",I.groupby(pd.cut(y,[2011,2015,2019,2023,2026])).agg(["mean",lambda v:v.mean()/v.std()*len(v)**.5]).round(3).to_string())
