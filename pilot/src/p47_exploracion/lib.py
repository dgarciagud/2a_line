import sys; sys.path.insert(0,"/home/user/tfm_2a/pilot/src")
import numpy as np, pandas as pd, pickle, json, glob, os
S="/tmp/claude-0/s/340544219467/scratchpad/"
def etfs():
    o={}
    for f in glob.glob(S+"etf/*.json"):
        r=json.load(open(f))["chart"]["result"][0]; a=r["indicators"].get("adjclose",[{}])[0].get("adjclose") or r["indicators"]["quote"][0]["close"]
        i=pd.to_datetime(r["timestamp"],unit="s",utc=True).tz_convert("America/New_York").tz_localize(None).normalize(); s=pd.Series(a,index=i,dtype=float); o[os.path.basename(f)[:-5].replace("%5E","")]=s[~s.index.duplicated(keep="last")]
    return pd.DataFrame(o).sort_index()
E=etfs(); EF=E.ffill()
CH,TE,SG,OUT=pickle.load(open(S+"datos.pkl","rb"))
sh=lambda x:float(np.mean(x)/np.std(x,ddof=1)*12**.5)
def er(t,q): a=EF[t].asof(q["d0"]); return EF[t].asof(q["d1"])/a-1
def neutral(w,ix,sec,b,con_beta=True):
    U=np.unique(sec); A=np.vstack([(sec==u).astype(float) for u in U]+([b] if con_beta else [])); x=np.linalg.lstsq(A[:,ix],-(A@w),rcond=1e-8)[0]; w=w.copy(); w[ix]+=x; return w
def corto_etf(L,score,N=100,K=150,theta=1.,peso="nota",etf="SPY",band=.00125,beta0=0.,be=1.5,bruto=1.):
    """Corto en las N peores con permanencia K + largo en un ETF; beta neta beta0; bruto total = bruto."""
    n=len(L[0]["r"]); W=np.zeros(n); E_=0.; H=[]
    for k,q in enumerate(L):
        s=score(q); a=q["act"]&np.isfinite(s); rk=pd.Series(np.where(a,s,np.nan)).rank(method="first").values
        el=set(np.flatnonzero((W<0)&a&(rk<=K)));  o=np.argsort(np.where(np.isfinite(rk),rk,np.inf))
        if len(el)>N: el=set(sorted(el,key=lambda i:rk[i])[:N])
        for i in o:
            if len(el)>=N or not np.isfinite(rk[i]): break
            el.add(i)
        el=np.array(sorted(el)); v=q["vol"][el]; v=np.where(np.isfinite(v),v,np.nanmedian(q["vol"]))
        w=np.ones(len(el)) if peso=="igual" else np.clip(-s[el],.25,2) if peso=="nota" else 1/v if peso=="ivol" else np.clip(-s[el],.25,2)/v
        se=q["sec"][el]; na=pd.Series(q["sec"][a]).value_counts(normalize=True)     # sector del corto = sector del universo
        for u in np.unique(se): w[se==u]*=na[u]/w[se==u].sum()
        w=np.minimum(w/w.sum(),.02); w/=w.sum(); t=np.zeros(n); t[el]=-w
        bs=(w*q["b"][el]).sum(); gs=(bruto-beta0)/(1+bs); ge=beta0+gs*bs; t*=gs
        p=W+(theta if k else 1)*(t-W); p[(t==0)&((rk>K)|~a)]=0 if theta==1 else p[(t==0)&((rk>K)|~a)]; p[~a]=0
        new=np.where((abs(p-W)>band)|(t==0)|(k==0),p,W); new[~a]=0; ge=beta0-new@q['b']; g=abs(new).sum()+ge
        if g>bruto: new*=bruto/g; ge*=bruto/g
        c=(abs(new-W)@q["bps"])/1e4+abs(ge-E_)*be/1e4; re=er(etf,q); b_=new@q["r"]+ge*re
        H.append((q["mes"],b_,c,b_-c,abs(new-W).sum()/2,abs(new).sum(),ge,new@q["b"]+ge)); W=new*(1+q["r"])/(1+b_-c); E_=ge*(1+re)/(1+b_-c)
    return pd.DataFrame(H,columns=["mes","bruto","coste","neto","rot","cortos","etf","beta"]).set_index("mes")
def lineal(L,score,theta=.4,band=.0005,lados="LS"):
    """R3 de p45: todas las acciones, peso nota/vol, neutral sector+beta, bruto 1, paso theta."""
    n=len(L[0]["r"]); W=np.zeros(n); H=[]
    for k,q in enumerate(L):
        s=score(q); a=q["act"]&np.isfinite(s); ix=np.flatnonzero(a); v=q["vol"][ix]; v=np.where(np.isfinite(v),v,np.nanmedian(v)); v=np.clip(v,*np.quantile(v,[.01,.99])); t=np.zeros(n)
        X=np.column_stack([pd.get_dummies(q["sec"][ix]).values.astype(float),q["b"][ix]]); Xi=X/v[:,None]**2; u=s[ix]/v; u=u-Xi@np.linalg.lstsq(X.T@Xi,X.T@u,rcond=None)[0]
        u/=abs(u).sum(); u=np.clip(u,-.01,.01); t[ix]=u; p=W+(theta if k else 1)*(t-W); op=a&((abs(p-W)>band)|(k==0)); new=np.where(op,p,W); new[~a]=0; new=neutral(new,np.flatnonzero(op),q["sec"],q["b"]); new/=max(abs(new).sum(),1)
        c=(abs(new-W)@q["bps"])/1e4; b_=new@q["r"]; H.append((q["mes"],b_,c,b_-c,abs(new-W).sum()/2)); W=new*(1+q["r"])/(1+b_-c)
    return pd.DataFrame(H,columns=["mes","bruto","coste","neto","rot"]).set_index("mes")
def todo(f,br="TODOS",**k): return pd.concat([f(L,**k) for L in OUT[br]])
def fila(h,n=""):
    y=h.index.year; return dict(regla=n,bruto=sh(h.bruto),neto=sh(h.neto),ret=h.neto.mean()*1200,vol=h.neto.std()*12**.5*100,rot=h.rot.mean(),**{f"{a}-{b}":sh(h.neto[(y>=a)&(y<=b)]) for a,b in((2012,2016),(2017,2021),(2022,2026))})
