# panel rápido del motor: por mes, matrices numpy con z de características (como p32), temas, vol, fechas de ejecución
import sys; sys.path.insert(0,"/home/user/tfm_2a/pilot/src")
import numpy as np, pandas as pd, pickle, p46_velocidad as m
p32,p39,ref=m.p32,m.p39,m.ref
def z_y_temas(x):
    x=x.reset_index(drop=True); Z=pd.DataFrame(index=x.index)
    for c in p32.CHARS:
        g=x.groupby("date")[c]; w=x[c].clip(g.transform(lambda v:v.quantile(.01)),g.transform(lambda v:v.quantile(.99)))
        z=w.groupby(x.date).transform(p32.rank_gauss).where(x[c].notna()); Z[c]=z-z.groupby([x.date,x.sector]).transform("mean")
    q,T=p32.puntua(x); return q,Z,T
OUT={}
for br in m.BR:
    OUT[br]=[]
    for nom,x,A,PX,sector,_ in ref.segmentos():
        xx=(x if br=="TODOS" else x[x.lista]).reset_index(drop=True); q,Z,T=z_y_temas(xx)
        Z=Z.astype("float32"); T=T.astype("float32"); ok=q.composite.notna().values
        sec,tk,C,V=p39.sec_de(sector,A),A.columns,A.values,A.ffill().values
        fechas=sorted(q.date[ok].unique()); pos=A.index.get_indexer(fechas)+1; ix=dict(list(q[ok].reset_index().groupby("date")["index"])); R=A.pct_change(fill_method=None).values
        L=[]
        for k,d in enumerate(fechas):
            i=pos[k]; j=pos[k+1] if k+1<len(pos) else len(A)-1
            if j<=i: break
            I=ix[d].values; col=tk.get_indexer(q.ticker.values[I]); s=np.full(len(tk),np.nan); s[col]=q.composite.values[I]
            act=np.isfinite(s)&np.isfinite(C[i-1])&np.isfinite(C[i]); b=np.full(len(tk),np.nan); b[col]=q.beta.values[I]
            for qq in np.unique(sec):
                mm=sec==qq; o=mm&act&np.isfinite(b); b[mm]=np.where(np.isfinite(b[mm]),b[mm],np.median(b[o]) if o.any() else 1.)
            bps=np.clip(.02/PX.values[i]*1e4+6,None,40); full=lambda M:(lambda F:(F.__setitem__(col,M.values[I]),F)[1])(np.full((len(tk),M.shape[1]),np.nan,"float32"))
            vol=np.nanstd(R[max(0,i-252):i],axis=0); mc=np.full(len(tk),np.nan); mc[col]=xx.mktcap.values[I]
            L.append(dict(mes=pd.Period(d,"M")+1,d0=A.index[i],d1=A.index[j],sec=sec,act=act,r=np.nan_to_num(V[j]/V[i]-1),b=np.where(np.isfinite(b),b,1.),bps=np.where(np.isfinite(bps),bps,40),s=s,Z=full(Z),T=full(T),vol=np.where(vol>0,vol,np.nan),mc=mc,
              rs={h:np.nan_to_num(V[min(i+h,j)]/V[i]-1) for h in (5,10)}))
        OUT[br].append(L)
pickle.dump((list(p32.CHARS),list(p32.TEMAS),dict(p32.SIGNO),OUT),open("/tmp/claude-0/s/340544219467/scratchpad/datos.pkl","wb")); print({b:[len(l) for l in v] for b,v in OUT.items()})
