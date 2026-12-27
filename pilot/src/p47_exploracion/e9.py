# E9: temas a igual riesgo con órdenes compensadas; candidata final (acciones + cesta) y su robustez
from lib import *; import p46_velocidad as m
G=pd.read_pickle(S+"temasG.pkl"); v=G.expanding(24).std().shift(1).bfill(); w=1/v; w=w.div(w.sum(axis=1),axis=0); w=w.reindex(pd.period_range("2012-02","2026-11",freq="M")).ffill()
def sc(q): t=q["T"]; W=w.loc[q["mes"]].values; ok=np.isfinite(t); s=np.nansum(t*W,1)/np.where(ok.any(1),(ok*W).sum(1),np.nan); return np.where(q["act"],s,np.nan)
print(pd.DataFrame([fila(todo(lineal,b,score=f),b+n) for b in OUT for n,f in((" R3",lambda q:q["s"]),(" R3 temas igual riesgo",sc))]).round(2).to_string(index=False))
K=pd.read_csv("/home/user/tfm_2a/pilot/results/p45_series_netas.csv",index_col=0); K.index=pd.PeriodIndex(K.index,freq="M")
RFm=m.p39.ff_mensual().RF; 
EM=EF.pct_change(); v60=EM.rolling(60).std(); mi=pd.Series(EF.index,index=EF.index).groupby(EF.index.to_period("M")).max()
def cesta(ts,ig=None):
    P=[];w0=None;prev=None
    for a,b in zip(mi[:-1],mi[1:]):
        i=EF.index.get_loc(a)+1; j=EF.index.get_loc(b)+1
        if a<pd.Timestamp("2005-06-01") or j>=len(EF): continue
        x=(1/v60.loc[a,ts]) if ig is None else pd.Series(ig,ts); x=x/x.sum(); r=EF[ts].iloc[j]/EF[ts].iloc[i]-1; c=(x-(prev if prev is not None else 0)).abs().sum()*3e-4; P.append((b.to_period("M"),x@r-c)); prev=x*(1+r)/(1+x@r)
    return pd.Series(dict(P))
CE={"SPY/IEF/GLD riesgo igual":cesta(["SPY","IEF","GLD"]),"SPY/IEF (sin oro)":cesta(["SPY","IEF"]),"SPY/TLT/GLD":cesta(["SPY","TLT","GLD"]),"60/40 fijo":cesta(["SPY","IEF"],[.6,.4]),"SPY/EFA/EEM/IEF/GLD/DBC":cesta(["SPY","EFA","EEM","IEF","GLD","DBC"])}
def comb(a,c):
    D=pd.concat([a.rename("a"),c.rename("c")],axis=1,join="inner").dropna(); h=c[c.index<D.index[0]].iloc[-36:]; va=pd.Series(.029/12**.5 if a.std()>.007 else a.std(),D.index)
    s=pd.DataFrame({"a":D.a.expanding(12).std().shift(1).bfill(),"c":pd.concat([h,D.c]).rolling(36,12).std().shift(1).reindex(D.index)}); w=1/s; w=w.div(w.sum(axis=1),axis=0); return (w*D).sum(axis=1),w.c,D
rows=[]
for br in("TODOS","LISTA_DARWINEX"):
    A={k:K[f"{br}_{k}"] for k in("P32","R1","R2","R3")}; A["MEDIA de las 4"]=pd.DataFrame(A).mean(axis=1)
    for a,s in A.items():
        x,w_,D=comb(s,CE["SPY/IEF/GLD riesgo igual"]); y=x.index.year; ex=x-w_*RFm.reindex(x.index).fillna(RFm.iloc[-1])
        rows.append(dict(br=br,acc=a,solo=sh(s),total=sh(x),exceso=sh(ex),corr=D.corr().iloc[0,1],w=w_.mean(),vol=x.std()*346,dd=((1+x).cumprod()/(1+x).cumprod().cummax()-1).min()*100,meses=(x>0).mean()*100,sem=((1+x).rolling(6).apply(np.prod).dropna()>1).mean()*100,**{f"{p}-{q}":sh(ex[(y>=p)&(y<=q)]) for p,q in((2012,2016),(2017,2021),(2022,2026))},peor_año=((1+x).groupby(y).prod()-1).min()*100))
print(pd.DataFrame(rows).round(2).to_string(index=False))
s=K.TODOS_R3; print("cestas alternativas (con p32 / media):",{k:(round(sh(c[c.index>="2012-02"]),2),round(sh(comb(K.TODOS_P32,c)[0]),2),round(sh(comb(K[[f"TODOS_{q}" for q in("P32","R1","R2","R3")]].mean(axis=1),c)[0]),2)) for k,c in CE.items()})
c=CE["SPY/IEF/GLD riesgo igual"]; rf=RFm.reindex(c.index).fillna(RFm.iloc[-1]); print("cesta sola exceso 2006-11, 2012-26:",round(sh((c-rf)[c.index.year<=2011]),2),round(sh((c-rf)[c.index.year>=2012]),2))
x,w_,D=comb(K.TODOS_P32,c); ex=(x-w_*rf.reindex(x.index)).values; rng=np.random.default_rng(1); n=len(ex); ix=((rng.integers(0,n,(5000,30))[:,:,None]+np.arange(6))%n).reshape(5000,-1)[:,:n]; b=ex[ix].mean(1)/ex[ix].std(1)*12**.5; print("p32+cesta exceso IC90",np.quantile(b,[.05,.5,.95]).round(2),"P(<0,6)",(b<.6).mean().round(2),"DSR N=28/100",round(m.p28.dsr(ex,28),2),round(m.p28.dsr(ex,100),2))
# ¿p32 añade a la cesta?  y esperanza con recortes
for sa,sc_ in((.29,.75),(.2,.45),(.1,.45),(.29,.45),(.2,.3)):
    r=-.2; print("acciones",sa,"cesta",sc_,"corr -0,2 -> igual riesgo",round((sa+sc_)/(2+2*r)**.5,2)," corr 0 ->",round((sa+sc_)/2**.5,2))
x.to_pickle(S+"cand.pkl")
