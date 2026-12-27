# E5: fuentes distintas con ETF, reglas publicadas y sin ajustar; coste 3 pb + 0,02 $/acción por lado
from lib import *
raw={}
for t in ("SPY","IEF","TLT","GLD","QQQ","IWM","XLB","XLE","XLF","XLI","XLK","XLP","XLU","XLV","XLY","EFA","EEM"):
    r=json.load(open(S+f"etf/{t}.json"))["chart"]["result"][0]; q=r["indicators"]["quote"][0]; i=pd.to_datetime(r["timestamp"],unit="s",utc=True).tz_convert("America/New_York").tz_localize(None).normalize(); raw[t]=pd.DataFrame({k:q[k] for k in("high","low","close")},index=i).groupby(level=0).last()
A=EF.loc["2004-12-01":]; R=A.pct_change(); C=pd.DataFrame({t:raw[t].close for t in raw}).reindex(A.index).ffill()
def pnl(W):   # W: pesos decididos con el cierre de t, ejecutados en el cierre de t+1 (un día de retraso, prudente)
    W=W.reindex(A.index).fillna(0).shift(1); r=(W.shift(1)*R[W.columns]).sum(axis=1); c=(W.diff().abs()*(3e-4+.02/C[W.columns])).sum(axis=1).shift(0); return (r-c)
me=pd.Series(A.index,index=A.index).groupby(A.index.to_period("M")).max().values
def mens(W): return W.reindex(A.index)[A.index.isin(me)].reindex(A.index).ffill()
v=R.rolling(60).std()*252**.5; P={}
P["SPY"]=pd.DataFrame(1.,A.index,["SPY"])
iv=1/v[["SPY","IEF","GLD"]]; P["CESTA bolsa/bono/oro"]=mens(iv.div(iv.sum(axis=1),axis=0))
P["SPY vol gestionada"]=mens((.12/v[["SPY"]]).clip(upper=1))
d=pd.Series(A.index,index=A.index); g=d.groupby(A.index.to_period("M")); o=g.cumcount(); n=g.transform("size"); fut=(n-1-o)
P["SPY giro de mes"]=pd.DataFrame({"SPY":((fut<=2)|(o<=1)).astype(float)})      # con el retraso de un día: del último cierre-1 al 3.er día
P["TLT fin de mes"]=pd.DataFrame({"TLT":((fut<=7)&(fut>=1)).astype(float)})
dl=C.diff(); up=dl.clip(lower=0).ewm(alpha=.5,adjust=False).mean(); dn=(-dl.clip(upper=0)).ewm(alpha=.5,adjust=False).mean(); rsi=100-100/(1+up/dn); sma=C.rolling(200).mean(); m5=C.rolling(5).mean()
def rsi2(t):
    e=(rsi[t]<10)&(C[t]>sma[t]); x=C[t]>m5[t]; s=pd.Series(np.nan,C.index); s[x]=0.; s[e]=1.; return s.ffill().fillna(0)
P["Rebote RSI2 SPY/QQQ/IWM"]=pd.DataFrame({t:rsi2(t)/3 for t in("SPY","QQQ","IWM")})
sec=["XLB","XLE","XLF","XLI","XLK","XLP","XLU","XLV","XLY"]; mo=A[sec].shift(21)/A[sec].shift(252)-1; rk=mo.rank(axis=1); P["Momentum sectores L/S"]=mens(((rk>=7).astype(float)-(rk<=3).astype(float))/6)
D=pd.DataFrame({k:pnl(w) for k,w in P.items()}).loc["2005-12-01":"2026-11-30"]; Mo=(1+D).groupby(D.index.to_period("M")).prod()-1; Mo.to_pickle(S+"etf_m.pkl")
B=todo(lineal,score=lambda q:q["s"]).neto
f=lambda x,a,b:x[(x.index.year>=a)&(x.index.year<=b)]
print(pd.DataFrame({k:dict(S06_11=sh(f(Mo[k],2006,2011)),S12_18=sh(f(Mo[k],2012,2018)),S19_26=sh(f(Mo[k],2019,2026)),S12_26=sh(f(Mo[k],2012,2026)),vol=f(Mo[k],2012,2026).std()*12**.5*100,ret=f(Mo[k],2012,2026).mean()*1200,corr_SPY=f(Mo[k],2012,2026).corr(f(Mo.SPY,2012,2026)),corr_R3=Mo[k].corr(B)) for k in Mo}).T.round(2).to_string())
