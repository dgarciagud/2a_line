# E7: robustez. (a) RSI2 y fin de mes contra placebos con los mismos días dentro; (b) sensibilidad de parámetros; (c) acciones+bolsa+bonos 1967-2011 en exceso de letras; (d) recortes
from lib import *; exec(open("e5.py").read().split("D=pd.DataFrame({k:pnl(w)")[0].split("from lib import *")[1])
f=lambda x,a,b:x[(x.index.year>=a)&(x.index.year<=b)]; anual=lambda r:r.mean()/r.std()*252**.5
rng=np.random.default_rng(0)
for k in("Rebote RSI2 SPY/QQQ/IWM","TLT fin de mes","SPY giro de mes"):
    W=P[k].reindex(A.index).fillna(0)
    for a,b in((2006,2011),(2012,2026)):
        o=anual(f(pnl(W),a,b)); pl=[anual(f(pnl(pd.DataFrame(np.roll(W.values,int(s),axis=0),W.index,W.columns)),a,b)) for s in rng.integers(30,len(W)-30,300)]
        print(f"{k:26s}{a}-{b} Sharpe {o:.2f} | placebo desplazado media {np.mean(pl):.2f} p95 {np.quantile(pl,.95):.2f} p {np.mean(np.array(pl)>=o):.3f}")
print("sensibilidad RSI2 2012-26:",{(u,x):round(anual(f(pnl(pd.DataFrame({t:(lambda s:(s.__setitem__(C[t]>C[t].rolling(x).mean(),0.),s.__setitem__((rsi[t]<u)&(C[t]>sma[t]),1.),s.ffill().fillna(0))[2])(pd.Series(np.nan,C.index))/3 for t in("SPY","QQQ","IWM")})),2012,2026)),2) for u in(5,10,20) for x in(3,5,10)})
print("sensibilidad fin de mes TLT 2012-26:",{n:round(anual(f(pnl(pd.DataFrame({"TLT":((fut<=n)&(fut>=1)).astype(float)})),2012,2026)),2) for n in(3,5,7,9,11)}, "IEF 7:",round(anual(f(pnl(pd.DataFrame({"IEF":((fut<=7)&(fut>=1)).astype(float)})),2012,2026)),2))
# (c) historia larga
FF=pd.read_parquet("/home/user/tfm_2a/data/processed/factors_ff.parquet"); FF.index=FF.index.to_period("M")
y=pd.read_csv(S+"fred/GS10.csv",index_col=0,parse_dates=True).iloc[:,0].astype(float)/100; y.index=y.index.to_period("M")
def bono(y):
    y1=y.shift(1); d=(1-(1+y/2)**-20)/y; return (y1/12+(y1/2*2-0)*0+ -d*(y-y1)+.5*d**2*(y-y1)**2)
bo=bono(y)-FF.RF; V=pd.read_csv("/home/user/tfm_2a/pilot/results/p46_faseA_series.csv",index_col=0); V.index=pd.PeriodIndex(V.index,freq="M")
D=pd.concat([V.V0.rename("acc"),FF["Mkt-RF"].rename("bolsa"),bo.rename("bono")],axis=1).dropna()
v=D.rolling(36,12).std().shift(1).bfill()
def rp(c): w=1/v[c]; w=w.div(w.sum(axis=1),axis=0); return (w*D[c]).sum(axis=1)
# cesta = bolsa+bono a igual riesgo; total = acciones y cesta a igual riesgo
ces=rp(["bolsa","bono"]); vv=pd.concat([D.acc,ces],axis=1).rolling(36,12).std().shift(1).bfill(); w=1/vv; w=w.div(w.sum(axis=1),axis=0); tot=w.iloc[:,0]*D.acc+w.iloc[:,1]*ces
for a,b in((1967,1981),(1982,1999),(2000,2011),(1967,2011)): print(f"{a}-{b} exceso de letras: acciones {sh(f(D.acc,a,b)):.2f} bolsa {sh(f(D.bolsa,a,b)):.2f} bono {sh(f(D.bono,a,b)):.2f} cesta {sh(f(ces,a,b)):.2f} TOTAL {sh(f(tot,a,b)):.2f} corr acc-bolsa {f(D.acc,a,b).corr(f(D.bolsa,a,b)):.2f}")
