# E6: combinaciones a igual riesgo (vol pasada 36m con mínimo), bruto <=1; y alfas de las piezas cortas
from lib import *
Mo=pd.read_pickle(S+"etf_m.pkl"); R3=todo(lineal,score=lambda q:q["s"]).neto; L3=todo(lineal,"LISTA_DARWINEX",score=lambda q:q["s"]).neto
V=pd.read_csv("/home/user/tfm_2a/pilot/results/p46_faseA_series.csv",index_col=0); V.index=pd.PeriodIndex(V.index,freq="M")
# alfa de cada pieza ETF frente a SPY+IEF+GLD (¿solo es beta?)
EM=(1+EF.pct_change()).groupby(EF.index.to_period("M")).prod()-1
for k in Mo:
    for a,b in((2006,2011),(2012,2026)):
        z=pd.concat([Mo[k],EM[["SPY","IEF","GLD"]]],axis=1,join="inner").dropna(); z=z[(z.index.year>=a)&(z.index.year<=b)]; X=np.column_stack([np.ones(len(z)),z.iloc[:,1:]]); y=z.iloc[:,0].values; be=np.linalg.lstsq(X,y,rcond=None)[0]; e=y-X@be; se=(np.linalg.inv(X.T@X)[0,0]*e.var(ddof=4))**.5
        if k!="SPY": print(f"{k:26s}{a}-{b} alfa {be[0]*1200:5.2f}% t {be[0]/se:5.2f} beta SPY {be[1]:.2f}")
def combo(D):   # riesgo igual con vol expansiva pasada (mín 24 m; antes, la primera disponible), bruto 1
    v=D.expanding(24).std().shift(1).bfill(); w=1/v; w=w.div(w.sum(axis=1),axis=0); return (w*D).sum(axis=1),w.mean()
f=lambda x,a,b:x[(x.index.year>=a)&(x.index.year<=b)]
A={"acciones":R3}; sets={"acciones+cesta":["CESTA bolsa/bono/oro"],"acciones+SPY":["SPY"],"acciones+cesta+finmes TLT+RSI2":["CESTA bolsa/bono/oro","TLT fin de mes","Rebote RSI2 SPY/QQQ/IWM"],"acciones+cesta+4 (con giro)":["CESTA bolsa/bono/oro","TLT fin de mes","Rebote RSI2 SPY/QQQ/IWM","SPY giro de mes"],"SOLO cesta+finmes+RSI2":["CESTA bolsa/bono/oro","TLT fin de mes","Rebote RSI2 SPY/QQQ/IWM"]}
rows=[]
for br,s in(("TODOS",R3),("LISTA",L3),("CPZ 2006-11",V.V0)):
    for n,c in sets.items():
        D=Mo[c].copy()
        if "SOLO" not in n: D.insert(0,"acc",s)
        D=D.dropna(); D=D[D.index>="2006-01"]; x,w=combo(D)
        rows.append(dict(br=br,combo=n,neto=sh(x),ret=x.mean()*1200,vol=x.std()*12**.5*100,dd=((1+x).cumprod()/(1+x).cumprod().cummax()-1).min()*100,mesesPos=(x>0).mean()*100,sem=((1+x).rolling(6).apply(np.prod)-1>0).mean()*100,corrSPY=x.corr(Mo.SPY),**{f"{a}-{b}":(sh(f(x,a,b)) if len(f(x,a,b))>20 else np.nan) for a,b in((2012,2016),(2017,2021),(2022,2026))},w_acc=w.iloc[0]))
print(pd.DataFrame(rows).round(2).to_string(index=False)); print("R3 corr",pd.concat([R3.rename("R3"),Mo],axis=1).dropna().corr().round(2).to_string())
