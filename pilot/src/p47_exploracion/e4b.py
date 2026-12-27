from lib import *; import p46_velocidad as m; from concurrent.futures import ProcessPoolExecutor
FF=m.p39.ff_mensual(); FF.index=pd.PeriodIndex(FF.index,freq="M") if not isinstance(FF.index,pd.PeriodIndex) else FF.index
z=lambda q:q["s"]
cfg=[("R3 lineal",lineal,{}),("corto+SPY",corto_etf,{}),("corto+RSP",corto_etf,dict(etf="RSP")),("corto+SPY t.4",corto_etf,dict(theta=.4)),("corto+RSP t.4",corto_etf,dict(theta=.4,etf="RSP")),("corto50+RSP t.4",corto_etf,dict(N=50,K=75,theta=.4,etf="RSP")),("corto200+RSP t.4",corto_etf,dict(N=200,K=250,theta=.4,etf="RSP"))]
def reg(h):
    d=pd.concat([h.neto,FF],axis=1,join="inner").dropna(); X=np.column_stack([np.ones(len(d)),d[["Mkt-RF","SMB","HML","RMW","CMA","Mom"]]]); y=d.neto.values; b=np.linalg.lstsq(X,y,rcond=None)[0]; e=y-X@b; se=np.sqrt(np.diag(np.linalg.inv(X.T@X))*e.var(ddof=7)); return dict(alfa=b[0]*1200,t_alfa=b[0]/se[0],mkt=b[1],smb=b[2],mom=b[6])
def f(a): (n,g,k),br=a; h=todo(g,br,score=z,**k); return br,dict(fila(h,n),**reg(h))
if __name__=="__main__":
    with ProcessPoolExecutor(4) as ex: r=list(ex.map(f,[(c,b) for b in("TODOS","LISTA_DARWINEX") for c in cfg]))
    for b in("TODOS","LISTA_DARWINEX"): print(b); print(pd.DataFrame([x[1] for x in r if x[0]==b]).round(2).to_string(index=False))
