from lib import *; from concurrent.futures import ProcessPoolExecutor
z=lambda q:q["s"]
cfg=[("R3 lineal (control)",lineal,{}),("corto+SPY",corto_etf,{}),("corto+RSP",corto_etf,dict(etf="RSP")),("corto+SPY igual peso",corto_etf,dict(peso="igual")),("corto+SPY nota/vol",corto_etf,dict(peso="nv")),("corto+RSP nota/vol",corto_etf,dict(etf="RSP",peso="nv")),
 ("corto+SPY theta .4",corto_etf,dict(theta=.4)),("corto+RSP theta .4",corto_etf,dict(theta=.4,etf="RSP")),("corto200+RSP",corto_etf,dict(N=200,K=250,etf="RSP")),("corto50+RSP",corto_etf,dict(N=50,K=75,etf="RSP"))]
def f(a): (n,g,k),br=a; h=todo(g,br,score=z,**k); return br,fila(h,n),(h.beta.mean(),h.cortos.mean(),h.etf.mean()) if "beta" in h else ()
if __name__=="__main__":
    with ProcessPoolExecutor(4) as ex: r=list(ex.map(f,[(c,b) for b in("TODOS","LISTA_DARWINEX") for c in cfg]))
    for b in("TODOS","LISTA_DARWINEX"): print(b); print(pd.DataFrame([x[1] for x in r if x[0]==b]).round(2).to_string(index=False))
    print([np.round(x[2],2) for x in r[:4]])
