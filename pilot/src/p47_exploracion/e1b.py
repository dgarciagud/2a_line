import sys; sys.path.insert(0,"/home/user/tfm_2a/pilot/src")
import numpy as np, pandas as pd, p46_velocidad as m
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
cv,v3=m.cv,m.v3; m.carga_a(); S=m.SG["CPZ"]
def pesos(L):
    W=np.zeros(len(L[0]["r"])); out=[]
    for k,q in enumerate(L):
        a=q["act"]&np.isfinite(q["todo"]); t=cv.objetivo(q["todo"],q["sec"],q["b"],a,W); sel=t!=0
        op=sel&((abs(t-W)>.00125)|(k==0)); n=np.where(op,t,W); n[~sel]=0; n=v3.neutraliza(n,op,q["sec"],q["b"]); n/=max(abs(n).sum(),1)
        r=q["r"]; mk=r[a].mean(); A,C=n>0,n<0
        out.append(dict(mes=q["mes"],largo=(n[A]*(r[A]-mk)).sum(),corto=(n[C]*(r[C]-mk)).sum(),bruto=n@r)); W=n*(1+r)/(1+n@r)
    return pd.DataFrame(out).set_index("mes")
if __name__=="__main__":
    with ProcessPoolExecutor(3,mp_context=get_context("fork")) as ex: D=pd.concat(ex.map(pesos,S))
    B=pd.read_pickle("/tmp/claude-0/s/340544219467/scratchpad/patas.pkl"); D=pd.concat([D,B[D.columns]])
    sh=lambda x:x.mean()/x.std()*12**.5
    for a,b in((1967,1986),(1987,2000),(2001,2011),(1967,2011),(2012,2018),(2019,2026)):
        z=D[(D.index.year>=a)&(D.index.year<=b)]; print(a,b,"ret largo %.2f corto %.2f | Sharpe largo %.2f corto %.2f | t dif %.2f"%(z.largo.mean()*1200,z.corto.mean()*1200,sh(z.largo),sh(z.corto),(z.corto-z.largo).mean()/(z.corto-z.largo).std()*len(z)**.5))
