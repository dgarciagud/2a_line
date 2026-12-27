# E10: retraso de ejecución / suerte del día de rebalanceo: misma señal ejecutada h días más tarde, y 4 tramos escalonados
from lib import *; import p46_velocidad as m
seg=m.ref.segmentos(); R={}
for br in OUT:
    for h in (0,2,5,10,15):
        LL=[]
        for L,(nom,x,A,PX,sector,_) in zip(OUT[br],seg):
            V=A.ffill().values; P=PX.ffill().values; I=[A.index.get_loc(q["d0"]) for q in L]+[A.index.get_loc(L[-1]["d1"])]; N=[]
            for k,q in enumerate(L):
                i,j=min(I[k]+h,len(V)-1),min(I[k+1]+h,len(V)-1)
                if j<=i: continue
                bps=np.clip(.02/P[i]*1e4+6,None,40); N.append(dict(q,r=np.nan_to_num(V[j]/V[i]-1),act=q["act"]&np.isfinite(A.values[i]),bps=np.where(np.isfinite(bps),bps,40)))
            LL.append(N)
        R[br,h]=pd.concat([lineal(L,lambda q:q["s"]) for L in LL])
    T=pd.concat({h:R[br,h].neto for h in(0,5,10,15)},axis=1).mean(axis=1)
    print(br,"neto por retraso en días:",{h:round(sh(R[br,h].neto),2) for h in(0,2,5,10,15)},"bruto:",{h:round(sh(R[br,h].bruto),2) for h in(0,2,5,10,15)},"| 4 tramos (meses alineados aprox.)",round(sh(T.dropna()),2))
