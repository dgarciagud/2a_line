# E11: factores FRED-MD para el peso de bolsa y bonos (1985-2025, fuera de muestra) y placebo circular
from e2 import *
FF=pd.read_parquet("/home/user/tfm_2a/data/processed/factors_ff.parquet"); FF.index=FF.index.to_period("M")
y=pd.read_csv(S+"fred/GS10.csv",index_col=0,parse_dates=True).iloc[:,0].astype(float)/100; y.index=y.index.to_period("M"); d=(1-(1+y/2)**-20)/y; bo=y.shift(1)/12-d*(y-y.shift(1))+.5*d**2*(y-y.shift(1))**2-FF.RF
Q=pd.DataFrame({"bolsa":FF["Mkt-RF"],"bono":bo}).loc["1963-01":].dropna()
def run(shift):
    F=feats(shift); out=[]
    for yy,(tr_,te) in F.items():
        a=tr_.copy(); a.index=a.index+1; c=a.index.intersection(Q.index); c=c[c<f"{yy}-01"]; A=a.loc[c].values; B=Q.loc[c]; mu,sd=B.mean().values,B.std().values; A1=A-A.mean(0); be=np.linalg.solve(A1.T@A1+2*len(c)*np.eye(8),A1.T@(B.values-mu))
        km=KMeans(5,n_init=3,random_state=0).fit(A); mr=np.array([(B.values[km.labels_==k].sum(0)+36*mu)/((km.labels_==k).sum()+36) for k in range(5)])
        q=pd.concat([tr_.iloc[[-1]],te]); q.index=q.index+1; q=q[(q.index>=f"{yy}-01")&(q.index<f"{yy+1}-01")]
        for t in q.index:
            if t in Q.index: out.append((t,*np.clip((mu+(q.loc[t].values-A.mean(0))@be)/mu,0,2),*np.clip(mr[km.predict(q.loc[[t]].values)[0]]/mu,0,2)))
    W=pd.DataFrame(out,columns=["t","rb","ro","kb","ko"]).set_index("t"); z=Q.loc[W.index]; v=z.std()
    fin=z.bolsa/v.bolsa+z.bono/v.bono; r=W.rb*z.bolsa/v.bolsa+W.ro*z.bono/v.bono; k=W.kb*z.bolsa/v.bolsa+W.ko*z.bono/v.bono
    return pd.Series({"fijo":sh(fin),"RIDGE":sh(r),"REGIMEN":sh(k),"bolsa fija":sh(z.bolsa),"bolsa RIDGE":sh(W.rb*z.bolsa),"bolsa REGIMEN":sh(W.kb*z.bolsa),"RIDGE 2012+":sh(r["2012":]),"fijo 2012+":sh(fin["2012":]),"REGIMEN 2012+":sh(k["2012":])})
if __name__=="__main__":
    o=run(0); print(o.round(2).to_dict())
    with ProcessPoolExecutor(3) as ex: p=pd.DataFrame(list(ex.map(run,range(40,700,17))))
    print("p placebo",{c:round((1+(p[c]>=o[c]).sum())/(len(p)+1),2) for c in("RIDGE","REGIMEN","bolsa RIDGE","bolsa REGIMEN")})
