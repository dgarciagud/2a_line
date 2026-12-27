# E8: compras de directivos (Form 4) como tema nuevo; y cartera por temas a igual riesgo
from lib import *; import p46_velocidad as m
D=pd.concat([pd.read_parquet(f) for f in sorted(glob.glob("/home/user/tfm_2a/pilot/data/processed/p47/*.parquet"))],ignore_index=True)
D["f"]=pd.to_datetime(D.FILING_DATE,format="%d-%b-%Y",errors="coerce"); D["cik"]=pd.to_numeric(D.ISSUERCIK,errors="coerce"); D=D.dropna(subset=["f","cik"]); D=D[D.DOCUMENT_TYPE.isin(["4","4/A"])]
D["od"]=D.RPTOWNER_RELATIONSHIP.str.contains("Officer|Director",na=False); D=D[D.od]
U=D.groupby(["cik","f","RPTOWNERCIK","TRANS_CODE"],as_index=False).size(); print("operaciones",len(D),"filas",len(U),U.f.min(),U.f.max())
seg=m.ref.segmentos(); 
def anade(br):
    for L,(nom,x,A,PX,sector,_) in zip(OUT[br],seg):
        ck=x.dropna(subset=["cik"]).drop_duplicates(["ticker","date"]).assign(mes=lambda d:pd.PeriodIndex(d.date,freq="M")+1); g=dict(list(ck.groupby("mes"))); tk=A.columns
        for q in L:
            d=q["d0"]; w=U[(U.f<d)&(U.f>=d-pd.Timedelta(days=183))]; n=w.drop_duplicates(["cik","RPTOWNERCIK","TRANS_CODE"]).groupby(["cik","TRANS_CODE"]).size().unstack(fill_value=0)
            z=g[q["mes"]].set_index("ticker").cik.reindex(tk).astype(float); P=z.map(n.get("P",pd.Series(dtype=float))).fillna(0).values; Se=z.map(n.get("S",pd.Series(dtype=float))).fillna(0).values
            a=q["act"]; 
            def est(v):
                v=np.where(a,v,np.nan); s=pd.Series(v)-pd.Series(v).groupby(q["sec"]).transform("mean"); return ((s-s.mean())/s.std()).values
            q["buy"]=est(np.log1p(P)); q["npr"]=est((P-Se)/(P+Se+1)); q["cob"]=np.mean(P[a]>0)
            T=q["T"]; k=np.isfinite(T).sum(1)
            q["s14"]=est((np.nansum(T,1)+q["npr"])/(k+1)); q["s14b"]=est((np.nansum(T,1)+q["buy"])/(k+1))
def ic(q,s):
    a=q["act"]; X=np.column_stack([pd.get_dummies(q["sec"][a]).values.astype(float),q["b"][a]]); r=q["r"][a]; e=r-X@np.linalg.lstsq(X,r,rcond=None)[0]; return pd.Series(np.nan_to_num(s[a])).corr(pd.Series(e),method="spearman")
FIN=pd.Period('2026-04','M')
for b in OUT: OUT[b]=[[q for q in L if q['mes']<=FIN] for L in OUT[b]]
rows=[]; ser={}   # los datos de la SEC acaban el 31-03-2026
for br in OUT:
    anade(br)
    if br=="TODOS": print("meses-acción con alguna compra",round(np.mean([q["cob"] for L in OUT[br] for q in L]),3))
    for n in("s","buy","npr","s14","s14b"):
        I=np.array([ic(q,q[n]) for L in OUT[br] for q in L]); h=todo(lineal,br,score=lambda q:q[n]); ser[br,n]=h; rows.append(dict(br=br,**fila(h,n),IC=I.mean()*1000,t=I.mean()/I.std()*len(I)**.5))
    # temas a igual riesgo: una cartera por tema, pesos 1/vol pasada (24 m)
    H={t:todo(lineal,br,score=lambda q,j=j:np.where(q["act"],np.nan_to_num(q["T"][:,j]),np.nan)) for j,t in enumerate(TE)}
    N=pd.DataFrame({t:h.neto for t,h in H.items()}); G=pd.DataFrame({t:h.bruto for t,h in H.items()}); v=G.expanding(24).std().shift(1).bfill(); w=1/v; w=w.div(w.sum(axis=1),axis=0)
    rows.append(dict(br=br,**fila(pd.DataFrame(dict(bruto=(w*G).sum(axis=1),neto=(w*N).sum(axis=1),rot=0.)),"temas igual riesgo (coste sin compensar)")))
    if br=="TODOS": print("Sharpe bruto por tema",{t:(round(sh(G[t]),2),round(sh(G[t][G.index.year<=2018]),2),round(sh(G[t][G.index.year>2018]),2)) for t in TE}); G.to_pickle(S+"temasG.pkl")
print(pd.DataFrame(rows).round(2).to_string(index=False)); pickle.dump(ser,open(S+"ins_ser.pkl","wb"))
d=ser["TODOS","s14"].neto-ser["TODOS","s"].neto; print("npr solo vs R3 corr",round(ser["TODOS","npr"].neto.corr(ser["TODOS","s"].neto),2))
