# E3: modelos entrenados en CPZ (500 mayores, 1967-2011) y aplicados a 2012-2026 con las características equivalentes
from lib import *; import p46_velocidad as m, lightgbm as lgb
MAPA={"BEME":"be_me","E2P":"ni_me","S2P":"sale_me","CF2P":"ocf_me","D2P":"eqpo_me","ROE":"ni_be","OP":"ope_be","CF":"ocf_at","PM":"ebit_sale","PROF":"gp_at","ROA":"op_at","CTO":"at_turnover","r12_2":"ret_12_1","Rel2High":"prc_highprc_252d","Investment":"at_gr1","DPI2A":"capx_gr","NOA":"noa_at","OA":"oaccruals_at","AC":"cowc_gr1a","Lev":"at_be","C":"cash_at","Beta":"beta_252d","IdioVol":"rvol_21d","Resid_Var":"ivol_252d","ST_REV":"ret_1_0","LME":"market_equity"}
cs=list(MAPA); p=pd.read_parquet(m.PANEL,columns=["permno","date","ret"]+cs,filters=[("date","<",pd.Timestamp("2012-01-01"))])
p=p[p.groupby("date").LME.rank(method="first",ascending=False)<=500].reset_index(drop=True)
X=pd.DataFrame({c:p.groupby("date")[c].transform(m.p32.rank_gauss) for c in cs}).fillna(0).values.astype("float32"); d=p.date.values
# objetivo: rentabilidad residual a beta (rango), en rango gaussiano por mes
y=np.zeros(len(p)); 
for _,ix in p.groupby("date").indices.items():
    A=np.column_stack([np.ones(len(ix)),X[ix][:,cs.index("Beta")]]); r=p.ret.values[ix]; e=r-A@np.linalg.lstsq(A,r,rcond=None)[0]; y[ix]=m.p32.rank_gauss(pd.Series(e)).values
yr=p.date.dt.year.values; sg=np.array([SG[MAPA[c]] for c in cs]); jx=[CH.index(MAPA[c]) for c in cs]
P=dict(objective="regression",learning_rate=.03,num_leaves=8,max_depth=3,min_child_samples=2000,subsample=.5,subsample_freq=1,colsample_bytree=.5,reg_lambda=10,verbose=-1,n_jobs=4,seed=1)
M={}
for y0 in (1967,1990):
    k=yr>=y0; w=np.ones(k.sum())
    A=X[k]; b=np.linalg.solve(A.T@A+.02*len(A)*np.eye(A.shape[1]),A.T@y[k]); M[f"RIDGE_{y0}"]=lambda Z,b=b:Z@b; print(y0,"coef",{c:round(1000*v) for c,v in zip(cs,b)})
    g=lgb.train(P,lgb.Dataset(A,y[k]),300); M[f"LGBM_{y0}"]=lambda Z,g=g:g.predict(Z)
    mono=lgb.train({**P,"monotone_constraints":[0 if c in("LME","Beta") else int(s) for c,s in zip(cs,sg)]},lgb.Dataset(A,y[k]),300); M[f"MONO_{y0}"]=lambda Z,g=mono:g.predict(Z)
S_={}
for br in OUT:
    for L in OUT[br]:
        for q in L:
            a=q["act"]; z=np.nan_to_num(q["Z"][a][:,jx]); q["Z"]=None
            # q["Z"] ya va con signo del dato (sin orientar), igual que CPZ
            q["mod"]={}
            for n,f in M.items():
                s=np.full(len(a),np.nan); v=f(z); v=v-pd.Series(v).groupby(q["sec"][a]).transform("mean").values; s[a]=(v-v.mean())/v.std(); q["mod"][n]=s
            e=np.nanmean(np.array([q["mod"][n] for n in M]),axis=0); q["mod"]["MEDIA_MODELOS"]=e/np.nanstd(e); e=e/np.nanstd(e)+np.nan_to_num(q["s"]); q["mod"]["MODELOS+P32"]=np.where(a,e/np.nanstd(e[a]),np.nan)
    pickle.dump({b:[[ {k:v for k,v in q.items() if k!="Z"} for q in L] for L in OUT[b]] for b in [br]},open(S+f"mod_{br}.pkl","wb"))
def ic(q,s):
    a=q["act"]; A=np.column_stack([pd.get_dummies(q["sec"][a]).values.astype(float),q["b"][a]]); r=q["r"][a]; e=r-A@np.linalg.lstsq(A,r,rcond=None)[0]; return pd.Series(np.nan_to_num(s[a])).corr(pd.Series(e),method="spearman")
print("IC neutral 2012-2026 y L3 lineal (R3)")
rows=[]
for n in ["P32"]+list(OUT["TODOS"][0][0]["mod"]):
    f=(lambda q:q["s"]) if n=="P32" else (lambda q:q["mod"][n]); I=np.array([ic(q,f(q)) for L in OUT["TODOS"] for q in L]); h=todo(lineal,score=f); l=todo(lineal,"LISTA_DARWINEX",score=f)
    rows.append(dict(fila(h,n),IC=I.mean()*1000,t=I.mean()/I.std()*len(I)**.5,neto_LISTA=sh(l.neto)))
print(pd.DataFrame(rows).round(2).to_string(index=False))
