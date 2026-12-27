"""p72 · Validación de datos, sin rentabilidades: horas, retraso frente al comunicado, parecido con OSAP y con p32/p70."""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd, pyarrow.parquet as pq
import p32_referencia_v2 as ref
from p72_cuentas import O, R, RES, BAL
X = pd.read_parquet(O / "informes.parquet"); an = pd.read_parquet(O / "anuncios.parquet"); S = RES + BAL
print("saleq_su", X[X.presentado >= "2012"].saleq_su.notna().groupby(X.presentado.dt.year).mean().round(2).to_dict())
Y = X[X.presentado >= "2012"].sort_values("hora"); an = an.sort_values("hora")
print("hora informes", (Y.hora.dt.hour).value_counts(normalize=True).sort_index().round(2).to_dict()); print("hora comunicados", an.hora.dt.hour.value_counts(normalize=True).sort_index().round(2).to_dict())
j = pd.merge_asof(Y, an.rename(columns={"hora": "com"}), left_on="hora", right_on="com", by="cik", tolerance=pd.Timedelta(days=75), direction="backward"); d = (j.hora - j.com).dt.total_seconds() / 86400
print("con comunicado previo", round(d.notna().mean(), 3)); 
for k, g in d.groupby(j.form.str[:4]): print(k, {f"<= {n} d": round((g.dropna() <= n).mean(), 2) for n in (.5, 1, 2, 5, 10, 20)}, "mediana", round(g.median(), 1))
print("presentado - fin de trimestre (días)", (Y.presentado - Y.fin).dt.days.groupby(Y.form.str[:4]).describe()[["25%", "50%", "75%", "max"]].round(0).to_string())
D = "data/raw/osap_firma/"; 
for f in ("senales", "senales_resto"):
    print(f, pq.ParquetFile(R / D / f"{f}.parquet").schema.names[:80])
print(Y[S].corr("spearman").round(2).to_string())
z = Y.sort_values(["cik", "fin"]); print("persistencia de un informe al siguiente", {s: round(z[s].rank().corr(z.groupby("cik")[s].shift(1).rank()), 2) for s in S})
print("== parecido con OSAP (misma empresa; mejor desfase de publicación) y con las características que ya usa p32")
en = pd.read_csv(R / "data/processed/p70/enlace_cpz.csv"); en.columns = ["ticker", "fid"]; en = en.merge(pd.read_parquet(O.parent / "p56/enlace.parquet")[["fid", "permno"]], on="fid"); pan = pd.read_parquet(O.parent / "p70/panel.parquet")
s = pd.read_parquet(R / D / "senales.parquet", columns=["permno", "yyyymm", "EarningsSurprise", "RevenueSurprise", "NOA"]); s = s[s.yyyymm >= 201401].merge(en[["ticker", "permno"]], on="permno").merge(pan.drop_duplicates("ticker", keep="last")[["ticker", "cik"]], on="ticker")
s["m"] = pd.PeriodIndex(s.yyyymm.astype(int).astype(str), freq="M"); print("OSAP", s.yyyymm.min(), s.yyyymm.max(), s.permno.nunique())
for a, b in (("niq_su", "EarningsSurprise"), ("saleq_su", "RevenueSurprise")):
    print(a, b, {l: round(s[["cik", "m", b]].merge(Y.assign(m=Y.fin.dt.to_period("M") + l)[["cik", "m", a]], on=["cik", "m"])[[a, b]].corr("spearman").iloc[0, 1], 2) for l in (2, 3, 4, 5, 6)})
q = pd.concat([x[1] for x in ref.segmentos()]).dropna(subset=["cik"]); q["cik"] = q.cik.astype(int); print([c for c in q.columns])
q = pd.merge_asof(q.sort_values("date"), Y[["cik", "hora"] + S].rename(columns={k: "n_" + k for k in S}), left_on="date", right_on="hora", by="cik", tolerance=pd.Timedelta(days=130))
num = [c for c in q.columns if q[c].dtype.kind == "f" and not c.startswith("n_")]
C = q[["n_" + k for k in S] + num].corr("spearman").loc[["n_" + k for k in S], num]
for k in C.index: print(k, C.loc[k].abs().nlargest(4).index.map(lambda c: f"{c} {C.loc[k, c]:.2f}").tolist())
