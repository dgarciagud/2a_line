"""p66: ¿índice o liquidez? Solo empresas de las 1.500 mayores de VTI en marzo de 2020 que siguen cotizando. Sin rentabilidades."""
import json, re
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
R = Path(__file__).resolve().parents[1]
F = pd.read_parquet(R / "data/processed/p66_indices.parquet"); v = pd.read_parquet(R / "data/processed/p66_volumen.parquet")
n = lambda s: re.sub(r"\b(INC|CORP|PLC|LTD|CO|COS|THE|CLASS [A-Z]|N V|NV|SA|LLC|GROUP|HOLDINGS?|COMPANY|CORPORATION|LIMITED)\b|[^A-Z0-9]", "", re.sub(r"[/.,&-]", " ", str(s).upper()))
for e in ("IVV", "IJH", "IJR", "IWB"):
    g = F[(F.etf == e) & (F.fecha == "2020-03-31")]
    v[e] = v["isin"].isin(set(g["isin"].dropna())) | v.act.isin(set(g.tk.dropna())) | v.nombre.map(n).isin(set(g.nombre.map(n)))
m = pd.DataFrame(json.loads((R / "data/raw/edgar/company_tickers.json").read_text()).values()).drop_duplicates("ticker").set_index("ticker").cik_str
def sic(t):
    f = R / f"data/raw/edgar/submissions/CIK{int(m.get({'BRKB': 'BRK-B'}.get(t, t), 0)):010d}.json"
    return json.loads(f.read_text()).get("sic") if f.exists() else None
x = v[v.viva].copy(); x["sic"] = x.act.map(sic); x["reit"] = x.sic.eq("6798"); x["en"] = x.dz.notna()
x["grupo"] = np.select([x.IVV, x.IJH, x.IJR, x.IWB], ["S&P 500", "S&P 400", "S&P 600", "solo Russell 1000"], "ninguno")
print("miembros", x[["IVV", "IJH", "IJR", "IWB"]].sum().to_dict(), "| REIT con ficha", x.reit.sum(), "en lista", (x.reit & x.en).sum(), x[x.reit & x.en].act.tolist())
z = x[~x.reit].dropna(subset=["v19", "v20"]).copy()
b = pd.cut(z.v19, [0, 20, 30, 50, 100, 1e6], labels=["<20", "20-30", "30-50", "50-100", ">100"])
print("n =", len(z)); print(z.groupby("grupo").en.agg(["size", "mean"]).round(2).to_string())
print(z.groupby(b, observed=True).en.agg(["size", "mean"]).round(2).to_string())
print(z.groupby([b, "grupo"], observed=True).en.agg(["size", "mean"]).round(2).unstack().to_string())
print("bolsas/precio <5 en 2S19:", (z.p19 < 5).sum(), z[z.p19 < 5].en.mean())
# misma historia para todas: fecha del corte
PX = R / "data/raw/prices_hf"; V = {}
for t in z.act:
    f = PX / f"{ {'BRKB': 'BRK-B'}.get(t, t)}.csv"
    d = pd.read_csv(f); d.columns = [c.lower() for c in d.columns]
    d.index = pd.to_datetime(d.timestamp, unit="s")
    V[t] = (d.close * d.volume)["2016":"2023"].resample("QS").median() / 1e6
V = pd.DataFrame(V).T; c = V.loc[:, "2017":"2023"].dropna(); en = z.set_index("act").en
c = c[~c.index.duplicated()]; en = en[~en.index.duplicated()]
print("AUC por trimestre (", len(c), "):", {str(k)[:7]: round(roc_auc_score(en[c.index], c[k]), 3) for k in c})
mejor = lambda col: max(((en[c.index] == (c[col] > u)).mean(), u) for u in range(5, 120))
print("mejor corte M$ y acierto:", {str(k)[:7]: (mejor(k)[1], round(mejor(k)[0], 3)) for k in c})
lv, D = np.log(z[["v19"]]), z[["IVV", "IJH", "IJR", "IWB"]].astype(float); ca = np.log(z[["valor"]])
for nom, X in (("volumen", lv), ("tamaño", ca), ("índices", D), ("volumen+índices", pd.concat([lv, D], axis=1)), ("volumen+tamaño", pd.concat([lv, ca], axis=1))):
    p = cross_val_predict(LogisticRegression(C=10, max_iter=2000), X.values, z.en, cv=10, method="predict_proba")[:, 1]
    print(nom, "AUC", round(roc_auc_score(z.en, p), 3), "acierto", round(((p > .5) == z.en).mean(), 3))
f = z[~z.en & (z.v19 > 75)]; print("líquidas (no REIT) fuera:", len(f), f.sort_values("v19", ascending=False).act.tolist())
