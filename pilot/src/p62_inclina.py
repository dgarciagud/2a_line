"""p62: inclinación a los 13 temas de los largos declarados en 13F (frente al peso por tamaño, mismo sector), en nuestro panel."""
import warnings
import numpy as np
import pandas as pd
import p60_atribucion as B
from p62_13f import D, G
warnings.filterwarnings("ignore")
c = pd.read_parquet(B.D / "cusip.parquet").sort_values("ym").drop_duplicates("cusip", keep="last").set_index("cusip").ticker
m = B.mapa()
T = pd.read_parquet(B.D / "temas.parquet")
T["mes"] = T.date.dt.to_period("M")
print("último mes de temas", T.mes.max())
o = []
for n, k in G.items():
    for f in sorted(D.glob(f"{k}_*.parquet")):
        mes = pd.Period(f.stem.split("_")[1][:7])
        t = T[(T.mes == mes) & T.mktcap.notna()].sort_values("mktcap", ascending=False).drop_duplicates("cik").set_index("cik")
        if len(t) == 0:
            continue
        d = pd.read_parquet(f)
        d = d[d.opcion.isna()]
        tk = d.cusip.str.upper().map(c)
        cik = tk.map(m).fillna(tk.str.replace("[-./]", "", regex=True).map(m))
        w = d.groupby(cik).valor.sum()
        den = cik.isin(t.index)
        w = w.reindex(t.index).fillna(0)
        w, b = w / w.sum(), t.mktcap / t.mktcap.sum()
        a = w - b
        S = pd.get_dummies(t.sector.fillna("Other")).astype(float).values
        ort = lambda y: y - S @ np.linalg.lstsq(S, y, rcond=None)[0]
        i = ort(a.values)
        o.append(dict(gestora=n, mes=mes, dentro=d.valor[den].sum() / d.valor.sum(), activo=a.abs().sum() / 2, **{x: i @ ort(t[x].fillna(0).values) / np.abs(i).sum() for x in B.TEM}))
O = pd.DataFrame(o)
print(O.groupby("gestora", sort=False).size().to_dict())
print(O.drop(columns="mes").groupby("gestora", sort=False).mean().round(2).T.to_string())
O.to_csv(B.R / "results/p62_13f_inclinacion.csv", index=False)
