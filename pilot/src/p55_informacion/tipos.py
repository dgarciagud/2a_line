"""Descriptivo: Sharpe bruto por tipo de información (OSAP). Media a igual riesgo de TODAS las señales de cada tipo, sin elegir ninguna por su resultado.
Riesgo: volatilidad de los 60 meses anteriores. Se separa lo ya publicado en cada mes."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
RAW = Path(__file__).resolve().parents[2] / "data/raw/osap"
doc = pd.read_csv(RAW / "SignalDoc.csv")
if __name__ == "__main__":
    print(doc.columns.tolist())
    doc = doc[doc["Cat.Signal"] == "Predictor"]
    print(doc["Cat.Data"].value_counts().to_dict())
    pub = doc.set_index("Acronym").Year
    for f in ("PredictorAltPorts_DecilesVW", "PredictorAltPorts_LiqScreen_ME_gt_NYSE20pct"):
        d = pd.read_parquet(RAW / f"{f}.parquet")
        if f.endswith("VW"):
            print(d.columns.tolist(), d.port.unique()[:12], d.date.min(), d.date.max())
        r = d[d.port == "LS"].assign(m=lambda x: pd.PeriodIndex(x.date, freq="M")).pivot_table(index="m", columns="signalname", values="ret") / 100
        z = r / r.rolling(60, min_periods=36).std().shift(1)
        T, P = {}, {}
        g = doc.set_index("Acronym")["Cat.Data"]
        for k in g.unique():
            c = [s for s in g.index[g == k] if s in z]
            post = z[c].where(np.array([[m.year > pub[s] for s in c] for m in z.index]))
            for nom, D in ((k, z[c]), (k + " (ya publicadas)", post)):
                x = D.mean(axis=1).where(D.notna().sum(axis=1) >= 3)
                P[nom] = x
                sh = lambda a, b: round(float(x[a:b].mean() / x[a:b].std() * 12 ** .5), 2) if x[a:b].notna().sum() > 40 else np.nan  # noqa: E731
                T[nom] = {"n": len(c), "último": str(D.dropna(how="all").index.max()), **{f"{a}-{b}": sh(a, b) for a, b in (("1990", "2003"), ("2004", "2016"), ("2012", "2024"), ("2017", "2024"))}}
        print("\n", f); print(pd.DataFrame(T).T.to_string())
        C = pd.DataFrame(P)["2012":"2024"]
        a = [k for k in C if "publicadas" not in k]
        print(C[a].corr().round(2).to_string())
