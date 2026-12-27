"""p60: ¿qué señales de p40 y qué características sueltas acompañan a los pesos del fondo no explicados por los 13 temas? Solo pesos, sin rentabilidades."""
import numpy as np
import pandas as pd
import p60_atribucion as B
D, TEM = B.D, B.TEM
S, E, Rr, C, W, sin = B.analiza("VMNFX")
sig = pd.concat([pd.read_parquet(D.parent / f"p40/senales_{t}.parquet") for t in ("tramo2_AlgoSeek", "tramo3_Yahoo")])
cols = [c for c in sig if c not in ("ticker", "date", "cik", "sector", "tramo", "mktcap", "lista") and pd.api.types.is_numeric_dtype(sig[c])]
print(len(cols), "señales p40", sig.shape)
res, r2a, r2b, r2c = [], [], [], []
sig["mes"] = pd.to_datetime(sig.date).dt.to_period("M")
def orto(y, X):
    return y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
for c, t, X, g in W:
    s = sig[sig.mes == t.date.iloc[0].to_period("M")].drop_duplicates("ticker").set_index("ticker").reindex(t.ticker)
    sec = pd.get_dummies(t.sector.fillna("Other")).astype(float).values
    Z = np.column_stack([sec, t[TEM].fillna(0).values])
    y = orto(t.w.values, Z)
    P = s[cols].rank(pct=True).sub(.5).fillna(0).values
    res.append(pd.Series({k: np.corrcoef(orto(P[:, i], Z), y)[0, 1] if P[:, i].std() > 0 else np.nan for i, k in enumerate(cols)}))
    K = [k for k in t if k.startswith("c_")]
    Q = t[K].rank(pct=True).sub(.5).fillna(0).values
    y0 = orto(t.w.values, sec)
    n = len(y0)
    for L, M in ((r2a, np.column_stack([sec, t[TEM].fillna(0).values])), (r2b, np.column_stack([sec, Q])), (r2c, np.column_stack([sec, Q, P]))):
        M = M - 0
        k = np.linalg.matrix_rank(M) - sec.shape[1]
        e = orto(t.w.values, M)
        L.append(1 - (e @ e) / (y0 @ y0) * (n - sec.shape[1]) / (n - sec.shape[1] - k))
T = pd.DataFrame(res)
o = pd.DataFrame({"corr": T.mean(), "t": T.mean() / T.std() * T.notna().sum() ** .5, "%>0": (T > 0).mean() * 100}).dropna()
o = o.reindex(o["corr"].abs().sort_values(ascending=False).index)
print(o.head(14).round(3).to_string())
print("R2 ajustado del reparto dentro de sector: 13 temas", round(np.mean(r2a), 3), "| 42 características", round(np.mean(r2b), 3), "| 42 + p40", round(np.mean(r2c), 3))
# persistencia del peso no explicado: ¿opinión estable o señal rápida?
w = {c: (g.groupby("cusip").w.sum()) for c, t, X, g in W}
k = list(w)
print("sigue con el mismo signo tras 1 / 2 / 4 trimestres:", [round(np.mean([(np.sign(w[k[i]]) == np.sign(w[k[i + h]].reindex(w[k[i]].index))).mean() for i in range(len(k) - h)]), 2) for h in (1, 2, 4)])
