"""p75a: explicación exacta (TreeSHAP de LightGBM) de cada predicción del modelo p73 M4Q, por acción y mes, 2004-2026. Descriptivo: mismo modelo, ninguna cartera nueva.
La predicción final z = residuo de la salida del modelo (neutral a mercado y beta) / desviación; como el residuo es lineal, z = suma exacta de las aportaciones S_j de las 32 señales.
Salida: data/processed/p75/explica.parquet (mes, tk, col, s, r, y, z, S_*, X_*)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import p73_completa as c
import numpy as np, pandas as pd, lightgbm as lgb
n, p = c.n, c.p; N32 = list(n.C26) + c.Q; O = c.R / "data/processed/p75"

def uno(y):
    L = n.D["L"]; ent = lambda q: np.hstack([q["O"]["800"]["F"], q["Q"][0][q["O"]["800"]["ix"]]])
    tr = [q for q in L if q["fecha"].year < y]; ys = [q["O"]["800"]["y"] for q in tr]; w = np.concatenate([np.full(len(o), 1000 / len(o), "float32") for o in ys])
    f = lgb.train({**n.LGB, "num_threads": 1}, lgb.Dataset(np.vstack([ent(q) for q in tr]), np.concatenate(ys).astype("float32"), weight=w), n.ARBOLES); out = []
    for q in L:
        if q["fecha"].year == y:
            o = q["O"]["800"]; X = ent(q); C = f.predict(X, pred_contrib=True); z = f.predict(X); assert abs(C.sum(1) - z).max() < 1e-7
            G = o["G"] / o["s"][:, None]; R = c.resid(G, C[:, :-1] - C[:, :-1].mean(0)); z = c.resid(G, z - z.mean()); sd = z.std(); assert abs(R.sum(1) - z).max() < 1e-7
            d = pd.DataFrame(np.hstack([R / sd, X]).astype("float32"), columns=["S_" + k for k in N32] + ["X_" + k for k in N32]); d.insert(0, "z", z / sd); d.insert(0, "y", o["y"]); d.insert(0, "s", o["s"])
            d.insert(0, "r", q["r"][o["ix"]]); d.insert(0, "beta", q["b"][o["ix"]]); d.insert(0, "col", q["col"][o["ix"]]); d.insert(0, "tk", np.asarray(q["tk"])[o["ix"]] if "tk" in q else ""); d.insert(0, "mes", str(q["mes"])); out.append(d)
    return pd.concat(out)

if __name__ == "__main__":
    O.mkdir(exist_ok=True); c.carga2(); p.monta()
    with c.CTX.Pool(4) as po: x = pd.concat(po.imap(uno, range(2026, 2003, -1)), ignore_index=True)
    x.sort_values(["mes", "col"]).to_parquet(O / "explica.parquet"); print(x.shape, x.mes.min(), x.mes.max())
    g = x[x.mes >= "2020-07"].groupby("mes").apply(lambda q: p.ic(q.z.values, q.y.values)); v = pd.read_csv(c.RES / "p73_etapa2_series.csv", header=[0, 1], index_col=0)[("M4Q", "ic")].reindex(g.index).astype(float); print("reproduce el IC de p73: dif. máx.", abs(g - v).max())
