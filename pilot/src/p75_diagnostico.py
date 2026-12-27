"""p75b: diagnóstico descriptivo de la caída desde 2023-09 (cartera p73 M4Q). Usa explica.parquet y las posiciones guardadas en p74 (BASE)."""
import json, pickle, io, zipfile
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import rankdata, norm
R = Path(__file__).resolve().parents[1]; P = R / "data/processed"; pd.set_option("display.width", 220)
FAM = {"valor": ["BEME", "E2P", "S2P", "CF2P", "D2P"], "calidad": ["ROE", "OP", "CF", "PM", "PROF", "ROA", "CTO"], "momentum": ["r12_2", "Rel2High"], "inversión y devengos": ["Investment", "DPI2A", "NOA", "OA", "AC"], "deuda y caja anual": ["Lev", "C"], "riesgo bajo": ["Beta", "IdioVol", "Resid_Var"], "reversión": ["ST_REV"], "tamaño": ["LME"], "trimestrales": ["EarningsSurprise", "RevenueSurprise", "ChTax", "NumEarnIncrease", "roaq", "Cash"]}
N32 = [j for f in FAM.values() for j in f]; T = {"2004-2016": ("2004-01", "2016-12"), "2017-2020.06": ("2017-01", "2020-06"), "2020.07-2023.08": ("2020-07", "2023-08"), "2023.09-2026.11": ("2023-09", "2026-11")}; A0, A1 = "2020-07", "2023-09"
x = pd.read_parquet(P / "p75/explica.parquet"); x["g"] = x.groupby("mes").y.transform(lambda y: norm.ppf((rankdata(y) - .5) / len(y))); x["g"] /= x.groupby("mes").g.transform("std")
for f, js in FAM.items(): x["F_" + f] = x[["S_" + j for j in js]].sum(axis=1)
tab = lambda M, e=100: pd.DataFrame({k: M[a:b].mean() * e for k, (a, b) in T.items()} | {"t último": M[A1:].mean() / (M[A1:].std() / len(M[A1:]) ** .5), "t cambio": (M[A1:].mean() - M[A0:"2023-08"].mean()) / (M[A1:].var() / len(M[A1:]) + M[A0:"2023-08"].var() / len(M[A0:"2023-08"])) ** .5})  # noqa: E731
def por(c): return pd.DataFrame({k: (x[k] * x.g).groupby(x.mes).mean() for k in c})
F = ["F_" + f for f in FAM]; M = por(F + ["z"]); print("== 1. aportación al acierto (x100), suma exacta = z\n", tab(M).round(2).to_string())
u = pd.DataFrame({k: x.groupby("mes")[k].std() for k in F}); print("== peso de cada familia en la predicción (desviación)\n", pd.DataFrame({k: u[a:b].mean() for k, (a, b) in T.items()}).round(2).to_string())
S = tab(por(["S_" + j for j in N32])); print("== por señal, ordenadas por el último tramo\n", S.sort_values("2023.09-2026.11").round(2).to_string())
# 2. cartera real
A, PX, VOL, spy, sec, _ = pickle.load(open(P / "p70/precios.pkl", "rb")); sec = pd.Series(sec); W = A.ffill(); fin = pd.Series(np.arange(len(A)), A.index).groupby(A.index.to_period("M")).max(); pos = json.load(open(P / "p74_posiciones.json"))["BASE"]; D = []
for m, w in pos.items():
    pm = pd.Period(m, "M"); w = pd.Series(w); i, j = fin[pm - 1] + 1, min(fin[pm] + 1, len(A) - 1); r = (W.iloc[j] / W.iloc[i] - 1).fillna(0); q = x[x.mes == m]; mk = r.reindex(q.tk).mean(); D.append(pd.DataFrame({"mes": m, "tk": w.index, "w": w.values, "r": r[w.index].values, "mk": mk}))
D = pd.concat(D); D["pl"] = D.w * D.r; D["ex"] = D.w * (D.r - D.mk); br = D.groupby("mes").pl.sum(); s = pd.read_csv(R / "results/p73_etapa2_series.csv", header=[0, 1], index_col=0); s = s[s.index.isin(br.index)]["M4Q"].astype(float); print("reproduce bruto: dif. máx.", abs(br - s.bruto).max())
D["lado"] = np.where(D.w > 0, "compras", "cortos"); D["sector"] = D.tk.map(sec).fillna("Other"); D = D.merge(x[["mes", "tk", "z", "s", "beta", "X_LME", "X_IdioVol"] + F + ["S_" + j for j in N32]], on=["mes", "tk"], how="left"); print("operaciones sin explicación", D.z.isna().sum())
D["talla"] = np.where(D.X_LME > D.groupby("mes").X_LME.transform("median"), "grandes", "pequeñas"); D["signo"] = np.where(np.sign(D.w) == np.sign(D.z), "a favor", "contra"); an = lambda c, v="ex": pd.DataFrame({k: D[D.mes.between(a, b)].groupby(c)[v].sum() / D[D.mes.between(a, b)].mes.nunique() * 1200 for k, (a, b) in list(T.items())[2:]})  # noqa: E731
print("== 2. cartera real, % anual bruto frente a la media del universo\n", pd.concat([an("lado"), an("talla"), an("sector"), an("signo")]).round(2).to_string()); y = s.copy(); y["a"] = y.index.str[:4]; print(y.groupby("a")[["bruto", "coste", "neto"]].sum().mul(100).round(1).T.to_string())
# 3. concentración
for k, (a, b) in list(T.items())[2:]:
    q = D[D.mes.between(a, b)]; g = q.groupby("tk").ex.sum().sort_values() * 100; h = q.groupby("mes").ex.sum(); e = q.sort_values("ex").ex * 100; print(f"== 3. {k}: total {g.sum():.1f} | 10 peores acciones {g[:10].sum():.1f}, 10 mejores {g[-10:].sum():.1f} | 1 % peores operaciones {e[:len(e)//100].sum():.1f}, 1 % mejores {e[-(len(e)//100):].sum():.1f} | aciertos por operación {(q.ex>0).mean():.3f} | media ganadora/perdedora {-q.ex[q.ex>0].mean()/q.ex[q.ex<0].mean():.3f}"); print("  peores", g[:10].round(2).to_dict(), "\n  mejores", g[-8:].round(2).to_dict())
# 4. peores operaciones con control: mejores del mismo tramo; y mismas medidas antes
print("== 4. empuje medio de cada familia a favor de la posición tomada (signo de w x S), 100 peores / 100 mejores / todas"); o = {}
for k, (a, b) in list(T.items())[2:]:
    q = D[D.mes.between(a, b) & D.z.notna()].sort_values("ex"); G = q[F].mul(np.sign(q.w), axis=0); o |= {f"{k} peores": G[:100].mean(), f"{k} mejores": G[-100:].mean(), f"{k} todas": G.mean()}; print(k, "peores: % cortos", (q.w[:100] < 0).mean(), "vol", q.s[:100].mean().round(3), "| mejores: % cortos", (q.w[-100:] < 0).mean(), "vol", q.s[-100:].mean().round(3), "| todas", (q.w < 0).mean().round(2), q.s.mean().round(3))
print(pd.DataFrame(o).round(2).to_string())
# 5. azar
r = s.neto; g = np.random.default_rng(1); m1, m2 = r[:"2023-08"], r[A1:]; sh = lambda v: v.mean() / v.std() * 12 ** .5; print("== 5. Sharpe", round(sh(m1), 2), round(sh(m2), 2), "t del cambio de media", round((m2.mean() - m1.mean()) / (m1.var() / len(m1) + m2.var() / len(m2)) ** .5, 2))
for v in (0, .56, 1.07): z = g.normal(v / 12 ** .5, 1, (200000, 77)); f = lambda q: q.mean(1) / q.std(1) * 12 ** .5; a, b = f(z[:, :38]), f(z[:, 38:]); print(f"Sharpe real {v}: P(segunda mitad <= {sh(m2):.2f}) {(b <= sh(m2)).mean():.3f}; P(alguna mitad tan mala) {((a <= sh(m2)) | (b <= sh(m2))).mean():.3f}; P(diferencia entre mitades >= {sh(m1)-sh(m2):.2f}) {(abs(a - b) >= sh(m1) - sh(m2)).mean():.3f}")
i = M.z.rolling(36).mean() * 100; print("IC móvil 36 meses (x100), fin de año", i[[f"{y}-11" for y in range(2006, 2027)]].round(1).to_dict())
i38 = M.z.rolling(39).mean() * 100; print("ventanas de 39 meses hasta 2023-08 con IC <= el último:", (i38[:"2023-08"].dropna() <= i38.iloc[-1]).mean().round(3), "mín", i38[:"2023-08"].min().round(2), "último", i38.iloc[-1].round(2))
# 6. universo
s5 = x[x.mes >= A0].copy(); lis = pd.read_csv(R / "results/p65_universo_darwinex.csv").set_index("ticker")["antes_S&P500"].astype(str); s5["sp"] = s5.tk.map(lis).fillna("?"); print("== 6. acierto x100 por grupo\n", s5.assign(p=s5.z * s5.g * 100, tr=np.where(s5.mes < A1, "antes", "después"), t=np.where(s5.X_LME > 0, "grande", "pequeña"), v=np.where(s5.X_IdioVol > 0, "IdioVol+", "IdioVol-")).pipe(lambda d: pd.concat([d.pivot_table(index=c, columns="tr", values="p") for c in ("sp", "t", "v")])).round(2).to_string())
D.to_parquet(P / "p75/operaciones.parquet"); M.to_csv(R / "results/p75_familias_mensual.csv")
# 7. factores públicos
def ff(f):
    t = zipfile.ZipFile(R / "data/raw/ff_2026" / f); t = t.read(t.namelist()[0]).decode("latin1").splitlines(); i = next(k for k, l in enumerate(t) if l.startswith(",")); c = [k.strip() for k in t[i].split(",")[1:]]; z = [l.split(",") for l in t[i + 1:] if l[:6].strip().isdigit() and len(l.split(",")[0].strip()) == 6]; return pd.DataFrame([[float(v) for v in l[1:]] for l in z], [f"{l[0].strip()[:4]}-{l[0].strip()[4:]}" for l in z], c) / 100
X = ff("F-F_Research_Data_5_Factors_2x3_CSV.zip").join(ff("F-F_Momentum_Factor_CSV.zip")).drop(columns="RF"); X = X[~X.index.duplicated()]; print("== 7. factores hasta", X.index.max())
for k, (a, b) in list(T.items())[2:]:
    q = X[a:b].join(s.bruto, how="inner"); Z = np.column_stack([np.ones(len(q)), q[X.columns]]); be, *_ = np.linalg.lstsq(Z, q.bruto, rcond=None); e = q.bruto - Z @ be; se = (np.diag(np.linalg.inv(Z.T @ Z)) * (e @ e) / (len(q) - Z.shape[1])) ** .5; print(k, "meses", len(q), "alfa % anual", round(be[0] * 1200, 1), "t", round(be[0] / se[0], 1), "R2", round(1 - e.var() / q.bruto.var(), 2), {c: (round(v, 2), round(v / w, 1), round(v * q[c].mean() * 1200, 1)) for c, v, w in zip(X.columns, be[1:], se[1:])}, "(beta, t, % anual aportado)")
