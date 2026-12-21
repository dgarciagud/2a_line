"""p31 · diagnóstico de primas de factores en grandes compañías de EE. UU. (preregistro results/p31_preregistro.json).

JKP: 153 factores, grupos mega y large, rentabilidades "alto menos bajo" de la web, firmadas con las direcciones v0
de JKP (comprobado con datos anteriores a 2012: 94 % de los de dirección +1 y 16 % de los de dirección -1 tienen media
positiva). Temas: cluster_labels v0 (13 temas de la web). OSAP: cartera LS (ya firmada) con filtro de tamaño y VW.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, RES = ROOT / "data" / "raw", ROOT / "results"
REC, ANT = ("2012-01", "2025-12"), ("1990-01", "2011-12")
V4 = ["BM", "EP", "PayoutYield", "RoE", "IdioVolAHT", "Mom12m", "High52", "EarningsSurprise", "RevenueSurprise",
      "AssetGrowth", "ChTax", "LRreversal", "MomSeason", "Coskewness", "ReturnSkew", "VolumeTrend", "Illiquidity"]


def nw_t(x, L=6):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n, u = len(x), x - x.mean()
    g = [u[k:] @ u[:n - k] / n for k in range(L + 1)]
    v = g[0] + 2 * sum((1 - k / (L + 1)) * g[k] for k in range(1, L + 1))
    return x.mean() / np.sqrt(v / n)


def stats_(s):
    s = s.dropna()
    return {"sharpe": float(s.mean() / s.std() * 12 ** .5), "t_NW6": float(nw_t(s.values)), "ret_anual": float(s.mean() * 12),
            "meses": int(len(s))}


def bloque(R, temas=None):
    """R: DataFrame mensual (índice periodo) x factores, rentabilidad firmada."""
    out = {}
    for nom, (a, b) in (("reciente_2012_2025", REC), ("anterior_1990_2011", ANT), ("2012_2018", ("2012-01", "2018-12")),
                        ("2019_2025", ("2019-01", "2025-12"))):
        X = R.loc[a:b].dropna(axis=1, thresh=int(.8 * len(R.loc[a:b])))
        st = pd.DataFrame({c: stats_(X[c]) for c in X}).T
        o = {"n_factores": int(len(st)), "pct_t_mayor_2": float((st.t_NW6 > 2).mean()),
             "pct_t_menor_menos2": float((st.t_NW6 < -2).mean()), "sharpe_medio": float(st.sharpe.mean()),
             "sharpe_mediano": float(st.sharpe.median()), "multifactor_todos": stats_(X.mean(axis=1))}
        if temas is not None:
            T = {t: X[[c for c in X if temas.get(c) == t]].mean(axis=1) for t in sorted(set(temas.values()))}
            T = pd.DataFrame({k: v for k, v in T.items() if v.notna().any()})
            o["multifactor_temas"] = stats_(T.mean(axis=1))
            o["temas"] = {t: stats_(T[t]) for t in T}
            o["temas_con_t_mayor_2"] = int(sum(v["t_NW6"] > 2 for v in o["temas"].values()))
        out[nom] = o
    # degradación por tema
    if temas is not None:
        rec, ant = R.loc[REC[0]:REC[1]], R.loc[ANT[0]:ANT[1]]
        out["degradacion_por_tema"] = {}
        for t in sorted(set(temas.values())):
            cs = [c for c in R if temas.get(c) == t]
            mr, ma = rec[cs].mean(axis=1).mean(), ant[cs].mean(axis=1).mean()
            out["degradacion_por_tema"][t] = float(mr / ma) if ma > 0 else None
    return out


def jkp():
    d = pd.read_csv(RAW / "jkp" / "v0_factor_directions.csv").set_index("characteristic").direction
    tema = pd.read_csv(RAW / "jkp" / "v0_cluster_labels.csv").set_index("characteristic").cluster.to_dict()
    G = {}
    for s in ("mega", "large"):
        cols = {}
        for f in sorted((RAW / "jkp").glob(f"usa_*_{s}.parquet")):
            x = pd.read_parquet(f)
            x["date"] = pd.to_datetime(x.date)
            n = x.name.iloc[0]
            cols[n] = d[n] * x.set_index(x.date.dt.to_period("M")).ret
        G[s] = pd.DataFrame(cols)
    G["mega_large_media"] = (G["mega"] + G["large"]) / 2
    return G, tema


def osap():
    doc = pd.read_csv(RAW / "osap" / "SignalDoc.csv")
    pred = set(doc[doc["Cat.Signal"] == "Predictor"].Acronym)
    G = {}
    for k, f in (("liq_ME_gt_NYSE20", "PredictorAltPorts_LiqScreen_ME_gt_NYSE20pct.parquet"), ("VW_deciles", "PredictorAltPorts_DecilesVW.parquet")):
        x = pd.read_parquet(RAW / "osap" / f)
        x = x[(x.port == "LS") & x.signalname.isin(pred)]
        x["m"] = pd.to_datetime(x.date).dt.to_period("M")
        G[k] = x.pivot_table(index="m", columns="signalname", values="ret") / 100
    return G, doc


def main():
    R = {}
    GJ, tema = jkp()
    R["JKP"] = {s: bloque(X, tema) for s, X in GJ.items()}
    GO, doc = osap()
    R["OSAP"] = {s: bloque(X) for s, X in GO.items()}
    R["v4_en_OSAP"] = {}
    for s, X in GO.items():
        c = [v for v in V4 if v in X]
        rec = X.loc[REC[0]:REC[1], c]
        st = pd.DataFrame({k: stats_(rec[k]) for k in c}).T
        R["v4_en_OSAP"][s] = {"factores": len(c), "sharpe_medio": float(st.sharpe.mean()), "n_t_mayor_2": int((st.t_NW6 > 2).sum()),
                              "multifactor_v4_igual_peso": stats_(rec.mean(axis=1)),
                              "por_factor": st.sharpe.round(3).to_dict()}
    # regla del preregistro
    jm = R["JKP"]["mega_large_media"]["reciente_2012_2025"]
    om = R["OSAP"]["liq_ME_gt_NYSE20"]["reciente_2012_2025"]
    mega, large = R["JKP"]["mega"]["reciente_2012_2025"], R["JKP"]["large"]["reciente_2012_2025"]
    mercado = jm["pct_t_mayor_2"] <= .10 and jm["multifactor_temas"]["sharpe"] < .3 and om["pct_t_mayor_2"] <= .10
    prima = (max(mega["multifactor_temas"]["sharpe"], large["multifactor_temas"]["sharpe"]) >= .5
             and max(mega["temas_con_t_mayor_2"], large["temas_con_t_mayor_2"]) >= 3)
    R["diagnostico"] = "MERCADO" if mercado else ("PRIMA_APROVECHABLE" if prima else "INTERMEDIO")
    (RES / "p31_resultado.json").write_text(json.dumps(R, indent=1, ensure_ascii=False, default=float))
    # resumen en pantalla
    for s in ("mega", "large", "mega_large_media"):
        for p in ("anterior_1990_2011", "reciente_2012_2025", "2012_2018", "2019_2025"):
            b = R["JKP"][s][p]
            print(f"JKP {s:17s} {p:20s} n={b['n_factores']:3d} t>2 {b['pct_t_mayor_2']:.2f} t<-2 {b['pct_t_menor_menos2']:.2f} "
                  f"SR medio {b['sharpe_medio']:.2f} | multifactor temas SR {b['multifactor_temas']['sharpe']:.2f} "
                  f"t {b['multifactor_temas']['t_NW6']:.2f} | temas t>2 {b['temas_con_t_mayor_2']}")
    for s in GO:
        for p in ("anterior_1990_2011", "reciente_2012_2025"):
            b = R["OSAP"][s][p]
            print(f"OSAP {s:17s} {p:20s} n={b['n_factores']:3d} t>2 {b['pct_t_mayor_2']:.2f} SR medio {b['sharpe_medio']:.2f} "
                  f"multifactor SR {b['multifactor_todos']['sharpe']:.2f}")
    print("temas JKP mega/large reciente:")
    for t in R["JKP"]["mega"]["reciente_2012_2025"]["temas"]:
        a, b = R["JKP"]["mega"]["reciente_2012_2025"]["temas"][t], R["JKP"]["large"]["reciente_2012_2025"]["temas"][t]
        print(f"  {t:22s} mega SR {a['sharpe']:.2f} (t {a['t_NW6']:.2f}) | large SR {b['sharpe']:.2f} (t {b['t_NW6']:.2f}) | "
              f"degradación {R['JKP']['mega_large_media']['degradacion_por_tema'][t]}")
    print("v4 en OSAP:", json.dumps({k: {kk: vv for kk, vv in v.items() if kk != 'por_factor'} for k, v in R["v4_en_OSAP"].items()}, default=float))
    print("DIAGNÓSTICO:", R["diagnostico"])


if __name__ == "__main__":
    main()
