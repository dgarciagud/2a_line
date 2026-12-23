"""Piloto · paso 42: la escalera de p39 entrenada con la rentabilidad neutralizada por sector y beta.

Único cambio frente a p39: el objetivo. En cada fecha, rentabilidad del mes siguiente = residuo de una regresión transversal sobre
dummies de sector FF12 y beta de 252 días (ambas conocidas en T); después, rango centrado como en p39. La elección de alpha del ridge
también usa el IC frente a esa rentabilidad. Entradas, folds, purga, pesos, hiperparámetros y motor: los de p39.
Etapas: humo (rentabilidades barajadas, no informativo, salida fuera de results) | backtest (tras "Lanzar p42").
Preregistro: results/p42_preregistro.json.
"""
import json
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
sys.path.insert(0, str(ROOT / "src"))
import p39_escalera as p39  # noqa: E402
import p41_l1_neutral as p41  # noqa: E402

p28 = p39.p28
MOD = ("M1", "M2", "M3", "M4")
N_PRUEBAS_MUESTRA = 24       # 20 hasta p40 + M1-M4 con objetivo neutral
CACHE = p39.PROC / "segmentos.pkl"


def segmentos():
    if not CACHE.exists():
        CACHE.write_bytes(pickle.dumps(list(p39.segmentos())))
    return pickle.loads(CACHE.read_bytes())


def neutraliza_ret(P):
    r = pd.Series(np.nan, index=P.index)
    for _, g in P.groupby("date"):
        r.loc[g.index] = p41.residuo(g.ret.values.astype(float), g.sector.values, g.beta.values.astype(float))
    return r


def mensual(P, pred):
    """IC neutral, IC bruto y L1 neutral por mes de tenencia. P.ret = rentabilidad total, P.retn = neutralizada."""
    filas = []
    te = pred["M1"].notna()
    for h, g in P[te].groupby("hold"):
        sec, b, r, rn = g.sector.values, g.beta.values.astype(float), g.ret.values.astype(float), g.retn.values
        for m, s in pred.items():
            v = s.loc[g.index].values.astype(float)
            z = p41.residuo(v, sec, b)
            L, C = p41.cartera(z, r)
            filas.append({"hold": h, "modelo": m, "IC_neutral": pd.Series(z).corr(pd.Series(rn), method="spearman"),
                          "IC_bruto": pd.Series(v).corr(pd.Series(r), method="spearman"), "L1_neutral": .5 * (r[L].mean() - r[C].mean())})
    return pd.DataFrame(filas)


_G = {}


def _una(k):
    brazo, m = k
    P, pred = _G[brazo]
    return k, p39.cartera(P, pred[m], m != "M0")


def backtest(humo=False):
    segs = segmentos()
    p39.SEG_CACHE = segs
    P, PL = p39.cargar("P"), p39.cargar("PL")
    sec = pd.concat([x[["ticker", "date", "sector"]] for _, x, *_ in segs])
    P = P.merge(sec, on=["ticker", "date"], how="left", validate="1:1")
    P["sector"] = P.sector.fillna("Other").astype(str)
    if humo:
        rng = np.random.default_rng(7)
        P["ret"] = P.groupby("date").ret.transform(lambda s: rng.permutation(s.values))
    P["retn"] = neutraliza_ret(P)
    Pn = P.assign(ret=P.retn)
    pred, predL, info = p39.walk_forward(Pn, PL)
    if humo:                 # sin información futura: borrar todo desde 2021 no cambia las predicciones de 2017-2020
        Q = Pn.copy()
        Q.loc[Q.hold >= pd.Period("2021-01", "M"), "ret"] = np.nan
        ult, p39.ULTIMO = p39.ULTIMO, pd.Period("2020-12", "M")
        pq, _, _ = p39.walk_forward(Q, PL)
        p39.ULTIMO = ult
        print("prueba de información futura, dif. máxima", {m: float((pq[m] - pred[m]).abs().max()) for m in MOD})
        d0 = P[P.date == P.date.max()]
        print("residuo ortogonal a beta", float(d0.retn.corr(d0.beta.fillna(d0.beta.median()))), "media sectorial máx", float(d0.groupby("sector").retn.mean().abs().max()))
    te = pred["M1"].notna()
    pred = {"M0": P.composite.where(te), **pred}
    predL = {"M0": PL.composite.where(predL["M1"].notna()), **predL}
    T = mensual(P, pred)
    IC = T.pivot(index="hold", columns="modelo", values="IC_neutral")
    ICb = T.pivot(index="hold", columns="modelo", values="IC_bruto")
    L1 = T.pivot(index="hold", columns="modelo", values="L1_neutral")
    t = lambda v: float(p28.nw_t(v.dropna().values))  # noqa: E731
    R = {"preregistro": "results/p42_preregistro.json", "humo": humo}
    R["IC_neutral"] = {m: {"media": float(IC[m].mean()), "t_NW6": t(IC[m])} for m in pred}
    R["IC_bruto"] = {m: {"media": float(ICb[m].mean()), "t_NW6": t(ICb[m])} for m in pred}
    R["dIC_neutral_vs_M0"] = {m: {"media": float((IC[m] - IC.M0).mean()), "t_NW6": t(IC[m] - IC.M0)} for m in MOD}
    actual, pasos = "M0", []
    for m in MOD:
        tt = t(IC[m] - IC[actual])
        pasos.append({"de": actual, "a": m, "dIC": float((IC[m] - IC[actual]).mean()), "t_NW6": tt, "sube": tt >= 2})
        if tt >= 2:
            actual = m
    R["pasos"], R["escalon_final"] = pasos, actual
    R["corr_predicciones_M1_M2"] = float(pred["M1"][te].corr(pred["M2"][te]))
    R["alpha_ridge_por_anio"] = {y: v["alpha"] for y, v in info["M3"].items()}
    R["coeficientes_ultimo_anio"] = {m: dict(zip(p39.TEMAS, info[m][p39.ULTIMO.year]["coef"])) for m in ("M1", "M3")}
    _G.update({"TODOS": (P, pred), "LISTA_DARWINEX": (PL, predL)})
    H = {}
    with ProcessPoolExecutor(min(os.cpu_count(), 4), mp_context=get_context("fork")) as ex:
        for k, h in ex.map(_una, [(b, m) for b in _G for m in pred]):
            H[k] = h
    ant = pd.read_csv(RES / "p39_series_netas.csv", index_col=0)
    ant.index = pd.PeriodIndex(ant.index, freq="M")
    R["M0_reproduce_p39_max_dif"] = float((H[("TODOS", "M0")].neto - ant.TODOS_M0).abs().max())
    R["L3"] = {}
    for (b, m), h in H.items():
        e = {"neto": p28.met(h.neto), "bruto": p28.met(h.bruto), "rotacion": float(h.rotacion.mean()), "coste_anual": float(h.coste.mean() * 12)}
        if m != "M0":
            z = H[(b, "M0")].neto
            e["dif_vs_M0"] = {"sharpe": e["neto"]["sharpe"] - p28.met(z)["sharpe"],
                              "t_NW6_vol_igualada": t(h.neto * z.std() / h.neto.std() - z), "corr": float(h.neto.corr(z))}
        R["L3"].setdefault(b, {})[m] = e
    sh = lambda v: float(v.mean() / v.std() * 12 ** .5)  # noqa: E731
    an = IC.index.year
    R["folds"] = {m: {int(y): {"IC_neutral": float(IC[m][an == y].mean()), "SR_L1_neutral": sh(L1[m][an == y]),
                               "SR_L3_neto": sh(H[("TODOS", m)].neto[H[("TODOS", m)].index.year == y])} for y in sorted(set(an))} for m in pred}
    R["SR_L1_neutral"] = {m: sh(L1[m]) for m in pred}
    # efecto del cambio de objetivo: mismo modelo, p42 menos p39 (IC neutral de p41)
    v = pd.read_csv(RES / "p41_mensual.csv")
    v["hold"] = pd.PeriodIndex(v.hold, freq="M")
    v = v.pivot(index="hold", columns="senal", values="IC_neutral")
    R["efecto_objetivo_dIC_p42_menos_p39"] = {m: {"media": float((IC[m] - v[m]).mean()), "t_NW6": t(IC[m] - v[m])} for m in MOD}
    if not humo:
        R["M0_IC_neutral_reproduce_p41_max_dif"] = float((IC.M0 - v.M0).abs().max())
    N = pd.concat([pd.DataFrame({f"{m}_neutral" if m != "M0" else "M0": H[("TODOS", m)].neto for m in pred}),
                   ant[[f"TODOS_{m}" for m in MOD]]], axis=1).dropna()
    R["PBO_S10_9_series"] = p39.pbo_cscv(N, S=10)
    mejor = max(pred, key=lambda m: R["L3"]["TODOS"][m]["neto"]["sharpe"])
    R["DSR_mejor"] = {"modelo": mejor, "N": N_PRUEBAS_MUESTRA, "dsr": p28.dsr(H[("TODOS", mejor)].neto.values, N_PRUEBAS_MUESTRA)}
    R["spanning_L3_neto_TODOS"] = {m: p39.spanning(H[("TODOS", m)].neto, p39.ff_mensual()) for m in dict.fromkeys(("M0", actual))}
    e = R["L3"]["TODOS"][actual]
    R["decision"] = "SUSTITUYE" if actual != "M0" and e["neto"]["sharpe"] >= .30 and e["dif_vs_M0"]["sharpe"] >= .10 \
        and e["dif_vs_M0"]["t_NW6_vol_igualada"] >= 2 else "SE_MANTIENE_P32"
    if humo:
        print("HUMO ok |", "M0 reproduce p39", R["M0_reproduce_p39_max_dif"], "| IC barajado", {m: round(x["media"], 4) for m, x in R["IC_neutral"].items()},
              "| corr M1-M2", round(R["corr_predicciones_M1_M2"], 3), "| meses", len(IC), "| claves", len(R))
        return
    IC.to_csv(RES / "p42_ic_neutral_mensual.csv")
    pd.DataFrame({f"{b}_{m}": h.neto for (b, m), h in H.items()}).to_csv(RES / "p42_series_netas.csv")
    (RES / "p42_resultado.json").write_text(json.dumps(R, indent=1, ensure_ascii=False, default=str))
    print("ESCALON", actual, "| DECISION", R["decision"])


if __name__ == "__main__":
    backtest(humo={"humo": True, "backtest": False}[sys.argv[1]])
