"""Piloto · paso 56, etapa A: ¿aporta un tema de noticias sobre beneficios a los 11 temas de p32? CPZ, 500 mayores, 1987-2011, neto de 10 pb.

Motor, neutralidad, tope, banda y costes de p49/p51 (IGUAL). Señales por empresa de OSAP (octubre de 2026), fechadas al cierre del mes anterior.
Cada señal: rango gaussiano dentro de las 500 mayores; sin dato = 0. Tema = media de sus señales, tipificada cada mes. Nada se aprende.
  IGUAL      11 temas de p32                      MOMENTUM   solo su tema de momentum (control)
  NOTICIAS   PRINCIPAL: las 9 señales que miden un cambio o sorpresa en resultados, previsiones o recomendaciones
  CATEGORIA  control mecánico: las 17 señales de las cuatro categorías de OSAP, incluidos niveles
  PUBLICAS   descriptiva: solo las 2 que se pueden calcular gratis en vivo
  TEMA12     IGUAL con NOTICIAS como un tema más  MITAD      mitad IGUAL, mitad NOTICIAS
theta (ritmo de compra) se elige una vez por versión con 1977-1986. Etapas: humo | mide. Preregistro: results/p56_preregistro.json."""
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p51_pesos as w  # noqa: E402
import p56_enlace as e  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

n, p28, RES, boot_dif, tramo = w.n, w.p28, w.RES, w.boot_dif, w.tramo
w.Y1 = 2011
Y0, YD, Y1 = 1977, 1987, 2011
CATEGORIA = [s for s in e.NOTICIAS] + ["EarningsSurprise", "ChNAnalyst", "EarningsConsistency", "EarningsForecastDisparity", "fgr5yrLag", "PredictedFE", "ConsRecomm", "Recomm_ShortInterest"]
GRUPOS = {"NOTICIAS": e.NOTICIAS, "CATEGORIA": CATEGORIA, "PUBLICAS": ["AnnouncementReturn", "NumEarnIncrease"]}
BR = ("IGUAL", "MOMENTUM", "NOTICIAS", "CATEGORIA", "PUBLICAS", "TEMA12", "MITAD")
TR = {"1987-2003": (1987, 2003), "2004-2011": (2004, 2011)}
MIN = 25                                                                  # una señal cuenta en un mes si la tienen al menos 25 empresas
doc = pd.read_csv(w.RES.parent / "data/raw/osap/SignalDoc.csv")
assert set(CATEGORIA) == set(doc[(doc["Cat.Signal"] == "Predictor") & doc["Cat.Economic"].isin(["earnings event", "earnings forecast", "earnings growth", "recommendation"])].Acronym)


def est(x):
    s = x.std()
    return (x - x.mean()) / s if s > 0 else x * 0.


def senales():
    """q['N']: matriz (empresas, 17) de rangos gaussianos; NaN fuera de las 500 o sin dato."""
    p = pd.read_parquet(n.m.PANEL, columns=["permno", "date", "LME"], filters=[("date", "<", pd.Timestamp(f"{Y1 + 1}-01-01"))])
    p["fid"] = p.permno.map(pd.read_parquet(n.ENLACES).set_index("permno").fid)
    p["puesto"] = p.groupby("date").LME.rank(method="first", ascending=False)
    p = p[p.puesto <= n.N_APRENDE].sort_values(["date", "fid"]).reset_index(drop=True)
    ids = np.sort(p.fid.unique())
    p["po"] = p.fid.map(pd.read_parquet(e.PROC / "enlace.parquet").set_index("fid").permno)
    a = p.date.dt.to_period("M") - 1
    p["yyyymm"] = a.dt.year * 100 + a.dt.month
    o = pd.read_parquet(e.F, columns=["permno", "yyyymm"] + e.NOTICIAS + ["EarningsSurprise"]).merge(pd.read_parquet(e.RAW / "senales_resto.parquet"), on=["permno", "yyyymm"], how="outer")
    j = p[["po", "yyyymm"]].merge(o.rename(columns={"permno": "po"}), on=["po", "yyyymm"], how="left")
    assert len(j) == len(p)
    j[CATEGORIA] = j[CATEGORIA].astype(float)
    j.loc[(p.puesto > n.N_INVIERTE).values, CATEGORIA] = np.nan
    G = j.groupby("yyyymm")[CATEGORIA].transform(n.m.p32.rank_gauss).values
    for q, (d, ix) in zip(n.D["L"], p.groupby("date").indices.items()):
        assert q["fecha"] == d and (q["col"] == np.searchsorted(ids, p.fid.values[ix])).all()
        q["N"] = G[ix]


def puntua():
    jm = [n.C26.index(c) for c in w.TEMAS["Momentum"]]
    for q in n.D["L"]:
        i, s = q["inv"], {}
        for g, c in GRUPOS.items():
            M = q["N"][i][:, [CATEGORIA.index(x) for x in c]]
            hay = np.isfinite(M).sum(0) >= MIN
            s[g] = est(np.nan_to_num(M[:, hay]).mean(1)) if hay.any() else np.zeros(i.sum())
        s["IGUAL"] = q["X26"][i] @ w.S["lam0"]
        s["MOMENTUM"] = est(q["X26"][i][:, jm] @ w.S["lam0"][jm])
        s["TEMA12"] = (11 * s["IGUAL"] + s["NOTICIAS"]) / 12              # NOTICIAS con la misma escala que cada uno de los 11 temas
        s["MITAD"] = est(s["IGUAL"]) + s["NOTICIAS"]
        q["s"] = {}
        for k, v in s.items():
            q["s"][k] = np.zeros(len(i))
            q["s"][k][i] = v


def corre():
    for b in BR:
        n.BRAZOS[b] = (("B0", b),)
    T = [(b, th) for b in BR for th in w.THETAS]
    with ProcessPoolExecutor(4, mp_context=get_context("fork")) as ex:
        return dict(ex.map(n.simula, T))


def alfa2(y, X):
    """Alfa de y frente a varias carteras, con t de Newey-West (6 retardos) sobre alfa + residuo."""
    A = np.column_stack([np.ones(len(y))] + X)
    b = np.linalg.lstsq(A, y, rcond=None)[0]
    u = y - A[:, 1:] @ b[1:]
    return {"alfa_anual": float(u.mean() * 12), "betas": [float(x) for x in b[1:]], "IR": float(u.mean() / u.std(ddof=1) * 12 ** .5), "t": float(p28.nw_t(u))}


def resumen(H):
    dev = {t: p28.met(tramo(h, Y0, YD - 1).neto)["sharpe"] for t, h in H.items()}
    el = {b: max((t for t in H if t[0] == b), key=dev.get) for b in BR}
    D = {b: tramo(H[el[b]], YD, Y1) for b in BR}
    out = {"theta": {b: el[b][1] for b in BR}}
    for b, h in D.items():
        out[b] = {"neto": p28.met(h.neto), "bruto": p28.met(h.bruto)["sharpe"], "coste_anual": float(h.coste.mean() * 12), "rotacion": float(h.rotacion.mean()), "corr_con_IGUAL": float(h.neto.corr(D["IGUAL"].neto)),
                  **{f"neto {k}": p28.met(tramo(h, *v).neto)["sharpe"] for k, v in TR.items()}}
    for b in ("NOTICIAS", "CATEGORIA", "PUBLICAS"):
        out[f"alfa {b} frente a IGUAL y MOMENTUM"] = alfa2(D[b].neto.values, [D[k].neto.values for k in ("IGUAL", "MOMENTUM")])
        r = {k: tramo(D[k], 2004, 2011).neto.values for k in (b, "IGUAL", "MOMENTUM")}
        out[f"alfa {b} 2004-2011"] = alfa2(r[b], [r["IGUAL"], r["MOMENTUM"]])
    for b in ("TEMA12", "MITAD"):
        o, pv, se = boot_dif(D[b].neto.values, D["IGUAL"].neto.values)
        x, y = tramo(D[b], 2004, 2011).neto.values, tramo(D["IGUAL"], 2004, 2011).neto.values
        o2, pv2, se2 = boot_dif(x, y)
        out[f"{b} - IGUAL"] = {"dif": o, "p": pv, "error": se, "dif 2004-2011": o2, "p 2004-2011": pv2, "error 2004-2011": se2}
    a, a2 = out["alfa NOTICIAS frente a IGUAL y MOMENTUM"], out["alfa NOTICIAS 2004-2011"]
    mejor = max(("TEMA12", "MITAD"), key=lambda b: out[b]["neto"]["sharpe"])
    f = {"NOTICIAS: t del alfa >= 2": a["t"] >= 2, "NOTICIAS: Sharpe neto >= 0,40": out["NOTICIAS"]["neto"]["sharpe"] >= .4, "NOTICIAS: alfa > 0 en 2004-2011": a2["alfa_anual"] > 0,
         "CATEGORIA: alfa > 0": out["alfa CATEGORIA frente a IGUAL y MOMENTUM"]["alfa_anual"] > 0, "la mejor combinación gana a IGUAL >= 0,10": out[f"{mejor} - IGUAL"]["dif"] >= .1, "y > 0 en 2004-2011": out[f"{mejor} - IGUAL"]["dif 2004-2011"] > 0}
    out["combinacion_elegida"], out["filtro"], out["pasa"] = mejor, {k: bool(v) for k, v in f.items()}, bool(all(f.values()))
    return out, D


def humo():
    t0 = time.time()
    w.carga(1)                                                            # signo de cada mes al azar: conserva riesgo y correlaciones, borra primas
    senales()
    puntua()
    inv = [q for q in n.D["L"] if q["fecha"].year >= Y0]
    c = pd.DataFrame({q["fecha"]: np.isfinite(q["N"][q["inv"]]).mean(0) for q in inv}, index=CATEGORIA).T
    print("cobertura en las 500\n", c.groupby(pd.cut(c.index.year, [1976, 1986, 1993, 2003, 2011], labels=["77-86", "87-93", "94-03", "04-11"])).mean().T.round(2).to_string())
    m0 = pd.DataFrame({q["fecha"]: {f"{a}~{b}": np.corrcoef(q["s"][a][q["inv"]], q["s"][b][q["inv"]])[0, 1] for a, b in (("NOTICIAS", "IGUAL"), ("NOTICIAS", "MOMENTUM"), ("NOTICIAS", "CATEGORIA"), ("NOTICIAS", "PUBLICAS"))} for q in inv}).T
    print("parecido medio entre puntuaciones", m0.mean().round(2).to_dict())
    H = corre()
    out, D = resumen(H)
    for b in BR:
        h = D[b]
        print(f"{b:10s} meses {len(h)} rot {h.rotacion.mean():.3f} coste {h.coste.mean() * 12:.4f} gross {h.gross.mean():.3f} n {h.n.mean():.0f} máx {h.max_peso.max():.4f} mercado {h.neto_mercado.max():.0e} beta {h.beta.max():.0e} "
              f"| placebo Sharpe bruto {p28.met(h.bruto)['sharpe']:.2f} vol {h.bruto.std() * 12 ** .5:.3f} corr IGUAL {h.bruto.corr(D['IGUAL'].bruto):.2f}")
    print("error de la diferencia", {k: (round(out[k]["error"], 2), "2004-11", round(out[k]["error 2004-2011"], 2)) for k in out if " - " in k})
    # la fecha: la señal del mes t-1 debe parecerse a la rentabilidad REAL de t-1 (ya conocida). No se mira la de t
    n.D.clear()
    w.carga()
    senales()
    L, R = n.D["L"], n.D["R"]
    x = {k: [] for k in ("AnnouncementReturn", "REV6", "EarningsStreak")}
    for t in range(120, len(L)):
        q, ant = L[t], R[t - 1][L[t]["col"]]
        for k in x:
            v = q["N"][:, CATEGORIA.index(k)]
            ok = np.isfinite(v) & np.isfinite(ant)
            if ok.sum() > 50:
                x[k].append(np.corrcoef(v[ok], ant[ok])[0, 1])
    print("correlación con la rentabilidad del mes anterior (conocida)", {k: round(float(np.mean(v)), 3) for k, v in x.items()}, "| s", round(time.time() - t0))


def mide():
    pre = json.loads((RES / "p56_preregistro.json").read_text())
    for f, h in (pre["codigo"] | pre["datos_sha256"]).items():
        assert hashlib.sha256((RES.parent / f).read_bytes()).hexdigest() == h, f"cambió {f}"
    assert not (RES / "p56_resultado.json").exists(), "p56 es una única ejecución"
    w.carga()
    senales()
    puntua()
    H = corre()
    viejo = pd.read_csv(RES / "p51_series.csv", index_col=0).IGUAL
    viejo.index = pd.PeriodIndex(viejo.index, freq="M")
    out, D = resumen(H)
    out["IGUAL_reproduce_p51_max_dif"] = float((D["IGUAL"].neto - viejo).dropna().abs().max())
    pd.DataFrame({b: H[(b, out["theta"][b])].neto for b in BR}).to_csv(RES / "p56_series.csv")
    (RES / "p56_resultado.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float))
    print(json.dumps(out, indent=1, ensure_ascii=False, default=float))


if __name__ == "__main__":
    {"humo": humo, "mide": mide}[sys.argv[1]]()
