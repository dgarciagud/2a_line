"""Piloto · paso 40 (prueba): multitema ampliado con las señales de precio y negociación de OSAP aceptadas en la validación.

Variantes (preregistro results/p40_preregistro.json):
  P32          referencia: 42 características en 13 temas (p32.puntua, exacto)
  AMPLIO       principal: P32 + señales OSAP aceptadas, cada una en su familia (asignación de p37), «Sin tema» como familia 14
  AMPLIO_LENTO descriptiva: AMPLIO sin las señales nuevas con autocorrelación de rangos < 0,5
  SOLO_NUEVAS  descriptiva: solo las señales OSAP aceptadas
Señales tramos 2012-01..2026-10 (tenencias 2012-02..2026-11). Motor p33.simula (p32 V0). Brazos TODOS y LISTA_DARWINEX.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT.parent / "src"))
import p32_multitema as p32  # noqa: E402
import p33_rotacion as p33  # noqa: E402
import p39_escalera as p39  # noqa: E402
import p40_osap_precio as p40  # noqa: E402
from common import pbo_cscv  # noqa: E402

p28 = p32.p28
AC_LENTA = 0.5
N_PRUEBAS_MUESTRA = 20   # 19 de p39 + AMPLIO
MIN_TEMAS = 7


def definicion():
    V = json.loads((RES / "p40_validacion.json").read_text())
    acc = V["aceptadas"]
    fam = {c: (t, s, None) for t, d in p32.TEMAS.items() for c, s in d.items()}        # p32: tema, signo, sin año
    nuevas = {c: (v["familia"], v["signo_osap"], v["anio_publicacion"]) for c, v in acc.items()}
    lentas = {c: v for c, v in nuevas.items() if V["autocorrelacion_rangos"][c] >= AC_LENTA}
    return {"P32": None, "AMPLIO": {**fam, **nuevas}, "AMPLIO_LENTO": {**fam, **lentas}, "SOLO_NUEVAS": nuevas}


def puntua(x, D):
    """Normalización de p32 por señal; tema = media si hay al menos la mitad de sus señales elegibles; compuesto >= 7 temas."""
    x = x.reset_index(drop=True)
    anio = x.date.dt.year
    Z = pd.DataFrame(index=x.index)
    for c, (t, s, pub) in D.items():
        g = x.groupby("date")[c]
        w = x[c].clip(g.transform(lambda v: v.quantile(.01)), g.transform(lambda v: v.quantile(.99)))
        z = w.groupby(x.date).transform(p32.rank_gauss).where(x[c].notna())
        z = z - z.groupby([x.date, x.sector]).transform("mean")
        if pub is not None:
            z = z.where(anio > pub)
        Z[c] = s * z
    T = pd.DataFrame(index=x.index)
    for t in sorted({v[0] for v in D.values()}):
        cs = [c for c, v in D.items() if v[0] == t]
        eleg = pd.DataFrame({c: (anio > D[c][2]) if D[c][2] is not None else True for c in cs}, index=x.index).sum(axis=1)
        disp = Z[cs].notna().sum(axis=1)
        m = Z[cs].mean(axis=1).where((eleg > 0) & (disp >= np.ceil(eleg / 2)))
        T[t] = p32.estd(m, x.date)
    minimo = MIN_TEMAS if T.shape[1] >= 13 else int(np.ceil(T.shape[1] / 2))
    comp = T.mean(axis=1).where(T.notna().sum(axis=1) >= minimo)
    o = x[["ticker", "date", "sector", "mktcap", "lista"]].copy()
    o["composite"] = p32.estd(comp, x.date)
    o["beta"] = x.beta_252d
    return o, T, Z


def L0(Z, o, A, fechas, D):
    """Terciles por señal (normalizada), ponderados por capitalización con tope p80; tema = media; multitema = media."""
    col = {c: i for i, c in enumerate(A.columns)}
    zz = pd.concat([o[["ticker", "date", "mktcap"]], Z], axis=1)
    g = dict(list(zz.groupby("date")))
    filas = {}
    for d, i, j, r, act in p32.periodos(A, fechas):
        xx = g[d]
        ix = xx.ticker.map(col).values
        ok = act[ix]
        xx, rr = xx[ok], r[ix[ok]]
        mc = xx.mktcap.clip(upper=xx.mktcap.quantile(.8)).values
        f = {}
        for c in Z.columns:
            s = xx[c].values
            m = np.isfinite(s) & np.isfinite(mc) & (mc > 0)
            if m.sum() < 30:
                continue
            lo, hi = np.quantile(s[m], [1 / 3, 2 / 3])
            Hh, Ll = m & (s >= hi), m & (s <= lo)
            if Hh.sum() == 0 or Ll.sum() == 0:
                continue
            f[c] = .5 * (rr[Hh] @ mc[Hh] / mc[Hh].sum() - rr[Ll] @ mc[Ll] / mc[Ll].sum())
        filas[pd.Period(d, "M") + 1] = f
    F = pd.DataFrame(filas).T
    T = pd.DataFrame({t: F[[c for c, v in D.items() if v[0] == t and c in F]].mean(axis=1) for t in sorted({v[0] for v in D.values()})})
    return T.mean(axis=1)


def backtest():
    Dv = definicion()
    S = p40.panel_senales()
    H = {}
    for nom, x, A, PX, sector, f in p39.segmentos():
        x = x.merge(S[S.seg == nom].drop(columns="seg"), on=["ticker", "date"], how="left")
        sec = p39.sec_de(sector, A)
        for brazo in ("TODOS", "LISTA_DARWINEX"):
            xx = (x if brazo == "TODOS" else x[x.lista]).reset_index(drop=True)
            for v, D in Dv.items():
                if D is None:
                    q, T = p32.puntua(xx)
                    D_ = {c: (t, s, None) for t, d in p32.TEMAS.items() for c, s in d.items()}
                    _, _, Z = puntua(xx, D_)          # mismas características normalizadas que p32, para L0
                    l0 = L0(Z, q, A, f, D_)
                else:
                    q, T, Z = puntua(xx, D)
                    l0 = L0(Z, q, A, f, D)
                p = q[["ticker", "date", "composite", "beta"]].dropna(subset=["composite"])
                h = p33.simula(A, PX, sec, p)
                l1 = p32.L1(q, A, f)
                h = h.assign(L0=l0.reindex(h.index), L1=l1.reindex(h.index))
                H.setdefault((brazo, v), []).append(h)
                print(nom, brazo, v, "neto", round(p28.met(h.neto)["sharpe"], 2), flush=True)
    H = {k: pd.concat(v).sort_index() for k, v in H.items()}
    for h in H.values():
        assert not h.index.duplicated().any()
    R = {"preregistro": "results/p40_preregistro.json", "L3": {}}
    ref = H[("TODOS", "P32")]
    v0 = pd.read_csv(RES / "p34_series_netas.csv", index_col=0)
    v0.index = pd.PeriodIndex(v0.index, freq="M")
    R["P32_reproduce_p33_V0_2012_2021_max_dif"] = float((ref.neto - v0.TODOS_V0).dropna().abs().max())
    for (brazo, v), h in H.items():
        e = {"neto": p28.met(h.neto), "bruto_L2": p28.met(h.bruto), "L0": p28.met(h.L0), "L1": p28.met(h.L1),
             "rotacion": float(h.rotacion.mean()), "coste_anual": float(h.coste.mean() * 12),
             "neto_2012_2017": p28.met(h.neto[h.index <= pd.Period("2018-01", "M")]),
             "neto_2018_2021": p28.met(h.neto[(h.index > pd.Period("2018-01", "M")) & (h.index <= pd.Period("2021-12", "M"))]),
             "neto_2022_2026": p28.met(h.neto[h.index >= pd.Period("2022-01", "M")])}
        if v != "P32":
            b = H[(brazo, "P32")].neto
            a = h.neto
            ae = a * (b.std() / a.std())
            e["dif_vs_P32"] = {"sharpe": e["neto"]["sharpe"] - p28.met(b)["sharpe"], "t_NW6_vol_igualada": float(p28.nw_t((ae - b).dropna().values)),
                               "corr": float(a.corr(b))}
        R["L3"].setdefault(brazo, {})[v] = e
    N = pd.DataFrame({v: H[("TODOS", v)].neto for v in Dv}).dropna()
    R["PBO_TODOS_S10"] = pbo_cscv(N, S=10)
    R["DSR_AMPLIO"] = {"N": N_PRUEBAS_MUESTRA, "dsr": p28.dsr(H[("TODOS", "AMPLIO")].neto.values, N_PRUEBAS_MUESTRA)}
    F = p39.ff_mensual()
    R["spanning_TODOS"] = {v: p39.spanning(H[("TODOS", v)].neto, F) for v in ("P32", "AMPLIO")}
    e = R["L3"]["TODOS"]["AMPLIO"]["dif_vs_P32"]
    if e["sharpe"] >= .10 and e["t_NW6_vol_igualada"] >= 2:
        R["decision"] = "AMPLIO_AYUDA"
    elif e["sharpe"] >= .10:
        R["decision"] = "INDICIO"
    else:
        R["decision"] = "NO_AYUDA"
    pd.DataFrame({f"{b}_{v}": h.neto for (b, v), h in H.items()}).to_csv(RES / "p40_series_netas.csv")
    (RES / "p40_resultado.json").write_text(json.dumps(R, indent=1, ensure_ascii=False, default=str))
    print("DECISION", R["decision"], {v: round(R["L3"]["TODOS"][v]["neto"]["sharpe"], 2) for v in Dv})


def comprueba():
    """Sin rentabilidades: cobertura del compuesto y número de temas por variante."""
    Dv = definicion()
    S = p40.panel_senales()
    out = {}
    for nom, x, A, PX, sector, f in p39.segmentos():
        x = x.merge(S[S.seg == nom].drop(columns="seg"), on=["ticker", "date"], how="left")
        q0, _ = p32.puntua(x)
        for v, D in Dv.items():
            if D is None:
                continue
            q, T, Z = puntua(x, D)
            out.setdefault(v, {})[nom] = {"temas": T.shape[1], "senales": Z.shape[1], "cobertura_compuesto": float(q.composite.notna().mean()),
                                          "temas_disponibles_media": float(T.notna().sum(axis=1).mean()),
                                          "corr_media_con_P32": float(pd.DataFrame({"a": q.composite, "b": q0.composite, "d": x.date}).dropna()
                                                                      .groupby("d").apply(lambda g: g.a.corr(g.b)).mean())}
    (RES / "p40_hechos_previos.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    {"comprueba": comprueba, "backtest": backtest}[sys.argv[1]]()
