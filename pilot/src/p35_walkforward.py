"""Piloto · paso 35: walk-forward de reglas de selección dentro de cada familia (tema) del multitema de p32.

Etapas:
  preparar  -> carteras por característica (si faltan) y hechos previos con datos JKP 1963-2011 (fuera de la muestra)
  backtest  -> solo tras "Lanzar p35"
Preregistro: results/p35_preregistro.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
RAW = ROOT / "data" / "raw"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT.parent / "src"))
import p32_multitema as p32  # noqa: E402
import p33_rotacion as p33  # noqa: E402
from common import pbo_cscv  # noqa: E402

p28 = p32.p28
F_CSV = RES / "p34b_caracteristicas_L0.csv"
INICIO_OOS = pd.Period("2015-01", "M")
FIN = pd.Period("2021-12", "M")
INICIO_JKP = pd.Period("1963-01", "M")
TAU_FIJA = None  # se rellena con el valor del preregistro (estimado en 'preparar' con JKP 1963-2011)
JKP_NOMBRE = {"capx_gr": "capx_gr1", "debt_gr1": "debt_gr3", "beta_252d": "beta_60m",
              "ivol_252d": "ivol_capm_252d", "coskew": "coskew_21d"}
REGLAS = ("R0", "R1", "R2", "R3", "R4", "R5")
N_PRUEBAS_MUESTRA = 15  # V0-V6 (p33) + C1-C3 (p34) + R1-R5 (p35)


# ---------------------------------------------------------------- datos
def carteras_caracteristica():
    """Largo-corto de terciles por característica (L0 de p32), 2012-02..2021-12, todo el S&P 500."""
    if F_CSV.exists():
        F = pd.read_csv(F_CSV, index_col=0)
        F.index = pd.PeriodIndex(F.index, freq="M")
        return F
    out = []
    for f in (p32.tramo1, p32.tramo2):
        x, A, PX, sector, fechas = f()
        q, _ = p32.puntua(x)
        col = {c: i for i, c in enumerate(A.columns)}
        g = dict(list(q.groupby("date")))
        filas = {}
        for d, i, j, r, act in p32.periodos(A, fechas):
            xx = g[d]
            ix = xx.ticker.map(col).values
            ok = act[ix]
            xx, rr = xx[ok], r[ix[ok]]
            me = xx.mktcap.clip(upper=xx.mktcap.quantile(.8)).values
            fr = {}
            for c in p32.CHARS:
                s = p32.SIGNO[c] * xx[c].values
                m = np.isfinite(s) & np.isfinite(me) & (me > 0)
                if m.sum() < 30:
                    continue
                lo, hi = np.quantile(s[m], [1 / 3, 2 / 3])
                H, L = m & (s >= hi), m & (s <= lo)
                fr[c] = .5 * (rr[H] @ me[H] / me[H].sum() - rr[L] @ me[L] / me[L].sum())
            filas[pd.Period(d, "M") + 1] = fr
        out.append(pd.DataFrame(filas).T)
    F = pd.concat(out).sort_index()
    F.to_csv(F_CSV)
    return F


def jkp():
    """Rentabilidades JKP 'alto menos bajo' firmadas con las direcciones v0, media de mega y large, con nuestros nombres."""
    d = pd.read_csv(RAW / "jkp" / "v0_factor_directions.csv").set_index("characteristic").direction
    cols = {}
    for c in p32.CHARS:
        n = JKP_NOMBRE.get(c, c)
        s = []
        for g in ("mega", "large"):
            x = pd.read_parquet(RAW / "jkp" / f"usa_{n}_{g}.parquet")
            x["date"] = pd.to_datetime(x.date)
            s.append(x.set_index(x.date.dt.to_period("M")).ret)
        assert d[n] == p32.SIGNO[c], (c, n)
        cols[c] = d[n] * (s[0] + s[1]) / 2
    J = pd.DataFrame(cols).sort_index()
    return J[J.index >= INICIO_JKP]


def sharpe_anual(X):
    return X.mean() / X.std() * np.sqrt(12)


def tau_jkp(J):
    """Dispersión 'verdadera' del Sharpe dentro de familia: var. observada entre hermanas menos var. de estimación."""
    sr = sharpe_anual(J)
    se2 = 12 / J.notna().sum()
    dev, ruido = [], []
    for t, cs in p32.TEMAS.items():
        cs = list(cs)
        if len(cs) < 2:
            continue
        m = sr[cs].mean()
        dev += list((sr[cs] - m) ** 2 * len(cs) / (len(cs) - 1))
        ruido += list(se2[cs])
    return float(np.sqrt(max(np.mean(dev) - np.mean(ruido), .01)))


# ---------------------------------------------------------------- reglas
def encoge(X, tau):
    """Sharpe por característica encogido hacia la media de su familia (normal-normal)."""
    sr, se2 = sharpe_anual(X), 12 / X.notna().sum()
    out = {}
    for t, cs in p32.TEMAS.items():
        cs = list(cs)
        m = sr[cs].mean()
        lam = tau ** 2 / (tau ** 2 + se2[cs])
        out.update((m + lam * (sr[cs] - m)).to_dict())
    return pd.Series(out)


def pesos(regla, F, J, tau, h):
    """Pesos por característica para el mes de tenencia h (Period). Devuelve {tema: Series de pesos >= 0}."""
    if regla == "R0":
        return {t: pd.Series(1.0 / len(cs), index=list(cs)) for t, cs in p32.TEMAS.items()}
    if regla == "R5":
        X = F[(F.index >= h - 12) & (F.index < h)]
        base = X.sum() if len(X) == 12 else None
    else:
        corte = pd.Period(f"{h.year - 1}-12", "M")  # reselección anual con datos hasta diciembre anterior
        X = (J if regla == "R4" else F)
        X = X[X.index <= corte]
        if regla in ("R3", "R4"):
            base = encoge(X, tau)
        else:
            base = sharpe_anual(X) if len(X) >= 12 else None
    W = {}
    for t, cs in p32.TEMAS.items():
        cs = list(cs)
        if base is None:
            w = pd.Series(1.0, index=cs)
        elif regla == "R1":
            w = pd.Series(0.0, index=cs)
            w[base[cs].idxmax()] = 1.0
        else:  # R2, R5: positivas a igual peso; R3, R4: proporcional al Sharpe encogido positivo
            w = (base[cs] > 0).astype(float) if regla in ("R2", "R5") else base[cs].clip(lower=0)
        if w.sum() <= 0:  # ninguna positiva -> el tema se queda como en p32
            w = pd.Series(1.0, index=cs)
        W[t] = w / w.sum()
    return W


def L0_regla(regla, F, J, tau):
    filas = {}
    for h in F.index:
        W = pesos(regla, F, J, tau, h)
        f = F.loc[h]
        tem = {}
        for t, w in W.items():
            w = w[w > 0]
            ok = f[w.index].notna()
            if ok.any():
                tem[t] = (f[w.index][ok] * w[ok]).sum() / w[ok].sum()
        filas[h] = np.mean(list(tem.values()))
    return pd.Series(filas)


# ---------------------------------------------------------------- señal ponderada para el motor
def zchars(x):
    """Igual que p32.puntua: winsor 1/99, rank-gauss, menos media sectorial, con signo."""
    Z = pd.DataFrame(index=x.index)
    for c in p32.CHARS:
        g = x.groupby("date")[c]
        w = x[c].clip(g.transform(lambda v: v.quantile(.01)), g.transform(lambda v: v.quantile(.99)))
        z = w.groupby(x.date).transform(p32.rank_gauss).where(x[c].notna())
        Z[c] = p32.SIGNO[c] * (z - z.groupby([x.date, x.sector]).transform("mean"))
    return Z


def compuesto(x, Z, regla, F, J, tau):
    hm = x.date.dt.to_period("M") + 1
    T = pd.DataFrame(index=x.index, columns=list(p32.TEMAS), dtype=float)
    for h, idx in x.groupby(hm).groups.items():
        W = pesos(regla, F, J, tau, h)
        for t, w in W.items():
            zz = Z.loc[idx, w.index]
            disp = zz.notna().mul(w, axis=1).sum(axis=1)
            T.loc[idx, t] = (zz.fillna(0).mul(w, axis=1).sum(axis=1) / disp).where(disp >= .5 - 1e-9)
    for t in T:
        T[t] = p32.estd(T[t], x.date)
    comp = T.mean(axis=1).where(T.notna().sum(axis=1) >= 7)
    o = x[["ticker", "date"]].copy()
    o["composite"] = p32.estd(comp, x.date)
    o["beta"] = x.beta_252d
    return o


# ---------------------------------------------------------------- etapas
def preparar():
    F = carteras_caracteristica()
    J = jkp()
    Jpre = J[J.index <= pd.Period("2011-12", "M")]
    tau = tau_jkp(Jpre)
    sr = sharpe_anual(Jpre)
    w = pesos("R4", F, Jpre, tau, pd.Period("2012-01", "M"))
    out = {"tau_jkp_1963_2011": tau, "meses_jkp_por_caracteristica_1963_2011": Jpre.notna().sum().astype(int).to_dict(),
           "sharpe_jkp_1963_2011": sr.round(3).to_dict(),
           "pesos_R4_con_jkp_1963_2011": {t: v.round(3).to_dict() for t, v in w.items()}}
    (RES / "p35_hechos_previos.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print("tau", round(tau, 3))
    for t, v in w.items():
        print(f"{t:20s}", {c: (round(sr[c], 2), round(v[c], 2)) for c in v.index})


def backtest():
    pre = json.loads((RES / "p35_preregistro.json").read_text())
    tau = pre["parametros"]["tau"]
    F, J = carteras_caracteristica(), jkp()
    R = {"preregistro": "results/p35_preregistro.json", "L0_bruto_OOS": {}, "L3": {}}
    # nivel L0 (bruto, todo el S&P 500)
    L0 = pd.DataFrame({r: L0_regla(r, F, J, tau) for r in REGLAS})
    L0o = L0[(L0.index >= INICIO_OOS) & (L0.index <= FIN)]
    R["L0_R0_reproduce_p32"] = float(np.corrcoef(L0.R0, pd.read_csv(RES / "p32_temas_L0.csv", index_col=0).mean(axis=1).values)[0, 1])
    for r in REGLAS:
        R["L0_bruto_OOS"][r] = p28.met(L0o[r])
    # PBO
    R["PBO"] = {"entre_reglas_L0_OOS_S12": pbo_cscv(L0o, S=12),
                "todas_42_caracteristicas_S16": pbo_cscv(F, S=16),
                "dentro_de_familia_S16": {t: pbo_cscv(F[list(cs)], S=16)["PBO"] for t, cs in p32.TEMAS.items()}}
    R["PBO"]["dentro_de_familia_media"] = float(np.mean(list(R["PBO"]["dentro_de_familia_S16"].values())))
    # nivel L3 (motor, neto)
    H = {}
    for nom, f in (("tramo1_WIKI", p32.tramo1), ("tramo2_AlgoSeek", p32.tramo2)):
        x, A, PX, sector, fechas = f()
        sec = np.array([sector.get(t, "Other") for t in A.columns], dtype=object)
        sec = np.where(pd.isna(sec), "Other", sec).astype(str)
        for brazo in ("TODOS", "LISTA_DARWINEX"):
            xx = (x if brazo == "TODOS" else x[x.lista]).reset_index(drop=True)
            Z = zchars(xx)
            for r in REGLAS:
                p = compuesto(xx, Z, r, F, J, tau).dropna(subset=["composite"])
                h = p33.simula(A, PX, sec, p)
                H.setdefault((brazo, r), []).append(h)
                print(nom, brazo, r, "neto", round(p28.met(h.neto)["sharpe"], 2), flush=True)
    H = {k: pd.concat(v).sort_index() for k, v in H.items()}
    oos = lambda s: s[(s.index >= INICIO_OOS) & (s.index <= FIN)]  # noqa: E731
    for (brazo, r), h in H.items():
        ho = oos(h)
        e = {"neto_OOS": p28.met(ho.neto), "bruto_OOS": p28.met(ho.bruto), "rotacion_OOS": float(ho.rotacion.mean()),
             "coste_anual_OOS": float(ho.coste.mean() * 12),
             "neto_2015_2017": p28.met(ho.neto[ho.index <= pd.Period("2018-01", "M")]),
             "neto_2018_2021": p28.met(ho.neto[ho.index > pd.Period("2018-01", "M")]),
             "neto_2012_2021_completo": p28.met(h.neto)}
        if r != "R0":
            d = (ho.neto - oos(H[(brazo, "R0")]).neto).dropna()
            e["dif_vs_R0_OOS"] = {"sharpe": e["neto_OOS"]["sharpe"] - p28.met(oos(H[(brazo, "R0")]).neto)["sharpe"],
                                  "ret_anual": float(d.mean() * 12), "t_NW6": float(p28.nw_t(d.values))}
        R["L3"].setdefault(brazo, {})[r] = e
    N3 = pd.DataFrame({r: oos(H[("TODOS", r)]).neto for r in REGLAS}).dropna()
    R["PBO"]["entre_reglas_L3_neto_OOS_S12"] = pbo_cscv(N3, S=12)
    mejor = max(REGLAS, key=lambda r: R["L3"]["TODOS"][r]["neto_OOS"]["sharpe"])
    R["DSR_mejor_regla_TODOS_OOS"] = {"regla": mejor, "N": N_PRUEBAS_MUESTRA,
                                      "dsr": p28.dsr(oos(H[("TODOS", mejor)]).neto.values, N_PRUEBAS_MUESTRA)}
    s4, s0 = R["L3"]["TODOS"]["R4"]["neto_OOS"]["sharpe"], R["L3"]["TODOS"]["R0"]["neto_OOS"]["sharpe"]
    pbo = R["PBO"]["entre_reglas_L3_neto_OOS_S12"]["PBO"]
    R["decision"] = "SUSTITUYE" if (s4 >= s0 + .10 and s4 >= .30 and pbo < .5) else "SE_MANTIENE_P32"
    L0.to_csv(RES / "p35_L0_reglas.csv")
    pd.DataFrame({f"{b}_{r}": h.neto for (b, r), h in H.items()}).to_csv(RES / "p35_series_netas.csv")
    (RES / "p35_resultado.json").write_text(json.dumps(R, indent=1, default=str, ensure_ascii=False))
    print("DECISION", R["decision"], "| R0", round(s0, 3), "R4", round(s4, 3), "| PBO reglas L3", round(pbo, 2))


if __name__ == "__main__":
    {"preparar": preparar, "backtest": backtest}[sys.argv[1]]()
