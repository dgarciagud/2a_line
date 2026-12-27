"""Piloto · paso 46: señales lentas y rápidas. La lenta decide qué tener; la rápida, cuándo operar.

Velocidad: autocorrelación de rangos a un mes, característica a característica; rápida si < 0,25 (sin mirar rentabilidades).
Reglas (mismo motor que p33.simula):
  V0        todas las señales juntas, como p32
  LENTA     solo la puntuación lenta, operando todo (descriptiva)
  V1        PRINCIPAL: objetivo de la lenta; cada orden se ejecuta solo si la rápida no la contradice, si no espera al mes siguiente
  PLACEBO   como V1 con la señal rápida barajada entre acciones cada mes: mismo retraso, sin información
  DOS       dos carteras, lenta y rápida, al 50 % del bruto y con órdenes compensadas (descriptiva)
Fase A: CPZ, 500 mayores empresas, 1967-2011. Fase B: motor S&P 500 2012-2026, una sola vez y solo si A supera el filtro.
Etapas: velocidad | humo | fase_a | fase_b. Preregistro: results/p46_preregistro.json.
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p32_referencia as ref  # noqa: E402
from p45_riesgo import boot_dif  # noqa: E402

p39, p32, p28, RES = ref.p39, ref.c.p32, ref.p28, ref.RES
cv, v3 = p32.cv, p32.v3
PANEL = ref.c.ROOT.parent / "data" / "processed" / "panel.parquet"
UMBRAL, BANDA, SEED, COSTE_A, N_PLAC = .25, .00125, 20261223, .0010, 39
N_PRUEBAS_MUESTRA = 28          # 27 hasta p45 + V1
BR = ("TODOS", "LISTA_DARWINEX")
# Equivalentes en CPZ de los temas de p32. Sin equivalente: Profit Growth, Seasonality y rskew_21d.
TEMAS_A = {
    "Value": {"BEME": 1, "E2P": 1, "S2P": 1, "CF2P": 1, "D2P": 1, "A2ME": 1},
    "Profitability": {"ROE": 1, "OP": 1, "CF": 1, "PM": 1},
    "Quality": {"PROF": 1, "ROA": 1, "CTO": 1},
    "Momentum": {"r12_2": 1, "Rel2High": 1},
    "Investment": {"Investment": -1, "DPI2A": -1},
    "Debt Issuance": {"NOA": -1},
    "Accruals": {"AC": -1, "OA": -1},
    "Low Leverage": {"Lev": -1, "C": 1},
    "Low Risk": {"Beta": -1, "IdioVol": -1, "Variance": -1, "Resid_Var": -1},
    "Short-Term Reversal": {"ST_REV": -1},
    "Size": {"LME": -1},
}
TRAMOS = {"1967-1986": ("1967-01", "1986-12"), "1987-2000": ("1987-01", "2000-12"), "2001-2011": ("2001-01", "2011-12")}
SG = {}


# ---------------------------------------------------------------- motor común
def simula(meses, regla, semilla=0, baraja_ret=False):
    """meses: lista de dicts (fecha, todo, lenta, rapida, sec, b, act, r, bps) con ejes constantes de acciones dentro de cada tramo."""
    rng = np.random.default_rng([SEED, semilla])
    rr = np.random.default_rng([SEED, 999])
    n = len(meses[0]["r"])
    W, WL, WR, H = np.zeros(n), np.zeros(n), np.zeros(n), []
    for k, m in enumerate(meses):
        act, sec, b, r = m["act"], m["sec"], m["b"], m["r"]
        if baraja_ret:
            r = r.copy()
            ix = np.flatnonzero(act)
            r[ix] = r[rr.permutation(ix)]
        s = m["todo"] if regla == "V0" else m["lenta"]
        a = act & np.isfinite(s)
        if regla == "DOS":
            WL = cv.objetivo(s, sec, b, a, WL)
            WR = cv.objetivo(m["rapida"], sec, b, a & np.isfinite(m["rapida"]), WR)
            tgt = .5 * WL + .5 * WR
        else:
            tgt = cv.objetivo(s, sec, b, a, W)
        dif = tgt - W
        if regla in ("V1", "PLACEBO") and k:
            f = np.nan_to_num(m["rapida"])
            if regla == "PLACEBO":
                ix = np.flatnonzero(a)
                f = f.copy()
                f[ix] = f[rng.permutation(ix)]
            opera = a & (np.abs(dif) > BANDA) & ((np.sign(dif) * f >= 0) | (np.abs(W) > 1.5 * cv.CAP))     # exceso de peso: no espera
            new = np.where(opera, tgt, W)
            new[~a] = 0.                                    # lo que sale del universo se cierra siempre
            opera &= tgt != 0                               # las cerradas no se reabren al neutralizar
        else:
            sel = tgt != 0
            opera = sel & ((np.abs(dif) > BANDA) | (k == 0))
            new = np.where(opera, tgt, W)
            new[~sel] = 0.
        new = v3.neutraliza(new, opera, sec, b)
        if regla in ("V1", "PLACEBO"):                      # el ajuste neutral no puede dejar pesos por encima de 1,5 veces el tope
            for _ in range(20):
                g = opera & (np.abs(new) > 1.5 * cv.CAP)
                if not g.any():
                    break
                new[g] = np.sign(new[g]) * 1.5 * cv.CAP
                opera = opera & ~g
                new = v3.neutraliza(new, opera, sec, b)
        new = new / max(np.abs(new).sum(), 1.)
        dw = new - W
        bruto, coste = float(new @ r), float(np.abs(dw) @ m["bps"] / 1e4)
        H.append(dict(senal=m["fecha"], mes=m["mes"], bruto=bruto, coste=coste, neto=bruto - coste, rotacion=np.abs(dw).sum() / 2, gross=np.abs(new).sum(),
                      n=int((np.abs(new) > 1e-6).sum()), max_peso=np.abs(new).max(), neto_mercado=abs(new.sum()), beta=abs(float(new @ b)),
                      carga_lenta=float(np.nansum(new * m["lenta"]) / np.abs(new).sum())))
        W = new * (1 + r) / (1 + bruto - coste)
    return pd.DataFrame(H).set_index("mes")


def corre(ks):
    with ProcessPoolExecutor(4, mp_context=get_context("fork")) as ex:
        r = list(ex.map(_uno, ks))
    H = {}
    for (caja, regla, sem, *_), h in r:
        H.setdefault((caja, regla, sem), []).append(h)
    return {k: pd.concat(v).sort_index() for k, v in H.items()}


def _uno(k):
    caja, regla, sem, tramo, baraja = k
    return k, simula(SG[caja][tramo], regla, sem, baraja)


def tareas(cajas, reglas, placebos, baraja=False):
    return [(c, r, s, t, baraja) for r, s in [(r, 0) for r in reglas] + [("PLACEBO", j) for j in range(1, placebos + 1)] for c in cajas for t in range(len(SG[c]))]


# ---------------------------------------------------------------- datos fase A
def panel_a():
    cs = [c for d in TEMAS_A.values() for c in d]
    p = pd.read_parquet(PANEL, columns=["permno", "date", "ret", "split"] + cs, filters=[("date", "<", pd.Timestamp("2012-01-01"))])
    p = p[p.groupby("date").LME.rank(method="first", ascending=False) <= 500].reset_index(drop=True)
    return p, cs


def carga_a():
    p, cs = panel_a()
    z = {}
    for t, d in TEMAS_A.items():
        for c, sg in d.items():
            z[c] = sg * p.groupby("date")[c].transform(p32.rank_gauss)
    T = pd.DataFrame({t: p32.estd(pd.DataFrame({c: z[c] for c in d}).mean(axis=1), p.date) for t, d in TEMAS_A.items()})
    p["todo"] = p32.estd(T.mean(axis=1), p.date)
    p["lenta"] = p32.estd(T.drop(columns="Short-Term Reversal").mean(axis=1), p.date)
    p["rapida"] = T["Short-Term Reversal"]
    p["b"] = 1 + p.groupby("date").Beta.rank(pct=True) - .5
    out = []
    for _, g in p.groupby("split", sort=False):
        P = {c: g.pivot(index="date", columns="permno", values=c) for c in ("todo", "lenta", "rapida", "b", "ret")}
        sec, L = np.full(P["ret"].shape[1], "Todas"), []
        for d in P["ret"].index:
            f = {c: P[c].loc[d].values.astype(float) for c in P}
            v = np.isfinite(f["ret"]) & np.isfinite(f["lenta"])
            L.append(dict(fecha=d, mes=pd.Period(d, "M"), sec=sec, act=v, r=np.nan_to_num(f["ret"]), b=np.where(v, f["b"], 1.), bps=np.full(len(v), COSTE_A * 1e4),
                          todo=f["todo"], lenta=f["lenta"], rapida=f["rapida"]))
        out.append(L)
    SG["CPZ"] = out


# ---------------------------------------------------------------- datos fase B
def punt(x, rapidas):
    q, _ = p32.puntua(x)
    old = p32.TEMAS, p32.CHARS
    try:
        p32.TEMAS = {t: {c: s for c, s in d.items() if c not in rapidas} for t, d in old[0].items()}
        p32.TEMAS = {t: d for t, d in p32.TEMAS.items() if d}
        lenta = p32.puntua(x)[0].composite
        p32.TEMAS = {"Rapida": {c: old[0][p32.TEMA_DE[c]][c] for c in rapidas}}
        rapida = p32.puntua(x)[1]["Rapida"]
    finally:
        p32.TEMAS, p32.CHARS = old
    return q[["ticker", "date", "composite", "beta"]].assign(lenta=lenta.values, rapida=rapida.values)


def carga_b():
    rap = json.loads((RES / "p46_config.json").read_text())["rapidas_B"]
    seg = ref.segmentos()
    for br in BR:
        SG[br] = []
        for nom, x, A, PX, sector, _ in seg:
            q = punt(x if br == "TODOS" else x[x.lista], rap)
            q = q[q.composite.notna()]
            sec, tk, C, V = p39.sec_de(sector, A), A.columns, A.values, A.ffill().values
            fechas = sorted(q.date.unique())
            g, pos, L = dict(list(q.groupby("date"))), A.index.get_indexer(fechas) + 1, []
            for k, d in enumerate(fechas):
                i = pos[k]
                j = pos[k + 1] if k + 1 < len(pos) else len(A) - 1
                if j <= i:
                    break
                y = g[d].set_index("ticker").reindex(tk)
                s = y.composite.values.astype(float)
                act = np.isfinite(s) & np.isfinite(C[i - 1]) & np.isfinite(C[i])
                b = y.beta.values.astype(float).copy()
                for qq in np.unique(sec):
                    mm = sec == qq
                    ok = mm & act & np.isfinite(b)
                    b[mm] = np.where(np.isfinite(b[mm]), b[mm], np.median(b[ok]) if ok.any() else 1.0)
                bps = np.clip(.02 / PX.values[i] * 1e4 + 6, None, 40)
                L.append(dict(fecha=d, mes=pd.Period(d, "M") + 1, sec=sec, act=act, r=np.nan_to_num(V[j] / V[i] - 1), b=np.where(np.isfinite(b), b, 1.), bps=np.where(np.isfinite(bps), bps, 40),
                              todo=s, lenta=y.lenta.values.astype(float), rapida=y.rapida.values.astype(float)))
            SG[br].append(L)


# ---------------------------------------------------------------- etapas
def ac_media(P):
    return float(np.nanmean([P.iloc[k].corr(P.iloc[k - 1], method="spearman") for k in range(1, len(P), 5)]))


def velocidad():
    p, cs = panel_a()
    a = {c: float(np.mean([ac_media(g.pivot(index="date", columns="permno", values=c)) for _, g in p.groupby("split")])) for c in cs}
    seg = ref.segmentos()
    b = {c: float(np.mean([ac_media(x.pivot_table(index="date", columns="ticker", values=c)) for _, x, *_ in seg])) for c in p32.CHARS}
    out = {"umbral": UMBRAL, "autocorr_A": a, "autocorr_B": b, "rapidas_A": [c for c in a if a[c] < UMBRAL], "rapidas_B": [c for c in b if b[c] < UMBRAL]}
    (RES / "p46_config.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print({k: round(v, 2) for k, v in sorted(a.items(), key=lambda t: t[1])}, out["rapidas_A"], out["rapidas_B"])


def humo(que="AB"):
    """Rentabilidades barajadas entre acciones cada mes: comprueba el código y mide el error de la diferencia. Ninguna cifra de rentabilidad es real."""
    if "A" in que:
        t0 = time.time()
        carga_a()
        H = corre(tareas(["CPZ"], ["V0", "LENTA", "V1", "DOS"], 1, True))
        resumen_humo("CPZ", H, t0)
    if "B" in que:
        t0 = time.time()
        carga_b()
        ant = ref.pd.read_csv(RES / "p32_referencia.csv", index_col=0)
        ant.index = pd.PeriodIndex(ant.index, freq="M")
        R = corre([(b, "V0", 0, t, False) for b in BR for t in range(3)])
        print("V0 reproduce p32_referencia, dif. máx.", {b: float((R[(b, "V0", 0)].neto - ant[b]).abs().max()) for b in BR})
        H = corre(tareas(BR, ["V0", "V1"], 1, True))
        for b in BR:
            resumen_humo(b, H, t0)


def resumen_humo(caja, H, t0):
    h0 = H[(caja, "V0", 0)]
    for (c, r, s), h in H.items():
        if c == caja and s < 2:
            d = boot_dif(h.neto.values, h0.neto.values, B=1000) if r != "V0" else (0, 1, 0)
            print(caja, f"{r:8s} meses {len(h)} rotación {h.rotacion.iloc[1:].mean():.3f} coste {h.coste.mean()*12:.4f} bruto {h.gross.mean():.3f} valores {h.n.mean():.0f} "
                  f"máx {h.max_peso.max():.4f} neto {h.neto_mercado.max():.1e} beta {h.beta.max():.1e} carga lenta {h.carga_lenta.mean():.2f} | barajado: Sharpe {p28.met(h.neto)['sharpe']:.2f} error dif {d[2]:.2f}")
    print("segundos", round(time.time() - t0))


def ficha(h, h0, tramos):
    e = {"neto": p28.met(h.neto), "bruto_sin_costes": p28.met(h.bruto), "coste_anual": float(h.coste.mean() * 12), "rotacion": float(h.rotacion.mean()), "gross": float(h.gross.mean()), "valores": float(h.n.mean())}
    m = lambda x, a, z: (x.index >= pd.Period(a, "M")) & (x.index <= pd.Period(z, "M"))  # noqa: E731
    e |= {f"neto {n}": p28.met(h.neto[m(h, a, z)])["sharpe"] for n, (a, z) in tramos.items()}
    if h is not h0:
        o, pv, se = boot_dif(h.neto.values, h0.neto.values)
        o2, pv2, _ = boot_dif(h.bruto.values, h0.bruto.values)
        e |= {"dif_neto": o, "p_neto": pv, "error_dif": se, "dif_sin_costes": o2, "p_sin_costes": pv2, "corr": float(h.neto.corr(h0.neto))}
        e |= {f"dif {n}": e[f"neto {n}"] - p28.met(h0.neto[m(h0, a, z)])["sharpe"] for n, (a, z) in tramos.items()}
    return e


def fase(caja, H, reglas, tramos):
    out = {r: ficha(H[(caja, r, 0)], H[(caja, "V0", 0)], tramos) for r in reglas}
    s = np.array([p28.met(h.neto)["sharpe"] for (c, r, _), h in H.items() if c == caja and r == "PLACEBO"])
    v = out["V1"]["neto"]["sharpe"]
    out["PLACEBO"] = {"n": len(s), "sharpe_medio": float(s.mean()), "sd": float(s.std(ddof=1)), "p_V1_mejor": float((1 + (s >= v).sum()) / (len(s) + 1)),
                      "rotacion": float(np.mean([h.rotacion.mean() for (c, r, _), h in H.items() if c == caja and r == "PLACEBO"]))}
    return out


def fase_a():
    carga_a()
    R = ["V0", "LENTA", "V1", "DOS"]
    H = corre(tareas(["CPZ"], R, N_PLAC))
    out = fase("CPZ", H, R, TRAMOS)
    v = out["V1"]
    c = {"mejora>=0,10": v["dif_neto"] >= .10, "p<0,05": v["p_neto"] < .05, "mejora>0 en 2001-2011": v["dif 2001-2011"] > 0, "mejor que el placebo (p<0,05)": out["PLACEBO"]["p_V1_mejor"] < .05}
    out["filtro"] = {k: bool(x) for k, x in c.items()}
    out["pasa_a_fase_B"] = bool(all(c.values()))
    pd.DataFrame({r: H[("CPZ", r, 0)].neto for r in R}).to_csv(RES / "p46_faseA_series.csv")
    (RES / "p46_faseA.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float))
    print(json.dumps(out, indent=1, ensure_ascii=False, default=float))


def fase_b():
    assert json.loads((RES / "p46_faseA.json").read_text())["pasa_a_fase_B"], "La fase A no supera el filtro: la fase B no se ejecuta"
    carga_b()
    R = ["V0", "V1"]
    H = corre(tareas(BR, R, 19))
    tr = {"2012-2017": ("2012-01", "2018-01"), "2018-2021": ("2018-02", "2021-12"), "2022-2026": ("2022-01", "2026-11")}
    out = {b: fase(b, H, R, tr) for b in BR}
    FF, h = p39.ff_mensual(), H[("TODOS", "V1", 0)]
    out["DSR_V1"] = p28.dsr(h.neto.values, N_PRUEBAS_MUESTRA)
    out["spanning_V1"] = p39.spanning(h.neto, FF)
    v, l = out["TODOS"]["V1"], out["LISTA_DARWINEX"]["V1"]
    out["decision"] = "NO_AYUDA"
    if v["neto"]["sharpe"] >= .30 and v["dif_neto"] >= .10 and l["dif_neto"] > 0:
        out["decision"] = "SUSTITUYE" if v["p_neto"] < .05 else "INDICIO" if v["p_neto"] < .15 else "NO_AYUDA"
    pd.DataFrame({f"{b}_{r}": H[(b, r, 0)].neto for b in BR for r in R}).to_csv(RES / "p46_faseB_series.csv")
    (RES / "p46_faseB.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float))
    print(json.dumps(out, indent=1, ensure_ascii=False, default=float))


if __name__ == "__main__":
    {"velocidad": velocidad, "humo": lambda: humo(sys.argv[2] if len(sys.argv) > 2 else "AB"), "fase_a": fase_a, "fase_b": fase_b}[sys.argv[1]]()
