"""Piloto · paso 50: la MEZCLA de p49 aplicada una sola vez al motor S&P 500 2012-2026.

Nada se reajusta: modelos, libros B1 y B2, theta 0,5, tope 1,5 %, banda 0,05 % y pesos de la mezcla vienen de p49 (sus funciones se importan tal cual).
Modelos: se entrenan solo con CPZ. Reentrenados cada enero con todo lo anterior hasta 2017; desde entonces fijos, porque CPZ acaba en 2016-12.
Traducciones obligadas por los datos (no elegidas por resultado):
  características  equivalentes del motor (MAPA); las que faltan valen 0, el centro del rango
  volatilidad      misma regla de p49 (rango de la varianza de 2 meses y pendiente de los 60 meses anteriores, primero de CPZ y luego del motor)
  beta             la de 252 días del motor, como en p32 (en CPZ solo había rangos)
  historia de B1   hasta 60 meses; en 2012-2014 la que hay desde 2010 (24 meses al empezar), con al menos el 60 % de los meses
  ejecución        cierre del día siguiente a la señal; costes de p32: 0,02 $/acción + 6 pb, máximo 40 pb
Carteras: V0 (p32 de referencia), M, MEZCLA (principal) y V0RES (señal de p32 en los libros de M; descriptiva, no decide).
Etapas: equivalencia | humo | mide. Preregistro: results/p50_preregistro.json.
"""
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p49_residual as n  # noqa: E402
import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

m, p28, RES, boot_dif, alfa = n.m, n.p28, n.RES, n.boot_dif, n.alfa
ref, p39, p32 = m.ref, m.p39, m.p32
p33 = ref.c.p33
BR = ("TODOS", "LISTA_DARWINEX")
MAPA = {"BEME": "be_me", "E2P": "ni_me", "S2P": "sale_me", "CF2P": "ocf_me", "D2P": "eqpo_me", "ROE": "ni_be", "OP": "ope_be", "CF": "ocf_at", "PM": "ebit_sale", "PROF": "gp_at",
        "ROA": "op_at", "CTO": "at_turnover", "r12_2": "ret_12_1", "Rel2High": "prc_highprc_252d", "Investment": "at_gr1", "DPI2A": "capx_gr", "NOA": "noa_at", "OA": "oaccruals_at",
        "AC": "cowc_gr1a", "Lev": "at_be", "C": "cash_at", "Beta": "beta_252d", "IdioVol": "rvol_21d", "Resid_Var": "ivol_252d", "ST_REV": "ret_1_0", "LME": "market_equity"}
assert list(MAPA) == n.C26
A0, A1 = 2012, 2017                          # primer y último reentrenamiento
P49 = json.loads((RES / "p49_resultado.json").read_text())
THETA, PESO_V0 = {"M": P49["theta"]["M"], "V0RES": P49["theta"]["V0RES"]}, P49["peso_V0_en_mezcla"]
N_PRUEBAS, N_CON_EXPLORACION = 29, 99
E, MOD = {}, {}


# ---------------------------------------------------------------- modelos (solo CPZ)
def ajusta(t):
    """Igual que p49.entrena, pero devuelve el modelo."""
    nom, a = t
    ju, libro = n.D["usa"]["26"], n.MODELOS[nom][0]
    tr = [q for q in n.D["L"] if q["fecha"].year < a and libro in q["y"]]
    X, y = np.vstack([q["X"][:, ju] for q in tr]), np.concatenate([q["y"][libro] for q in tr])
    w = np.concatenate([np.full(len(q["r"]), 1000 / len(q["r"]), "float32") for q in tr])
    XtW = X.T * w
    b = np.linalg.solve((XtW @ X).astype(float) + n.RIDGE * w.sum() * np.eye(X.shape[1]), (XtW @ y).astype(float))
    return t, b, lgb.train(n.LGB, lgb.Dataset(X, y, weight=w), n.ARBOLES).model_to_string()


def predice(nom, a, X):
    est = lambda v: (v - v.mean()) / v.std()  # noqa: E731
    b, g = MOD[(nom, a)]
    return est(est(X @ b) + est(g.predict(X, num_threads=1)))


def entrena_cpz(baraja=None):
    n.Y1 = 2016
    n.carga(baraja)
    n.prepara()
    assert n.D["L"][-1]["fecha"].year == 2016
    with ProcessPoolExecutor(4, mp_context=get_context("fork")) as ex:
        for t, b, g in ex.map(ajusta, [(x, a) for a in range(A1, A0 - 1, -1) for x in ("M1", "M2")]):
            MOD[t] = b, lgb.Booster(model_str=g)
    j = n.D["cols"].index("Variance")
    E["S"] = {pd.Period(q["fecha"], "M"): suma(q["X"][:, j].astype(float), q["r"]) for q in n.D["L"] if q["mes"] < pd.Period("2012-02", "M")}


def suma(x, r):
    y = np.log(np.abs(r - r.mean()) + .002)
    return np.array([len(x), x.sum(), y.sum(), x @ x, x @ y])


# ---------------------------------------------------------------- motor 2012-2026
def motor(br, altera=None, baraja=None):
    """Lista de segmentos; cada uno, lista de meses con las mismas claves que usa p49. altera: fecha desde la que los precios se inventan."""
    S, out, g = dict(E["S"]), [], np.random.default_rng([n.SEED, 5])
    P = ref.puntuaciones(br)
    for nom, x, A, PX, sector, _ in ref.segmentos():
        x = (x if br == "TODOS" else x[x.lista]).merge(P[P.seg == nom][["ticker", "date", "composite"]], on=["ticker", "date"], how="left", validate="1:1")
        x = x[x.composite.notna()]
        if altera is not None:
            A = A.copy()
            k = A.index > altera
            A.loc[k] = A.loc[k] * np.exp(np.cumsum(g.normal(0, .02, (k.sum(), A.shape[1])), 0))
        C, V, tk = A.values, A.ffill().values, A.columns
        sec = p39.sec_de(sector, A)
        fin = pd.Series(np.arange(len(A)), A.index).groupby(A.index.to_period("M")).max()          # última sesión de cada mes
        fin = fin[fin.index <= pd.Period(x.date.max(), "M") + 1]
        RM = np.full((len(fin), A.shape[1]), np.nan)
        RM[1:] = C[fin.values[1:]] / C[fin.values[:-1]] - 1                                            # rentabilidad mensual hasta el cierre de cada mes
        dia = A.pct_change(fill_method=None).values
        fechas = sorted(x.date.unique())
        pos, gr, L = A.index.get_indexer(fechas) + 1, dict(list(x.groupby("date"))), []
        for k, d in enumerate(fechas):
            i, j = pos[k], pos[k + 1] if k + 1 < len(pos) else len(A) - 1
            if j <= i:
                break
            y = gr[d]
            col = tk.get_indexer(y.ticker.values)
            y, col = y[np.isfinite(C[i - 1, col]) & np.isfinite(C[i, col])], col[np.isfinite(C[i - 1, col]) & np.isfinite(C[i, col])]
            X = np.column_stack([p32.rank_gauss(y[c]).fillna(0).values for c in MAPA.values()]).astype("float32")
            v2 = pd.Series(np.nanvar(dia[i - 42:i][:, col], axis=0)).fillna(np.nanmedian(np.nanvar(dia[i - 42:i][:, col], axis=0)))
            xv = p32.rank_gauss(v2).values
            mes = pd.Period(d, "M") + 1
            n60, sx, sy, sxx, sxy = sum(S[mes - h] for h in range(1, n.VENTANA + 1))
            b = y.beta_252d.values.astype(float)
            for u in np.unique(sec[col]):
                mm = sec[col] == u
                b[mm] = np.where(np.isfinite(b[mm]), b[mm], np.nanmedian(b[mm]) if np.isfinite(b[mm]).any() else 1.)
            r = np.nan_to_num(V[j, col] / V[i, col] - 1)
            if baraja is not None:
                r = r[np.random.default_rng([n.SEED, baraja, k]).permutation(len(r))]
            f = fin.index.get_loc(pd.Period(d, "M"))
            assert fin.values[f] == i - 1
            q = dict(fecha=d, mes=mes, col=col, X=X, inv=np.ones(len(col), bool), b=b, r=r, sec=sec[col], vol=np.exp((sxy - sx * sy / n60) / (sxx - sx * sx / n60) * xv),
                     bps=np.nan_to_num(np.clip(.02 / PX.values[i, col] * 1e4 + 6, None, 40), nan=40.), N=len(tk), H=RM[max(1, f - n.VENTANA + 1):f + 1])
            bpsv = np.clip(.02 / PX.values[i] * 1e4 + 6, None, 40)
            q["bps_todas"] = np.where(np.isfinite(bpsv), bpsv, 40.)
            a = min(mes.year, A1)
            q["s"] = {"todo": y.composite.values.astype(float), "M1": predice("M1", a, X), "M2": predice("M2", a, X)}
            L.append(q)
            if mes not in S:                                                 # pendiente de volatilidad: rentabilidad de señal a señal, conocida en la señal siguiente
                rs = V[fin.values[f + 1], col] / V[i - 1, col] - 1 if f + 1 < len(fin) else r
                S[mes] = suma(xv, np.nan_to_num(rs))
        out.append(L)
    return out


def libros(q):
    """Cargas con la función de p49; la ventana es la historia que haya, hasta 60 meses."""
    T = len(q["H"])
    n.VENTANA, n.MIN_OBS = T, int(np.ceil(.6 * T))
    n.D.update(L=[None] * T + [q], R=q["H"], usa={"26": list(range(26))})
    return n.factores(T)


def cartera(t):
    """Motor de p49.simula con coste por acción."""
    br, k, brazo = t
    L, th = E[br][k], THETA[brazo]
    W, H = np.zeros(L[0]["N"]), []
    for q in L:
        ix, w = n.objetivo(q, brazo)
        N, col = q["N"], q["col"]
        tgt, act, r = np.zeros(N), np.zeros(N, bool), np.zeros(N)
        tgt[col[ix]], act[col[ix]], r[col] = w, True, q["r"]
        p = tgt if not H else W + th * (tgt - W)
        op = act & ((np.abs(p - W) > n.BANDA) | (not H))
        new = np.where(op, p, W)
        new[~act] = 0.
        A = np.zeros((N, 2))
        A[col] = q["G"]["B0"]
        new[op] -= A[op] @ np.linalg.solve(A[op].T @ A[op], A.T @ new)
        new /= max(np.abs(new).sum(), 1.)
        dw, bruto = np.abs(new - W), float(new @ r)
        c = float(dw @ q["bps_todas"]) / 1e4
        H.append(dict(mes=q["mes"], bruto=bruto, coste=c, neto=bruto - c, rotacion=dw.sum() / 2, gross=np.abs(new).sum(), n=int((np.abs(new) > 1e-6).sum()), max_peso=np.abs(new).max(),
                      neto_mercado=abs(new.sum()), beta=abs(float(new @ A[:, 1])), max_sector=max(abs(new[col][q["sec"] == u].sum()) for u in np.unique(q["sec"]))))
        W = new * (1 + r) / (1 + bruto - c)
    return t, pd.DataFrame(H).set_index("mes")


def prepara(altera=None, baraja=None, brs=BR):
    for br in brs:
        E[br] = motor(br, altera, baraja)
        for L in E[br]:
            for q in L:
                q["G"], q["y"] = libros(q)


def corre():
    with ProcessPoolExecutor(4, mp_context=get_context("fork")) as ex:
        r = list(ex.map(cartera, [(b, k, z) for b in BR for k in range(3) for z in THETA]))
    H = {}
    for (b, k, z), h in r:
        H.setdefault((b, z), []).append(h)
    H = {k: pd.concat(v) for k, v in H.items()}
    c = ["bruto", "coste", "neto", "rotacion"]
    for b in BR:
        P, o = ref.puntuaciones(b), []
        for nom, x, A, PX, sector, _ in ref.segmentos():
            o.append(p33.simula(A, PX, p39.sec_de(sector, A), P[P.seg == nom][["ticker", "date", "composite", "beta"]].dropna(subset=["composite"])))
        v = H[(b, "V0")] = pd.concat(o)
        assert v.index.equals(H[(b, "M")].index)
        H[(b, "MEZCLA")] = PESO_V0 * v[c] + (1 - PESO_V0) * H[(b, "M")][c]
    return H


def resumen(H):
    out = {"peso_V0": PESO_V0, "theta": THETA}
    tr = {"2012-2016": (2012, 2016), "2017-2021": (2017, 2021), "2022-2026": (2022, 2026)}
    for b in BR:
        v = H[(b, "V0")]
        for z in ("V0", "M", "MEZCLA", "V0RES"):
            h = H[(b, z)]
            e = {"neto": p28.met(h.neto), "sin_costes": p28.met(h.bruto), "coste_anual": float(h.coste.mean() * 12), "rotacion": float(h.rotacion.mean())}
            e |= {f"neto {k}": p28.met(h.neto[(h.index.year >= a) & (h.index.year <= c)])["sharpe"] for k, (a, c) in tr.items()}
            if z != "V0":
                o, pv, se = boot_dif(h.neto.values, v.neto.values)
                e["frente a V0"] = {"dif": o, "p": pv, "error": se, "corr": float(h.neto.corr(v.neto))} | alfa(h.neto.values, v.neto.values)
            out.setdefault(b, {})[z] = e
    T, Q = out["TODOS"], out["LISTA_DARWINEX"]
    sm, t = T["MEZCLA"]["neto"]["sharpe"], T["M"]["frente a V0"]["t"]
    mejora = T["MEZCLA"]["frente a V0"]["dif"] > 0 and Q["MEZCLA"]["frente a V0"]["dif"] > 0
    out["DSR_MEZCLA"] = {str(k): p28.dsr(H[("TODOS", "MEZCLA")].neto.values, k) for k in (N_PRUEBAS, N_CON_EXPLORACION)}
    out["condiciones"] = {"MEZCLA mejora a V0 en los dos universos": bool(mejora), "Sharpe neto MEZCLA (TODOS)": sm, "Sharpe neto MEZCLA (LISTA)": Q["MEZCLA"]["neto"]["sharpe"], "t alfa neta de M sobre V0": t}
    out["decision"] = "FUERTE" if mejora and sm >= .6 and t >= 2 else "INDICIO" if mejora and sm >= .3 and t >= 1 else "NO_AYUDA"
    return out


# ---------------------------------------------------------------- etapas
def equivalencia():
    """¿Miden lo mismo las 26 características en las dos bases? Compara su matriz de correlaciones en 2012-2016. No usa rentabilidades futuras."""
    p = pd.read_parquet(m.PANEL, columns=["permno", "date"] + n.C26, filters=[("date", ">=", pd.Timestamp("2012-02-01"))])
    p = p[p.groupby("date").LME.rank(ascending=False) <= n.N_INVIERTE]
    x = pd.concat([s[1] for s in ref.segmentos()])
    x = x[x.date < "2016-12-01"]
    a = p.groupby("date")[n.C26].rank(pct=True).corr()
    b = x.groupby("date")[list(MAPA.values())].rank(pct=True).corr()
    b.index = b.columns = n.C26
    o = {c: float(a[c].drop(c).corr(b[c].drop(c))) for c in n.C26}
    print("parecido del perfil de correlaciones", {k: round(v, 2) for k, v in sorted(o.items(), key=lambda t: t[1])})
    (RES / "p50_equivalencia.json").write_text(json.dumps({"parecido_perfil": o, "global": float(np.corrcoef(a.values[np.triu_indices(26, 1)], b.values[np.triu_indices(26, 1)])[0, 1])}, indent=1))
    print("global", round(float(np.corrcoef(a.values[np.triu_indices(26, 1)], b.values[np.triu_indices(26, 1)])[0, 1]), 3))


def humo():
    t0 = time.time()
    entrena_cpz(1)
    D0 = dict(n.D)
    _, P = n.entrena(("M1", 2014))                               # mismo modelo que p49
    print("modelos", round(time.time() - t0), "s | igual que p49, dif. máx.", max(float(np.abs(v - predice("M1", 2014, D0["L"][k]["X"][:, D0["usa"]["26"]])).max()) for k, v in P.items()))
    prepara(baraja=1)
    L = [q for s in E["TODOS"] for q in s]
    print("meses", len(L), L[0]["mes"], L[-1]["mes"], "| acciones", round(np.mean([len(q["r"]) for q in L])), "| historia", len(L[0]["H"]), "a", max(len(q["H"]) for q in L),
          "| factores B1", round(np.mean([q["G"]["B1"].shape[1] - 2 for q in L]), 1), "B2", round(np.mean([q["G"]["B2"].shape[1] - 2 for q in L]), 1))
    H = corre()
    r = pd.read_csv(RES / "p32_referencia.csv", index_col=0)
    print("V0 reproduce p32_referencia, dif. máx.", {b: float(np.abs(H[(b, "V0")].neto.values - r[b].values).max()) for b in BR})
    for b in BR:                                                # V0 con las rentabilidades reales ya es conocido; aquí solo se miran los brazos nuevos barajados
        for z in THETA:
            h = H[(b, z)]
            print(f"{b:15s}{z:6s} rot {h.rotacion.mean():.3f} coste {h.coste.mean() * 12:.4f} gross {h.gross.mean():.3f} n {h.n.mean():.0f} máx {h.max_peso.max():.4f} neto {h.neto_mercado.max():.1e} beta {h.beta.max():.1e} "
                  f"sector {h.max_sector.max():.3f} | barajado: Sharpe bruto {p28.met(h.bruto)['sharpe']:.2f} vol {h.bruto.std() * 12 ** .5:.4f} error dif {boot_dif(h.bruto.values, H[(b, 'V0')].bruto.values, B=1000)[2]:.2f}")
    q = H[("TODOS", "MEZCLA")]
    print("MEZCLA barajada frente a V0: error dif", round(boot_dif(q.neto.values, H[("TODOS", "V0")].neto.values, B=1000)[2], 2), "| resumen ok, claves", len(resumen(H)))
    corte = pd.Timestamp("2019-06-28")
    viejo = {q["mes"]: {z: n.objetivo(q, z)[1] for z in THETA} for q in E["TODOS"][1] if q["fecha"] <= corte}
    prepara(altera=corte, brs=("TODOS",))
    print("información futura, dif. máx.", max(float(np.abs(n.objetivo(q, z)[1] - viejo[q["mes"]][z]).max()) for q in E["TODOS"][1] if q["mes"] in viejo for z in THETA), "meses", len(viejo), "| s", round(time.time() - t0))


def mide():
    pre = json.loads((RES / "p50_preregistro.json").read_text())
    for f, h in pre["codigo"].items():
        assert hashlib.sha256((RES.parent / f).read_bytes()).hexdigest() == h, f"cambió {f}"
    assert not (RES / "p50_resultado.json").exists(), "p50 es una única ejecución"
    entrena_cpz()
    prepara()
    H = corre()
    out = resumen(H)
    IC = {z: np.array([pd.Series(q["s"][z]).corr(pd.Series(q["y"]["B1"]), method="spearman") for s in E["TODOS"] for q in s]) for z in ("todo", "M1", "M2")}
    out["IC_residual_B1"] = {k: {"media": float(v.mean()), "t": float(v.mean() / v.std(ddof=1) * len(v) ** .5)} for k, v in IC.items()}
    out["motor"] = {b: {z: {k: float(H[(b, z)][k].max()) for k in ("max_peso", "beta", "max_sector")} for z in THETA} for b in BR}
    out["spanning_MEZCLA"] = p39.spanning(H[("TODOS", "MEZCLA")].neto, p39.ff_mensual())
    pd.DataFrame({f"{b}_{z}": h.neto for (b, z), h in H.items()}).to_csv(RES / "p50_series.csv")
    (RES / "p50_resultado.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float))
    print(json.dumps(out, indent=1, ensure_ascii=False, default=float))


if __name__ == "__main__":
    {"equivalencia": equivalencia, "humo": humo, "mide": mide}[sys.argv[1]]()
