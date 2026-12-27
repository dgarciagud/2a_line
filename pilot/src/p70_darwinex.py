"""Piloto · paso 70: LightGBM con optimizador (peldaño final de p69) en la lista real de Darwinex, tenencias 2020-07..2026-11. Una sola ejecución.

Modelo, objetivo, optimizador, riesgo, límites, gamma y kappa: los de p69/p68, importados sin cambios. Se reentrena cada enero con todo lo anterior:
  hasta 2016-12        CPZ, las 800 más negociadas (como p69)
  2017-01..2020-06     S&P 500 con miembros históricos (sin sesgo de lista)
  desde 2020-07        la lista de Darwinex que se puede operar cada mes
Características: p70_carac.py. Operables cada mes: en la lista oficial, corto permitido, sin ARCC ni empresas sin cuentas en la SEC, un año de precios, volumen mediano de 63 días >= 20 M$ y precio >= 5 $.
Señal al cierre del último día del mes; compra al cierre del día siguiente. Coste por acción: 0,02 $/acción + 6 pb si está en el S&P 500 ese mes, 12 pb si no; máximo 40 pb.
Para entrenar y para el riesgo se usa la rentabilidad de cierre a cierre de mes (conocida en la señal siguiente); para la cartera, la de ejecución.
  M4_OPT PRINCIPAL     descriptivas: M0_OPT (partes iguales + optimizador), M4_REGLA, M0_REGLA (regla de p67)
Etapas: humo semilla prima | futuro | mide. Preregistro: results/p70_preregistro.json."""
import hashlib
import json
import pickle
import sys
import time
from multiprocessing import get_context
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p69_escalera as p  # noqa: E402
import p32_referencia_v2 as ref  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

n, a, b, d2, p28, RES, resid = p.n, p.a, p.b, p.b.d2, p.p28, p.RES, p.resid
O = RES.parent / "data/processed/p70"
INI, FIN = pd.Period("2020-07", "M"), pd.Period("2026-11", "M")
a.F, a.Y1, b.Y1, p.Y1 = O / "volumen.parquet", 2016, 2026, 2026
p.GR.pop("500", None)
V = {"M4_OPT": ("M4", True), "M0_OPT": ("M0", True), "M4_REGLA": ("M4", False), "M0_REGLA": ("M0", False)}
CTX = get_context("fork")
CORTO_PRESTAMO = .005                                                    # sensibilidad: 0,5 % anual sobre los cortos


def operables(x, PX, VOL):
    """Marca de operable cada mes, solo con datos hasta la señal."""
    u = pd.read_csv(RES / "p65_universo_darwinex.csv").set_index("ticker")
    adv, his = (PX * VOL).rolling(63, min_periods=50).median(), PX.notna().rolling(252, min_periods=1).sum()
    f, c = PX.index.get_indexer(x.date), PX.columns.get_indexer(x.ticker)
    ok = x.ticker.map(u.corto_permitido).astype(bool).values & (x.ticker != "ARCC").values & x.LME.notna().values & x.S2P.notna().values | False
    return ok & (his.values[f, c] >= 240) & (adv.values[f, c] >= 20e6) & (PX.values[f, c] >= 5)


def meses(x, A, PX, off, l0, sp=None, lista=False):
    """Meses con las mismas claves que p67.carga; r = de señal a señal (aprender y riesgo), rx = de ejecución a ejecución (cartera)."""
    cols, W = n.D["cols"], A.ffill().values
    fechas = sorted(x.date.unique()); out = []
    fin = pd.Series(np.arange(len(A)), A.index).groupby(A.index.to_period("M")).max()
    for d in fechas:
        mes = pd.Period(d, "M") + 1
        if mes not in fin.index or mes > FIN:
            continue
        g = x[x.date == d]
        i, j = A.index.get_loc(d), int(fin[mes])
        c = A.columns.get_indexer(g.ticker)
        k = np.isfinite(A.values[i, c]); g, c = g[k], c[k]
        X = np.zeros((len(g), len(cols)), "float32")
        for z in n.C26 + ["Variance"]:
            X[:, cols.index(z)] = n.m.p32.rank_gauss(g[z]).fillna(0).values
        X26 = X[:, [cols.index(z) for z in n.C26]].astype(float)
        be = 1 + pd.Series(X[:, cols.index("Beta")]).rank(pct=True).values - .5
        r = np.nan_to_num(W[j, c] / W[i, c] - 1)
        q = dict(fecha=mes.to_timestamp("M"), mes=mes, col=off + c, X=X, X26=X26, r=r, b=be, G={"B0": np.column_stack([np.ones(len(g)), be])}, U={"AMPLIA": np.ones(len(g), bool), "IGUAL": np.ones(len(g), bool)}, c=np.full(len(g), a.CARO), s={"x": X26 @ l0})
        if lista:
            e, s = i + 1, min(j + 1, len(A) - 1)
            q["rx"] = np.nan_to_num(W[s, c] / W[e, c] - 1)
            q["c"] = np.nan_to_num(np.clip(.02 / PX.values[e, c] + np.where([(t, pd.Period(d, "M")) in sp for t in g.ticker], 6e-4, 12e-4), None, 4e-3), nan=4e-3)
            q["tk"], q["beta_real"], q["sp"] = g.ticker.values, g.beta_252d.values, np.array([(t, pd.Period(d, "M")) in sp for t in g.ticker])
        out.append(q)
    return out


def carga(signos=None, prima=0., altera=None):
    a.carga(None)
    L = n.D["L"]
    q = L[300]
    l0 = np.linalg.lstsq(q["X26"], q["s"]["x"], rcond=None)[0]
    N0 = n.D["R"].shape[1]
    A, PX, VOL, *_ = pickle.loads((O / "precios.pkl").read_bytes())
    if altera is not None:                                               # futuro inventado, para comprobar que no se usa
        g = np.random.default_rng(3); k = A.index > altera
        A = A.copy(); A.loc[k] = A.loc[k] * np.exp(np.cumsum(g.normal(0, .02, (k.sum(), A.shape[1])), 0))
    M = pd.read_parquet(p.n.m.ref.c.p36.MEMB).dropna(subset=["ticker"])
    sp = set(zip(M.ticker, M.fecha.dt.to_period("M")))
    s = pd.read_parquet(O / "carac_sp.parquet"); off = N0
    for seg in ref.segmentos()[:2]:
        y = s[(s.seg == seg[0]) & (s.date >= "2016-12-01")]
        L += meses(y, seg[2], seg[3], off, l0); off += seg[2].shape[1]
    x = pd.read_parquet(O / "carac_lista.parquet").merge(pd.read_parquet(O / "panel.parquet", columns=["ticker", "date", "beta_252d"]), on=["ticker", "date"])
    x = x[(x.date >= "2020-06-01")].reset_index(drop=True)
    x = x[operables(x, PX, VOL)]
    n.D["off"], n.D["tickers"] = off, list(A.columns)
    L += meses(x, A, PX, off, l0, sp, True)
    n.D["R"] = np.empty((len(L), off + A.shape[1]))
    assert [q["mes"] for q in L] == list(pd.period_range(L[0]["mes"], FIN, freq="M"))
    if signos is not None:
        g = np.random.default_rng([n.SEED, signos])
        for q in L:
            e = g.choice([-1., 1.])
            for k in ("r", "rx"):
                if k in q:
                    q[k] = (q[k] - q[k].mean()) * e
        n.vols()
        for q in L:
            for k in ("r", "rx"):
                if k in q:
                    q[k] = q[k] + prima * q["vol"] * (q["s"]["x"] - q["s"]["x"].mean()) / q["s"]["x"].std()
    n.vols()


def aprende(desde=None):
    p.monta()
    with CTX.Pool(4) as po:
        for (g, m, y), o, _ in po.imap_unordered(p.predice, [("800", "M4", y) for y in range(p.Y1, (desde or p.Y0) - 1, -1)]):
            p.PRE.setdefault((g, m), {}).update({k: x / x.std() if x.std() > 0 else x for k, x in o.items()})


def simula(v):
    m, opt = V[v]
    p.prepara(f"800_{m}")
    N = n.D["R"].shape[1]
    n.BRAZOS["x"] = (("B0", "x"),)
    W, H, cu, pos = np.zeros(N), [], np.full(N, 4e-3), {}
    for k, q in enumerate(n.D["L"]):
        if q["mes"] < INI:
            continue
        o = q["o"]; co, w0, c = o["col"], W[o["col"]], q["c"]; inf = None
        if opt:
            B, d = d2.riesgo(k, "CARACT")
            w, inf = d2.optimiza(o["alfa"], B, d, o["G"], w0, b.GAMMA, b.KAPPA * c)
            w = np.where(np.abs(w - w0) < n.BANDA / 10, w0, w)
        else:
            q["inv"], q["s"] = np.ones(len(co), bool), {"x": p.PRE[("800", m)][k]}
            w = n.objetivo(q, "x")[1]
            w = np.where((np.abs(w - w0) > n.BANDA) | (not H), w, w0)
        w = w - o["G"] @ np.linalg.solve(o["G"].T @ o["G"], o["G"].T @ w)
        w /= max(np.abs(w).sum(), 1.)
        new, r = np.zeros(N), np.zeros(N)
        new[co], r[co] = w, q["rx"]
        cu[co] = c
        dw = np.abs(new - W)
        bruto, coste = float(w @ q["rx"]), float(dw @ cu)
        H.append(dict(mes=q["mes"], bruto=bruto, neto=bruto - coste, coste=coste, rotacion=dw.sum() / 2, gross=np.abs(w).sum(), n=int((np.abs(w) > 1e-5).sum()), max_peso=np.abs(w).max(), cortos=float(-w[w < 0].sum()), beta_real=float(np.nansum(w * q["beta_real"])),
                      fuera_sp=float(np.abs(w[~q["sp"]]).sum()), neutral=np.abs(o["G"].T @ w).max(), mal=inf is not None and inf.status_val != 1, empresas=len(co), ic=p.ic(p.PRE[("800", m)][k], o["y"])))
        pos[str(q["mes"])] = dict(zip(q["tk"][np.abs(w) > 1e-5], w[np.abs(w) > 1e-5].round(6)))
        W = new * (1 + r) / (1 + bruto - coste)
    return v, pd.DataFrame(H).set_index("mes"), pos


def corre():
    b.INI = 2020
    with CTX.Pool(4) as po:
        return po.map(simula, V, chunksize=1)


def resumen(H):
    sh = lambda x: float(p28.met(x)["sharpe"])  # noqa: E731
    T = {"todo": (INI, FIN), "2020-07..2023-08": (INI, pd.Period("2023-08", "M")), "2023-09..2026-11": (pd.Period("2023-09", "M"), FIN)}
    out = {"carteras": {}, "difs": {}}
    for v, h in H.items():
        out["carteras"][v] = {f"neto {k}": sh(h.neto[slice(*z)]) for k, z in T.items()} | {"bruto": sh(h.bruto), "costes x2": sh(h.bruto - 2 * h.coste), "con préstamo 0,5 %": sh(h.neto - h.cortos * CORTO_PRESTAMO / 12), "t_NW6": float(p28.met(h.neto)["t_NW6"]), "rent_neta_anual": float(h.neto.mean() * 12), "vol": float(h.neto.std() * 12 ** .5),
                                 "coste_anual": float(h.coste.mean() * 12), "rotacion": float(h.rotacion.mean()), "gross": float(h.gross.mean()), "acciones": float(h.n.mean()), "beta_real": float(h.beta_real.abs().mean()), "meses_positivos": float((h.neto > 0).mean()), "peor_mes": float(h.neto.min()),
                                 "caida_maxima": float(((1 + h.neto).cumprod() / (1 + h.neto).cumprod().cummax() - 1).min()), "IC": float(h.ic.mean()), "t_IC": float(p28.nw_t(h.ic.values)), "DSR_N30": float(p28.dsr(h.neto.values, 30))}
    for x, y in (("M4_OPT", "M0_OPT"), ("M4_OPT", "M4_REGLA"), ("M0_OPT", "M0_REGLA"), ("M4_REGLA", "M0_REGLA")):
        out["difs"][f"{x} - {y}"] = dict(zip(("dif", "p", "error"), map(float, p.boot_dif(H[x].neto.values, H[y].neto.values))))
    e = out["carteras"]["M4_OPT"]
    f = {"Sharpe neto >= 0,60": e["neto todo"] >= .6, "positivo en las dos mitades": min(e["neto 2020-07..2023-08"], e["neto 2023-09..2026-11"]) > 0, "Sharpe >= 0,30 con el doble de costes": e["costes x2"] >= .3}
    out["filtro"] = {k: bool(x) for k, x in f.items()}
    out["decision"] = "PASA" if all(f.values()) else "INDICIO" if e["neto todo"] >= .3 and f["positivo en las dos mitades"] else "NO_PASA"
    return out


def humo(sem=1, prima=0.):
    t0 = time.time(); carga(int(sem), float(prima)); aprende()
    R = corre(); H = {v: h for v, h, _ in R}; o = resumen(H)
    print("==", sem, prima, "meses", len(H["M4_OPT"]), "empresas", H["M4_OPT"].empresas.iloc[[0, 24, 48, -1]].tolist(), o["decision"])
    for v, e in o["carteras"].items():
        h = H[v]; print(f"{v:9s} neto {e['neto todo']:.2f} bruto {e['bruto']:.2f} x2 {e['costes x2']:.2f} rot {e['rotacion']:.2f} coste {e['coste_anual']:.4f} vol {e['vol']:.3f} gross {e['gross']:.2f} n {e['acciones']:.0f} máx {h.max_peso.max():.4f} beta real {e['beta_real']:.3f} fuera S&P {h.fuera_sp.mean():.2f} neutral {h.neutral.max():.0e} mal {h.mal.sum()} IC {e['IC']:.4f}")
    print("errores", {k: round(x["error"], 2) for k, x in o["difs"].items()}, "s", round(time.time() - t0))


def futuro():
    """Precios inventados tras la compra del 3 de julio de 2023 (señal del 30 de junio): los pesos hasta esa compra no pueden cambiar."""
    S = []
    for alt in (None, pd.Timestamp("2023-07-03")):
        p.PRE.clear(); carga(1 if alt is None else 1, 0., alt); 
        S.append(None)
        aprende(2015); p.PRE[("800", "M4")] |= {k: p.PRE[("800", "M0")][k] for k, q in enumerate(n.D["L"]) if 1977 <= q["fecha"].year < 2015}
        S[-1] = simula("M4_OPT")[2] if b.__setattr__("INI", 2020) is None else None
    x, y = S; c = [m for m in x if m <= "2023-07"]
    print("información futura, dif. máx. de pesos hasta 2023-07:", max(abs(x[m].get(t, 0) - y[m].get(t, 0)) for m in c for t in set(x[m]) | set(y[m])), "meses", len(c), "| después:", round(max(abs(x[m].get(t, 0) - y[m].get(t, 0)) for m in x if m > "2023-08" for t in set(x[m]) | set(y[m])), 4))


def mide():
    pre = json.loads((RES / "p70_preregistro.json").read_text())
    for f, h in (pre["codigo"] | pre["datos_sha256"]).items():
        assert hashlib.sha256((RES.parent / f).read_bytes()).hexdigest() == h, f"cambió {f}"
    assert not (RES / "p70_resultado.json").exists(), "p70 es una única ejecución"
    carga(); aprende()
    R = corre(); H = {v: h for v, h, _ in R}
    o = resumen(H)
    pd.concat(H, axis=1).to_csv(RES / "p70_series.csv")
    (O / "posiciones.json").write_text(json.dumps({v: q for v, _, q in R}))
    (RES / "p70_resultado.json").write_text(json.dumps(o, indent=1, ensure_ascii=False))
    print(json.dumps(o, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    {"humo": humo, "futuro": futuro, "mide": mide}[sys.argv[1]](*sys.argv[2:])
