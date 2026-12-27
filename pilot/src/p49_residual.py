"""Piloto · paso 49: predecir el retorno residual y promediar dos carteras neutrales a factores (idea de los primeros de la competición JKP).

Datos: CPZ mensual. Se aprende con las 1.000 mayores empresas y se invierte en las 500 mayores.
Libros (neutralidad G; el objetivo del modelo es el retorno estandarizado que queda tras quitar G):
  B1  [1, beta, factores estadísticos de los 60 meses anteriores]
  B2  [1, beta, componentes principales de las características del mes]
  Número de factores: autovalores por encima del límite de Marchenko-Pastur. No se ajusta.
Modelo de cada libro: media de ridge y LightGBM, reentrenado cada enero con todo lo anterior.
Brazos:
  V0      p32 llevado a CPZ (motor de p46)
  V0RES   puntuación de V0 en las carteras B1+B2: solo cambia la construcción
  BRUTO   mismos modelos, con objetivo neutral solo a mercado y beta, cartera [1, beta]: el aprendizaje sin residualizar
  M       PRINCIPAL: B1+B2 con las 26 características que también existen en el motor 2012-2026
  M46     como M con las 46 características de CPZ (descriptivo: valor de la amplitud)
  MSINREV como M sin las reversiones a un mes (descriptivo: peso del rebote en el mismo cierre)
  MEZCLA  V0 y M a igual riesgo (pesos por la volatilidad de 1977-1986, suman 1): la cartera que se usaría
Ritmo de ajuste theta (fracción del camino al objetivo cada mes): se elige para cada brazo en 1977-1986 y se fija. Decisión: 1987-2011.
Etapas: humo | prueba | mide. Preregistro: results/p49_preregistro.json.
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p46_velocidad as m  # noqa: E402
from p45_riesgo import boot_dif  # noqa: E402

p28, RES = m.p28, m.RES
ENLACES = m.PANEL.parent / "firm_links.parquet"
C26 = ["BEME", "E2P", "S2P", "CF2P", "D2P", "ROE", "OP", "CF", "PM", "PROF", "ROA", "CTO", "r12_2", "Rel2High", "Investment", "DPI2A", "NOA", "OA", "AC", "Lev", "C", "Beta",
       "IdioVol", "Resid_Var", "ST_REV", "LME"]
REVERSION = ["ST_REV", "r2_1"]
N_APRENDE, N_INVIERTE, VENTANA, MIN_OBS, CAP, BANDA, SEED = 1000, 500, 60, 36, .015, .0005, 20261223
Y0, Y1, YD = 1977, 2011, 1987                 # primera predicción, último año, primer año de decisión
THETAS = (.25, .5, 1.)
COSTE = .0010
LGB = dict(objective="regression", learning_rate=.03, num_leaves=8, max_depth=3, min_child_samples=2000, subsample=.5, subsample_freq=1, colsample_bytree=.5, reg_lambda=10,
           verbose=-1, n_jobs=1, seed=1, deterministic=True, force_row_wise=True)
ARBOLES, RIDGE = 300, .02
MODELOS = {"BRUTO": ("B0", "26"), "M1": ("B1", "26"), "M2": ("B2", "26"), "M46_1": ("B1", "46"), "M46_2": ("B2", "46"), "MSR_1": ("B1", "SR"), "MSR_2": ("B2", "SR")}
BRAZOS = {"V0RES": (("B1", "todo"), ("B2", "todo")), "BRUTO": (("B0", "BRUTO"),), "M": (("B1", "M1"), ("B2", "M2")), "M46": (("B1", "M46_1"), ("B2", "M46_2")),
          "MSINREV": (("B1", "MSR_1"), ("B2", "MSR_2"))}
D = {}


# ---------------------------------------------------------------- datos
def gauss(p, c):
    return p.groupby("date")[c].transform(m.p32.rank_gauss).astype("float32")


def carga(baraja=None):
    """Lista de meses con matrices; baraja: rentabilidades permutadas entre acciones dentro de cada mes (nada real)."""
    todas = [c for c in pd.read_parquet(m.PANEL, filters=[("date", "==", pd.Timestamp("1990-01-31"))]).columns
             if c not in ("date", "permno", "ret", "split", "rdate", "ret_dm", "y_rank", "n_t", "w_t")]
    p = pd.read_parquet(m.PANEL, columns=["permno", "date", "ret"] + todas, filters=[("date", "<", pd.Timestamp(f"{Y1 + 1}-01-01"))])
    p["fid"] = p.permno.map(pd.read_parquet(ENLACES).set_index("permno").fid)
    p["puesto"] = p.groupby("date").LME.rank(method="first", ascending=False)
    p = p[p.puesto <= N_APRENDE].sort_values(["date", "fid"]).reset_index(drop=True)
    assert not p.duplicated(["date", "fid"]).any()
    if baraja is not None:
        g = np.random.default_rng([SEED, baraja])
        p["ret"] = p.groupby("date").ret.transform(lambda s: s.values[g.permutation(len(s))])
    # puntuación de V0, calculada como en p46 dentro de las 500 mayores
    q = p[p.puesto <= N_INVIERTE]
    T = {t: m.p32.estd(pd.DataFrame({c: sg * q.groupby("date")[c].transform(m.p32.rank_gauss) for c, sg in d.items()}).mean(axis=1), q.date) for t, d in m.TEMAS_A.items()}
    p["todo"] = m.p32.estd(pd.DataFrame(T).mean(axis=1), q.date).reindex(p.index)
    Z = np.column_stack([gauss(p, c) for c in todas])
    ids, L = np.sort(p.fid.unique()), []
    R = np.full((p.date.nunique(), len(ids)), np.nan)
    for k, (d, ix) in enumerate(p.groupby("date").indices.items()):
        col = np.searchsorted(ids, p.fid.values[ix])
        R[k, col] = p.ret.values[ix]
        L.append(dict(fecha=d, mes=pd.Period(d, "M"), col=col, X=Z[ix], r=p.ret.values[ix].astype(float), inv=p.puesto.values[ix] <= N_INVIERTE, todo=p.todo.values[ix].astype(float),
                      b=1 + pd.Series(Z[ix, todas.index("Beta")]).rank(pct=True).values - .5))
    D.update(L=L, R=R, cols=todas, usa={"26": [todas.index(c) for c in C26], "46": list(range(len(todas))), "SR": [todas.index(c) for c in C26 if c not in REVERSION]})


def vols():
    """Volatilidad relativa: log|retorno sin la media del mes| sobre el rango de Variance, con los 60 meses anteriores."""
    j, S = D["cols"].index("Variance"), []
    for q in D["L"]:
        x, y = q["X"][:, j].astype(float), np.log(np.abs(q["r"] - q["r"].mean()) + .002)
        S.append((len(x), x.sum(), y.sum(), x @ x, x @ y))
    S = np.array(S)
    for k, q in enumerate(D["L"]):
        n, sx, sy, sxx, sxy = S[max(0, k - VENTANA):k].sum(0) if k >= 12 else (1, 0, 0, 1, .3)
        q["vol"] = np.exp((sxy - sx * sy / n) / (sxx - sx * sx / n) * q["X"][:, j].astype(float))


def factores(k):
    """Cargas B1 (60 meses anteriores) y B2 (características del mes) y objetivos residuales. Solo usa rentabilidades anteriores para las cargas."""
    q = D["L"][k]
    n, s = len(q["r"]), q["vol"]
    base = np.column_stack([np.ones(n), q["b"]])
    out = {"B0": base}
    if k >= VENTANA:
        H = D["R"][k - VENTANA:k][:, q["col"]]
        H = H - np.nanmean(H, axis=1, keepdims=True)
        ok = np.isfinite(H).sum(0) >= MIN_OBS
        A = np.where(np.isfinite(H[:, ok]), H[:, ok], 0.)
        sd = np.sqrt((A ** 2).sum(0) / np.isfinite(H[:, ok]).sum(0))
        A = A / sd
        val, vec = np.linalg.eigh(A @ A.T / VENTANA)
        kf = max(1, int((val > (1 + (A.shape[1] / VENTANA) ** .5) ** 2).sum()))
        F = vec[:, -kf:] * VENTANA ** .5
        C = np.zeros((n, kf))
        C[ok] = (A.T @ F / VENTANA) * s[ok, None]
        out["B1"] = np.column_stack([base, C])
    Xc = q["X"][:, D["usa"]["26"]].astype(float)
    Xc = (Xc - Xc.mean(0)) / Xc.std(0)
    val, vec = np.linalg.eigh(Xc.T @ Xc / n)
    out["B2"] = np.column_stack([base, Xc @ vec[:, val > (1 + (Xc.shape[1] / n) ** .5) ** 2]])
    y = {}
    for b, G in out.items():
        Gs, r = G / s[:, None], q["r"] / s
        e = r - Gs @ np.linalg.lstsq(Gs, r, rcond=None)[0]
        e = np.clip(e / e.std(), -4, 4)
        y[b] = ((e - e.mean()) / e.std()).astype("float32")
    return out, y


def prepara():
    vols()
    with ProcessPoolExecutor(4, mp_context=get_context("fork")) as ex:
        for q, (G, y) in zip(D["L"], ex.map(factores, range(len(D["L"])), chunksize=16)):
            q["G"], q["y"] = G, y


# ---------------------------------------------------------------- modelos
def entrena(t):
    """Reentrena en enero del año a con los meses anteriores y predice los 12 meses del año."""
    nom, a = t
    libro, var = MODELOS[nom]
    ju = D["usa"][var]
    tr = [q for q in D["L"] if q["fecha"].year < a and libro in q["y"]]
    X, y = np.vstack([q["X"][:, ju] for q in tr]), np.concatenate([q["y"][libro] for q in tr])
    w = np.concatenate([np.full(len(q["r"]), 1000 / len(q["r"]), "float32") for q in tr])
    XtW = X.T * w
    beta = np.linalg.solve((XtW @ X).astype(float) + RIDGE * w.sum() * np.eye(X.shape[1]), (XtW @ y).astype(float))
    g = lgb.train(LGB, lgb.Dataset(X, y, weight=w), ARBOLES)
    est = lambda v: (v - v.mean()) / v.std()  # noqa: E731
    return nom, {k: est(est(q["X"][:, ju] @ beta) + est(g.predict(q["X"][:, ju]))) for k, q in enumerate(D["L"]) if q["fecha"].year == a}


def modelos():
    for q in D["L"]:
        q["s"] = {"todo": q["todo"]}
    ks = sorted([(n, a) for n in MODELOS for a in range(Y0, Y1 + 1)], key=lambda t: -t[1])
    with ProcessPoolExecutor(4, mp_context=get_context("fork")) as ex:
        for nom, P in ex.map(entrena, ks):
            for k, s in P.items():
                D["L"][k]["s"][nom] = s


# ---------------------------------------------------------------- carteras
def objetivo(q, brazo):
    ix, s = np.flatnonzero(q["inv"]), q["vol"]
    v = np.zeros(len(ix))
    for libro, sc in BRAZOS[brazo]:
        Gs, x = q["G"][libro][ix] / s[ix, None], q["s"][sc][ix]
        x = x - x.mean()
        u = x - Gs @ np.linalg.lstsq(Gs, x, rcond=None)[0]
        v += u / np.linalg.norm(u)
    w = v / s[ix]
    w /= np.abs(w).sum()
    A = q["G"]["B0"][ix]
    for _ in range(30):                                       # tope por acción, conservando la neutralidad a mercado y beta
        if np.abs(w).max() <= CAP * 1.0001:
            break
        w = np.clip(w, -CAP, CAP)
        lib = np.abs(w) < CAP * .999
        w[lib] -= A[lib] @ np.linalg.solve(A[lib].T @ A[lib], A.T @ w)
    w = np.clip(w, -CAP, CAP)
    return ix, w / max(np.abs(w).sum(), 1.)


def simula(t):
    brazo, theta = t
    n = D["R"].shape[1]
    W, H = np.zeros(n), []
    for q in D["L"]:
        if q["fecha"].year < Y0:
            continue
        ix, w = objetivo(q, brazo)
        col, tgt, act, r = q["col"], np.zeros(n), np.zeros(n, bool), np.zeros(n)
        tgt[col[ix]], act[col[ix]], r[col] = w, True, q["r"]
        p = tgt if not H else W + theta * (tgt - W)
        op = act & ((np.abs(p - W) > BANDA) | (not H))
        new = np.where(op, p, W)
        new[~act] = 0.
        A = np.zeros((n, 2))
        A[col] = q["G"]["B0"]
        new[op] -= A[op] @ np.linalg.solve(A[op].T @ A[op], A.T @ new)
        new /= max(np.abs(new).sum(), 1.)
        dw, bruto = np.abs(new - W).sum(), float(new @ r)
        H.append(dict(mes=q["mes"], bruto=bruto, coste=dw * COSTE, neto=bruto - dw * COSTE, rotacion=dw / 2, gross=np.abs(new).sum(), n=int((np.abs(new) > 1e-6).sum()),
                      max_peso=np.abs(new).max(), neto_mercado=abs(new.sum()), beta=abs(float(new @ A[:, 1]))))
        W = new * (1 + r) / (1 + bruto - dw * COSTE)
    return t, pd.DataFrame(H).set_index("mes")


def simula_v0():
    """V0 con el motor de p46, sobre las mismas acciones y rentabilidades."""
    n, S = D["R"].shape[1], []
    sec = np.full(n, "Todas")
    for q in D["L"]:
        if q["fecha"].year < Y0:
            continue
        f = {c: np.full(n, np.nan) for c in ("todo", "r", "b")}
        c, k = q["col"], q["inv"]
        f["todo"][c[k]], f["b"][c[k]], f["r"][c] = q["todo"][k], q["b"][k], q["r"]
        act = np.isfinite(f["todo"])
        S.append(dict(fecha=q["fecha"], mes=q["mes"], sec=sec, act=act, r=np.nan_to_num(f["r"]), b=np.where(act, f["b"], 1.), bps=np.full(n, COSTE * 1e4), todo=f["todo"], lenta=f["todo"], rapida=f["todo"]))
    return m.simula(S, "V0")


def carteras():
    with ProcessPoolExecutor(4, mp_context=get_context("fork")) as ex:
        H = dict(ex.map(simula, [(b, t) for b in BRAZOS for t in THETAS]))
    return H, simula_v0()


def elige(H, v0):
    """theta de cada brazo: el de mayor Sharpe neto en 1977-1986."""
    dev = lambda h: h[h.index < pd.Period(f"{YD}-01", "M")]  # noqa: E731
    th = {b: max(THETAS, key=lambda t: p28.met(dev(H[(b, t)]).neto)["sharpe"]) for b in BRAZOS}
    return th, {b: H[(b, th[b])] for b in BRAZOS} | {"V0": v0}


# ---------------------------------------------------------------- etapas
def humo():
    t0 = time.time()
    carga(1)
    prepara()
    print("datos", round(time.time() - t0), "s; factores B1", np.mean([q["G"]["B1"].shape[1] - 2 for q in D["L"][VENTANA:]]).round(1), "B2", np.mean([q["G"]["B2"].shape[1] - 2 for q in D["L"]]).round(1))
    modelos()
    print("modelos", round(time.time() - t0), "s")
    H, v0 = carteras()
    corte = pd.Period(f"{YD}-01", "M")
    for t in THETAS + ("V0",):
        for b in (BRAZOS if t != "V0" else ["V0"]):
            h = H[(b, t)] if t != "V0" else v0
            h = h[h.index >= corte]
            o, pv, se = boot_dif(h.bruto.values, v0.bruto[v0.index >= corte].values, B=1000) if b != "V0" else (0, 1, 0)
            print(f"{b:8s} th {t} meses {len(h)} rot {h.rotacion.mean():.3f} coste {h.coste.mean() * 12:.4f} gross {h.gross.mean():.3f} n {h.n.mean():.0f} máx {h.max_peso.max():.4f} "
                  f"neto {h.neto_mercado.max():.1e} beta {h.beta.max():.1e} | barajado: Sharpe bruto {p28.met(h.bruto)['sharpe']:.2f} vol {h.bruto.std() * 12 ** .5:.4f} error dif {se:.2f}")
    ic = {n: np.mean([np.corrcoef(q["s"][n][q["inv"]], q["r"][q["inv"]])[0, 1] for q in D["L"] if q["fecha"].year >= YD]) for n in MODELOS}
    print("IC con rentabilidades barajadas (debe ser ~0)", {k: round(float(v), 4) for k, v in ic.items()})
    # sin información futura: alterar todo lo posterior a 1995-06 no cambia factores, predicciones ni objetivo hasta esa fecha
    k0 = next(k for k, q in enumerate(D["L"]) if q["fecha"] >= pd.Timestamp("1995-06-30"))
    antes = {(k, b): objetivo(D["L"][k], b)[1] for k in range(k0 - 5, k0 + 1) for b in ("M", "BRUTO", "V0RES")}
    g = np.random.default_rng(7)
    for k in range(k0, len(D["L"])):
        q = D["L"][k]
        q["r"] = g.normal(0, .1, len(q["r"]))
        D["R"][k, q["col"]] = q["r"]
    for q in D["L"]:
        q.pop("G"), q.pop("y")
    prepara()
    for q in D["L"]:
        q["s"] = {"todo": q["todo"]}
    for n in ("BRUTO", "M1", "M2"):
        for k, s in entrena((n, 1995))[1].items():
            D["L"][k]["s"][n] = s
    print("información futura, dif. máx.", max(float(np.abs(v - objetivo(D["L"][k], b)[1]).max()) for (k, b), v in antes.items()), "segundos", round(time.time() - t0))


def mezcla(S):
    d = lambda b: S[b].neto[S[b].index < pd.Period(f"{YD}-01", "M")].std()  # noqa: E731
    a = (1 / d("V0")) / (1 / d("V0") + 1 / d("M"))
    c = ["bruto", "coste", "neto", "rotacion", "n"]
    return a, a * S["V0"][c] + (1 - a) * S["M"][c]             # sin compensar órdenes entre carteras: coste conservador


def alfa(y, x):
    """Alfa anual e IR de y frente a x, con t de Newey-West (6 retardos)."""
    b = np.polyfit(x, y, 1)[0]
    e = y - b * x
    return {"alfa_anual": float(e.mean() * 12), "beta": float(b), "IR": float(e.mean() / e.std(ddof=1) * 12 ** .5), "t": float(p28.nw_t(e))}


def resumen(H, v0):
    th, S = elige(H, v0)
    a, S["MEZCLA"] = mezcla(S)
    dev = pd.Period(f"{YD}-01", "M")
    tr = {"1977-1986": ("1977-01", "1986-12"), "1987-2000": ("1987-01", "2000-12"), "2001-2011": ("2001-01", "2011-12")}
    dec = {b: h[h.index >= dev] for b, h in S.items()}
    out = {"theta": th, "peso_V0_en_mezcla": float(a), "sharpe_neto_desarrollo": {f"{b}_{t}": p28.met(h.neto[h.index < dev])["sharpe"] for (b, t), h in H.items()}}
    for b, h in dec.items():
        e = {"neto": p28.met(h.neto), "sin_costes": p28.met(h.bruto), "coste_anual": float(h.coste.mean() * 12), "rotacion": float(h.rotacion.mean()), "valores": float(h.n.mean())}
        for n, (x, z) in tr.items():
            e[f"neto {n}"] = p28.met(S[b].neto[(S[b].index >= pd.Period(x, "M")) & (S[b].index <= pd.Period(z, "M"))])["sharpe"]
        for ot in ("V0", "BRUTO", "V0RES"):
            if b != ot and (ot == "V0" or b == "M"):
                o, pv, se = boot_dif(h.neto.values, dec[ot].neto.values)
                e[f"frente a {ot}"] = {"dif": o, "p": pv, "error": se, "corr": float(h.neto.corr(dec[ot].neto))} | alfa(h.neto.values, dec[ot].neto.values)
        out[b] = e
    M, X, v = out["M"], out["MEZCLA"], out["V0"]
    c = {"M aporta a V0: alfa neta con t >= 2": M["frente a V0"]["t"] >= 2, "MEZCLA mejora a V0 en 2001-2011": X["neto 2001-2011"] > v["neto 2001-2011"],
         "MEZCLA: Sharpe neto >= 0,60 en 2001-2011": X["neto 2001-2011"] >= .6}
    out["filtro"], out["pasa"] = {k: bool(x) for k, x in c.items()}, bool(all(c.values()))
    return out, S


def prueba():
    """Comprueba el resumen con series inventadas."""
    g, ix = np.random.default_rng(3), pd.period_range(f"{Y0}-01", f"{Y1}-12", freq="M")
    def f(mu):
        b = g.normal(mu, .01, len(ix))
        return pd.DataFrame(dict(bruto=b, coste=.0003, neto=b - .0003, rotacion=.2, n=400), index=ix)
    out, _ = resumen({(b, t): f(.002) for b in BRAZOS for t in THETAS}, f(.001))
    print(out["filtro"], out["peso_V0_en_mezcla"], out["M"]["frente a V0"], out["MEZCLA"]["neto 2001-2011"])


def mide():
    pre = json.loads((RES / "p49_preregistro.json").read_text())
    import hashlib
    for f, h in pre["codigo"].items():
        assert hashlib.sha256((RES.parent / f).read_bytes()).hexdigest() == h, f"cambió {f}"
    carga()
    prepara()
    modelos()
    out, S = resumen(*carteras())
    ic = {n: np.array([pd.Series(q["s"][n][q["inv"]]).corr(pd.Series(q["y"]["B1"][q["inv"]]), method="spearman") for q in D["L"] if q["fecha"].year >= YD]) for n in list(MODELOS) + ["todo"]}
    out["IC_residual_B1"] = {n: {"media": float(v.mean()), "t": float(v.mean() / v.std(ddof=1) * len(v) ** .5)} for n, v in ic.items()}
    pd.DataFrame({b: h.neto for b, h in S.items()}).to_csv(RES / "p49_series.csv")
    (RES / "p49_resultado.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float))
    print(json.dumps(out, indent=1, ensure_ascii=False, default=float))


if __name__ == "__main__":
    {"humo": humo, "prueba": prueba, "mide": mide}[sys.argv[1]]()
