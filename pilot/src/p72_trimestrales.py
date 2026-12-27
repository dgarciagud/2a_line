"""p72 · Cambios en las cuentas trimestrales, comprando en la primera sesión tras su publicación. Una sola ejecución (preregistro: results/p72_preregistro.json).
Universo S&P 500 con miembros históricos (2012-02..2026-11, sin sesgo de supervivencia). Rejilla diaria por empresa (CIK).
Señal: media de dos bloques a igual peso (resultados +, balance -), puestos frente al último informe de las demás empresas; se fija al publicarse y dura hasta el informe siguiente (máx. 75 sesiones).
Ejecución: cierre de la primera sesión que ABRE después de publicarse el informe. Neutral a sector y beta, bruto <= 1, máx. 1,5 % por acción.
Coste: 0,02 $/acción + 6 pb (12 pb fuera del S&P 500), máximo 40 pb. No se corrige un peso si se desvía menos de 5 pb, salvo informe nuevo.
  RAPIDA PRINCIPAL | TARDIA control: lo mismo 21 sesiones después | CORTA: solo 21 sesiones | RESULTADOS, BALANCE: un solo bloque
Etapas: humo semilla prima | futuro | mide."""
import hashlib, json, pickle, sys, time
from multiprocessing import get_context
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import p32_referencia_v2 as ref
import p36_holdout
import p28_sectorial as p28
from scipy.stats import norm, rankdata
from p72_cuentas import O, R, RES, BAL
SAL, S = R / "results", RES + BAL
SIG = np.array([1.] * len(RES) + [-1.] * len(BAL)); BLQ = {"R": slice(0, 5), "B": slice(5, 9)}
V = {"RAPIDA": (0, 75, "RB"), "TARDIA": (21, 75, "RB"), "CORTA": (0, 21, "RB"), "RESULTADOS": (0, 75, "R"), "BALANCE": (0, 75, "B")}
BANDA, MAXW, PRES, SEM = 5e-4, .015, .005, 72
INI, FIN = pd.Period("2012-02", "M"), pd.Period("2026-11", "M")
G, CTX = {}, get_context("fork")


def rejilla(lista):
    """Rentabilidad diaria, precio, pertenencia, sector y beta por CIK; el mes m usa el panel del último día de m-1."""
    if lista:
        A, PX, _, _, sec, _ = pickle.loads((O.parent / "p70/precios.pkl").read_bytes())
        x = pd.read_parquet(O.parent / "p70/panel.parquet", columns=["ticker", "date", "cik", "beta_252d", "dolvol_126d"])
        u = pd.read_csv(SAL / "p65_universo_darwinex.csv").set_index("ticker")
        x = x[(x.date >= "2020-06-01") & x.ticker.map(u.corto_permitido).astype(bool) & (x.ticker != "ARCC") & (x.dolvol_126d >= 20e6)]
        segs = [("L", x, A, PX, sec, None)]
    else:
        segs = [(n, q[["ticker", "date", "cik", "beta_252d", "dolvol_126d"]], A, PX, sec, f) for n, q, A, PX, sec, f in ref.segmentos()]
    ck = sorted({int(c) for z in segs for c in z[1].cik.dropna()}); ix = {c: i for i, c in enumerate(ck)}
    M = pd.read_parquet(p36_holdout.MEMB).dropna(subset=["cik"]) if lista else None
    sp = set(zip(M.cik.astype(int), M.fecha.dt.to_period("M"))) if lista else None
    dias, bl = [], []
    for n, q, A, PX, sec, _ in segs:
        W, idx = A.ffill(), A.index; ret = (W / W.shift(1) - 1).values; per = idx.to_period("M")
        for d, g in q.dropna(subset=["cik"]).groupby("date"):
            m = pd.Period(d, "M") + 1
            if not (INI <= m <= FIN):
                continue
            g = g[g.ticker.isin(A.columns)].sort_values("dolvol_126d", ascending=False).drop_duplicates("cik")
            c, k, f = A.columns.get_indexer(g.ticker), np.array([ix[int(z)] for z in g.cik]), np.flatnonzero(per == m)
            bl.append((idx[f], k, ret[np.ix_(f, c)], PX.values[np.ix_(f, c)], pd.Series(g.ticker.values).map(sec).fillna("?").astype(str).values, g.beta_252d.fillna(1).clip(-1, 3).values, np.array([(int(z), pd.Period(d, "M")) in sp for z in g.cik]) if lista else np.ones(len(g), bool)))
    bl.sort(key=lambda b: b[0][0])
    return ck, bl


def sucesos(ck, dias, corte=None):
    """Informes -> primera sesión que abre después de publicarse. Solo ejercicios cerrados hace <= 150 días y >= 5 señales con las dos partes."""
    X = pd.read_parquet(O / "informes.parquet"); X = X[X.cik.isin(ck) & ((X.presentado - X.fin).dt.days <= 150)]
    X = X[(X[S].notna().sum(axis=1) >= 5) & (X[RES].notna().sum(axis=1) >= 2) & (X[BAL].notna().sum(axis=1) >= 2)].sort_values(["cik", "hora"])
    X = X[X.fin > X.groupby("cik").fin.cummax().groupby(X.cik).shift(1).fillna(pd.Timestamp("1990"))]
    if corte is not None:
        X = X[X.hora < corte]
    ab = dias + pd.Timedelta(hours=9, minutes=30)
    return X.assign(t=ab.searchsorted(X.hora.values, side="right"), i=X.cik.map({c: i for i, c in enumerate(ck)}))


def puntua(X, bl, dias, N):
    """Puestos de cada informe nuevo frente al último informe (hasta 130 días) de las empresas del universo ese día."""
    ult, edad = np.full((len(S), N), np.nan), np.full(N, -999)
    P = np.full((len(X), 2), np.nan); por = dict(list(X.reset_index(drop=True).groupby("t"))); U = {}
    for b in bl:
        for d in b[0]: U[d] = b[1]
    val = X[S].values.astype(float)
    for t in sorted(por):
        if t >= len(dias):
            break
        g = por[t]; i = g.i.values
        ult[:, i], edad[i] = val[g.index.values].T, t
        u = np.unique(np.r_[U[dias[t]], i]); u = u[(t - edad[u]) <= 90]
        if len(u) < 100:
            continue
        z = np.zeros((len(S), len(u)))
        for s in range(len(S)):
            v = ult[s, u]; ok = np.isfinite(v)
            z[s, ok] = norm.ppf((rankdata(v[ok]) - .5) / ok.sum())
        z *= SIG[:, None]; B = np.stack([z[BLQ[k]].mean(0) for k in "RB"]); B /= B.std(1, keepdims=True)
        P[g.index.values] = B[:, np.searchsorted(u, i)].T
    return P


def carga(signos=None, prima=0., corte=None, lista=False):
    ck, bl = rejilla(lista); dias = pd.DatetimeIndex(np.concatenate([b[0].values for b in bl])); assert dias.is_monotonic_increasing and dias.is_unique
    X = sucesos(ck, dias, corte); P = puntua(X, bl, dias, len(ck)); Y = X.assign(R=P[:, 0], B=P[:, 1]).dropna(subset=["R", "B"]); Y = Y[Y.t < len(dias)].drop_duplicates(["i", "t"], keep="last")
    if signos is not None:
        g = np.random.default_rng([SEM, signos]); F = np.zeros((len(dias), len(ck)))
        for t, i, r, b in Y[["t", "i", "R", "B"]].itertuples(index=False):
            F[t + 1:t + 22, i] += prima / 21 * (r + b) / 2                       # prima plantada: llega en las 21 sesiones tras la compra
        pos = dict(zip(dias, range(len(dias)))); nb = []
        for b in bl:
            r = np.nan_to_num(b[2]); r = (r - r.mean(1, keepdims=True)) * g.choice([-1., 1.])
            nb.append(b[:2] + (r + F[np.ix_([pos[d] for d in b[0]], b[1])],) + b[3:])
        bl = nb
    if corte is not None:                                                    # precios inventados desde el corte
        g = np.random.default_rng(9); bl = [b[:2] + (np.where((b[0] > corte)[:, None], g.normal(0, .02, b[2].shape), b[2]),) + b[3:] for b in bl]
    G.update(ck=ck, bl=bl, dias=dias, Y=Y)


def simula(v):
    lag, dur, bq = V[v]; N, Y = len(G["ck"]), G["Y"]
    sc = Y[list(bq)].mean(axis=1).values; por = {}
    for t, i, s in zip(Y.t.values, Y.i.values, sc):
        por.setdefault(t + lag, []).append((i, s))
    s, tv, w = np.zeros(N), np.full(N, -999), np.zeros(N); H, W, t = [], [], -1
    for D, k, ret, px, sec, be, sp in G["bl"]:
        X = np.column_stack([(sec == z).astype(float) for z in np.unique(sec)] + [be]); fuera = np.setdiff1d(np.arange(N), k)
        for d in range(len(D)):
            t += 1; r = np.nan_to_num(ret[d]); bruto = float(w[k] @ r) + 0.
            w[k] *= 1 + r; w /= 1 + bruto                                       # las que salen del índice se cierran hoy al último precio
            nuevo = np.zeros(N, bool)
            for i, x in por.get(t, []):
                s[i], tv[i], nuevo[i] = x, t, True
            act = (t - tv[k] < dur) & np.isfinite(px[d]); T = np.zeros(len(k))
            if act.sum() >= 60:
                Z = X[act]; Z = Z[:, np.abs(Z).sum(0) > 0]; y = s[k[act]]
                for _ in range(3):
                    y = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]; y = np.clip(y / np.abs(y).sum(), -MAXW, MAXW)
                T[act] = y
            a = w[k]; n = np.where((np.abs(T - a) > BANDA) | nuevo[k] | (T == 0), T, a); n /= max(1., np.abs(n).sum())
            c = np.nan_to_num(np.clip(.02 / px[d] + np.where(sp, 6e-4, 12e-4), None, 4e-3), nan=4e-3)
            dw = np.abs(n - a); f = np.abs(w[fuera]).sum(); coste = float(dw @ c) + 4e-3 * f
            w = np.zeros(N); w[k] = n
            H.append((D[d], bruto, coste, (dw.sum() + f) / 2, np.abs(n).sum(), act.sum(), np.abs(n).max(), float(-n[n < 0].sum()), abs(n @ be), np.abs(X[:, :-1].T @ n).max())); W.append(w.astype("float32"))
    H = pd.DataFrame(H, columns=["d", "bruto", "coste", "rot", "gross", "activas", "max", "cortos", "beta", "sector"]).set_index("d")
    return v, H, np.array(W)


def mensual(H):
    p = H.index.to_period("M"); c = lambda x: (1 + x).groupby(p).prod() - 1  # noqa: E731
    return pd.DataFrame({"neto": c(H.bruto - H.coste), "bruto": c(H.bruto), "x2": c(H.bruto - 2 * H.coste), "prestamo": c(H.bruto - H.coste - H.cortos * PRES / 252)})


def corre(vs=V):
    with CTX.Pool(4) as po:
        return {v: (h, w) for v, h, w in po.imap_unordered(simula, list(vs), chunksize=1)}


sh = lambda x: float(x.mean() / x.std() * 12 ** .5)  # noqa: E731


def resumen(Z):
    o = {}
    for v, (h, _) in Z.items():
        m = mensual(h); n = m.neto; c = (1 + n).cumprod()
        o[v] = {"neto": sh(n), "2012-02..2019-06": sh(n[:"2019-06"]), "2019-07..2026-11": sh(n["2019-07":]), "bruto": sh(m.bruto), "costes x2": sh(m.x2), "con préstamo": sh(m.prestamo), "rent": n.mean() * 12, "vol": n.std() * 12 ** .5, "coste": h.coste.mean() * 252, "rot_anual": h.rot.mean() * 252, "gross": h.gross.mean(), "activas": h.activas.mean(), "max": h["max"].max(), "beta": h.beta.mean(), "sector": h.sector.mean(), "peor_mes": n.min(), "caida": (c / c.cummax() - 1).min(), "positivos": (n > 0).mean(), "meses": len(n)}
        o[v] = {k: float(x) for k, x in o[v].items()}
    return o


def humo(sem, prima):
    t0 = time.time(); carga(int(sem), float(prima)); Z = corre(); print("==", sem, prima, "informes", len(G["Y"]), "por año", G["Y"].hora.dt.year.value_counts().sort_index().tolist())
    print(pd.DataFrame(resumen(Z)).T.drop(columns=["2012-02..2019-06", "2019-07..2026-11", "peor_mes", "caida", "positivos"]).round(3).to_string()); print("s", round(time.time() - t0))


def evalua(signos=None, prima=0.):
    """Las cinco versiones en el S&P 500, la principal y el control en la lista de Darwinex desde 2020-07, y la relación con p32."""
    carga(signos, prima); Z = corre(); o = {"SP500": resumen(Z)}; M = {v: mensual(h) for v, (h, _) in Z.items()}
    carga(signos, prima, lista=True); L = corre(["RAPIDA", "TARDIA"]); o["DARWINEX"] = resumen(L)
    q = pd.read_csv(SAL / "p53_series.csv", index_col=0); q.index = pd.PeriodIndex(q.index, freq="M"); q = q["TODOS_reparado"]
    n = pd.DataFrame({"y": M["RAPIDA"].neto, "x": q, "t": M["TARDIA"].neto}).dropna(); X = np.column_stack([np.ones(len(n)), n.x]); b = np.linalg.lstsq(X, n.y, rcond=None)[0]; e = (n.y - X @ b).values
    XI = np.linalg.inv(X.T @ X); u = X * e[:, None]; Q = u.T @ u
    for l in range(1, 7):
        g = u[l:].T @ u[:-l]; Q += (1 - l / 7) * (g + g.T)
    o["p32"] = {"meses": len(n), "corr": float(n.y.corr(n.x)), "beta": float(b[1]), "alfa_anual": float(b[0] * 12), "t_alfa_NW6": float(b[0] / (XI @ Q @ XI)[0, 0] ** .5), "p32_neto": sh(n.x), "mitad_y_mitad": sh((n.y + n.x) / 2)}
    g = np.random.default_rng(SEM); T = len(n); d = []
    for _ in range(4000):                                                    # remuestreo por bloques de 6 meses
        i = (g.integers(0, T, T // 6 + 1)[:, None] + np.arange(6)).ravel()[:T] % T; z = n.iloc[i]; d.append((sh(z.y) - sh(z.t), sh((z.y + z.x) / 2) - sh(z.x), sh(z.y)))
    d = np.array(d); o["errores"] = {"RAPIDA-TARDIA": float(d[:, 0].std()), "mezcla-p32": float(d[:, 1].std()), "RAPIDA": float(d[:, 2].std())}
    o["DSR_N31"] = float(p28.dsr(M["RAPIDA"].neto.values, 31))
    r, l = o["SP500"]["RAPIDA"], o["DARWINEX"]["RAPIDA"]; mit = min(r["2012-02..2019-06"], r["2019-07..2026-11"]) > 0
    F = {"neto >= 0,60": r["neto"] >= .6, "neto >= 0,30": r["neto"] >= .3, "positivo en las dos mitades": mit, ">= 0,30 con costes dobles": r["costes x2"] >= .3, "positivo en la lista de Darwinex": l["neto"] > 0, "alfa frente a p32 con t >= 2": o["p32"]["t_alfa_NW6"] >= 2, "RAPIDA > TARDIA": r["neto"] > o["SP500"]["TARDIA"]["neto"]}
    k = list(F); o["filtro"] = {a: bool(b) for a, b in F.items()}
    o["decision"] = "PASA" if all(F[z] for z in (k[0], k[2], k[3], k[4])) else "SUMA" if all(F[z] for z in (k[1], k[2], k[4], k[5], k[6])) else "NO_PASA"
    return o, M, {v: mensual(h) for v, (h, _) in L.items()}


def ensayo(sem, prima):
    o, *_ = evalua(int(sem), float(prima)); print(sem, prima, o["decision"], o["filtro"], o["p32"], o["errores"], round(o["DSR_N31"], 3))


def mide():
    pre = json.loads((SAL / "p72_preregistro.json").read_text())
    for f, h in (pre["codigo"] | pre["datos_sha256"]).items():
        assert hashlib.sha256((R / f).read_bytes()).hexdigest() == h, f"cambió {f}"
    assert not (SAL / "p72_resultado.json").exists(), "p72 es una única ejecución"
    o, M, L = evalua()
    pd.concat({f"SP500_{v}": m for v, m in M.items()} | {f"DARWINEX_{v}": m for v, m in L.items()}, axis=1).to_csv(SAL / "p72_series.csv")
    (SAL / "p72_resultado.json").write_text(json.dumps(o, indent=1, ensure_ascii=False)); print(json.dumps(o, indent=1, ensure_ascii=False))


def futuro():
    k = pd.Timestamp("2019-08-05 09:30"); S_ = []
    for c in (None, k):
        carga(1 if c is None else 1, 0., c) if False else carga(None, 0., c); S_.append(simula("RAPIDA")[2]); d = G["dias"]
    j = (d <= k.normalize()).sum(); print("pesos hasta", d[j - 1].date(), "dif. máx.", np.abs(S_[0][:j] - S_[1][:j]).max(), "| después", np.abs(S_[0][j:] - S_[1][j:]).max())


if __name__ == "__main__":
    {"humo": humo, "futuro": futuro, "ensayo": ensayo, "mide": mide}[sys.argv[1]](*sys.argv[2:])
