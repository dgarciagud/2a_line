"""p77 · Momentum residual de Blitz, Huij y Martens (2011) en las 800 más negociadas, hasta 2026. Receta fijada en results/p77_preregistro.json."""
import sys, json, pickle, re, zipfile, importlib
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
R = Path(__file__).resolve().parents[1]; RES, PR = R / "results", R / "data/processed"
FIN = pd.Period("2026-11", "M")


def factores():
    z = zipfile.ZipFile(R / "data/raw/p76/F-F_Research_Data_Factors_CSV.zip")
    f = pd.DataFrame([l.split(",") for l in z.read(z.namelist()[0]).decode("latin1").splitlines() if re.match(r"^\s*\d{6},", l)]).astype(float)
    f.index = pd.PeriodIndex(f[0].astype(int).astype(str), freq="M")
    return (f[[1, 2, 3, 4]] / 100).set_axis(["m", "s", "h", "rf"], axis=1)


def puntua(H, F, i):
    """H: meses x empresas en exceso; F: factores; i: posición del mes de tenencia. Usa solo las filas i-36 a i-1."""
    Y, f = H[i - 36:i], F[i - 36:i]
    X = np.column_stack([np.ones(36), f]); k = np.isfinite(Y) & np.isfinite(f).all(1)[:, None]
    X0, Y0 = np.nan_to_num(X), np.where(k, np.nan_to_num(Y), 0.)
    G = np.einsum("ta,tb,tn->nab", X0, X0, k.astype(float)); g = np.einsum("ta,tn->na", X0, Y0)
    ok = (k.sum(0) >= 24) & (k[24:35].sum(0) >= 9)
    S, T = np.full(H.shape[1], np.nan), np.full(H.shape[1], np.nan)
    if ok.any():
        b = np.linalg.solve(G[ok], g[ok][..., None])[..., 0]
        E = np.where(k[:, ok], Y0[:, ok] - X0 @ b.T, np.nan)[24:35]
        S[ok] = np.nanmean(E, 0) / np.nanstd(E, 0, ddof=1)
        T[ok] = np.nansum(np.log1p(np.where(k[24:35][:, ok], Y0[24:35][:, ok], np.nan)), 0)
    return S, T


def mensual(A):
    """Rentabilidad mensual: histórica (NaN si no cotiza en el mes) y de tenencia (último precio si deja de cotizar)."""
    per = A.index.to_period("M"); u = A.ffill().groupby(per).last(); hay = A.notna().groupby(per).any()
    t = u / u.shift(1) - 1
    return t.where(hay & hay.shift(1, fill_value=False)), t.where(hay.shift(1, fill_value=False))


def bloques():
    """Devuelve {nombre: lista de (H exceso, tenencia, universo {mes: columnas}, coste(mes, columnas), desde, hasta)}."""
    f = factores(); rf = f.rf
    p = pd.read_parquet(R.parent / "data/processed/panel.parquet", columns=["date", "permno", "ret"]).merge(pd.read_parquet(PR / "p70/volumen.parquet", columns=["date", "permno", "fid", "vol", "tam", "inmo"]), on=["date", "permno"])
    p["ym"] = p.date.dt.to_period("M"); p["pv"] = p.vol.where(~p.inmo).groupby(p.ym).rank(method="first", ascending=False)
    C = p.pivot(index="ym", columns="fid", values="ret").astype(float)
    U = p[p.pv <= 800]; pos = {k: v for v, k in enumerate(C.columns)}
    uni = {m: np.sort(g.fid.map(pos).values) for m, g in U.groupby("ym")}
    T = np.full(C.shape, 1e9); T[C.index.get_indexer(p.ym), p.fid.map(pos).values] = p.tam.values
    fila = {m: i for i, m in enumerate(C.index)}
    cpz = (C, C, uni, lambda m, c: np.where(T[fila[m], c] <= 500, .0010, .0020), pd.Period("1970-01", "M"), pd.Period("2016-12", "M"))

    def precios(A, PX, x, sp, a, b):
        H, V = mensual(A); H = H.sub(rf.reindex(H.index), axis=0)
        q = PX.ffill().groupby(PX.index.to_period("M")).last(); po = {k: v for v, k in enumerate(A.columns)}; nom = np.array(A.columns)
        un = {pd.Period(d, "M") + 1: np.sort(g.ticker.map(po).dropna().astype(int).values) for d, g in x.groupby("date")}
        def coste(m, c):
            d = m - 1; pr = q.loc[d].values[c]; k = np.ones(len(c), bool) if sp is None else np.array([(t, d) in sp for t in nom[c]])
            return np.nan_to_num(np.clip(.02 / pr + np.where(k, 6e-4, 12e-4), None, 4e-3), nan=4e-3)
        return H, V, un, coste, a, b
    S = pickle.loads((PR / "p53/segmentos.pkl").read_bytes()); P = lambda s: pd.Period(s, "M")
    lim = [("2013-02", "2017-12"), ("2018-01", "2021-12"), ("2022-01", "2026-11")]
    lim[0] = ("2013-02", "2018-01"); lim[1] = ("2018-02", "2021-12")
    sp5 = [precios(s[2], s[3], s[1], None, P(a), P(b)) for s, (a, b) in zip(S, lim)]
    d = importlib.import_module("p70_darwinex"); A, PX, VOL, *_ = pickle.loads((PR / "p70/precios.pkl").read_bytes())
    M = pd.read_parquet(d.p.n.m.ref.c.p36.MEMB).dropna(subset=["ticker"])
    x = pd.read_parquet(PR / "p70/carac_lista.parquet"); x = x[x.date >= "2020-06-01"].reset_index(drop=True); x = x[d.operables(x, PX, VOL)]
    dw = precios(A, PX, x, set(zip(M.ticker, M.fecha.dt.to_period("M"))), P("2020-07"), FIN)
    corta = lambda t, a, b: t[:4] + (max(t[4], P(a)), min(t[5], P(b)))
    return {"PRINCIPAL": [cpz] + [corta(t, "2017-01", "2020-06") for t in sp5[:2]] + [dw], "SP500": sp5}, f


def corre(bl, f, q=.1, semilla=None, altera=None):
    out, g = [], np.random.default_rng(semilla)
    for H, V, un, coste, a, b in bl:
        F = f[["m", "s", "h"]].reindex(H.index).values; h, v = H.values, V.values
        W = {k: np.zeros(h.shape[1]) for k in ("RES", "TOT")}
        for m in pd.period_range(a, b, freq="M"):
            i = H.index.get_loc(m); c = un[m]
            s, t = puntua(h, F, i)
            c = c[np.isfinite(s[c]) & np.isfinite(v[i, c])]
            r = dict(mes=m, n=len(c))
            for k, z in (("RES", s[c]), ("TOT", t[c])):
                if semilla is not None: z = g.permutation(z)
                o = np.argsort(z, kind="stable"); n = max(int(round(len(c) * q)), 1); w = np.zeros(h.shape[1])
                w[c[o[-n:]]], w[c[o[:n]]] = .5 / n, -.5 / n
                dif = np.abs(w - W[k]); j = np.flatnonzero(dif > 0); br = float(w[c] @ v[i, c])
                r[k], r[k + "_rot"] = br, dif.sum() / 2; r[k + "_neto"] = br - float(dif[j] @ coste(m, j))
                r[k + "_L"], r[k + "_S"] = float(v[i, c[o[-n:]]].mean()), float(v[i, c[o[:n]]].mean()); r["EW"] = float(v[i, c].mean())
                W[k] = w * (1 + np.nan_to_num(v[i]))
            out.append(r)
    return pd.DataFrame(out).set_index("mes")


sh = lambda x: float(np.mean(x) / np.std(x, ddof=1) * 12 ** .5)
TR = [("1970", "1979-12"), ("1980", "1989-12"), ("1990", "1999-12"), ("2000", "2009-12"), ("2010", "2016-12"), ("2017", "2020-06"), ("2020-07", "2026-11")]


def boot(x, y=None, B=5000, L=6, se=7):
    g = np.random.default_rng(se)
    def una(x):
        x = np.asarray(x); n = len(x); k = -(-n // L); ix = (g.integers(0, n, (B, k))[..., None] + np.arange(L)).reshape(B, -1)[:, :n] % n
        z = x[ix]; return z.mean(1) / z.std(1, ddof=1) * 12 ** .5
    a = una(x)
    return float(a.std()) if y is None else float((una(y) - a).std())


def externas():
    o = {}
    for n, k in (("LiqScreen_ME_gt_NYSE20pct", "OSAP liquidas"), ("DecilesVW", "OSAP por tamano")):
        x = pd.read_parquet(R / f"data/raw/osap/PredictorAltPorts_{n}.parquet", filters=[("signalname", "in", ["ResidualMomentum", "Mom12m"]), ("port", "==", "LS")])
        for s, t in (("ResidualMomentum", "RES"), ("Mom12m", "TOT")):
            y = x[x.signalname == s]; o[f"{k} {t}"] = pd.Series(y.ret.values / 100, pd.PeriodIndex(pd.to_datetime(y.date), freq="M"))
    for gr in ("large", "mega"):
        for s, t in (("resff3_12_1", "RES"), ("ret_12_1", "TOT")):
            y = pd.read_parquet(R / f"data/raw/jkp/usa_{s}_{gr}.parquet"); o[f"JKP {gr} {t}"] = pd.Series(y.ret.values, pd.PeriodIndex(pd.to_datetime(y.date), freq="M"))
    return pd.DataFrame({k: v.groupby(level=0).last() for k, v in o.items()})


if __name__ == "__main__":
    BL, f = bloques(); pickle.dump(None, open("/dev/null", "wb"))
    if sys.argv[1] == "humo":                                   # sin mirar rentabilidades: solo comprobaciones
        g = np.random.default_rng(1); mx = mxi = 0
        for bl in BL["PRINCIPAL"] + BL["SP500"][2:]:
            H, V, un, co, a, b = bl; F = f[["m", "s", "h"]].reindex(H.index).values; ms = list(pd.period_range(a, b, freq="M")); ns = []
            for m in g.choice(len(ms), min(12, len(ms)), replace=False):
                m = ms[m]; i = H.index.get_loc(m); s, t = puntua(H.values, F, i); h2, F2 = H.values.copy(), F.copy(); h2[i:] = g.normal(0, .3, h2[i:].shape); F2[i:] = 9.
                s2, t2 = puntua(h2, F2, i); mx = max(mx, np.nanmax(np.abs(s - s2)), np.nanmax(np.abs(t - t2)))
                c = un[m]; c = c[np.isfinite(s[c])]; ns.append((len(un[m]), len(c)))
                for j in g.choice(c, 15, replace=False):       # segundo cálculo, empresa a empresa
                    y = pd.Series(H.iloc[i - 36:i, j].values); X = pd.DataFrame(F[i - 36:i]); X.insert(0, "c", 1.); k = y.notna() & X.notna().all(axis=1)
                    e = (y[k] - X[k].values @ np.linalg.lstsq(X[k].values, y[k].values, rcond=None)[0]).reindex(range(24, 35)).dropna(); mxi = max(mxi, abs(e.mean() / e.std() - s[j]))
            print(a, b, "empresas en el grupo y con puntuación:", ns[:6])
        print("futuro:", mx, " segundo cálculo:", mxi); sys.exit()
    D = {k: corre(b, f) for k, b in BL.items()}; Q = corre(BL["PRINCIPAL"], f, .2); E = externas()
    for k, d in D.items(): d.to_csv(RES / f"p77_series_{k}.csv")
    pd.to_pickle((D, Q, E, f), PR / "p77.pkl")
