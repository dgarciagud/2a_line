"""p70 · Las 26 características con las definiciones de CPZ (cuentas anuales que se renuevan cada julio, p3/p4) y sus variantes. Función: academicas(x, A, PX, ff, div). Ejecutado: compara cada variante con CPZ (misma empresa y mes, 2014-07..2016-12). Sin rentabilidades de carteras."""
import json, pickle, sys
from multiprocessing import get_context
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import p3_fundamentals as p3, p4_characteristics as p4
R = Path(__file__).resolve().parents[1]; O = R / "data/processed/p70"; E = R / "data/raw/edgar"
CONT = ["AC", "C", "CF", "CTO", "DPI2A", "Investment", "Lev", "NOA", "OA", "OP", "PM", "PROF", "ROA", "ROE"]
NUM = ["BE", "CF_num", "DVC", "IB", "SALE"]


def anual(c):
    """Registros anuales de una empresa con la fecha del 10-K original."""
    g, s = p3.CF / f"CIK{c:010d}.json", E / f"submissions/CIK{c:010d}.json"
    if not g.exists() or not s.exists():
        return None
    j = json.loads(s.read_text()); P = [j["filings"]["recent"]] + [json.loads((E / "submissions_extra" / e["name"]).read_text()) for e in j["filings"].get("files", []) if (E / "submissions_extra" / e["name"]).exists()]
    f = pd.concat([pd.DataFrame({k: q[k] for k in ("accessionNumber", "form", "filingDate", "reportDate")}) for q in P])
    f = f[f.form.isin(["10-K", "10-K405", "10-KT", "10-K/A"]) & (f.reportDate != "")]
    d = p3.facts_long(json.loads(g.read_text()))
    if d.empty or f.empty:
        return None
    r = p3.annual_records(d, f)
    return r.assign(cik=c) if len(r) else None


def cuentas(ciks):
    with get_context("fork").Pool(4) as po:
        return p4.accounting(pd.concat([r for r in po.imap(anual, sorted(ciks), chunksize=4) if r is not None], ignore_index=True)).sort_values("filed").reset_index(drop=True)


def asigna(x, F):
    """Ejercicio cerrado en y-1 (o y-2 si aún no se conoce) para retornos de julio y a junio y+1, presentado antes de la señal."""
    t = x.date.dt.to_period("M") + 1
    y = (t.dt.year - (t.dt.month < 7)).values
    F = F.assign(fy=F.fye.dt.year)
    f = x[["cik", "date"]].assign(y=y, i=np.arange(len(x))).drop_duplicates(["cik", "date"]).merge(F[["cik", "fy", "fye", "filed"]].assign(a=F.index), on="cik")
    f = f[(f.fy <= f.y - 1) & (f.fy >= f.y - 2) & (f.filed < f.date)].sort_values("fye").drop_duplicates(["cik", "date"], keep="last")
    return x[["cik", "date"]].merge(f[["cik", "date", "a"]], on=["cik", "date"], how="left").a.values, y


def academicas(x, A, PX, ff, F, div=None, variantes=False):
    x = x.reset_index(drop=True)
    a, y = asigna(x, F)
    K = F[CONT + NUM].reindex(a).reset_index(drop=True)
    o = K[CONT].copy()
    me = x.mktcap.where(x.mktcap > 0)
    dic = x.assign(yy=x.date.dt.year + 1, me=me)[x.date.dt.month == 12].drop_duplicates(["ticker", "yy"]).set_index(["ticker", "yy"]).me
    md = pd.Series(dic.reindex(pd.MultiIndex.from_arrays([x.ticker, y])).values)
    md = md.fillna(me)
    for k, v in (("BEME", "BE"), ("E2P", "IB"), ("S2P", "SALE"), ("CF2P", "CF_num"), ("D2P", "DVC")):
        o[k], o[k + "_mes"] = K[v] / md, K[v] / me
    r = A.pct_change(fill_method=None)
    f3 = ff.reindex(A.index)
    M = np.column_stack([np.ones(len(A)), f3[["mkt", "smb", "hml"]].values])
    ex = r.sub(f3.rf.fillna(0), axis=0).values
    pos = {c: i for i, c in enumerate(A.columns)}
    W = {}
    lr, lm = np.log1p(r).rolling(3).sum().values, np.log1p(f3.mkt + f3.rf).rolling(3).sum().values
    for d in x.date.unique():
        i = A.index.get_loc(d)
        q = {}
        for nom, n, k in (("ff3_21", 21, 4), ("ff3_60", 60, 4), ("capm_60", 60, 2), ("ff3_252", 252, 4)):
            Y, X = ex[max(0, i - n + 1):i + 1], M[max(0, i - n + 1):i + 1, :k]
            ok = np.isfinite(X).all(1); Y, X = Y[ok], X[ok]; m = np.isfinite(Y)
            Z = np.where(m, Y, 0.)
            e = (Z - X @ np.linalg.lstsq(X, Z, rcond=None)[0]) * m if len(X) > k + 3 else np.full(Y.shape, np.nan)
            q[nom] = np.where(m.sum(0) >= .7 * n, np.sqrt((e ** 2).sum(0) / np.maximum(m.sum(0) - k, 1)), np.nan)
        L3, m3, r1 = lr[max(0, i - 755):i + 1], lm[max(0, i - 755):i + 1], r.values[max(0, i - 251):i + 1]
        ok = np.isfinite(L3) & np.isfinite(m3)[:, None]; n = np.maximum(ok.sum(0), 1)
        a0, b0 = np.where(ok, L3, 0.), np.where(ok, m3[:, None], 0.); a0, b0 = (a0 - a0.sum(0) / n) * ok, (b0 - b0.sum(0) / n) * ok
        s1 = np.where(np.isfinite(r1).sum(0) >= 120, np.nanstd(r1, axis=0), np.nan)
        q["fp"] = np.where(n >= 250, (a0 * b0).sum(0) / np.sqrt((a0 ** 2).sum(0) * (b0 ** 2).sum(0)), np.nan) * s1
        W[d] = q
    c = x.ticker.map(pos).values
    for k in ("ff3_21", "ff3_60", "capm_60", "ff3_252", "fp"):
        o[k] = [W[d][k][j] for d, j in zip(x.date, c)]
    if div is not None:                                                   # dividendos de 12 meses por acción (base de hoy) entre el precio de la señal
        D12 = div[0].reindex(A.index).fillna(0).rolling(252, min_periods=200).sum()
        o["D2P_cot"] = (D12 / div[1].reindex(A.index)).values[A.index.get_indexer(x.date), c]
    for k in ("ret_12_1", "prc_highprc_252d", "beta_252d", "rvol_21d", "ivol_252d", "ret_1_0", "market_equity"):
        o[k] = x[k].values
    return o.replace([np.inf, -np.inf], np.nan)


def dividendos(ts):
    D = {t: pd.read_parquet(O / "yh" / f"{t}.parquet").set_index("date") for t in ts}
    return pd.DataFrame({t: d["div"] for t, d in D.items()}), pd.DataFrame({t: d["close"] for t, d in D.items()})


if __name__ == "__main__":
    import p50_mezcla as z
    x = pd.read_parquet(O / "panel.parquet"); A, PX, VOL, spy, sector, fechas = pickle.loads((O / "precios.pkl").read_bytes())
    ff = pd.read_parquet(R / "data/processed/ext2026/ff_daily.parquet")
    F = cuentas(x.cik.astype(int).unique()); F.to_parquet(O / "anuales.parquet")
    o = academicas(x, A, PX, ff, F, dividendos(A.columns)); o.insert(0, "ticker", x.ticker); o.insert(1, "date", x.date)
    o.to_parquet(O / "academicas_todas.parquet")
    en = pd.read_csv(O / "enlace_cpz.csv", index_col=0).iloc[:, 0]
    f = o[(o.date < "2016-12-01") & o.ticker.isin(en.index)].copy(); f["permno"] = f.ticker.map(en); f["mes"] = f.date.dt.to_period("M") + 1
    p = pd.read_parquet(z.n.m.PANEL, columns=["permno", "date"] + z.n.C26, filters=[("date", ">=", pd.Timestamp("2014-07-01"))]); p["mes"] = p.date.dt.to_period("M")
    c = f.merge(p, on=["permno", "mes"], suffixes=("", "_c"))
    V = {k: [k] for k in CONT} | {k: [k, k + "_mes"] for k in ("BEME", "E2P", "S2P", "CF2P")} | {"D2P": ["D2P", "D2P_mes", "D2P_cot"], "Beta": ["beta_252d", "fp"], "r12_2": ["ret_12_1"], "Rel2High": ["prc_highprc_252d"], "ST_REV": ["ret_1_0"], "LME": ["market_equity"]}
    V |= {k: ["ff3_21", "ff3_60", "capm_60", "ff3_252", "rvol_21d", "ivol_252d"] for k in ("IdioVol", "Resid_Var")}
    print("filas", len(c)); T = {}
    for k in z.n.C26:
        kc = k + "_c" if k + "_c" in c else k
        T[k] = {v: (round(float(np.nanmean([g[v].corr(g[kc], method="spearman") for _, g in c.groupby("mes")])), 3), round(float(c[v].notna().mean()), 2)) for v in V[k]}
        print(k, T[k])
