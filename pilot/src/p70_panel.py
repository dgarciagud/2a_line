"""p70 · Panel de las acciones de Darwinex (lista del 24-12-2026) con las mismas funciones que p36 (precios y cuentas), p44 (capitalización) y p53 (reparación). Señales 2014-06..2026-11. Sin rentabilidades de ninguna estrategia.
Salida: data/processed/p70/panel.parquet, precios.pkl"""
import json, pickle, sys, time
from multiprocessing import get_context
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import p36_holdout as h
import p44_control_cap as c4
import p53_reparacion as r53
R = Path(__file__).resolve().parents[1]; O = R / "data/processed/p70"
p32, p30, p8 = h.p32, h.p30, h.p8
INI, FIN = pd.Timestamp("2014-06-01"), pd.Timestamp("2026-11-30")
U = pd.read_csv(R / "results/p65_universo_darwinex.csv")
G = {}


def precios():
    """p36.precios con dos carpetas y solo la lista."""
    (O / "yh").mkdir(exist_ok=True)
    for t in list(U.ticker) + ["SPY"]:
        f, d = O / "yh" / f"{t}.parquet", [R / "data/raw/yahoo", R / "data/raw/p70/yahoo"]
        if not f.is_symlink():
            f.symlink_to(next(x / f.name for x in d if (x / f.name).exists()))
    h.YD = O / "yh"
    return h.precios()


def ciks():
    """Ticker -> CIK por fecha: el de la composición histórica si estaba en el S&P 500; si no, el actual."""
    M = pd.read_parquet(h.MEMB).dropna(subset=["ticker", "cik"])
    M["p"] = M.fecha.dt.to_period("M")
    return {(t, p): int(c) for t, p, c in zip(M.ticker, M.p, M.cik)}, U.set_index("ticker").cik.astype(int).to_dict()


def fund(k):
    return p32.fund_bruto(dict(k), G["PX"], G["VAF"], G["sh"])


def cap(k):
    """p44.uno para un trozo del panel: recuento de acciones coherente y capitalización."""
    x, px, out = G["x"], G["px"], []
    for (t, cik), g in k:
        z, v = c4.recuentos(cik), G["VAF"][t].dropna()
        for i in g:
            if z is None or v.empty or not np.isfinite(px[i]):
                out.append((i, np.nan, "sin datos")); continue
            n, m = c4.elige(z, x.date.iloc[i], px[i], x.dolvol_126d.iloc[i], v)
            out.append((i, n * px[i], m))
    return out


def main():
    t0 = time.time()
    A, PX, VOL, VAF, spy = precios()
    me = pd.Series(A.index, A.index).groupby(A.index.to_period("M")).max()
    fechas = [pd.Timestamp(d) for d in me.values if INI <= d <= FIN]
    hist, hoy = ciks()
    pares = {}
    for t in U.ticker:
        for d in fechas:
            if np.isfinite(A.at[d, t]):
                pares.setdefault(hist.get((t, pd.Period(d, "M")), hoy[t]), {}).setdefault(t, set()).add(d)
    pares = [(c, list(v.items())) for c, v in pares.items()]
    G.update(PX=PX, VAF=VAF, sh=p30.acciones_pit(sorted(c for c, _ in pares)))
    ctx = get_context("fork")
    with ctx.Pool(4) as po:
        fu = pd.concat([f for f in po.map(fund, [pares[i::40] for i in range(40)], chunksize=1) if len(f)], ignore_index=True)
    print("cuentas", len(fu), round(time.time() - t0), "s", flush=True)
    sector = {t: p8.ff12(p30.sic_de(c)) for t, c in hoy.items()}
    x = p32.chars_precio(A, PX, VOL, spy, fechas).merge(p32.chars_fund(fu, sector), on=["ticker", "date"], how="inner").sort_values(["date", "ticker"]).reset_index(drop=True)
    G.update(x=x, px=PX.values[PX.index.get_indexer(x.date), PX.columns.get_indexer(x.ticker)])
    K = [(k, g.values) for k, g in pd.Series(range(len(x))).groupby([x.ticker.values, x.cik.values])]
    with ctx.Pool(4) as po:
        z = pd.DataFrame([r for l in po.map(cap, [K[i::40] for i in range(40)], chunksize=1) for r in l], columns=["i", "nuevo", "mot"]).set_index("i").sort_index()
    v = x.mktcap.values.astype(float)
    mal = np.isfinite(v) & (v > 0) & ~(np.abs(np.log(z.nuevo.values / v)) <= np.log(1.25)) & (z.mot.values != "sin datos")
    for c in c4.RATIOS:
        x[c] = x[c] * np.where(mal, v / z.nuevo.values, 1.)
    x["mktcap"] = np.where(mal, z.nuevo.values, v)
    x["market_equity"] = np.where(mal, np.log(np.where(z.nuevo.values > 0, z.nuevo.values, np.nan)), x.market_equity)
    print("capitalización corregida", int(mal.sum()), "de", len(x), round(time.time() - t0), "s", flush=True)
    L = sorted([(int(c), list(g)) for c, g in x[["cik", "date"]].drop_duplicates().sort_values("date").groupby("cik").date], key=lambda a: -len(a[1]))
    with ctx.Pool(4) as po:
        pd.DataFrame([r for l in po.imap(r53.empresa, L, chunksize=4) for r in l]).to_parquet(O / "partidas.parquet")
    r53.PROC = O
    x, _ = r53.repara(x, sector)
    x.to_parquet(O / "panel.parquet")
    (O / "precios.pkl").write_bytes(pickle.dumps((A, PX, VOL, spy, sector, fechas)))
    print("panel", x.shape, x.date.min(), x.date.max(), round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
