"""p73b: las seis señales contables trimestrales publicadas de OSAP (todas las Predictor/Accounting con datos trimestrales), rehechas con las cuentas de la SEC, a cierre de mes. Sin rentabilidades.
  EarningsSurprise, RevenueSurprise  niq_su y saleq_su de p72 | ChTax cambio anual del impuesto trimestral / activos de hace un año | NumEarnIncrease trimestres seguidos (hasta 8) con más beneficio que un año antes
  roaq beneficio trimestral / activos del trimestre anterior | Cash caja e inversiones a corto / activos
Cada mes: último 10-Q/10-K publicado antes del cierre del mes, ejercicio cerrado hace <= 210 días. Salida: data/processed/p73/sec.parquet (cik, mes, señales)."""
import json, sys, time
from multiprocessing import Pool
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import p72_cuentas as c
D, E, R = c.D, c.E, c.R; O = R / "data/processed/p73"
c.T.update(TAX=["IncomeTaxExpenseBenefit"], STI=["ShortTermInvestments", "MarketableSecuritiesCurrent", "AvailableForSaleSecuritiesDebtSecuritiesCurrent", "AvailableForSaleSecuritiesCurrent"], CSTI=["CashCashEquivalentsAndShortTermInvestments"])
Q = ["EarningsSurprise", "RevenueSurprise", "ChTax", "NumEarnIncrease", "roaq", "Cash"]


def uno(k):
    f, F = E / "companyfacts" / f"CIK{k:010d}.json", c.presentaciones(k)
    if F is None or not f.exists():
        return None
    P = F[F.form.isin(["10-Q", "10-K", "10-KT", "10-QT"]) & (F.reportDate != "") & (F.filingDate >= "2010-06-01")]; H, out = c.Hechos(json.loads(f.read_text())), []
    for fd, rd, h, a in P[["filingDate", "reportDate", "hora", "accessionNumber"]].itertuples(index=False):
        FD, e = np.datetime64(fd), np.datetime64(rd); r = dict(cik=k, accn=a, hora=h, fin=pd.Timestamp(e))
        s = lambda i, z: next((v for t in c.T[i] if np.isfinite(v := H.val(i, t, FD, z)[0])), np.nan)  # noqa: E731
        d = np.full(9, np.nan)
        for t in c.T["NI"]:
            v = np.array([H.trim("NI", t, FD, e - int(round(91.31 * i)) * D) for i in range(13)]); d = np.where(np.isnan(d), v[:9] - v[4:13], d)
            if "roaq" not in r and np.isfinite(v[0]):
                a1 = s("AT", e - 91 * D); r["roaq"] = v[0] / a1 if a1 > 0 else np.nan
        if np.isfinite(d[0]):
            r["NumEarnIncrease"] = float(np.argmin(np.r_[d[:8] > 0, False]))
        a4 = s("AT", e - 365 * D)
        for t in c.T["TAX"]:
            r["ChTax"] = (H.trim("TAX", t, FD, e) - H.trim("TAX", t, FD, e - 365 * D)) / a4 if a4 > 0 else np.nan
        at, ca = s("AT", e), np.nanmax([s("CASH", e) + np.nan_to_num(s("STI", e)), s("CSTI", e)]) if at_ok(s, e) else np.nan
        r["Cash"] = ca / at if at > 0 else np.nan
        out.append(r)
    return pd.DataFrame(out)


def at_ok(s, e):
    return np.isfinite(s("CASH", e)) or np.isfinite(s("CSTI", e))


def main():
    t0 = time.time(); X = pd.read_parquet(c.O / "informes.parquet")
    with Pool(4) as po:
        Y = pd.concat([z for z in po.map(uno, sorted(X.cik.unique().tolist()), chunksize=8) if z is not None and len(z)], ignore_index=True)
    Y = Y.merge(X[["cik", "accn", "niq_su", "saleq_su"]].rename(columns={"niq_su": "EarningsSurprise", "saleq_su": "RevenueSurprise"}), on=["cik", "accn"], how="left").sort_values(["cik", "hora"])
    Y = Y[Y.fin > Y.groupby("cik").fin.cummax().groupby(Y.cik).shift(1).fillna(pd.Timestamp("1990"))]
    me = pd.DataFrame({"corte": pd.date_range("2011-12-31", "2026-11-30", freq="ME") + pd.Timedelta(hours=16)}); me["mes"] = me.corte.dt.to_period("M")
    M = me.merge(pd.DataFrame({"cik": Y.cik.unique()}), how="cross").sort_values("corte")
    M = pd.merge_asof(M, Y[["cik", "hora", "fin"] + Q].sort_values("hora"), left_on="corte", right_on="hora", by="cik", allow_exact_matches=False)
    M = M[(M.corte - M.fin).dt.days <= 210]; M["mes"] = M.mes.astype(str); M[["cik", "mes"] + Q].to_parquet(O / "sec.parquet"); print("filas", len(M), "s", round(time.time() - t0))
    print(M.groupby(M.mes.str[:4])[Q].agg(lambda x: x.notna().mean()).round(2).iloc[::2].to_string())


def valida():
    M = pd.read_parquet(O / "sec.parquet"); en = pd.read_csv(R / "data/processed/p70/enlace_cpz.csv"); en.columns = ["ticker", "fid"]
    en = en.merge(pd.read_parquet(O.parent / "p56/enlace.parquet")[["fid", "permno"]], on="fid").merge(pd.read_parquet(O.parent / "p70/panel.parquet", columns=["ticker", "cik"]).drop_duplicates("ticker", keep="last"), on="ticker")
    D_ = R / "data/raw/osap_firma"; s = pd.read_parquet(D_ / "senales.parquet", columns=["permno", "yyyymm"] + Q[:4]).merge(pd.read_parquet(D_ / "trimestrales2.parquet"), on=["permno", "yyyymm"], how="outer").merge(en[["permno", "cik"]], on="permno")
    s["mes"] = pd.PeriodIndex(s.yyyymm.astype(int).astype(str), freq="M"); M["m0"] = pd.PeriodIndex(M.mes, freq="M"); T = {}
    for l in (0, 1, 2):
        z = M.assign(mes=M.m0 + l).merge(s[["cik", "mes"] + Q], on=["cik", "mes"], suffixes=("", "_o")); z = z[(z.mes >= "2013-01") & (z.mes <= "2025-12")]
        T[f"OSAP {l} meses después"] = {q: z.groupby("mes")[[q, q + "_o"]].apply(lambda g: g.corr("spearman").iloc[0, 1]).mean() for q in Q}
    print("empresas", z.cik.nunique()); print(pd.DataFrame(T).round(2).to_string())


if __name__ == "__main__":
    main(); valida()
