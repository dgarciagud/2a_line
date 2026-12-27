"""p70 · Las 26 características de CPZ calculadas con Yahoo y la SEC. Cada definición se eligió SOLO por su parecido con CPZ (misma empresa y mes, 2014-07..2016-12), sin mirar rentabilidades de carteras.
Cuentas: último 10-K del ejercicio cerrado en y-1 para retornos de julio y a junio y+1, solo si se presentó antes de la señal. Ratios de precio con la capitalización de diciembre de y-1.
Rarezas de CPZ que se copian porque el modelo las aprendió: AC y OA restan la deuda a corto; D2P es dividendo por acción / capitalización total; IdioVol lleva un mes de retraso.
Salida: carac_lista.parquet (Darwinex) y carac_sp.parquet (S&P 500 con miembros históricos, señales 2016-12..2020-05, para reentrenar sin sesgo de lista)."""
import json, pickle, sys
from multiprocessing import get_context
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import p3_fundamentals as p3, p70_academicas as q
O, R = q.O, q.R
VEN = {"V1": ["Revenues"], "V2": ["SalesRevenueNet"], "V3": ["RevenueFromContractWithCustomerExcludingAssessedTax"], "VI": ["InterestAndDividendIncomeOperating"], "VN": ["NoninterestIncome"],
       "VO": ["RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueGoodsNet", "RegulatedAndUnregulatedOperatingRevenue", "RealEstateRevenueNet", "HealthCareOrganizationRevenue", "OilAndGasRevenue"]}
p3.ITEMS |= {"CHE": ["CashCashEquivalentsAndShortTermInvestments"], "STI": ["ShortTermInvestments", "MarketableSecuritiesCurrent", "AvailableForSaleSecuritiesCurrent", "AvailableForSaleSecuritiesDebtSecuritiesCurrent"],
             "STB": ["ShortTermBorrowings", "CommercialPaper"], "LTC": ["LongTermDebtCurrent", "LongTermDebtAndCapitalLeaseObligationsCurrent"], "DC": ["DebtCurrent"], "PPEG": ["PropertyPlantAndEquipmentGross"],
             "PTI": ["IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest", "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments"]} | VEN
p3.FLOWS |= {"PTI"} | set(VEN)
p3.ITEMS["COGS"] = p3.ITEMS["COGS"] + ["CostOfGoodsAndServiceExcludingDepreciationDepletionAndAmortization", "CostOfGoodsSoldExcludingDepreciationDepletionAndAmortization", "CostOfServices"]
C26 = ["BEME", "E2P", "S2P", "CF2P", "D2P", "ROE", "OP", "CF", "PM", "PROF", "ROA", "CTO", "r12_2", "Rel2High", "Investment", "DPI2A", "NOA", "OA", "AC", "Lev", "C", "Beta", "IdioVol", "Resid_Var", "ST_REV", "LME"]


def anuales(ciks):
    f = O / "anuales_def.parquet"
    if not f.exists():
        with get_context("fork").Pool(4) as po:
            pd.concat([r for r in po.imap(q.anual, sorted(ciks), chunksize=4) if r is not None], ignore_index=True).to_parquet(f)
    return pd.read_parquet(f)


def cuentas(F):
    F = F.copy()
    Z = lambda c: F[c].fillna(0) if c in F else 0.  # noqa: E731
    pos = lambda s: s.where(s > 0)  # noqa: E731
    F["SALE"] = pd.concat([F[k] for k in ("V1", "V2", "V3") if k in F] + [F.VI + F.VN], axis=1).max(axis=1).fillna(F.VO)
    for s in ("", "_l"):
        F["CH" + s] = F["CHE" + s].fillna((Z("CASH" + s) + Z("STI" + s)).where(F["CASH" + s].notna()))
        F["DL" + s] = F["DC" + s].fillna(Z("STB" + s) + Z("LTC" + s))
    be = lambda s: pos(F["SEQ" + s] + Z("TXDB" + s) - Z("PS" + s))  # noqa: E731
    BE, at = be(""), pos(F.AT_l)
    d = lambda c: F[c] - F[c + "_l"]  # noqa: E731
    owc = d("CA") - d("CH") - d("CL") - d("DL")
    oi = F.OI.fillna(F.PTI + Z("XINT"))
    gp = (F.SALE - F.COGS).fillna(F.GP)
    noa = (F.AT - F.CH) - (F.AT - F.DL - Z("DLTT") - Z("MIB") - Z("PS") - F.SEQ)
    o = pd.DataFrame({"cik": F.cik, "fye": F.fye, "filed": F.filed, "BE": BE, "IB": F.IB, "SALE": F.SALE, "CFN": F.IB + Z("DP") + Z("TXDB"), "DVC": F.DVC,
                      "ROE": F.IB / be("_l"), "OP": (oi + Z("DP") - Z("XINT")) / BE, "CF": (F.NI + Z("DP") - Z("CAPX")) / BE, "PM": oi / pos(F.SALE), "PROF": gp / BE, "ROA": F.IB / at, "CTO": F.SALE / at, "Investment": F.AT / at - 1,
                      "DPI2A": (d("PPEG").fillna(d("PPE")) + Z("INV") - Z("INV_l")) / at, "NOA": noa / at, "OA": owc / at, "AC": owc / BE, "Lev": (Z("DLTT") + F.DL) / (Z("DLTT") + F.DL + F.SEQ), "C": F.CH / F.AT})
    return o.replace([np.inf, -np.inf], np.nan)


def carac(x, A, PX, ff, F, div=None):
    """x: ticker, date, cik, mktcap, ret_12_1, prc_highprc_252d, ret_1_0. Devuelve las 26 en bruto."""
    x = x.reset_index(drop=True)
    a, y = q.asigna(x, F)
    K = F.reindex(a).reset_index(drop=True)
    me = x.mktcap.where(x.mktcap > 0)
    dic = x.assign(yy=x.date.dt.year + 1, me=me)[x.date.dt.month == 12].drop_duplicates(["ticker", "yy"]).set_index(["ticker", "yy"]).me
    md = pd.Series(dic.reindex(pd.MultiIndex.from_arrays([x.ticker, y])).values).fillna(me)
    o = K[[c for c in C26 if c in K]].copy()
    o["BEME"], o["E2P"], o["S2P"], o["CF2P"] = K.BE / md, K.IB / md, K.SALE / md, K.CFN / md
    f, c = A.index.get_indexer(x.date), A.columns.get_indexer(x.ticker)
    px = PX.values[f, c]
    if div is not None:
        dps = (div[0].reindex(A.index).fillna(0).rolling(252, min_periods=200).sum() / div[1].reindex(A.index)).values[f, c] * px
    else:
        dps = (K.DVC.fillna(0).where(K.cik.notna()) / me * px).values
    o["D2P"] = dps / md
    r = A.pct_change(fill_method=None)
    f3 = ff.reindex(A.index)
    M, ex = np.column_stack([np.ones(len(A)), f3[["mkt", "smb", "hml"]].values]), r.sub(f3.rf, axis=0).values
    lr, lm = np.log1p(r).rolling(3).sum().values, np.log1p(f3.mkt + f3.rf).rolling(3).sum().values
    sal = {k: np.full(len(x), np.nan) for k in ("IdioVol", "Resid_Var", "Beta")}
    for d, g in x.groupby("date").indices.items():
        i, j = A.index.get_loc(d), c[g]
        for k, n, l in (("IdioVol", 21, 21), ("Resid_Var", 42, 0)):
            Y, X = ex[i - l - n + 1:i - l + 1][:, j], M[i - l - n + 1:i - l + 1]
            ok = np.isfinite(X).all(1); Y, X = Y[ok], X[ok]; m = np.isfinite(Y); Y = np.where(m, Y, 0.)
            sal[k][g] = np.where(m.sum(0) > .7 * n, ((Y - X @ np.linalg.lstsq(X, Y, rcond=None)[0]) ** 2).sum(0), np.nan) if ok.sum() > .7 * n else np.nan
        L3, m3, r1 = lr[max(0, i - 755):i + 1][:, j], lm[max(0, i - 755):i + 1], r.values[max(0, i - 251):i + 1][:, j]
        ok = np.isfinite(L3) & np.isfinite(m3)[:, None]; n = np.maximum(ok.sum(0), 1)
        u, v = np.where(ok, L3, 0.), np.where(ok, m3[:, None], 0.); u, v = (u - u.sum(0) / n) * ok, (v - v.sum(0) / n) * ok
        s1 = np.where(np.isfinite(r1).sum(0) >= 120, np.nanstd(r1, axis=0), np.nan)
        sal["Beta"][g] = np.where(n >= 250, (u * v).sum(0) / np.sqrt((u ** 2).sum(0) * (v ** 2).sum(0)), np.nan) * s1
    for k, v in sal.items():
        o[k] = v
    o["r12_2"], o["Rel2High"], o["ST_REV"], o["LME"] = x.ret_12_1, x.prc_highprc_252d, x.ret_1_0, me
    v = r.rolling(42, min_periods=28).var().values[f, c]                   # para la regla de volatilidad de p49 (Variance)
    return pd.concat([x[["ticker", "date", "cik"]], o[C26].replace([np.inf, -np.inf], np.nan), pd.Series(v, name="Variance")], axis=1)


def ff_diario():
    """Factores diarios de French; los días que aún no ha publicado se completan con SPY como mercado y ceros."""
    ff = pd.read_parquet(R / "data/processed/ext2026/ff_daily.parquet")[["mkt", "smb", "hml", "rf"]]
    spy = pickle.loads((O / "precios.pkl").read_bytes())[3].pct_change()
    n = spy[spy.index > ff.index[-1]]
    return pd.concat([ff, pd.DataFrame({"mkt": n - ff.rf.iloc[-1], "smb": 0., "hml": 0., "rf": ff.rf.iloc[-1]})])


def main():
    import p32_referencia_v2 as ref
    x = pd.read_parquet(O / "panel.parquet"); A, PX, *_ = pickle.loads((O / "precios.pkl").read_bytes())
    S = [s for s in ref.segmentos()[:2]]
    F = cuentas(anuales(set(x.cik.astype(int)) | set(pd.concat([s[1].cik for s in S]).dropna().astype(int)))).sort_values("filed").reset_index(drop=True)
    ff = ff_diario()
    carac(x, A, PX, ff, F, q.dividendos(A.columns)).to_parquet(O / "carac_lista.parquet")
    b = []
    for s in S:
        y = s[1].dropna(subset=["cik"]); y = y.assign(cik=y.cik.astype(int))
        b.append(carac(y, s[2], s[3], ff, F).assign(seg=s[0]))
    b = pd.concat(b); b = b[(b.date >= "2015-01-01") & (b.date < "2020-06-01")]
    b.to_parquet(O / "carac_sp.parquet")
    print("S&P", b.groupby("date").size().iloc[::12].to_dict())


if __name__ == "__main__":
    main()
