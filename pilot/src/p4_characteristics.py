"""Piloto S&P 500 · paso 4: las 46 características, en rango dentro de cada mes.

Fila = (mes de retorno t, sec_id). Todo lo que entra en la fila se conoce al
cierre de t-1:
  * mercado: market_panel.parquet (p1);
  * LME = precio de cierre de t-1 x acciones (último dato presentado <= t-1,
    ajustado por splits con vol_adj_factor);
  * contables: convenio Fama-French como en el panel CPZ (se actualizan en julio):
    para t en [julio y, junio y+1] se usa el 10-K del ejercicio cerrado en el año
    y-1, y solo si su fecha 'filed' es anterior a t (point-in-time); ratios de
    precio con la capitalización de diciembre de y-1 (si falta, LME).
Definiciones aproximadas a Freyberger, Neuhierl y Weber (2020) con etiquetas
XBRL; las diferencias se documentan en el informe del piloto.
Rango: (rank-1)/(n-1)-0.5 dentro del mes; NaN -> 0 (mediana), como en CPZ.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RAW = ROOT / "data" / "raw" / "edgar"
RES = ROOT / "results"
BARS = Path("/home/user/mlft/data/equities/market/sp500/daily_bars.parquet")

CHARS = ['A2ME', 'AC', 'AT', 'ATO', 'BEME', 'Beta', 'C', 'CF', 'CF2P', 'CTO', 'D2A',
         'D2P', 'DPI2A', 'E2P', 'FC2Y', 'IdioVol', 'Investment', 'Lev', 'LME', 'LT_Rev',
         'LTurnover', 'MktBeta', 'NI', 'NOA', 'OA', 'OL', 'OP', 'PCM', 'PM', 'PROF', 'Q',
         'r2_1', 'r12_2', 'r12_7', 'r36_13', 'Rel2High', 'Resid_Var', 'RNA', 'ROA', 'ROE',
         'S2P', 'SGA2S', 'Spread', 'ST_REV', 'SUV', 'Variance']


def norm(t: str) -> str:
    return t.upper().replace(".", "-").replace("/", "-")


def sdiv(a, b):
    b = b.where(b.abs() > 0)
    return a / b


def accounting(F: pd.DataFrame) -> pd.DataFrame:
    z = lambda c: F[c].fillna(0) if c in F else 0.0
    g = lambda c: F[c] if c in F else np.nan
    BE = g("SEQ") + z("TXDB") - z("PS")
    BE_l = g("SEQ_l") + z("TXDB_l") - z("PS_l")
    BE = BE.where(BE > 0)
    BE_l = BE_l.where(BE_l > 0)
    owc = (g("CA") - z("CASH")) - (g("CL") - z("DLC"))
    owc_l = (g("CA_l") - z("CASH_l")) - (g("CL_l") - z("DLC_l"))
    noa = (g("AT") - z("CASH")) - (g("AT") - z("DLC") - z("DLTT") - z("MIB") - z("PS") - g("SEQ"))
    noa_l = (g("AT_l") - z("CASH_l")) - (g("AT_l") - z("DLC_l") - z("DLTT_l") - z("MIB_l")
                                         - z("PS_l") - g("SEQ_l"))
    noa_l = noa_l.where(noa_l > 0)
    at_l = g("AT_l").where(g("AT_l") > 0)
    # beneficio bruto: SALE-COGS; si falta COGS, la etiqueta GrossProfit
    gp = (g("SALE") - g("COGS")).fillna(g("GP") if "GP" in F else np.nan)
    # beneficio operativo FNW: SALE-COGS-SGA-XINT; si falta el desglose, OI-XINT
    op = (g("SALE") - g("COGS") - z("SGA") - z("XINT")).fillna(g("OI") - z("XINT"))
    out = pd.DataFrame({
        "cik": F.cik, "fye": F.fye, "filed": F.filed, "filed_l": F.filed_l,
        "BE": BE, "AT_raw": g("AT"), "SALE": g("SALE"), "IB": g("IB"), "DVC": g("DVC"),
        "AC": sdiv(owc - owc_l, BE),
        "AT": np.log(g("AT").where(g("AT") > 0)),
        "ATO": sdiv(g("SALE"), noa_l),
        "C": sdiv(g("CASH"), g("AT")),
        "CF": sdiv(g("NI") + z("DP") - (owc - owc_l) - z("CAPX"), BE),
        "CF_num": g("IB") + z("DP"),
        "CTO": sdiv(g("SALE"), at_l),
        "D2A": sdiv(g("DP"), g("AT")),
        "DPI2A": sdiv((g("PPE") - g("PPE_l")) + (z("INV") - z("INV_l")), at_l),
        "FC2Y": sdiv(g("SGA") + z("XRD"), g("SALE")),
        "Investment": sdiv(g("AT"), at_l) - 1,
        "Lev": sdiv(z("DLTT") + z("DLC"), z("DLTT") + z("DLC") + g("SEQ")),
        "NI": np.log(sdiv(g("SHR_W"), g("SHR_W_l")).where(lambda s: s > 0)),  # se ajusta por splits en main
        "NOA": sdiv(noa, at_l),
        "OA": sdiv((g("CA") - g("CA_l")) - (z("CASH") - z("CASH_l"))
                   - ((g("CL") - g("CL_l")) - (z("DLC") - z("DLC_l")) - (z("TP") - z("TP_l")))
                   - z("DP"), at_l),
        "OL": sdiv(g("COGS") + z("SGA"), g("AT")),
        "OP": sdiv(op, BE),
        "PCM": sdiv(gp, g("SALE")),
        "PM": sdiv(g("OI"), g("SALE")),
        "PROF": sdiv(gp, BE),
        "RNA": sdiv(g("OI"), noa_l),
        "ROA": sdiv(g("IB"), at_l),
        "ROE": sdiv(g("IB"), BE_l),
        "SGA2S": sdiv(g("SGA"), g("SALE")),
    })
    return out


def cik_links(A: pd.DataFrame) -> pd.DataFrame:
    """sec_id -> CIK(s). Fuentes: company_tickers.json (tickers vigentes) y los
    CIK recuperados por nombre (p2c, con correcciones manuales documentadas).
    Se descartan reutilizaciones de ticker: el CIK debe tener algún 10-K con
    cierre entre 2 años antes y 1 año después del periodo de cotización."""
    m = pd.read_csv(RAW / "mapeo_ticker_cik.csv", parse_dates=["min", "max"])
    rec = pd.read_csv(RAW / "ciks_recuperados.csv").dropna(subset=["cik"])
    a = m.dropna(subset=["cik_str"]).assign(cik=lambda d: d.cik_str.astype(int), fuente="company_tickers")
    b = m.drop(columns="cik_str").merge(rec[["symbol", "cik"]], on="symbol").assign(fuente="nombre")
    L = pd.concat([a, b])[["sec_id", "symbol", "min", "max", "cik", "fuente"]]
    L["cik"] = L.cik.astype(int)
    fy = A.groupby("cik").fye.agg(["min", "max"]).rename(columns={"min": "f0", "max": "f1"})
    L = L.join(fy, on="cik")
    # el CIK debe presentar 10-K ya cuando el símbolo empieza a cotizar en la muestra
    # (si no, es otra empresa que heredó el ticker) y seguir haciéndolo después
    ok = (L.f1 >= L["min"] - pd.DateOffset(years=1)) & (L.f0 <= L["min"] + pd.DateOffset(years=1))
    L[~ok].to_csv(RES / "p4_mapeos_descartados.csv", index=False)
    sys.path.insert(0, str(Path(__file__).parent))
    from p2b_names import EXCLUDE
    bad = {(a, b) for a, b, _ in EXCLUDE}
    L = L[ok & ~L.apply(lambda r: (r.sec_id, r.cik) in bad, axis=1)].drop_duplicates(["sec_id", "cik"])
    from p2b_names import MANUAL_LINKS
    L = pd.concat([L, pd.DataFrame([{"sec_id": a, "cik": b, "fuente": "manual: " + c}
                                    for a, b, c in MANUAL_LINKS])]).drop_duplicates(["sec_id", "cik"])
    L.to_csv(RES / "p4_enlaces_secid_cik.csv", index=False)
    return L[["sec_id", "cik"]]


def latest_by_end(s: pd.DataFrame) -> pd.DataFrame:
    """Para cada fecha de presentación, el dato con la fecha de referencia ('end')
    más reciente conocida hasta entonces: evita tomar comparativos antiguos
    (ya reexpresados por splits) como si fueran el dato vigente."""
    s = s.sort_values(["filed", "end", "p"], ascending=[True, True, False])
    s = s[s.end >= s.end.cummax()]
    return s.groupby("filed").tail(1)


def split_adjusted_shares(P: pd.DataFrame, S: pd.DataFrame, links: dict) -> pd.Series:
    """Acciones al cierre de t-1: dato vigente con filed <= fin de t-1 (portada dei,
    si no balance; si no hay ninguno en 550 días, media ponderada básica), llevado
    a la base de splits de t-1 con el factor acumulado de volumen de AlgoSeek.
    BRK: la media ponderada está en equivalentes de clase A -> x1500 (clase B)."""
    bars = pd.read_parquet(BARS, columns=["sec_id", "date", "vol_adj_factor"])
    bars["date"] = pd.to_datetime(bars.date)
    bars = bars.sort_values("date")
    S = S.assign(p=S.src.map({"dei": 0, "us-gaap": 1, "wavg": 2}))
    P = P.copy()
    P["form_date"] = P.date - pd.offsets.MonthEnd(1)
    out = []
    for sid, g in P.groupby("sec_id"):
        s_all = S[S.cik.isin(links.get(sid, []))]
        if s_all.empty:
            continue
        g = g.sort_values("form_date")
        b = bars[bars.sec_id == sid]
        js = []
        for prim in (True, False):
            s = s_all[s_all.src != "wavg"] if prim else s_all[s_all.src == "wavg"]
            if s.empty:
                continue
            s = latest_by_end(s)
            j = pd.merge_asof(g[["form_date"]].reset_index(), s[["filed", "end", "shares", "src"]],
                              left_on="form_date", right_on="filed", direction="backward")
            j = j[(j.form_date - j.end) <= pd.Timedelta(days=550)].dropna(subset=["shares"])
            js.append(j.set_index("index"))
        if not js:
            continue
        j = js[0] if len(js) == 1 else js[0].combine_first(js[1])
        j = j.reset_index().sort_values("end")
        j = pd.merge_asof(j, b[["date", "vol_adj_factor"]].rename(columns={"date": "end", "vol_adj_factor": "vaf_end"}),
                          on="end", direction="nearest")
        out.append(j.set_index("index")[["shares", "vaf_end", "src"]])
    J = pd.concat(out)
    P = P.join(J)
    brk = P.symbol_formacion.str.startswith("BRK") & (P.src == "wavg")
    P.loc[brk, "shares"] *= 1500
    return P.shares * P.vol_adj_factor_fin_mes / P.vaf_end


def main():
    P = pd.read_parquet(PROC / "market_panel.parquet")
    A = accounting(pd.read_parquet(PROC / "fundamentals_pit.parquet"))
    S = pd.read_parquet(PROC / "shares_pit.parquet")
    L = cik_links(A)
    links = L.groupby("sec_id").cik.apply(list).to_dict()
    P["cik"] = P.sec_id.map(lambda x: links.get(x, [np.nan])[0])  # informativo

    # ---- capitalización y rotación ----
    P["shares"] = split_adjusted_shares(P, S, links)
    P["LME"] = P.close_fin_mes * P.shares
    P["LTurnover"] = P.vol_mes / P.shares
    P["y"] = np.where(P.date.dt.month >= 7, P.date.dt.year, P.date.dt.year - 1)
    dec = P[P.date.dt.month == 1][["sec_id", "y", "LME"]].rename(columns={"LME": "ME_dec"})
    dec["y"] = dec.y + 1  # fila de enero y (formación dic y-1) -> ventana julio y .. junio y+1
    P = P.merge(dec, on=["sec_id", "y"], how="left")
    P["ME_r"] = P.ME_dec.fillna(P.LME)

    # ---- contables point-in-time ----
    A = A.sort_values("filed")
    A["fyear"] = A.fye.dt.year
    rows = []
    for sid, g in P.groupby("sec_id"):
        a = A[A.cik.isin(links.get(sid, []))]
        if a.empty:
            continue
        for idx, r in g[["date", "y"]].iterrows():
            ok = a[(a.fyear <= r.y - 1) & (a.fyear >= r.y - 2) & (a.filed < r.date - pd.offsets.MonthEnd(1) + pd.Timedelta(days=1))]
            if len(ok):
                rows.append((idx, ok.sort_values("fye").index[-1]))
    ii = pd.DataFrame(rows, columns=["p", "a"])
    acc = A.loc[ii.a].reset_index(drop=True)
    acc.index = ii.p.values
    acc = acc.drop(columns=["cik"])
    P = P.join(acc)
    P["stale"] = P.fyear < P.y - 1
    # NI (emisión neta): las acciones medias de cada 10-K están en la base de splits
    # de su fecha de presentación -> se corrige con el factor de AlgoSeek entre ambas
    bars = pd.read_parquet(BARS, columns=["sec_id", "date", "vol_adj_factor"])
    bars["date"] = pd.to_datetime(bars.date)
    bars = bars.sort_values("date")
    def vaf(col):
        q = P[["sec_id", col]].dropna().reset_index().sort_values(col)
        q = pd.merge_asof(q, bars.rename(columns={"date": col}), on=col, by="sec_id", direction="nearest")
        return q.set_index("index").vol_adj_factor.reindex(P.index)
    P["NI"] = P.NI - np.log(vaf("filed") / vaf("filed_l")).fillna(0)
    ME = P.ME_r
    P["A2ME"] = sdiv(P.AT_raw, ME)
    P["BEME"] = sdiv(P.BE, ME)
    P["CF2P"] = sdiv(P.CF_num, ME)
    P["D2P"] = sdiv(P.DVC, ME)
    P["E2P"] = sdiv(P.IB, ME)
    P["Q"] = sdiv(P.AT_raw + ME - P.BE.fillna(0), P.AT_raw)
    P["S2P"] = sdiv(P.SALE, ME)

    raw = P[["date", "sec_id", "ret", "cik"] + CHARS].copy()
    raw.to_parquet(PROC / "chars_raw.parquet", index=False)
    cov = raw[CHARS].notna().groupby(raw.date.dt.year).mean().T.round(2)
    cov.to_csv(RES / "p4_cobertura_46.csv")
    print("cobertura media 2018-2021 (sin imputar):\n",
          cov.loc[:, 2018:].mean(axis=1).sort_values().to_string())

    R = raw[["date", "sec_id", "ret"]].copy()
    for c in CHARS:
        rk = raw.groupby("date")[c].rank(method="average")
        n = raw.groupby("date")[c].transform("count")
        R[c] = ((rk - 1) / (n - 1) - 0.5).fillna(0.0).astype("float32")
    R["y_rank"] = R.groupby("date").ret.rank(method="average")
    R["y_rank"] = (R.y_rank - 1) / (R.groupby("date").ret.transform("count") - 1) - 0.5
    R["n_t"] = R.groupby("date").ret.transform("count")
    R["w_t"] = 1.0 / R.n_t
    R.to_parquet(PROC / "chars_ranked.parquet", index=False)
    print(R.shape, "CIK asignado en", f"{P.cik.notna().mean():.1%}", "de las filas")


if __name__ == "__main__":
    main()
