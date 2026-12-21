"""Piloto · paso 20: capitalización mensual y ratios contra valor de mercado (2018-2026).

Los precios nuevos (p17) están ajustados por splits a la base de hoy; las acciones
de EDGAR, en la base de cada fecha. Se llevan las acciones a la base de hoy:
  * splits detectados en cada serie de acciones (portada dei, balance us-gaap,
    media ponderada de 10-K/10-Q) como saltos entre observaciones consecutivas con
    un ratio de split exacto (±4 %: 3:2, 2, 3, 4, 5, 10, 20, 50... o inversos);
  * acciones en base de hoy = acciones × producto de los splits posteriores a su fecha;
  * capitalización al cierre de t-1 = precio ajustado × acciones en base de hoy
    (dato vigente presentado ≤ t-1, ≤ 550 días; prioridad dei > us-gaap > media).
Validación: LME frente al piloto AlgoSeek (2018-2021).

Ratios (definiciones de p4): A2ME, BEME, CF2P, D2P, E2P, Q, S2P, más LME y LTurnover.
Tres variantes:
  dic      contables de julio (estrictos) y capitalización de diciembre (Fama-French, como p4)
  actual   contables de julio y capitalización del mes anterior (Asness-Frazzini 2013)
  actual_q contables del último 10-K/10-Q (p19) y capitalización del mes anterior
No están en el preregistro de p18: análisis exploratorio.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, "/home/user/tfm_2a/src")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

import p3_fundamentals as p3
import p4_characteristics as p4
import p18_oos_2022_2026 as m
import p19_quarterly as q
from common import sharpe
from hypotheses import HYP

EXT, RES = m.EXT, m.RES
OUT = EXT / "ratios"
OUT.mkdir(exist_ok=True)
NICE = np.array([1.5, 2, 2.5, 3, 4, 5, 6, 7, 8, 10, 15, 20, 25, 30, 40, 50, 100])
NICE = np.r_[NICE, 1 / NICE]
RAT = ["LME", "LTurnover", "A2ME", "BEME", "CF2P", "D2P", "E2P", "Q", "S2P"]


def to_today_basis(s: pd.DataFrame) -> pd.DataFrame:
    """Una fuente de acciones de un CIK -> acciones en la base de splits de hoy."""
    s = s.sort_values(["end", "filed"]).drop_duplicates("end", keep="first").reset_index(drop=True)
    r = (s.shares / s.shares.shift(1)).values
    f = np.ones(len(s))
    for i in range(1, len(s)):
        if r[i] >= 1.4 or r[i] <= 0.71:
            n = NICE[np.argmin(np.abs(np.log(r[i] / NICE)))]
            if abs(np.log(r[i] / n)) < 0.04:
                f[i] = n
    # factor de la observación k = producto de los splits detectados después de ella
    cum = np.cumprod(f[::-1])[::-1]
    s["split_after"] = np.r_[cum[1:], 1.0]
    s["shares_today"] = s.shares * s.split_after
    s["n_splits"] = (f != 1).sum()
    return s


def shares_today() -> pd.DataFrame:
    f = OUT / "shares_today.parquet"
    if f.exists():
        return pd.read_parquet(f)
    out = []
    for c in pd.read_csv(EXT / "ciks.csv").cik.astype(int):
        g = p3.CF / f"CIK{c:010d}.json"
        if not g.exists():
            continue
        S = p3.shares_series(json.load(open(g)))
        for src, s in S.groupby("src"):
            t = to_today_basis(s[["end", "filed", "shares"]])
            t["src"], t["cik"] = src, c
            out.append(t)
    S = pd.concat(out, ignore_index=True)
    S.to_parquet(f, index=False)
    return S


def monthly_me(P: pd.DataFrame, S: pd.DataFrame) -> pd.Series:
    """Capitalización al cierre de t-1 (fila t) en millones."""
    P = P[["date", "sec_id", "cik", "close_fin_mes"]].copy()
    P["cik"] = P.cik.fillna(-1).astype(float)
    P["cut"] = P.date - pd.offsets.MonthEnd(1)
    S = S.assign(cik=S.cik.astype(float)).sort_values("filed")
    res = None
    for src in ("dei", "us-gaap", "wavg"):
        s = S[S.src == src][["cik", "filed", "end", "shares_today"]]
        j = pd.merge_asof(P.sort_values("cut").reset_index(), s, left_on="cut", right_on="filed",
                          by="cik", direction="backward").set_index("index").reindex(P.index)
        ok = (j.cut - j.end).dt.days <= 550
        sh = j.shares_today.where(ok)
        if src == "wavg":   # BRK: media ponderada en equivalentes de clase A, precio de clase B
            sh = sh.where(~P.sec_id.str.startswith("BRK"), sh * 1500)
        res = sh if res is None else res.fillna(sh)
    return res * P.close_fin_mes / 1e6, res


def ff_assign(P: pd.DataFrame, A: pd.DataFrame, cols) -> pd.DataFrame:
    """Convención de julio: ejercicio y-1 (o y-2) presentado antes de t (como p4/p18)."""
    A = A.sort_values("filed").assign(fyear=A.fye.dt.year)
    y = np.where(P.date.dt.month >= 7, P.date.dt.year, P.date.dt.year - 1)
    form = P.date - pd.offsets.MonthEnd(1) + pd.Timedelta(days=1)
    rows = []
    for c, idx in P.groupby("cik").groups.items():
        a = A[A.cik == c]
        if a.empty:
            continue
        for i in idx:
            ok = a[(a.fyear <= y[P.index.get_loc(i)] - 1) & (a.fyear >= y[P.index.get_loc(i)] - 2) & (a.filed < form[i])]
            if len(ok):
                rows.append((i, ok.fye.idxmax()))
    ii = pd.DataFrame(rows, columns=["p", "a"])
    X = A.loc[ii.a, cols].reset_index(drop=True)
    X.index = ii.p.values
    return X.reindex(P.index)


def ratios(D: pd.DataFrame, ME: pd.Series) -> pd.DataFrame:
    sd = p4.sdiv
    ME = ME * 1e6   # millones -> dólares, como las partidas contables
    return pd.DataFrame({"A2ME": sd(D.AT_raw, ME), "BEME": sd(D.BE, ME), "CF2P": sd(D.CF_num, ME),
                         "D2P": sd(D.DVC, ME), "E2P": sd(D.IB, ME),
                         "Q": sd(D.AT_raw + ME - D.BE.fillna(0), D.AT_raw), "S2P": sd(D.SALE, ME)})


def main():
    S = shares_today()
    sp = S.drop_duplicates(["cik", "src"]).groupby("src").n_splits.sum()
    print("splits detectados por fuente:", sp.to_dict())
    MP = pd.read_parquet(EXT / "market_panel.parquet")
    base = pd.read_parquet(EXT / "strict" / "chars_raw.parquet")
    P = base[["date", "sec_id", "cik", "sector", "ret"]].merge(
        MP[["date", "sec_id", "close_fin_mes", "vol_mes"]], on=["date", "sec_id"], how="left")
    P["ME"], P["shares"] = monthly_me(P, S)
    P["LME"] = P.ME
    P["LTurnover"] = P.vol_mes / P.shares
    print("cobertura capitalización por año:", P.ME.notna().groupby(P.date.dt.year).mean().round(3).to_dict())

    # validación frente a AlgoSeek (LME del piloto, millones de $)
    pil = pd.read_parquet(m.PROC / "chars_raw.parquet")[["date", "sec_id", "LME"]]
    mp = pd.read_csv(m.ROOT / "data" / "raw" / "edgar" / "mapeo_ticker_cik.csv")
    mp = mp.sort_values("max").drop_duplicates("sec_id", keep="last")
    pil = pil.merge(mp[["sec_id", "symbol"]], on="sec_id")
    pil["key"] = pil.symbol.map(p4.norm)
    k = pd.read_csv(RES / "p17_mapeo_tickers.csv").dropna(subset=["ticker"]).drop_duplicates("key")
    pil = pil.merge(k[["key", "ticker"]], on="key")
    V = pil.merge(P[["date", "sec_id", "ME"]].rename(columns={"sec_id": "ticker"}), on=["date", "ticker"]).dropna()
    V["ratio"] = V.ME / (V.LME / 1e6 if V.LME.median() > 1e7 else V.LME)
    rc = V.groupby("date").apply(lambda g: g.ME.corr(g.LME, method="spearman"))
    val = {"pares": len(V), "corr_rangos_mediana": rc.median(), "ratio_mediano": V.ratio.median(),
           "%_|ratio-1|>10%": 100 * (V.ratio.sub(1).abs() > 0.1).mean(),
           "%_|ratio-1|>50%": 100 * (V.ratio.sub(1).abs() > 0.5).mean()}
    print("validación LME frente a AlgoSeek 2018-2021:", {a: round(b, 3) for a, b in val.items()})
    V[V.ratio.sub(1).abs() > 0.5].groupby("ticker").ratio.median().sort_values().to_csv(OUT / "lme_discrepancias.csv")

    # contables: julio (estrictos) y 10-K/10-Q
    Fa = pd.read_parquet(EXT / "strict" / "fundamentals_pit.parquet")
    Aa = p4.accounting(Fa)
    need = ["AT_raw", "BE", "CF_num", "DVC", "IB", "SALE"]
    Xa = ff_assign(P, Aa, need)
    Fq = pd.read_parquet(q.OUT / "fundamentals_q.parquet")
    Aq = p4.accounting(Fq.drop(columns=["form"]).assign(SHR_W=np.nan, SHR_W_l=np.nan))
    Xq = q.assign(P, Aq[["cik", "fye", "filed"] + need], 15)[need]
    # capitalización de diciembre (fila de enero) para la ventana julio y .. junio y+1
    P["y"] = np.where(P.date.dt.month >= 7, P.date.dt.year, P.date.dt.year - 1)
    dec = P[P.date.dt.month == 1][["sec_id", "y", "ME"]].assign(y=lambda d: d.y + 1).rename(columns={"ME": "ME_dec"})
    P = P.merge(dec, on=["sec_id", "y"], how="left")
    Xa.index, Xq.index = P.index, P.index
    V3 = {"dic": ratios(Xa, P.ME_dec.fillna(P.ME)), "actual": ratios(Xa, P.ME), "actual_q": ratios(Xq, P.ME)}

    # panel por acción (variante dic) para p22
    pd.concat([P[["date", "sec_id", "cik", "sector", "ret", "ME", "LME", "LTurnover"]], V3["dic"]], axis=1) \
        .to_parquet(OUT / "panel_ratios_dic.parquet", index=False)
    rows, series = [], {}
    for name, R in V3.items():
        D = pd.concat([P[["date", "sec_id", "sector", "ret", "LME", "LTurnover"]], R], axis=1)
        for c in RAT:
            if name != "dic" and c in ("LME", "LTurnover"):
                continue
            g, to = m.neutral_ls(D, c, HYP.loc[c, "signo_esperado"] or 1)
            n = g - m.COST * to.fillna(to.mean())
            series[(name, c)] = g
            rows.append({"variante": name, "char": c, "cobertura": D[c].notna().mean(),
                         "Sh_18_21": sharpe(g["2018":"2021"].dropna()),
                         "Sh_22_26_bruto": sharpe(g["2022":"2026-11"].dropna()),
                         "Sh_22_26_neto": sharpe(n["2022":"2026-11"].dropna()),
                         "t_22_26": m.tstat(g["2022":"2026-11"]),
                         "Sh_22_24": sharpe(g["2022":"2024"].dropna()), "Sh_25_26": sharpe(g["2025":"2026-11"].dropna()),
                         "rotacion_mes": to.mean()})
    T = pd.DataFrame(rows)
    pil16 = pd.read_csv(RES / "p16_q5q1_neutral_sharpe.csv", index_col=0)
    T["Sh_18_21_AlgoSeek_dic"] = T.char.map(pil16.Sharpe_2018_2021)
    T.to_csv(RES / "p20_ratios_mercado.csv", index=False, float_format="%.3f")
    pd.DataFrame(series).to_parquet(OUT / "q5q1_ratios.parquet")
    with pd.option_context("display.width", 230):
        print(T.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
