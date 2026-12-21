"""Piloto · paso 18: backtest fuera de muestra (ene-2022 → nov-2026) de los factores
que mejor funcionaron neutralizados por sector en 2018-2021.

Preregistro (fijado antes de ver 2022+, results/p18_preregistro.json): factores con
Sharpe Q5-Q1 neutralizado ≥ 0,5 en 2018-2021 (p16): ST_REV, PROF, RNA, OP, OL, AT,
ROE, D2A, y su cartera combinada (media equiponderada de los ocho Q5-Q1).
Misma construcción que p15/p16: rango dentro de (mes, sector FF12) con ≥ 5
acciones, centrado y orientado según la hipótesis; quintiles en todo el universo
(≥ 100 acciones); Q5-Q1 equiponderado. Universo: miembros del S&P 500 al cierre
de t-1 con precio (p17). Retornos de precio (sin dividendos). Costes: 8 pb por
unidad de rotación, sin financiación (Darwinex Zero).

Características que se pueden reconstruir con los datos nuevos: todas las de
mercado (sin LME/LTurnover: no hay factor de split para llevar las acciones de
EDGAR a la base de precios) y las contables que no usan capitalización (sin NI,
que también necesita el factor de split). Faltan A2ME, BEME, CF2P, D2P, E2P, Q,
S2P, LME, LTurnover, NI.
"""
import importlib
import io
import json
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, "/home/user/tfm_2a/src")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests

from common import sharpe
from hypotheses import HYP

p1 = importlib.import_module("p1_market")
p3 = importlib.import_module("p3_fundamentals")
p4 = importlib.import_module("p4_characteristics")
p8 = importlib.import_module("p8_sectors")

ROOT = Path(__file__).resolve().parents[1]
PROC, RES = ROOT / "data" / "processed", ROOT / "results"
EXT = PROC / "ext2026"
FIGD = RES / "figures"
PRE = ["ST_REV", "PROF", "RNA", "OP", "OL", "AT", "ROE", "D2A"]
MKT = ["ST_REV", "r2_1", "r12_2", "r12_7", "r36_13", "LT_Rev", "Variance", "Resid_Var",
       "Spread", "Beta", "IdioVol", "MktBeta", "Rel2High", "SUV"]
ACC = ["AC", "AT", "ATO", "C", "CF", "CTO", "D2A", "DPI2A", "FC2Y", "Investment", "Lev",
       "NOA", "OA", "OL", "OP", "PCM", "PM", "PROF", "RNA", "ROA", "ROE", "SGA2S"]
CH = MKT + ACC
LAST = pd.Timestamp("2026-11-30")   # último mes completo (precios hasta 2026-12-05)
OOS = pd.Timestamp("2022-01-01")
COST = 0.0008
MIN_SEC, MIN_ALL = 5, 100


def preregister():
    f = RES / "p18_preregistro.json"
    if not f.exists():
        f.write_text(json.dumps({
            "fecha": "2026-12-11",
            "factores": PRE,
            "regla": "Sharpe Q5-Q1 neutralizado por sector >= 0,5 en 2018-2021 (results/p16_q5q1_neutral_sharpe.csv)",
            "combinada": "media equiponderada de los Q5-Q1 de los ocho factores",
            "muestra_fuera": "2022-01 .. 2026-11 (mes de retorno)",
            "construccion": "rango en (mes, sector FF12) >= 5 acciones; quintiles en el universo >= 100; Q5-Q1 equiponderado",
            "costes": "8 pb por unidad de rotación; sin financiación (Darwinex Zero)",
            "exito": "Sharpe neto de la combinada > 0 con t > 2 en 2022-2026; por factor se informa sin corrección",
        }, indent=1, ensure_ascii=False))


def ff_daily() -> Path:
    """Factores diarios de French actualizados (si la web tiene más días que el panel)."""
    f = EXT / "ff_daily.parquet"
    if f.exists():
        return f
    url = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_daily_CSV.zip"
    z = zipfile.ZipFile(io.BytesIO(requests.get(url, timeout=120).content))
    lines = z.read(z.namelist()[0]).decode("latin-1").splitlines()
    rows = [l.split(",") for l in lines if l[:8].strip().isdigit() and len(l.split(",")[0].strip()) == 8]
    d = pd.DataFrame(rows, columns=["d", "mkt", "smb", "hml", "rf"])
    d.index = pd.to_datetime(d.pop("d").str.strip(), format="%Y%m%d")
    d = d.astype(float) / 100
    d["mktret"] = d.mkt + d.rf
    d.to_parquet(f)
    print("FF diario hasta", d.index.max().date())
    return f


def market_panel() -> pd.DataFrame:
    f = EXT / "market_panel.parquet"
    if f.exists():
        return pd.read_parquet(f)
    B = pd.read_parquet(EXT / "daily_bars.parquet")
    B = B[B.date >= "2012-06-01"].rename(columns={"ticker": "sec_id"})
    B["symbol"] = B.sec_id
    B["adj_factor"] = 1.0       # cierre ya ajustado por splits
    B["vol_adj_factor"] = 1.0   # volumen ya ajustado por splits
    B.to_parquet(EXT / "_bars_p1.parquet", index=False)
    (EXT / "results").mkdir(exist_ok=True)
    p1.BARS, p1.FFD, p1.OUT, p1.ROOT = EXT / "_bars_p1.parquet", ff_daily(), EXT, EXT
    p1.main()
    return pd.read_parquet(f)


def fundamentals() -> pd.DataFrame:
    f = EXT / "fundamentals_pit.parquet"
    if f.exists():
        return pd.read_parquet(f)
    FIL = pd.read_parquet(EXT / "filings_10k.parquet")
    FIL = {c: g for c, g in FIL.groupby("cik")}
    recs = []
    ciks = pd.read_csv(EXT / "ciks.csv").cik.astype(int)
    for i, c in enumerate(ciks):
        g = p3.CF / f"CIK{c:010d}.json"
        if not g.exists() or c not in FIL:
            continue
        d = p3.facts_long(json.load(open(g)))
        if len(d):
            r = p3.annual_records(d, FIL[c]); r["cik"] = c
            recs.append(r)
        if i % 100 == 0:
            print("fundamentales", i, "/", len(ciks), flush=True)
    F = pd.concat(recs, ignore_index=True)
    F = F[F.fye >= "2012-01-01"]
    F.to_parquet(f, index=False)
    return F


def sic_sector(ciks) -> dict:
    out = {}
    for c in pd.Series(ciks).dropna():
        f = p8.SUB / f"CIK{int(c):010d}.json"
        if f.exists():
            v = json.load(open(f)).get("sic")
            out[int(c)] = p8.ff12(float(v)) if v not in (None, "") else np.nan
    return out


def build() -> pd.DataFrame:
    f = EXT / "chars_raw.parquet"
    if f.exists():
        return pd.read_parquet(f)
    P = market_panel()
    P = P[P.date <= LAST]
    M = pd.read_parquet(EXT / "membership_monthly.parquet").dropna(subset=["ticker"])
    M = M.drop_duplicates(["fecha", "ticker"])
    M["date"] = M.fecha + pd.offsets.MonthEnd(1)       # miembro al cierre de t-1 -> fila t
    P = P.merge(M[["date", "ticker", "cik"]].rename(columns={"ticker": "sec_id"}), on=["date", "sec_id"])
    A = p4.accounting(fundamentals()).sort_values("filed")
    A["fyear"] = A.fye.dt.year
    P["y"] = np.where(P.date.dt.month >= 7, P.date.dt.year, P.date.dt.year - 1)
    P["form"] = P.date - pd.offsets.MonthEnd(1) + pd.Timedelta(days=1)
    rows = []
    for c, g in P.groupby("cik"):
        a = A[A.cik == c]
        if a.empty:
            continue
        for idx, r in g[["y", "form"]].iterrows():
            ok = a[(a.fyear <= r.y - 1) & (a.fyear >= r.y - 2) & (a.filed < r.form)]
            if len(ok):
                rows.append((idx, ok.sort_values("fye").index[-1]))
    ii = pd.DataFrame(rows, columns=["p", "a"])
    acc = A.loc[ii.a, ACC].reset_index(drop=True)
    acc.index = ii.p.values
    P = P.join(acc)
    P["sector"] = P.cik.map(sic_sector(P.cik.unique()))
    out = P[["date", "sec_id", "cik", "sector", "ret"] + CH]
    out.to_parquet(f, index=False)
    cov = out[CH].notna().groupby(out.date.dt.year).mean().T.round(2)
    cov.to_csv(RES / "p18_cobertura.csv")
    print("filas por mes:", out.groupby("date").size().describe().round(0).to_dict())
    print("cobertura:\n", cov.to_string())
    return out


def neutral_ls(d, c, sgn):
    """Q5-Q1 neutralizado y su rotación (suma de |Δw| de las dos patas)."""
    d = d[["date", "sec_id", "sector", "ret", c]].dropna()
    n = d.groupby(["date", "sector"])[c].transform("size")
    d = d[n >= MIN_SEC].copy()
    d["s"] = sgn * (d.groupby(["date", "sector"])[c].rank() / d.groupby(["date", "sector"])[c].transform("size") - 0.5)
    ret, to, wprev = {}, {}, None
    for dt, g in d.groupby("date"):
        if len(g) < MIN_ALL:
            wprev = None
            continue
        q = np.ceil(g.s.rank(method="first") / len(g) * 5)
        L, S = g.sec_id[q == 5], g.sec_id[q == 1]
        ret[dt] = g.ret[q == 5].mean() - g.ret[q == 1].mean()
        w = pd.concat([pd.Series(1 / len(L), L.values), pd.Series(-1 / len(S), S.values)])
        to[dt] = np.nan if wprev is None else w.sub(wprev, fill_value=0).abs().sum()
        wprev = w
    return pd.Series(ret), pd.Series(to)


def tstat(s):
    s = s.dropna()
    return s.mean() / s.std() * np.sqrt(len(s)) if len(s) > 2 else np.nan


def main():
    preregister()
    D = build()
    pilot = pd.read_parquet(PROC / "q5q1_neutral_1971_2021.parquet")
    G, N = {}, {}
    for c in CH:
        sgn = HYP.loc[c, "signo_esperado"] or 1
        r, to = neutral_ls(D, c, sgn)
        G[c], N[c] = r, r - COST * to.fillna(to.mean())
    G, N = pd.DataFrame(G).sort_index(), pd.DataFrame(N).sort_index()
    G["COMBINADA"] = G[PRE].mean(axis=1)
    N["COMBINADA"] = N[PRE].mean(axis=1)
    G.to_parquet(EXT / "q5q1_neutral_2017_2026.parquet")

    # validación de la fuente nueva frente a AlgoSeek en 2018-2021
    v = pd.DataFrame({c: {"corr_2018_2021": G[c].loc["2018":"2021"].corr(pilot[c].loc["2018":"2021"]),
                          "Sharpe_algoseek": sharpe(pilot[c].loc["2018":"2021"].dropna()),
                          "Sharpe_nuevos_datos": sharpe(G[c].loc["2018":"2021"].dropna())}
                      for c in CH if c in pilot}).T
    v.to_csv(RES / "p18_validacion_2018_2021.csv", float_format="%.3f")
    print("validación 2018-2021 (nuevos datos vs AlgoSeek):\n", v.round(2).to_string())

    ins, oos = slice("2018-01-01", "2021-12-31"), slice(OOS, LAST)
    rows = []
    for c in list(G.columns):
        g, n = G[c].loc[oos].dropna(), N[c].loc[oos].dropna()
        rows.append({"char": c, "preregistrado": c in PRE + ["COMBINADA"],
                     "Sharpe_2018_2021_algoseek": sharpe(pilot[c].loc["2018":"2021"].dropna()) if c in pilot else np.nan,
                     "Sharpe_2018_2021_nuevos": sharpe(G[c].loc[ins].dropna()),
                     "meses_oos": len(g), "ret_%mes_oos": 100 * g.mean(), "t_oos": tstat(g),
                     "Sharpe_oos_bruto": sharpe(g), "Sharpe_oos_neto8pb": sharpe(n),
                     **{f"ret_%_{y}": 100 * G[c].loc[str(y)].sum() for y in range(2022, 2027)}})
    T = pd.DataFrame(rows).set_index("char").sort_values(["preregistrado", "Sharpe_oos_bruto"], ascending=False)
    T.to_csv(RES / "p18_oos_2022_2026.csv", float_format="%.3f")
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(T.round(2).to_string())

    # figura: retorno acumulado 2018-2026 de los preregistrados y la combinada
    BLUE, INK, INK2, GRID = "#257de0", "#191919", "#666666", "#e7e7e7"
    cols = PRE + ["COMBINADA"]
    fig, axes = plt.subplots(3, 3, figsize=(15, 11), sharex=True, sharey=True)
    S = G.loc["2018-01-01":LAST, cols]
    cum = 100 * S.cumsum()
    f = lambda x: "–" if np.isnan(x) else f"{x:.2f}".replace(".", ",").replace("-", "−")
    for ax, c in zip(axes.flat, cols):
        ax.axvspan(OOS, LAST, color="#ececec", lw=0)
        ax.axhline(0, color=INK2, lw=0.6)
        ax.plot(cum.index, cum[c], color=BLUE if c != "COMBINADA" else INK, lw=1.8)
        r = T.loc[c]
        ax.set_title(f"{c}\nSharpe 18–21 {f(r.Sharpe_2018_2021_nuevos)} · 22–26 bruto {f(r.Sharpe_oos_bruto)}, neto {f(r.Sharpe_oos_neto8pb)}",
                     fontsize=10, color=INK, loc="left")
        ax.grid(axis="y", color=GRID, lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(GRID)
        ax.tick_params(labelsize=8, colors=INK2)
    fig.suptitle("Q5−Q1 neutralizado por sector en el S&P 500: retorno acumulado (%, suma de retornos mensuales brutos)\n"
                 "2018–2021: periodo en que se eligieron los factores · 2022–nov 2026 (gris): fuera de muestra",
                 fontsize=13, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(FIGD / "p18_oos_2022_2026.png", dpi=110)


if __name__ == "__main__":
    main()
