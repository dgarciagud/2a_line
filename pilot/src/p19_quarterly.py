"""Piloto · paso 19: señales contables sin esperar a julio, con 10-K y 10-Q.

Tres variantes de las características contables (las de mercado no cambian):
  A) "julio": convención Fama-French de p18 con valores estrictos (solo cifras que
     figuran en el propio 10-K original; ver p18 y la doble comprobación).
  B) "10-K inmediato": último 10-K original presentado antes del cierre de t-1
     (con un día de margen), sin esperar a julio.
  C) "10-K + 10-Q inmediato": último 10-K o 10-Q original. Flujos en suma móvil
     de 12 meses: 10-K → ejercicio; 10-Q → acumulado del año + ejercicio anterior
     − acumulado del año anterior al mismo trimestre (este y el ejercicio anterior,
     con la primera cifra publicada y presentada como muy tarde ese día). Saldos al
     cierre del trimestre; saldos de un año antes (para medias y variaciones), la
     primera cifra publicada como muy tarde ese día.
En B y C la cifra debe ser de un periodo cerrado hace ≤ 15 meses (B: ≤ 18).
Mismo universo, construcción Q5-Q1 neutralizada y costes que p18.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, "/home/user/tfm_2a/src")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import p3_fundamentals as p3
import p4_characteristics as p4
import p18_oos_2022_2026 as m
from common import sharpe
from hypotheses import HYP

EXT = m.EXT
OUT = EXT / "quarterly"
OUT.mkdir(exist_ok=True)
RES, FIGD = m.RES, m.FIGD
SUB = p3.CF.parent / "submissions"
FLOWS = p3.FLOWS - {"SHR_W"}
ITEMS = {k: v for k, v in p3.ITEMS.items() if k != "SHR_W"}


def facts(js) -> pd.DataFrame:
    rows = []
    gaap = js.get("facts", {}).get("us-gaap", {})
    for item, tags in ITEMS.items():
        for pr, tag in enumerate(tags):
            for u, lst in gaap.get(tag, {}).get("units", {}).items():
                if u != "USD":
                    continue
                for f in lst:
                    if str(f.get("form", ""))[:4] in ("10-K", "10-Q"):
                        rows.append((item, pr, f.get("start"), f["end"], f["val"], f["accn"], f["filed"]))
    d = pd.DataFrame(rows, columns=["item", "prio", "start", "end", "val", "accn", "filed"])
    for c in ("start", "end", "filed"):
        d[c] = pd.to_datetime(d[c], errors="coerce")
    d["dur"] = (d.end - d.start).dt.days
    d["flow"] = d.item.isin(FLOWS)
    return d[(d.flow & d.dur.notna()) | (~d.flow & d.start.isna())].sort_values(["item", "prio", "filed"])


def filings(c) -> pd.DataFrame:
    js = json.load(open(SUB / f"CIK{c:010d}.json"))
    parts = [js["filings"]["recent"]] + [json.load(open(SUB / x["name"])) for x in js["filings"].get("files", [])
                                         if (SUB / x["name"]).exists()]
    d = pd.concat([pd.DataFrame({k: p[k] for k in ("accessionNumber", "form", "filingDate", "reportDate")})
                   for p in parts], ignore_index=True)
    d = d[d.form.isin(["10-K", "10-KT", "10-Q"])].dropna(subset=["reportDate"])
    d = d[d.reportDate != ""]
    d = d.assign(E=pd.to_datetime(d.reportDate), F=pd.to_datetime(d.filingDate))
    d = d.sort_values("F").groupby("E", as_index=False).first()   # primera presentación de cada periodo
    return d[d.E >= "2013-01-01"].sort_values("E")


def first_known(d, F, end, dur=None, tol=8):
    """Primera cifra publicada (presentada ≤ F) por partida para un periodo."""
    s = d[(d.filed <= F) & ((d.end - end).dt.days.abs() <= tol)]
    if dur is not None:
        s = s[(s.dur - dur).abs() <= 15]
    return s.sort_values(["prio", "filed"]).groupby("item").val.first()


def records(c) -> pd.DataFrame:
    d = facts(json.load(open(p3.CF / f"CIK{c:010d}.json")))
    if d.empty:
        return pd.DataFrame()
    out = []
    by_acc = dict(tuple(d.groupby("accn")))
    by_item = {it: g for it, g in d[d.flow].groupby("item")}
    bal_all = d[~d.flow]
    for f in filings(c).itertuples():
        own = by_acc.get(f.accessionNumber)
        if own is None:
            continue
        own = own[(own.end - f.E).dt.days.abs() <= 8]
        if own.empty:
            continue
        rec = {"cik": c, "fye": f.E, "filed": f.F, "form": f.form}
        bal = own[~own.flow].groupby("item").val.first()
        rec.update(bal.to_dict())
        fl = own[own.flow]
        if f.form.startswith("10-K"):
            rec.update(fl[fl.dur.between(340, 390)].groupby("item").val.first().to_dict())
        else:
            ytd = fl[fl.dur.between(75, 290)].sort_values(["prio", "dur"], ascending=[True, False]).groupby("item").first()
            for it, r in ytd.iterrows():
                fy_end = r.start - pd.Timedelta(days=1)
                x = by_item[it]
                x = x[x.filed <= f.F]
                prev_fy = x[x.dur.between(340, 390) & ((x.end - fy_end).dt.days.abs() <= 8)]
                prev_ytd = x[((x.dur - r.dur).abs() <= 15)
                             & ((x.end - (f.E - pd.DateOffset(years=1))).dt.days.abs() <= 8)]
                if len(prev_fy) and len(prev_ytd):
                    rec[it] = r.val + prev_fy.sort_values(["prio", "filed"]).val.iloc[0] \
                        - prev_ytd.sort_values(["prio", "filed"]).val.iloc[0]
        lag = first_known(bal_all, f.F, f.E - pd.DateOffset(years=1))
        rec.update({k + "_l": v for k, v in lag.items()})
        rec["filed_l"] = pd.NaT
        out.append(rec)
    return pd.DataFrame(out)


def all_records() -> pd.DataFrame:
    f = OUT / "fundamentals_q.parquet"
    if f.exists():
        return pd.read_parquet(f)
    ciks = pd.read_csv(EXT / "ciks.csv").cik.astype(int)
    R = []
    for i, c in enumerate(ciks):
        if (p3.CF / f"CIK{c:010d}.json").exists() and (SUB / f"CIK{c:010d}.json").exists():
            R.append(records(c))
        if i % 100 == 0:
            print("trimestrales", i, "/", len(ciks), flush=True)
    F = pd.concat(R, ignore_index=True)
    F.to_parquet(f, index=False)
    return F


def assign(P, A, max_months) -> pd.DataFrame:
    """Último registro presentado al menos un día antes del cierre de t-1."""
    P = P.copy()
    P["cik"] = P.cik.fillna(-1).astype(float)
    A = A.assign(cik=A.cik.astype(float))
    P["cut"] = P.date - pd.offsets.MonthEnd(1) - pd.Timedelta(days=1)
    A = A.dropna(subset=["filed"]).sort_values("filed")
    J = pd.merge_asof(P.sort_values("cut").reset_index(), A, left_on="cut", right_on="filed",
                      by="cik", direction="backward").set_index("index")
    stale = (J.cut - J.fye).dt.days > max_months * 30.44
    J.loc[stale, m.ACC] = np.nan
    return J.reindex(P.index)


def series(D, cols):
    G, N = {}, {}
    for c in cols:
        r, to = m.neutral_ls(D, c, HYP.loc[c, "signo_esperado"] or 1)
        G[c], N[c] = r, r - m.COST * to.fillna(to.mean())
    G, N = pd.DataFrame(G), pd.DataFrame(N)
    G["COMBINADA"], N["COMBINADA"] = G[m.PRE].mean(1), N[m.PRE].mean(1)
    return G, N


def main():
    base = pd.read_parquet(EXT / "strict" / "chars_raw.parquet")       # A (julio, estricta)
    P = base[["date", "sec_id", "cik", "sector", "ret"] + m.MKT].copy()
    Fq = all_records()
    Aq = p4.accounting(Fq.drop(columns=["form"]).assign(SHR_W=np.nan, SHR_W_l=np.nan))
    Aq["form"] = Fq.form.values
    print("registros:", Fq.form.value_counts().to_dict())
    k = Aq[Aq.form.str.startswith("10-K")]
    var = {"A_julio": base,
           "B_10K_inmediato": P.join(assign(P, k[["cik", "fye", "filed"] + m.ACC], 18)[m.ACC]),
           "C_10K_10Q_inmediato": P.join(assign(P, Aq[["cik", "fye", "filed"] + m.ACC], 15)[m.ACC])}
    # antigüedad del dato en C
    J = assign(P, Aq[["cik", "fye", "filed", "form"]].assign(**{c: 0 for c in m.ACC}), 15)
    J = J[J[m.ACC[0]].notna()]; P2 = P.loc[J.index]
    lag_e = ((P2.date - J.fye).dt.days / 30.44).describe(percentiles=[.1, .5, .9]).round(1)
    lag_f = ((P2.date - J.filed).dt.days / 30.44).describe(percentiles=[.1, .5, .9]).round(1)
    print("C: meses desde el cierre del periodo hasta el mes de retorno\n", lag_e.to_dict())
    print("C: meses desde la presentación\n", lag_f.to_dict(), "\nC: 10-Q en", J.form.eq("10-Q").mean().round(3))

    cols = m.PRE + [c for c in m.ACC if c not in m.PRE and c in base]
    rows, S = [], {}
    for name, D in var.items():
        cov = D[m.PRE].notna().mean().round(2).to_dict()
        G, N = series(D, cols)
        S[name] = G
        for c in G.columns:
            rows.append({"variante": name, "char": c, "cobertura": cov.get(c, np.nan),
                         "Sh_18_21": sharpe(G[c]["2018":"2021"].dropna()),
                         "Sh_22_26_bruto": sharpe(G[c]["2022":"2026-11"].dropna()),
                         "Sh_22_26_neto": sharpe(N[c]["2022":"2026-11"].dropna()),
                         "t_22_26": m.tstat(G[c]["2022":"2026-11"]),
                         "Sh_22_24": sharpe(G[c]["2022":"2024"].dropna()),
                         "Sh_25_26": sharpe(G[c]["2025":"2026-11"].dropna())})
    T = pd.DataFrame(rows)
    T.to_csv(RES / "p19_variantes_trimestrales.csv", index=False, float_format="%.3f")
    with pd.option_context("display.width", 220):
        for v in ["Sh_18_21", "Sh_22_26_bruto", "Sh_22_26_neto", "Sh_22_24", "Sh_25_26"]:
            print("\n", v); print(T.pivot(index="char", columns="variante", values=v).loc[m.PRE + ["COMBINADA"] + [c for c in cols if c not in m.PRE]].round(2).to_string())

    # figura: combinada y rentabilidad en las tres variantes
    BLUE, INK, INK2, GRID = "#257de0", "#191919", "#666666", "#e7e7e7"
    col = {"A_julio": INK2, "B_10K_inmediato": "#e0a325", "C_10K_10Q_inmediato": BLUE}
    lab = {"A_julio": "10-K, esperando a julio", "B_10K_inmediato": "10-K, al mes siguiente",
           "C_10K_10Q_inmediato": "10-K + 10-Q, al mes siguiente"}
    show = ["COMBINADA", "PROF", "OP", "RNA", "ROE", "OL", "AT", "D2A"]
    fig, axes = plt.subplots(2, 4, figsize=(18, 8.5), sharex=True)
    for ax, c in zip(axes.flat, show):
        ax.axvspan(m.OOS, m.LAST, color="#ececec", lw=0); ax.axhline(0, color=INK2, lw=0.6)
        for v, G in S.items():
            s = 100 * G[c].loc["2018-01-01":m.LAST].cumsum()
            ax.plot(s.index, s.values, color=col[v], lw=1.6, label=lab[v])
        t = T[(T.char == c)].set_index("variante")
        f = lambda x: f"{x:.2f}".replace(".", ",").replace("-", "−")
        ax.set_title(f"{c}\n22–26: " + " · ".join(f(t.loc[v, "Sh_22_26_bruto"]) for v in S), fontsize=10, loc="left", color=INK)
        ax.grid(axis="y", color=GRID, lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(labelsize=8, colors=INK2)
    axes.flat[0].legend(fontsize=8, frameon=False, loc="upper left")
    fig.suptitle("Q5−Q1 neutralizado por sector, retorno acumulado (%): datos contables con distinto retraso\n"
                 "Sharpe bruto 2022–nov 2026 en el título (julio · 10-K inmediato · 10-K+10-Q inmediato); gris: fuera de muestra",
                 fontsize=13, x=0.01, ha="left", color=INK)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(FIGD / "p19_variantes_trimestrales.png", dpi=110)


if __name__ == "__main__":
    main()
