"""p29 · Cobertura y calidad de WIKI Prices frente a la composición histórica del S&P 500 (plan: results/p29_wiki_plan.md).

Comprobación de datos, no backtest. Criterios fijados antes de descargar.
"""
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, RES = ROOT / "data" / "raw" / "wiki", ROOT / "results"
INI, FIN = pd.Timestamp("2012-01-01"), pd.Timestamp("2018-03-27")
ALGO = Path("/home/user/mlft/data/equities/market/sp500/daily_bars.parquet")
HF = ROOT / "data" / "processed" / "ext2026" / "daily_bars.parquet"


def norm(t):
    return str(t).upper().replace(".", "").replace("_", "").replace("-", "").strip()


def carga_wiki():
    pq = RAW / "wiki_prices.parquet"
    if pq.exists():
        return pd.read_parquet(pq)
    with zipfile.ZipFile(RAW / "wiki_prices.zip") as z:
        name = [n for n in z.namelist() if n.endswith(".csv")][0]
        with z.open(name) as f:
            w = pd.read_csv(f, usecols=["ticker", "date", "close", "adj_close"], parse_dates=["date"])
    w.to_parquet(pq)
    return w


def miembros():
    d = pd.read_csv(ROOT / "data" / "raw" / "sp500_components.csv", parse_dates=["date"]).sort_values("date")
    d = d[(d.date <= FIN)]
    pre = d[d.date < INI].tail(1)
    d = pd.concat([pre, d[d.date >= INI]])
    rows = []
    for _, r in d.iterrows():
        for t in str(r.tickers).split(","):
            rows.append((max(r.date, INI), norm(t)))
    M = pd.DataFrame(rows, columns=["date", "t"])
    snaps = sorted(M.date.unique())
    # intervalo de pertenencia dentro del periodo: [primera foto, primera foto ausente) o FIN
    per = {}
    S = M.groupby("date").t.apply(set)
    for i, s in enumerate(snaps):
        sig = snaps[i + 1] if i + 1 < len(snaps) else FIN
        for t in S[s]:
            per.setdefault(t, []).append((s, sig))
    out = []
    for t, iv in per.items():
        ent, sal = iv[0][0], iv[-1][1]
        out.append({"t": t, "entrada": ent, "salida": sal, "salio": sal < FIN,
                    "intervalos": iv})
    return pd.DataFrame(out)


def main():
    W = carga_wiki()
    W["t"] = W.ticker.map(norm)
    W = W[(W.date >= INI - pd.Timedelta(days=40)) & (W.date <= FIN)]
    cal = pd.DatetimeIndex(sorted(W.date.unique()))
    M = miembros()
    hoy = set(norm(t) for t in pd.read_csv(ROOT / "data" / "raw" / "sp500_components.csv").iloc[-1].tickers.split(","))
    hf = pd.read_parquet(HF, columns=["ticker", "date", "close"])
    hf["t"] = hf.ticker.map(norm)
    cotiza_hoy = set(hf[hf.date >= "2026-01-01"].t)
    M["en_indice_hoy"] = M.t.isin(hoy)
    M["en_precios_actuales"] = M.t.isin(cotiza_hoy)

    G = {t: g.set_index("date") for t, g in W.groupby("t")}
    fil = []
    for _, m in M.iterrows():
        dias = pd.DatetimeIndex([])
        for a, b in m.intervalos:
            dias = dias.union(cal[(cal >= a) & (cal < b)])
        g = G.get(m.t)
        cub = float(g.index.isin(dias).sum() / len(dias)) if g is not None and len(dias) else 0.0
        ult = g.index.max() if g is not None else pd.NaT
        fil.append({"t": m.t, "salio": m.salio, "en_indice_hoy": m.en_indice_hoy,
                    "en_precios_actuales": m.en_precios_actuales, "dias_miembro": len(dias),
                    "cobertura": cub, "ultimo_wiki": ult, "salida": m.salida})
    C = pd.DataFrame(fil)
    R = {}
    # 1
    R["c1_cobertura_todos"] = float((C.cobertura >= .9).mean())
    R["c1_cobertura_salieron"] = float((C[~C.en_indice_hoy].cobertura >= .9).mean())
    R["c1_n"] = [int(len(C)), int((~C.en_indice_hoy).sum())]
    # 2: salieron en el periodo y no cotizan hoy en nuestros precios
    D = C[C.salio & ~C.en_precios_actuales].copy()
    lim = D.salida.map(lambda s: cal[max(cal.searchsorted(s) - 5, 0)])
    D["llega"] = D.ultimo_wiki.notna() & (D.ultimo_wiki >= lim)
    R["c2_deslistadas_llegan"] = float(D.llega.mean()) if len(D) else np.nan
    R["c2_n"] = int(len(D))
    R["c2_por_anio_salida"] = {int(a): [int(g.llega.sum()), int(len(g))] for a, g in D.groupby(D.salida.dt.year)}
    # 5: series cortadas antes de 2018-03-01 siendo miembros al final
    fin_m = C[C.salida >= FIN]
    R["c5_cortadas"] = float((fin_m.ultimo_wiki.isna() | (fin_m.ultimo_wiki < pd.Timestamp("2018-03-01"))).mean())
    # 3: rentabilidad mensual ajustada frente a HF (supervivientes)
    me = lambda df, col: df.pivot_table(index="date", columns="t", values=col).resample("ME").last().pct_change(fill_method=None)
    rw = me(W[W.t.isin(C.t)], "adj_close").loc["2012-02":"2018-02"]
    rh = me(hf[hf.t.isin(C.t) & (hf.date >= INI) & (hf.date <= FIN)], "close").loc["2012-02":"2018-02"]
    a, b = rw.stack(), rh.stack()
    j = pd.concat([a.rename("w"), b.rename("h")], axis=1).dropna()
    R["c3_frac_dif_menor_1pp"] = float(((j.w - j.h).abs() < .01).mean())
    R["c3_corr"] = float(j.w.corr(j.h))
    R["c3_n_meses_accion"] = int(len(j))
    # 4: cierre sin ajustar frente a AlgoSeek
    al = pd.read_parquet(ALGO, columns=["date", "symbol", "close"])
    al["t"] = al.symbol.map(norm)
    al["date"] = pd.to_datetime(al.date)
    k = al[(al.date <= FIN)].merge(W[["t", "date", "close"]], on=["t", "date"], suffixes=("_a", "_w"))
    rel = (k.close_w / k.close_a - 1).abs()
    R["c4_mediana_dif_rel"] = float(rel.median())
    R["c4_frac_dentro_1pct"] = float((rel < .01).mean())
    R["c4_n_dias_accion"] = int(len(k))
    R["pasa"] = {"1": R["c1_cobertura_todos"] >= .9 and R["c1_cobertura_salieron"] >= .8,
                 "2": R["c2_deslistadas_llegan"] >= .8,
                 "3": R["c3_frac_dif_menor_1pp"] >= .95 and R["c3_corr"] >= .99,
                 "4": R["c4_mediana_dif_rel"] < .001 and R["c4_frac_dentro_1pct"] >= .98,
                 "5": R["c5_cortadas"] <= .05}
    R["pasa_todo"] = all(R["pasa"].values())
    C.to_csv(RES / "p29_wiki_cobertura_por_ticker.csv", index=False)
    (RES / "p29_wiki_resultado.json").write_text(json.dumps(R, indent=1, default=str, ensure_ascii=False))
    print(json.dumps(R, indent=1, default=str, ensure_ascii=False))


if __name__ == "__main__":
    main()
