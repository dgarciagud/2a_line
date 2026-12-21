"""Piloto · paso 27: amplitud de los sectores de Darwinex Zero (descriptivo, sin rendimiento de estrategias).

Para cada sector GICS (y grupo industrial) de la lista Darwinex (666 acciones), en la ventana 2023-12 a 2026-11:
  - número de valores, índice S&P, precio y volumen negociado medianos, coste de 0,02 $/acción en pb;
  - correlación media de los residuos de mercado dentro del sector (cuánto pesa el factor sectorial);
  - número efectivo de apuestas independientes (ratio de participación de los autovalores) de los residuos
    tras quitar mercado y la media del sector: es la amplitud que una cartera neutral por sector puede explotar;
  - dispersión transversal mensual de los residuos (oportunidad por apuesta);
  - cobertura de datos contables gratuitos (EDGAR) en el último mes del panel v4;
  - IR teórico de Grinold-Kahn con IC = 0,02 y 0,04 y rebalanceo mensual: IC × √(N_efectivo × 12).
No usa ningún retorno de estrategia: no es una prueba.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REP = Path("/home/user/replica_muse1/parte2/replica")
D4 = REP / "study_v4_2026-12-15" / "data"
INI, FIN = "2023-12-01", "2026-11-30"


def norm(t):
    return "BRK-B" if t == "BRKb" else t


def pr(c):
    """Ratio de participación: (Σλ)² / Σλ² de la matriz de correlación."""
    lam = np.clip(np.linalg.eigvalsh(c), 0, None)
    return lam.sum() ** 2 / (lam ** 2).sum()


def bloque(tk, R, rm, cost, dv, px, fund):
    x = R[tk].dropna(axis=1, thresh=int(.9 * len(R)))
    n = x.shape[1]
    if n < 3:
        return None
    b = x.apply(lambda s: s.cov(rm) / rm.var())
    e = x - np.outer(rm, b)                               # residuo de mercado
    c1 = e.corr().values
    rho = c1[np.triu_indices(n, 1)].mean()
    es = e.sub(e.mean(axis=1), axis=0)                    # además sin la media del sector
    c2 = np.nan_to_num(es.corr().values)
    np.fill_diagonal(c2, 1)
    neff = pr(c2)
    em = (1 + es).groupby(es.index.to_period("M")).prod() - 1
    return {"n": len(tk), "n_con_precios": n, "corr_media_resid_mercado": rho, "n_efectivo": neff,
            "n_efectivo/n": neff / n, "dispersion_mensual": float(em.std(axis=1).median()),
            "vol_idio_anual_mediana": float(es.std().median() * 252 ** .5),
            "precio_mediano": float(px[tk].median()), "coste_pb_mediano": float(cost[tk].median()),
            "volumen_mediano_M$": float(dv[tk].median() / 1e6),
            "cobertura_contable": float(fund.reindex(tk).mean()),
            "IR_IC2": 0.02 * np.sqrt(neff * 12), "IR_IC4": 0.04 * np.sqrt(neff * 12)}


def main():
    g = pd.read_csv(REP / "data" / "darwinex_zero_gics_nivel2_2026-12-14.csv")
    A = pd.read_parquet(D4 / "adj_2005.parquet").loc[INI:FIN]
    P = pd.read_parquet(D4 / "close_2005.parquet").loc[INI:FIN]
    V = pd.read_parquet(D4 / "volume_2005.parquet").loc[INI:FIN]
    R = A.pct_change(fill_method=None).iloc[1:]
    rm = R.pop("SPY")
    px = P.iloc[-63:].median()
    cost = .02 / px * 1e4
    dv = (P * V).iloc[-63:].median()
    p = pd.read_parquet(D4 / "panel_v4.parquet")
    u = p[p.date == p.date.max()].set_index("ticker")
    core = ["BM", "EP", "RoE", "AssetGrowth", "GP", "Accruals", "NOA", "Investment", "ChNWC"]
    fund = u[core].notna().mean(axis=1)
    g["tk"] = g.ticker.map(lambda t: t if t in R.columns else norm(t))
    g = g[g.tk.isin(R.columns)]
    filas = []
    for nivel, col in (("sector", "sector_gics"), ("grupo", "grupo_industrial_gics")):
        for k, x in g.groupby(col):
            r = bloque(list(x.tk), R, rm, cost, dv, px, fund)
            if r:
                filas.append({"nivel": nivel, "nombre": k, "sector": x.sector_gics.iloc[0], **r,
                              "pct_sp500": float((x.indice_sp == "SP500").mean())})
    r = bloque(list(g.tk), R, rm, cost, dv, px, fund)
    filas.append({"nivel": "total", "nombre": "Darwinex (todo)", "sector": "", **r, "pct_sp500": float((g.indice_sp == "SP500").mean())})
    t = pd.DataFrame(filas).sort_values(["nivel", "n_efectivo"], ascending=[False, False])
    t.to_csv(ROOT / "results" / "p27_amplitud_sectores.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(t.round(3).drop(columns=["sector"]).to_string(index=False))
    # cobertura contable por factor y sector
    u2 = u.join(g.set_index("tk").sector_gics)
    cv = u2.groupby("sector_gics")[core].apply(lambda d: d.notna().mean()).round(2)
    cv.to_csv(ROOT / "results" / "p27_cobertura_contable.csv")
    print(cv.to_string())


if __name__ == "__main__":
    main()
