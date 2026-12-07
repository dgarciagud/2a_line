"""Resultados de la estrategia aplicada dentro de cada sector inferido.

Para cada universo (UNIVERSE=all o sp500), periodo (descubrimiento OOS y
holdout) y modelo, se aplica la estrategia por separado en cada uno de los 12
sectores inferidos (09_sectors.py): IC de Spearman dentro del sector y mes, y
cartera long-short por QUINTILES dentro del sector (con deciles algunos sectores
del top 500 tendrían 2-3 acciones por pata). Mismas predicciones guardadas que
en las fases 4-5: no se reentrena nada. Análisis descriptivo, posterior al
holdout.
"""
import importlib

import numpy as np
import pandas as pd

from common import BASE_PROC, PROC, TAB, UNIVERSE, nw_tstat, sharpe
from wf import decile_ls, spanning

s9 = importlib.import_module("09_sectors")

MODELS = {"comp_wols": "OLS agrupada (compuestos), PRINCIPAL", "char46_lgbm": "LightGBM (46)"}
Q = 5
MIN_N = 20  # acciones mínimas del sector en el mes para contarlo


def main():
    S = pd.read_parquet(BASE_PROC / "sectors.parquet")[["date", "permno", "sector12"]].dropna()
    rows = []
    for per, (d, P) in s9.frames_with_preds().items():
        sm = d[["rdate", "permno"]].merge(S.rename(columns={"date": "rdate"}), on=["rdate", "permno"], how="left")
        sec = pd.Series(sm.sector12.values, index=d.index)
        n = sec.groupby([d.rdate, sec]).transform("size")
        for key, lab in MODELS.items():
            if key not in P:
                continue
            pred = pd.Series(P[key].values, index=d.index)
            for s in sorted(sec.dropna().unique()):
                m = (sec == s) & (n >= MIN_N) & pred.notna()
                if m.groupby(d.rdate).any().sum() < 24:
                    continue
                x = pd.DataFrame({"t": d.rdate[m], "p": pred[m], "r": d.ret[m]})
                ic = x.groupby("t")[["p", "r"]].apply(lambda g: g.p.rank().corr(g.r.rank()))
                ls = decile_ls(d, pred, q=Q, mask=m)
                sp = spanning(ls.net)
                rows.append({"universo": UNIVERSE, "periodo": per, "modelo": lab, "sector": s,
                             "acciones_mes": round(m.groupby(d.rdate).sum().replace(0, np.nan).mean()),
                             "meses": len(ic), "IC": ic.mean(), "t_IC": nw_tstat(ic)[1],
                             "LS_bruto_%mes": 100 * ls.gross.mean(), "t_LS": nw_tstat(ls.gross)[1],
                             "Sharpe_bruto": sharpe(ls.gross), "Sharpe_neto": sharpe(ls.net),
                             "alfa_%mes": sp["alpha_%mes"], "t_alfa": sp["t_alpha"]})
            print(per, lab, "hecho", flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(TAB / "f10_estrategia_por_sector.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_rows", 200):
        print(R.drop(columns=["universo"]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
