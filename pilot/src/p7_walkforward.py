"""Piloto · robustez: walk-forward anual con los datos del propio piloto.

Igual que el holdout 2004-2016: para predecir el año Y se reentrena con los meses
de retorno de [Y-10, Y-1], quitando el último mes (purga), con los
hiperparámetros congelados. Las filas hasta 2016 vienen del panel CPZ sp500 y
las de 2017 en adelante de las características construidas en el piloto
(AlgoSeek + EDGAR). Las filas de 2017 entran con las ventanas de 12 meses aún
incompletas (imputadas a 0), como en el test ciego.
"""
import json
import os
import sys
from pathlib import Path

os.environ["UNIVERSE"] = "sp500"
sys.path.insert(0, "/home/user/tfm_2a/src")
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import pandas as pd

from common import CHARS, PROC as SPROC, load_panel
from wf import ic_series
from p5_blind_test import evaluate, fit, m2

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"


def main():
    cl = json.load(open(SPROC / "clusters.json"))
    fc = json.load(open(SPROC / "frozen_params_comp.json"))
    f46 = json.load(open(SPROC / "frozen_params_char46.json"))
    gate = json.load(open(SPROC / "ebm_gate.json"))
    feats = cl["survivors"]
    cols = ["rdate", "permno", "ret", "y_rank", "w_t"] + CHARS + feats

    cpz = load_panel(None, cols=CHARS + ["permno", "ret", "y_rank", "w_t"])
    cpz = cpz[(cpz.rdate >= "2007-01-01") & (cpz.rdate <= "2016-12-31")].reset_index(drop=True)
    cpz = pd.concat([cpz, m2.build_composites(cpz, cl["clusters"], cl["signs"])[feats]], axis=1)
    pil = pd.read_parquet(PROC / "chars_ranked.parquet").rename(columns={"sec_id": "permno"})
    pil["rdate"] = pil["date"]
    pil = pd.concat([pil.reset_index(drop=True),
                     m2.build_composites(pil, cl["clusters"], cl["signs"])[feats]], axis=1)
    D = pd.concat([cpz[cols].assign(fuente="CPZ"), pil[cols].assign(fuente="piloto")],
                  ignore_index=True)

    specs = {"comp_fm": ("1 FM-Lewellen (compuestos)", feats, "fm", None),
             "comp_wols": ("2 OLS agrupada (compuestos)", feats, "wols", None),
             "comp_ridge": ("3 Ridge (compuestos)", feats, "ridge", fc["ridge_alpha"]),
             "comp_lgbm": ("4 LightGBM (compuestos)", feats, "lgbm", fc["lgbm"]),
             "char46_wols": ("OLS agrupada (46)", CHARS, "wols", None),
             "char46_ridge": ("Ridge (46)", CHARS, "ridge", f46["ridge_alpha"]),
             "char46_lgbm": ("LightGBM (46)", CHARS, "lgbm", f46["lgbm"])}
    if gate["char46"]["usar_EBM"]:
        specs["char46_ebm"] = ("EBM (46)", CHARS, "ebm", None)

    years = D.rdate.dt.year.values
    T = D[(D.fuente == "piloto") & (D.rdate >= "2018-01-01")].copy()
    info = []
    for key, (lab, fs, mdl, fp) in specs.items():
        p = pd.Series(np.nan, index=T.index)
        for Y in range(2018, 2022):
            tr = (years >= Y - 10) & (years <= Y - 1)
            last = D.rdate[tr].max()
            tr &= (D.rdate != last).values
            m = fit(mdl, fp, D.loc[tr, fs].values.astype(np.float32), D.y_rank[tr].values,
                    D.w_t[tr].values, D.rdate[tr].values)
            te = T.rdate.dt.year == Y
            p[te] = m.predict(T.loc[te, fs].values.astype(np.float32))
            info.append({"modelo": lab, "año": Y, "n_train": int(tr.sum()),
                         "filas_piloto_en_train": int((tr & (D.fuente == "piloto").values).sum())})
        T[f"pred_{key}"] = p
        print("hecho:", lab, flush=True)

    T.to_parquet(PROC / "preds_piloto_anual.parquet", index=False)
    # comparación con el test ciego (entrenamiento único 2007-2016)
    B = pd.read_parquet(PROC / "preds_piloto.parquet")
    B = B[B.rdate >= "2018-01-01"].set_index(["rdate", "permno"])
    Ti = T.reset_index(drop=True)
    rows, yearly = [], []
    for key, (lab, *_rest) in specs.items():
        r = evaluate(lab, "2018-2021", Ti, Ti[f"pred_{key}"])
        b = B[f"pred_{key}"].reindex(pd.MultiIndex.from_frame(Ti[["rdate", "permno"]])).values
        rb = evaluate(lab, "2018-2021", Ti, pd.Series(b, index=Ti.index))
        rows.append({"modelo": lab,
                     "IC_unico": rb["IC_medio"], "t_IC_unico": rb["t_NW_IC"],
                     "IC_anual": r["IC_medio"], "t_IC_anual": r["t_NW_IC"],
                     "Sharpe_neto_unico": rb["Sharpe_neto"], "Sharpe_neto_anual": r["Sharpe_neto"],
                     "alfa_unico": rb["alfa_%mes"], "t_alfa_unico": rb["t_alfa"],
                     "alfa_anual": r["alfa_%mes"], "t_alfa_anual": r["t_alfa"]})
        ica = ic_series(Ti, Ti[f"pred_{key}"])
        icb = ic_series(Ti, pd.Series(b, index=Ti.index))
        for Y in range(2018, 2022):
            yearly.append({"modelo": lab, "año": Y,
                           "IC_unico": icb[icb.index.year == Y].mean(),
                           "IC_anual": ica[ica.index.year == Y].mean()})
    R = pd.DataFrame(rows)
    Yr = pd.DataFrame(yearly)
    R.to_csv(RES / "p7_walkforward_vs_unico.csv", index=False)
    Yr.to_csv(RES / "p7_ic_por_anio.csv", index=False)
    pd.DataFrame(info).to_csv(RES / "p7_tamano_entrenamiento.csv", index=False)
    with pd.option_context("display.width", 220):
        print(R.round(3).to_string(index=False))
        print(Yr.pivot(index="modelo", columns="año", values=["IC_unico", "IC_anual"]).round(3).to_string())


if __name__ == "__main__":
    main()
