"""Piloto S&P 500 · paso 5: test ciego 2018-2021 con modelos congelados.

Entrenamiento: panel CPZ de la variante sp500 (500 mayores por LME), última
ventana de 10 años disponible (meses de retorno 2007-2016, purga del último mes),
con las especificaciones e hiperparámetros congelados en el descubrimiento sp500
(frozen_params_*.json, clusters.json, ebm_gate.json). No se reajusta nada con
datos del piloto.
Test: características construidas con AlgoSeek + EDGAR (p1-p4), miembros reales
del S&P 500 al cierre de t-1. Periodo principal 2018-01..2021-12 (antes faltan
las ventanas de 12 meses); 2017 se informa aparte.
"""
import json
import os
import sys
from pathlib import Path

os.environ["UNIVERSE"] = "sp500"
sys.path.insert(0, "/home/user/tfm_2a/src")

import numpy as np
import pandas as pd

from common import CHARS, PROC as SPROC, load_panel, nw_tstat, rank_std, sharpe
from wf import MODELS, decile_ls, ic_series, spanning, summarize

import importlib
m2 = importlib.import_module("02_redundancy")

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"
TRAIN = ("2007-01-01", "2016-12-31")
TAG = os.environ.get("PILOT_TAG", "")  # "_solo_mercado": prueba sin datos EDGAR


def fit(model, params, X, y, w, d):
    cls = MODELS[model]
    if model in ("ridge", "lgbm"):
        m = cls(params)
        m.fit(None, None, None, None)
        m.refit(X, y, w)
    else:
        m = cls().fit(X, y, w, d)
    return m


def main():
    cl = json.load(open(SPROC / "clusters.json"))
    fc = json.load(open(SPROC / "frozen_params_comp.json"))
    f46 = json.load(open(SPROC / "frozen_params_char46.json"))
    gate = json.load(open(SPROC / "ebm_gate.json"))
    feats = cl["survivors"]

    tr = load_panel(None, cols=CHARS + ["permno", "ret", "y_rank", "w_t"])
    tr = tr[(tr.rdate >= TRAIN[0]) & (tr.rdate <= TRAIN[1])]
    tr = tr[tr.rdate != tr.rdate.max()].reset_index(drop=True)  # purga de 1 mes
    tr = pd.concat([tr, m2.build_composites(tr, cl["clusters"], cl["signs"])[feats]], axis=1)

    te = pd.read_parquet(PROC / f"chars_ranked{TAG}.parquet").rename(columns={"sec_id": "permno"})
    te["rdate"] = te["date"]
    te = pd.concat([te.reset_index(drop=True),
                    m2.build_composites(te, cl["clusters"], cl["signs"])[feats]], axis=1)

    specs = {"comp_fm": ("1 FM-Lewellen (compuestos)", feats, "fm", None),
             "comp_wols": ("2 OLS agrupada (compuestos)", feats, "wols", None),
             "comp_ridge": ("3 Ridge (compuestos)", feats, "ridge", fc["ridge_alpha"]),
             "comp_lgbm": ("4 LightGBM (compuestos)", feats, "lgbm", fc["lgbm"]),
             "char46_wols": ("OLS agrupada (46)", CHARS, "wols", None),
             "char46_ridge": ("Ridge (46)", CHARS, "ridge", f46["ridge_alpha"]),
             "char46_lgbm": ("LightGBM (46)", CHARS, "lgbm", f46["lgbm"])}
    if gate["char46"]["usar_EBM"]:
        specs["char46_ebm"] = ("EBM (46)", CHARS, "ebm", None)
    # señales simples de referencia (sin entrenamiento)
    singles = {"ST_REV": -1, "r12_2": 1, "SUV": 1, "BEME": 1, "OP": 1, "Investment": -1}

    rows, preds = [], {}
    for period, (a, b) in {"2018-2021": ("2018-01-01", "2021-12-31"),
                           "2017 (ventanas incompletas)": ("2017-01-01", "2017-12-31")}.items():
        T = te[(te.rdate >= a) & (te.rdate <= b)].reset_index(drop=True)
        for key, (lab, fs, mdl, fp) in specs.items():
            if key not in preds:
                print("entrenando", lab, flush=True)
                preds[key] = fit(mdl, fp, tr[fs].values.astype(np.float32), tr.y_rank.values,
                                 tr.w_t.values, tr.rdate.values)
            p = pd.Series(preds[key].predict(T[fs].values.astype(np.float32)), index=T.index)
            rows.append(evaluate(lab, period, T, p))
            if period == "2018-2021":
                T[f"pred_{key}"] = p
        for c, s in singles.items():
            if T.groupby("rdate")[c].std().fillna(0).eq(0).mean() > 0.5:
                continue  # característica sin datos (todo imputado a 0)
            rows.append(evaluate(f"señal simple {c} (signo {s:+d})", period, T, s * T[c]))
        if period == "2018-2021":
            T.to_parquet(PROC / f"preds_piloto{TAG}.parquet", index=False)
    R = pd.DataFrame(rows)
    R.to_csv(RES / f"p5_test_ciego{TAG}.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(R[["periodo", "modelo", "IC_medio", "t_NW_IC", "LS_bruto_%mes", "Sharpe_neto",
                 "alfa_%mes", "t_alfa"]].round(3).to_string(index=False))


def evaluate(lab, period, T, p):
    ic = ic_series(T, p)
    ls = decile_ls(T, p)
    r = {"periodo": period, **summarize(lab, ic, ls)}
    sp = spanning(ls.net)
    r.update({"alfa_%mes": sp["alpha_%mes"], "t_alfa": sp["t_alpha"], "R2": sp["R2"], "T": sp["T"]})
    return r


if __name__ == "__main__":
    main()
