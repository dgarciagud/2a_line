"""Piloto · paso 11: experimento Darwinex en el S&P 500 real, 2018-2021.

Modelos de src/13_darwinex.py entrenados una vez con el universo CPZ completo
(meses de retorno 2007-2016, purga de 1 mes) y los hiperparámetros congelados en
el descubrimiento (frozen_darwinex.json). Se aplican a las características del
piloto, rankeadas dentro de los miembros del S&P 500 (equivalente a la versión
"rango 600" del experimento CPZ). Carteras, costes y escenarios: los del
prerregistro. La comisión implícita de Darwinex (0,02 USD/acción) se informa con
los precios reales.
"""
import importlib
import json
import sys
from pathlib import Path

sys.path.insert(0, "/home/user/tfm_2a/src")
import numpy as np
import pandas as pd

from common import CHARS, load_panel, sharpe
from wf import ridge_fit, spanning

d13 = importlib.import_module("13_darwinex")
ROOT = Path(__file__).resolve().parents[1]
PROC, RES = ROOT / "data" / "processed", ROOT / "results"
TRAIN = ("2007-01-01", "2016-12-31")
TEST = ("2018-01-01", "2021-12-31")


def main():
    fr = json.load(open(d13.OUT / "frozen_darwinex.json"))
    tr = load_panel(cols=["permno", "ret", "y_rank", "w_t"] + CHARS)
    tr = tr[(tr.rdate >= TRAIN[0]) & (tr.rdate <= TRAIN[1])]
    tr = tr[tr.rdate != tr.rdate.max()].sort_values(["rdate", "permno"]).reset_index(drop=True)
    tr["lab"] = tr.groupby("rdate").ret.transform(
        lambda s: np.floor((s.rank(method="first") - 1) / len(s) * 10)).astype(int)
    X, y, w, lab, rd = (tr[CHARS].values.astype(np.float32), tr.y_rank.values, tr.w_t.values,
                        tr.lab.values, tr.rdate.values)

    te = pd.read_parquet(PROC / "chars_ranked.parquet").rename(columns={"sec_id": "permno"})
    te["rdate"] = te["date"]
    te = te[(te.rdate >= TEST[0]) & (te.rdate <= TEST[1])].sort_values(["rdate", "permno"])
    te = te.reset_index(drop=True)
    Xt = te[CHARS].values.astype(np.float32)
    P = te[["rdate", "permno", "ret"]].copy()

    b = ridge_fit(X, y, w, 0.0)
    P["ols46"] = b[0] + Xt @ b[1:]
    for m in d13.MODELS[1:]:
        sel = fr[m]
        kind = d13.kind_of(m)
        cfg = {k: sel[k] for k in ("num_leaves", "min_child_samples")}
        dirs = [+1] if kind == "reg" else [+1, -1]
        ms = [d13.fit_lgbm(kind, X, y, lab, rd, cfg, sel["n_estimators"], sel["lr"], d) for d in dirs]
        P[m] = d13.score(ms, Xt, te.rdate.values)
        print("entrenado", m, sel, flush=True)
    P.to_parquet(PROC / "preds_piloto_darwinex.parquet", index=False)

    rows = []
    for c in d13.MODELS:
        ic = P.groupby("rdate")[[c, "ret"]].apply(lambda g: g[c].rank().corr(g.ret.rank()))
        row = {"modelo": c, "IC": ic.mean(), "t_IC": ic.mean() / ic.std() * np.sqrt(len(ic)),
               "pct_meses_IC>0": 100 * (ic > 0).mean()}
        for bands in (False, True):
            pf = d13.portfolio(P, c, bands)
            tag = "bandas" if bands else "deciles"
            row[f"{tag}_bruto_%mes"] = 100 * pf.gross.mean()
            row[f"{tag}_turnover"] = pf.turnover.mean()
            row[f"{tag}_Sharpe_bruto"] = sharpe(pf.gross)
            for cn, cb in d13.COST_BP.items():
                for fn, fa in d13.FIN_ANUAL.items():
                    row[f"{tag}_Sharpe_{cn}_{fn}"] = sharpe(pf.gross - pf.turnover * cb / 1e4 - 2 * fa / 1200)
            sp = spanning(pf.gross - pf.turnover * d13.COST_BP["base"] / 1e4 - 2 * d13.FIN_ANUAL["base"] / 1200)
            row[f"{tag}_alfa_base_%mes"], row[f"{tag}_t_alfa_base"] = sp["alpha_%mes"], sp["t_alpha"]
        rows.append(row)
        print(c, f"IC {row['IC']:.3f} ({row['t_IC']:.1f}) Sharpe bandas bruto {row['bandas_Sharpe_bruto']:.2f}"
                 f" base {row['bandas_Sharpe_base_base']:.2f}", flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(RES / "p11_darwinex.csv", index=False)

    # comisión implícita de 0,02 USD/acción con los precios reales (pb por lado)
    mk = pd.read_parquet(PROC / "market_panel.parquet")
    px = mk.loc[(mk.date >= TEST[0]) & (mk.date <= TEST[1]), "close_fin_mes"]
    pb = 0.02 / px[px > 0] * 1e4
    print(f"Comisión implícita (pb por lado): mediana {pb.median():.1f}, media {pb.mean():.1f}")
    pd.DataFrame([{"comision_pb_mediana": pb.median(), "comision_pb_media": pb.mean()}]).to_csv(
        RES / "p11_comision_implicita.csv", index=False)


if __name__ == "__main__":
    main()
