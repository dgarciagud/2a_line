"""Piloto · modelos por sector con hiperparámetros adaptados, 2018-2021.

Variantes de src/12_sector_tuning.py aplicadas al piloto, con lo CONGELADO en el
descubrimiento de la variante sp500 (sector_tuning_frozen.json):
  A. factor de escala compartido (ridge y LightGBM);
  B. rejilla por sector (valor modal de cada sector);
  C. Bayes empírico hacia el modelo común (se estima cada año, sin elección).
Datos de entrenamiento como en p9: CPZ sp500 con sector inferido hasta 2016 y el
piloto con sector SIC desde 2017. Dos versiones: entrenamiento único (2007-2016)
y reentrenamiento anual.
"""
import importlib
import json
import os
import sys
from pathlib import Path

os.environ["UNIVERSE"] = "sp500"
sys.path.insert(0, "/home/user/tfm_2a/src")
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import pandas as pd

from common import BASE_PROC, CHARS, PROC as SPROC, load_panel
from p5_blind_test import m2
from p8_sectors import sectors

t12 = importlib.import_module("12_sector_tuning")

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"
MIN_TRAIN = 1000


def main():
    cl = json.load(open(SPROC / "clusters.json"))
    fz = json.load(open(SPROC / "sector_tuning_frozen.json"))
    feats = cl["survivors"]
    a_pool = fz["a_pool"]
    cols = ["rdate", "permno", "ret", "y_rank", "w_t", "sector"] + CHARS + feats
    cpz = load_panel(None, cols=CHARS + ["permno", "ret", "y_rank", "w_t"])
    cpz = cpz[(cpz.rdate >= "2006-01-01") & (cpz.rdate <= "2016-12-31")].reset_index(drop=True)
    cpz = pd.concat([cpz, m2.build_composites(cpz, cl["clusters"], cl["signs"])[feats]], axis=1)
    S = pd.read_parquet(BASE_PROC / "sectors.parquet")[["date", "permno", "sector12"]].dropna()
    cpz["sector"] = cpz[["rdate", "permno"]].merge(S.rename(columns={"date": "rdate"}),
                                                   on=["rdate", "permno"], how="left").sector12.values
    pil = pd.read_parquet(PROC / "chars_ranked.parquet").rename(columns={"sec_id": "permno"})
    pil["rdate"] = pil["date"]
    pil = pd.concat([pil.reset_index(drop=True),
                     m2.build_composites(pil, cl["clusters"], cl["signs"])[feats]], axis=1)
    pil["sector"] = pil.permno.map(sectors())
    D = pd.concat([cpz[cols].assign(fuente="CPZ"), pil[cols].assign(fuente="piloto")], ignore_index=True)
    D = D[D.sector.notna()].reset_index(drop=True)
    X46, Xc = D[CHARS].values.astype(np.float64), D[feats].values.astype(np.float64)
    y, w, rd, yrs, sec = D.y_rank.values, D.w_t.values, D.rdate.values, D.rdate.dt.year.values, D.sector.values
    pil_mask = (D.fuente == "piloto").values

    allB_r = list(fz["B_ridge"].values())
    fbB = max(set(allB_r), key=allB_r.count)
    A = fz["A_lgbm"]
    tabs = []
    for version in ("único", "anual"):
        P = {k: np.full(len(D), np.nan) for k in ["A_ridge", "B_ridge", "C_ridge", "C_wols", "A_lgbm", "B_lgbm"]}
        for Y in range(2018, 2022):
            tr = ((yrs >= 2007) & (yrs <= 2016)) if version == "único" else ((yrs >= Y - 10) & (yrs <= Y - 1))
            tr &= rd != rd[tr].max()
            te = pil_mask & (yrs == Y)
            cnt = pd.Series(sec[tr]).value_counts()
            secs = [s for s in cnt.index if cnt[s] >= MIN_TRAIN]
            r = {s: cnt[s] / tr.sum() for s in secs}
            for s in secs:
                t_, e_ = tr & (sec == s), te & (sec == s)
                if not e_.any():
                    continue
                P["A_ridge"][e_] = t12.ridge_pred(X46[t_], y[t_], w[t_], fz["A_ridge_c"] * r[s] * a_pool, X46[e_])
                P["B_ridge"][e_] = t12.ridge_pred(X46[t_], y[t_], w[t_], fz["B_ridge"].get(s, fbB), X46[e_])
                prm = {"num_leaves": A["num_leaves"],
                       "min_child_samples": max(t12.MIN_MCS, int(round(A["c"] * r[s] * A["mcs_común"])))}
                ne = A["n_est"].get(s, int(np.median(list(A["n_est"].values()))))
                P["A_lgbm"][e_] = t12.lgbm_fit_pred(X46[t_], y[t_], w[t_], prm, ne, X46[e_])
                gb = fz["B_lgbm"].get(s)
                if gb is None:  # sector sin elección en el descubrimiento: la más frecuente
                    vals = list(fz["B_lgbm"].values())
                    gb = max(vals, key=lambda v: sum(v == u for u in vals))
                P["B_lgbm"][e_] = t12.lgbm_fit_pred(X46[t_], y[t_], w[t_],
                                                    {"num_leaves": gb["num_leaves"],
                                                     "min_child_samples": gb["min_child_samples"]},
                                                    gb["n_est"], X46[e_])
            for key, X, ca in (("C_wols", Xc, 0.0), ("C_ridge", X46, a_pool)):
                pred, tau2, lam = t12.eb_shrink(X[tr], y[tr], w[tr], sec[tr], secs, ca, X[te], sec[te])
                P[key][te] = pred
                print(version, Y, key, "tau2=%.2e" % tau2,
                      {s: (round(v, 0) if np.isfinite(v) else "inf") for s, v in lam.items()}, flush=True)
        out = D.loc[pil_mask & (yrs >= 2018), ["rdate", "permno", "sector", "ret"]].copy()
        for k, v in P.items():
            out[k] = v[pil_mask & (yrs >= 2018)]
        prev = pd.read_parquet(PROC / "preds_piloto_por_sector.parquet")
        ren = {f"pool_{version}_{k}": f"pool_{k}" for k in ("comp_wols", "char46_ridge", "char46_lgbm")}
        ren.update({f"sect_{version}_{k}": f"sect_{k}" for k in ("comp_wols", "char46_ridge", "char46_lgbm")})
        out = out.merge(prev[["rdate", "permno"] + list(ren)].rename(columns=ren), on=["rdate", "permno"], how="left")
        out.to_parquet(PROC / f"preds_piloto_sector_tuning_{version}.parquet", index=False)
        print("== entrenamiento", version)
        R = t12.evaluate(out, {"2018-2021": ("2018-01-01", "2021-12-31")}, tag=" piloto")
        R.insert(1, "entrenamiento", version)
        tabs.append(R)
    pd.concat(tabs).to_csv(RES / "p10_sector_hiperparametros.csv", index=False)


if __name__ == "__main__":
    main()
