"""Piloto · modelos entrenados por sector frente al modelo común, 2018-2021.

Entrenamiento por sector con los hiperparámetros congelados de la variante sp500:
  * hasta 2016: panel CPZ sp500 con el sector INFERIDO (09_sectors.py);
  * desde 2017: panel del piloto con el sector SIC de EDGAR (p8_sectors.py).
Las dos clasificaciones usan los mismos 12 sectores FF12, pero no son idénticas.
Dos versiones, como en p5/p7: entrenamiento único (CPZ 2007-2016) y
reentrenamiento anual (ventana [Y-10, Y-1] con datos del piloto).
Comparación con el modelo común sobre las mismas filas: IC dentro del sector y
cartera neutral por sector (deciles dentro del sector, 10 pb).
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

from common import BASE_PROC, CHARS, PROC as SPROC, load_panel, nw_tstat, sharpe
from wf import decile_ls, spanning
from p5_blind_test import fit, m2
from p8_sectors import sectors

s9 = importlib.import_module("09_sectors")
s11 = importlib.import_module("11_sector_training")

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"
MIN_TRAIN = 1000


def main():
    cl = json.load(open(SPROC / "clusters.json"))
    fc = json.load(open(SPROC / "frozen_params_comp.json"))
    f46 = json.load(open(SPROC / "frozen_params_char46.json"))
    feats = cl["survivors"]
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
    yrs = D.rdate.dt.year.values

    specs = {"comp_wols": ("OLS agrupada (compuestos), PRINCIPAL", feats, "wols", None),
             "char46_ridge": ("Ridge (46)", CHARS, "ridge", f46["ridge_alpha"]),
             "char46_lgbm": ("LightGBM (46)", CHARS, "lgbm", f46["lgbm"])}
    T = D[(D.fuente == "piloto") & (D.rdate >= "2018-01-01")].copy()

    def train_mask(Y, version):
        if version == "único":
            m = (yrs >= 2007) & (yrs <= 2016)
        else:
            m = (yrs >= Y - 10) & (yrs <= Y - 1)
        last = D.rdate[m].max()
        return m & (D.rdate != last).values

    for version in ("único", "anual"):
        for k, (lab, fs, mdl, fp) in specs.items():
            p = pd.Series(np.nan, index=T.index)
            for s in sorted(T.sector.unique()):
                cache = None
                for Y in range(2018, 2022):
                    tr = train_mask(Y, version) & (D.sector == s).values
                    if tr.sum() < MIN_TRAIN:
                        continue
                    if version == "anual" or cache is None:
                        cache = fit(mdl, fp, D.loc[tr, fs].values.astype(np.float32), D.y_rank[tr].values,
                                    D.w_t[tr].values, D.rdate[tr].values)
                    te = (T.sector == s) & (T.rdate.dt.year == Y)
                    if te.any():
                        p[te] = cache.predict(T.loc[te, fs].values.astype(np.float32))
            T[f"sect_{version}_{k}"] = p
            print(version, lab, "hecho", flush=True)

    # modelo común: predicciones de p5 (único) y p7 (anual)
    key = pd.MultiIndex.from_frame(T[["rdate", "permno"]])
    for version, f in (("único", "preds_piloto.parquet"), ("anual", "preds_piloto_anual.parquet")):
        B = pd.read_parquet(PROC / f).set_index(["rdate", "permno"])
        for k in specs:
            T[f"pool_{version}_{k}"] = B[f"pred_{k}"].reindex(key).values
    T = T.reset_index(drop=True)
    T.to_parquet(PROC / "preds_piloto_por_sector.parquet", index=False)

    rows, det = [], []
    for version in ("único", "anual"):
        for k, (lab, *_r) in specs.items():
            m = T[f"pool_{version}_{k}"].notna() & T[f"sect_{version}_{k}"].notna()
            oo = T[m].reset_index(drop=True)
            ics, res = {}, {}
            for v in ("pool", "sect"):
                col = f"{v}_{version}_{k}"
                ics[v] = s11.within_ic(oo.rdate, oo.sector, oo[col], oo.ret)
                ls = decile_ls(oo, s9.neutral_pred(oo, oo[col], oo.sector))
                res[v] = (ls, spanning(ls.net))
            dic = (ics["sect"] - ics["pool"]).dropna()
            r = {"entrenamiento": version, "modelo": lab, "cobertura_filas": float(m.mean())}
            for v, nm in (("pool", "común"), ("sect", "por_sector")):
                r[f"IC_{nm}"] = ics[v].mean()
                r[f"t_IC_{nm}"] = nw_tstat(ics[v])[1]
                r[f"Sharpe_neto_{nm}"] = sharpe(res[v][0].net)
                r[f"alfa_{nm}"] = res[v][1]["alpha_%mes"]
                r[f"t_alfa_{nm}"] = res[v][1]["t_alpha"]
            r["delta_IC"], r["t_delta_IC"] = dic.mean(), nw_tstat(dic)[1]
            rows.append(r)
            for s, g in oo.groupby("sector"):
                ip = s11.within_ic(g.rdate, g.sector, g[f"pool_{version}_{k}"], g.ret)
                isc = s11.within_ic(g.rdate, g.sector, g[f"sect_{version}_{k}"], g.ret)
                d = (isc - ip).dropna()
                det.append({"entrenamiento": version, "modelo": lab, "sector": s,
                            "acciones_mes": round(len(g) / g.rdate.nunique()),
                            "IC_común": ip.mean(), "IC_por_sector": isc.mean(),
                            "t_IC_por_sector": nw_tstat(isc)[1],
                            "delta_IC": d.mean(), "t_delta": nw_tstat(d)[1]})
    R, Dt = pd.DataFrame(rows), pd.DataFrame(det)
    R.to_csv(RES / "p9_entrenamiento_por_sector.csv", index=False)
    Dt.to_csv(RES / "p9_entrenamiento_por_sector_detalle.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_rows", 200):
        print(R.round(3).to_string(index=False))
        print(Dt.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
