"""Modelos entrenados por sector frente al modelo común (análisis posterior al holdout).

Para cada sector inferido (09_sectors.py) se ejecuta el mismo walk-forward anual
de las fases 4-5 (ventana de 10 años, purga de 1 mes, hiperparámetros
congelados del modelo común) pero usando SOLO las filas de ese sector: el sector
es el asignado en cada mes (point-in-time). Las predicciones de cada sector se
usan para ordenar acciones dentro de su sector.

Comparación (mismas filas, misma evaluación):
  * IC dentro del sector: correlación de rangos dentro de (mes, sector), media
    de los sectores ponderada por número de acciones -> serie mensual.
  * Cartera neutral por sector: deciles formados dentro de cada sector, LS 10 pb.
El modelo común es el de las fases 4-5 (predicciones guardadas).
Nota: con pesos normalizados, el mismo alfa de ridge pesa más en relación con
los datos cuando el sector tiene pocas filas (más encogimiento efectivo).
"""
import importlib
import json

import numpy as np
import pandas as pd

from common import BASE_PROC, CHARS, PROC, TAB, UNIVERSE, nw_tstat, sharpe
from wf import decile_ls, spanning, walk_forward

m4 = importlib.import_module("04_models")
s9 = importlib.import_module("09_sectors")

MIN_TRAIN = 2000  # filas mínimas de entrenamiento del sector para ajustar


def within_ic(rdate, sec, pred, ret) -> pd.Series:
    x = pd.DataFrame({"t": rdate, "s": sec, "p": pred, "r": ret}).dropna()
    x["pr"] = x.groupby(["t", "s"]).p.rank()
    x["rr"] = x.groupby(["t", "s"]).r.rank()
    g = x.groupby(["t", "s"])
    ic = g[["pr", "rr"]].apply(lambda d: d.pr.corr(d.rr) if len(d) >= 10 else np.nan)
    n = g.size()
    d = pd.DataFrame({"ic": ic, "n": n}).dropna() if len(x) else pd.DataFrame(columns=["ic", "n"])
    if d.empty:
        return pd.Series(dtype=float)
    return d.groupby(level=0).apply(lambda z: np.average(z.ic, weights=z.n))


def main():
    cl, df, _ = m4.load_data()
    df = df[df.rdate <= "2016-12-31"].reset_index(drop=True)
    feats = cl["survivors"]
    fc = json.load(open(PROC / "frozen_params_comp.json"))
    f46 = json.load(open(PROC / "frozen_params_char46.json"))
    S = pd.read_parquet(BASE_PROC / "sectors.parquet")[["date", "permno", "sector12"]].dropna()
    sec = df[["rdate", "permno"]].merge(S.rename(columns={"date": "rdate"}), on=["rdate", "permno"],
                                        how="left").sector12
    df["sector"] = sec.values

    specs = {"comp_wols": ("OLS agrupada (compuestos), PRINCIPAL", feats, "wols", None),
             "char46_ridge": ("Ridge (46)", CHARS, "ridge", f46["ridge_alpha"]),
             "char46_lgbm": ("LightGBM (46)", CHARS, "lgbm", f46["lgbm"])}

    # predicciones del modelo común (fases 4-5), alineadas por (rdate, permno)
    pooled = []
    for per, (d, P) in s9.frames_with_preds().items():
        pooled.append(pd.concat([d[["rdate", "permno"]].reset_index(drop=True),
                                 P[list(specs)].reset_index(drop=True)], axis=1))
    pooled = pd.concat(pooled).set_index(["rdate", "permno"])
    key = pd.MultiIndex.from_frame(df[["rdate", "permno"]])

    out = pd.DataFrame({"rdate": df.rdate, "permno": df.permno, "sector": df.sector, "ret": df.ret})
    for k, (lab, fs, mdl, fp) in specs.items():
        out[f"pool_{k}"] = pooled[k].reindex(key).values
        pr = pd.Series(np.nan, index=df.index)
        for s in sorted(df.sector.dropna().unique()):
            ds = df[df.sector == s]
            yrs = ds.rdate.dt.year
            ok = [Y for Y in range(1977, 2017) if yrs.between(Y - 10, Y - 1).sum() >= MIN_TRAIN]
            if not ok:
                continue
            first = ok[0]
            p, _ = walk_forward(ds, fs, mdl, first, 2016, fixed_params=fp, verbose=False)
            pr.loc[ds.index] = p.values
        out[f"sect_{k}"] = pr.values
        print(UNIVERSE, lab, "hecho", flush=True)
    out.to_parquet(PROC / "preds_por_sector.parquet", index=False)

    rows = []
    for per, (a, b) in {"desc 1977-2003": ("1977-01-01", "2003-12-31"),
                        "holdout 2004-2016": ("2004-01-01", "2016-12-31")}.items():
        o = out[(out.rdate >= a) & (out.rdate <= b) & out.sector.notna()].reset_index(drop=True)
        for k, (lab, *_r) in specs.items():
            m = o[f"pool_{k}"].notna() & o[f"sect_{k}"].notna()
            oo = o[m].reset_index(drop=True)
            ics, res = {}, {}
            for v in ("pool", "sect"):
                ics[v] = within_ic(oo.rdate, oo.sector, oo[f"{v}_{k}"], oo.ret)
                neu = s9.neutral_pred(oo.rename(columns={}), oo[f"{v}_{k}"], oo.sector)
                ls = decile_ls(oo, neu)
                res[v] = (ls, spanning(ls.net))
            dic = (ics["sect"] - ics["pool"]).dropna()
            r = {"universo": UNIVERSE, "periodo": per, "modelo": lab, "meses": len(dic),
                 "cobertura_filas": float(m.mean())}
            for v, nm in (("pool", "común"), ("sect", "por_sector")):
                r[f"IC_{nm}"] = ics[v].mean()
                r[f"t_IC_{nm}"] = nw_tstat(ics[v])[1]
                r[f"Sharpe_neto_{nm}"] = sharpe(res[v][0].net)
                r[f"alfa_{nm}"] = res[v][1]["alpha_%mes"]
                r[f"t_alfa_{nm}"] = res[v][1]["t_alpha"]
            r["delta_IC"] = dic.mean()
            r["t_delta_IC"] = nw_tstat(dic)[1]
            r["pct_meses_mejor"] = float((dic > 0).mean())
            rows.append(r)
    R = pd.DataFrame(rows)
    R.to_csv(TAB / "f11_entrenamiento_por_sector.csv", index=False)

    det = []
    for per, (a, b) in {"desc 1977-2003": ("1977-01-01", "2003-12-31"),
                        "holdout 2004-2016": ("2004-01-01", "2016-12-31")}.items():
        o = out[(out.rdate >= a) & (out.rdate <= b) & out.sector.notna()]
        for k, (lab, *_r) in specs.items():
            for s, g in o.groupby("sector"):
                g = g[g[f"pool_{k}"].notna() & g[f"sect_{k}"].notna()]
                if g.rdate.nunique() < 24:
                    continue
                ip = within_ic(g.rdate, g.sector, g[f"pool_{k}"], g.ret)
                isc = within_ic(g.rdate, g.sector, g[f"sect_{k}"], g.ret)
                d = (isc - ip).dropna()
                det.append({"universo": UNIVERSE, "periodo": per, "modelo": lab, "sector": s,
                            "IC_común": ip.mean(), "IC_por_sector": isc.mean(),
                            "delta_IC": d.mean(), "t_delta": nw_tstat(d)[1]})
    pd.DataFrame(det).to_csv(TAB / "f11_entrenamiento_por_sector_detalle.csv", index=False)
    with pd.option_context("display.width", 250):
        print(R.drop(columns=["universo"]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
