"""Piloto · resultados por sector, 2018-2021.

Sector: código SIC de la empresa en EDGAR (API submissions), agrupado en los 12
sectores de Fama-French (definiciones SIC de FF12). Es el SIC vigente hoy, no
point-in-time; los cambios de sector de una gran empresa son raros.

Para cada sector se aplica la estrategia por separado (IC de Spearman dentro del
sector y mes; long-short por quintiles dentro del sector, 10 pb). Además se
descompone la cartera global (asignación sectorial frente a selección) y se
compara con su versión neutral por sector. Predicciones: test ciego
(entrenamiento único) y reentrenamiento anual (p7).
"""
import json
import os
import sys
from pathlib import Path

os.environ["UNIVERSE"] = "sp500"
sys.path.insert(0, "/home/user/tfm_2a/src")

import numpy as np
import pandas as pd

from common import nw_tstat, sharpe
from wf import decile_ls, spanning

import importlib
s9 = importlib.import_module("09_sectors")

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"
SUB = ROOT / "data" / "raw" / "edgar" / "submissions"

FF12 = [("NoDur", [(100, 999), (2000, 2399), (2700, 2749), (2770, 2799), (3100, 3199), (3940, 3989)]),
        ("Durbl", [(2500, 2519), (2590, 2599), (3630, 3659), (3710, 3711), (3714, 3714), (3716, 3716),
                   (3750, 3751), (3792, 3792), (3900, 3939), (3990, 3999)]),
        ("Manuf", [(2520, 2589), (2600, 2699), (2750, 2769), (3000, 3099), (3200, 3569), (3580, 3629),
                   (3700, 3709), (3712, 3713), (3715, 3715), (3717, 3749), (3752, 3791), (3793, 3799),
                   (3830, 3839), (3860, 3899)]),
        ("Enrgy", [(1200, 1399), (2900, 2999)]),
        ("Chems", [(2800, 2829), (2840, 2899)]),
        ("BusEq", [(3570, 3579), (3660, 3692), (3694, 3699), (3810, 3829), (7370, 7379)]),
        ("Telcm", [(4800, 4899)]),
        ("Utils", [(4900, 4949)]),
        ("Shops", [(5000, 5999), (7200, 7299), (7600, 7699)]),
        ("Hlth", [(2830, 2839), (3693, 3693), (3840, 3859), (8000, 8099)]),
        ("Money", [(6000, 6999)])]
MODELS = {"comp_wols": "OLS agrupada (compuestos), PRINCIPAL", "char46_lgbm": "LightGBM (46)",
          "char46_wols": "OLS agrupada (46)"}
Q, MIN_N = 5, 15


def ff12(sic):
    if sic is None or np.isnan(sic):
        return np.nan
    for name, rng in FF12:
        if any(a <= sic <= b for a, b in rng):
            return name
    return "Other"


def sectors() -> pd.Series:
    L = pd.read_csv(RES / "p4_enlaces_secid_cik.csv")
    sic = {}
    for c in L.cik.unique():
        f = SUB / f"CIK{int(c):010d}.json"
        if f.exists():
            v = json.load(open(f)).get("sic")
            sic[c] = float(v) if v not in (None, "") else np.nan
    L["sic"] = L.cik.map(sic)
    L = L.dropna(subset=["sic"]).drop_duplicates("sec_id", keep="last")  # CIK más reciente
    s = L.set_index("sec_id").sic.map(ff12)
    return s


def main():
    sec_map = sectors()
    out_rows, glob_rows = [], []
    for tag, f in {"entrenamiento único": "preds_piloto.parquet",
                   "reentreno anual": "preds_piloto_anual.parquet"}.items():
        if not (PROC / f).exists():
            continue
        T = pd.read_parquet(PROC / f)
        T = T[T.rdate >= "2018-01-01"].reset_index(drop=True)
        sec = T.permno.map(sec_map)
        n = sec.groupby([T.rdate, sec]).transform("size")
        if tag == "entrenamiento único":
            comp = sec.groupby(T.rdate).value_counts(normalize=True).groupby(level=1).mean()
            print("composición media (% acciones):\n", (100 * comp).round(1).sort_values().to_string())
        for key, lab in MODELS.items():
            pred = T[f"pred_{key}"]
            for s in sorted(sec.dropna().unique()):
                m = (sec == s) & (n >= MIN_N) & pred.notna()
                if m.groupby(T.rdate).any().sum() < 24:
                    continue
                x = pd.DataFrame({"t": T.rdate[m], "p": pred[m], "r": T.ret[m]})
                ic = x.groupby("t")[["p", "r"]].apply(lambda g: g.p.rank().corr(g.r.rank()))
                ls = decile_ls(T, pred, q=Q, mask=m)
                sp = spanning(ls.net)
                out_rows.append({"predicciones": tag, "modelo": lab, "sector": s,
                                 "acciones_mes": round(m.groupby(T.rdate).sum().replace(0, np.nan).mean()),
                                 "meses": len(ic), "IC": ic.mean(), "t_IC": nw_tstat(ic)[1],
                                 "LS_bruto_%mes": 100 * ls.gross.mean(), "Sharpe_neto": sharpe(ls.net),
                                 "alfa_%mes": sp["alpha_%mes"], "t_alfa": sp["t_alpha"]})
            # cartera global: descomposición y versión neutral por sector (deciles)
            D = s9.sector_decomposition(T, pred, sec).dropna()
            neu = s9.neutral_pred(T, pred, sec)
            ok = sec.notna()
            for ver, p in (("sin neutralizar", pred.where(ok)), ("neutral por sector", neu)):
                ls = decile_ls(T, p)
                sp = spanning(ls.net)
                glob_rows.append({"predicciones": tag, "modelo": lab, "versión": ver,
                                  "LS_bruto_%mes": 100 * ls.gross.mean(), "Sharpe_neto": sharpe(ls.net),
                                  "alfa_%mes": sp["alpha_%mes"], "t_alfa": sp["t_alpha"],
                                  "asignación_%mes": 100 * D.asignacion.mean() if ver == "sin neutralizar" else np.nan,
                                  "t_asignación": nw_tstat(D.asignacion)[1] if ver == "sin neutralizar" else np.nan,
                                  "selección_%mes": 100 * D.seleccion.mean() if ver == "sin neutralizar" else np.nan,
                                  "t_selección": nw_tstat(D.seleccion)[1] if ver == "sin neutralizar" else np.nan})
    R, G = pd.DataFrame(out_rows), pd.DataFrame(glob_rows)
    R.to_csv(RES / "p8_estrategia_por_sector.csv", index=False)
    G.to_csv(RES / "p8_cartera_global_sectores.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_rows", 200):
        print(R.round(3).to_string(index=False))
        print(G.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
