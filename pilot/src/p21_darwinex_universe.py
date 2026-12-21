"""p21 — Universo de acciones de Darwinex frente al S&P 500.

Fuente: tabla pública de condiciones de Darwinex (www.darwinex.com/forex-cfds/stocks-usd,
datos en /graphics/spreads?dx_platform=DX), capturada el 2026-12-14 en
data/raw/darwinex/spreads_2026-12-14.json. Es la lista de HOY: no sirve como filtro
histórico (sesgo de supervivencia), solo para la operativa y los costes.

Salidas:
  results/p21_darwinex_universo.csv  una fila por acción Darwinex con condiciones,
                                     pertenencia al S&P 500 y liquidez oct-nov 2026
  results/p21_sp500_sin_cfd.csv      miembros del S&P 500 (nov-2026) sin CFD
  results/p21_resumen.csv            distribución de liquidez por grupo
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PXD = RAW / "prices_hf"
EXT = ROOT / "data" / "processed" / "ext2026"
RES = ROOT / "results"
HF = "AYUSHKHAIRE/all-stock-market-data-daily-updates"
SNAP = RAW / "darwinex" / "spreads_2026-12-14.json"
FIX = {"BRKb": "BRK-B"}             # notación Darwinex -> notación de membresía
W0, W1 = "2026-10-01", "2026-11-30"  # ventana de liquidez


def darwinex() -> pd.DataFrame:
    s = pd.DataFrame(json.load(open(SNAP))["stocks"])
    s["tk"] = s.asset.map(lambda a: FIX.get(a, a.replace(".", "-")))
    return s[["asset", "tk", "description", "market", "platforms", "margin", "sellShortAvailable",
              "commission", "swapLong", "swapShort", "opentime", "closetime"]]


def prices(tickers) -> pd.DataFrame:
    files = {Path(p).stem: p for p in json.loads((PXD / "_files.json").read_text()) if p.endswith(".csv")}
    out = []
    for t in tickers:
        f = PXD / f"{t}.csv"
        if not f.exists() and t in files:
            r = requests.get(f"https://huggingface.co/datasets/{HF}/resolve/{os.environ.get('HF_REV', 'main')}/{files[t]}", timeout=120)
            if r.ok:
                f.write_bytes(r.content)
        if f.exists():
            d = pd.read_csv(f)
            d.columns = [c.lower() for c in d.columns]
            d["date"] = pd.to_datetime(d["timestamp"], unit="s", utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()
            d = d[(d.date >= W0) & (d.date <= W1)]
            if len(d):
                out.append(pd.DataFrame({"tk": t, "dv": d.close * d.volume, "close": d.close}))
    return pd.concat(out)


def main():
    D = darwinex()
    M = pd.read_parquet(EXT / "membership_monthly.parquet")
    now = M[M.fecha == "2026-11-30"]
    sp_now = set(now.ticker_hist.str.replace(".", "-", regex=False))
    sp_ever = set(M.ticker_hist.dropna().str.replace(".", "-", regex=False)) | set(M.ticker.dropna())
    D["sp500_nov26"] = D.tk.isin(sp_now)
    D["sp500_2017_26"] = D.tk.isin(sp_ever)

    # liquidez: miembros del S&P desde daily_bars; el resto desde el dataset de HF
    B = pd.read_parquet(EXT / "daily_bars.parquet")
    B = B[(B.date >= W0) & (B.date <= W1)]
    B = pd.DataFrame({"tk": B.ticker, "dv": B.close * B.volume, "close": B.close})
    need = sorted(set(D.tk) - set(B.tk))
    P = pd.concat([B, prices(need)])
    L = P.groupby("tk").agg(adv_musd=("dv", lambda x: x.median() / 1e6), price=("close", "last"))
    D = D.join(L, on="tk")
    D["grupo"] = np.where(D.sp500_nov26, "S&P 500 actual",
                          np.where(D.sp500_2017_26, "S&P 500 antes", "Nunca S&P 500"))

    sp_all = pd.DataFrame({"tk": sorted(sp_now)}).join(L, on="tk")
    sp_all["grupo"] = np.where(sp_all.tk.isin(D.tk), "S&P 500 con CFD", "S&P 500 sin CFD")

    q = lambda x: pd.Series({"n": len(x), "sin_precio": x.isna().sum(),
                             **{f"p{int(p*100)}": x.quantile(p) for p in (.05, .1, .25, .5)}})
    R = pd.concat([D.groupby("grupo").adv_musd.apply(q).unstack(),
                   sp_all.groupby("grupo").adv_musd.apply(q).unstack()]).round(0)
    D.to_csv(RES / "p21_darwinex_universo.csv", index=False)
    sp_all[sp_all.grupo == "S&P 500 sin CFD"].sort_values("adv_musd").to_csv(RES / "p21_sp500_sin_cfd.csv", index=False)
    R.to_csv(RES / "p21_resumen.csv")
    print(R.to_string())
    print("\nNunca S&P, 15 menos líquidas:\n",
          D[D.grupo == "Nunca S&P 500"].nsmallest(15, "adv_musd")[["asset", "description", "adv_musd", "price"]].to_string(index=False))
    print("\nDarwinex con ADV < 50 M$:", (D.adv_musd < 50).sum(), " < 20 M$:", (D.adv_musd < 20).sum())
    print("Sin precio:", D[D.adv_musd.isna()].asset.tolist())


if __name__ == "__main__":
    main()
