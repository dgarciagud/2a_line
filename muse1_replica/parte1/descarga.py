"""Réplica independiente, parte 1: descarga de precios de Yahoo.

Guarda, por ETF: cierre ajustado (retorno total), cierre de Yahoo (ajustado por
splits, no por dividendos), splits y dividendos; y ^IRX (letras a 13 semanas).
"""
from pathlib import Path

import pandas as pd
import yfinance as yf

D = Path(__file__).parent / "data"
D.mkdir(exist_ok=True)
ETF = ["SPY", "EFA", "EEM", "IYR", "XLE", "TLT", "TIP", "EMB", "GLD", "SLV"]


def main():
    for t in ETF + ["^IRX"]:
        h = yf.Ticker(t).history(start="1999-01-01", end="2026-12-13", auto_adjust=False, actions=True)
        h.index = h.index.tz_localize(None).normalize()
        h.to_parquet(D / f"{t.replace('^', '')}.parquet")
        print(t, h.index.min().date(), h.index.max().date(), len(h),
              "splits:", h.loc[h["Stock Splits"] > 0, "Stock Splits"].to_dict() if "Stock Splits" in h else {})


if __name__ == "__main__":
    main()
