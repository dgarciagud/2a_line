"""Piloto S&P 500 · paso 2: descarga de EDGAR (SEC).

1. company_tickers.json: ticker -> CIK (tickers vigentes).
2. companyfacts por CIK: todos los hechos XBRL con su fecha de presentación
   ('filed'), formulario y periodo. Permite usar el valor tal como se presentó
   por primera vez (point-in-time), no el reexpresado.

La SEC exige un User-Agent con nombre y email de contacto. Este script lo lee de
la variable de entorno EDGAR_IDENTITY o del fichero pilot/.env (no versionado),
que debe crear la propia persona usuaria. Ritmo: < 10 peticiones por segundo.
"""
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "edgar"
CF = RAW / "companyfacts"
BARS = Path("/home/user/mlft/data/equities/market/sp500/daily_bars.parquet")


def identity() -> str:
    ua = os.environ.get("EDGAR_IDENTITY")
    if not ua and (ROOT / ".env").exists():
        for line in (ROOT / ".env").read_text().splitlines():
            if line.startswith("EDGAR_IDENTITY="):
                ua = line.split("=", 1)[1].strip().strip('"').strip("'")
    if not ua or "@" not in ua:
        sys.exit("Falta EDGAR_IDENTITY (nombre y email) en el entorno o en pilot/.env")
    return ua


def get(sess, url, path=None):
    for k in range(4):
        r = sess.get(url, timeout=60)
        if r.status_code == 200:
            if path:
                path.write_bytes(r.content)
            return r
        if r.status_code == 404:
            return r
        time.sleep(2 ** k)
    r.raise_for_status()


def norm(t: str) -> str:
    return t.upper().replace(".", "-").replace("/", "-")


def main():
    CF.mkdir(parents=True, exist_ok=True)
    s = requests.Session()
    s.headers.update({"User-Agent": identity(), "Accept-Encoding": "gzip, deflate"})
    tk = RAW / "company_tickers.json"
    if not tk.exists():
        get(s, "https://www.sec.gov/files/company_tickers.json", tk)
    T = pd.DataFrame(json.load(open(tk)).values())
    T["key"] = T.ticker.map(norm)
    bars = pd.read_parquet(BARS, columns=["symbol", "sec_id", "date"])
    sym = bars.groupby(["sec_id", "symbol"]).date.agg(["min", "max"]).reset_index()
    sym["key"] = sym.symbol.map(norm)
    m = sym.merge(T[["key", "cik_str", "title"]], on="key", how="left")
    m.to_csv(RAW / "mapeo_ticker_cik.csv", index=False)
    print(f"símbolos: {len(m)}; con CIK: {m.cik_str.notna().sum()}; sec_id con algún CIK: "
          f"{m.groupby('sec_id').cik_str.apply(lambda x: x.notna().any()).sum()} de {m.sec_id.nunique()}")
    print("sin CIK:", sorted(m[m.cik_str.isna()].symbol.unique()))
    ciks = sorted(m.cik_str.dropna().astype(int).unique())
    for i, c in enumerate(ciks):
        f = CF / f"CIK{c:010d}.json"
        if f.exists():
            continue
        get(s, f"https://data.sec.gov/api/xbrl/companyfacts/CIK{c:010d}.json", f)
        time.sleep(0.15)
        if i % 50 == 0:
            print(i, "/", len(ciks), flush=True)
    print("companyfacts descargados:", len(list(CF.glob("*.json"))))


if __name__ == "__main__":
    main()
