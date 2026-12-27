"""p60: enlaza las posiciones de acciones de EE. UU. con ticker y descarga precios de Yahoo de todas ellas."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd
import requests
R = Path(__file__).resolve().parents[1] / "data"
D = R / "processed/p60"
Y = R / "raw/p60/yahoo"
P0 = int(pd.Timestamp("2019-06-01").timestamp())


def baja(t):
    f = Y / f"{t}.json"
    if f.exists():
        return
    for k in range(3):
        try:
            r = requests.get(f"https://query{1 + k % 2}.finance.yahoo.com/v8/finance/chart/{t.replace('.', '-').replace('/', '-')}?period1={P0}&period2=1798156800&interval=1d&events=div,splits", headers={"User-Agent": "Mozilla/5.0 (research client)"}, timeout=30)
        except Exception:
            continue
        if r.status_code in (200, 404):
            f.write_text(r.text)
            return
        import time
        time.sleep(2 * k + 1)


def main():
    Y.mkdir(parents=True, exist_ok=True)
    a = pd.read_parquet(D / "posiciones.parquet")
    a = a[a.activo.eq("EC") & ~a.cesta & a.pais.isin(["US"]) | (a.fondo.eq("VMNFX") & a.activo.eq("EC"))].copy()
    c = pd.read_parquet(D / "cusip.parquet")
    a["ym"] = a.corte.str[:4] + a.corte.str[5:7]
    c = c.sort_values("ym").drop_duplicates(["cusip", "ym"], keep="last")
    a = a.merge(c.rename(columns={"ticker": "tk"}), on=["cusip", "ym"], how="left")
    u = c.drop_duplicates("cusip", keep="last").set_index("cusip").ticker
    a["tk"] = a.tk.fillna(a.cusip.map(u))
    a["precio"] = a.valor.abs() / a.saldo.abs()
    a.to_parquet(D / "enlazadas.parquet")
    for f, g in a.groupby("fondo"):
        print(f, "peso con ticker", round(g[g.tk.notna()].pct.abs().sum() / g.pct.abs().sum(), 3), "tickers", g.tk.nunique(), "sin", g[g.tk.isna()].nombre.unique()[:6])
    T = sorted(a.tk.dropna().unique())
    with ThreadPoolExecutor(12) as p:
        list(p.map(baja, T))
    print(len(T), len(list(Y.glob("*.json"))))


if __name__ == "__main__":
    main()
