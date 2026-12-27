"""p70 · Descargas para la lista de Darwinex: precios diarios (Yahoo, mismo formato que p36) y cuentas (SEC companyfacts). uso: yahoo | sec"""
import os, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
R = Path(__file__).resolve().parents[1]
u = pd.read_csv(R / "results/p65_universo_darwinex.csv")
if sys.argv[1] == "yahoo":
    import p36_holdout as h
    viejo = {f.stem for f in (R / "data/raw/yahoo").glob("*.parquet")}
    h.YD = R / "data/raw/p70/yahoo"                                      # carpeta aparte: p36 lee todo lo que hay en la suya
    T = [t for t in u.ticker if t not in viejo]
    with ThreadPoolExecutor(3) as ex:
        r = dict(zip(T, ex.map(lambda t: (h.baja(t), time.sleep(.5))[0], T)))
    print("yahoo", pd.Series(r).value_counts().to_dict(), [t for t, e in r.items() if e not in ("ok", "ya")])
else:
    def uno(c):
        f = R / f"data/raw/edgar/companyfacts/CIK{c:010d}.json"
        if f.exists():
            return "ya"
        for k in range(3):
            try:
                b = urllib.request.urlopen(urllib.request.Request(f"https://data.sec.gov/api/xbrl/companyfacts/{f.name}", headers={"User-Agent": os.environ["SEC_UA"]}), timeout=60).read()
                f.write_bytes(b); time.sleep(.5)
                return "ok"
            except Exception as e:
                m = f"{c} {type(e).__name__} {getattr(e, 'code', '')}"; time.sleep(1 + k)
        return m
    C = u.cik.astype(int).unique().tolist()
    with ThreadPoolExecutor(3) as ex:
        r = list(ex.map(uno, C))
    print("sec", pd.Series(r).value_counts().head(20).to_dict())
