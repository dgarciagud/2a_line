"""Fechas reales de presentación de cada 10-K (API submissions de la SEC).
companyfacts conserva, para cada valor, solo la ÚLTIMA presentación que lo
repitió; la fecha en que el dato estuvo disponible por primera vez se toma de
aquí: fecha del 10-K original cuyo periodo (reportDate) es el cierre fiscal."""
import json, sys, time
from pathlib import Path
import pandas as pd, requests
sys.path.insert(0, str(Path(__file__).parent))
from p2_edgar_download import identity, get, RAW, CF
SUB = RAW / "submissions"; SUB.mkdir(exist_ok=True)
s = requests.Session(); s.headers.update({"User-Agent": identity()})
rows = []
ciks = sorted(int(f.stem[3:]) for f in CF.glob("CIK*.json"))
for i, c in enumerate(ciks):
    f = SUB / f"CIK{c:010d}.json"
    if not f.exists():
        get(s, f"https://data.sec.gov/submissions/CIK{c:010d}.json", f); time.sleep(0.12)
    js = json.load(open(f))
    parts = [js["filings"]["recent"]]
    for extra in js["filings"].get("files", []):
        g = SUB / extra["name"]
        if not g.exists():
            get(s, f"https://data.sec.gov/submissions/{extra['name']}", g); time.sleep(0.12)
        parts.append(json.load(open(g)))
    for p in parts:
        d = pd.DataFrame({k: p[k] for k in ("accessionNumber", "form", "filingDate", "reportDate")})
        d = d[d.form.isin(["10-K", "10-K405", "10-KT", "10-K/A"])]
        d["cik"] = c
        rows.append(d)
    if i % 100 == 0:
        print(i, "/", len(ciks), flush=True)
D = pd.concat(rows, ignore_index=True)
D.to_parquet(RAW / "filings_10k.parquet", index=False)
print(D.shape, D.groupby("form").size().to_dict())
