"""p66: SIC de las empresas líquidas que no están en Darwinex (para separar REIT)."""
import json, os, time, urllib.request
from pathlib import Path
import pandas as pd
R = Path(__file__).resolve().parents[1]
m = pd.DataFrame(json.loads((R / "data/raw/edgar/company_tickers.json").read_text()).values()).drop_duplicates("ticker").set_index("ticker").cik_str
v = pd.read_parquet(R / "data/processed/p66_volumen.parquet"); n = mal = 0
for c in v[v.viva & (v[["v19", "v20"]].max(axis=1) > 20) & v.dz.isna()].act.map(m).dropna().astype(int):
    f = R / f"data/raw/edgar/submissions/CIK{c:010d}.json"
    if not f.exists():
        try:
            f.write_bytes(urllib.request.urlopen(urllib.request.Request(f"https://data.sec.gov/submissions/{f.name}", headers={"User-Agent": os.environ["SEC_UA"]}), timeout=30).read()); n += 1
        except Exception:
            mal += 1
        time.sleep(.12)
print("bajadas", n, "fallos", mal)
