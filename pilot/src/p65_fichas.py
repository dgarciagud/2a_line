"""p65 · Fichas de la SEC (sector, estado, primer informe) de las acciones de Darwinex que no están en el panel."""
import os, time, urllib.request
from pathlib import Path
import pandas as pd
R = Path(__file__).resolve().parents[1]
u, n, mal = pd.read_csv(R / "results/p65_universo_darwinex.csv"), 0, []
for c in u[~u.en_panel_p32].cik.dropna().astype(int):
    f = R / f"data/raw/edgar/submissions/CIK{c:010d}.json"
    if f.exists():
        continue
    try:
        f.write_bytes(urllib.request.urlopen(urllib.request.Request(f"https://data.sec.gov/submissions/{f.name}", headers={"User-Agent": os.environ["SEC_UA"]}), timeout=30).read())
        n += 1
    except Exception as e:
        mal.append((c, type(e).__name__))
    time.sleep(.13)
print("bajadas", n, "fallos", mal)
