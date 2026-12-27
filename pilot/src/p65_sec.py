"""p65 · Acciones en circulación de todas las empresas que informan a la SEC (API frames), 2026."""
import json, os, time, urllib.request
from pathlib import Path
O = Path(__file__).resolve().parents[1] / "data/raw/p65"
O.mkdir(parents=True, exist_ok=True)
for tax, c, per in [("dei", "EntityCommonStockSharesOutstanding", p) for p in ("CY2026Q2I", "CY2026Q3I", "CY2026Q4I")] + [("us-gaap", "WeightedAverageNumberOfDilutedSharesOutstanding", p) for p in ("CY2026Q1", "CY2026Q2", "CY2026Q3")]:
    f = O / f"{c}_{per}.json"
    if f.exists():
        continue
    r = urllib.request.Request(f"https://data.sec.gov/api/xbrl/frames/{tax}/{c}/shares/{per}.json", headers={"User-Agent": os.environ["SEC_UA"]})
    try:
        f.write_bytes(urllib.request.urlopen(r, timeout=60).read())
        print(f.name, len(json.loads(f.read_text())["data"]))
    except Exception as e:
        print(c, per, type(e).__name__, getattr(e, "code", ""))
    time.sleep(.3)
