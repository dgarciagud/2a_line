"""p70 · listas antiguas de presentaciones de la SEC que faltan."""
import json, os, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
R = Path(__file__).resolve().parents[1]; E = R / "data/raw/edgar/submissions_extra"
def uno(n):
    for k in range(3):
        try:
            (E / n).write_bytes(urllib.request.urlopen(urllib.request.Request(f"https://data.sec.gov/submissions/{n}", headers={"User-Agent": os.environ["SEC_UA"]}), timeout=60).read()); time.sleep(.4)
            return "ok"
        except Exception as e:
            m = type(e).__name__; time.sleep(1 + k)
    return m
with ThreadPoolExecutor(3) as ex:
    r = list(ex.map(uno, json.loads((R / "data/raw/p70/extras.json").read_text())["ext"]))
print({k: r.count(k) for k in set(r)})
