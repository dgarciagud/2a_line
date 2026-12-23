"""p40 · ficheros antiguos de submissions de EDGAR (CIK...-submissions-NNN.json) que cubren 2011 o después.
Sirven para las fechas de anuncio de resultados (8-K, apartado 2.02) de AnnouncementReturn.
El User-Agent se lee de SEC_UA, que fija src/p40_lanza_sec.sh sin mostrarla. < 10 peticiones/s.
"""
import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p30_sec as ps  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SUB = ROOT / "data" / "raw" / "edgar" / "submissions"
EXTRA = ROOT / "data" / "raw" / "edgar" / "submissions_extra"


def ciks():
    c = set()
    for f in ("panel_tramo1_WIKI", "panel_tramo2_AlgoSeek"):
        c |= set(pd.read_parquet(ROOT / "data" / "processed" / "p33" / f"{f}.parquet", columns=["cik"]).cik.dropna().astype(int))
    c |= set(pd.read_parquet(ROOT / "data" / "processed" / "p36" / "panel_201812_202610.parquet", columns=["cik"]).cik.dropna().astype(int))
    return sorted(c)


def main():
    EXTRA.mkdir(parents=True, exist_ok=True)
    s = ps.sesion()
    n = ok = 0
    for c in ciks():
        d = json.loads((SUB / f"CIK{c:010d}.json").read_text())
        for f in d["filings"].get("files", []):
            if f["filingTo"] < "2011-01-01":
                continue
            out = EXTRA / f["name"]
            n += 1
            if out.exists():
                ok += 1
                continue
            r = ps.get(s, f"https://data.sec.gov/submissions/{f['name']}")
            if r.status_code == 200:
                out.write_bytes(r.content)
                ok += 1
            time.sleep(0.12)
    print("ficheros necesarios", n, "disponibles", ok)


if __name__ == "__main__":
    main()
