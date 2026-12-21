"""p30 · descargas de la SEC (preregistro results/p30_preregistro.json).

  fsds   : Financial Statement Data Sets 2011q4-2018q1 -> solo sub.txt (cik, nombre, sic, formulario, fechas, instance)
  facts  : companyfacts y submissions de los CIK de results/p30_ciks_a_descargar.txt que falten

El User-Agent se lee de la variable SEC_UA, que fija src/p30_lanza_sec.sh sin mostrarla. < 10 peticiones/s.
"""
import io
import os
import sys
import time
import zipfile
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
FS = RAW / "sec_fsds"
CF = RAW / "edgar" / "companyfacts"
SUB = RAW / "edgar" / "submissions"


def sesion():
    ua = os.environ.get("SEC_UA", "")
    if "@" not in ua:
        sys.exit("falta SEC_UA")
    s = requests.Session()
    s.headers.update({"User-Agent": ua, "Accept-Encoding": "gzip, deflate"})
    return s


def get(s, url):
    for k in range(5):
        r = s.get(url, timeout=300)
        if r.status_code in (200, 404):
            return r
        time.sleep(2 ** k)
    r.raise_for_status()


def fsds():
    FS.mkdir(parents=True, exist_ok=True)
    s = sesion()
    qs = [f"{y}q{q}" for y in range(2011, 2019) for q in range(1, 5)]
    qs = [q for q in qs if "2011q4" <= q <= "2018q1"]
    for q in qs:
        out = FS / f"{q}_sub.parquet"
        if out.exists():
            continue
        r = get(s, f"https://www.sec.gov/files/dera/data/financial-statement-data-sets/{q}.zip")
        if r.status_code != 200:
            print(q, "no disponible", r.status_code, flush=True)
            continue
        with zipfile.ZipFile(io.BytesIO(r.content)) as z:
            with z.open("sub.txt") as f:
                d = pd.read_csv(f, sep="\t", dtype=str, encoding="latin-1",
                                usecols=["adsh", "cik", "name", "sic", "form", "period", "filed", "instance"])
        d.to_parquet(out, index=False)
        print(q, len(d), f"{len(r.content) / 1e6:.0f} MB", flush=True)
        time.sleep(.5)


def facts():
    CF.mkdir(parents=True, exist_ok=True)
    SUB.mkdir(parents=True, exist_ok=True)
    s = sesion()
    ciks = [int(x) for x in (ROOT / "results" / "p30_ciks_a_descargar.txt").read_text().split()]
    n = 0
    for c in ciks:
        for url, p in ((f"https://data.sec.gov/api/xbrl/companyfacts/CIK{c:010d}.json", CF / f"CIK{c:010d}.json"),
                       (f"https://data.sec.gov/submissions/CIK{c:010d}.json", SUB / f"CIK{c:010d}.json")):
            if p.exists():
                continue
            r = get(s, url)
            if r.status_code == 200:
                p.write_bytes(r.content)
                n += 1
            else:
                print("sin datos", c, url.split("/")[-2], r.status_code, flush=True)
            time.sleep(.15)
    print("descargados", n, flush=True)


if __name__ == "__main__":
    {"fsds": fsds, "facts": facts}[sys.argv[1]]()
