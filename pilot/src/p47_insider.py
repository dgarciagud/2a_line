"""Descarga los conjuntos trimestrales Form 3/4/5 de la SEC y guarda solo compras (P) y ventas (S) en mercado abierto. Identidad por SEC_UA (src/p47_lanza_sec.sh)."""
import io
import os
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

OUT = Path(__file__).resolve().parents[1] / "data" / "processed" / "p47"
URL = "https://www.sec.gov/files/structureddata/data/insider-transactions-data-sets/{}_form345.zip"


def uno(q):
    f = OUT / f"{q}.parquet"
    if f.exists():
        return q, "ya"
    for k in range(3):
        r = requests.get(URL.format(q), headers={"User-Agent": os.environ["SEC_UA"]}, timeout=60)
        if r.status_code == 200:
            break
        time.sleep(2 + k * 3)
    else:
        return q, r.status_code
    z = zipfile.ZipFile(io.BytesIO(r.content))
    rd = lambda n, c: pd.read_csv(z.open(n), sep="\t", usecols=c, dtype=str, on_bad_lines="skip")  # noqa: E731
    s = rd("SUBMISSION.tsv", ["ACCESSION_NUMBER", "FILING_DATE", "ISSUERCIK", "DOCUMENT_TYPE"])
    t = rd("NONDERIV_TRANS.tsv", ["ACCESSION_NUMBER", "TRANS_DATE", "TRANS_CODE", "TRANS_SHARES", "TRANS_PRICEPERSHARE"])
    o = rd("REPORTINGOWNER.tsv", ["ACCESSION_NUMBER", "RPTOWNERCIK", "RPTOWNER_RELATIONSHIP"]).drop_duplicates("ACCESSION_NUMBER")
    t = t[t.TRANS_CODE.isin(["P", "S"])].merge(s, on="ACCESSION_NUMBER").merge(o, on="ACCESSION_NUMBER", how="left")
    t.to_parquet(f)
    return q, len(t)


if __name__ == "__main__":
    qs = [f"{y}q{k}" for y in range(2008, 2027) for k in (1, 2, 3, 4) if (y, k) <= (2026, 3)]
    with ThreadPoolExecutor(5) as ex:
        for q, n in ex.map(uno, qs[: int(sys.argv[1])] if len(sys.argv) > 1 else qs):
            print(q, n, flush=True)
