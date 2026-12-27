"""p60: precio diario oficial (fichero de fallos de entrega de la SEC, campo PRICE) de los CUSIP de los fondos, para los valores que Yahoo ya no tiene."""
import io
import os
import zipfile
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import requests
from p60_nport import O
D = O.parents[2] / "processed/p60"
E = pd.read_parquet(D.parent / "p61/enlazadas_ok.parquet")
CU = set(E[~E.ok].cusip.dropna()) - {"N/A", "000000000"}


def uno(x):
    for base in ("data/fails-deliver-data", "node/add/data_distribution", "data/other/fails-deliver-data", "data/frequently-requested-foia-document-fails-deliver-data"):
        for k in range(3):
            r = requests.get(f"https://www.sec.gov/files/{base}/cnsfails{x}.zip", headers={"User-Agent": os.environ["SEC_UA"]}, timeout=60)
            if r.status_code in (200, 404):
                break
        if r.status_code == 200:
            z = zipfile.ZipFile(io.BytesIO(r.content))
            F = [l.split("|") for l in z.read(z.namelist()[0]).decode("latin1").splitlines()[1:]]
            F = [(f[0], f[1], f[-1]) for f in F if len(f) >= 6 and f[1] in CU]
            return pd.DataFrame(F, columns=["fecha", "cusip", "precio"])
    print("falta", x)
    return pd.DataFrame(columns=["fecha", "cusip", "precio"])


if __name__ == "__main__":
    M = [f"{m.year}{m.month:02d}{q}" for m in pd.period_range("2019-09", "2026-11", freq="M") for q in "ab"]
    with ThreadPoolExecutor(4) as p:
        X = pd.concat(p.map(uno, M))
    X["precio"] = pd.to_numeric(X.precio, errors="coerce")
    X["fecha"] = pd.to_datetime(X.fecha)
    X.dropna().to_parquet(D.parent / "p61/ftd.parquet")
    print(len(X), X.cusip.nunique(), "de", len(CU))
