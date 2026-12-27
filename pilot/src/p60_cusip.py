"""p60: tabla CUSIP -> ticker en cada trimestre con los ficheros oficiales de fallos de entrega de la SEC (cnsfails)."""
import io
import json
import zipfile
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from p60_nport import O, pide
D = O.parents[2] / "processed/p60"


def uno(ym):
    F = []
    for q in "ab":
        for base in ("https://www.sec.gov/files/data/fails-deliver-data", "https://www.sec.gov/files/data/other/fails-deliver-data", "https://www.sec.gov/files/node/add/data_distribution"):
            try:
                import requests, os
                r = requests.get(f"{base}/cnsfails{ym}{q}.zip", headers={"User-Agent": os.environ["SEC_UA"]}, timeout=60)
            except Exception:
                continue
            if r.status_code == 200:
                z = zipfile.ZipFile(io.BytesIO(r.content))
                t = z.read(z.namelist()[0]).decode("latin1")
                d = pd.DataFrame([l.split("|")[1:3] for l in t.splitlines()[1:] if l.count("|") >= 4], columns=["cusip", "ticker"]).drop_duplicates()
                F.append(d.assign(ym=ym))
                break
    return pd.concat(F) if F else pd.DataFrame(columns=["cusip", "ticker", "ym"])


if __name__ == "__main__":
    P = pd.read_parquet(D / "posiciones.parquet", columns=["corte"])
    M = sorted({c[:4] + c[5:7] for c in P.corte})
    with ThreadPoolExecutor(3) as p:
        X = pd.concat(p.map(uno, M))
    X.to_parquet(D / "cusip.parquet")
    print(X.groupby("ym").size().to_dict())
