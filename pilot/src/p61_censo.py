"""p61: censo de fondos de EE. UU. de acciones neutrales/largo-corto por nombre, con el registro anual de series de la SEC (incluye los cerrados)."""
import io
import os
import re
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import requests
from p60_nport import O, pide
D = O.parents[1] / "p61"
D.mkdir(exist_ok=True)
B = "https://www.sec.gov/files/investment/data/other/investment-company-series-class-information/investment"
UA = lambda: {"User-Agent": os.environ["SEC_UA"]}


def uno(y):
    for u in (f"{B}-company-series-class-{y}.csv", f"{B}_company_series_class_{y}.csv", f"{B}-company-series-class-{y}.xlsx", f"https://www.sec.gov/files/investment/data/other/investment-company-series-class-information/investment-company-series-class-{y}.csv", f"https://www.sec.gov/files/investment/data/other/investment-company-series-and-class-information/investment-company-series-class-{y}.csv", f"https://www.sec.gov/files/investment/data/other/investment-company-series-and-class-information/investment_company_series_class_{y}.csv"):
        r = requests.get(u, headers=UA(), timeout=60)
        if r.status_code == 200:
            d = pd.read_csv(io.BytesIO(r.content), dtype=str, encoding="latin1") if u.endswith("csv") else pd.read_excel(io.BytesIO(r.content), dtype=str)
            return y, d.assign(anio=y)
    return y, None


if __name__ == "__main__":
    with ThreadPoolExecutor(3) as p:
        X = dict(p.map(uno, range(2010, 2027)))
    print({y: None if d is None else d.shape for y, d in X.items()})
    if all(d is None for d in X.values()):
        t = pide("https://www.sec.gov/about/opendatasets").text
        print(re.findall(r'href="([^"]*series[^"]*)"', t)[:10])
        for u in ("https://www.sec.gov/data-research/sec-markets-data/investment-company-series-class-information", "https://www.sec.gov/open/datasets-investment_company"):
            r = requests.get(u, headers=UA(), timeout=60)
            print(u, r.status_code, re.findall(r'href="([^"]*(?:series|class)[^"]*\.(?:csv|xlsx?|xml))"', r.text)[:12])
    else:
        A = pd.concat([d for d in X.values() if d is not None])
        A.to_parquet(D / "registro.parquet")
        print(A.columns.tolist())
