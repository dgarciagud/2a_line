"""p61: comentario del gestor en los últimos informes anuales de los fondos clave."""
import json
import re
from concurrent.futures import ThreadPoolExecutor
from p60_nport import pide
from p60_folleto import limpia
from p61_baja import D, N
L = json.loads((D / "lista.json").read_text())
(D / "ncsr").mkdir(exist_ok=True)
K = {"S000072284": "Market Neutral", "S000039460": "Global Equity Market Neutral", "S000046740": "Equity Market Neutral", "S000051512": "Global Market Neutral", "S000040904": "Equity Market Neutral", "S000070753": "Market Neutral"}


def uno(a):
    s, l = a
    acc = l["url"].split("/")[-1].replace("-index.htm", "")
    f = D / "ncsr" / f"{s}_{l['fecha']}.txt"
    if not f.exists():
        f.write_text(limpia(pide(l["url"].rsplit("/", 1)[0] + f"/{acc}.txt").text))
    return s, l["fecha"], f.stat().st_size


J = []
for s in K:
    q = sorted((l for l in L if l["serie"] == s and l["tipo"] == "N-CSR"), key=lambda l: l["fecha"])
    J += [(s, l) for l in q[-3:]]
with ThreadPoolExecutor(4) as p:
    for r in p.map(uno, J):
        print(N[r[0]], *r[1:])
