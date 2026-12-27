"""p66: carteras N-PORT de los ETF de índices, 2019-09 a 2021-09 y la última, para ver de qué índice sale la lista de Darwinex."""
import json, re, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from p60_nport import O, pide
from p61_baja import entradas
D = O.parents[1] / "p66"; D.mkdir(exist_ok=True)
mf = json.loads(pide("https://www.sec.gov/files/company_tickers_mf.json").content)
s = {r[3]: r[1] for r in mf["data"]}
E = {t: s.get(t) for t in ("IWB", "IJH", "IJR", "IVV", "IWM", "VTI", "ESGU", "SPTM")}
print(E)
def lista(t):
    return [dict(e, etf=t) for e in entradas(E[t], "NPORT-P")] if E[t] else []
with ThreadPoolExecutor(4) as p:
    L = [e for r in p.map(lista, E) for e in r]
def quita(t):
    q = sorted((l for l in L if l["etf"] == t), key=lambda l: l["fecha"])
    return [l for l in q if "2019-11" <= l["fecha"] < "2021-12"] + q[-1:]
Q = [l for t in E for l in quita(t)]
def baja(l):
    acc = l["url"].split("/")[-1].replace("-index.htm", "")
    f = D / f"{l['etf']}_{l['fecha']}_{acc}.xml"
    if not f.exists():
        f.write_bytes(pide(l["url"].rsplit("/", 1)[0] + "/primary_doc.xml").content)
    c = re.search(rb"<repPdDate>(.*?)<", f.read_bytes())
    return f.name, c and c[1].decode(), f.stat().st_size
with ThreadPoolExecutor(4) as p:
    for r in p.map(baja, Q):
        print(*r)
