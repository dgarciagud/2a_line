"""p60: descarga las posiciones trimestrales públicas (N-PORT) de fondos neutrales. La identidad llega en SEC_UA, fijada por src/p60_lanza_sec.sh. < 10 peticiones/s.
uso: series | lista | baja"""
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests
O = Path(__file__).resolve().parents[1] / "data/raw/p60/nport"
O.mkdir(parents=True, exist_ok=True)
T = ("VMNFX", "QMNIX", "BDMIX")


def pide(u):
    for k in range(5):
        r = requests.get(u, headers={"User-Agent": os.environ["SEC_UA"]}, timeout=90)
        time.sleep(.5)
        if r.status_code == 200:
            return r
        time.sleep(3 * (k + 1))
    raise RuntimeError(f"{r.status_code} en {u}")


def series():
    j = pide("https://www.sec.gov/files/company_tickers_mf.json").json()
    d = {x[3]: dict(cik=x[0], serie=x[1], clase=x[2]) for x in j["data"] if x[3] in T}
    (O / "series.json").write_text(json.dumps(d, indent=1))
    print(d)


def lista():
    S = json.loads((O / "series.json").read_text())
    L = []
    for t, s in S.items():
        for tipo in ("NPORT-P", "N-CSR", "N-Q", "N-CSRS"):
            ini = 0
            while True:
                x = pide(f"https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK={s['serie']}&type={tipo}&dateb=&owner=include&count=100&start={ini}&output=atom").text
                e = re.findall(r"<entry>(.*?)</entry>", x, flags=re.S)
                for y in e:
                    L.append(dict(fondo=t, tipo=re.search(r"<filing-type>(.*?)<", y)[1], fecha=re.search(r"<filing-date>(.*?)<", y)[1], url=re.search(r"<filing-href>(.*?)<", y)[1]))
                if len(e) < 100:
                    break
                ini += 100
    (O / "lista.json").write_text(json.dumps(L, indent=0))
    from collections import Counter
    print(Counter((l["fondo"], l["tipo"]) for l in L))
    for t in T:
        print(t, sorted(l["fecha"] for l in L if l["fondo"] == t and l["tipo"].startswith("NPORT")))


def baja():
    L = [l for l in json.loads((O / "lista.json").read_text()) if l["tipo"].startswith("NPORT-P")]
    def uno(l):
        acc = l["url"].split("/")[-1].replace("-index.htm", "")
        f = O / f"{l['fondo']}_{l['fecha']}_{acc}.xml"
        if not f.exists():
            f.write_bytes(pide(l["url"].rsplit("/", 1)[0] + "/primary_doc.xml").content)
        return f.name, f.stat().st_size
    with ThreadPoolExecutor(3) as p:
        r = list(p.map(uno, L))
    print(len(r), "ficheros", sum(x[1] for x in r) // 10 ** 6, "MB", min(r, key=lambda x: x[1]))


if __name__ == "__main__":
    globals()[sys.argv[1]]()
