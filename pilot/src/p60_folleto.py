"""p60: folleto (485BPOS, 497K), SAI e informes anuales de VMNFX. Identidad en SEC_UA (src/p60_lanza_folleto.sh)."""
import html
import json
import re
from concurrent.futures import ThreadPoolExecutor
from p60_nport import O, pide
F = O.parent / "folleto"
F.mkdir(exist_ok=True)


def limpia(t):
    t = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", t, flags=re.S | re.I)
    t = re.sub(r"</(p|div|tr|h\d|li)>|<br[^>]*>", "\n", t, flags=re.I)
    t = html.unescape(re.sub(r"<[^>]+>", " ", t))
    return re.sub(r"\n\s*\n+", "\n", re.sub(r"[ \t\xa0]+", " ", t))


def lista(tipo):
    x = pide(f"https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK=S000019457&type={tipo}&dateb=&owner=include&count=100&output=atom").text
    return [(tipo, re.search(r"<filing-type>(.*?)<", y)[1], re.search(r"<filing-date>(.*?)<", y)[1], re.search(r"<filing-href>(.*?)<", y)[1]) for y in re.findall(r"<entry>(.*?)</entry>", x, flags=re.S)]


def baja(l):
    tipo, t, f, u = l
    acc = u.split("/")[-1].replace("-index.htm", "")
    p = F / f"{t.replace('/', '')}_{f}_{acc}.txt"
    if not p.exists():
        p.write_text(limpia(pide(u.rsplit("/", 1)[0] + f"/{acc}.txt").text))
    return p.name, p.stat().st_size


if __name__ == "__main__":
    L = [x for t in ("485BPOS", "497K", "497", "N-CSR") for x in lista(t)]
    from collections import defaultdict
    d = defaultdict(list)
    for x in L:
        d[x[1]].append(x)
    for k, v in d.items():
        print(k, sorted(x[2] for x in v))
    sel = sorted(d["485BPOS"], key=lambda x: x[2])
    sel = sel[-2:] + sel[:1] + sorted(d["497K"], key=lambda x: x[2])[-1:] + [x for x in d["N-CSR"]]
    with ThreadPoolExecutor(3) as p:
        for r in p.map(baja, sel):
            print(r)
