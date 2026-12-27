"""p61: descarga N-PORT, folletos resumidos e informes anuales del censo. uso: lista | nport [i n] | texto"""
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from p60_nport import O, pide
from p60_folleto import limpia
D = O.parents[1] / "p61"
A = {"S000005980": "AmCentury EMN", "S000034235": "AmCentury MN Value", "S000040235": "LMCG Global MN", "S000022612": "Zacks MN", "S000052206": "Castlemaine MN", "S000061741": "AXS/Cognios MN (1)", "S000070753": "AXS/Cognios MN (2)", "S000039135": "Cognios MN", "S000058323": "Core MN", "S000063705": "FS MN", "S000040904": "Nuveen EMN", "S000052122": "Convergence MN", "S000033008": "AGF Valor (CHEP)", "S000033010": "AGF Tamaño (SIZ)", "S000033007": "AGF Momentum (MOM)", "S000033013": "AGF Beta baja (BTAL)", "S000043329": "Invesco Global MN", "S000043328": "Invesco All Cap MN", "S000058312": "Putnam PanAgora MN", "S000051512": "Franklin/QS Global MN", "S000071447": "Decathlon MN", "S000086473": "Simplify Wolfe 1", "S000086472": "Simplify Wolfe 2", "S000079419": "Timothy MN", "S000074384": "Steward EMN", "S000080583": "Simplify EQLS", "S000084938": "Fidelity EMN", "S000019457": "Vanguard MN", "S000039460": "BlackRock Global EMN", "S000046740": "AQR EMN", "S000072284": "Federated MDT MN", "S000002614": "JPM Research MN", "S000003650": "JPM Multi-Cap MN", "S000033851": "RG Tactical MN"}
Bq = {"S000041116": "AQR Long-Short", "S000013337": "Glenmede Quant LS", "S000045503": "PGIM QMA LS", "S000080441": "BlackRock US Insights LS", "S000027238": "Convergence LS", "S000074838": "Convergence LS ETF", "S000003686": "Guggenheim LS", "S000053339": "361/Analytic LS", "S000021730": "AmCentury Disciplined LS", "S000058178": "Counterpoint LS", "S000023556": "Hancock Quant LS", "S000043331": "Invesco LS", "S000030517": "ProShares RAFI LS"}
N = {**A, **Bq}


def entradas(s, tipo):
    x = pide(f"https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK={s}&type={tipo}&dateb=&owner=include&count=100&output=atom").text
    return [dict(serie=s, tipo=re.search(r"<filing-type>(.*?)<", y)[1], fecha=re.search(r"<filing-date>(.*?)<", y)[1], url=re.search(r"<filing-href>(.*?)<", y)[1]) for y in re.findall(r"<entry>(.*?)</entry>", x, flags=re.S)]


def lista():
    with ThreadPoolExecutor(4) as p:
        L = [e for r in p.map(lambda a: entradas(*a), [(s, t) for s in N for t in ("NPORT-P", "497K", "485BPOS", "N-CSR")]) for e in r]
    (D / "lista.json").write_text(json.dumps(L))
    for s, n in N.items():
        q = sorted(l["fecha"] for l in L if l["serie"] == s and l["tipo"].startswith("NPORT-P"))
        print(s, n, len(q), q[:1], q[-1:], {t: sum(l["serie"] == s and l["tipo"].startswith(t) for l in L) for t in ("497K", "485BPOS", "N-CSR")})


def nport(i=0, n=1):
    L = [l for l in json.loads((D / "lista.json").read_text()) if l["tipo"].startswith("NPORT-P")]
    (D / "nport").mkdir(exist_ok=True)
    def uno(l):
        acc = l["url"].split("/")[-1].replace("-index.htm", "")
        f = D / "nport" / f"{l['serie']}_{l['fecha']}_{acc}.xml"
        if not f.exists():
            f.write_bytes(pide(l["url"].rsplit("/", 1)[0] + "/primary_doc.xml").content)
    with ThreadPoolExecutor(4) as p:
        list(p.map(uno, L))
    print(len(L), sum(f.stat().st_size for f in (D / "nport").iterdir()) // 10 ** 6, "MB")


def folletos():
    """Último folleto resumido (o completo) de cada fondo; guarda solo la parte de estrategia."""
    L = json.loads((D / "lista.json").read_text())
    (D / "folleto").mkdir(exist_ok=True)
    def uno(s):
        for t in ("497K", "485BPOS"):
            q = sorted((l for l in L if l["serie"] == s and l["tipo"] == t), key=lambda l: l["fecha"], reverse=True)
            for l in q[:3]:
                acc = l["url"].split("/")[-1].replace("-index.htm", "")
                x = limpia(pide(l["url"].rsplit("/", 1)[0] + f"/{acc}.txt").text)
                (D / "folleto" / f"{s}_{t}_{l['fecha']}.txt").write_text(x[:6_000_000])
                if re.search("principal (?:investment )?strateg", x, flags=re.I):
                    return s, t, l["fecha"], len(x)
        return s, None
    with ThreadPoolExecutor(4) as p:
        for r in p.map(uno, N):
            print(r)


if __name__ == "__main__":
    globals()[sys.argv[1]]()
