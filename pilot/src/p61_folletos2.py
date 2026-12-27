"""p61: folletos que faltaban (AQR, Franklin, JPM): imprime el tramo de estrategia."""
import json, re
from p60_nport import pide
from p60_folleto import limpia
from p61_baja import D, N
L = json.loads((D / "lista.json").read_text())
for s, fin in (("S000046740", "2100"), ("S000051512", "2100"), ("S000002614", "2100"), ("S000043328", "2100")):
    for l in sorted((l for l in L if l["serie"] == s and l["tipo"] == "497K"), key=lambda l: l["fecha"], reverse=True)[:8]:
        x = re.sub(r"\s+", " ", limpia(pide(l["url"].rsplit("/", 1)[0] + "/" + l["url"].split("/")[-1].replace("-index.htm", "") + ".txt").text))
        h = [m.start() for m in re.finditer(r"(?:principal investment strategies|main investment strategies|principal strategies)", x, flags=re.I)]
        q = [i for i in h if len(re.findall(r"valuation|value|momentum|sentiment|quality|quantitative|ranking|sector|research", x[i:i + 5000], flags=re.I)) > 5]
        if q:
            (D / "folleto" / f"{s}_497K_{l['fecha']}.txt").write_text(x)
            print("####", N[s], l["fecha"], l["url"])
            t = x[q[0]:q[0] + 9000]
            print(" ".join(f for f in re.split(r"(?<=[.•])\s", t) if re.search(r"valuation|value|momentum|sentiment|quality|quantitative|rank|sector|research|industr|leverage|signal|invest(or|ment) behav|turnover|target", f, flags=re.I))[:3600])
            break
    else:
        print("####", N[s], "sin tramo")
