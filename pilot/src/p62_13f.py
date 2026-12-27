"""p62: últimas 13F de gestoras cuantitativas (solo largos de EE. UU.): tamaño, número y permanencia. Descriptivo."""
import json
import re
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from p60_nport import O, pide
D = O.parents[1] / "p62"
G = {"Renaissance": 1037389, "Citadel": 1423053, "Millennium": 1273087, "Two Sigma Inv.": 1179392, "D. E. Shaw": 1009207, "AQR": 1167557, "Man Group": 1637460, "Balyasny": 1218710}


def uno(a):
    n, c = a
    j = pide(f"https://data.sec.gov/submissions/CIK{c:010d}.json").json()
    r = pd.DataFrame(j["filings"]["recent"])
    r = r[r.form == "13F-HR"].head(5)
    o = []
    for _, f in r.iterrows():
        b = f"https://www.sec.gov/Archives/edgar/data/{c}/{f.accessionNumber.replace('-', '')}"
        g = D / f"{c}_{f.reportDate}.parquet"
        if not g.exists():
            it = [x["name"] for x in pide(b + "/index.json").json()["directory"]["item"] if x["name"].lower().endswith(".xml") and "primary_doc" not in x["name"]]
            x = pide(f"{b}/{it[0]}").text
            x = re.sub(r"<(/?)\w+:", r"<\1", x)
            t = lambda k, y: (re.search(rf"<{k}>(.*?)</{k}>", y, flags=re.S) or [None, None])[1]
            pd.DataFrame([dict(emisor=t("nameOfIssuer", y), cusip=t("cusip", y), valor=float(t("value", y)), acciones=float(t("sshPrnamt", y)), opcion=t("putCall", y)) for y in re.findall(r"<infoTable>(.*?)</infoTable>", x, flags=re.S)]).to_parquet(g)
        o.append((f.reportDate, f.filingDate, pd.read_parquet(g)))
    return n, j["name"], o


if __name__ == "__main__":
  with ThreadPoolExecutor(3) as p:
      X = list(p.map(uno, G.items()))
  for n, nom, o in X:
      W = []
      for rd, fd, d in o:
          a = d[d.opcion.isna()]
          W.append(a.groupby("cusip").valor.sum().sort_values(ascending=False))
      rd, fd, d = o[0]
      w0, w1 = W[0] / W[0].sum(), W[1] / W[1].sum()
      mas = d[d.opcion.isna()].groupby("emisor").valor.sum().nlargest(4)
      print(f"{n} ({nom}) corte {rd} presentada {fd} | acciones {len(W[0])}, {W[0].sum() / 1e9:.0f} mil M$, opciones {d[d.opcion.notna()].valor.sum() / d.valor.sum():.0%} | 10 mayores {w0.head(10).sum():.0%} | cambio de peso trimestral {(w0.sub(w1, fill_value=0)).abs().sum() / 2:.0%} | {list(mas.index)}")
