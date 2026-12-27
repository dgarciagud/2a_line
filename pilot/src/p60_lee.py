"""p60: convierte los N-PORT en una tabla de posiciones (peso firmado sobre patrimonio; derivados de acciones por su nocional, cestas abiertas si se publican)."""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import pandas as pd
from lxml import etree
R = Path(__file__).resolve().parents[1] / "data"
O = R / "raw/p60/nport"
D = R / "processed/p60"


def tx(e, p):
    x = e.find(p)
    return x.text if x is not None else None


def uno(f):
    r = etree.parse(str(f)).getroot()
    for e in r.iter():
        if isinstance(e.tag, str):
            e.tag = etree.QName(e).localname
    g = r.find(".//genInfo")
    fi = r.find(".//fundInfo")
    base = dict(fondo=f.name[:5], publicado=f.name[6:16], corte=tx(g, "repPdDate"), serie=tx(g, "seriesId"), nav=float(tx(fi, "netAssets")))
    ret = [dict(base, clase=m.get("classId"), **{f"r{i}": m.get(f"rtn{i}") for i in (1, 2, 3)}) for m in r.findall(".//monthlyTotReturn")]
    P = []
    for s in r.findall(".//invstOrSec"):
        i = s.find("identifiers")
        tk = i.find("ticker") if i is not None else None
        isin = i.find("isin") if i is not None else None
        d = dict(base, nombre=tx(s, "name"), cusip=tx(s, "cusip"), ticker=tk.get("value") if tk is not None else None, isin=isin.get("value") if isin is not None else None, lei=tx(s, "lei"),
                 pct=float(tx(s, "pctVal") or 0), valor=float(tx(s, "valUSD") or 0), saldo=float(tx(s, "balance") or 0), lado=tx(s, "payoffProfile"), activo=tx(s, "assetCat"), pais=tx(s, "invCountry"), cesta=False, deriv=s.find("derivativeInfo") is not None)
        if d["activo"] is None:
            c = s.find("assetConditional")
            d["activo"] = c.get("assetCat") if c is not None else None
        P.append(d)
        for w in s.findall(".//derivativeInfo//swapDeriv"):
            d["nocional"] = float(tx(w, "notionalAmt") or 0)
            o = w.find(".//descRefInstrmnt")
            if o is not None and len(o):
                d["ref"] = o[0].tag
                d["ref_nombre"] = tx(o, ".//issuerName") or tx(o, ".//indexName")
                k = o.find(".//identifiers/ticker")
                d["ref_ticker"] = k.get("value") if k is not None else None
                c = o.find(".//identifiers/cusip")
                d["ref_cusip"] = c.get("value") if c is not None else None
            for c in w.findall(".//indexBasketInfo//component"):
                ci = c.find(".//identifiers/cusip") if c.find("identifiers") is not None else None
                P.append(dict(base, nombre=tx(c, "othIndName") or tx(c, "name"), cusip=ci.get("value") if ci is not None else None, valor=float(tx(c, "valUSD") or tx(c, "value") or 0), saldo=float(tx(c, "notionalAmt") or 0), cesta=True, deriv=True, ref_nombre=d.get("ref_nombre")))
    return P, ret


if __name__ == "__main__":
    D.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor() as p:
        X = list(p.map(uno, sorted(O.glob("*.xml"))))
    A = pd.DataFrame([d for x in X for d in x[0]])
    A.to_parquet(D / "posiciones.parquet")
    pd.DataFrame([d for x in X for d in x[1]]).to_parquet(D / "rent.parquet")
    print(A.groupby("fondo").serie.unique().to_dict(), len(A))
    for t, a in A.groupby("fondo"):
        print("==", t)
        a = a.assign(largo=a.pct.clip(lower=0), corto=a.pct.clip(upper=0))
        print(a[~a.cesta].groupby("corte").agg(nav=("nav", "first"), n=("pct", "size"), largo=("largo", "sum"), corto=("corto", "sum"), publicado=("publicado", "first")).iloc[[0, 1, 8, 16, 24, -1]].to_string())
        print(a.groupby(["activo", "lado", "deriv", "cesta"], dropna=False).agg(n=("pct", "size"), pct=("pct", "sum")).to_string())
        print(a[a.deriv.astype(bool)].reindex(columns=["ref"])["ref"].value_counts().to_dict(), a.cesta.sum())
        print(a[["nombre", "ticker", "cusip", "isin", "pct", "lado", "pais"]].sample(4, random_state=1).to_string())
