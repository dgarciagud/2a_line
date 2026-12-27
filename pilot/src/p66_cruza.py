"""p66: cruce de la lista de Darwinex con las carteras de los ETF de índices."""
import re, json
from pathlib import Path
import pandas as pd
R = Path(__file__).resolve().parents[1]; D = R / "data/raw/p66"
u = pd.read_csv(R / "results/p65_universo_darwinex.csv")
T = {t.replace("-", "").replace(".", "") for t in u.ticker}
c = pd.read_parquet(R / "data/processed/p60/cusip.parquet").dropna()
c["ticker"] = c.ticker.str.replace(r"[^A-Z]", "", regex=True)
act = pd.read_parquet(R / "data/processed/p61/raw.parquet").ffill(limit=5).iloc[-1].dropna().index.str.replace("-", "")
mapa = c.sort_values("ym").groupby("cusip").ticker.agg(lambda s: list(dict.fromkeys(s))).to_dict()
F = []
for f in sorted(D.glob("*.xml")):
    x = f.read_text(errors="replace"); fecha = re.search(r"<repPdDate>(.*?)<", x)[1]
    for y in re.findall(r"<invstOrSec>(.*?)</invstOrSec>", x, flags=re.S):
        if re.search(r"<assetCat>EC<", y):
            g = lambda k: (re.search(rf"<{k}>(.*?)<", y) or [0, None])[1]
            i = re.search(r'<isin value="(.*?)"', y); s_ = re.search(r"<issuerCat>(.*?)<", y)
            F.append((f.name.split("_")[0], fecha, g("name"), g("cusip"), float(g("valUSD")), float(g("balance")), i and i[1]))
F = pd.DataFrame(F, columns=["etf", "fecha", "nombre", "cusip", "valor", "saldo", "isin"])
F["tks"] = F.cusip.map(mapa)
F["tk"] = F.tks.map(lambda l: l[-1] if isinstance(l, list) else None)
F["dz"] = F.tks.map(lambda l: next((t for t in l if t in T), None) if isinstance(l, list) else None)
isa = F[F.tk.notna() & F["isin"].notna()].drop_duplicates("isin").set_index("isin")
for k in ("tk", "dz"):                                                    # sede extranjera: iShares deja el CUSIP vacío; se enlaza por ISIN con los demás fondos
    F[k] = F[k].where(F.tk.notna() | F["isin"].isna(), F["isin"].map(isa[k]))
F["precio"] = F.valor / F.saldo
F.to_parquet(R / "data/processed/p66_indices.parquet")
if __name__ == "__main__":
    print("sin enlace", round(F.tk.isna().mean(), 3))
    r = []
    for (e, d), g in F.groupby(["etf", "fecha"]):
        r.append((e, d, len(g), g.dz.nunique(), round(g.dz.nunique() / len(T), 3), round(g.dz.notna().mean(), 3)))
    print(pd.DataFrame(r, columns=["etf", "fecha", "n", "en_dz", "parte_de_dz", "parte_del_indice"]).to_string())
    G = {(e, d): set(g.dz.dropna()) for (e, d), g in F.groupby(["etf", "fecha"])}
    for d in sorted({d for e, d in G if e == "IVV"}):
        s5, s4, s6, r1 = (G.get((e, d), set()) for e in ("IVV", "IJH", "IJR", "IWB"))
        print(d, "500", len(s5), "400", len(s4), "600", len(s6), "R1000", len(r1), "500∪R1000", len(s5 | r1), "1500", len(s5 | s4 | s6), "fuera de todo", sorted(T - s5 - s4 - s6 - r1)[:60])
