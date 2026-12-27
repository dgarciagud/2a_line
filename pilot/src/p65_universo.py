"""p65 · Descripción del universo de Darwinex a 24-12-2026 frente a todo el mercado de EE. UU. Sin rentabilidades.
Salida: results/p65_universo_darwinex.csv (una fila por acción de la lista)."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
R = Path(__file__).resolve().parents[1]
US = set("AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY DC PR".split())
tk = pd.DataFrame(json.loads((R / "data/raw/edgar/company_tickers.json").read_text()).values())
P = pd.read_parquet(R / "data/processed/p61/raw.parquet")
px = P.ffill(limit=5).iloc[-1].dropna()

acc = {}
for c, pers in (("WeightedAverageNumberOfDilutedSharesOutstanding", ("CY2026Q1", "CY2026Q2", "CY2026Q3")), ("EntityCommonStockSharesOutstanding", ("CY2026Q2I", "CY2026Q3I", "CY2026Q4I"))):
    for p in pers:                                                        # lo último manda; si no hay portada (varias clases), media diluida
        for x in json.loads((R / f"data/raw/p65/{c}_{p}.json").read_text())["data"]:
            acc.setdefault(c, {})[x["cik"]] = x["val"]
a, b = (pd.Series(acc[k]) for k in ("WeightedAverageNumberOfDilutedSharesOutstanding", "EntityCommonStockSharesOutstanding"))
sh = pd.concat([a, b], axis=1, keys=["dil", "port"])
sh.loc[sh.dil < 1e6, "dil"] = np.where(sh.port[sh.dil < 1e6] > 5e6, sh.dil[sh.dil < 1e6] * 1e3, sh.dil[sh.dil < 1e6])   # informada en miles
sh.loc[sh.dil < 1e5, "dil"] *= 1e3
razon = sh.port / sh.dil
sh["acc"] = np.where(razon.between(.5, 2) | sh.dil.isna(), sh.port, sh.dil)   # portada incoherente con la media diluida: errores de unidad o una sola clase
sh["acc"] = sh.acc.fillna(sh.dil)

L = pd.DataFrame(json.loads((R / "data/raw/darwinex/spreads_2026-12-24.json").read_text())["stocks"])
L["ticker"] = L.asset.map(lambda z: {"BRKb": "BRK-B"}.get(z, z.replace(".", "-")))
m = tk.drop_duplicates("ticker").set_index("ticker").cik_str
L["cik"] = L.ticker.map(m)
print("sin CIK:", L[L.cik.isna()].ticker.tolist(), "| dos clases de la misma empresa:", L[L.cik.duplicated(keep=False) & L.cik.notna()].ticker.tolist())

M = tk[tk.ticker.isin(px.index)].copy()                                   # mercado: empresas con acciones en circulación y precio
M["cap"] = M.ticker.map(px) * M.cik_str.map(sh.acc) / 1e9
M = M[M.cap.notna()].drop_duplicates("cik_str").sort_values("cap", ascending=False).reset_index(drop=True)
M["puesto"] = M.index + 1
t60 = pd.read_parquet(R / "data/processed/p60/temas.parquet", columns=["ticker", "date", "cik", "sector"])
ult = t60[t60.date == t60.date.max()]
M["en_darwinex"], M["en_panel"] = M.cik_str.isin(L.cik), M.cik_str.isin(ult.cik.astype(float)) | M.ticker.isin(ult.ticker)
sin = tk.drop_duplicates("cik_str").head(1500)
sin = sin[~sin.cik_str.isin(M.cik_str)]
print("mercado con tamaño:", len(M), "| entre las 1.500 primeras de la SEC sin precio o acciones:", len(sin), sin.ticker.head(25).tolist())
band = pd.cut(M.puesto, [0, 250, 500, 750, 1000, 1250, 1500, 5000])
print(M.groupby(band, observed=True).agg(empresas=("cap", "size"), cap_min=("cap", "min"), en_darwinex=("en_darwinex", "mean"), en_panel=("en_panel", "mean"), fuera_panel_en_dz=("en_darwinex", lambda s: (s & ~M.loc[s.index, "en_panel"]).sum())).round(2).to_string())

sub = {}
for c in L.cik.dropna().astype(int):
    f = R / f"data/raw/edgar/submissions/CIK{c:010d}.json"
    if f.exists():
        j = json.loads(f.read_text())
        sub[c] = (j.get("sic"), j.get("sicDescription"), j.get("stateOfIncorporation"))
u = pd.read_csv(R / "results/p21_darwinex_universo.csv").set_index("asset")
L["volumen_diario_M$"] = L.asset.map(u.adv_musd).round(1)
L["precio"] = L.ticker.map(px).fillna(L.asset.map(u.price)).round(2)
L["capitalizacion_mM$"] = (L.precio * L.cik.map(sh.acc) / 1e9).round(2)
L["puesto_tamano"] = L.cik.map(M.set_index("cik_str").puesto)
L["en_panel_p32"] = L.cik.isin(ult.cik.astype(float)) | L.ticker.isin(ult.ticker)
L["sic"], L["actividad"], L["estado"] = (L.cik.map(lambda c, k=k: sub.get(c, (None,) * 3)[k]) for k in range(3))
L["ficha_SEC"], L["fundamentales_SEC"] = L.cik.isin(sub), L.cik.map(lambda c: pd.notna(c) and (R / f"data/raw/edgar/companyfacts/CIK{int(c):010d}.json").exists())
L["antes_S&P500"] = L.asset.map(u.grupo).eq("S&P 500 antes")
L = L.rename(columns={"description": "nombre", "market": "bolsa", "margin": "margen_CFD_%", "sellShortAvailable": "corto_permitido"})
L[["asset", "ticker", "nombre", "bolsa", "cik", "en_panel_p32", "antes_S&P500", "capitalizacion_mM$", "puesto_tamano", "volumen_diario_M$", "precio", "sic", "actividad", "estado", "corto_permitido", "margen_CFD_%", "ficha_SEC", "fundamentales_SEC"]].sort_values(["en_panel_p32", "capitalizacion_mM$"], ascending=False).to_csv(R / "results/p65_universo_darwinex.csv", index=False)
ini = P.apply(pd.Series.first_valid_index)
L["primer_precio"] = L.ticker.map(ini)
print("primer precio desde 2019-07:", L[L.primer_precio > "2019-06-28"].sort_values("primer_precio")[["ticker", "primer_precio"]].astype(str).agg(" ".join, axis=1).tolist())
sal = M[(M.puesto <= 500)].assign(ini=lambda d: d.ticker.map(ini)).query("ini > '2019-06-28'")
print("500 mayores con primer precio desde 2019-07:", len(sal), "en Darwinex", sal.en_darwinex.sum(), sal[sal.en_darwinex].ticker.tolist())
print("500 mayores que ya cotizaban antes:", (M.puesto <= 500).sum() - len(sal), "en Darwinex", round(M[(M.puesto <= 500) & ~M.ticker.isin(sal.ticker)].en_darwinex.mean(), 2))
A = L[~L.en_panel_p32]
print("lista", len(L), "en panel", L.en_panel_p32.sum(), "adicionales", len(A), "| sin tamaño", A["capitalizacion_mM$"].isna().sum(), A[A["capitalizacion_mM$"].isna()].ticker.tolist())
print("en S&P 500 actual pero no enlazadas al panel:", A[A.asset.map(u.grupo).eq("S&P 500 actual")].ticker.tolist())
print(A[["capitalizacion_mM$", "puesto_tamano", "volumen_diario_M$", "precio"]].describe(percentiles=[.05, .1, .25, .5, .75, .9]).round(1).to_string())
print("ficha SEC", A.ficha_SEC.sum(), "fundamentales", A.fundamentales_SEC.sum(), "| sin corto", L[~L.corto_permitido].ticker.tolist())
for y in ("2019-06-28", "2021-12-31", "2023-12-29"):
    print("con precio ya en", y, A.ticker.isin(P.columns[P.loc[:y].iloc[-1].notna()]).sum())
print("panel fuera de Darwinex:", (~ult.cik.astype(float).isin(L.cik)).sum(), M[~M.en_darwinex & (M.puesto <= 500)].sort_values("puesto").ticker.tolist())
print("menor tamaño:", A.nsmallest(15, "capitalizacion_mM$")[["ticker", "capitalizacion_mM$", "volumen_diario_M$"]].values.tolist())
print("mayor tamaño:", A.nlargest(25, "capitalizacion_mM$")[["ticker", "capitalizacion_mM$"]].values.tolist())
