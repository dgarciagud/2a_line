"""p74b: sector FF12 por empresa y mes en CPZ, 1965-2016, sin usar el futuro para decidir quién va con quién.
1) Grupos: mismo valor de IndMom el mismo mes = mismo SIC de 2 dígitos ese mes (dato de la época).
2) Número: los grupos se encadenan de un mes al siguiente por empresas comunes; cada cadena recibe el SIC de 2 dígitos más votado por el SIC de la SEC de sus empresas (solo sirve para ponerle nombre).
3) Sector: el de ese SIC de 2 dígitos; si abarca varios sectores (28, 35, 36, 37, 38...), decide entre ellos el comovimiento pasado (sectors.parquet), y si no, el más frecuente.
Salida: data/processed/p74/sectores.parquet (fid, date, sic2, sec). Valida: python p74_sectores.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import p8_sectors as p8
R = Path(__file__).resolve().parents[1]; O = R / "data/processed/p74"; O.mkdir(parents=True, exist_ok=True)

def cadenas(d):
    ant, sig, out = None, 0, []
    for m, g in d.groupby("yyyymm", sort=True):
        c = pd.Series(pd.factorize(g.IndMom)[0], g.permno.values); nom = {}
        if ant is not None:
            x = pd.concat([c, ant], axis=1, join="inner", keys=["c", "a"]).groupby(["c", "a"]).size().sort_values(ascending=False); us = set()
            tc, ta = c.value_counts(), ant.value_counts()
            for (i, a), k in x.items():
                if i not in nom and a not in us and k >= .5 * min(tc[i], ta[a]): nom[i] = a; us.add(a)
        for i in c.unique():
            if i not in nom: nom[i] = sig; sig += 1
        ant = c.map(nom); out.append(pd.DataFrame({"permno": ant.index, "yyyymm": m, "cad": ant.values}))
    return pd.concat(out, ignore_index=True)

def sic_sec():
    e = pd.read_csv(R / "data/processed/p70/enlace_cpz.csv"); e.columns = ["ticker", "fid"]; f = pd.read_parquet(R / "data/processed/p56/enlace.parquet")
    u = pd.read_csv(R / "results/p65_universo_darwinex.csv").dropna(subset=["sic"]).drop_duplicates("ticker").set_index("ticker").sic
    e["sic"] = e.ticker.map(u); e = e.dropna().merge(f[["fid", "permno"]].drop_duplicates("fid"), on="fid"); return e.drop_duplicates("permno").set_index("permno").sic.astype(int)

def construye(sic):
    d = cadenas(pd.read_parquet(R / "data/raw/osap_firma/indmom.parquet")); z = d.assign(s=d.permno.map(sic) // 100).dropna(subset=["s"]); v = z.groupby(["cad", "s"]).size().rename("k").reset_index().sort_values("k", ascending=False)
    top = v.drop_duplicates("cad").set_index("cad"); top["cuota"] = top.k / v.groupby("cad").k.sum(); d["sic2"] = d.cad.map(top.s); return d, top

def asigna(d, sic):
    per = {s: {p8.ff12(float(x)) for x in range(int(s) * 100, int(s) * 100 + 100)} for s in d.sic2.dropna().unique()}; k = pd.DataFrame({"s": sic // 100, "f": sic.map(lambda x: p8.ff12(float(x)))}).groupby("s").f.agg(lambda x: x.mode().iloc[0]).to_dict()
    f = pd.read_parquet(R / "data/processed/p56/enlace.parquet")[["fid", "permno"]].drop_duplicates("fid"); s = pd.read_parquet(R.parent / "data/processed/sectors.parquet", columns=["date", "fid", "sector12"]); s["yyyymm"] = s.date.dt.year * 100 + s.date.dt.month
    d = d.merge(f, on="permno").merge(s[["fid", "yyyymm", "sector12"]], on=["fid", "yyyymm"], how="left"); a = d.sic2.map(k).fillna(d.sector12)
    ok = np.array([isinstance(i, str) and i in per.get(c, ()) for i, c in zip(d.sector12, d.sic2)]); una = d.sic2.map(lambda c: len(per.get(c, ())) == 1); d["sec"] = np.where(ok & ~una, d.sector12, a); d["date"] = pd.to_datetime(d.yyyymm.astype(str), format="%Y%m") + pd.offsets.MonthEnd(0); return d

if __name__ == "__main__":
    s = sic_sec(); d, top = construye(s); x = asigna(d, s); x[["fid", "date", "sic2", "sec"]].to_parquet(O / "sectores.parquet"); print("empresas con SIC", len(s), "cadenas", d.cad.nunique(), "con nombre: % de filas", round(d.sic2.notna().mean(), 3), "cuota media del voto", round(top.cuota.mean(), 2))
    print(top.assign(filas=d.cad.value_counts()).sort_values("filas", ascending=False).head(12).round(2).to_string())
    # validación con empresas que no votan
    g = np.random.default_rng(0); r = pd.Series(g.permutation(len(s)) < len(s) // 2, s.index); d2, _ = construye(s[r]); y = asigna(d2, s[r]); y = y[y.permno.isin(s.index[~r])]; v = y.permno.map(s)
    for a, b in ((197101, 199912), (200001, 201612)): t = y.yyyymm.between(a, b); print(a, b, "SIC2 coincide con SEC de hoy", round((y.sic2 == v // 100)[t].mean(), 3), "| sector", round((y.sec == v.map(lambda q: p8.ff12(float(q))))[t].mean(), 3), "| solo comovimiento", round((y.sector12 == v.map(lambda q: p8.ff12(float(q))))[t].mean(), 3))
