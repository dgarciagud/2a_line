"""p30 · enlace ticker -> CIK para los miembros del S&P 500 de 2012-01 a 2018-03 (preregistro p30).

1) Prefijo del documento XBRL (instance) en los FSDS de la SEC, con 10-K/10-Q presentados en la ventana
   [entrada - 400 d, salida + 120 d]; si hay varios CIK, cada uno vale desde su primera presentación en la ventana.
2) Si no hay coincidencia: CIK de company_tickers / mapeos del piloto, aceptado solo si tiene 10-K/10-Q en la ventana.
Salida: results/p30_enlaces.csv (t, cik, desde, n_presentaciones, via, nombre, sic) y lista de CIK a descargar.
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES, RAW = ROOT / "results", ROOT / "data" / "raw"
sys.path.insert(0, str(ROOT / "src"))
import p29_wiki_cobertura as p29  # noqa: E402

MANUAL = {"FOXA": 1308161, "CCEP": 1491675, "AABA": 1011006, "WYND": 1361658, "BTUUQ": 1064728,
          "ANRZQ": 1301063, "ATGE": 730464, "CMCSK": 1166691,
          # tickers reutilizadas: el mapeo actual apuntaba a otra empresa (revisión de prefijos XBRL, p30)
          "CPWR": 859014, "DNB": 1115222, "BBT": 92230, "EP": 1066107, "GOOGL": 1288776}   # validados con el nombre en los FSDS
SUCESOR_MANUAL = {"GOOGL": (1652044, "2015-10-29")}   # Google Inc -> Alphabet
FORMS = {"10-K", "10-Q", "10-K/A", "10-Q/A", "10-KT"}


def main():
    S = pd.concat([pd.read_parquet(f) for f in sorted((RAW / "sec_fsds").glob("*_sub.parquet"))])
    S = S[S.form.isin(FORMS) & S.instance.notna()].copy()
    S["filed"] = pd.to_datetime(S.filed, format="%Y%m%d")
    S["cik"] = S.cik.astype(int)
    S["pref"] = S.instance.str.split("-").str[0].str.upper().map(p29.norm)
    M = p29.miembros()
    # mapeos actuales y del piloto
    ct = json.loads((RAW / "edgar" / "company_tickers.json").read_text())
    act = {p29.norm(v["ticker"]): int(v["cik_str"]) for v in ct.values()}
    for f, kt, kc in ((RES / "p17_mapeo_tickers.csv", "key", "cik"), (RES / "p4_enlaces_secid_cik.csv", "symbol", "cik")):
        d = pd.read_csv(f).dropna(subset=[kc])
        for t, c in zip(d[kt], d[kc]):
            act.setdefault(p29.norm(t), int(c))
    filas, sin = [], []
    for _, m in M.iterrows():
        a, b = pd.Timestamp(m.entrada) - pd.Timedelta(days=400), m.salida + pd.Timedelta(days=120)
        w = S[(S.filed >= a) & (S.filed <= b)]
        cand = w[w.pref == m.t].groupby("cik").agg(desde=("filed", "min"), hasta=("filed", "max"), n=("adsh", "size"),
                                                   nombre=("name", "last"), sic=("sic", "last"))
        prim, via = None, None
        c0 = MANUAL.get(m.t) or act.get(m.t)
        n0 = int((w.cik == c0).sum()) if c0 is not None else 0
        ptop = int(cand.n.idxmax()) if not cand.empty else None
        if c0 is not None and n0 >= 2 and (m.t in MANUAL or ptop is None or ptop == c0 or cand.n.max() <= n0):
            prim, via = c0, "manual_validado" if m.t in MANUAL else "mapeo_conocido_validado"
        elif ptop is not None:
            prim, via = ptop, "fsds_prefijo"
            if c0 is not None and n0 >= 2 and c0 not in cand.index:   # el CIK conocido solo puede entrar como sucesor
                wc = w[w.cik == c0]
                cand.loc[c0] = [wc.filed.min(), wc.filed.max(), n0, wc.name.iloc[-1], wc.sic.iloc[-1]]
        if prim is None:
            sin.append({"t": m.t, "entrada": m.entrada.date(), "salida": m.salida.date(), "candidato_actual": act.get(m.t)})
            continue
        wp = w[w.cik == prim]
        elegidos = [(prim, wp.filed.min(), len(wp), wp.name.iloc[-1], wp.sic.iloc[-1], via)]
        # sucesor: solo si el principal deja de presentar antes de la salida y el candidato empieza después
        if wp.filed.max() < m.salida - pd.Timedelta(days=120):
            suc = cand[(cand.index != prim) & (cand.desde >= wp.filed.max() - pd.Timedelta(days=200)) & (cand.n >= 2)]
            if not suc.empty:
                k = int(suc.n.idxmax())
                r = suc.loc[k]
                elegidos.append((k, r.desde, int(r.n), r.nombre, r.sic, "fsds_sucesor"))
        if m.t in SUCESOR_MANUAL:
            k, f = SUCESOR_MANUAL[m.t]
            wk = w[w.cik == k]
            elegidos.append((k, pd.Timestamp(f), len(wk), wk.name.iloc[-1], wk.sic.iloc[-1], "sucesor_manual"))
        for cik, desde, n, nombre, sic, v in elegidos:
            filas.append({"t": m.t, "cik": int(cik), "desde": desde.date(), "n_presentaciones": int(n), "via": v,
                          "nombre": nombre, "sic": sic, "entrada": m.entrada.date(), "salida": m.salida.date()})
    E = pd.DataFrame(filas)
    E.to_csv(RES / "p30_enlaces.csv", index=False)
    pd.DataFrame(sin).to_csv(RES / "p30_sin_enlace.csv", index=False)
    cf = RAW / "edgar" / "companyfacts"
    sb = RAW / "edgar" / "submissions"
    falta = sorted({c for c in E.cik if not (cf / f"CIK{c:010d}.json").exists() or not (sb / f"CIK{c:010d}.json").exists()})
    (RES / "p30_ciks_a_descargar.txt").write_text("\n".join(map(str, falta)))
    print("miembros", len(M), "enlazados", E.t.nunique(), "sin enlace", len(sin), "| por vía", E.groupby("via").t.nunique().to_dict())
    print("tickers con >1 CIK:", (E.groupby("t").cik.nunique() > 1).sum(), "| CIK a descargar:", len(falta))
    print(E[E.t.isin(E.groupby("t").filter(lambda x: x.cik.nunique() > 1).t)].to_string()[:3000])
    print(pd.DataFrame(sin).to_string()[:3000])


if __name__ == "__main__":
    main()
