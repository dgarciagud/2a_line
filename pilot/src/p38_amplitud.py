"""Piloto · paso 38: ¿ayuda la amplitud? Multitema de OSAP (grandes empresas, 2000-2025) según cuántas señales entran.

Conjuntos: A = las 29 señales de OSAP que ya construimos (módulo fv de la réplica de Muse1); B = las que podríamos
construir con EDGAR y precios; C = los 212 predictores. Curva: subconjuntos aleatorios de B de N señales.
Misma construcción que S0 de p37 (familias = temas JKP asignados con datos hasta 1989, igual peso dentro y entre
familias, cada señal elegible desde el año siguiente a su publicación y con 60 meses de historia).
Etapas: preparar (conjuntos y recuentos, sin rentabilidades fuera de muestra) | backtest.
Preregistro: results/p38_preregistro.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
sys.path.insert(0, str(ROOT / "src"))
import p24_supervivencia as p24  # noqa: E402
import p37_osap_seleccion as p37  # noqa: E402

p28 = p37.p28
NO_CONSTRUIBLES = {   # dentro de Accounting/Price/Trading, piden datos que no tenemos o más historia de la disponible
    "PredictedFE": "analistas (IBES)", "OrderBacklog": "cartera de pedidos, casi sin XBRL", "OrderBacklogChg": "ídem",
    "FR": "detalle de pensiones", "realestate": "partida de Compustat sin equivalente XBRL estable",
    "AdExp": "gasto en publicidad, cobertura XBRL escasa", "GrAdExp": "ídem", "BrandInvest": "ídem y historia larga",
    "OrgCap": "historia larga de SG&A", "RDAbility": "historia larga de I+D",
    "ProbInformedTrading": "datos intradía", "ShortInterest": "posiciones cortas (Compustat)",
    "retConglomerate": "segmentos de negocio", "Mom6mJunk": "calificaciones crediticias",
    "MomSeason11YrPlus": "más de 11 años de precios", "MomSeason16YrPlus": "más de 16 años de precios",
    "MomOffSeason11YrPlus": "ídem", "MomOffSeason16YrPlus": "ídem"}
NS = (10, 20, 29, 40, 60, 80, 100, 120)
SORTEOS = 1000
SEMILLA = 20261221


def conjuntos(O, doc):
    pred = doc[doc["Cat.Signal"] == "Predictor"].set_index("Acronym")
    C = [s for s in O.columns]
    B = [s for s in C if pred.at[s, "Cat.Data"] in ("Accounting", "Price", "Trading") and s not in NO_CONSTRUIBLES]
    A = [s for s in sorted(p24.fv.SIGNO) if s in C]
    lento = [s for s in C if pred.at[s, "Portfolio Period"] >= 3]
    return {"A": A, "B": B, "C": C}, set(lento)


def mascara(O, pub):
    """E[m, s] = la señal es candidata en el mes m (publicada antes del año, >= 60 meses hasta diciembre anterior, dato)."""
    E = pd.DataFrame(False, index=O.index, columns=O.columns)
    n = O.notna().cumsum()
    for y in range(p37.INI_OOS.year, p37.FIN_OOS.year + 1):
        corte = pd.Period(f"{y - 1}-12", "M")
        ok = (pub <= y - 1) & (n.loc[corte] >= p37.MIN_MESES)
        mm = (O.index >= pd.Period(f"{y}-01", "M")) & (O.index <= pd.Period(f"{y}-12", "M"))
        E.loc[mm, :] = np.broadcast_to(ok.values, (mm.sum(), len(ok))) & O.loc[mm].notna().values
    return E[(E.index >= p37.INI_OOS) & (E.index <= p37.FIN_OOS)]


def multitema(Ov, Ev, fam_idx, cols):
    """Media de familias (con al menos una candidata ese mes) de la media de sus candidatas. Vectorizado."""
    X, M = Ov[:, cols], Ev[:, cols]
    f = fam_idx[cols]
    tot, cnt = [], []
    for k in np.unique(f):
        c = f == k
        s, m = np.where(M[:, c], X[:, c], 0).sum(1), M[:, c].sum(1)
        tot.append(np.where(m > 0, s / np.maximum(m, 1), np.nan))
    T = np.column_stack(tot)
    return np.nanmean(T, axis=1)


def preparar():
    O, pub, Tj = p37.datos()
    doc = p37.p31.osap()[1]
    S, lento = conjuntos(O, doc)
    fam = {s: v["tema"] for s, v in json.loads((RES / "p37_hechos_previos.json").read_text())["asignacion"].items()}
    E = mascara(O, pub)
    out = {"tamanos": {k: len(v) for k, v in S.items()}, "A": S["A"],
           "B_por_categoria": pd.Series([doc.set_index("Acronym").at[s, "Cat.Data"] for s in S["B"]]).value_counts().to_dict(),
           "excluidas_de_B": NO_CONSTRUIBLES,
           "lentas_(rebalanceo >= 3 meses)": {k: len(set(v) & lento) for k, v in S.items()},
           "familias": {k: pd.Series([fam[s] for s in v]).value_counts().to_dict() for k, v in S.items()},
           "candidatas_medias_por_mes": {k: {str(y): float(E.loc[E.index.year == y, v].sum(1).mean()) for y in (2000, 2005, 2010, 2015, 2025)}
                                         for k, v in S.items()}}
    (RES / "p38_hechos_previos.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in out.items() if k not in ("A", "excluidas_de_B")}, indent=1, ensure_ascii=False))


def backtest():
    O, pub, Tj = p37.datos()
    doc = p37.p31.osap()[1]
    S, lento = conjuntos(O, doc)
    fam = {s: v["tema"] for s, v in json.loads((RES / "p37_hechos_previos.json").read_text())["asignacion"].items()}
    E = mascara(O, pub)
    Oo = O.loc[E.index]
    cols = list(O.columns)
    Ov, Ev = Oo.values, E.values
    fam_idx = np.array([sorted(set(fam.values())).index(fam[s]) for s in cols])
    ix = lambda L: np.array([cols.index(s) for s in L])  # noqa: E731
    ser = lambda L: pd.Series(multitema(Ov, Ev, fam_idx, ix(L)), index=Oo.index)  # noqa: E731
    sr = lambda s: float(s.mean() / s.std() * np.sqrt(12))  # noqa: E731
    R = {"preregistro": "results/p38_preregistro.json", "conjuntos": {}, "lentas": {}, "curva_B": {}}
    base = {k: ser(v) for k, v in S.items()}
    base_l = {k: ser([s for s in v if s in lento]) for k, v in S.items()}
    assert abs(sr(base["C"]) - json.loads((RES / "p37_resultado.json").read_text())["reglas"]["S0"]["total"]["sharpe"]) < 1e-6, "C no reproduce S0 de p37"
    for k in S:
        R["conjuntos"][k] = {"n": len(S[k]), **p28.met(base[k]),
                             "2000_2012": sr(base[k][base[k].index.year <= 2012]), "2013_2025": sr(base[k][base[k].index.year >= 2013])}
        R["lentas"][k] = {"n": len([s for s in S[k] if s in lento]), **p28.met(base_l[k])}
    for a, b in (("B", "A"), ("C", "B"), ("C", "A")):
        d = base[a] - base[b]
        R["conjuntos"][f"{a}_menos_{b}"] = {"sharpe": R["conjuntos"][a]["sharpe"] - R["conjuntos"][b]["sharpe"], "t_NW6_dif": float(p28.nw_t(d.values)),
                                             "corr": float(base[a].corr(base[b]))}
        dl = base_l[a] - base_l[b]
        R["lentas"][f"{a}_menos_{b}"] = {"sharpe": R["lentas"][a]["sharpe"] - R["lentas"][b]["sharpe"], "t_NW6_dif": float(p28.nw_t(dl.values))}
    rng = np.random.default_rng(SEMILLA)
    for n in NS:
        v = [sr(ser(list(rng.choice(S["B"], n, replace=False)))) for _ in range(SORTEOS)]
        R["curva_B"][n] = {"mediana": float(np.median(v)), "p10": float(np.percentile(v, 10)), "p90": float(np.percentile(v, 90))}
        print("N", n, {k: round(x, 2) for k, x in R["curva_B"][n].items()}, flush=True)
    R["curva_B"][len(S["B"])] = {"mediana": R["conjuntos"]["B"]["sharpe"], "p10": None, "p90": None}
    d = R["conjuntos"]["B_menos_A"]
    R["decision"] = "AMPLITUD_AYUDA" if (d["sharpe"] >= .20 and d["t_NW6_dif"] >= 2) else "AMPLITUD_NO_AYUDA"
    pd.DataFrame({**{k: v for k, v in base.items()}, **{f"{k}_lentas": v for k, v in base_l.items()}}).to_csv(RES / "p38_series.csv")
    (RES / "p38_resultado.json").write_text(json.dumps(R, indent=1, ensure_ascii=False, default=str))
    print("DECISION", R["decision"], {k: round(x, 3) for k, x in d.items()})
    print({k: round(R["conjuntos"][k]["sharpe"], 2) for k in S}, {k: round(R["lentas"][k]["sharpe"], 2) for k in S})


if __name__ == "__main__":
    {"preparar": preparar, "backtest": backtest}[sys.argv[1]]()
