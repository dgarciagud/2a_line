"""Piloto · paso 37 (etapa A): ¿ayuda elegir las mejores señales dentro de cada familia? Walk-forward con OSAP, 2000-2025.

Datos: carteras largo-corto de los 212 predictores de OSAP con filtro de grandes empresas (ME > percentil 20 de NYSE),
ya firmadas; temas JKP (v0) para formar familias. Sin costes (OSAP no da rotación en este fichero).
Etapas: preparar (asignación a temas con datos hasta 1989 y recuentos; sin rentabilidades fuera de muestra) | backtest.
Preregistro: results/p37_preregistro.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT.parent / "src"))
import p31_diagnostico as p31  # noqa: E402
import p28_sectorial as p28  # noqa: E402
from common import pbo_cscv  # noqa: E402

INI_TRAIN = pd.Period("1963-01", "M")
FIN_ASIG = pd.Period("1989-12", "M")
INI_OOS, FIN_OOS = pd.Period("2000-01", "M"), pd.Period("2025-12", "M")
MIN_MESES = 60      # historia mínima para ser candidata
CORR_MIN = .20      # por debajo, la señal va a la familia 'Sin tema'
K, RHO_MAX = 5, .70  # las 5 mejores, sin pares con correlación > 0,7 en la ventana de entrenamiento
REGLAS = {"S0": dict(k=None, ventana=None), "S1": dict(k=1, ventana=None), "S5_PRINCIPAL": dict(k=K, ventana=None),
          "S1_M10": dict(k=1, ventana=120), "S5_M10": dict(k=K, ventana=120)}


def datos():
    G, doc = p31.osap()
    O = G["liq_ME_gt_NYSE20"]
    O = O[(O.index >= INI_TRAIN) & (O.index <= FIN_OOS)]
    pub = doc.set_index("Acronym").Year.reindex(O.columns)
    J, tema = p31.jkp()
    Jm = J["mega_large_media"]
    T = pd.DataFrame({t: Jm[[c for c in Jm if tema.get(c) == t]].mean(axis=1) for t in sorted(set(tema.values()))})
    return O, pub, T


def asigna(O, T):
    """Tema JKP con mayor correlación: datos 1963-1989 si hay >= 60 meses; si no, los primeros 120 meses de la señal."""
    out, info = {}, {}
    for s in O:
        r = O[s].dropna()
        w = r[r.index <= FIN_ASIG]
        base = w if len(w) >= 60 else r.iloc[:120]
        c = T.reindex(base.index).corrwith(base)
        t = c.idxmax() if c.max() >= CORR_MIN else "Sin tema"   # correlación débil con todos los temas: familia propia
        out[s] = t
        info[s] = {"tema": t, "tema_mas_cercano": c.idxmax(), "corr": round(float(c.max()), 3), "ventana": "1963-1989" if len(w) >= 60 else "primeros 120 meses"}
    return out, info


def elige(R, k):
    """Greedy por Sharpe de entrenamiento, saltando las que superan RHO_MAX con alguna ya elegida."""
    sr = (R.mean() / R.std()).sort_values(ascending=False)
    if k is None:
        return list(sr.index)
    C = R.corr()
    sel = []
    for s in sr.index:
        if all(abs(C.at[s, e]) <= RHO_MAX for e in sel):
            sel.append(s)
        if len(sel) == k:
            break
    return sel


def regla(O, pub, fam, k, ventana, publicacion=True, excluir=()):
    serie, temas, selecc = {}, {}, {}
    for y in range(INI_OOS.year, FIN_OOS.year + 1):
        corte = pd.Period(f"{y - 1}-12", "M")
        hist = O[O.index <= corte]
        if ventana:
            hist = hist[hist.index > corte - ventana]
        meses = O[(O.index >= pd.Period(f"{y}-01", "M")) & (O.index <= pd.Period(f"{y}-12", "M"))]
        sel_y = {}
        for t in sorted(set(fam.values())):
            if t in excluir:
                continue
            cand = [s for s in O if fam[s] == t and (not publicacion or pub[s] <= y - 1) and hist[s].notna().sum() >= MIN_MESES]
            if cand:
                sel_y[t] = elige(hist[cand].dropna(how="all"), k)
        selecc[y] = sel_y
        for m, fila in meses.iterrows():
            tt = {t: fila[s].mean() for t, s in sel_y.items() if fila[s].notna().any()}
            temas[m] = tt
            serie[m] = np.mean(list(tt.values())) if tt else np.nan
    return pd.Series(serie), pd.DataFrame(temas).T, selecc


def preparar():
    O, pub, T = datos()
    fam, info = asigna(O, T)
    n_tema = pd.Series(fam).value_counts().to_dict()
    eleg = {}
    for y in (2000, 2005, 2010, 2015, 2020, 2025):
        corte = pd.Period(f"{y - 1}-12", "M")
        ok = [s for s in O if pub[s] <= y - 1 and O.loc[O.index <= corte, s].notna().sum() >= MIN_MESES]
        eleg[y] = {"total": len(ok), "por_tema": pd.Series([fam[s] for s in ok]).value_counts().to_dict(),
                   "temas_con_mas_de_5": int((pd.Series([fam[s] for s in ok]).value_counts() > K).sum())}
    out = {"n_senales": O.shape[1], "por_tema": n_tema, "asignacion": info, "elegibles_por_anio": eleg,
           "corr_asignacion_mediana": float(np.median([v["corr"] for v in info.values()])),
           "asignadas_con_corr_menor_0_2": int(sum(v["corr"] < .2 for v in info.values())),
           "anios_publicacion": pub.describe().round(1).to_dict()}
    (RES / "p37_hechos_previos.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in out.items() if k != "asignacion"}, indent=1, ensure_ascii=False))


def backtest():
    O, pub, T = datos()
    fam = {s: v["tema"] for s, v in json.loads((RES / "p37_hechos_previos.json").read_text())["asignacion"].items()}
    S, TEM, SEL = {}, {}, {}
    for r, c in REGLAS.items():
        S[r], TEM[r], SEL[r] = regla(O, pub, fam, **c)
        print(r, "Sharpe", round(p28.met(S[r].dropna())["sharpe"], 3), flush=True)
    sens = {"S5_sin_restriccion_publicacion": regla(O, pub, fam, K, None, publicacion=False)[0],
            "S0_sin_restriccion_publicacion": regla(O, pub, fam, None, None, publicacion=False)[0],
            "S5_sin_STR": regla(O, pub, fam, K, None, excluir=("Short-Term Reversal",))[0],
            "S0_sin_STR": regla(O, pub, fam, None, None, excluir=("Short-Term Reversal",))[0]}
    M = pd.DataFrame(S).dropna()
    R = {"preregistro": "results/p37_preregistro.json", "reglas": {}, "sensibilidad": {}, "por_tema_S5_menos_S0": {}}
    sub = {"2000_2012": (pd.Period("2000-01", "M"), pd.Period("2012-12", "M")), "2013_2025": (pd.Period("2013-01", "M"), FIN_OOS)}
    for r in REGLAS:
        e = {"total": p28.met(M[r]), **{k: p28.met(M[r][(M.index >= a) & (M.index <= b)]) for k, (a, b) in sub.items()}}
        if r != "S0":
            d = M[r] - M["S0"]
            e["dif_vs_S0"] = {"sharpe": e["total"]["sharpe"] - p28.met(M["S0"])["sharpe"], "ret_anual": float(d.mean() * 12),
                              "t_NW6": float(p28.nw_t(d.values)), "corr": float(M[r].corr(M["S0"]))}
        R["reglas"][r] = e
    for k, s in sens.items():
        R["sensibilidad"][k] = p28.met(s.dropna())
    for t in TEM["S0"]:
        a, b = TEM["S5_PRINCIPAL"].get(t), TEM["S0"][t]
        if a is not None:
            d = (a - b).dropna()
            R["por_tema_S5_menos_S0"][t] = {"S0": p28.met(b.dropna())["sharpe"], "S5": p28.met(a.dropna())["sharpe"],
                                           "t_NW6_dif": float(p28.nw_t(d.values)) if len(d) > 24 else None}
    R["PBO_entre_reglas_S16"] = pbo_cscv(M, S=16)
    mejor = max(REGLAS, key=lambda r: R["reglas"][r]["total"]["sharpe"])
    R["DSR_mejor"] = {"regla": mejor, "N": len(REGLAS), "dsr": p28.dsr(M[mejor].values, len(REGLAS))}
    R["selecciones_S5"] = {y: v for y, v in SEL["S5_PRINCIPAL"].items() if y % 5 == 0}
    p = R["reglas"]["S5_PRINCIPAL"]["dif_vs_S0"]
    R["decision"] = ("SELECCION_AYUDA" if (p["sharpe"] >= .10 and p["t_NW6"] >= 2 and R["PBO_entre_reglas_S16"]["PBO"] < .5)
                     else "SELECCION_NO_AYUDA")
    M.to_csv(RES / "p37_series.csv")
    (RES / "p37_resultado.json").write_text(json.dumps(R, indent=1, ensure_ascii=False, default=str))
    print("DECISION", R["decision"], {k: round(v, 3) for k, v in p.items()}, "PBO", round(R["PBO_entre_reglas_S16"]["PBO"], 2))


if __name__ == "__main__":
    {"preparar": preparar, "backtest": backtest}[sys.argv[1]]()
