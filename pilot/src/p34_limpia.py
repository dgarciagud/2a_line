"""Piloto · paso 34: multitema de p32 con los temas limpios de momentum y reversión.

Etapas: senales (comprueba la limpieza, sin rentabilidades) | backtest (solo tras "Lanzar p34").
Preregistro: results/p34_preregistro.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
PROC = ROOT / "data" / "processed" / "p33"
sys.path.insert(0, str(ROOT / "src"))
import p32_multitema as p32  # noqa: E402
import p33_rotacion as p33  # noqa: E402

p28 = p32.p28
CONTROLES = ("ret_12_1", "ret_1_0")          # momentum 12-1 y reversión de 1 mes
PROPIOS = ("Momentum", "Short-Term Reversal")  # temas que no se limpian de sí mismos


def zctl(x, c):
    """Control normalizado igual que en p32.puntua: winsor 1/99, rank-gauss, menos media sectorial."""
    g = x.groupby("date")[c]
    w = x[c].clip(g.transform(lambda v: v.quantile(.01)), g.transform(lambda v: v.quantile(.99)))
    z = w.groupby(x.date).transform(p32.rank_gauss).where(x[c].notna())
    return z - z.groupby([x.date, x.sector]).transform("mean")


def residuo(y, Z, fechas):
    """Por fecha: MCO de y sobre [1, controles]; devuelve el residuo (NaN si falta algo)."""
    out = pd.Series(np.nan, index=y.index)
    D = pd.concat([y.rename("y"), Z], axis=1)
    for _, d in D.groupby(fechas.values):
        d = d.dropna()
        if len(d) < 30:
            continue
        X = np.column_stack([np.ones(len(d))] + [d[c].values for c in Z.columns])
        b = np.linalg.lstsq(X, d.y.values, rcond=None)[0]
        out.loc[d.index] = d.y.values - X @ b
    return out


def limpia(x, q, T, quitar_propios=False):
    """Compuesto con los temas (salvo Momentum y STR) residualizados sobre momentum y reversión."""
    x = x.reset_index(drop=True)
    # control ausente (p. ej. sin 12 meses de historia) -> 0 = media de su sector, como en JKP/GKX
    Z = pd.DataFrame({c: zctl(x, c) for c in CONTROLES}).fillna(0.0)
    L = pd.DataFrame(index=T.index)
    for t in p32.TEMAS:
        if t in PROPIOS:
            if not quitar_propios:
                L[t] = T[t]
            continue
        L[t] = p32.estd(residuo(T[t], Z, x.date), x.date)
    minimo = 7 if not quitar_propios else 6  # 7 de 13 en C1; 6 de 11 en C2 (misma proporción, mitad + 1)
    comp = L.mean(axis=1).where(L.notna().sum(axis=1) >= minimo)
    o = q.copy()
    o["composite"] = p32.estd(comp, x.date).values
    return o, L, Z


def exposicion(s, Z, fechas):
    """Correlación transversal media de una puntuación con cada control."""
    D = pd.concat([s.rename("s"), Z], axis=1).dropna()
    return {c: float(D.groupby(fechas.loc[D.index].values).apply(lambda g: g.s.corr(g[c])).mean()) for c in Z.columns}


# ---------------------------------------------------------------- etapa senales (sin rentabilidades)
def senales():
    out = {}
    for nom in ("tramo1_WIKI", "tramo2_AlgoSeek"):
        x = pd.read_parquet(PROC / f"panel_{nom}.parquet").reset_index(drop=True)
        q, T = p32.puntua(x)
        c1, L, Z = limpia(x, q, T)
        c2, _, _ = limpia(x, q, T, quitar_propios=True)
        r = {"cobertura_C2_sobre_V0": float(c2.composite.notna().sum() / q.composite.notna().sum()),
             "compuesto_V0": exposicion(q.composite, Z, x.date), "compuesto_C1": exposicion(c1.composite, Z, x.date),
             "compuesto_C2": exposicion(c2.composite, Z, x.date),
             "corr_media_C1_V0": float(pd.DataFrame({"a": q.composite, "b": c1.composite, "d": x.date}).dropna()
                                       .groupby("d").apply(lambda g: g.a.corr(g.b)).mean()),
             "corr_media_C2_V0": float(pd.DataFrame({"a": q.composite, "b": c2.composite, "d": x.date}).dropna()
                                       .groupby("d").apply(lambda g: g.a.corr(g.b)).mean()),
             "cobertura_C1_sobre_V0": float(c1.composite.notna().sum() / q.composite.notna().sum()),
             "temas_limpios_exposicion": {t: exposicion(L[t], Z, x.date) for t in L.columns if t not in PROPIOS}}
        out[nom] = r
        print(nom, json.dumps({k: v for k, v in r.items() if k != "temas_limpios_exposicion"}, indent=1), flush=True)
    (RES / "p34_comprobacion_senales.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))


# ---------------------------------------------------------------- backtest (solo tras "Lanzar p34")
VARIANTES = {
    "V0": dict(senal="base"),                        # p32 tal cual (referencia)
    "C2_PRINCIPAL": dict(senal="limpia_sin_propios"),  # 11 temas limpios, sin Momentum ni STR: compuesto sin exposición
    "C1": dict(senal="limpia"),                      # 11 temas limpios + Momentum y STR explícitos (casi igual a V0)
    "C3": dict(senal="limpia_suave", nkeep=200),     # C2 con la rotación de p33 V1
}
N_PRUEBAS_MUESTRA = 10  # V0-V6 de p33 + C1-C3


def backtest():
    H = {}
    for nom, f in (("tramo1_WIKI", p32.tramo1), ("tramo2_AlgoSeek", p32.tramo2)):
        x, A, PX, sector, fechas = f()
        sec = np.array([sector.get(t, "Other") for t in A.columns], dtype=object)
        sec = np.where(pd.isna(sec), "Other", sec).astype(str)
        for brazo in ("TODOS", "LISTA_DARWINEX"):
            xx = (x if brazo == "TODOS" else x[x.lista]).reset_index(drop=True)
            q, T = p32.puntua(xx)
            c2 = limpia(xx, q, T, True)[0]
            sen = {"base": q, "limpia": limpia(xx, q, T)[0], "limpia_sin_propios": c2, "limpia_suave": p33.suaviza(c2)}
            for v, cfg in VARIANTES.items():
                c = dict(cfg)
                p = sen[c.pop("senal")][["ticker", "date", "composite", "beta"]].dropna(subset=["composite"])
                h = p33.simula(A, PX, sec, p, **c)
                H.setdefault((brazo, v), []).append(h)
                print(nom, brazo, v, "neto", round(p28.met(h.neto)["sharpe"], 2), "bruto", round(p28.met(h.bruto)["sharpe"], 2),
                      "rot", round(h.rotacion.mean(), 3), flush=True)
    H = {k: pd.concat(v).sort_index() for k, v in H.items()}
    R = {"preregistro": "results/p34_preregistro.json", "variantes": {}}
    for (brazo, v), h in H.items():
        assert not h.index.duplicated().any()
        e = {"neto": p28.met(h.neto), "bruto": p28.met(h.bruto), "rotacion_mensual": float(h.rotacion.mean()),
             "coste_anual": float(h.coste.mean() * 12),
             "neto_2012_2017": p28.met(h.neto[h.index <= pd.Period("2018-01", "M")]),
             "neto_2018_2021": p28.met(h.neto[h.index > pd.Period("2018-01", "M")])}
        if v != "V0":
            d = (h.neto - H[(brazo, "V0")].neto).dropna()
            e["dif_vs_V0"] = {"sharpe": e["neto"]["sharpe"] - p28.met(H[(brazo, "V0")].neto)["sharpe"],
                              "ret_anual": float(d.mean() * 12), "t_NW6": float(p28.nw_t(d.values)),
                              "corr": float(h.neto.corr(H[(brazo, "V0")].neto))}
        R["variantes"].setdefault(brazo, {})[v] = e
    # exposición de las carteras netas a las series L0 de Momentum y STR de p32 (descriptiva)
    L0 = pd.read_csv(RES / "p32_temas_L0.csv", index_col=0)
    L0.index = pd.PeriodIndex(L0.index.astype(str), freq="M")
    expo = {}
    for v in VARIANTES:
        y = H[("TODOS", v)].neto
        d = pd.concat([y.rename("y"), L0[list(PROPIOS)]], axis=1).dropna()
        X = np.column_stack([np.ones(len(d)), d[list(PROPIOS)].values])
        b = np.linalg.lstsq(X, d.y.values, rcond=None)[0]
        expo[v] = {"alfa_anual": float(b[0] * 12), "beta_Momentum_L0": float(b[1]), "beta_STR_L0": float(b[2]), "n": len(d)}
    R["exposicion_L0_TODOS"] = expo
    mejor = max(VARIANTES, key=lambda v: R["variantes"]["TODOS"][v]["neto"]["sharpe"])
    R["DSR_mejor_variante_TODOS"] = {"variante": mejor, "N": N_PRUEBAS_MUESTRA,
                                     "dsr": p28.dsr(H[("TODOS", mejor)].neto.values, N_PRUEBAS_MUESTRA)}
    c, v0 = R["variantes"]["TODOS"]["C2_PRINCIPAL"]["neto"]["sharpe"], R["variantes"]["TODOS"]["V0"]["neto"]["sharpe"]
    R["decision"] = "SUSTITUYE" if (c >= v0 + .10 and c >= .30) else "SE_MANTIENE_P32"
    pd.DataFrame({f"{b}_{v}": h.neto for (b, v), h in H.items()}).to_csv(RES / "p34_series_netas.csv")
    (RES / "p34_resultado.json").write_text(json.dumps(R, indent=1, default=str, ensure_ascii=False))
    print("DECISION", R["decision"], "| V0", round(v0, 3), "C2", round(c, 3), "| DSR", R["DSR_mejor_variante_TODOS"])


if __name__ == "__main__":
    {"senales": senales, "backtest": backtest}[sys.argv[1]]()
