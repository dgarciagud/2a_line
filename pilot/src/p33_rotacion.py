"""Piloto · paso 33: multitema de p32 con menos rotación.

Etapas: senales (cachea puntuaciones y autocorrelaciones, sin rentabilidades) | backtest (tras el preregistro).
Preregistro: results/p33_preregistro.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
PROC = ROOT / "data" / "processed" / "p33"
PROC.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "src"))
import p32_multitema as p32  # noqa: E402


def senales():
    out = {}
    for nom, f in (("tramo1_WIKI", p32.tramo1), ("tramo2_AlgoSeek", p32.tramo2)):
        x, A, PX, sector, fechas = f()
        x.to_parquet(PROC / f"panel_{nom}.parquet")
        q, T = p32.puntua(x)
        T[["ticker", "date"]] = q[["ticker", "date"]]
        T["composite"] = q.composite
        T.to_parquet(PROC / f"temas_{nom}.parquet")
        ac = {}
        for c in list(p32.TEMAS) + ["composite"]:
            P = T.pivot(index="date", columns="ticker", values=c).sort_index()
            ac[c] = float(np.nanmean([P.iloc[k].corr(P.iloc[k - 1], method="spearman") for k in range(1, len(P))]))
        out[nom] = ac
        print(nom, {k: round(v, 2) for k, v in ac.items()}, flush=True)
    (RES / "p33_autocorrelacion_senales.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))


# ---------------------------------------------------------------- backtest (tras el preregistro)
cv, v3, p28 = p32.cv, p32.v3, p32.p28


def suaviza(q):
    P = q.pivot(index="date", columns="ticker", values="composite").sort_index()
    S = P.rolling(3, min_periods=1).mean().where(P.notna())
    s = S.stack().rename("s").reset_index()
    o = q.drop(columns="composite").merge(s, on=["ticker", "date"], how="left")
    o["composite"] = p32.estd(o.s, o.date)
    return o.drop(columns="s")


def sin_str(q, T):
    t = T.drop(columns=["Short-Term Reversal"])
    comp = t.mean(axis=1).where(t.notna().sum(axis=1) >= 7)
    o = q.copy()
    o["composite"] = p32.estd(comp, q.date).values
    return o


def simula(A, PX, sec, p, nkeep=150, band=.00125, trimestral=False, bps_fijo=6):
    old = cv.NKEEP
    cv.NKEEP = nkeep
    try:
        tk = list(A.columns)
        C = A
        fechas = sorted(p.date.unique())
        g = dict(list(p.groupby("date")))
        pos = C.index.get_indexer(fechas) + 1
        V = C.ffill().values
        W = np.zeros(len(tk))
        H = []
        for k, d in enumerate(fechas):
            i = pos[k]
            j = pos[k + 1] if k + 1 < len(pos) else len(C) - 1
            if j <= i:
                break
            r = np.nan_to_num(V[j] / V[i] - 1)
            reb = (not trimestral) or k == 0 or pd.Timestamp(d).month in (3, 6, 9, 12)
            if reb:
                x = g[d].set_index("ticker").reindex(tk)
                s = x.composite.values.astype(float)
                act = np.isfinite(s) & np.isfinite(C.values[i - 1]) & np.isfinite(C.values[i])
                b = x.beta.values.astype(float).copy()
                for qq in np.unique(sec):
                    mm = sec == qq
                    ok = mm & act & np.isfinite(b)
                    b[mm] = np.where(np.isfinite(b[mm]), b[mm], np.median(b[ok]) if ok.any() else 1.0)
                b = np.where(np.isfinite(b), b, 1.0)
                tgt = cv.objetivo(s, sec, b, act, W)
                sel = tgt != 0
                opera = sel & ((np.abs(tgt - W) > band) | (k == 0))
                new = np.where(opera, tgt, W)
                new[~sel] = 0.
                new = v3.neutraliza(new, opera, sec, b)
                new = new / max(np.abs(new).sum(), 1.)
            else:
                cotiza = np.isfinite(C.values[i])
                new = np.where(cotiza, W, 0.)          # sin operar salvo valores que dejan de cotizar (se cierran)
            dw = new - W
            bps = np.clip(.02 / PX.values[i] * 1e4 + bps_fijo, None, 40)
            bps = np.where(np.isfinite(bps), bps, 40)
            bruto, coste = float(new @ r), float(np.abs(dw) @ bps / 1e4)
            neto = bruto - coste
            H.append(dict(senal=d, bruto=bruto, coste=coste, neto=neto, rotacion=np.abs(dw).sum() / 2, gross=np.abs(new).sum()))
            W = new * (1 + r) / (1 + neto)
        h = pd.DataFrame(H)
        h.index = pd.DatetimeIndex(h.senal).to_period("M") + 1
        return h
    finally:
        cv.NKEEP = old


VARIANTES = {
    "V0": dict(senal="base"),
    "V1_PRINCIPAL": dict(senal="suave", nkeep=200),
    "V2": dict(senal="suave"),
    "V3": dict(senal="base", nkeep=200),
    "V4": dict(senal="base", trimestral=True),
    "V5": dict(senal="base", band=.005),
    "V6": dict(senal="sin_str"),
}


def backtest():
    H = {}
    for nom, f in (("tramo1_WIKI", p32.tramo1), ("tramo2_AlgoSeek", p32.tramo2)):
        x, A, PX, sector, fechas = f()
        sec = np.array([sector.get(t, "Other") for t in A.columns], dtype=object)
        sec = np.where(pd.isna(sec), "Other", sec).astype(str)
        for brazo in ("TODOS", "LISTA_DARWINEX"):
            xx = x if brazo == "TODOS" else x[x.lista]
            q, T = p32.puntua(xx)
            sen = {"base": q, "suave": suaviza(q), "sin_str": sin_str(q, T)}
            for v, cfg in VARIANTES.items():
                c = dict(cfg)
                p = sen[c.pop("senal")][["ticker", "date", "composite", "beta"]].dropna(subset=["composite"])
                h = simula(A, PX, sec, p, **c)
                H.setdefault((brazo, v), []).append(h)
                print(nom, brazo, v, "neto", round(p28.met(h.neto)["sharpe"], 2), "bruto", round(p28.met(h.bruto)["sharpe"], 2),
                      "rot", round(h.rotacion.mean(), 3), flush=True)
    H = {k: pd.concat(v).sort_index() for k, v in H.items()}
    R = {"preregistro": "results/p33_preregistro.json", "variantes": {}}
    for (brazo, v), h in H.items():
        assert not h.index.duplicated().any()
        e = {"neto": p28.met(h.neto), "bruto": p28.met(h.bruto), "rotacion_mensual": float(h.rotacion.mean()),
             "coste_anual": float(h.coste.mean() * 12),
             "neto_2012_2017": p28.met(h.neto[h.index <= pd.Period("2018-01", "M")]),
             "neto_2018_2021": p28.met(h.neto[h.index > pd.Period("2018-01", "M")])}
        if v != "V0":
            d = (h.neto - H[(brazo, "V0")].neto).dropna()
            e["dif_vs_V0"] = {"sharpe": e["neto"]["sharpe"] - p28.met(H[(brazo, "V0")].neto)["sharpe"],
                              "ret_anual": float(d.mean() * 12), "t_NW6": float(p28.nw_t(d.values)), "corr": float(h.neto.corr(H[(brazo, "V0")].neto))}
        R["variantes"].setdefault(brazo, {})[v] = e
    mejor = max(VARIANTES, key=lambda v: R["variantes"]["TODOS"][v]["neto"]["sharpe"])
    R["DSR_mejor_variante_TODOS"] = {"variante": mejor, "N": len(VARIANTES), "dsr": p28.dsr(H[("TODOS", mejor)].neto.values, len(VARIANTES))}
    v1, v0 = R["variantes"]["TODOS"]["V1_PRINCIPAL"]["neto"]["sharpe"], R["variantes"]["TODOS"]["V0"]["neto"]["sharpe"]
    R["decision"] = "SUSTITUYE" if (v1 >= v0 + .10 and v1 >= .30) else "SE_MANTIENE_P32"
    pd.DataFrame({f"{b}_{v}": h.neto for (b, v), h in H.items()}).to_csv(RES / "p33_series_netas.csv")
    (RES / "p33_resultado.json").write_text(json.dumps(R, indent=1, default=str, ensure_ascii=False))
    print("DECISION", R["decision"], "| V0", round(v0, 3), "V1", round(v1, 3), "| DSR", R["DSR_mejor_variante_TODOS"])


if __name__ == "__main__":
    {"senales": senales, "backtest": backtest}[sys.argv[1]]()
