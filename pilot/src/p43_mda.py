"""Piloto · paso 43 (diagnóstico descriptivo, sin regla de decisión): importancia MDA de los 13 compuestos en M0-M4 de p42.

MDA = IC neutral OOS del mes menos el IC tras barajar un compuesto entre las acciones de esa fecha (media de REP permutaciones), sin
reentrenar. Positivo: el compuesto ayudaba; negativo: restaba. Medias por trienio de los meses de prueba; t NW(6); BH sobre todas las celdas.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
sys.path.insert(0, str(ROOT / "src"))
import p39_escalera as p39  # noqa: E402
import p42_objetivo_neutral as p42  # noqa: E402

REP = 20
MOD, TEMAS = p39.MODELOS, p39.TEMAS
PAR = "Profitability+Quality"      # correlación 0,68: se barajan también juntos (MDA agrupado)
PER = {"2017-2019": (2017, 2019), "2020-2022": (2020, 2022), "2023-2025": (2023, 2025), "2026 (11 meses)": (2026, 2026)}


def predice(m, X, inf):
    """X: (n, 13) con ausentes. Mismas reglas que p39 (lineales: ausente = 0; LightGBM: ausente nativo; M0: media de los disponibles)."""
    if m == "M0":
        return np.nanmean(X, axis=1)
    if m == "M4":
        return inf["_modelo"].predict(X, num_threads=4)
    return np.where(np.isnan(X), 0, X) @ np.asarray(inf["coef"])


def main():
    P = p39.cargar("P")
    sec = pd.concat([x[["ticker", "date", "sector"]] for _, x, *_ in p42.segmentos()])
    P = P.merge(sec, on=["ticker", "date"], how="left", validate="1:1")
    P["sector"] = P.sector.fillna("Other").astype(str)
    P["retn"] = p42.neutraliza_ret(P)
    _, _, info = p39.walk_forward(P.assign(ret=P.retn), p39.cargar("PL"))
    rng, filas, base = np.random.default_rng(20261223), [], []
    for Y in range(2017, 2027):
        bl = []                                     # un bloque por fecha: matriz de temas, proyector de controles, rangos de rentabilidad
        for h, g in P[(P.hold.dt.year == Y) & (P.hold <= p39.ULTIMO) & P.composite.notna()].groupby("hold"):
            b = g.beta.values.astype(float)
            C = np.column_stack([pd.get_dummies(g.sector).values.astype(float), np.where(np.isfinite(b), b, np.nanmedian(b))])
            Q, s, _ = np.linalg.svd(C, full_matrices=False)
            rn = g.retn.values
            bl.append((h, g[TEMAS].values.astype(float), Q[:, s > 1e-9 * s[0]], np.isfinite(rn), rn))
        n = [len(b[1]) for b in bl]
        cortes = np.cumsum([0] + n)
        X0 = np.vstack([b[1] for b in bl])

        def ics(V):                                 # V: (filas, k) -> IC neutral por fecha y columna
            out = []
            for (h, _, Q, ok, rn), a, z in zip(bl, cortes[:-1], cortes[1:]):
                v = V[a:z]
                e = rankdata((v - Q @ (Q.T @ v))[ok], axis=0)
                r = rankdata(rn[ok])
                e, r = e - e.mean(0), r - r.mean()
                out.append(r @ e / np.sqrt((e ** 2).sum(0) * (r ** 2).sum()))
            return np.array(out)
        p0 = {m: predice(m, X0, info.get(m, {}).get(Y, {})) for m in MOD}
        i0 = {m: ics(p0[m][:, None])[:, 0] for m in MOD}
        base += [{"hold": b[0], "modelo": m, "IC": i0[m][k]} for m in MOD for k, b in enumerate(bl)]
        perm = [np.concatenate([a + rng.permutation(z - a) for a, z in zip(cortes[:-1], cortes[1:])]) for _ in range(REP)]
        for t in [*TEMAS, PAR]:
            j = [TEMAS.index(k) for k in t.split("+")]
            XX = np.vstack([X0] * REP)
            XX[:, j] = np.vstack([X0[np.ix_(p, j)] for p in perm])
            for m in MOD:
                V = predice(m, XX, info.get(m, {}).get(Y, {})).reshape(REP, -1).T
                d = i0[m][:, None] - ics(V)
                uso = 1 - np.corrcoef(rankdata(p0[m]), rankdata(V[:, 0]))[0, 1]
                filas += [{"hold": b[0], "modelo": m, "tema": t, "mda": d[k].mean(), "sd_perm": d[k].std(ddof=1), "uso": uso} for k, b in enumerate(bl)]
        print("año", Y, flush=True)
    F, B = pd.DataFrame(filas), pd.DataFrame(base).pivot(index="hold", columns="modelo", values="IC")
    v = pd.read_csv(RES / "p42_ic_neutral_mensual.csv", index_col=0)
    print("IC base frente a p42, dif. máxima", np.abs(B.values - v[list(B.columns)].values).max(0))
    F.to_csv(RES / "p43_mda_mensual.csv", index=False)
    an, R = F.hold.dt.year, []
    for per, (a, z) in {**PER, "2017-2026": (2017, 2026)}.items():
        for (m, t), g in F[(an >= a) & (an <= z)].groupby(["modelo", "tema"]):
            tt = float(p39.p28.nw_t(g.mda.values)) if g.mda.std() > 0 else 0.0
            R.append({"periodo": per, "modelo": m, "tema": t, "mda": g.mda.mean(), "t": tt, "uso": g.uso.mean(),
                      "error_perm": float(np.sqrt((g.sd_perm ** 2).sum() / REP) / len(g))})
    R = pd.DataFrame(R)
    R["p"] = 2 * norm.sf(R.t.abs())
    R["q_BH"] = np.nan
    tri = list(PER)[:3]
    for sel in (R.periodo.isin(tri) & (R.tema != PAR), (R.periodo == "2017-2026") & (R.tema != PAR)):
        p = R[sel].p.sort_values()
        q = (p * len(p) / np.arange(1, len(p) + 1))[::-1].cummin()[::-1]
        R.loc[q.index, "q_BH"] = q.clip(upper=1)
    R.to_csv(RES / "p43_mda_trienios.csv", index=False)
    yb = B.index.year
    icp = {k: {m: float(B[m][(yb >= a) & (yb <= z)].mean()) for m in MOD} for k, (a, z) in {**PER, "2017-2026": (2017, 2026)}.items()}
    est = {}
    for m in MOD:
        W = R[(R.modelo == m) & R.periodo.isin(tri) & (R.tema != PAR)].pivot(index="tema", columns="periodo", values="mda")
        est[m] = {"1-2": float(W[tri[0]].corr(W[tri[1]], method="spearman")), "2-3": float(W[tri[1]].corr(W[tri[2]], method="spearman")),
                  "1-3": float(W[tri[0]].corr(W[tri[2]], method="spearman")), "mismo_signo_3_trienios": int((np.sign(W).sum(1).abs() == 3).sum()),
                  "positivos_3": list(W.index[(W > 0).all(axis=1)]), "negativos_3": list(W.index[(W < 0).all(axis=1)])}
    c = P[P.composite.notna()].groupby("date")[TEMAS].corr(method="spearman").groupby(level=1).mean().loc[TEMAS, TEMAS]
    s = c.where(np.triu(np.ones(c.shape), 1).astype(bool)).stack()
    top = {f"{a} / {b}": round(float(x), 2) for (a, b), x in s.reindex(s.abs().sort_values(ascending=False).index)[:6].items()}
    out = {"IC_neutral": icp, "estabilidad": est, "correlaciones_mayores": top, "min_q_BH_trienios": float(R[R.periodo.isin(tri)].q_BH.min())}
    (RES / "p43_resultado.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    pd.set_option("display.width", 250)
    for k in ("mda", "t", "uso"):
        for per in [*PER, "2017-2026"]:
            W = R[R.periodo == per].pivot(index="tema", columns="modelo", values=k).loc[[*TEMAS, PAR]]
            print("\n", k, "x1000" if k == "mda" else "", per); print((W * (1000 if k == "mda" else 1)).round(1 if k != "uso" else 2).to_string())
    print(json.dumps(out, indent=0, ensure_ascii=False))
    T3 = R[R.periodo.isin(tri) & (R.tema != PAR)]
    print("celdas", len(T3), "|t|>=2:", int((T3.t.abs() >= 2).sum()), "q<0,10:", int((T3.q_BH < .1).sum()), "error permutación máx x1000", T3.error_perm.max() * 1000)
    print(R[(R.q_BH < .2)].round(4).to_string())


if __name__ == "__main__":
    main()
