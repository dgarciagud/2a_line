"""Piloto · paso 41 (diagnóstico descriptivo, sin regla de decisión): ¿dónde se pierde la ventaja de la amplitud?

Para los modelos M0-M4 (p39) y las variantes de p40: IC de Spearman y Sharpe de L1 (100/100 a igual peso, bruto) por fold anual
del walk-forward, con la puntuación tal cual y neutralizada: residuo por fecha de una regresión sobre dummies de sector FF12 y beta.
IC neutral = puntuación neutralizada frente a rentabilidad neutralizada con los mismos controles.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
sys.path.insert(0, str(ROOT / "src"))
import p39_escalera as p39  # noqa: E402
import p40_amplio as pa  # noqa: E402
import p40_osap_precio as p40  # noqa: E402

p32, p28 = p39.p32, p39.p28


def residuo(v, sector, beta, dummies=True, con_beta=True):
    """Residuo MCO de v sobre dummies de sector y/o beta (una fecha). Beta ausente = mediana de la fecha."""
    m = np.isfinite(v)
    out = np.full(len(v), np.nan)
    if m.sum() < 50:
        return out
    X = pd.get_dummies(sector[m]).values.astype(float) if dummies else np.ones((m.sum(), 1))
    if con_beta:
        b = np.where(np.isfinite(beta), beta, np.nanmedian(beta))[m]
        X = np.column_stack([X, b])
    out[m] = v[m] - X @ np.linalg.lstsq(X, v[m], rcond=None)[0]
    return out


def cartera(s, r, n=100):
    m = np.isfinite(s) & np.isfinite(r)
    ix = np.flatnonzero(m)
    o = ix[np.argsort(s[ix], kind="stable")]
    return o[-n:], o[:n]


def main():
    P, PL = p39.cargar("P"), p39.cargar("PL")
    pred, _, _ = p39.walk_forward(P, PL)
    S = p40.panel_senales()
    Dv = pa.definicion()
    sc = P[["ticker", "date", "hold", "ret", "beta"]].copy()
    sc["M0"] = P.composite
    for m in ("M1", "M2", "M3", "M4"):
        sc[m] = pred[m]
    ext = []
    for nom, x, A, PX, sector, f in p39.segmentos():
        x = x.merge(S[S.seg == nom].drop(columns="seg"), on=["ticker", "date"], how="left").reset_index(drop=True)
        e = x[["ticker", "date", "sector"]].copy()
        for v, D in Dv.items():
            if D is not None:
                e[v] = pa.puntua(x, D)[0].composite.values
        ext.append(e)
    sc = sc.merge(pd.concat(ext, ignore_index=True), on=["ticker", "date"], how="left", validate="1:1")
    sc["sector"] = sc.sector.fillna("Other").astype(str)
    cols = ["M0", "M1", "M2", "M3", "M4", "AMPLIO", "AMPLIO_LENTO", "SOLO_NUEVAS"]
    filas = []
    for h, g in sc.groupby("hold"):
        sec, b, r = g.sector.values, g.beta.values.astype(float), g.ret.values.astype(float)
        rn = residuo(r, sec, b)
        dum = pd.get_dummies(sec).values.astype(float)
        bb = np.where(np.isfinite(b), b, np.nanmedian(b))
        for c in cols:
            s = g[c].values.astype(float)
            if np.isfinite(s).sum() < 250:
                continue
            forma = {"bruta": s, "sector": residuo(s, sec, b, True, False), "beta": residuo(s, sec, b, False, True), "neutral": residuo(s, sec, b)}
            fila = {"hold": h, "senal": c, "corr_con_beta": pd.Series(s).corr(pd.Series(bb), method="spearman"),
                    "IC_bruto": pd.Series(s).corr(pd.Series(r), method="spearman"),
                    "IC_neutral": pd.Series(forma["neutral"]).corr(pd.Series(rn), method="spearman")}
            for k, z in forma.items():
                L, C = cartera(z, r)
                fila[f"L1_{k}"] = .5 * (r[L].mean() - r[C].mean())
                fila[f"beta_{k}"] = .5 * (bb[L].mean() - bb[C].mean())
                fila[f"sector_{k}"] = .5 * np.abs(dum[L].mean(0) - dum[C].mean(0)).sum()
            filas.append(fila)
    T = pd.DataFrame(filas)
    T["anio"] = T.hold.dt.year
    T.to_csv(RES / "p41_mensual.csv", index=False)
    sh = lambda v: float(v.mean() / v.std() * 12 ** .5)  # noqa: E731
    R = {}
    for per, ini in (("OOS_2017_2026", 2017), ("completo_2012_2026", 2012)):
        for c in cols:
            t = T[(T.senal == c) & (T.anio >= ini)].set_index("hold")
            if per.startswith("completo") and c in ("M1", "M2", "M3", "M4"):
                continue
            R.setdefault(per, {})[c] = {"meses": len(t), "IC_bruto": float(t.IC_bruto.mean()), "t_IC_bruto": float(p28.nw_t(t.IC_bruto.values)),
                                        "IC_neutral": float(t.IC_neutral.mean()), "t_IC_neutral": float(p28.nw_t(t.IC_neutral.values)),
                                        **{f"SR_L1_{k}": sh(t[f"L1_{k}"]) for k in ("bruta", "sector", "beta", "neutral")},
                                        **{f"vol_L1_{k}": float(t[f"L1_{k}"].std() * 12 ** .5) for k in ("bruta", "neutral")},
                                        **{f"ret_L1_{k}": float(t[f"L1_{k}"].mean() * 12) for k in ("bruta", "neutral")},
                                        "beta_bruta_media": float(t.beta_bruta.mean()), "beta_bruta_abs": float(t.beta_bruta.abs().mean()),
                                        "beta_neutral_abs": float(t.beta_neutral.abs().mean()), "sector_bruta": float(t.sector_bruta.mean()),
                                        "sector_neutral": float(t.sector_neutral.mean())}
    F = {}
    for c in cols:
        t = T[(T.senal == c) & (T.anio >= 2017)]
        F[c] = {int(y): {"meses": len(g), "IC_bruto": float(g.IC_bruto.mean()), "IC_neutral": float(g.IC_neutral.mean()),
                         "SR_L1_bruta": sh(g.L1_bruta), "SR_L1_neutral": sh(g.L1_neutral)} for y, g in t.groupby("anio")}
    a, b = pd.read_csv(RES / "p39_series_netas.csv", index_col=0), pd.read_csv(RES / "p40_series_netas.csv", index_col=0)
    for d, mp in ((a, {m: f"TODOS_{m}" for m in ("M0", "M1", "M2", "M3", "M4")}), (b, {v: f"TODOS_{v}" for v in ("AMPLIO", "AMPLIO_LENTO", "SOLO_NUEVAS")})):
        an = pd.PeriodIndex(d.index, freq="M").year
        for c, k in mp.items():
            for y in F[c]:
                F[c][y]["SR_L3_neto"] = sh(d[k][an == y].dropna())
    # diferencias frente a M0 (misma forma): Memmel no; t NW de la diferencia con volatilidad igualada
    dif = {}
    for per, ini in (("OOS_2017_2026", 2017), ("completo_2012_2026", 2012)):
        for k in ("bruta", "neutral"):
            W = T[T.anio >= ini].pivot(index="hold", columns="senal", values=f"L1_{k}")
            for c in ("AMPLIO", "AMPLIO_LENTO", "SOLO_NUEVAS"):
                j = W[[c, "M0"]].dropna()
                z = j[c] * j.M0.std() / j[c].std() - j.M0
                dif.setdefault(per, {}).setdefault(k, {})[c] = {"dif_SR": sh(j[c]) - sh(j.M0), "t_NW6": float(p28.nw_t(z.values)), "corr": float(j.corr().iloc[0, 1])}
    out = {"periodos": R, "folds": F, "dif_vs_M0_L1": dif}
    (RES / "p41_resultado.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    pd.set_option("display.width", 250)
    for per in R:
        print("\n==", per)
        print(pd.DataFrame(R[per]).T.round(3).to_string())
    for k in ("IC_bruto", "IC_neutral", "SR_L1_bruta", "SR_L1_neutral", "SR_L3_neto"):
        print("\n==", k)
        print(pd.DataFrame({c: {y: v[k] for y, v in F[c].items()} for c in cols}).round(3 if "IC" in k else 2).to_string())
    print(json.dumps(dif, indent=0))


if __name__ == "__main__":
    main()
