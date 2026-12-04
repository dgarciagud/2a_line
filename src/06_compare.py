"""Comparación con factores conocidos (entregables de IC y Sharpe de 2.A).

Periodos: OOS de descubrimiento (1977-2003) y holdout (2004-2016).
  * IC medio y estabilidad: modelos vs. características conocidas del propio
    panel (beta de mercado, tamaño, value, momentum, rentabilidad, inversión,
    reversión): media, t NW, ICIR, % meses > 0, % ventanas de 36 m con IC > 0.
  * Sharpe: long-short del modelo vs. Mkt-RF (proxy del S&P 500: mercado CRSP
    ponderado), FF5 + UMD + reversión, AQR (QMJ, BAB, HML-Devil), los 13 temas
    JKP (EE. UU., VW) y la distribución de las señales publicadas de
    Chen-Zimmermann.
  * "Batir al mercado": pata larga (decil superior) en exceso vs. Mkt-RF y
    mercado + overlay long-short.
  * Test de Ledoit-Wolf (2008) de diferencia de Sharpe (delta-método HAC).
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import FIG, PROC, TAB, nw_lags, nw_ols, nw_tstat, sharpe
from wf import max_dd

PERIODS = {"OOS descubrimiento 1977-2003": ("1977-01-01", "2003-12-31"),
           "Holdout 2004-2016": ("2004-01-01", "2016-12-31")}
KNOWN_CHARS = {"MktBeta": ("Beta de mercado", -1), "LME": ("Tamaño", -1), "BEME": ("Value (B/M)", +1),
               "r12_2": ("Momentum 12-2", +1), "OP": ("Rentabilidad operativa", +1),
               "Investment": ("Inversión", -1), "ST_REV": ("Reversión 1 mes", -1), "SUV": ("SUV", +1)}


def ledoit_wolf(r1: pd.Series, r2: pd.Series) -> dict:
    d = pd.concat([r1, r2], axis=1, join="inner").dropna().values
    T = len(d)
    mu = d.mean(0)
    g = (d ** 2).mean(0)
    sr = mu / np.sqrt(g - mu ** 2)
    Y = np.column_stack([d[:, 0] - mu[0], d[:, 1] - mu[1], d[:, 0] ** 2 - g[0], d[:, 1] ** 2 - g[1]])
    L = nw_lags(T)
    Psi = Y.T @ Y / T
    for l in range(1, L + 1):
        G = Y[l:].T @ Y[:-l] / T
        Psi += (1 - l / (L + 1)) * (G + G.T)
    v = g - mu ** 2
    grad = np.array([g[0] / v[0] ** 1.5, -g[1] / v[1] ** 1.5, -mu[0] / (2 * v[0] ** 1.5), mu[1] / (2 * v[1] ** 1.5)])
    se = np.sqrt(grad @ Psi @ grad / T)
    z = (sr[0] - sr[1]) / se
    from scipy import stats
    return {"ΔSR_anual": (sr[0] - sr[1]) * np.sqrt(12), "z": z, "p": 2 * (1 - stats.norm.cdf(abs(z))), "T": T}


def ic_stats(ic: pd.Series) -> dict:
    m, t, _ = nw_tstat(ic)
    roll = ic.rolling(36).mean().dropna()
    return {"IC_medio": m, "t_NW": t, "IC_sd": ic.std(), "ICIR_anual": m / ic.std() * np.sqrt(12),
            "pct_meses_IC>0": (ic > 0).mean(), "pct_ventanas36m_IC>0": (roll > 0).mean()}


def ret_stats(r: pd.Series) -> dict:
    r = r.dropna()
    m, t, _ = nw_tstat(r)
    return {"media_%mes": 100 * m, "t_NW": t, "vol_anual_%": 100 * r.std() * np.sqrt(12),
            "Sharpe_anual": sharpe(r), "max_drawdown_%": 100 * max_dd(r), "T": len(r)}


def main():
    primary = None
    H = pd.read_csv(TAB / "f5_holdout.csv", index_col=0) if (TAB / "f5_holdout.csv").exists() else None
    if H is not None and "PRINCIPAL" in H:
        primary = H.index[H.PRINCIPAL.astype(bool)][0]
    key_of = {"1 FM-Lewellen (compuestos)": "comp_fm", "2 OLS agrupada (compuestos)": "comp_wols",
              "3 Ridge (compuestos)": "comp_ridge", "4 LightGBM (compuestos)": "comp_lgbm",
              "Random forest (compuestos)": "comp_rf", "EBM (compuestos)": "comp_ebm",
              "Ridge (46 características)": "char46_ridge", "LightGBM (46 características)": "char46_lgbm"}
    pk = key_of.get(primary, "comp_ridge")
    print("Modelo principal:", primary, pk)

    # Series del modelo: OOS descubrimiento + holdout
    def model_series(key):
        a = pd.read_parquet(PROC / f"oos_{key}.parquet")
        b = pd.read_parquet(PROC / f"hold_{key}.parquet") if (PROC / f"hold_{key}.parquet").exists() else None
        return pd.concat([a, b]) if b is not None else a

    gates = json.load(open(PROC / "ebm_gate.json"))
    key_of["OLS agrupada (46 características)"] = "char46_wols"
    key_of["EBM (46 características)"] = "char46_ebm"
    for pref, lab in [("comp", "EBM (compuestos)"), ("char46", "EBM (46 características)")]:
        if not gates.get(pref, {}).get("usar_EBM", False):
            key_of.pop(lab)
    models = {lab: model_series(k) for lab, k in key_of.items() if (PROC / f"oos_{k}.parquet").exists()}

    # IC de características conocidas en el panel
    IC1 = pd.read_parquet(TAB / "f1_ic_by_month.parquet")  # descubrimiento
    from common import CHARS, load_panel
    ph = load_panel("hold", cols=list(KNOWN_CHARS) + ["y_rank"])
    ICh = {}
    for d, g in ph.groupby("rdate"):
        ICh[d] = {c: np.corrcoef(g[c], g.y_rank)[0, 1] for c in KNOWN_CHARS}
    ICh = pd.DataFrame(ICh).T
    IC_known = pd.concat([IC1[list(KNOWN_CHARS)], ICh])

    rows_ic, rows_sr, rows_lw = [], [], []
    F = pd.read_parquet(PROC / "factors_ff.parquet")
    A = pd.read_parquet(PROC / "factors_aqr.parquet")
    J = pd.read_parquet(PROC / "jkp_themes.parquet")
    CZ = pd.read_parquet(PROC / "cz_ls.parquet")
    for per, (a, b) in PERIODS.items():
        for lab, s in models.items():
            ic = s.ic.loc[a:b]
            if len(ic) == 0:
                continue
            rows_ic.append({"periodo": per, "señal": "MODELO · " + lab, **ic_stats(ic)})
        for c, (lab, sg) in KNOWN_CHARS.items():
            rows_ic.append({"periodo": per, "señal": f"{lab} ({c}, orientada {'+' if sg > 0 else '−'})",
                            **ic_stats(sg * IC_known[c].loc[a:b])})
        # Sharpe
        series = {f"MODELO · {lab} (LS neto)": s.net for lab, s in models.items()}
        series[f"MODELO · {primary} pata larga − RF"] = None
        bench = {"Mercado Mkt-RF (proxy S&P 500)": F["Mkt-RF"], "SMB": F.SMB, "HML": F.HML, "RMW": F.RMW,
                 "CMA": F.CMA, "UMD (momentum)": F.UMD, "ST_Rev (reversión)": F.ST_Rev,
                 "AQR QMJ (calidad)": A.QMJ, "AQR BAB (beta baja)": A.BAB, "AQR HML-Devil": A.HML_Devil}
        bench.update({f"JKP tema: {c}": J[c] for c in J.columns})
        ps = models.get(primary)
        if ps is not None:
            series[f"MODELO · {primary} pata larga − RF"] = ps["long"] - F.RF.reindex(ps.index)
            series[f"Mercado + overlay LS ({primary})"] = F["Mkt-RF"].reindex(ps.index) + ps.net
        for lab, r in {**series, **bench}.items():
            if r is None:
                continue
            rr = r.loc[a:b].dropna()
            if len(rr) < 24:
                continue
            rows_sr.append({"periodo": per, "serie": lab, **ret_stats(rr)})
        czp = CZ.loc[a:b].dropna(axis=1, thresh=int(0.9 * len(CZ.loc[a:b])))
        czs = czp.apply(sharpe)
        if ps is not None:
            srm = sharpe(ps.net.loc[a:b])
            rows_sr.append({"periodo": per, "serie": f"Chen-Zimmermann: {len(czs)} señales publicadas (mediana)",
                            "Sharpe_anual": czs.median(), "T": len(czp)})
            rows_sr.append({"periodo": per, "serie": "Chen-Zimmermann: percentil 90",
                            "Sharpe_anual": czs.quantile(0.9), "T": len(czp)})
            rows_sr.append({"periodo": per, "serie": f"% señales CZ con Sharpe < modelo principal",
                            "Sharpe_anual": (czs < srm).mean(), "T": len(czp)})
            for mlab in [primary, "LightGBM (46 características)"]:
                if mlab not in models:
                    continue
                for lab, r in bench.items():
                    lw = ledoit_wolf(models[mlab].net.loc[a:b], r.loc[a:b])
                    rows_lw.append({"periodo": per, "modelo": mlab, "frente_a": lab, **lw})
            # alfa CAPM de la pata larga
            d = pd.concat([series[f"MODELO · {primary} pata larga − RF"].loc[a:b].rename("y"),
                           F["Mkt-RF"].loc[a:b]], axis=1).dropna()
            rcap = nw_ols(d.y, d[["Mkt-RF"]])
            rows_sr.append({"periodo": per, "serie": f"Pata larga: alfa CAPM %mes (t)",
                            "media_%mes": 100 * rcap.params["const"], "t_NW": rcap.tvalues["const"],
                            "Sharpe_anual": np.nan, "T": int(rcap.nobs)})
    TI = pd.DataFrame(rows_ic)
    TS = pd.DataFrame(rows_sr)
    TL = pd.DataFrame(rows_lw)
    TI.to_csv(TAB / "f6_comparacion_IC.csv", index=False, float_format="%.4f")
    TS.to_csv(TAB / "f6_comparacion_Sharpe.csv", index=False, float_format="%.4f")
    TL.to_csv(TAB / "f6_ledoit_wolf.csv", index=False, float_format="%.4f")
    with pd.option_context("display.width", 250, "display.max_rows", 200):
        print(TI.round(3).to_string()); print(TS.round(3).to_string()); print(TL.round(3).to_string())

    # Figura: Sharpe en ambos periodos
    keep = [s for s in TS.serie.unique() if s.startswith("MODELO") or s.startswith("Mercado") or
            s in ("UMD (momentum)", "HML", "RMW", "AQR QMJ (calidad)", "AQR BAB (beta baja)", "ST_Rev (reversión)")]
    P = TS[TS.serie.isin(keep)].pivot_table(index="serie", columns="periodo", values="Sharpe_anual")
    P = P.sort_values(list(PERIODS)[0])
    ax = P.plot.barh(figsize=(10, 8), color=["#1f4e79", "#e0a040"])
    ax.axvline(0, color="k", lw=.5); ax.set_xlabel("Sharpe anualizado")
    ax.set_title("Sharpe: modelos (LS neto de 10 pb) vs. factores conocidos")
    plt.tight_layout(); plt.savefig(FIG / "f6_sharpe_comparado.png", dpi=120)


if __name__ == "__main__":
    main()
