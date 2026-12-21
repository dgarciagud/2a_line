"""p23 — Análisis por compuesto de familia con las mejoras de p22.

Para cada una de las 7 familias de p22 (valor, rentabilidad, inversión, momentum,
reversión, riesgo bajo, liquidez):
  - compuesto bruto (media de rangos con signo, sin limpiar) y limpio (residuo de beta,
    tamaño, industria, volatilidad y, salvo valor/momentum, valor y momentum);
  - cartera con la construcción de p22 (proporcional a la puntuación, neutral a sector
    FF12 y a beta Vasicek, bruto 2, máx. 2 %, banda 0,25 pp) en el universo B;
  - costes de Darwinex Zero: 0,02 $/acción + 3 pb de half-spread, sin swaps;
  - Sharpe neto 2018-21 y 2022-26, alfa FF5+UMD+BAB (HAC 3) 2018-01..2026-09,
    IC limpio CPZ 1967-2016 (500 mayores) con su t;
  - pruebas múltiples: Benjamini-Hochberg sobre los 7 alfas limpios, umbral HLZ t > 3.
Diagnóstico (sin carteras): IC limpio de cada característica miembro en CPZ y en el S&P.

Regla de lectura preregistrada (results/p23_preregistro.json, antes de ejecutar).
"""
import importlib
import json
import sys
from pathlib import Path

sys.path.insert(0, "/home/user/tfm_2a/src")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

from hypotheses import HYP

p22 = importlib.import_module("p22_integrado")
FAM, FAMS = p22.FAM, p22.FAMS
RES, FIG, OUT, BASE = p22.RES, p22.FIG, p22.OUT, p22.BASE


def preregister():
    f = RES / "p23_preregistro.json"
    if f.exists():
        return
    f.write_text(json.dumps({
        "fecha": "2026-12-14",
        "unidad": "compuesto de cada una de las 7 familias de p22 (bruto y limpio)",
        "aviso": "2017-2026 ya visto; con 7 pruebas el Sharpe máximo esperado por azar en 10 años es ~0,6",
        "candidata_si": [
            "(a) IC limpio CPZ 1967-2016 (500 mayores) con t > 2",
            "(b) en el S&P 2017-2026, versión limpia: mismo signo y alfa FF5+UMD+BAB 2018-01..2026-09 "
            "con q de Benjamini-Hochberg < 0,10 sobre las 7 familias (se informa también t > 3 de HLZ)"],
        "uso": "una candidata no pasa a operar: solo informa la revisión de familias, que se prueba en la simulación desde 2027",
        "costes": "0,02 $/acción + 3 pb half-spread, sin swaps (Darwinex Zero)",
    }, indent=1, ensure_ascii=False))


def one_hot(fa):
    return pd.DataFrame([[1.0 if f == fa else 0.0 for f in FAMS]], columns=FAMS,
                        index=[pd.Timestamp("2016-12-31")])


def alpha(s, F):
    y = s.loc["2018":"2026-09"].dropna()
    X = F.reindex(y.index).dropna()
    y = y.loc[X.index]
    r = sm.OLS(y, sm.add_constant(X)).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
    return 1200 * r.params["const"], r.tvalues["const"], r.pvalues["const"], r.params.drop("const")


def resid_one(y, ctrl, ind, F, fam):
    X = ctrl.copy()
    if fam == "riesgo_bajo":
        X = X.drop(columns=["vol"])
    if fam not in ("valor", "momentum"):
        X = X.assign(val=F["valor"], mom=F["momentum"])
    if fam == "liquidez":
        X = X.drop(columns=["size"])
    Z = pd.concat([y, X], axis=1)
    Z = Z - Z.groupby(ind.values).transform("mean").values
    b, *_ = np.linalg.lstsq(Z.iloc[:, 1:].values, Z.iloc[:, 0].values, rcond=None)
    return pd.Series(Z.iloc[:, 0].values - Z.iloc[:, 1:].values @ b, index=y.index)


def member_ic_month(g, F, ctrl, ind):
    out = {}
    r = g["ret"].rank()
    for fa, cs in FAM.items():
        for c in cs:
            if c not in g or g[c].notna().sum() < 50:
                continue
            y = p22.zs((p22.crank(g[c]) * (HYP.loc[c, "signo_esperado"] or 1)).fillna(0))
            out[(fa, c)] = resid_one(y, ctrl, ind, F, fa).corr(r, method="spearman")
    return out


def members_cpz():
    f = OUT / "cpz_miembros.parquet"
    if f.exists():
        return pd.read_parquet(f)
    cols = sorted({c for cs in FAM.values() for c in cs} | {"Beta", "LME"})
    D = pd.read_parquet(BASE / "panel.parquet", columns=["date", "permno", "ret"] + cols)
    S = pd.read_parquet(BASE / "sectors.parquet", columns=["date", "permno", "ind49"])
    D = D.merge(S, on=["date", "permno"], how="left")
    rows = {}
    for dt, g in D.groupby("date"):
        g = g[g.LME >= g.LME.nlargest(500).min()].dropna(subset=["ret"]).set_index("permno")
        F = p22.family_scores(g)
        ctrl = pd.DataFrame({"beta": p22.crank(g.Beta).fillna(0), "size": p22.crank(g.LME).fillna(0),
                             "vol": p22.crank(g.Variance).fillna(0)})
        rows[dt] = member_ic_month(g, F, ctrl, g.ind49.fillna("Other"))
    R = pd.DataFrame(rows).T
    R.columns = [f"{a}|{b}" for a, b in R.columns]
    R.to_parquet(f)
    return R


def tt(x):
    x = x.dropna()
    return x.mean() / x.std() * np.sqrt(len(x)) if len(x) > 2 else np.nan


def main():
    preregister()
    D = p22.build_panel()
    C = p22.prior_cpz()
    Fac = p22.factors()
    Sfam, sig = p22.sp_signals(D, "U_B")
    sig_raw = {dt: (F, F, g) for dt, (Sx, F, g) in sig.items()}

    rows, series = [], {}
    for fa in FAMS:
        W = one_hot(fa)
        cp = C[(C.fam == fa) & (C.date <= "2016-12-31")].ic
        sp_ic = Sfam[Sfam.fam == fa].set_index("date").ic
        for ver, sg in (("limpia", sig), ("bruta", sig_raw)):
            R, _ = p22.run_portfolio(sg, Sfam, W)
            s = R.neto
            series[(fa, ver)] = s
            a, ta, pa, b = alpha(s, Fac)
            rows.append({"familia": fa, "version": ver,
                         "IC_CPZ_67_16": cp.mean() if ver == "limpia" else np.nan,
                         "t_IC_CPZ": tt(cp) if ver == "limpia" else np.nan,
                         "IC_SP_17_26": sp_ic.mean() if ver == "limpia" else np.nan,
                         "t_IC_SP": tt(sp_ic) if ver == "limpia" else np.nan,
                         "Sh_18_21": p22.sh(s.loc["2018":"2021"]), "Sh_22_26": p22.sh(s.loc["2022":"2026-11"]),
                         "Sh_18_26": p22.sh(s.loc["2018":"2026-11"]), "t_18_26": tt(s.loc["2018":"2026-11"]),
                         "alfa_anual_%": a, "t_alfa": ta, "p_alfa": pa,
                         **{f"b_{k}": v for k, v in b.items()},
                         "rotacion_mes": R.rotacion.loc["2018":].mean(), "coste_anual_%": 1200 * R.coste.loc["2018":].mean(),
                         "max_caida_22_26_%": p22.profile(s.loc["2022":"2026-11"])["max_caida_%"]})
    T = pd.DataFrame(rows)
    L = T.version == "limpia"
    T.loc[L, "q_BH"] = multipletests(T.loc[L, "p_alfa"], method="fdr_bh")[1]
    T["HLZ_t>3"] = T.t_alfa.abs() > 3
    same = np.sign(T.IC_CPZ_67_16) == np.sign(T["alfa_anual_%"])
    T["candidata"] = L & (T.t_IC_CPZ > 2) & same & (T.q_BH < 0.10)
    T.to_csv(RES / "p23_familias.csv", index=False, float_format="%.4f")
    cols = ["familia", "version", "IC_CPZ_67_16", "t_IC_CPZ", "IC_SP_17_26", "t_IC_SP", "Sh_18_21", "Sh_22_26",
            "t_18_26", "alfa_anual_%", "t_alfa", "q_BH", "rotacion_mes", "coste_anual_%", "max_caida_22_26_%", "candidata"]
    with pd.option_context("display.width", 250):
        print(T[cols].round(3).to_string(index=False))
        print(T[["familia", "version"] + [c for c in T if c.startswith("b_")]].round(2).to_string(index=False))
    pd.DataFrame({f"{a}_{b}": s for (a, b), s in series.items()}).to_parquet(OUT / "p23_series.parquet")

    # diagnóstico por miembro
    Mc = members_cpz()
    ffd = pd.read_parquet(p22.EXT / "ff_daily.parquet")
    smd = ffd.mkt.rolling(252).std().resample("ME").last()
    rows_m = {}
    for dt, (Sx, F, g) in sig.items():
        gr = g.dropna(subset=["ret"])
        ctrl = pd.DataFrame({"beta": p22.crank(gr.beta_s), "size": p22.crank(gr.ME).fillna(0),
                             "vol": p22.crank(gr.Variance).fillna(0)})
        rows_m[dt] = member_ic_month(gr, F.loc[gr.index], ctrl, p22.industry(gr))
    Ms = pd.DataFrame(rows_m).T
    Ms.columns = [f"{a}|{b}" for a, b in Ms.columns]
    M = pd.DataFrame({"IC_CPZ": Mc.loc[:"2016"].mean(), "t_CPZ": Mc.loc[:"2016"].apply(tt),
                      "IC_SP": Ms.mean(), "t_SP": Ms.apply(tt),
                      "IC_SP_18_21": Ms.loc["2018":"2021"].mean(), "IC_SP_22_26": Ms.loc["2022":].mean()})
    M.index = pd.MultiIndex.from_tuples([tuple(i.split("|")) for i in M.index], names=["familia", "char"])
    M = M.sort_index()
    M.to_csv(RES / "p23_miembros.csv", float_format="%.4f")
    print(M.round(4).to_string())

    # figura
    fig, ax = plt.subplots(2, 4, figsize=(15, 6.5), sharex=True)
    for i, fa in enumerate(FAMS):
        a = ax.flat[i]
        for ver, col in (("limpia", "C0"), ("bruta", "C7")):
            s = series[(fa, ver)].loc["2017":"2026-11"].fillna(0)
            a.plot((1 + s).cumprod(), color=col, label=ver)
        a.axvline(pd.Timestamp("2022-01-01"), color="grey", ls="--", lw=0.7)
        r = T[(T.familia == fa) & L].iloc[0]
        a.set_title(f"{fa}  α {r['alfa_anual_%']:.1f} % (t {r.t_alfa:.1f})", fontsize=9)
        a.tick_params(labelsize=7)
    ax.flat[0].legend(fontsize=7)
    ax.flat[-1].axis("off")
    fig.suptitle("Compuestos por familia, universo Darwinex, neto de costes Zero (1 = ene-2017)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "p23_familias.png", dpi=130)


if __name__ == "__main__":
    main()
