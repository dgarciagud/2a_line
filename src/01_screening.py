"""Fase 1: cribado univariante de las 46 características (descubrimiento).

Para cada característica x:
  * IC de Spearman por fecha (x ya viene en rango; objetivo en rango) -> media,
    t de Newey-West (equivale a Fama-MacBeth univariante con rangos).
  * Corrección por 46 tests: BH (FDR 5%) y Bonferroni (como referencia).
  * Quintiles equiponderados: Q5-Q1 con t NW, monotonía (rho de Spearman entre
    número de quintil y retorno medio; nº de escalones en el sentido esperado).
  * Control del tamaño: ordenación doble condicional (terciles de LME x
    quintiles de x): Q5-Q1 medio y Q5-Q1 en el tercil grande.
  * Estabilidad por décadas: IC medio en 1967-76, 1977-86, 1987-96, 1997-2003.
  * Cada spread Q5-Q1 (orientado por la hipótesis) entra en el registro de
    intentos.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import CHARS, FIG, TAB, bh_adjust, load_panel, log_trial, nw_tstat, sharpe
from hypotheses import HYP

DECADES = [("1967", "1976"), ("1977", "1986"), ("1987", "1996"), ("1997", "2003")]


def ic_matrix(p: pd.DataFrame) -> pd.DataFrame:
    """IC de Spearman por fecha para todas las características (vectorizado).

    Las características vienen en rango uniforme por fecha y y_rank es el rango
    estandarizado del retorno, así que la correlación de Pearson entre ambos es
    la de Spearman.
    """
    out = {}
    for d, g in p.groupby("rdate"):
        X = g[CHARS].values.astype(float)
        X = (X - X.mean(0)) / X.std(0)
        y = g["y_rank"].values
        y = (y - y.mean()) / y.std()
        out[d] = X.T @ y / len(y)
    return pd.DataFrame(out, index=CHARS).T


def quintiles_all(p: pd.DataFrame, q: int = 5, by_size: bool = False):
    """Retorno medio por quintil (y opcionalmente por tercil de tamaño)."""
    res = {}
    qcols = {}
    # Los valores ya son rangos por fecha en [-0.5, 0.5]: el quintil es directo
    for c in CHARS:
        qcols[c] = np.clip(np.floor((p[c].values + 0.5) * q), 0, q - 1).astype(int) + 1
    if by_size:
        size_t = np.clip(np.floor((p["LME"].values + 0.5) * 3), 0, 2).astype(int)
    for c in CHARS:
        d = pd.DataFrame({"rdate": p.rdate.values, "q": qcols[c], "ret": p.ret.values})
        if by_size:
            d["s"] = size_t
            m = d.groupby(["rdate", "s", "q"]).ret.mean().unstack("q")
            res[c] = m  # índice (rdate, s)
        else:
            res[c] = d.groupby(["rdate", "q"]).ret.mean().unstack("q")
    return res


def main():
    p = load_panel("disc", cols=CHARS + ["permno", "ret", "y_rank"])
    print("panel descubrimiento", p.shape, p.rdate.min().date(), p.rdate.max().date())

    IC = ic_matrix(p)
    IC.to_parquet(TAB / "f1_ic_by_month.parquet")

    Q = quintiles_all(p)
    QS = quintiles_all(p, by_size=True)

    rows = []
    spreads = {}
    for c in CHARS:
        s_exp = HYP.loc[c, "signo_esperado"]
        m, t, pv = nw_tstat(IC[c])
        # p unilateral en el sentido esperado (bilateral si no hay prior)
        if s_exp == 0:
            p_test = pv
        else:
            p_test = pv / 2 if np.sign(m) == s_exp else 1 - pv / 2
        qm = Q[c]
        spread = qm[5] - qm[1]
        sm, st, _ = nw_tstat(spread)
        prof = qm.mean()
        mono_rho = pd.Series(prof.values).corr(pd.Series(range(1, 6)), method="spearman")
        steps = np.sign(np.diff(prof.values))
        sgn_ref = s_exp if s_exp != 0 else np.sign(sm)
        n_steps_ok = int((steps == sgn_ref).sum())

        qs = QS[c]
        sp_size = (qs[5] - qs[1]).unstack()  # rdate x tercil
        avg_size_spread = sp_size.mean(axis=1)
        ms, ts, _ = nw_tstat(avg_size_spread)
        mb, tb, _ = nw_tstat(sp_size[2])  # tercil grande

        dec = [IC[c].loc[a:b].mean() for a, b in DECADES]
        sgn_full = np.sign(m)
        n_dec_same = int(sum(np.sign(x) == sgn_full for x in dec))

        oriented = spread * (s_exp if s_exp != 0 else 1)
        spreads[c] = oriented
        rows.append({
            "char": c, "tema_jkp": HYP.loc[c, "tema_jkp"], "signo_esperado": s_exp,
            "IC_medio": m, "IC_sd": IC[c].std(), "IC_IR_anual": m / IC[c].std() * np.sqrt(12),
            "t_NW_IC": t, "p_test": p_test, "pct_meses_IC>0": (IC[c] > 0).mean(),
            "Q5-Q1_%mes": 100 * sm, "t_NW_Q5-Q1": st,
            "Sharpe_Q5-Q1_orientado": sharpe(oriented),
            "rho_monotonia": mono_rho, "escalones_ok_de_4": n_steps_ok,
            "Q5-Q1_dobleTam_%mes": 100 * ms, "t_dobleTam": ts,
            "Q5-Q1_grandes_%mes": 100 * mb, "t_grandes": tb,
            **{f"IC_{a}-{b}": x for (a, b), x in zip(DECADES, dec)},
            "decadas_mismo_signo_de_4": n_dec_same,
        })
    R = pd.DataFrame(rows).set_index("char")
    R["p_BH"] = bh_adjust(R["p_test"].values)
    R["p_Bonferroni"] = np.minimum(R["p_test"] * len(R), 1)
    sign_ok = (R.signo_esperado == 0) | (np.sign(R.IC_medio) == R.signo_esperado)
    R["signo_ok"] = sign_ok
    R["pasa_t2_signo"] = sign_ok & (R.t_NW_IC.abs() >= 2)
    R["pasa_BH"] = sign_ok & (R.p_BH < 0.05)
    R["monotona"] = (R.rho_monotonia.abs() >= 0.9) & (R.escalones_ok_de_4 >= 3)
    R["sobrevive_tamano"] = (np.sign(R["Q5-Q1_grandes_%mes"]) == np.sign(R["Q5-Q1_%mes"])) & (R.t_grandes.abs() >= 1.65)
    R["estable_decadas"] = R.decadas_mismo_signo_de_4 >= 3
    R["PASA_CRIBADO"] = R.pasa_t2_signo | R.pasa_BH
    R["contradice_hipotesis"] = (~sign_ok) & (R.t_NW_IC.abs() >= 2)
    R = R.sort_values("t_NW_IC", key=lambda s: -s.abs())
    R.to_csv(TAB / "f1_cribado_46.csv", float_format="%.4f")

    # Registro de intentos (serie del mes de retorno)
    for c, s in spreads.items():
        log_trial(f"F1_Q5Q1_{c}", "F1_cribado", s, {"orientado": int(HYP.loc[c, "signo_esperado"])})

    # Figura: retornos acumulados Q5-Q1 orientados
    fig, axes = plt.subplots(8, 6, figsize=(20, 22), sharex=True)
    for ax, c in zip(axes.flat, R.index):
        s = spreads[c]
        ax.plot(s.index, s.cumsum(), lw=1, color="#1f4e79" if R.loc[c, "PASA_CRIBADO"] else "#999999")
        ax.axhline(0, color="k", lw=0.5)
        ax.set_title(f"{c}  t={R.loc[c,'t_NW_IC']:.1f}", fontsize=9)
        ax.tick_params(labelsize=7)
    for ax in axes.flat[len(R):]:
        ax.axis("off")
    fig.suptitle("Fase 1 · Q5−Q1 acumulado (orientado según la hipótesis), 1967–2003. Azul = pasa el cribado", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(FIG / "f1_q5q1_acumulado.png", dpi=110)

    # Figura: IC medio con IC 95%
    fig, ax = plt.subplots(figsize=(10, 12))
    r = R.sort_values("IC_medio")
    se = r.IC_medio / r.t_NW_IC
    col = np.where(r.PASA_CRIBADO, "#1f4e79", np.where(r.contradice_hipotesis, "#c0392b", "#aaaaaa"))
    ax.barh(r.index, r.IC_medio, xerr=1.96 * se, color=col)
    ax.axvline(0, color="k", lw=0.6)
    ax.set_xlabel("IC de Spearman medio (barras: ±1,96·EE Newey-West)")
    ax.set_title("Fase 1 · IC medio por característica, 1967–2003\nazul: pasa (|t|≥2 con signo esperado o BH<5%); rojo: significativa contra la hipótesis")
    fig.tight_layout()
    fig.savefig(FIG / "f1_ic_medio.png", dpi=120)

    cols = ["tema_jkp", "signo_esperado", "IC_medio", "t_NW_IC", "p_BH", "Q5-Q1_%mes", "t_NW_Q5-Q1",
            "rho_monotonia", "t_grandes", "decadas_mismo_signo_de_4", "PASA_CRIBADO", "contradice_hipotesis"]
    with pd.option_context("display.width", 250, "display.max_rows", 60):
        print(R[cols].round(3))
    print("Pasan:", R.PASA_CRIBADO.sum(), "| BH:", R.pasa_BH.sum(), "| contradicen:", R.contradice_hipotesis.sum())


if __name__ == "__main__":
    main()
