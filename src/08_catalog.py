"""Catálogo final de factores (entregable 2.A).

1. Spanning por cluster: cartera long-short por deciles del compuesto de cada
   cluster superviviente (equiponderada, neta de 10 pb), regresión sobre
   FF5 + UMD en el descubrimiento (1967-2003) y en el holdout (2004-2016).
   Factor nuevo: alfa con t >= 3 (umbral de la guía).
2. Catálogo de las 46 características: decisión y motivo combinando cribado
   (F1), cluster y MDA (F2), robustez SHAP (F4) y signo en el holdout (F5).
"""
import json

import numpy as np
import pandas as pd

from common import CHARS, PROC, TAB, nw_tstat, sharpe
from hypotheses import HYP
from wf import decile_ls, ic_series, spanning

cl = json.load(open(PROC / "clusters.json"))
comp = pd.read_parquet(PROC / "composites.parquet").sort_values(["rdate", "permno"]).reset_index(drop=True)
rows = []
for per, (a, b) in {"descubrimiento 1967-2003": ("1967-01-01", "2003-12-31"),
                    "holdout 2004-2016": ("2004-01-01", "2016-12-31")}.items():
    d = comp[(comp.rdate >= a) & (comp.rdate <= b)].reset_index(drop=True)
    for k in cl["survivors"]:
        pr = d[k].astype(float)
        ls = decile_ls(d, pr)
        ic = ic_series(d, pr)
        sp = spanning(ls.net)
        rows.append({"periodo": per, "cluster": k, "miembros": ", ".join(cl["clusters"][k]),
                     "IC_medio": ic.mean(), "t_IC": nw_tstat(ic)[1],
                     "LS_neto_%mes": 100 * ls.net.mean(), "Sharpe_neto": sharpe(ls.net),
                     "alfa_FF5UMD_%mes": sp["alpha_%mes"], "t_alfa": sp["t_alpha"], "R2": sp["R2"],
                     "b_UMD": sp["b_UMD"], "b_RMW": sp["b_RMW"], "b_HML": sp["b_HML"],
                     "factor_nuevo(t_alfa>=3)": sp["t_alpha"] >= 3})
SP = pd.DataFrame(rows)
SP.to_csv(TAB / "f8_spanning_por_cluster.csv", index=False, float_format="%.4f")
with pd.option_context("display.width", 250):
    print(SP.round(3).to_string())

# ---------------- Catálogo de las 46 ----------------
F1 = pd.read_csv(TAB / "f1_cribado_46.csv", index_col=0)
F2 = pd.read_csv(TAB / "f2_clusters_mda.csv", index_col=0)
S46 = pd.read_csv(TAB / "f4_shap_estabilidad_char46.csv", index_col=0)
H = pd.read_csv(TAB / "f5_shap_holdout_check.csv", index_col=0)
memb = {c: k for k, m in cl["clusters"].items() for c in m}
spd = SP[SP.periodo.str.startswith("desc")].set_index("cluster")
sph = SP[SP.periodo.str.startswith("hold")].set_index("cluster")
out = []
for c in CHARS:
    k = memb.get(c)
    passes = bool(F1.loc[c, "PASA_CRIBADO"])
    surv = k in cl["survivors"] if k else False
    rob = bool(S46.loc[c, "ROBUSTO"])
    keep_h = bool(H.loc[c, "mantiene_signo"])
    if not passes and not rob:
        dec = "Descartada"
        why = ("contradice la hipótesis (significativa con signo opuesto)" if F1.loc[c, "contradice_hipotesis"]
               else f"no significativa en el cribado (t={F1.loc[c,'t_NW_IC']:.1f})") + "; SHAP no robusto"
    elif not passes and rob:
        dec = "Condicional (solo multivariante)"
        why = f"no pasa el cribado univariante (t={F1.loc[c,'t_NW_IC']:.1f}) pero su efecto SHAP es estable en los 6 subperiodos" + \
              ("; mantiene el signo en el holdout" if keep_h else "; PIERDE el signo en el holdout")
    elif passes and not surv:
        dec = "Redundante / sin valor incremental"
        why = f"pasa el cribado pero su cluster ({k}) no supera el clustered MDA frente a las sombras"
    elif surv and rob and keep_h:
        dec = "ROBUSTA"
        why = f"cribado, cluster {k} superviviente, SHAP estable (signo y monotonía 6/6) y mismo signo en el holdout"
    elif surv and rob:
        dec = "Robusta en descubrimiento, no confirmada"
        why = "SHAP estable en descubrimiento pero cambia de signo en el holdout"
    else:
        dec = "Superviviente vía cluster (redundante individualmente)"
        why = f"su cluster {k} aporta, pero individualmente su SHAP no es estable (monótono en " \
              f"{int(S46.loc[c,'subperiodos_monotonos(|rho|>=0.9)'])}/6 subperiodos)"
    out.append({"char": c, "descripcion": HYP.loc[c, "descripcion"], "tema_jkp": HYP.loc[c, "tema_jkp"],
                "signo_hip": HYP.loc[c, "signo_esperado"], "IC_F1": F1.loc[c, "IC_medio"], "t_F1": F1.loc[c, "t_NW_IC"],
                "p_BH": F1.loc[c, "p_BH"], "pasa_cribado": passes, "cluster": k or "-",
                "cluster_sobrevive_MDA": surv, "SHAP_signo": S46.loc[c, "signo_global"],
                "SHAP_robusto_6sp": rob, "signo_holdout_ok": keep_h,
                "alfa_cluster_desc_t": spd.loc[k, "t_alfa"] if k in spd.index else np.nan,
                "alfa_cluster_hold_t": sph.loc[k, "t_alfa"] if k in sph.index else np.nan,
                "DECISION": dec, "motivo": why})
CAT = pd.DataFrame(out).set_index("char")
order = {"ROBUSTA": 0, "Condicional (solo multivariante)": 1, "Robusta en descubrimiento, no confirmada": 2,
         "Superviviente vía cluster (redundante individualmente)": 3, "Redundante / sin valor incremental": 4, "Descartada": 5}
CAT = CAT.sort_values(["DECISION", "t_F1"], key=lambda s: s.map(order) if s.name == "DECISION" else -s.abs())
CAT.to_csv(TAB / "f8_catalogo_46.csv", float_format="%.4f")
print(CAT.DECISION.value_counts())
print(CAT[["cluster", "t_F1", "SHAP_robusto_6sp", "signo_holdout_ok", "DECISION"]].to_string())
