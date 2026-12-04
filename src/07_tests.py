"""Tests de integridad (apartado 7 de la guía).

1. Alineación temporal: `ret` de la fila t reaparece como ST_REV en t+1.
2. Anti look-ahead: se recortan los datos en una fecha d, se recalcula y se
   comprueba que todo lo anterior a d sale idéntico:
   a) compuestos de cluster, b) variables de régimen (z expansivo),
   c) predicciones walk-forward (ridge y FM) de los años anteriores a d.
3. Ningún mes de retorno del descubrimiento cae en el holdout.
"""
import importlib
import json

import numpy as np
import pandas as pd

from common import CHARS, PROC, TAB, load_panel
from wf import walk_forward

m2 = importlib.import_module("02_redundancy")
m3 = importlib.import_module("03_regime")
CUT = pd.Timestamp("1995-06-30")
res = []


def check(name, ok, detail=""):
    res.append({"test": name, "resultado": "PASA" if ok else "FALLA", "detalle": detail})
    print(("PASA " if ok else "FALLA"), name, detail)


tim = pd.read_csv(TAB / "f0_timing_check.csv", index_col=0)
check("sin look-ahead: ret de la fila t reaparece como ST_REV en t+1 (corr > 0.99)", tim.loc["ST_REV", "corr_next_row"] > 0.99,
      f"{tim.loc['ST_REV','corr_next_row']:.5f}")

# Alineación con factores externos: el spread de cada característica debe
# correlacionar con su factor FF del MISMO mes (no del anterior ni del siguiente)
from common import TRIALS_RET, load_factors
Rt, Ff = pd.read_parquet(TRIALS_RET), load_factors()
for c, f in [("F1_Q5Q1_r12_2", "UMD"), ("F1_Q5Q1_ST_REV", "ST_Rev"), ("F1_Q5Q1_BEME", "HML")]:
    s = Rt[c].dropna()
    cs = {lag: s.corr(Ff[f].shift(lag).reindex(s.index)) for lag in (-1, 0, 1)}
    check(f"alineación FF: {c} vs {f} máxima en el mismo mes", max(cs, key=cs.get) == 0 and cs[0] > 0.6,
          " ".join(f"lag{k}={v:.2f}" for k, v in cs.items()))

cl = json.load(open(PROC / "clusters.json"))
p = load_panel(None, cols=CHARS + ["permno", "ret", "y_rank", "w_t", "ret_dm"])
full = m2.build_composites(p, cl["clusters"], cl["signs"])
pt = p[p.rdate <= CUT].reset_index(drop=True)
trunc = m2.build_composites(pt, cl["clusters"], cl["signs"])
k = list(cl["clusters"])
a = full[full.rdate <= CUT][k].values
check("compuestos idénticos antes de d", np.allclose(a, trunc[k].values), f"max|Δ|={np.abs(a - trunc[k].values).max():.2e}")

comp = pd.read_parquet(PROC / "composites.parquet")
Z = pd.read_parquet(PROC / "regimes_z.parquet")
Zt = m3.build_regimes(comp[comp.rdate <= CUT])
# build_regimes recalcula con las series completas de FF/FRED: recortamos y recomputamos z
raw = pd.read_parquet(PROC / "regimes_raw.parquet")
Zcut = raw[raw.index <= CUT].apply(m3.expanding_z)
same = np.allclose(Z.loc[:CUT].values, Zcut.values, equal_nan=True)
check("régimen (z expansivo) idéntico antes de d", same)
m3.build_regimes(comp)  # restaura los ficheros completos

comp = comp.sort_values(["rdate", "permno"]).reset_index(drop=True)
disc = comp[comp.rdate <= "2003-12-31"].reset_index(drop=True)
dcut = disc[disc.rdate <= CUT].reset_index(drop=True)
for mdl, fp in [("ridge", 1e4), ("fm", None)]:
    pf, _ = walk_forward(disc, cl["survivors"], mdl, 1977, 1994, fixed_params=fp, verbose=False)
    pc, _ = walk_forward(dcut, cl["survivors"], mdl, 1977, 1994, fixed_params=fp, verbose=False)
    a = pf[disc.rdate.dt.year <= 1994].values
    b = pc[dcut.rdate.dt.year <= 1994].values
    check(f"predicciones walk-forward {mdl} idénticas antes de d", np.allclose(a, b, equal_nan=True) and np.isfinite(a).sum() > 0, f"max|Δ|={np.nanmax(np.abs(a - b)):.2e}")

pd_ = load_panel("disc", cols=["ret"])
check("ningún retorno del descubrimiento en el holdout", pd_.rdate.max() <= pd.Timestamp("2003-12-31"),
      str(pd_.rdate.max().date()))
pd.DataFrame(res).to_csv(TAB / "f7_tests_integridad.csv", index=False)
