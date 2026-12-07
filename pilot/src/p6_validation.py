"""Piloto · validación de la construcción: sin solape temporal con CPZ, se
comprueba que las carteras long-short de cada característica construida se
mueven con el factor publicado que deberían replicar (2017-2021)."""
import os, sys
os.environ["UNIVERSE"] = "sp500"
sys.path.insert(0, "/home/user/tfm_2a/src")
from pathlib import Path
import numpy as np, pandas as pd
from common import load_factors
from wf import decile_ls
ROOT = Path(__file__).resolve().parents[1]
R = pd.read_parquet(ROOT / "data/processed/chars_ranked.parquet").rename(columns={"sec_id": "permno"})
R["rdate"] = R.date
F = load_factors()
pairs = [("BEME", 1, "HML"), ("A2ME", 1, "HML"), ("E2P", 1, "HML"), ("r12_2", 1, "UMD"),
         ("OP", 1, "RMW"), ("PROF", 1, "RMW"), ("Investment", -1, "CMA"), ("DPI2A", -1, "CMA"),
         ("LME", -1, "SMB"), ("ST_REV", 1, "ST_Rev"), ("Beta", 1, "Mkt-RF")]
rows = []
for c, s, f in pairs:
    R2 = R[R.date >= ("2018-01-01" if c == "r12_2" else "2017-07-01")]
    ls = decile_ls(R2, s * R2[c]).gross
    d = pd.concat([ls, F[f]], axis=1, join="inner").dropna()
    rows.append({"característica": c, "signo": s, "factor": f, "meses": len(d),
                 "correlación": round(d.corr().iloc[0, 1], 2)})
T = pd.DataFrame(rows)
T.to_csv(ROOT / "results/p6_validacion_factores.csv", index=False)
print(T.to_string(index=False))
