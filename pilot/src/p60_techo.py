"""p60: R2 máximo razonable. Una cartera hecha SOLO con nuestros 13 temas, con tantos largos y cortos como el fondo, ¿qué R2 da?"""
import numpy as np
import pandas as pd
import p60_atribucion as B
S, E, Rr, C, W, sin = B.analiza("VMNFX")
out = []
rng = np.random.default_rng(0)
for c, t, X, g in W:
    sec = pd.get_dummies(t.sector.fillna("Other")).astype(float).values
    Z = np.column_stack([sec, t[B.TEM].fillna(0).values])
    nl, nc = int((t.w > 0).sum()), int((t.w < 0).sum())
    f = {}
    for nom, s in (("igual peso (p32)", t.composite.fillna(0).values), ("pesos ajustados al fondo", t.senal.values)):
        o = np.argsort(s)
        w = np.zeros(len(t))
        w[o[-nl:]], w[o[:nc]] = 1 / nl, -1 / nc
        y0 = w - sec @ np.linalg.lstsq(sec, w, rcond=None)[0]
        e = w - Z @ np.linalg.lstsq(Z, w, rcond=None)[0]
        n = len(w)
        f[nom] = 1 - (e @ e) / (y0 @ y0) * (n - sec.shape[1]) / (n - sec.shape[1] - 13)
    out.append(f)
print("R2 ajustado de carteras puras de nuestros temas:", pd.DataFrame(out).mean().round(2).to_dict(), "| fondo", 0.10)
