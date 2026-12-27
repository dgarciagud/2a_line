"""p73 · Etapa 2 lanzada a petición del usuario aunque la etapa 1 no pasó. Mismo código congelado; solo se omite la comprobación de que la etapa 1 pasara."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
import p73_completa as c
c.comprueba(); assert (c.RES / "p73_enmienda.json").exists() and not (c.RES / "p73_etapa2.json").exists(), "una única ejecución"
c.carga2(); c.aprende(("M4", "M4Q"), 1977, 2026); H = {v: h for v, h, _ in c.corre2()}; o = c.resumen2(H)
v = pd.read_csv(c.RES / "p70_series.csv", header=[0, 1], index_col=0)[("M4_OPT", "neto")].dropna(); v = v[v.index != "mes"].astype(float); w = H["M4"].neto.copy(); w.index = w.index.astype(str); o["reproduce_p70"] = {"meses": len(v.index.intersection(w.index)), "dif_max": float((v - w).abs().max())}
pd.concat(H, axis=1).to_csv(c.RES / "p73_etapa2_series.csv"); (c.RES / "p73_etapa2.json").write_text(json.dumps(o, indent=1, ensure_ascii=False))
