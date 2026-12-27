"""Familias de señales de p75."""
from pathlib import Path
R = Path(__file__).resolve().parents[1]; P = R / "data/processed"
FAM = {"valor": ["BEME", "E2P", "S2P", "CF2P", "D2P"], "calidad": ["ROE", "OP", "CF", "PM", "PROF", "ROA", "CTO"], "momentum": ["r12_2", "Rel2High"], "inversión y devengos": ["Investment", "DPI2A", "NOA", "OA", "AC"], "deuda y caja anual": ["Lev", "C"], "riesgo bajo": ["Beta", "IdioVol", "Resid_Var"], "reversión": ["ST_REV"], "tamaño": ["LME"], "trimestrales": ["EarningsSurprise", "RevenueSurprise", "ChTax", "NumEarnIncrease", "roaq", "Cash"]}
