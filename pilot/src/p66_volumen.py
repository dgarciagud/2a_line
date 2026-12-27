"""p66: volumen de las 1.500 mayores de VTI (marzo de 2020) que siguen cotizando, para probar si la lista es un corte de liquidez."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd, requests
R = Path(__file__).resolve().parents[1]; PX = R / "data/raw/prices_hf"
F = pd.read_parquet(R / "data/processed/p66_indices.parquet")
v = F[(F.etf == "VTI") & (F.fecha == "2020-03-31")].nlargest(1500, "valor")
hoy = set(F[(F.etf == "VTI") & (F.fecha == "2026-09-30")].tk.dropna())
v["act"] = v.dz.fillna(v.tk); v["viva"] = v.dz.notna() | v.tk.isin(hoy) | v.tk.map(lambda t: False)
arch = {Path(p).stem: p for p in json.loads((PX / "_files.json").read_text()) if p.endswith(".csv")}
S = requests.Session()
def uno(t):
    t = {"BRKB": "BRK-B"}.get(t, t); f = PX / f"{t}.csv"
    if not f.exists():
        if t not in arch:
            return t, None
        r = S.get(f"https://huggingface.co/datasets/AYUSHKHAIRE/all-stock-market-data-daily-updates/resolve/main/{arch[t]}", timeout=60)
        if not r.ok:
            return t, r.status_code
        f.write_bytes(r.content)
    d = pd.read_csv(f); d.columns = [c.lower() for c in d.columns]
    d["fecha"] = pd.to_datetime(d.timestamp, unit="s")
    out = {}
    for n, a, b in (("v19", "2019-07-01", "2019-12-31"), ("v20", "2020-01-01", "2020-06-30"), ("v26", "2026-08-01", "2026-11-30")):
        w = d[(d.fecha >= a) & (d.fecha <= b)]
        out[n] = (w.close * w.volume).median() / 1e6 if len(w) > 40 else None
        out["p" + n[1:]] = w.close.median() if len(w) > 40 else None
    return t, out
T = v[v.viva].act.tolist()
with ThreadPoolExecutor(12) as p:
    q = dict(p.map(uno, T))
print("vivas", len(T), "con volumen", sum(isinstance(x, dict) for x in q.values()), "errores", {str(x) for x in q.values() if not isinstance(x, dict)})
o = pd.DataFrame({t: x for t, x in q.items() if isinstance(x, dict)}).T.astype(float)
v = v.merge(o, left_on=v.act.replace("BRKB", "BRK-B"), right_index=True, how="left").drop(columns=["tks", "key_0"], errors="ignore")
v.to_parquet(R / "data/processed/p66_volumen.parquet")
