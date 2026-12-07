"""Recupera CIK de tickers históricos por nombre (cik-lookup-data.txt) y valida
con companyfacts: se elige el candidato con más hechos 'Assets' de 10-K cuyo
cierre cae en el periodo de cotización (±1 año)."""
import json, re, sys, time
from pathlib import Path
import pandas as pd, requests
sys.path.insert(0, str(Path(__file__).parent))
from p2b_names import NAMES, MANUAL, EXTRA
from p2_edgar_download import identity, get, RAW, CF

def nn(s):
    s = s.upper().replace("&", " AND ")
    s = re.sub(r"[^A-Z0-9 ]", " ", s)
    s = re.sub(r"\b(INC|CORP|CORPORATION|CO|COMPANY|PLC|LTD|N V|NV|THE|HOLDINGS?|GROUP|DE|NEW)\b", " ", s)
    return " ".join(s.split())

L = {}
for line in open(RAW / "lookup" / "cik-lookup-data.txt", encoding="latin-1"):
    p = line.rstrip("\n").rsplit(":", 2)
    if len(p) == 3:
        L.setdefault(nn(p[0]), set()).add(int(p[1]))
m = pd.read_csv(RAW / "mapeo_ticker_cik.csv", parse_dates=["min", "max"])
s = requests.Session(); s.headers.update({"User-Agent": identity()})
rows = []
for sym, name in NAMES.items():
    k = nn(name)
    cands = set(L.get(k, set()))
    if not cands:
        for kk, v in L.items():
            if kk.startswith(k + " ") or kk == k:
                cands |= v
    per = m[m.symbol == sym].iloc[0]
    best, score = None, 0
    for c in sorted(cands)[:15]:
        f = CF / f"CIK{c:010d}.json"
        if not f.exists():
            r = get(s, f"https://data.sec.gov/api/xbrl/companyfacts/CIK{c:010d}.json", f); time.sleep(0.12)
            if r.status_code != 200:
                continue
        js = json.load(open(f))
        at = js.get("facts", {}).get("us-gaap", {}).get("Assets", {}).get("units", {}).get("USD", [])
        ends = {pd.Timestamp(x["end"]) for x in at if str(x.get("form", "")).startswith("10-K")}
        sc = sum(per["min"] - pd.DateOffset(years=1) <= e <= per["max"] + pd.DateOffset(years=1) for e in ends)
        if sc > score:
            best, score = c, sc
    print(sym, (js.get("entityName") if best else None), flush=True) if False else None
    rows.append((sym, name, len(cands), best, score))
    print(sym, name, len(cands), best, score, flush=True)
R = pd.DataFrame(rows, columns=["symbol", "nombre", "n_candidatos", "cik", "n_10K_en_periodo"])
for k, v in MANUAL.items():
    R.loc[R.symbol == k, ["cik", "nota"]] = [v, "corregido a mano"]
R = pd.concat([R, pd.DataFrame([{"symbol": a, "cik": b, "nota": c} for a, b, c in EXTRA])])
R.to_csv(RAW / "ciks_recuperados.csv", index=False)
print("recuperados:", R.cik.notna().sum(), "de", len(R))
