"""Piloto · paso 44: control de calidad de la capitalización y efecto en p32 (corrección de datos, no prueba de estrategia).

Causas encontradas: (1) shares_series suma portadas dei repetidas del mismo día (x2, x3); (2) medias ponderadas en miles o millones, o en
acciones equivalentes de otra clase (BRK); (3) recuentos presentados tras un split pero con fecha de cierre anterior: se ajustaban dos veces;
(4) erratas de la propia empresa en la portada.
Regla, solo con lo presentado hasta el día anterior a la señal:
  a. las clases de acción se suman solo dentro de una misma presentación; si hay varias el mismo día, vale la última;
  b. se descartan recuentos cuya rotación mensual implícita (volumen de 126 días) quede fuera de [0,3 %, 1000 %];
  c. referencia = mediana de los recuentos plausibles de los últimos 800 días, en base de acciones de hoy (base = fecha de presentación);
  d. se toma el recuento más reciente (<= 400 días) a menos de x1,4 de la referencia; si no, el mismo en base de fecha de cierre si queda a
     menos de x1,15; si no, se acepta como cambio real (fusión, emisión) si otro recuento reciente lo confirma (±10 %) o si el salto frente al
     trimestre anterior es menor de x3,5 y no coincide (±2,5 %) con un split de los últimos 800 días; si no hay
     trimestre previo, se acepta el de portada o balance; si no, el siguiente;
  e. la capitalización del panel solo se sustituye si difiere en más de x1,25; sin recuento válido queda ausente.
"""
import json
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
PROC = ROOT / "data" / "processed" / "p44"
PROC.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "src"))
import p39_escalera as p39  # noqa: E402
import p42_objetivo_neutral as p42  # noqa: E402

p32, p33, p36, p28 = p39.p32, p39.p33, p39.p36, p39.p28
p30, p24 = p32.p30, p32.p24
RATIOS = ["be_me", "ni_me", "sale_me", "ocf_me", "eqpo_me", "debt_me", "netdebt_me"]
PRI = {"dei": 0, "us-gaap": 1, "wavg": 2}
TURN = (.003, 10.)


def recuentos(cik):
    """Como p3.shares_series, pero las portadas dei repetidas con el mismo valor no se suman."""
    f = p32.CFD / f"CIK{int(cik):010d}.json"
    if not f.exists():
        return None
    js, rows = json.loads(f.read_text()).get("facts", {}), []
    for src, ns, tag in (("dei", "dei", "EntityCommonStockSharesOutstanding"), ("us-gaap", "us-gaap", "CommonStockSharesOutstanding"),
                         ("wavg", "us-gaap", "WeightedAverageNumberOfSharesOutstandingBasic")):
        for r in js.get(ns, {}).get(tag, {}).get("units", {}).get("shares", []):
            if src != "wavg" or str(r.get("form", ""))[:4] in ("10-K", "10-Q"):
                rows.append((src, r["end"], r["filed"], r["accn"], float(r["val"])))
    if not rows:
        return None
    d = pd.DataFrame(rows, columns=["src", "end", "filed", "accn", "n"]).drop_duplicates()
    dei = d[d.src == "dei"].groupby(["src", "end", "filed", "accn"], as_index=False).n.sum()      # clases: solo dentro de una presentación
    d = pd.concat([dei, d[d.src != "dei"]]).sort_values("accn").drop_duplicates(["src", "end", "filed"], keep="last")
    d = d[d.n > 1e5]
    d["end"], d["filed"], d["pri"] = pd.to_datetime(d.end), pd.to_datetime(d.filed), d.src.map(PRI)
    return d.sort_values(["end", "filed", "pri"], ascending=[False, False, True])


def elige(z, d, px, dv, v):
    """Acciones en circulación (base de hoy) y motivo. v = factor de split acumulado, sin ausentes."""
    cut = d - pd.Timedelta(days=1)
    z = z[(z.filed <= cut) & (z.end <= cut) & ((cut - z.end).dt.days <= 800)]
    if z.empty:
        return np.nan, "sin recuento"
    fv = lambda s: v.values[np.clip(v.index.searchsorted(s.values, side="right") - 1, 0, None)]  # noqa: E731
    hoy = v.loc[:d].iloc[-1]
    b, c = z.n.values * hoy / fv(z.filed), z.n.values * hoy / fv(z.end)
    pl = lambda a: np.ones(len(a), bool) if not dv > 0 else (dv * 21 / (a * px) > TURN[0]) & (dv * 21 / (a * px) < TURN[1])  # noqa: E731
    ok = pl(b)
    if not ok.any():
        return np.nan, "ninguno plausible"
    ref = np.median(np.log(b[ok]))
    edad, fin = (cut - z.end).dt.days.values, z.end.values
    for i in range(len(z)):
        if edad[i] > 400:
            break
        if ok[i] and abs(np.log(b[i]) - ref) < np.log(1.4):
            return b[i], "referencia"
        if pl(c[i:i + 1])[0] and abs(np.log(c[i]) - ref) < np.log(1.15):
            return c[i], "base de cierre"
        if ok[i]:
            otro = ok & (np.abs(np.log(b / b[i])) < np.log(1.1)) & (np.abs((fin - fin[i]) / np.timedelta64(1, "D")) <= 100)
            otro &= (z.src.values != z.src.values[i]) | (z.filed.values != z.filed.values[i])
            if otro.any():
                return b[i], "cambio confirmado"
            dif = (fin[i] - fin) / np.timedelta64(1, "D")
            ant = ok & (dif >= 20) & (dif <= 200)
            if ant.any():
                r = b[i] / np.exp(np.median(np.log(b[ant])))
                R_ = max(r, 1 / r)
                fs = hoy / v.loc[d - pd.Timedelta(days=800):d].unique()
                fs = np.maximum(fs, 1 / fs)
                if R_ < 3.5 and not (np.abs(R_ / fs[fs > 1.05] - 1) <= .025).any():
                    return b[i], "cambio sin firma de error"
            elif z.src.values[i] != "wavg":
                return b[i], "sin trimestre previo"
    return np.nan, "sin acuerdo"


def uno(k):
    nom, x, A, PX, sector, fe = p42.segmentos()[k]
    V = (lambda: p30.wiki(sorted(pd.read_csv(RES / "p30_enlaces.csv").t.unique())), p24.precios, p36.precios)[k]()[3]
    x = x.copy()
    px = PX.values[PX.index.get_indexer(x.date), PX.columns.get_indexer(x.ticker)]
    nuevo, mot = np.full(len(x), np.nan), np.full(len(x), "", object)
    pos = pd.Series(range(len(x)))
    for (t, cik), g in pos.groupby([x.ticker.values, x.cik.values]):
        z, v = recuentos(cik), V[t].dropna()
        for i in g.values:
            if z is None or v.empty or not np.isfinite(px[i]):
                mot[i] = "sin datos"
                continue
            n, mot[i] = elige(z, x.date.iloc[i], px[i], x.dolvol_126d.iloc[i], v)
            nuevo[i] = n * px[i]
    viejo = x.mktcap.values.astype(float)
    mal = np.isfinite(viejo) & (viejo > 0) & ~(np.abs(np.log(nuevo / viejo)) <= np.log(1.25)) & (mot != "sin datos")
    C = pd.DataFrame({"seg": nom, "ticker": x.ticker, "date": x.date, "viejo": viejo, "nuevo": nuevo, "motivo": mot, "corregida": mal})
    k = np.where(mal, viejo / nuevo, 1.)
    for c in RATIOS:
        x[c] = x[c] * k
    x["mktcap"] = np.where(mal, nuevo, viejo)
    x["market_equity"] = np.where(mal, np.log(np.where(nuevo > 0, nuevo, np.nan)), x.market_equity)
    print(nom, "filas", len(x), "corregidas", int(mal.sum()), flush=True)
    return (nom, x, A, PX, sector, fe), C


def corrige():
    f = PROC / "segmentos.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes()), pd.read_parquet(PROC / "control.parquet")
    with ProcessPoolExecutor(3, mp_context=get_context("fork")) as ex:
        r = list(ex.map(uno, range(3)))
    out, ctrl = [k[0] for k in r], [k[1] for k in r]
    C = pd.concat(ctrl, ignore_index=True)
    C.to_parquet(PROC / "control.parquet")
    f.write_bytes(pickle.dumps(out))
    return out, C


if __name__ == "__main__":
    segs, C = corrige()
    M = C[C.corregida].copy()
    M["f"] = M.nuevo / M.viejo
    print("corregidas", len(M), "de", int((C.viejo > 0).sum()), "| ausentes tras el control", int(M.nuevo.isna().sum()), "| empresas", M.ticker.nunique())
    print(M.motivo.value_counts().to_dict(), "| motivos en todo el panel", C.motivo.value_counts().to_dict())
    g = M.groupby(["seg", "ticker", "motivo"]).agg(n=("f", "size"), ini=("date", "min"), fin=("date", "max"), viejo=("viejo", "median"), nuevo=("nuevo", "median"), f=("f", "median"))
    g[["viejo", "nuevo"]] /= 1e9
    pd.set_option("display.width", 200)
    print(g.round(3).to_string())
