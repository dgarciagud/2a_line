"""Réplica independiente, parte 1: tendencia con 10 ETFs (código propio, sin leer el original).

Reglas (del encargo) y lectura donde no son explícitas:
- Grupos: bolsa e inmobiliario (SPY, EFA, EEM, IYR, XLE), bonos (TLT, TIP, EMB),
  metales (GLD, SLV). Un ETF entra cuando tiene 12 meses de historia (cierre de fin
  de mes 12 meses antes de la señal).
- Señal a cierre de mes: media de sign(R_h - rf_h) para h = 1, 3, 12 meses; R con
  cierre ajustado (retorno total); rf acumulado a diario con ^IRX del día anterior / 252.
- Peso base: 1/3 de riesgo por grupo, igual entre sus ETFs disponibles, / vol 60 sesiones;
  normalizado a 100 %, máximo 20 % por ETF (exceso repartido proporcionalmente).
  Posición = peso base x señal (puede ser corta).
- Ejecución al cierre de la sesión siguiente a la señal; solo se negocia el ETF cuya
  desviación frente al objetivo supera el 1 % del patrimonio; bruto máximo 100 %.
- Costes: 0,02 USD por acción al precio real (cierre de Yahoo deshaciendo splits
  posteriores) + 5 pb del nominal. Financiación y efectivo al 0 %.
- Primera señal 2005-12-30; fin 2026-12-11. Referencia: pesos base siempre comprados.
"""
from pathlib import Path

import numpy as np
import pandas as pd

D = Path(__file__).parent / "data"
O = Path(__file__).parent / "output"
O.mkdir(exist_ok=True)
GRUPOS = {"bolsa": ["SPY", "EFA", "EEM", "IYR", "XLE"], "bonos": ["TLT", "TIP", "EMB"], "metales": ["GLD", "SLV"]}
ETF = [e for g in GRUPOS.values() for e in g]
INI, FIN = pd.Timestamp("2005-12-30"), pd.Timestamp("2026-12-11")
CAP, BANDA, COM, PB = 0.20, 0.01, 0.02, 0.0005


def load():
    adj, real = {}, {}
    for t in ETF:
        h = pd.read_parquet(D / f"{t}.parquet")
        adj[t] = h["Adj Close"]
        sp = h["Stock Splits"].replace(0, 1.0)
        # factor de splits posteriores a cada fecha (el split del día t ya está en el cierre de t)
        fut = sp[::-1].cumprod()[::-1].shift(-1).fillna(1.0)
        real[t] = h["Close"] * fut
    A = pd.DataFrame(adj).sort_index()
    R = pd.DataFrame(real).sort_index()
    irx = pd.read_parquet(D / "IRX.parquet")["Close"].sort_index()
    cal = A.index[(A.index >= "2004-01-01") & (A.index <= FIN)]
    A, R = A.reindex(cal), R.reindex(cal)
    irx = irx.reindex(cal).ffill()
    rf_d = (irx.shift(1) / 100 / 252).fillna(0)
    return A, R, rf_d


def cap_norm(w, cap):
    w = w / w.sum()
    for _ in range(100):
        over = w > cap + 1e-12
        if not over.any():
            break
        ex = (w[over] - cap).sum()
        w[over] = cap
        free = ~over
        w[free] += ex * w[free] / w[free].sum()
    return w


def signals(A, rf_d):
    me = A.groupby(A.index.to_period("M")).apply(lambda x: x.index.max())
    me = pd.DatetimeIndex(me.values)
    sig_dates = me[(me >= INI) & (me < FIN)]
    first = A.apply(lambda s: s.first_valid_index())
    rfc = (1 + rf_d).cumprod()
    dr = A.pct_change(fill_method=None)
    out = []
    for i, d in enumerate(sig_dates):
        k = me.get_loc(d)
        avail = [t for t in ETF if pd.notna(first[t]) and k >= 12 and first[t] <= me[k - 12]
                 and pd.notna(A.at[me[k - 12], t])]
        s = {}
        for t in avail:
            v = []
            for h in (1, 3, 12):
                d0 = me[k - h]
                r = A.at[d, t] / A.at[d0, t] - 1
                rf = rfc[d] / rfc[d0] - 1
                v.append(np.sign(r - rf))
            s[t] = np.mean(v)
        vol = dr.loc[:d].tail(60)[avail].std()
        b = {}
        for g, es in GRUPOS.items():
            ea = [e for e in es if e in avail]
            for e in ea:
                b[e] = (1 / 3) / len(ea) / vol[e]
        base = cap_norm(pd.Series(b), CAP)
        out.append({"fecha": d, **{f"b_{t}": base.get(t, 0.0) for t in ETF}, **{f"s_{t}": s.get(t, 0.0) for t in ETF}})
    return pd.DataFrame(out).set_index("fecha")


def backtest(A, R, S, tendencia=True):
    dr = A.pct_change(fill_method=None).fillna(0.0)
    cal = A.index[(A.index > INI) & (A.index <= FIN)]
    exec_map = {}
    for d in S.index:
        nxt = A.index[A.index > d]
        if len(nxt):
            exec_map[nxt[0]] = d
    w = pd.Series(0.0, index=ETF)
    E, rows, trades = 1.0, [], []
    for t in cal:
        r = dr.loc[t, ETF]
        g = (w * r).sum()
        E *= 1 + g
        w = w * (1 + r) / (1 + g)
        cost = 0.0
        if t in exec_map:
            d = exec_map[t]
            base = S.loc[d, [f"b_{x}" for x in ETF]].values
            sg = S.loc[d, [f"s_{x}" for x in ETF]].values if tendencia else np.ones(len(ETF))
            tgt = pd.Series(base * sg, index=ETF)
            if tgt.abs().sum() > 1:
                tgt = tgt / tgt.abs().sum()
            dev = tgt - w
            trade = dev.abs() > BANDA
            new = w.copy()
            new[trade] = tgt[trade]
            if new.abs().sum() > 1 + 1e-9:          # bruto máximo 100 %
                new = new / new.abs().sum()
            dw = new - w
            px = R.loc[t, ETF]
            cost = float((dw.abs() * (COM / px + PB)).fillna(0).sum())
            E *= 1 - cost
            trades.append({"fecha": t, "rotacion": dw.abs().sum(), "coste": cost, "n": int((dw.abs() > 0).sum())})
            w = new
        rows.append({"fecha": t, "ret": (1 + g) * (1 - cost) - 1, "coste": cost, "E": E, "bruto": w.abs().sum(),
                     "neto": w.sum()})
    return pd.DataFrame(rows).set_index("fecha"), pd.DataFrame(trades).set_index("fecha")


def metrics(B, T, rf_d):
    r = B.ret
    yrs = len(r) / 252
    cagr = B.E.iloc[-1] ** (1 / yrs) - 1
    vol = r.std() * np.sqrt(252)
    ex = r - rf_d.reindex(r.index)
    dd = B.E / B.E.cummax() - 1
    return {"inicio": str(r.index[0].date()), "fin": str(r.index[-1].date()), "anios": round(yrs, 2),
            "retorno_anual_%": 100 * cagr, "media_aritm_anual_%": 100 * r.mean() * 252, "volatilidad_%": 100 * vol,
            "sharpe_rf0": r.mean() / r.std() * np.sqrt(252), "sharpe_exceso_irx": ex.mean() / ex.std() * np.sqrt(252),
            "caida_max_%": 100 * dd.min(), "costes_anual_%": 100 * B.coste.sum() / yrs,
            "rotacion_anual": T.rotacion.sum() / yrs, "operaciones": int(T.n.sum()), "bruto_medio": B.bruto.mean()}


def main():
    A, R, rf_d = load()
    S = signals(A, rf_d)
    S.to_csv(O / "senales_pesos_base.csv", float_format="%.5f")
    res = {}
    for name, tend in (("tendencia", True), ("referencia_comprada", False)):
        B, T = backtest(A, R, S, tend)
        B.to_csv(O / f"diario_{name}.csv", float_format="%.6f")
        res[name] = metrics(B, T, rf_d)
    M = pd.DataFrame(res).T
    M.to_csv(O / "resultado_parte1.csv")
    with pd.option_context("display.width", 200):
        print(M.T.to_string())
        print("\nETFs disponibles en la primera señal:", [t for t in ETF if S.iloc[0][f"b_{t}"] > 0])
        print("Primera entrada de cada ETF:", {t: str(S.index[S[f"b_{t}"] > 0][0].date()) for t in ETF})
        print("Peso base máximo observado:", round(S.filter(like="b_").max().max(), 4))


if __name__ == "__main__":
    main()
