"""p25 · Traducción descriptiva de series ya existentes (v4 réplica, p22) a escala DARWIN.
No es una prueba nueva de alfa: no se elige nada con estos números. Aproximación mensual del motor de riesgo
de Darwinex Zero (VaR mensual 95 % objetivo entre 3,25 % y 6,5 %): retorno DARWIN = k * retorno estrategia,
con k = sigma_objetivo / sigma estimada (constante con toda la muestra, o móvil con 6 meses)."""
import json
import numpy as np
import pandas as pd
from pathlib import Path

RES = Path(__file__).resolve().parents[1] / "results"
Z = 1.645
OBJ = {"VaR 6,5 %": .065 / Z, "VaR 3,25 %": .0325 / Z}   # sigma mensual objetivo


def series():
    v4 = pd.read_csv("/home/user/replica_muse1/parte2/replica/study_v4_2026-12-15/output/backtest_v4.csv", index_col=0, parse_dates=True).neto
    p22 = pd.read_csv(RES / "p22_cartera_principal.csv", index_col=0, parse_dates=True).neto
    p24 = pd.read_csv(RES / "p24_series_netas.csv", index_col=0, parse_dates=True).TODOS
    return {"v4 (Muse1, 2012-2026)": v4, "p22 integrada (2017-2026)": p22, "p24 TODOS (2018-2021)": p24}


def dd(r):
    e = np.cumprod(1 + np.asarray(r))
    e = np.concatenate([[1], e])
    return float((e / np.maximum.accumulate(e) - 1).min())


def metricas(r):
    an = (1 + r).prod() ** (12 / len(r)) - 1
    m = dd(r)
    v12 = [(np.prod(1 + r[i:i + 12]) - 1, dd(r[i:i + 12])) for i in range(len(r) - 11)]
    s6 = [np.prod(1 + r[i:i + 6]) - 1 for i in range(len(r) - 5)]
    return {"ret_anual": an, "vol": r.std() * 12 ** .5, "max_dd": m, "ret/dd_total": an / -m if m < 0 else np.nan,
            "meses_pos": float((r > 0).mean()), "ventanas6m_pos": float(np.mean(np.array(s6) > 0)),
            "ventanas12m_GOLD": float(np.mean([a > .20 and (d == 0 or a / -d > 2.5) for a, d in v12])),
            "peor_mes": float(r.min()), "peor_12m": float(min(a for a, _ in v12))}


def main():
    out = []
    for nom, s in series().items():
        r = s.dropna().values
        out.append({"serie": nom, "escala": "estrategia (sin escalar)", **metricas(r)})
        for e, sig in OBJ.items():
            out.append({"serie": nom, "escala": f"{e}, k fijo", "k": sig / r.std(), **metricas(r * sig / r.std())})
            sd = pd.Series(r).rolling(6).std().shift(1).bfill().values       # solo pasado (las 6 primeras usan la 1.ª estimación)
            k = np.clip(sig / sd, 0, 10)
            out.append({"serie": nom, "escala": f"{e}, k móvil 6m", "k": float(np.mean(k)), **metricas(r * k)})
    t = pd.DataFrame(out)
    t.to_csv(RES / "p25_escala_darwin.csv", index=False)
    # teoría: retornos normales iid a escala VaR 6,5 %
    rng = np.random.default_rng(0)
    teo = []
    for sr in (0.25, 0.5, 1.0, 1.5, 2.0, 3.0):
        sig = OBJ["VaR 6,5 %"]
        x = rng.normal(sr / 12 ** .5 * sig, sig, size=(20000, 12))
        e = np.cumprod(1 + x, 1)
        a = e[:, -1] - 1
        d = (np.concatenate([np.ones((len(x), 1)), e], 1) / np.maximum.accumulate(np.concatenate([np.ones((len(x), 1)), e], 1), 1) - 1).min(1)
        x6 = np.prod(1 + x[:, :6], 1) - 1
        teo.append({"sharpe": sr, "ret_anual_medio": float(a.mean()), "p_12m_GOLD": float(np.mean((a > .2) & (a / np.where(d < 0, -d, np.inf) > 2.5))),
                    "p_6m_pos": float(np.mean(x6 > 0)), "dd_12m_mediano": float(np.median(d))})
    pd.DataFrame(teo).to_csv(RES / "p25_teoria_gold.csv", index=False)
    pd.set_option("display.width", 250)
    print(t.round(3).to_string(index=False))
    print(pd.DataFrame(teo).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
