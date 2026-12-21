"""Piloto · p28b (EXPLORATORIO, no preregistrado): descomposición de B de p28 por señal y grupo industrial.

Para cada señal limpia (z_*) y cada grupo GICS en que se usa, y para el compuesto de cada grupo:
cartera larga-corta dentro del grupo con pesos proporcionales a la z des-mediada (100 % largo, 100 % corto),
ejecución al cierre siguiente a la fecha de señal y salida al cierre siguiente a la próxima fecha de señal.
Rentabilidad bruta (sin costes) y cubierta de beta con el SPY (beta 252 d de la cartera × SPY).
No es el motor de la v4 (sin tope de nombres, sin banda, sin costes): sirve para ver de dónde salía B, no para decidir.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RES, OUTD = ROOT / "results", ROOT / "data" / "processed" / "p28"
REP = Path("/home/user/replica_muse1/parte2/replica")
sys.path[:0] = [str(REP / "study_v4_2026-12-15" / "scripts"), str(REP / "study_v3_2026-12-15" / "scripts"), str(REP)]
import cartera_v4 as cv  # noqa: E402

SENAL_GRUPOS = {"dif_ingreso": ["Software y servicios"], "emision": ["Software y servicios"],
                "inventario": ["Semiconductores y equipos", "Hardware y equipos tecnológicos", "Bienes de capital",
                               "Distribución y retail discrecional", "Bienes duraderos y confección", "Automóviles y componentes"],
                "pedidos": ["Bienes de capital"],
                "id_capital": ["Equipos y servicios sanitarios", "Farmacéuticas, biotecnología y ciencias de la vida"],
                "prestamos": ["Bancos"]}
MIN_N = 10


def nw_t(x, L=6):
    x = np.asarray(x, float)
    n, u = len(x), x - x.mean()
    g = [u[k:] @ u[:n - k] / n for k in range(L + 1)]
    v = g[0] + 2 * sum((1 - k / (L + 1)) * g[k] for k in range(1, L + 1))
    return x.mean() / np.sqrt(v / n)


def sh(m):
    m = m.dropna()
    return float(m.mean() / m.std() * 12 ** .5) if len(m) > 12 and m.std() > 0 else np.nan


def main():
    ns, _ = cv.carga()
    close, spy = ns["close"], ns["spy"]
    spy = spy.iloc[:, 0] if isinstance(spy, pd.DataFrame) else spy
    X = pd.read_parquet(OUTD / "senales_limpias_hf.parquet")
    fechas = sorted(X.date.unique())
    idx = close.index

    def sig_dia(d):  # primer día de cotización posterior a d
        i = idx.searchsorted(pd.Timestamp(d), side="right")
        return idx[i] if i < len(idx) else None

    ent = {d: sig_dia(d) for d in fechas}
    R, RS = {}, {}
    for a, b in zip(fechas[:-1], fechas[1:]):
        e0, e1 = ent[a], ent[b]
        if e0 is None or e1 is None:
            continue
        R[a] = close.loc[e1] / close.loc[e0] - 1
        RS[a] = float(spy.loc[e1] / spy.loc[e0] - 1)

    casos = [(s, g) for s, gs in SENAL_GRUPOS.items() for g in gs]
    casos += [("composite", g) for g in sorted({g for gs in SENAL_GRUPOS.values() for g in gs})]
    filas, series = [], {}
    for s, g in casos:
        col = "composite" if s == "composite" else "z_" + s
        sub = X[(X.grupo == g) & X[col].notna()]
        out, wprev = [], None
        for d, x in sub.groupby("date"):
            if d not in R or len(x) < MIN_N:
                continue
            r = R[d].reindex(x.ticker.values).values
            ok = np.isfinite(r)
            if ok.sum() < MIN_N:
                continue
            z = x[col].values[ok]
            w = z - z.mean()
            w = w / (np.abs(w).sum() / 2)
            tick = x.ticker.values[ok]
            bet = x.beta.values[ok]
            bp = float(np.nansum(w * np.nan_to_num(bet, nan=np.nanmedian(bet))))
            bruto = float(w @ r[ok])
            ws = pd.Series(w, index=tick)
            rot = float((ws.sub(wprev, fill_value=0).abs().sum()) / 2) if wprev is not None else np.nan
            wprev = ws
            ic = stats.spearmanr(z, r[ok]).statistic
            out.append({"senal": d, "bruto": bruto, "cubierto": bruto - bp * RS[d], "beta_p": bp, "n": int(ok.sum()),
                        "rot": rot, "ic": ic})
        if not out:
            continue
        o = pd.DataFrame(out)
        o.index = pd.DatetimeIndex(o.senal).to_period("M") + 1
        series[f"{s}|{g}"] = o.cubierto
        dis, val = o.loc[:"2019-12"], o.loc["2020-01":]
        filas.append({"senal": s, "grupo": g, "n_medio": round(o.n.mean(), 1), "meses": len(o),
                      "desde": str(o.index.min()),
                      "sharpe_cub_2012_19": sh(dis.cubierto), "sharpe_cub_2020_26": sh(val.cubierto),
                      "sharpe_cub_total": sh(o.cubierto), "t_NW6_total": float(nw_t(o.cubierto.dropna())),
                      "ret_anual_cub_total": float(o.cubierto.mean() * 12),
                      "sharpe_bruto_total": sh(o.bruto), "beta_media": float(o.beta_p.mean()),
                      "ic_medio": float(o.ic.mean()), "rotacion_mensual": float(o.rot.mean())})
    T = pd.DataFrame(filas)
    T.to_csv(RES / "p28b_por_grupo.csv", index=False)
    pd.DataFrame(series).to_csv(RES / "p28b_series_por_grupo.csv")
    pd.set_option("display.width", 250)
    print(T.round(2).to_string())


if __name__ == "__main__":
    main()
