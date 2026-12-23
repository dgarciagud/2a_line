"""Piloto · paso 44b: p32 con la capitalización original y con la corregida (mismas reglas y mismo motor; solo cambia el dato)."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p44_control_cap as c  # noqa: E402

p39, p32, p33, p28 = c.p39, c.p32, c.p33, c.p28
BR = ("TODOS", "LISTA_DARWINEX")
S = {}


def una(k):
    v, i, b = k
    nom, x, A, PX, sector, f = S[v][i]
    xx = (x if b == "TODOS" else x[x.lista]).reset_index(drop=True)
    q, T = p32.puntua(xx)
    h = p33.simula(A, PX, p39.sec_de(sector, A), q[["ticker", "date", "composite", "beta"]].dropna(subset=["composite"]))
    h = h.assign(L1=p32.L1(q, A, f).reindex(h.index))
    return k, h, pd.concat([q[["ticker", "date", "composite"]], T[p39.TEMAS]], axis=1).assign(seg=nom)


def main():
    S["original"], (S["corregida"], C) = c.p42.segmentos(), c.corrige()
    # peor caso primero para repartir bien la carga
    ks = [(v, i, b) for b in BR for i in range(3) for v in S]
    with ProcessPoolExecutor(4, mp_context=get_context("fork")) as ex:
        r = list(ex.map(una, ks))
    H = {(v, b): pd.concat([h for k, h, _ in r if k[0] == v and k[2] == b]).sort_index() for v in S for b in BR}
    Q = {v: pd.concat([q for k, _, q in r if k[0] == v and k[2] == "TODOS"]) for v in S}
    ref = pd.read_csv(c.RES / "p40_series_netas.csv", index_col=0)
    ref.index = pd.PeriodIndex(ref.index, freq="M")
    P = {"2012-02..2018-01": ("2012-01", "2018-01"), "2018-02..2021-12": ("2018-02", "2021-12"), "2022-01..2026-11": ("2022-01", "2026-11")}
    R = {"reproduce_p40_max_dif": {b: float((H[("original", b)].neto - ref[f"{b}_P32"]).abs().max()) for b in BR}, "carteras": {}}
    for b in BR:
        for v in S:
            h = H[(v, b)]
            R["carteras"].setdefault(b, {})[v] = {
                "L1": p28.met(h.L1)["sharpe"], "L2": p28.met(h.bruto)["sharpe"], "L3": p28.met(h.neto)["sharpe"], "t_L3": p28.met(h.neto)["t_NW6"],
                "ret_neto_anual": float(h.neto.mean() * 12), "vol": float(h.neto.std() * 12 ** .5), "rotacion": float(h.rotacion.mean()),
                "caida_max": float(((1 + h.neto).cumprod() / (1 + h.neto).cumprod().cummax() - 1).min()),
                **{f"L3 {n}": p28.met(h.neto[(h.index >= pd.Period(a, "M")) & (h.index <= pd.Period(z, "M"))])["sharpe"] for n, (a, z) in P.items()}}
        d = H[("corregida", b)].neto - H[("original", b)].neto
        R["carteras"][b]["diferencia"] = {"media_anual": float(d.mean() * 12), "t_NW6": float(p28.nw_t(d.values)), "corr": float(H[("corregida", b)].neto.corr(H[("original", b)].neto)),
                                          "max_mes": float(d.abs().max()), "meses_dif_mayor_10pb": int((d.abs() > .001).sum())}
    j = Q["original"].merge(Q["corregida"], on=["seg", "ticker", "date"], suffixes=("_o", "_c"))
    R["corr_compuesto"] = float(j.composite_o.corr(j.composite_c))
    m = j.merge(C[["seg", "ticker", "date", "corregida"]], on=["seg", "ticker", "date"])
    m["d"] = (m.composite_c - m.composite_o).abs()
    R["cambio_abs_compuesto"] = {"filas corregidas": float(m[m.corregida].d.mean()), "resto": float(m[~m.corregida].d.mean())}
    R["corregidas"] = {"filas": int(C.corregida.sum()), "de": int((C.viejo > 0).sum()), "empresas": int(C[C.corregida].groupby("seg").ticker.nunique().sum()),
                       "sin_valor": int(C[C.corregida].nuevo.isna().sum()), "por_tramo": C[C.corregida].groupby("seg").size().to_dict(),
                       "error_mayor_x100": int((np.abs(np.log(C[C.corregida].nuevo / C[C.corregida].viejo)) > np.log(100)).sum())}
    pd.DataFrame({f"{b}_{v}": H[(v, b)].neto for b in BR for v in S}).to_csv(c.RES / "p44_series_netas.csv")
    M = C[C.corregida].copy()
    M.to_csv(c.RES / "p44_correcciones.csv", index=False)
    (c.RES / "p44_resultado.json").write_text(json.dumps(R, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in R.items() if k != "carteras"}, ensure_ascii=False))
    for b in BR:
        print(b); print(pd.DataFrame({v: R["carteras"][b][v] for v in S}).round(4).to_string()); print(R["carteras"][b]["diferencia"])


if __name__ == "__main__":
    main()
