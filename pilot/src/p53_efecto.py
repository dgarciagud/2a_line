"""Piloto · paso 53b: p32 con los fundamentales actuales y con los reparados. Mismas reglas y motor; una sola ejecución."""
import json
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p44_efecto as e  # noqa: E402
import p32_referencia as ref  # noqa: E402

p28, RES, P = e.p28, ref.RES, {"2012-16": ("2012-01", "2016-12"), "2017-21": ("2017-01", "2021-12"), "2022-26": ("2022-01", "2026-11")}
if __name__ == "__main__":
    f = RES / "p53_resultado.json"
    assert not f.exists(), "p53 se recalcula una sola vez"
    e.S = {"actual": ref.segmentos(), "reparado": pickle.loads((ref.c.ROOT / "data/processed/p53/segmentos.pkl").read_bytes())}
    with ProcessPoolExecutor(4, mp_context=get_context("fork")) as ex:
        r = list(ex.map(e.una, [(v, i, b) for b in e.BR for i in range(3) for v in e.S]))
    H = {(v, b): pd.concat([h for k, h, _ in r if k[0] == v and k[2] == b]).sort_index() for v in e.S for b in e.BR}
    R = {}
    viejo = pd.read_csv(RES / "p32_referencia.csv", index_col=0)
    viejo.index = pd.PeriodIndex(viejo.index, freq="M")
    R["reproduce_referencia"] = {b: float((H[("actual", b)].neto - viejo[b]).abs().max()) for b in e.BR}
    for b in e.BR:
        a, c = H[("actual", b)], H[("reparado", b)]
        for v, h in (("actual", a), ("reparado", c)):
            m = p28.met(h.neto)
            R[f"{b} {v}"] = {"neto": m["sharpe"], "t": m["t_NW6"], "bruto": p28.met(h.bruto)["sharpe"], "ret_anual": m["ret_anual"], "vol": m["vol"], "max_dd": m["max_dd"], "rotacion": float(h.rotacion.mean()), **{k: p28.met(h.neto[x:y])["sharpe"] for k, (x, y) in P.items()}}
        d = c.neto - a.neto
        R[f"{b} diferencia"] = {"media_anual": float(d.mean() * 12), "t": float(p28.nw_t(d.values)), "corr": float(a.neto.corr(c.neto)), "error_dif_sharpe": float(np.sqrt(2 * (1 - a.neto.corr(c.neto)) / len(d)) * 12 ** .5)}
    Q = {v: pd.concat([q for k, _, q in r if k[0] == v and k[2] == "TODOS"]) for v in e.S}
    j = Q["actual"].merge(Q["reparado"], on=["seg", "ticker", "date"], suffixes=("_a", "_r"))
    R["corr_temas"] = {t: float(j[f"{t}_a"].corr(j[f"{t}_r"])) for t in ["composite", "Value", "Profitability", "Quality", "Profit Growth", "Investment"]}
    pd.DataFrame({f"{b}_{v}": H[(v, b)].neto for b in e.BR for v in e.S}).to_csv(RES / "p53_series.csv")
    f.write_text(json.dumps(R, indent=1, ensure_ascii=False, default=float))
    for k, v in R.items():
        print(k, {a: round(z, 3) for a, z in v.items()} if isinstance(v, dict) else v)
