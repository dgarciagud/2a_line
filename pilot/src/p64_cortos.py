"""Piloto · paso 64: ¿sirve la posición corta de cada acción para mejorar los 11 temas de p32? CPZ + OSAP (ShortInterest), 500 mayores, 1987-2011, neto de 10 pb.

Motor, neutralidad, tope, banda y costes de p49/p51 (IGUAL). La señal es cortos / acciones en circulación, dato de mitad del mes anterior. Nada se aprende ni se ajusta; theta = 1 en todas.
  IGUAL      los 11 temas de p32 a igual peso (referencia)
  TEMA12     PRINCIPAL: IGUAL con "pocos cortos" como un tema más
  VETO       descriptiva: IGUAL, pero no compra el 10 % de acciones más vendidas en corto de cada mes; si tenía alguna, la vende
  CORTOS     descriptiva: solo esa señal
  VETO_ROT / TEMA12_ROT   controles: lo mismo con la rotación de la acción en lugar de los cortos (se parecen 0,52)
Etapas: humo | mide. Preregistro: results/p64_preregistro.json."""
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p51_pesos as w  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

n, p28, RES, boot_dif, tramo = w.n, w.p28, w.RES, w.boot_dif, w.tramo
w.Y1 = 2011
Y0, YD, Y1 = 1977, 1987, 2011
CORTE = .10
TR = {"1987-2003": (1987, 2003), "2004-2011": (2004, 2011)}
BR = {"IGUAL": ("IGUAL", None), "VETO": ("IGUAL", "c"), "TEMA12": ("TEMA12", None), "CORTOS": ("CORTOS", None), "VETO_ROT": ("IGUAL", "o"), "TEMA12_ROT": ("TEMA12_ROT", None)}
PRESTAMO = {"normal": .003, "muy vendidas": .03}                          # supuesto anual para la cuenta de estrés; no es un dato de Darwinex
F, ENL = RES.parent / "data/raw/osap_firma/cortos.parquet", RES.parent / "data/processed/p56/enlace.parquet"


def est(x):
    s = x.std()
    return (x - x.mean()) / s if s > 0 else x * 0.


def senales():
    """q['c']: cortos / acciones del mes anterior (NaN sin dato); q['o']: rango de rotación. q['v'][k]: entre el 10 % más alto."""
    p = pd.read_parquet(n.m.PANEL, columns=["permno", "date", "LME"], filters=[("date", "<", pd.Timestamp(f"{Y1 + 1}-01-01"))])
    p["fid"] = p.permno.map(pd.read_parquet(n.ENLACES).set_index("permno").fid)
    p["puesto"] = p.groupby("date").LME.rank(method="first", ascending=False)
    p = p[p.puesto <= n.N_APRENDE].sort_values(["date", "fid"]).reset_index(drop=True)
    ids = np.sort(p.fid.unique())
    p["po"] = p.fid.map(pd.read_parquet(ENL).set_index("fid").permno)
    a = p.date.dt.to_period("M") - 1
    p["yyyymm"] = a.dt.year * 100 + a.dt.month
    o = pd.read_parquet(F, columns=["permno", "yyyymm", "ShortInterest"]).dropna().rename(columns={"permno": "po"})
    v = -p[["po", "yyyymm"]].merge(o, on=["po", "yyyymm"], how="left").ShortInterest.values.astype(float)          # OSAP lo da con signo negativo
    assert len(v) == len(p)
    jo = n.D["cols"].index("LTurnover")
    for q, (d, ix) in zip(n.D["L"], p.groupby("date").indices.items()):
        assert q["fecha"] == d and (q["col"] == np.searchsorted(ids, p.fid.values[ix])).all()
        i = q["inv"]
        q["c"], q["o"] = np.where(i, v[ix], np.nan), np.where(i, q["X"][:, jo], np.nan)
        q["v"] = {}
        for k in "co":
            r = pd.Series(np.where(np.isfinite(q["c"]), q[k], np.nan)).rank(pct=True).values      # el control veta entre las mismas acciones: las que tienen dato de cortos
            q["v"][k] = np.nan_to_num(r) > 1 - CORTE


def puntua():
    for q in n.D["L"]:
        i = q["inv"]
        g = lambda k: est(np.nan_to_num(n.m.p32.rank_gauss(pd.Series(-np.where(np.isfinite(q["c"]), q[k], np.nan)[i])).values))  # noqa: E731,B023
        s = {"IGUAL": q["X26"][i] @ w.S["lam0"], "CORTOS": g("c")}
        s["TEMA12"], s["TEMA12_ROT"] = (11 * s["IGUAL"] + s["CORTOS"]) / 12, (11 * s["IGUAL"] + g("o")) / 12
        q["s"] = {}
        for k, x in s.items():
            q["s"][k] = np.zeros(len(i))
            q["s"][k][i] = x


def neutral(x, A, lib):
    """Devuelve x neutral a mercado y beta moviendo solo las posiciones libres."""
    x = x.copy()
    x[lib] -= A[lib] @ np.linalg.solve(A[lib].T @ A[lib], A.T @ x)
    return x


def objetivo(q, sc, veto):
    if veto is None:
        n.BRAZOS["_"] = (("B0", sc),)
        return n.objetivo(q, "_")
    ix, x = objetivo(q, sc, None)
    A, v = q["G"]["B0"][ix], q["v"][veto][ix]
    for _ in range(60):
        mal = (v & (x > 1e-12)) | (np.abs(x) > n.CAP * 1.0001)
        if not mal.any():
            break
        x = np.clip(np.where(v, np.minimum(x, 0.), x), -n.CAP, n.CAP)
        x = neutral(x, A, ~v & (np.abs(x) < n.CAP * .999))
    x = np.where(v, np.minimum(x, 0.), x)
    return ix, x / np.abs(x).sum()                                        # mismo tamaño que IGUAL: 1


def simula(b):
    """Motor de p49 con ritmo 1. Con veto, las compradas que entran en el 10 % se venden aunque el cambio sea menor que la banda y no se recompran al neutralizar."""
    sc, veto = BR[b]
    N = n.D["R"].shape[1]
    W, H = np.zeros(N), []
    for q in n.D["L"]:
        if q["fecha"].year < Y0:
            continue
        ix, x = objetivo(q, sc, veto)
        col, p, act, r, v = q["col"], np.zeros(N), np.zeros(N, bool), np.zeros(N), np.zeros(N, bool)
        p[col[ix]], act[col[ix]], r[col] = x, True, q["r"]
        v[col] = q["v"][veto or "c"]
        pr = v & (veto is not None)
        op = act & ((np.abs(p - W) > n.BANDA) | (not H) | (pr & (W > 0)))
        new = np.where(op, p, W)
        new[~act] = 0.
        A = np.zeros((N, 2))
        A[col] = q["G"]["B0"]
        lib = op & ~pr
        new[lib] -= A[lib] @ np.linalg.solve(A[lib].T @ A[lib], A.T @ new)
        new /= max(np.abs(new).sum(), 1.)
        dw, bruto = np.abs(new - W).sum(), float(new @ r)
        ct = -np.minimum(new, 0.)
        pt = float((ct * np.where(v, PRESTAMO["muy vendidas"], PRESTAMO["normal"])).sum()) / 12
        H.append(dict(mes=q["mes"], bruto=bruto, coste=dw * n.COSTE, neto=bruto - dw * n.COSTE, con_prestamo=bruto - dw * n.COSTE - pt, rotacion=dw / 2, gross=np.abs(new).sum(), n=int((np.abs(new) > 1e-6).sum()), max_peso=np.abs(new).max(),
                      neto_mercado=abs(new.sum()), beta=abs(float(new @ A[:, 1])), largo_vetadas=float(np.maximum(new, 0)[v].sum()), corto_vetadas=float(ct[v].sum())))
        W = new * (1 + r) / (1 + bruto - dw * n.COSTE)
    return b, pd.DataFrame(H).set_index("mes")


def corre():
    with ProcessPoolExecutor(4, mp_context=get_context("fork")) as ex:
        return dict(ex.map(simula, BR))


def resumen(H):
    D = {b: tramo(h, YD, Y1) for b, h in H.items()}
    out = {}
    for b, h in D.items():
        out[b] = {"neto": p28.met(h.neto), "bruto": p28.met(h.bruto)["sharpe"], "con_prestamo": p28.met(h.con_prestamo)["sharpe"], "coste_anual": float(h.coste.mean() * 12), "rotacion": float(h.rotacion.mean()),
                  "largo_muy_vendidas": float(h.largo_vetadas.mean()), "corto_muy_vendidas": float(h.corto_vetadas.mean()), "corr_con_IGUAL": float(h.neto.corr(D["IGUAL"].neto)), **{f"neto {k}": p28.met(tramo(h, *v).neto)["sharpe"] for k, v in TR.items()}}
    for a, b in (("VETO", "IGUAL"), ("TEMA12", "IGUAL"), ("VETO", "VETO_ROT"), ("TEMA12", "TEMA12_ROT"), ("VETO_ROT", "IGUAL"), ("TEMA12_ROT", "IGUAL")):
        e = {}
        for k, (y, z) in {"1987-2011": (YD, Y1), "2004-2011": (2004, 2011)}.items():
            for col in ("con_prestamo", "neto"):
                o, pv, se = boot_dif(tramo(D[a], y, z)[col].values, tramo(D[b], y, z)[col].values)
                e[f"{k} {col}"] = {"dif": o, "p": pv, "error": se}
        out[f"{a} - {b}"] = e
    for k, (y, z) in {"1987-2011": (YD, Y1), "2004-2011": (2004, 2011)}.items():
        out[f"alfa CORTOS frente a IGUAL {k}"] = w.alfa(tramo(D["CORTOS"], y, z).con_prestamo.values, tramo(D["IGUAL"], y, z).con_prestamo.values)
    t, c = out["TEMA12 - IGUAL"], out["TEMA12 - TEMA12_ROT"]
    f = {"mejora >= 0,10": t["1987-2011 con_prestamo"]["dif"] >= .1, "p < 0,025": t["1987-2011 con_prestamo"]["p"] < .025, "mejora > 0 en 2004-2011": t["2004-2011 con_prestamo"]["dif"] > 0,
         "gana a la misma cartera con rotación": c["1987-2011 con_prestamo"]["dif"] > 0}
    out["filtro"], out["pasa"] = {k: bool(x) for k, x in f.items()}, bool(all(f.values()))
    return out, D


def humo():
    t0 = time.time()
    w.carga(1)                                                            # signo de cada mes al azar: conserva riesgo y correlaciones, borra primas
    senales()
    puntua()
    inv = [q for q in n.D["L"] if q["fecha"].year >= Y0]
    a = pd.DataFrame({q["fecha"]: {"cobertura": np.isfinite(q["c"][q["inv"]]).mean(), "vetadas": q["v"]["c"].sum(), "coinciden con rotación": (q["v"]["c"] & q["v"]["o"]).sum() / max(q["v"]["c"].sum(), 1), "cortos medianos %": np.nanmedian(q["c"]) * 100 if np.isfinite(q["c"]).any() else np.nan,
                                   "cortos p90 %": np.nanpercentile(q["c"], 90) * 100 if np.isfinite(q["c"]).any() else np.nan, "CORTOS~IGUAL": np.corrcoef(q["s"]["CORTOS"][q["inv"]], q["s"]["IGUAL"][q["inv"]])[0, 1]} for q in inv}).T
    print(a.groupby(pd.cut(a.index.year, [1976, 1986, 2003, 2011], labels=["77-86", "87-03", "04-11"])).mean().round(3).to_string())
    H = corre()
    out, D = resumen(H)
    n.BRAZOS["ref"] = (("B0", "IGUAL"),)
    print("IGUAL igual que el motor de p49, dif. máx.", float((n.simula(("ref", 1.))[1].neto - H["IGUAL"].neto).abs().max()))
    for b in BR:
        h = D[b]
        print(f"{b:10s} meses {len(h)} rot {h.rotacion.mean():.3f} coste {h.coste.mean() * 12:.4f} gross {h.gross.min():.3f}-{h.gross.max():.3f} n {h.n.mean():.0f} máx {h.max_peso.max():.4f} mercado {h.neto_mercado.max():.0e} beta {h.beta.max():.0e} largo/corto en muy vendidas {h.largo_vetadas.mean():.3f}/{h.corto_vetadas.mean():.3f}"
              f" | placebo Sharpe bruto {p28.met(h.bruto)['sharpe']:.2f} vol {h.bruto.std() * 12 ** .5:.4f} corr IGUAL {h.bruto.corr(D['IGUAL'].bruto):.3f}")
    for k, e in out.items():
        if " - " in k:
            print(k, {t: ("error", round(x["error"], 3)) for t, x in e.items() if "prestamo" in t}, "vol de la diferencia % anual", round(float((D[k.split(" - ")[0]].neto - D[k.split(" - ")[1]].neto).std() * 12 ** .5 * 100), 2))
    # señal plantada: prima mensual por unidad de "pocos cortos"; TEMA12 debe mejorar en proporción y el control no
    r0 = [q["r"] for q in n.D["L"]]
    for prima in (.0005, .001):
        for q, r in zip(n.D["L"], r0):
            q["r"] = r + prima * q["s"]["CORTOS"]
        o, _ = resumen(corre())
        print("prima plantada", prima, "| Sharpe CORTOS", round(o["CORTOS"]["con_prestamo"], 2), "| mejora", {k: round(o[k]["1987-2011 con_prestamo"]["dif"], 3) for k in o if " - " in k}, "| pasa", o["pasa"], o["filtro"])
    print("s", round(time.time() - t0))


def mide():
    pre = json.loads((RES / "p64_preregistro.json").read_text())
    for f, h in (pre["codigo"] | pre["datos_sha256"]).items():
        assert hashlib.sha256((RES.parent / f).read_bytes()).hexdigest() == h, f"cambió {f}"
    assert not (RES / "p64_resultado.json").exists(), "p64 es una única ejecución"
    w.carga()
    senales()
    puntua()
    H = corre()
    viejo = pd.read_csv(RES / "p51_series.csv", index_col=0).IGUAL
    viejo.index = pd.PeriodIndex(viejo.index, freq="M")
    out, _ = resumen(H)
    out["IGUAL_reproduce_p51_max_dif"] = float((H["IGUAL"].neto - viejo).dropna().abs().max())
    pd.concat({b: h[["neto", "con_prestamo"]] for b, h in H.items()}, axis=1).to_csv(RES / "p64_series.csv")
    (RES / "p64_resultado.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float))
    print(json.dumps(out, indent=1, ensure_ascii=False, default=float))


if __name__ == "__main__":
    {"humo": humo, "mide": mide}[sys.argv[1]]()
