"""Piloto · paso 67: ¿mejoran los 11 temas de p32 al pasar de las 500 mayores a las 800 más negociadas? CPZ, 1987-2011.

Imita la lista de Darwinex: se elige por volumen en dólares del mes y sin inmobiliarias. Misma puntuación, neutralidad (mercado y beta), tope y banda que IGUAL en p49/p51. No se aprende ni se ajusta nada; ritmo 1.
  IGUAL    referencia: las 500 mayores por tamaño
  AMPLIA   PRINCIPAL: las 800 con más volumen, sin inmobiliarias
  VOL500   control: las 500 con más volumen, sin inmobiliarias (separa elegir por volumen de tener más empresas)
  NUEVAS   descriptiva: solo las de AMPLIA que no están entre las 500 mayores
Costes: 10 pb por dólar negociado en las 500 mayores y 20 pb en el resto (columna neto); con 10 pb en todas, solo informativo (neto10).
Etapas: humo | mide. Preregistro: results/p67_preregistro.json."""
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
Y0, YD, Y1, N_VOL = 1977, 1987, 2011, 800
TR = {"1987-2003": (1987, 2003), "2004-2011": (2004, 2011)}
BR = ("IGUAL", "AMPLIA", "VOL500", "NUEVAS")
CARO = .0020
F = RES.parent / "data/processed/p67_volumen.parquet"


def carga(signos=None):
    """Como p49.carga + p51.carga, con la población = 1.000 mayores por tamaño más las 800 por volumen."""
    todas = [c for c in pd.read_parquet(n.m.PANEL, filters=[("date", "==", pd.Timestamp("1990-01-31"))]).columns
             if c not in ("date", "permno", "ret", "split", "rdate", "ret_dm", "y_rank", "n_t", "w_t")]
    p = pd.read_parquet(n.m.PANEL, columns=["permno", "date", "ret"] + todas, filters=[("date", "<", pd.Timestamp(f"{Y1 + 1}-01-01"))])
    p = p.merge(pd.read_parquet(F, columns=["date", "permno", "fid", "tam", "vol", "inmo"]), on=["date", "permno"], how="left", validate="1:1")
    p["pv"] = p.vol.where(~p.inmo).groupby(p.date).rank(method="first", ascending=False)
    p = p[(p.tam <= n.N_APRENDE) | (p.pv <= N_VOL)].sort_values(["date", "fid"]).reset_index(drop=True)
    assert not p.duplicated(["date", "fid"]).any()
    Z = np.column_stack([n.gauss(p, c) for c in todas])
    ids, L, g = np.sort(p.fid.unique()), [], np.random.default_rng([n.SEED, signos or 0])
    j26 = [todas.index(c) for c in n.C26]
    for d, ix in p.groupby("date").indices.items():
        t, v, r = p.tam.values[ix], p.pv.values[ix], p.ret.values[ix].astype(float)
        X = Z[ix]
        b = 1 + pd.Series(X[:, todas.index("Beta")]).rank(pct=True).values - .5
        L.append(dict(fecha=d, mes=pd.Period(d, "M"), col=np.searchsorted(ids, p.fid.values[ix]), X=X, X26=X[:, j26].astype(float), r=r, b=b, G={"B0": np.column_stack([np.ones(len(ix)), b])},
                      U={"IGUAL": t <= 500, "AMPLIA": v <= N_VOL, "VOL500": v <= 500, "NUEVAS": (v <= N_VOL) & (t > 500)}, c=np.where(t <= 500, n.COSTE, CARO)))
    n.D.update(L=L, R=np.empty((len(L), len(ids))), cols=todas)
    n.vols()
    l0 = np.zeros(26)
    for d in w.TEMAS.values():
        j, s = [n.C26.index(c) for c in d], np.array(list(d.values()), float) / len(d)
        l0[j] = s / np.mean([(q["X26"][q["U"]["IGUAL"]][:, j] @ s).std() for q in L if q["fecha"].year < Y0])
    for q in L:
        q["s"] = {"x": q["X26"] @ (l0 / len(w.TEMAS))}
        if signos is not None:
            q["r"] = (q["r"] - q["r"].mean()) * g.choice([-1., 1.])


def simula(b):
    """Motor de p49 con ritmo 1, grupo de empresas b y coste por acción. Lo que sale del grupo se vende."""
    n.BRAZOS["x"] = (("B0", "x"),)
    N = n.D["R"].shape[1]
    W, H, cu = np.zeros(N), [], np.full(N, CARO)
    for q in n.D["L"]:
        if q["fecha"].year < Y0:
            continue
        q["inv"] = q["U"][b]
        ix, x = n.objetivo(q, "x")
        col, tgt, act, r = q["col"], np.zeros(N), np.zeros(N, bool), np.zeros(N)
        tgt[col[ix]], act[col[ix]], r[col], cu[col] = x, True, q["r"], q["c"]
        op = act & ((np.abs(tgt - W) > n.BANDA) | (not H))
        new = np.where(op, tgt, W)
        new[~act] = 0.
        A = np.zeros((N, 2))
        A[col] = q["G"]["B0"]
        new[op] -= A[op] @ np.linalg.solve(A[op].T @ A[op], A.T @ new)
        new /= max(np.abs(new).sum(), 1.)
        dw = np.abs(new - W)
        bruto, k10, k = float(new @ r), dw.sum() * n.COSTE, float(dw @ cu)
        H.append(dict(mes=q["mes"], bruto=bruto, neto=bruto - k, neto10=bruto - k10, coste=k, rotacion=dw.sum() / 2, gross=np.abs(new).sum(), n=int((np.abs(new) > 1e-6).sum()), max_peso=np.abs(new).max(),
                      neto_mercado=abs(new.sum()), beta=abs(float(new @ A[:, 1])), empresas=len(ix), fuera500=float(np.abs(new[col[~q["U"]["IGUAL"]]]).sum())))
        W = new * (1 + r) / (1 + bruto - k10)
    return b, pd.DataFrame(H).set_index("mes")


def corre():
    with ProcessPoolExecutor(4, mp_context=get_context("fork")) as ex:
        return dict(ex.map(simula, BR))


def resumen(H):
    D = {b: tramo(h, YD, Y1) for b, h in H.items()}
    out = {}
    for b, h in D.items():
        out[b] = {"neto": p28.met(h.neto), "bruto": p28.met(h.bruto)["sharpe"], "neto10": p28.met(h.neto10)["sharpe"], "coste_anual": float(h.coste.mean() * 12), "rotacion": float(h.rotacion.mean()), "empresas": float(h.empresas.mean()),
                  "peso_fuera_de_las_500": float(h.fuera500.mean()), "corr_con_IGUAL": float(h.bruto.corr(D["IGUAL"].bruto)), **{f"neto {k}": p28.met(tramo(h, *v).neto)["sharpe"] for k, v in TR.items()}}
    for a, b in (("AMPLIA", "IGUAL"), ("VOL500", "IGUAL"), ("AMPLIA", "VOL500")):
        e = {}
        for k, (y, z) in {"1987-2011": (YD, Y1), **TR}.items():
            for col in ("neto", "neto10", "bruto") if k == "1987-2011" else ("neto",):
                o, pv, se = boot_dif(tramo(D[a], y, z)[col].values, tramo(D[b], y, z)[col].values)
                e[f"{k} {col}"] = {"dif": o, "p": pv, "error": se}
        out[f"{a} - {b}"] = e
    t = out["AMPLIA - IGUAL"]
    f = {"mejora >= 0,10": t["1987-2011 neto"]["dif"] >= .1, "mejora > 0 en 2004-2011": t["2004-2011 neto"]["dif"] > 0, "NUEVAS: t >= 2 neto": out["NUEVAS"]["neto"]["t_NW6"] >= 2, "NUEVAS > 0 en 2004-2011": out["NUEVAS"]["neto 2004-2011"] > 0}
    out["filtro"], out["pasa"] = {k: bool(x) for k, x in f.items()}, bool(all(f.values()))
    return out, D


def humo():
    t0 = time.time()
    carga(1)                                                              # signo de cada mes al azar: conserva riesgo y correlaciones, borra primas
    H = corre()
    out, D = resumen(H)
    for q in n.D["L"]:
        q["inv"] = q["U"]["IGUAL"]
    n.BRAZOS["x"] = (("B0", "x"),)
    print("IGUAL igual que el motor de p49, dif. máx.", float((n.simula(("x", 1.))[1].neto - H["IGUAL"].neto10).abs().max()))
    for b, h in D.items():
        print(f"{b:7s} meses {len(h)} empresas {h.empresas.min()}-{h.empresas.max()} con peso {h.n.mean():.0f} rot {h.rotacion.mean():.3f} coste {h.coste.mean() * 12:.4f} (10 pb {(h.bruto - h.neto10).mean() * 12:.4f}) gross {h.gross.min():.3f} máx {h.max_peso.max():.4f} mercado {h.neto_mercado.max():.0e} beta {h.beta.max():.0e}"
              f" fuera de las 500 {h.fuera500.mean():.2f} | placebo Sharpe bruto {p28.met(h.bruto)['sharpe']:.2f} vol {h.bruto.std() * 12 ** .5:.4f} corr IGUAL {h.bruto.corr(D['IGUAL'].bruto):.3f}")
    for k, e in out.items():
        if " - " in k:
            print(k, {t: round(x["error"], 3) for t, x in e.items()})
    r0 = [q["r"] for q in n.D["L"]]
    for nom, m500, mnue in (("igual en todas", .001, .001), ("solo en las 500", .001, 0.), ("la mitad en las nuevas", .001, .0005)):
        for q, r in zip(n.D["L"], r0):
            q["r"] = r + np.where(q["U"]["IGUAL"], m500, mnue) * q["s"]["x"] / q["s"]["x"].std()
        o, _ = resumen(corre())
        print("prima plantada", nom, "| bruto", {b: round(o[b]["bruto"], 2) for b in BR}, "| neto", {b: round(o[b]["neto"]["sharpe"], 2) for b in BR}, "| mejora neta", round(o["AMPLIA - IGUAL"]["1987-2011 neto"]["dif"], 3), "pasa", o["pasa"])
    print("s", round(time.time() - t0))


def mide():
    pre = json.loads((RES / "p67_preregistro.json").read_text())
    for f, h in (pre["codigo"] | pre["datos_sha256"]).items():
        assert hashlib.sha256((RES.parent / f).read_bytes()).hexdigest() == h, f"cambió {f}"
    assert not (RES / "p67_resultado.json").exists(), "p67 es una única ejecución"
    carga()
    H = corre()
    out, _ = resumen(H)
    viejo = pd.read_csv(RES / "p51_series.csv", index_col=0).IGUAL
    viejo.index = pd.PeriodIndex(viejo.index, freq="M")
    out["IGUAL_corr_con_p51"] = float(H["IGUAL"].neto10.corr(viejo))
    pd.concat({b: h[["bruto", "neto", "neto10"]] for b, h in H.items()}, axis=1).to_csv(RES / "p67_series.csv")
    (RES / "p67_resultado.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float))
    print(json.dumps(out, indent=1, ensure_ascii=False, default=float))


if __name__ == "__main__":
    {"humo": humo, "mide": mide}[sys.argv[1]]()
