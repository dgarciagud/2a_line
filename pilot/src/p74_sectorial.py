"""p74 · Neutralidad sectorial en la última versión (p73 M4Q: LightGBM con 26 + 6 trimestrales y optimizador). Parámetros, costes, gamma y kappa sin cambios.
  BASE     p73 M4Q: neutral a mercado y beta
  SECTOR   PRINCIPAL: el modelo aprende la rentabilidad DENTRO de cada sector y el optimizador obliga a que cada sector sume cero (12 sectores FF) y la beta también
  CARTERA  descriptiva: mismas predicciones que BASE; solo el optimizador es neutral a sector
Sectores: en CPZ, industria SIC de 2 dígitos de la época (grupos de IndMom de OSAP; unas 21 con 10 o más empresas, el resto juntas). En S&P 500 y Darwinex, 12 sectores según el SIC de la SEC (los de menos de 5 empresas, juntos).
Dos partes en una sola ejecución: A) CPZ, 800 más negociadas, 1987-2016; B) lista de Darwinex, 2020-07..2026-11.
Etapas: humo semilla prima base | futuro | mide. Preregistro: results/p74_preregistro.json."""
import json, pickle, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import p73_completa as c  # noqa: E402
import hashlib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

p, n, a, b, d, p28, RES, R = c.p, c.n, c.a, c.b, c.d, c.p28, c.RES, c.R
V3 = ("BASE", "SECTOR", "CARTERA")
c.VAR.update(BASE=0, SECTOR=0, CARTERA=0)


def sectores_cpz(L):
    """Industria SIC de 2 dígitos de la época: mismo IndMom (OSAP) el mes anterior al de la rentabilidad = misma industria. Sin dato: 'resto'."""
    f = pd.read_parquet(a.F, columns=["date", "fid", "tam", "vol", "inmo"]); f["pv"] = f.vol.where(~f.inmo).groupby(f.date).rank(method="first", ascending=False)
    ids = np.sort(f.fid[(f.date < "2017-01-01") & ((f.tam <= n.N_APRENDE) | (f.pv <= a.N_VOL))].unique())
    e = pd.read_parquet(R / "data/processed/p56/enlace.parquet")[["fid", "permno"]].drop_duplicates("fid").set_index("fid").permno.reindex(ids).values
    s = {k: g.drop_duplicates("permno").set_index("permno").IndMom for k, g in pd.read_parquet(R / "data/raw/osap_firma/indmom.parquet").groupby("yyyymm")}
    for q in L:
        m = q["mes"] - 1; z = s[m.year * 100 + m.month].reindex(e[q["col"]]).values; q["sec"], q["min"] = np.where(np.isfinite(z), z.astype(str), "resto"), 10


def sectores_propios(L):
    seg = [(x[0], x[2].columns, pd.Series(x[4])) for x in d.ref.segmentos()[:2]]; sec = pd.Series(pickle.loads((c.O.parent / "p70/precios.pkl").read_bytes())[4]); off = min(q["col"].min() for q in L)
    base = n.D["off"] - sum(len(s[1]) for s in seg); assert base <= off
    lim = np.cumsum([base] + [len(s[1]) for s in seg]); tk = np.array(n.D["tickers"])
    for q in L:
        if "tk" in q:
            z = sec.reindex(q["tk"])
        else:
            i = 0 if q["col"].max() < lim[1] else 1; z = seg[i][2].reindex(seg[i][1][q["col"] - lim[i]])
        q["sec"], q["min"] = z.fillna("Other").replace("?", "Other").values.astype(str), 5


def neutraliza():
    """Cambia las restricciones de cada mes: cada sector suma cero (en lugar de solo el total) y beta. Los grupos con menos de q["min"] empresas del grupo operable van juntos."""
    for q in n.D["L"]:
        ix = np.flatnonzero(q["U"]["AMPLIA"]); s = q["sec"].astype(object).copy(); v, k = np.unique(s[ix].astype(str), return_counts=True); s[~np.isin(s.astype(str), v[k >= q["min"]])] = "juntos"
        s = s.astype(str); u, k = np.unique(s[ix], return_counts=True)
        if len(u) > 1 and k.min() < q["min"]: s[s == u[k.argmin()]] = u[k.argmax()]; u = np.unique(s[ix])
        q["sec2"] = s; q["G"]["B0"] = np.column_stack([(s == z).astype(float) for z in u] + [q["b"]])


def pasos(parte, desde, hasta):
    """Aprende y simula las tres versiones; mide la apuesta neta por sectores de cada una."""

    def una(vs):
        if parte == "A":
            b.prepara, b.INI = p.prepara, 1986; b.OPT.update({f"800_{v}": (f"800_{v}", True) for v in vs})
            with c.CTX.Pool(3) as po: return {v[4:]: h for v, h in po.map(b.simula, [f"800_{v}" for v in vs], chunksize=1)}, {}
        X = c.corre2(vs); return {v: h for v, h, _ in X}, {v: w for v, _, w in X}
    c.aprende(("BASE",), desde, hasta); H, W = una(("BASE",)); neutraliza(); p.PRE[("800", "CARTERA")] = dict(p.PRE[("800", "BASE")])
    c.aprende(("SECTOR",), desde, hasta); h, w = una(("SECTOR", "CARTERA")); H.update(h); W.update(w)
    if parte == "B":
        s = {str(q["mes"]): dict(zip(q["tk"], q["sec"])) for q in n.D["L"] if "tk" in q}
        for v in W: H[v]["apuesta_sectorial"] = [pd.Series(W[v][str(m)]).groupby(s[str(m)]).sum().abs().sum() if W[v][str(m)] else 0. for m in H[v].index]
    return H, W


def carga(parte, sig=None, prima=0., base=0., altera=None):
    p.PRE.clear()
    if parte == "A":
        c.carga1(sig, prima, base); sectores_cpz(n.D["L"])
    else:
        c.carga2(sig, prima, altera, base); L = n.D["L"]; sectores_cpz([q for q in L if "cik" not in q]); sectores_propios([q for q in L if "cik" in q])


def resume(HA, HB):
    sh = lambda x: float(p28.met(x)["sharpe"]); HA = {v: p.tramo(h, 1987, 2016) for v, h in HA.items()}  # noqa: E731
    T = {"todo": (d.INI, d.FIN), "2020-07..2023-08": (d.INI, pd.Period("2023-08", "M")), "2023-09..2026-11": (pd.Period("2023-09", "M"), d.FIN)}; dif = lambda x, y: dict(zip(("dif", "p", "error"), map(float, p.boot_dif(x.values, y.values))))  # noqa: E731
    o = {"A": {v: {k: sh(p.tramo(h, *z).neto) for k, z in c.P1.items()} | {"bruto": sh(h.bruto), "vol": float(h.neto.std() * 12 ** .5), "rotacion": float(h.rotacion.mean())} for v, h in HA.items()}, "B": {v: {k: sh(h.neto[slice(*z)]) for k, z in T.items()} | {"bruto": sh(h.bruto), "costes x2": sh(h.bruto - 2 * h.coste), "con préstamo": sh(h.neto - h.cortos * d.CORTO_PRESTAMO / 12), "rent": float(h.neto.mean() * 12), "vol": float(h.neto.std() * 12 ** .5), "coste": float(h.coste.mean() * 12), "rotacion": float(h.rotacion.mean()), "gross": float(h.gross.mean()), "acciones": float(h.n.mean()), "apuesta_sectorial": float(h.apuesta_sectorial.mean()), "positivos": float((h.neto > 0).mean()), "peor_mes": float(h.neto.min()), "caida": float(((1 + h.neto).cumprod() / (1 + h.neto).cumprod().cummax() - 1).min()), "IC": float(h.ic.mean()), "DSR_N33": float(p28.dsr(h.neto.values, 33))} for v, h in HB.items()}, "difs": {}}
    for v in ("SECTOR", "CARTERA"):
        o["difs"][f"{v} - BASE"] = {f"A {k}": dif(p.tramo(HA[v], *z).neto, p.tramo(HA["BASE"], *z).neto) for k, z in c.P1.items()} | {f"B {k}": dif(HB[v].neto[slice(*z)], HB["BASE"].neto[slice(*z)]) for k, z in T.items()}
    e = o["B"]["SECTOR"]; f = {"Darwinex: Sharpe neto >= 0,60": e["todo"] >= .6, "Darwinex: positivo en las dos mitades": min(e["2020-07..2023-08"], e["2023-09..2026-11"]) > 0, "Darwinex: >= 0,30 con costes dobles": e["costes x2"] >= .3, "datos antiguos: no pierde más de 0,10 en 2004-2016": o["difs"]["SECTOR - BASE"]["A 2004-2016"]["dif"] > -.1}
    o["filtro"], o["decision"] = {k: bool(x) for k, x in f.items()}, "PASA" if all(f.values()) else "NO_PASA"
    return o


def todo(sig=None, prima=0., base=0.):
    carga("A", sig, prima, base); HA, _ = pasos("A", 1977, 2016); x = [np.unique(q["sec2"]).size for q in n.D["L"] if q["fecha"].year >= 1987]; carga("B", sig, prima, base); HB, W = pasos("B", 1977, 2026); return HA, HB, W, x


def humo(sem=2, prima=0., base=.0025):
    t0 = time.time(); HA, HB, _, x = todo(int(sem), float(prima), float(base)); o = resume(HA, HB); print("==", sem, prima, base, o["decision"], "sectores por mes en A", min(x), max(x))
    for k in "AB": print(pd.DataFrame(o[k]).T.round(3).to_string())
    print({k: {t: (round(y["dif"], 2), round(y["error"], 2)) for t, y in e.items() if t in ("A 1987-2016", "A 2004-2016", "B todo")} for k, e in o["difs"].items()}, "neutral máx.", {v: (float(HA[v].neutral.max()), float(HB[v].neutral.max())) for v in HA}, "sin converger", {v: (int(HA[v].mal.sum()), int(HB[v].mal.sum())) for v in HA}, "s", round(time.time() - t0), flush=True)


def futuro():
    S = []
    for alt in (None, pd.Timestamp("2023-07-03")):
        carga("B", 1, .003, 0., alt); neutraliza(); c.aprende(("SECTOR",), 2018, 2023); P = p.PRE[("800", "SECTOR")]; P |= {k: p.PRE[("800", "M0")][k] for k, q in enumerate(n.D["L"]) if q["fecha"].year in range(1977, 2018) or q["fecha"].year > 2023}
        b.INI = 2020; d.V.clear(); d.V["SECTOR"] = ("SECTOR", True); S.append(d.simula("SECTOR")[2])
    x, y = S; f = lambda g: max(abs(x[m].get(t, 0) - y[m].get(t, 0)) for m in x if g(m) for t in set(x[m]) | set(y[m]))  # noqa: E731
    print("información futura: pesos hasta 2023-07", f(lambda m: m <= "2023-07"), "| después", f(lambda m: m > "2023-08"))


def mide():
    pre = json.loads((RES / "p74_preregistro.json").read_text())
    for f, h in (pre["codigo"] | pre["datos_sha256"]).items(): assert hashlib.sha256((R / f).read_bytes()).hexdigest() == h, f"cambió {f}"
    assert not (RES / "p74_resultado.json").exists(), "una única ejecución"
    HA, HB, W, _ = todo(); o = resume(HA, HB); q = lambda f, H, v: float((pd.read_csv(RES / f, header=[0, 1], index_col=0)[(v, "neto")].iloc[-len(H):].astype(float).values - H.neto.values).__abs__().max())  # noqa: E731
    o["reproduce_p73"] = {"A": q("p73_etapa1_series.csv", p.tramo(HA["BASE"], 1987, 2016), "M4Q"), "B": q("p73_etapa2_series.csv", HB["BASE"], "M4Q")}
    pd.concat({f"A_{v}": h[["bruto", "neto"]] for v, h in HA.items()}, axis=1).to_csv(RES / "p74_series_A.csv"); pd.concat(HB, axis=1).to_csv(RES / "p74_series_B.csv"); (c.O.parent / "p74_posiciones.json").write_text(json.dumps(W))
    (RES / "p74_resultado.json").write_text(json.dumps(o, indent=1, ensure_ascii=False)); print(json.dumps(o, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    {"humo": humo, "futuro": futuro, "mide": mide}[sys.argv[1]](*sys.argv[2:])
