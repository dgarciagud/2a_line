"""p73 · Prueba completa: LightGBM + optimizador con y sin las seis señales contables trimestrales. Modelo, parámetros, objetivo, riesgo, costes, gamma y kappa de p69/p70 sin cambios; solo crecen las entradas de 26 a 32.
ETAPA 1 (filtro, datos académicos): CPZ, 800 más negociadas, 1987-2016. Señales de OSAP, cierre del mes anterior.
  M4 las 26 (p69) | M4Q PRINCIPAL 26 + 6 trimestrales | ROT1, ROT2 controles: las seis de otra empresa (mismo reparto y persistencia, sin información)
ETAPA 2 (solo si la 1 pasa): lista de Darwinex, 2020-07..2026-11, como p70. Trimestrales de OSAP hasta 2016 y de la SEC desde 2017.
Etapas: humo1 semilla prima base | futuro1 | humo2 semilla prima base | futuro2 | mide1 | mide2. Preregistro: results/p73_preregistro.json."""
import hashlib, json, sys, time
from multiprocessing import get_context
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import p70_darwinex as d  # noqa: E402  (fija años hasta 2016 en CPZ y hasta 2026 en total)
import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from p73_senales import Q  # noqa: E402

p, n, a, b, p28, RES, resid = d.p, d.n, d.a, d.b, d.p28, d.RES, d.resid
R, CTX, NQ = RES.parent, get_context("fork"), len(Q)
O, DO = R / "data/processed/p73", R / "data/raw/osap_firma"
VAR = {"M4": None, "M4Q": 0, "ROT1": 1, "ROT2": 2}
P1 = {"1987-2016": (1987, 2016), "1987-2003": (1987, 2003), "2004-2016": (2004, 2016), "2004-2011": (2004, 2011), "2012-2016": (2012, 2016)}
SEM = 73


def osap():
    s = pd.read_parquet(DO / "senales.parquet", columns=["permno", "yyyymm"] + Q[:4]).merge(pd.read_parquet(DO / "trimestrales2.parquet"), on=["permno", "yyyymm"], how="outer")
    s = s.merge(pd.read_parquet(O.parent / "p56/enlace.parquet")[["fid", "permno"]], on="permno").replace([np.inf, -np.inf], np.nan)
    assert not s.duplicated(["fid", "yyyymm"]).any()
    return {m: g.set_index("fid")[Q] for m, g in s.groupby("yyyymm")}


def pon(q, T, ids):
    """Seis columnas en puestos gaussianos dentro del mes (sin dato = 0) y las dos versiones giradas: a cada empresa, las de la siguiente en un orden al azar fijo."""
    Z = np.column_stack([n.m.p32.rank_gauss(T[c]).fillna(0).values for c in Q]).astype("float32") if len(T) else np.zeros((len(q["col"]), NQ), "float32")
    q["Q"], q["dato"] = [Z], T.notna().mean().values
    for s in (1, 2):
        o = np.argsort(np.random.default_rng([SEM, s]).permutation(ids)[q["col"]]); g = np.empty_like(Z); g[o] = Z[np.roll(o, 1)]; q["Q"].append(g)


def añade_cpz(L, S):
    f = pd.read_parquet(a.F, columns=["date", "fid", "tam", "vol", "inmo"]); f["pv"] = f.vol.where(~f.inmo).groupby(f.date).rank(method="first", ascending=False)
    f = f[(f.date < f"{a.Y1 + 1}-01-01") & ((f.tam <= n.N_APRENDE) | (f.pv <= a.N_VOL))]; ids = np.sort(f.fid.unique()); g = {k: np.sort(x.fid.values) for k, x in f.groupby("date")}
    for q in L:
        fid = ids[q["col"]]; assert (fid == g[q["fecha"]]).all()
        k = q["mes"] - 1; T = S.get(k.year * 100 + k.month)
        pon(q, (T if T is not None else pd.DataFrame(columns=Q, dtype=float)).reindex(fid), n.D["R"].shape[1])


def planta(prima, base=0.):
    """Primas inventadas: base en partes iguales de las 26; prima, solo visible en las trimestrales (media de sorpresa de beneficios y roaq)."""
    for q in n.D["L"]:
        x = q["s"]["x"]
        for k in ("r", "rx"):
            if base and k in q: q[k] = q[k] + base * q["vol"] * (x - x.mean()) / x.std()
        z = q["Q"][0][:, 0] + q["Q"][0][:, 4]
        if prima and z.std() > 0:
            z = (z - z.mean()) / z.std()
            for k in ("r", "rx"):
                if k in q: q[k] = q[k] + prima * q["vol"] * z


def predice(t):
    v, y = t; L, j = n.D["L"], VAR[v]
    ent = lambda q: q["O"]["800"]["F"] if j is None else np.hstack([q["O"]["800"]["F"], q["Q"][j][q["O"]["800"]["ix"]]])  # noqa: E731
    tr = [q for q in L if q["fecha"].year < y]
    ys = [q["O"]["800"]["y"] for q in tr]; w = np.concatenate([np.full(len(o), 1000 / len(o), "float32") for o in ys])
    f = lgb.train({**n.LGB, "num_threads": 1}, lgb.Dataset(np.vstack([ent(q) for q in tr]), np.concatenate(ys).astype("float32"), weight=w), n.ARBOLES)
    out = {}
    for k, q in enumerate(L):
        if q["fecha"].year == y:
            o = q["O"]["800"]; z = f.predict(ent(q)); z = resid(o["G"] / o["s"][:, None], z - z.mean()); out[k] = z / z.std() if z.std() > 0 else z
    return v, out, (f.feature_importance("gain") / f.feature_importance("gain").sum())[26:].sum() if j is not None else 0.


def aprende(vs, desde, hasta):
    p.monta(); G = {}
    with CTX.Pool(4) as po:
        for v, o, g in po.imap_unordered(predice, [(v, y) for y in range(hasta, desde - 1, -1) for v in vs]):
            p.PRE.setdefault(("800", v), {}).update(o); G.setdefault(v, []).append(g)
    return {v: float(np.mean(x)) for v, x in G.items()}


# ---------------------------------------------------------------- etapa 1
def carga1(signos=None, prima=0., base=0.):
    a.Y1 = b.Y1 = p.Y1 = 2016; a.carga(signos); añade_cpz(n.D["L"], osap()); planta(prima, base); n.vols()


def corre1():
    b.prepara, b.INI = p.prepara, 1986; b.OPT.update({f"800_{v}": (f"800_{v}", True) for v in VAR})
    with CTX.Pool(4) as po:
        return {v[4:]: h for v, h in po.map(b.simula, [f"800_{v}" for v in VAR], chunksize=1)}


def resumen1(H, G):
    sh, L = lambda x: float(p28.met(x)["sharpe"]), n.D["L"]; ks = [k for k, q in enumerate(L) if q["fecha"].year >= 1987]  # noqa: E731
    I = pd.DataFrame({v: [p.ic(p.PRE[("800", v)][k], L[k]["O"]["800"]["y"]) for k in ks] for v in VAR}, index=[L[k]["mes"] for k in ks]).fillna(0.)
    H = {v: p.tramo(h, 1987, 2016) for v, h in H.items()}; H["ROT"] = pd.DataFrame({c: (H["ROT1"][c] + H["ROT2"][c]) / 2 for c in ("neto", "bruto", "coste", "rotacion")})
    o = {"carteras": {v: {k: sh(p.tramo(h, *z).neto) for k, z in P1.items()} | {"bruto": sh(h.bruto), "coste_anual": float(h.coste.mean() * 12), "rotacion": float(h.rotacion.mean()), "vol": float(h.neto.std() * 12 ** .5)} for v, h in H.items()}, "peso_trimestrales_en_el_modelo": G, "IC": {v: {k: float(p.tramo(I, *z)[v].mean()) for k, z in P1.items()} for v in VAR}, "difs": {}}
    dif = lambda x, y, z: dict(zip(("dif", "p", "error"), map(float, p.boot_dif(p.tramo(H[x], *z).neto.values, p.tramo(H[y], *z).neto.values))))  # noqa: E731
    sr = lambda v, z: o["carteras"][v][z]  # noqa: E731
    for x, y in (("M4Q", "M4"), ("M4Q", "ROT1"), ("M4Q", "ROT2"), ("ROT1", "M4"), ("ROT2", "M4")):
        o["difs"][f"{x} - {y}"] = {k: dif(x, y, z) for k, z in P1.items()}
    e = o["difs"]["M4Q - M4"]
    f = {"mejora >= 0,10 en 1987-2016": e["1987-2016"]["dif"] >= .1, "con p < 0,025": e["1987-2016"]["p"] < .025, "mejora >= 0,10 en 2004-2016": e["2004-2016"]["dif"] >= .1, "gana a los dos controles en 2004-2016": sr("M4Q", "2004-2016") > max(sr("ROT1", "2004-2016"), sr("ROT2", "2004-2016")), "neto >= 0,60 en 2004-2016": sr("M4Q", "2004-2016") >= .6}
    o["filtro"], o["pasa"] = {k: bool(x) for k, x in f.items()}, bool(all(f.values()))
    return o, H, I


def humo1(sem=1, prima=0., base=0.):
    t0 = time.time(); carga1(int(sem), float(prima), float(base)); G = aprende(VAR, 1977, 2016); t1 = time.time(); H = corre1(); o, D, _ = resumen1(H, G)
    x = pd.DataFrame({q["fecha"]: q["dato"] for q in n.D["L"]}, index=Q).T; print("== etapa 1", sem, prima, base, "pasa", o["pasa"], "peso trimestrales", {k: round(z, 2) for k, z in G.items()}); 
    if not float(prima): print("cobertura", x.groupby(x.index.year // 10 * 10).mean().round(2).to_string())
    print(pd.DataFrame(o["carteras"]).T.round(3).to_string()); print({k: {t: (round(y["dif"], 2), round(y["error"], 2), round(y["p"], 3)) for t, y in e.items() if t in ("1987-2016", "2004-2016")} for k, e in o["difs"].items()}, "sin converger", {v: float(H[v].mal.mean()) for v in H}, "s", round(t1 - t0), round(time.time() - t0), flush=True)


def futuro1():
    """Cambia todo desde enero de 1995 (rentabilidades y trimestrales): la predicción de ese enero no usa rentabilidades nuevas; la de diciembre de 1994, nada nuevo."""
    carga1(1, .003); p.monta(); A = [predice(("M4Q", y))[1] for y in (1994, 1995)]; g = np.random.default_rng(7)
    for q in n.D["L"]:
        if q["fecha"].year >= 1995:
            q["r"] = g.normal(0, .1, len(q["r"]))
            if q["fecha"] >= pd.Timestamp("1995-02-01"): q["Q"][0] = q["Q"][0][::-1].copy()
    n.vols(); p.monta(); B = [predice(("M4Q", y))[1] for y in (1994, 1995)]; k = min(A[1])
    print("información futura, etapa 1: 1994", max(float(np.abs(A[0][i] - B[0][i]).max()) for i in A[0]), "enero de 1995", float(np.abs(A[1][k] - B[1][k]).max()))


# ---------------------------------------------------------------- etapa 2
def carga2(signos=None, prima=0., altera=None, base=0.):
    a.Y1, b.Y1, p.Y1 = 2016, 2026, 2026; org = d.meses
    S = pd.read_parquet(O / "sec.parquet"); S = {pd.Period(m, "M"): g.set_index("cik")[Q] for m, g in S.groupby("mes")}
    if altera is not None:
        g = np.random.default_rng(5); S = {m: (T if m <= pd.Period(altera, "M") else pd.DataFrame(g.normal(size=T.shape), T.index, T.columns)) for m, T in S.items()}
    def meses(x, A, PX, off, l0, sp=None, lista=False):
        L = org(x, A, PX, off, l0, sp, lista); ck = {(t, pd.Period(f, "M")): c for t, f, c in zip(x.ticker, x.date, x.cik)}
        for q in L:
            m = q["mes"] - 1; q["cik"] = np.array([int(ck[t, m]) for t in A.columns[q["col"] - off]]); q["T"] = S[m].reindex(q["cik"]).reset_index(drop=True)
        return L
    d.meses = meses
    try: d.carga(signos, 0., altera)
    finally: d.meses = org
    L = n.D["L"]; cp = [q for q in L if "T" not in q]; N = n.D["R"].shape[1]; añade_cpz(cp, osap())
    for q in L:
        if "T" in q: pon(q, q.pop("T"), N)
    planta(prima, base); n.vols()


def corre2(vs=("M4", "M4Q")):
    b.INI = 2020; d.V.clear(); d.V.update({v: (v, True) for v in vs})
    with CTX.Pool(4) as po:
        return po.map(d.simula, list(vs), chunksize=1)


def resumen2(H):
    sh = lambda x: float(p28.met(x)["sharpe"]); T = {"todo": (d.INI, d.FIN), "2020-07..2023-08": (d.INI, pd.Period("2023-08", "M")), "2023-09..2026-11": (pd.Period("2023-09", "M"), d.FIN)}  # noqa: E731
    o = {"carteras": {v: {k: sh(h.neto[slice(*z)]) for k, z in T.items()} | {"bruto": sh(h.bruto), "costes x2": sh(h.bruto - 2 * h.coste), "con préstamo": sh(h.neto - h.cortos * d.CORTO_PRESTAMO / 12), "rent": float(h.neto.mean() * 12), "vol": float(h.neto.std() * 12 ** .5), "coste": float(h.coste.mean() * 12), "rotacion": float(h.rotacion.mean()), "gross": float(h.gross.mean()), "acciones": float(h.n.mean()), "beta_real": float(h.beta_real.abs().mean()), "positivos": float((h.neto > 0).mean()), "peor_mes": float(h.neto.min()), "caida": float(((1 + h.neto).cumprod() / (1 + h.neto).cumprod().cummax() - 1).min()), "IC": float(h.ic.mean()), "DSR_N32": float(p28.dsr(h.neto.values, 32))} for v, h in H.items()}}
    o["M4Q - M4"] = dict(zip(("dif", "p", "error"), map(float, p.boot_dif(H["M4Q"].neto.values, H["M4"].neto.values)))); e = o["carteras"]["M4Q"]
    f = {"Sharpe neto >= 0,60": e["todo"] >= .6, "positivo en las dos mitades": min(e["2020-07..2023-08"], e["2023-09..2026-11"]) > 0, "Sharpe >= 0,30 con costes dobles": e["costes x2"] >= .3, "mejora a p70": o["M4Q - M4"]["dif"] > 0}
    o["filtro"], o["decision"] = {k: bool(x) for k, x in f.items()}, "PASA" if all(f.values()) else "NO_PASA"
    return o


def humo2(sem=1, prima=0., base=0.):
    t0 = time.time(); carga2(int(sem), float(prima), base=float(base)); G = aprende(("M4", "M4Q"), 1977, 2026); X = corre2(); H = {v: h for v, h, _ in X}; o = resumen2(H)
    print("== etapa 2", sem, prima, base, o["decision"], G, "meses", len(H["M4Q"]), "cobertura desde 2020-07", dict(zip(Q, np.mean([q["dato"] for q in n.D["L"] if q["mes"] >= d.INI], 0).round(2))))
    print(pd.DataFrame(o["carteras"]).T[["todo", "bruto", "costes x2", "rotacion", "gross", "acciones", "vol", "IC"]].round(3).to_string(), o["M4Q - M4"], "sin converger", int(H["M4Q"].mal.sum()), "neutral", H["M4Q"].neutral.max(), "s", round(time.time() - t0), flush=True)


def futuro2():
    S = []
    for alt in (None, pd.Timestamp("2023-07-03")):
        p.PRE.clear(); carga2(1, .003, alt); aprende(("M4Q",), 2015, 2023); p.PRE[("800", "M4Q")] |= {k: p.PRE[("800", "M0")][k] for k, q in enumerate(n.D["L"]) if 1977 <= q["fecha"].year < 2015}
        for k, q in enumerate(n.D["L"]):
            if q["fecha"].year > 2023: p.PRE[("800", "M4Q")][k] = p.PRE[("800", "M0")][k]
        b.INI = 2020; d.V.clear(); d.V["M4Q"] = ("M4Q", True); S.append(d.simula("M4Q")[2])
    x, y = S; f = lambda c: max(abs(x[m].get(t, 0) - y[m].get(t, 0)) for m in x if c(m) for t in set(x[m]) | set(y[m]))  # noqa: E731
    print("información futura, etapa 2: pesos hasta 2023-07", f(lambda m: m <= "2023-07"), "| después", f(lambda m: m > "2023-08"))


# ---------------------------------------------------------------- medida
def comprueba():
    pre = json.loads((RES / "p73_preregistro.json").read_text())
    for f, h in (pre["codigo"] | pre["datos_sha256"]).items():
        assert hashlib.sha256((R / f).read_bytes()).hexdigest() == h, f"cambió {f}"


def mide1():
    comprueba(); assert not (RES / "p73_etapa1.json").exists(), "una única ejecución"
    carga1(); G = aprende(VAR, 1977, 2016); H = corre1(); o, D, I = resumen1(H, G)
    v = pd.read_csv(RES / "p69_series.csv", header=[0, 1], index_col=0)[("800_M4", "neto")].dropna().astype(float); w = H["M4"].neto; w.index = w.index.astype(str); j = v.index.intersection(w.index); o["reproduce_p69"] = {"meses": len(j), "dif_max": float((v[j] - w[j]).abs().max())}
    pd.concat({k: h[["bruto", "neto"]] for k, h in D.items()}, axis=1).to_csv(RES / "p73_etapa1_series.csv"); (RES / "p73_etapa1.json").write_text(json.dumps(o, indent=1, ensure_ascii=False)); print(json.dumps(o, indent=1, ensure_ascii=False))


def mide2():
    comprueba(); assert json.loads((RES / "p73_etapa1.json").read_text())["pasa"], "la etapa 1 no pasó"; assert not (RES / "p73_etapa2.json").exists(), "una única ejecución"
    carga2(); aprende(("M4", "M4Q"), 1977, 2026); X = corre2(); H = {v: h for v, h, _ in X}; o = resumen2(H)
    pd.concat(H, axis=1).to_csv(RES / "p73_etapa2_series.csv"); (RES / "p73_etapa2.json").write_text(json.dumps(o, indent=1, ensure_ascii=False)); print(json.dumps(o, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    {k: globals()[k] for k in ("humo1", "humo2", "futuro1", "futuro2", "mide1", "mide2")}[sys.argv[1]](*sys.argv[2:])
