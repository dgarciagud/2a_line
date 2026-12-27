"""p76 · Cesta de ETF de Darwinex a igual riesgo, sin predicción.
Bloques: BOLSA = 60 % EE. UU. + 26,7 % EFA + 13,3 % EEM; BONOS = 50 % TLT + 50 % TIP (solo TLT mientras TIP no tiene 12 meses); ORO = GLD. Peso de cada bloque inverso a su volatilidad de 36 meses; suman 100 %, sin apalancamiento. Ajuste mensual con datos hasta el cierre del mes anterior.
  FACTORES  PRINCIPAL: EE. UU. = MTUM, VLUE, QUAL y USMV a partes iguales      SPY  lo mismo con SPY
  FILTRO    FACTORES, pero la pieza que en 12 meses no gana a las letras pasa a efectivo al 0 % (no se reparte)
Coste: 8 pb por dólar negociado (0,02 $/acción + 3 pb; prudente para EEM). Severo: 16 pb y 15 % de retención sobre dividendos.
Etapa 1: 1993-07..2011-12. Etapa 2: 2012-01..2026-11, solo si pasa la 1. Etapas: humo | mide. Preregistro: results/p76_preregistro.json."""
import hashlib, json, sys
from pathlib import Path
import numpy as np, pandas as pd
R = Path(__file__).resolve().parents[1]; O, RES = R / "data/processed/p76", R / "results"
FAC = ["MTUM", "VLUE", "QUAL", "USMV"]; RESTO = ["EFA", "EEM", "TLT", "TIP", "GLD"]; COL = FAC + ["SPY"] + RESTO; V = ("FACTORES", "SPY", "FILTRO"); VENT, COSTE = 36, .0008
H1, H2 = ("1993-07", "2011-12"), ("2012-01", "2026-11"); MITAD = (("2012-01", "2019-06"), ("2019-07", "2026-11")); ORO_MEDIAS, ESC = "2000-09", 1.27

def lee():
    P = pd.read_parquet(O / "piezas.parquet")[COL]; rf = pd.read_parquet(O / "letras.parquet").rf.reindex(P.index).ffill(); return P, rf, pd.read_parquet(O / "dividendos.parquet").reindex(P.index)[COL].fillna(0)

def mezclas(v, tip):
    us = {"SPY": .6} if v == "SPY" else {k: .15 for k in FAC}; return {"BOLSA": us | {"EFA": .4 * 2 / 3, "EEM": .4 / 3}, "BONOS": {"TLT": .5, "TIP": .5} if tip else {"TLT": 1.}, "ORO": {"GLD": 1.}}

def pesos(P, rf, v, t):
    """Pesos para el mes P.index[t] con filas anteriores a t."""
    X = P.iloc[t - VENT:t]; m = mezclas(v, X.TIP.iloc[-12:].notna().all()); w, s = pd.Series(0., COL), {}
    for b, d in m.items():
        x = X[list(d)]
        if b == "BONOS": x = x.assign(**{k: x[k].fillna(X.TLT) for k in d})
        assert x.notna().all().all(); z = (x * pd.Series(d)).sum(axis=1)
        if b == "ORO": z = z * np.where(z.index < pd.Period(ORO_MEDIAS, "M"), ESC, 1.)
        s[b] = z.std()
    q = 1 / pd.Series(s); q /= q.sum()
    for b, d in m.items():
        for k, y in d.items(): w[k] = q[b] * y
    if v == "FILTRO": g = (1 + X.iloc[-12:]).prod() > (1 + rf.iloc[t - 12:t]).prod(); w = w * g
    return w

def simula(P, rf, v, tramo, coste=COSTE, div=None):
    a, b = P.index.get_loc(pd.Period(tramo[0], "M")), P.index.get_loc(pd.Period(tramo[1], "M")); w0, H, W = pd.Series(0., COL), [], {}
    for t in range(a, b + 1):
        w = pesos(P, rf, v, t); r = P.iloc[t].fillna(0) - (0 if div is None else .15 * div.iloc[t]); dw = (w - w0).abs().sum(); br = float(w @ r); k = dw * coste; H.append((P.index[t], br, br - k, br - k - rf.iloc[t], dw / 2, w.sum())); W[str(P.index[t])] = w; w0 = w * (1 + r) / (1 + br - k)
    return pd.DataFrame(H, columns=["mes", "bruto", "neto", "exceso", "rotacion", "invertido"]).set_index("mes"), pd.DataFrame(W).T

sh = lambda x: float(x.mean() / x.std() * 12 ** .5)  # noqa: E731
def boot(x, y=None, B=4000, L=6):
    """Bootstrap de bloques de 6 meses: error e intervalo 90 % del Sharpe o de la diferencia."""
    g = np.random.default_rng(76); n = len(x); i = (g.integers(0, n, (B, n // L + 1))[:, :, None] + np.arange(L)).reshape(B, -1)[:, :n] % n; f = lambda q: q[i].mean(1) / q[i].std(1) * 12 ** .5  # noqa: E731
    d = f(x.values) - (0 if y is None else f(y.values)); return {"error": float(d.std()), "IC90": np.percentile(d, [5, 95]).round(3).tolist(), "P<=0": float((d <= 0).mean())}

def ficha(h, w, spy):
    c = (1 + h.neto).cumprod(); return {"Sharpe neto": sh(h.neto), "Sharpe exceso": sh(h.exceso), **{k: v for k, v in boot(h.exceso).items()}, "rent anual": float(c.iloc[-1] ** (12 / len(h)) - 1), "vol": float(h.neto.std() * 12 ** .5), "caída máxima": float((c / np.maximum(c.cummax(), 1) - 1).min()), "peor mes": float(h.neto.min()), "meses positivos": float((h.neto > 0).mean()), "rotación mensual": float(h.rotacion.mean()), "corr SPY": float(h.neto.corr(spy)), "pesos medios": w.mean().round(3).to_dict()}

def corre(P, rf, div, tramo):
    S = {v: simula(P, rf, v, tramo) for v in V}; o = {v: ficha(h, w, P.SPY.reindex(h.index)) for v, (h, w) in S.items()}
    for v in ("SPY", "FILTRO"): x, y = (S["FACTORES"][0].exceso, S[v][0].exceso) if v == "SPY" else (S[v][0].exceso, S["FACTORES"][0].exceso); o["FACTORES - SPY" if v == "SPY" else "FILTRO - FACTORES"] = {"dif": sh(x) - sh(y)} | boot(x, y)
    return S, o

def decide1(o):
    p = "FILTRO" if o["FILTRO - FACTORES"]["dif"] >= .1 else "FACTORES"; return p, o[p]["Sharpe exceso"] >= .4

def decide2(P, rf, div, S, p):
    h = S[p][0].exceso; d = sh(simula(P, rf, p, H2, 2 * COSTE, div)[0].exceso); m = [sh(h[a:b]) for a, b in MITAD]
    f = {"Sharpe en exceso de letras >= 0,60": sh(h) >= .6, "positivo en las dos mitades": min(m) > 0, "caso severo >= 0,45": d >= .45}; return {"mitades": m, "severo": d, "filtro": {k: bool(x) for k, x in f.items()}, "decision": "PASA" if all(f.values()) else "NO_PASA"}

def humo():
    P, rf, div = lee(); g = np.random.default_rng(3); C = (P - P.mean()); nan = P.isna()
    print("huecos en el tramo medido (solo TIP y EFA/EEM antes de existir):", P["1990-07":].isna().sum()[lambda s: s > 0].to_dict()); R2 = []
    for s in range(60):
        X = C.sample(frac=1, random_state=s).set_axis(P.index).fillna(C.TLT.mean()).where(~nan); r = [sh(simula(X, rf * 0, v, H2)[0].exceso) for v in V]; R2.append(r)
    R2 = np.array(R2); print("azar (medias cero, 60 barajados): Sharpe medio", R2.mean(0).round(2), "desviación", R2.std(0).round(2), "| error de las diferencias", (R2[:, 0] - R2[:, 1]).std().round(2), (R2[:, 2] - R2[:, 0]).std().round(2))
    t0 = P.index.get_loc(pd.Period("2015-03", "M")); Y = P.copy(); Y.iloc[t0:] = g.normal(0, .1, Y.iloc[t0:].shape); print("información futura: dif. de pesos hasta 2015-03", max((pesos(P, rf, v, t0) - pesos(Y, rf, v, t0)).abs().max() for v in V), "| mes siguiente", max((pesos(P, rf, v, t0 + 1) - pesos(Y, rf, v, t0 + 1)).abs().max() for v in V))
    # cálculo independiente de un mes con numpy
    X = P.iloc[t0 - 36:t0]; e = X[FAC].values @ np.full(4, .15) + X.EFA.values * .8 / 3 + X.EEM.values * .4 / 3; b = X.TLT.values / 2 + X.TIP.values / 2; q = 1 / np.array([e.std(ddof=1), b.std(ddof=1), X.GLD.values.std(ddof=1)]); q /= q.sum(); w = pesos(P, rf, "FACTORES", t0); print("cálculo independiente: dif.", abs(q - np.array([w[FAC + ["EFA", "EEM"]].sum(), w[["TLT", "TIP"]].sum(), w.GLD])).max())
    for v in V:
        for T in (H1, H2): h, w = simula(P, rf, v, T); print(v, T, "invertido", h.invertido.min().round(3), h.invertido.max().round(3), "rotación mensual", h.rotacion.iloc[1:].mean().round(3), "coste anual %", (h.bruto - h.neto).mean().round(6) * 1200, "bolsa/bonos/oro", w[FAC + ["SPY", "EFA", "EEM"]].sum(axis=1).mean().round(2), w[["TLT", "TIP"]].sum(axis=1).mean().round(2), w.GLD.mean().round(2))
    print("retención 15 %: coste anual %", round((div[H2[0]:] * .15).mul(simula(P, rf, "FACTORES", H2)[1].set_axis(div[H2[0]:].index)).sum(axis=1).mean() * 1200, 2))

def mide():
    pre = json.loads((RES / "p76_preregistro.json").read_text())
    for f, h in (pre["codigo"] | pre["datos_sha256"]).items(): assert hashlib.sha256((R / f).read_bytes()).hexdigest() == h, f"cambió {f}"
    assert not (RES / "p76_resultado.json").exists(), "una única ejecución"
    P, rf, div = lee(); S1, o1 = corre(P, rf, div, H1); p, ok = decide1(o1); o = {"etapa1": o1, "version": p, "pasa1": bool(ok), "decision": "NO_PASA"}; T = {f"1 {v}": h for v, (h, _) in S1.items()}
    if ok: S2, o2 = corre(P, rf, div, H2); d = decide2(P, rf, div, S2, p); o |= {"etapa2": o2 | d, "decision": d["decision"]}; T |= {f"2 {v}": h for v, (h, _) in S2.items()}; S2[p][1].to_csv(RES / "p76_pesos.csv")
    pd.concat(T, axis=1).to_csv(RES / "p76_series.csv"); (RES / "p76_resultado.json").write_text(json.dumps(o, indent=1, ensure_ascii=False)); print(json.dumps(o, indent=1, ensure_ascii=False))

if __name__ == "__main__":
    {"humo": humo, "mide": mide}[sys.argv[1]]()
