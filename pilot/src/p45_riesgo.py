"""Piloto · paso 45: p32 con un modelo de riesgo completo (matriz de covarianzas) en la construcción de la cartera.

La señal (compuesto de p32, dato corregido) no cambia. Cambia el paso de señal a cartera:
  alfa_i = puntuación_i * vol_i (Grinold); w* = S^-1 (alfa - Z nu), con Z = sectores FF12 y beta (neutral exacto), bruto 1 y tope 1 %;
  se opera una fracción THETA de la distancia a w*, elegida por señal retenida menos coste previsto (sin mirar rentabilidades).
Riesgo: S = D (K primeros componentes de la correlación diaria + diagonal) D, con rentabilidades hasta el día de la señal.
Variantes: R1 (principal) todas las acciones; R2 mismas acciones que elige p32 y pesos óptimos; R3 como R1 con S diagonal (ablación).
Etapas: validar (señales placebo, elige ventana y K) | theta (ritmo de operación) | humo | backtest (tras "Lanzar p45"). Preregistro: results/p45_preregistro.json.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p32_referencia as ref  # noqa: E402

p39, p32, p33, p28, RES = ref.p39, ref.c.p32, ref.c.p33, ref.p28, ref.RES
cv, v3 = p32.cv, p32.v3
TEMAS = p39.TEMAS
CAP, BANDA, SEED = .01, .0005, 20261223
CANDIDATOS = {f"PCA{k}_{v}": (v, k) for v in (252, 504) for k in (5, 10, 20)}
F_CFG = RES / "p45_config.json"
SG = {}


def riesgo(R, ventana, K):
    """(vol diaria, cargas B, diagonal específica) de la correlación con K componentes. R: rentabilidades diarias hasta T (T x n)."""
    R = R[-ventana:]
    n = np.isfinite(R).sum(0)
    vol = np.where(n >= 60, np.nanstd(R, axis=0), np.nan)
    vol = np.where(np.isfinite(vol) & (vol > 0), vol, np.nanmedian(vol))
    vol = np.clip(vol, *np.nanquantile(vol, [.01, .99]))
    Z = np.nan_to_num((R - np.nanmean(R, axis=0)) / vol)
    Z = np.clip(Z, -5, 5)
    if K == 0:
        return vol, np.zeros((R.shape[1], 1)), np.ones(R.shape[1])
    U, s, Vt = np.linalg.svd(Z / np.sqrt(len(Z)), full_matrices=False)
    B = Vt[:K].T * s[:K]
    return vol, B, np.clip(1 - (B ** 2).sum(1), .1, None)


def optimo(s, sec, b, vol, B, e, fijo=None):
    """Pesos de máximo cociente alfa/riesgo, neutrales a sector y beta, bruto 1 y tope CAP. fijo = signo obligatorio (R2)."""
    vivos, w = np.ones(len(s), bool), np.zeros(len(s))
    tope = np.zeros(len(s))
    for _ in range(60):
        lib = vivos & (tope == 0)
        ix = np.flatnonzero(lib)
        D = pd.get_dummies(sec[ix]).values.astype(float)
        X = np.column_stack([D, b[ix]])
        Bi, ei = B[ix] * vol[ix, None], e[ix] * vol[ix] ** 2
        inv = lambda M: M / ei[:, None] - (Bi / ei[:, None]) @ np.linalg.solve(np.eye(Bi.shape[1]) + Bi.T @ (Bi / ei[:, None]), Bi.T @ (M / ei[:, None]))  # noqa: B023,E731
        a = s[ix] * vol[ix]
        SX, Sa = inv(X), inv(a[:, None])[:, 0]
        # pesos en el tope: su exposición y su covarianza entran como constantes, a la escala de la solución anterior
        w = np.zeros(len(s))
        if tope.any():
            it = np.flatnonzero(tope)
            wt = np.sign(tope[it]) * CAP
            Bt = (B[it] * vol[it, None]).T @ wt
            Sc = inv((Bi @ Bt)[:, None])[:, 0]
            Xt = np.column_stack([(sec[it][:, None] == np.unique(sec[ix])[None, :]).astype(float), b[it]]).T @ wt
            G = np.linalg.pinv(X.T @ SX)
            base, dirn = -Sc - SX @ (G @ (Xt - X.T @ Sc)), Sa - SX @ (G @ (X.T @ Sa))
            objetivo = 1 - CAP * len(it)
            lo, hi = 0., 1.
            while np.abs(base + hi * dirn).sum() < objetivo and hi < 1e12:
                hi *= 2
            for _ in range(60):
                m = (lo + hi) / 2
                lo, hi = (m, hi) if np.abs(base + m * dirn).sum() < objetivo else (lo, m)
            w[ix], w[it] = base + hi * dirn, wt
        else:
            w[ix] = Sa - SX @ (np.linalg.pinv(X.T @ SX) @ (X.T @ Sa))
            w /= np.abs(w).sum()
        if fijo is not None and (w * fijo < 0).any():
            vivos &= ~(w * fijo < 0)
            tope[~vivos] = 0
            continue
        mas = lib & (np.abs(w) > CAP * (1 + 1e-9))
        if not mas.any():
            break
        tope[mas] = np.sign(w[mas])
    return w


def betas(x, sec, act):
    b = x.beta.values.astype(float).copy()
    for q in np.unique(sec):
        mm = sec == q
        ok = mm & act & np.isfinite(b)
        b[mm] = np.where(np.isfinite(b[mm]), b[mm], np.median(b[ok]) if ok.any() else 1.0)
    return np.where(np.isfinite(b), b, 1.0)


def meses(A, p):
    """Para cada señal: índice de ejecución, fin de tenencia, puntuación, beta y acciones operables (como p33.simula)."""
    fechas = sorted(p.date.unique())
    g, pos, C = dict(list(p.groupby("date"))), A.index.get_indexer(fechas) + 1, A.values
    for k, d in enumerate(fechas):
        i = pos[k]
        j = pos[k + 1] if k + 1 < len(pos) else len(A) - 1
        if j <= i:
            break
        x = g[d].set_index("ticker").reindex(A.columns)
        s = x.composite.values.astype(float)
        yield k, d, i, j, x, s, np.isfinite(s) & np.isfinite(C[i - 1]) & np.isfinite(C[i])


def simula(A, PX, sec, p, variante, ventana, K, theta):
    R, V = A.pct_change(fill_method=None).values, A.ffill().values
    W, Wp, H = np.zeros(A.shape[1]), np.zeros(A.shape[1]), []
    for k, d, i, j, x, s, act in meses(A, p):
        r, b = np.nan_to_num(V[j] / V[i] - 1), betas(x, sec, act)
        ix = np.flatnonzero(act)
        full = riesgo(R[:i, ix], ventana, K)                                      # R[:i] acaba en el día de la señal
        ixf = ix
        vol, B, e = riesgo(R[:i, ix], ventana, 0) if variante == "R3" else full
        fijo = None
        if variante == "R2":
            t = cv.objetivo(s, sec, b, act, Wp)
            Wp = t
            q = t[ix] != 0
            ix, vol, B, e, fijo = ix[q], vol[q], B[q], e[q], np.sign(t[ix][q])
        w = np.zeros(len(W))
        w[ix] = optimo(s[ix], sec[ix], b[ix], vol, B, e, fijo)
        paso = W + (theta if k else 1.) * (w - W)
        if variante == "R2":
            paso[w == 0] = 0.
        opera = act & ((np.abs(paso - W) > BANDA) | (k == 0))
        if variante == "R2":
            opera &= w != 0                                  # las que salen se cierran enteras
        new = np.where(opera, paso, W)
        new[~act if variante != "R2" else w == 0] = 0.
        new = v3.neutraliza(new, opera, sec, b)
        new = new / max(np.abs(new).sum(), 1.)
        dw = new - W
        bps = np.clip(.02 / PX.values[i] * 1e4 + 6, None, 40)
        bps = np.where(np.isfinite(bps), bps, 40)
        bruto, coste = float(new @ r), float(np.abs(dw) @ bps / 1e4)
        u = new[ixf] * full[0]
        prev = dict(alfa=float(s[ixf] @ u), sd=float(np.sqrt(((full[1].T @ u) ** 2).sum() + (full[2] * u ** 2).sum())))   # previsión en T
        H.append(dict(senal=d, bruto=bruto, coste=coste, neto=bruto - coste, rotacion=np.abs(dw).sum() / 2, gross=np.abs(new).sum(),
                      n=int((np.abs(new) > 1e-6).sum()), max_peso=np.abs(new).max(), neto_mercado=new.sum(), beta=float(new @ b), **prev))
        W = new * (1 + r) / (1 + bruto - coste)
    h = pd.DataFrame(H)
    h.index = pd.DatetimeIndex(h.senal).to_period("M") + 1
    return h


# ---------------------------------------------------------------- validación con señales placebo
def placebo_seg(n):
    nom, x, A, PX, sector, f = SG["seg"][n]
    q = SG["P"][SG["P"].seg == nom].reset_index(drop=True)
    sec, R = p39.sec_de(sector, A), A.pct_change(fill_method=None).values
    T, filas = q[TEMAS].fillna(0).values, []
    p = q[["ticker", "date", "composite", "beta"]].dropna(subset=["composite"])
    fechas_q = dict(list(q.reset_index().groupby("date")["index"]))
    S = SG["pesos"] @ T.T                                    # cada placebo: pesos y signos al azar, fijos en el tiempo
    for k, d, i, j, xx, s0, act in meses(A, p):
        if k % 2:                                            # un mes de cada dos: suficiente y rápido
            continue
        b, ix = betas(xx, sec, act), np.flatnonzero(act)
        jx = pd.Series(fechas_q[d].values, index=q.ticker.values[fechas_q[d].values]).reindex(A.columns[ix]).values
        rd = np.nan_to_num(R[i + 1:j + 1])
        M = {c: riesgo(R[:i, ix], *c_) for c, c_ in CANDIDATOS.items()}
        M["DIAGONAL"] = riesgo(R[:i, ix], 252, 0)
        vref = M["DIAGONAL"][0]
        for u in range(len(S)):
            z = S[u][jx]
            z = (z - z.mean()) / z.std()
            s = np.full(A.shape[1], np.nan)
            s[ix] = z
            w = {"P32": cv.objetivo(s, sec, b, act, np.zeros(A.shape[1]))[ix]}
            w["P32"] = w["P32"] / np.abs(w["P32"]).sum()
            pred = {"P32": np.nan}
            for c, (vol, B, e) in M.items():
                w[c] = optimo(z, sec[ix], b[ix], vol, B, e)
                pred[c] = np.sqrt(((w[c] * vol) @ B @ (B.T @ (w[c] * vol))) + (e * (w[c] * vol) ** 2).sum())
            for c in w:
                rp = rd[:, ix] @ w[c]
                filas.append((nom, d, u, c, float(z * vref @ w[c]), float((rp ** 2).mean()), float(rp.sum() ** 2 / len(rp)), pred[c]))
    return filas


def validar():
    SG["seg"], SG["P"] = ref.segmentos(), ref.puntuaciones()
    rng = np.random.default_rng(SEED)
    SG["pesos"] = rng.choice([-1., 1.], (12, 13)) * rng.uniform(.5, 1.5, (12, 13))
    with ProcessPoolExecutor(3, mp_context=get_context("fork")) as ex:
        F = pd.DataFrame(sum(ex.map(placebo_seg, range(3)), []), columns=["seg", "date", "u", "modelo", "alfa", "var_d", "var_m", "pred"])
    g = F.groupby(["modelo", "u"]).agg(alfa=("alfa", "mean"), var_d=("var_d", "mean"), var_m=("var_m", "mean"))
    g["cociente"], g["cociente_m"] = g.alfa / g.var_d ** .5, g.alfa / g.var_m ** .5
    base = g.loc["P32"]
    out = {}
    for m in F.modelo.unique():
        z = F[F.modelo == m]
        out[m] = {"cociente_vs_P32": float((g.loc[m].cociente / base.cociente).mean()), "min_placebo": float((g.loc[m].cociente / base.cociente).min()),
                  "cociente_vs_P32_mensual": float((g.loc[m].cociente_m / base.cociente_m).mean()), "vol_diaria_anualizada": float((z.var_d.mean() * 252) ** .5),
                  "sesgo_vol_real/prevista": float((z.var_d.mean() / (z.pred ** 2).mean()) ** .5) if m != "P32" else None}
    print(pd.DataFrame(out).T.astype(float).round(3).to_string())
    mejor = max(CANDIDATOS, key=lambda m: out[m]["cociente_vs_P32"])
    F_CFG.write_text(json.dumps({"validacion_placebo": out, "modelo_riesgo": mejor, "ventana": CANDIDATOS[mejor][0], "K": CANDIDATOS[mejor][1]}, indent=1, ensure_ascii=False))
    print("ELEGIDO", mejor)


# ---------------------------------------------------------------- ritmo de operación, humo y backtest
VAR = ("R1", "R2", "R3")
BR = ("TODOS", "LISTA_DARWINEX")
N_PRUEBAS_MUESTRA = 27       # 24 hasta p42 + R1-R3


def _sim(k):
    v, n, b, th = k
    nom, x, A, PX, sector, f = SG["seg"][n]
    P = SG[b]
    p = P[P.seg == nom][["ticker", "date", "composite", "beta"]].dropna(subset=["composite"])
    sec = p39.sec_de(sector, A)
    if v == "P32":
        return k, p33.simula(A, PX, sec, p)
    c = SG["cfg"]
    return k, simula(A, PX, sec, p, v, c["ventana"], c["K"], th)


def corre(ks):
    with ProcessPoolExecutor(4, mp_context=get_context("fork")) as ex:
        r = list(ex.map(_sim, ks))
    H = {}
    for (v, n, b, th), h in r:
        H.setdefault((v, b, th), []).append(h)
    return {k: pd.concat(h).sort_index() for k, h in H.items()}


def carga():
    SG["seg"], SG["cfg"] = ref.segmentos(), json.loads(F_CFG.read_text())
    for b in BR:
        SG[b] = ref.puntuaciones(b)


def theta():
    """Fija THETA por variante sin mirar rentabilidades: máximo de S0 * retención(theta) - coste/vol prevista.
    retención = (alfa prevista / riesgo previsto) frente a operar todo; S0 = 0,53, el Sharpe bruto conocido de p32 (sin suponer mejora)."""
    carga()
    gr, S0, ses = [.15, .25, .4, .55, .7, .85, 1.], .53, SG["cfg"]["validacion_placebo"][SG["cfg"]["modelo_riesgo"]]["sesgo_vol_real/prevista"]
    H = corre([(v, n, "TODOS", t) for v in VAR for t in gr for n in range(3)])
    out = {"S0": S0, "rejilla": gr}
    for v in VAR:
        q = {t: float((h.alfa / h.sd).iloc[6:].mean()) for t in gr for h in [H[(v, "TODOS", t)]]}
        c = {t: float(h.coste.iloc[6:].mean() * 12 / (h.sd.iloc[6:].mean() * ses * 252 ** .5)) for t in gr for h in [H[(v, "TODOS", t)]]}
        util = {t: S0 * q[t] / q[1.] - c[t] for t in gr}
        t = max(util, key=util.get)
        h = H[(v, "TODOS", t)]
        out[v] = {"theta": t, "retencion": {k: round(x / q[1.], 3) for k, x in q.items()}, "coste_en_sharpe": {k: round(x, 3) for k, x in c.items()},
                  "utilidad": {k: round(x, 3) for k, x in util.items()}, "rotacion": float(h.rotacion.mean()), "bruto_medio": float(h.gross.mean()),
                  "valores": float(h.n.mean()), "peso_max": float(h.max_peso.max()), "neto_max": float(h.neto_mercado.abs().max()), "beta_max": float(h.beta.abs().max())}
    SG["cfg"]["theta"] = out
    F_CFG.write_text(json.dumps(SG["cfg"], indent=1, ensure_ascii=False))
    print(json.dumps(out, indent=0))


def boot_dif(a, b, B=10000, L=6):
    """p de una cola de Sharpe(a) > Sharpe(b): bootstrap circular por bloques de la diferencia, centrado."""
    X, rng, n = np.column_stack([a, b]), np.random.default_rng(SEED), len(a)
    d = lambda Y: (Y[..., 0].mean(-1) / Y[..., 0].std(-1) - Y[..., 1].mean(-1) / Y[..., 1].std(-1)) * 12 ** .5  # noqa: E731
    ix = ((rng.integers(0, n, (B, int(np.ceil(n / L))))[:, :, None] + np.arange(L)) % n).reshape(B, -1)[:, :n]
    o, s = d(X), d(X[ix])
    return float(o), float((1 + ((s - o) >= o).sum()) / (B + 1)), float(s.std())


def backtest(humo=False):
    carga()
    th = {v: SG["cfg"]["theta"][v]["theta"] for v in VAR} | {"P32": 0}
    if humo:                 # puntuaciones cambiadas entre acciones con una permutación fija en el tiempo: sin información, misma persistencia
        rng = np.random.default_rng(3)
        for b in BR:
            tk = SG[b].ticker.unique()
            m = dict(zip(tk, rng.permutation(tk)))
            q = SG[b][["seg", "date", "ticker", "composite"]].rename(columns={"composite": "c2", "ticker": "t2"})
            z = SG[b].assign(t2=SG[b].ticker.map(m)).merge(q, on=["seg", "date", "t2"], how="left")
            SG[b] = z.assign(composite=z.c2.fillna(0.).where(z.composite.notna()))
    H = {(v, b): h for (v, b, _), h in corre([(v, n, b, th[v]) for n in range(3) for b in BR for v in ("P32", *VAR)]).items()}
    R = {"preregistro": "results/p45_preregistro.json", "humo": humo, "L3": {}}
    ant = pd.read_csv(RES / "p32_referencia.csv", index_col=0)
    ant.index = pd.PeriodIndex(ant.index, freq="M")
    R["P32_reproduce_referencia_max_dif"] = {b: float((H[("P32", b)].neto - ant[b]).abs().max()) for b in BR}
    tr = {"2012-02..2018-01": ("2012-01", "2018-01"), "2018-02..2021-12": ("2018-02", "2021-12"), "2022-01..2026-11": ("2022-01", "2026-11")}
    for b in BR:
        for v in ("P32", *VAR):
            h, h0 = H[(v, b)], H[("P32", b)]
            assert not h.index.duplicated().any() and h.index.equals(h0.index)
            e = {"neto": p28.met(h.neto), "bruto_L2": p28.met(h.bruto), "coste_anual": float(h.coste.mean() * 12), "rotacion": float(h.rotacion.mean()), "gross": float(h.gross.mean()),
                 **{f"neto {n}": p28.met(h.neto[(h.index >= pd.Period(a, "M")) & (h.index <= pd.Period(z, "M"))])["sharpe"] for n, (a, z) in tr.items()}}
            if v != "P32":
                o, pv, se = boot_dif(h.neto.values, h0.neto.values)
                o2, pv2, _ = boot_dif(h.bruto.values, h0.bruto.values)
                e |= {"valores": float(h.n.mean()), "dif_neto": o, "p_neto": pv, "error_dif": se, "dif_bruto": o2, "p_bruto": pv2, "corr": float(h.neto.corr(h0.neto))}
            R["L3"].setdefault(b, {})[v] = e
    N = pd.DataFrame({f"{b}_{v}": h.neto for (v, b), h in H.items()})
    T = [c for c in N if c.startswith("TODOS")]
    R["PBO_TODOS_S10"] = p39.pbo_cscv(N[T].dropna(), S=10)
    mejor = max(("P32", *VAR), key=lambda v: R["L3"]["TODOS"][v]["neto"]["sharpe"])
    R["DSR_mejor"] = {"variante": mejor, "N": N_PRUEBAS_MUESTRA, "dsr": p28.dsr(H[(mejor, "TODOS")].neto.values, N_PRUEBAS_MUESTRA)}
    FF = p39.ff_mensual()
    R["spanning_TODOS"] = {v: p39.spanning(H[(v, "TODOS")].neto, FF) for v in ("P32", *VAR)}
    e, l = R["L3"]["TODOS"]["R1"], R["L3"]["LISTA_DARWINEX"]["R1"]
    R["decision"] = "NO_AYUDA"
    if e["neto"]["sharpe"] >= .30 and e["dif_neto"] >= .10 and l["dif_neto"] > 0:
        R["decision"] = "SUSTITUYE" if e["p_neto"] < .05 else "INDICIO" if e["p_neto"] < .15 else "NO_AYUDA"
    if humo:
        print("HUMO ok | claves", len(R), "| rotación", {v: round(R["L3"]["TODOS"][v]["rotacion"], 3) for v in ("P32", *VAR)}, "| meses", len(N),
              "| Sharpe neto barajado", {v: round(R["L3"]["TODOS"][v]["neto"]["sharpe"], 2) for v in ("P32", *VAR)}, "| vol", {v: round(R["L3"]["TODOS"][v]["neto"]["vol"], 4) for v in ("P32", *VAR)}, "| error de la diferencia", {v: round(R["L3"]["TODOS"][v]["error_dif"], 2) for v in VAR})
        return
    N.to_csv(RES / "p45_series_netas.csv")
    (RES / "p45_resultado.json").write_text(json.dumps(R, indent=1, ensure_ascii=False, default=str))
    print("DECISION", R["decision"], "|", {v: round(R["L3"]["TODOS"][v]["neto"]["sharpe"], 2) for v in ("P32", *VAR)})


if __name__ == "__main__":
    {"validar": validar, "theta": theta, "humo": lambda: backtest(True), "backtest": backtest}[sys.argv[1]]()
