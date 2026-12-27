"""Piloto · paso 52: auditoría de datos. ¿Por qué p32 en nuestro motor y su equivalente en CPZ se parecen poco en 2012-2016?

Solo mide PARECIDO (correlaciones, solape, cobertura). No calcula ni muestra rentabilidades medias ni Sharpe, para no elegir datos por su resultado.
  1. enlaza cada empresa de CPZ con la nuestra por su secuencia de rentabilidades mensuales
  2. compara las 26 características empresa a empresa, con varios desfases
  3. compara la cartera de cada característica (misma construcción) entre CPZ, nuestro motor y JKP (media de mega y large)
  4. escalera: de la cartera IGUAL de CPZ a p32, cambiando una cosa cada vez
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import p50_mezcla as e  # noqa: E402
import p51_pesos as c  # noqa: E402
import p31_diagnostico as p31  # noqa: E402

n, m, RES, MAPA, p32, p33, p39, ref = c.n, c.m, c.RES, e.MAPA, e.p32, e.p33, e.p39, e.ref
INI, FIN = pd.Period("2012-02", "M"), pd.Period("2016-12", "M")
TEMA = {k: t for t, d in c.TEMAS.items() for k in d}
OUT = {}


def nuestro():
    """Panel propio mensual (señal en d, tenencia el mes siguiente) y rentabilidades de cierre de mes a cierre de mes."""
    nom, x, A, PX, sector, _ = ref.segmentos()[0]
    P = ref.puntuaciones("TODOS")
    x = x.merge(P[P.seg == nom][["ticker", "date", "composite"]], on=["ticker", "date"], how="left")
    x["mes"] = pd.PeriodIndex(x.date, freq="M") + 1
    fin = A.groupby(A.index.to_period("M")).tail(1)
    R = (A.ffill().loc[fin.index].where(fin.notna()).pct_change(fill_method=None)).set_axis(fin.index.to_period("M"))
    return x[(x.mes >= INI) & (x.mes <= FIN)], A, PX, sector, R


def cpz():
    """Todas las empresas (no solo las grandes): si no, las nuestras más pequeñas parecerían no tener pareja."""
    p = pd.read_parquet(m.PANEL, columns=["permno", "date", "ret", "Variance"] + n.C26, filters=[("date", ">=", pd.Timestamp("2012-02-01"))])
    p["mes"] = pd.PeriodIndex(p.date, freq="M")
    p["puesto"] = p.groupby("mes").LME.rank(method="first", ascending=False)
    return p


def enlaza(p, R):
    a = p.pivot(index="mes", columns="permno", values="ret")
    b = R.reindex(a.index)
    A0, B0 = np.nan_to_num(a.values), np.nan_to_num(b.values)
    Ma, Mb = np.isfinite(a.values).astype(float), np.isfinite(b.values).astype(float)
    com = Ma.T @ Mb
    dif = ((A0 ** 2).T @ Mb + Ma.T @ (B0 ** 2) - 2 * A0.T @ B0) / np.maximum(com, 1)          # distancia cuadrática media en meses comunes
    dif[com < 6] = np.inf
    i = dif.argmin(0)
    d = dif[i, np.arange(dif.shape[1])]
    seg = np.partition(dif, 1, axis=0)[1]
    ok = (d < .015 ** 2) & (seg > 4 * d)
    t = pd.Series(a.columns[i], b.columns)[ok]
    OUT["enlace"] = {"tickers con precio en 2012-2016": int((Mb.sum(0) >= 6).sum()), "enlazados": int(ok.sum()), "error típico de la rentabilidad mensual (mediana)": float(np.sqrt(np.median(d[ok]))), "repetidos": int(t.duplicated().sum())}
    return t


def compara(p, x, t):
    """Correlación de rangos por empresa y desfase: k = meses de retraso que se aplica a nuestro dato."""
    y = x[["ticker", "mes"] + list(MAPA.values())].copy()
    y["permno"] = y.ticker.map(t)
    j0 = x.assign(permno=x.ticker.map(t))
    cob = j0.permno.notna().mean()
    q = p[p.puesto <= 500]
    par = j0.merge(p[["permno", "mes", "puesto"]], on=["permno", "mes"], how="left")
    OUT["universo"] = {"filas nuestras enlazadas": float(cob), "filas nuestras presentes en CPZ ese mes": float(par.puesto.notna().mean()), "nuestras que están entre las 500 mayores de CPZ": float((par.puesto <= 500).mean()),
                       "500 de CPZ que tenemos": float(q.merge(j0[["permno", "mes"]].drop_duplicates(), on=["permno", "mes"]).shape[0] / len(q))}
    F = {}
    for k in (-1, 0, 1, 3, 6, 12):
        z = y.assign(mes=y.mes + k).merge(p[["permno", "mes"] + n.C26], on=["permno", "mes"])
        F[k] = {a: float(np.nanmean([g[a].corr(g[b], method="spearman") for _, g in z.groupby("mes")])) for a, b in MAPA.items()}
    F = pd.DataFrame(F)
    F.columns = [f"desfase {k}" for k in F]
    F.insert(0, "cobertura", [x[b].notna().mean() for b in MAPA.values()])
    return F


def carteras_cpz():
    c.n.Y1 = 2016
    n.Y1 = 2016
    n.carga()
    n.vols()
    F, W = {}, {}
    for q in n.D["L"]:
        q["G"], q["X26"] = {"B0": np.column_stack([np.ones(len(q["r"])), q["b"]])}, q["X"][:, n.D["usa"]["26"]].astype(float)
        if q["mes"] >= INI:
            ix, M = c.matriz(q)
            F[q["mes"]] = M.T @ q["r"][ix]
    l0 = np.zeros(26)
    for d in c.TEMAS.values():                                 # igual que p51.carga
        j, s = [n.C26.index(k) for k in d], np.array(list(d.values()), float) / len(d)
        l0[j] = s / np.mean([(q["X26"][q["inv"]][:, j] @ s).std() for q in n.D["L"] if q["fecha"].year < c.Y0])
    return pd.DataFrame(F, index=n.C26).T, l0


def carteras_nuestras(x, A, sector, R, l0, permitidas=None, sustituye=None):
    """Misma construcción que CPZ sobre nuestros datos. sustituye: (panel CPZ, enlace) para usar sus rangos en nuestras empresas."""
    dia, C, V, tk = A.pct_change(fill_method=None).values, A.values, A.ffill().values, A.columns
    H, sig = {}, {}
    gr = dict(list(x.groupby("date")))
    fechas = sorted(gr)
    lam = l0
    for k, d in enumerate(fechas):
        y = gr[d]
        i = A.index.get_loc(d)
        col = tk.get_indexer(y.ticker)
        o = np.isfinite(C[i, col]) & np.isfinite(C[i + 1, col])
        if permitidas is not None:
            o &= y.ticker.isin(permitidas).values
        y, col = y[o], col[o]
        mes = y.mes.iloc[0]
        X = np.column_stack([p32.rank_gauss(y[b]).fillna(0).values for b in MAPA.values()])
        v2 = pd.Series(np.nanvar(dia[i - 41:i + 1][:, col], axis=0))
        vol = np.exp(.3 * p32.rank_gauss(v2.fillna(v2.median())).values)                      # pendiente típica de p49; da igual para el parecido
        br = 1 + y.beta_252d.rank(pct=True).fillna(.5).values - .5
        b2 = y.beta_252d.fillna(y.beta_252d.median()).values
        sec = p39.sec_de(sector, A)[col]
        finm = np.flatnonzero(A.index.to_period("M") == mes)[-1]
        r0 = np.nan_to_num(V[finm, col] / V[i, col] - 1)                                       # cierre de la señal a cierre del mes, como CPZ
        r1 = np.nan_to_num(V[min(finm + 1, len(A) - 1), col] / V[i + 1, col] - 1)              # un día más tarde, como p32
        def M(Z, G):
            Gs, Z = G / vol[:, None], Z - Z.mean(0)
            return (Z - Gs @ np.linalg.lstsq(Gs, Z, rcond=None)[0]) / vol[:, None] / len(vol)
        un = np.ones(len(vol))
        base, conb, cons = np.column_stack([un, br]), np.column_stack([un, b2]), np.column_stack([pd.get_dummies(sec).values.astype(float), b2])
        W = M(X, base)
        H[mes] = W.T @ r0
        esc = lambda w: w / np.abs(w).sum()  # noqa: E731
        comp = np.nan_to_num(y.composite.values.astype(float))[:, None]
        w = {"nuestra base": (esc(W @ lam), r0), "+ un día más tarde": (esc(W @ lam), r1), "+ beta real": (esc(M(X, conb) @ lam), r1), "+ neutral a sector": (esc(M(X, cons) @ lam), r1),
             "+ 13 temas y 42 características": (esc(M(comp, cons)[:, 0]), r1)}
        sig[mes] = {a: float(u @ r) for a, (u, r) in w.items()}
    return pd.DataFrame(H, index=n.C26).T, pd.DataFrame(sig).T


def main():
    x, A, PX, sector, R = nuestro()
    p = cpz()
    t = enlaza(p, R)
    F = compara(p, x, t)
    Fc, l0 = carteras_cpz()
    Fn, S = carteras_nuestras(x, A, sector, R, l0)
    GJ, _ = p31.jkp()
    J = GJ["mega_large_media"]
    dirn = pd.read_csv(p31.RAW / "jkp" / "v0_factor_directions.csv").set_index("characteristic").direction
    alias = {"ni_me": "ni_me", "eqpo_me": "eqpo_me", "ope_be": "ope_be", "op_at": "op_at", "capx_gr": "capx_gr1", "ebit_sale": "ebit_sale"}
    for k, b in MAPA.items():
        s = np.sign(l0[n.C26.index(k)])
        F.loc[k, "cartera CPZ-nuestra"] = Fc[k].corr(Fn[k])
        a = alias.get(b, b)
        if a in J:
            z = (J[a] * dirn[a]).reindex(Fc.index)                                          # vuelve al signo del dato
            F.loc[k, "cartera CPZ-JKP"], F.loc[k, "cartera nuestra-JKP"] = Fc[k].corr(z), Fn[k].corr(z)
        F.loc[k, "tema"] = TEMA[k]
        assert s != 0
    ref32 = pd.read_csv(RES / "p50_series.csv", index_col=0)["TODOS_V0"]
    ref32.index = pd.PeriodIndex(ref32.index, freq="M")
    S.insert(0, "CPZ", Fc @ l0)
    S["p32 (100/100, costes)"] = ref32.reindex(S.index)
    K = S.corr()
    OUT["escalera"] = {b: {"con CPZ": float(K.loc[b, "CPZ"]), "con el escalón anterior": float(K.loc[b, S.columns[max(0, i - 1)]])} for i, b in enumerate(S.columns)}
    F.to_csv(RES / "p52_caracteristicas.csv")
    S.to_csv(RES / "p52_series_escalera.csv")
    (RES / "p52_auditoria.json").write_text(json.dumps(OUT, indent=1, ensure_ascii=False))
    pd.set_option("display.width", 250)
    print(json.dumps(OUT, indent=1, ensure_ascii=False))
    print(F.drop(columns="tema").round(2).sort_values("desfase 0").to_string())
    print("medianas", F.drop(columns="tema").median().round(2).to_dict())


if __name__ == "__main__":
    main()
