"""Piloto · paso 28: neutralidad por grupo industrial y señales sectoriales (preregistro results/p28_preregistro.json).

A: v4 neutral por grupo industrial.  B: señales sectoriales limpias (tamaño, beta, momentum, reversión, BM).
C: v4 + B con pesos de riesgo de 2012-2019.  Spanning de B (secundario).  Supervivencia de B en AlgoSeek 2018-2021.
Reutiliza el motor de la réplica de Muse1 sin modificarlo (cartera_v4.monta/simula/objetivo).
"""
import json
import sys
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RES, OUTD = ROOT / "results", ROOT / "data" / "processed" / "p28"
OUTD.mkdir(parents=True, exist_ok=True)
REP = Path("/home/user/replica_muse1/parte2/replica")
sys.path[:0] = [str(REP / "study_v4_2026-12-15" / "scripts"), str(REP / "study_v3_2026-12-15" / "scripts"), str(REP)]
import cartera_v4 as cv  # noqa: E402
import v3  # noqa: E402
bf = v3.bf
CF_REP = REP / "study_2026-12-14" / "data" / "edgar_companyfacts"
CF_PIL = ROOT / "data" / "raw" / "edgar" / "companyfacts"

T_ID = ["ContractWithCustomerLiabilityCurrent", "ContractWithCustomerLiability", "DeferredRevenueCurrent"]
T_INV = ["InventoryNet"]
T_RPO = ["RevenueRemainingPerformanceObligation"]
T_RD = ["ResearchAndDevelopmentExpense", "ResearchAndDevelopmentExpenseExcludingAcquiredInProcessCost"]
T_LOAN = ["LoansAndLeasesReceivableNetReportedAmount", "FinancingReceivableExcludingAccruedInterestAfterAllowanceForCreditLoss"]
SW, SEMI, HW, CAP = "Software y servicios", "Semiconductores y equipos", "Hardware y equipos tecnológicos", "Bienes de capital"
SAL = ["Equipos y servicios sanitarios", "Farmacéuticas, biotecnología y ciencias de la vida"]
CONS = ["Distribución y retail discrecional", "Bienes duraderos y confección", "Automóviles y componentes"]
BANK = "Bancos"
SENAL_GRUPOS = {"dif_ingreso": [SW], "emision": [SW], "inventario": [SEMI, HW, CAP] + CONS, "pedidos": [CAP],
                "id_capital": SAL, "prestamos": [BANK]}
SIGNO = {"dif_ingreso": 1, "emision": -1, "inventario": -1, "pedidos": 1, "id_capital": 1, "prestamos": -1}
GRUPOS_B = sorted({g for v in SENAL_GRUPOS.values() for g in v})
CTRL = ["log_mktcap", "beta", "Mom12m", "rev1m", "BM"]


# ---------------------------------------------------------------- EDGAR
def hechos(path, tags):
    if not path.exists():
        return {}
    u = json.loads(path.read_text()).get("facts", {}).get("us-gaap", {})
    out = {}
    for t in tags:
        L = []
        for f in u.get(t, {}).get("units", {}).get("USD", []):
            if "end" in f and "filed" in f and f.get("val") is not None:
                e, fl = pd.Timestamp(f["end"]).date(), pd.Timestamp(f["filed"]).date()
                s = pd.Timestamp(f["start"]).date() if "start" in f else None
                L.append((e, fl, s, (e - s).days if s else None, float(f["val"])))
        if L:
            out[t] = L
    return out


def instante(L, corte, atras_dias=0, ref=None, tol=45):
    """Saldo: el último conocido (atras=0) o el de un cierre ~atras días antes de ref (±tol), última versión conocida."""
    if atras_dias == 0:
        return bf.latest_instant(L, corte)
    if ref is None:
        return np.nan, None
    obj = ref - timedelta(days=atras_dias)
    el = [f for f in L if f[1] <= corte and abs((f[0] - obj).days) <= tol]
    if not el:
        return np.nan, None
    m = min(abs((f[0] - obj).days) for f in el)
    c = [f for f in el if abs((f[0] - obj).days) == m]
    b = max(c, key=lambda f: f[1])
    return b[4], b[0]


def ttm_par(qs, corte):
    """Ventas TTM a la última fecha y un año antes, con la serie trimestral conocida al corte."""
    qs = [(e, v) for e, v in qs if e <= corte]
    if len(qs) < 8 or (corte - qs[-1][0]).days > 200:
        return np.nan, np.nan

    def suma(i):
        if i < 3:
            return np.nan
        q = qs[i - 3:i + 1]
        if not (240 <= (q[-1][0] - q[0][0]).days <= 400) or max((q[k + 1][0] - q[k][0]).days for k in range(3)) > 150:
            return np.nan
        return sum(v for _, v in q)
    i = len(qs) - 1
    obj = qs[i][0] - timedelta(days=365)
    j = min(range(len(qs)), key=lambda k: abs((qs[k][0] - obj).days))
    if abs((qs[j][0] - obj).days) > 45:
        return suma(i), np.nan
    return suma(i), suma(j)


def senales_empresa(cik, grupo, fechas, cf_dir, mktcap, assets, emision):
    """Señales sectoriales de una empresa en cada fecha (corte = fecha - 1 día)."""
    path = cf_dir / f"CIK{cik:010d}.json"
    H = hechos(path, T_ID + T_INV + T_RPO + T_RD + T_LOAN)
    bf.CACHE = cf_dir
    F = bf.load_facts(cik) if path.exists() else {}
    rev = F.get("revenue", [])
    rd = sorted([f for t in T_RD for f in H.get(t, []) if f[3] and 350 <= f[3] <= 380], key=lambda f: f[1])
    loans = [f for t in T_LOAN for f in H.get(t, [])]
    out = []
    for d in fechas:
        corte = d.date() - timedelta(days=1)
        r = {"date": d}
        usa = [s for s, gs in SENAL_GRUPOS.items() if grupo in gs]
        s0 = s1 = np.nan
        if {"inventario", "pedidos"} & set(usa):
            s0, s1 = ttm_par(bf.quarters(rev, corte), corte)
        if "dif_ingreso" in usa:
            for t in T_ID:
                if t in H:
                    v0, e0 = instante(H[t], corte)
                    v1, _ = instante(H[t], corte, 365, e0)
                    if np.isfinite(v0) and np.isfinite(v1):
                        a = assets.get(d, np.nan)
                        r["dif_ingreso"] = (v0 - v1) / a if a and a > 0 else np.nan
                        break
        if "emision" in usa:
            r["emision"] = emision.get(d, np.nan)
        if "inventario" in usa and "InventoryNet" in H:
            v0, e0 = instante(H["InventoryNet"], corte)
            v1, _ = instante(H["InventoryNet"], corte, 365, e0)
            if v1 and v1 > 0 and s1 and s1 > 0 and np.isfinite(v0) and np.isfinite(s0):
                r["inventario"] = (v0 / v1 - 1) - (s0 / s1 - 1)
        if "pedidos" in usa and T_RPO[0] in H:
            v0, e0 = instante(H[T_RPO[0]], corte)
            v1, _ = instante(H[T_RPO[0]], corte, 365, e0)
            if s0 and s0 > 0 and s1 and s1 > 0 and np.isfinite(v0) and np.isfinite(v1):
                r["pedidos"] = v0 / s0 - v1 / s1
        if "id_capital" in usa and rd:
            por_fin = {}
            for f in rd:
                if f[1] <= corte:
                    por_fin[f[0]] = f[4]                          # orden por presentación: queda la última versión
            if por_fin:
                e0 = max(por_fin)
                if (corte - e0).days <= 400 and por_fin[e0] > 0:
                    cap = 0.
                    for k in range(5):
                        c = [e for e in por_fin if abs((e - (e0 - timedelta(days=365 * k))).days) <= 45]
                        if c:
                            cap += (1 - .2 * k) * por_fin[min(c, key=lambda e: abs((e - (e0 - timedelta(days=365 * k))).days))]
                    m = mktcap.get(d, np.nan)
                    r["id_capital"] = cap / m if m and m > 0 else np.nan
        if "prestamos" in usa and loans:
            v0, e0 = instante(loans, corte)
            v3_, _ = instante(loans, corte, 1095, e0)
            if v3_ and v3_ > 0 and np.isfinite(v0):
                r["prestamos"] = v0 / v3_ - 1
        out.append(r)
    return out


# ---------------------------------------------------------------- normalización y limpieza
def rg(x):
    return pd.Series(stats.norm.ppf(x.rank(pct=True).clip(.001, .999)), index=x.index)


def limpia(S, ctrl, grupo_de):
    """S: ticker,date,señales; ctrl: ticker,date,controles (sin signo). Devuelve compuesto por (ticker,date)."""
    x = S.merge(ctrl, on=["ticker", "date"], how="left")
    x["grupo"] = x.ticker.map(grupo_de)
    for c in CTRL:
        x["c_" + c] = x.groupby("date")[c].transform(lambda s: rg(s).where(s.notna())).fillna(0)
    zc = []
    for s in SENAL_GRUPOS:
        if s not in x:
            continue
        z = pd.Series(np.nan, index=x.index)
        for d, g in x[x[s].notna()].groupby("date"):
            v = SIGNO[s] * g[s]
            v = v.clip(*v.quantile([.01, .99]))
            r = v.groupby(g.grupo).transform(rg)
            G = pd.get_dummies(g.grupo, dtype=float).values
            X = np.column_stack([G] + [g["c_" + c].values for c in CTRL])
            if len(g) >= X.shape[1] + 10:
                res = r.values - X @ np.linalg.lstsq(X, r.values, rcond=None)[0]
            else:
                res = (r - r.groupby(g.grupo).transform("mean")).values
            sd = res.std()
            z.loc[g.index] = res / sd if sd > 0 else np.nan
        x["z_" + s] = z
        zc.append("z_" + s)
    x["composite"] = x[zc].mean(axis=1, skipna=True)
    x["composite"] = x.groupby("date").composite.transform(lambda s: (s - s.mean()) / s.std(ddof=0))
    return x


# ---------------------------------------------------------------- métricas
def nw_t(x, L=6):
    x = np.asarray(x, float)
    n, u = len(x), x - x.mean()
    g = [u[k:] @ u[:n - k] / n for k in range(L + 1)]
    v = g[0] + 2 * sum((1 - k / (L + 1)) * g[k] for k in range(1, L + 1))
    return x.mean() / np.sqrt(v / n)


def met(m):
    m = m.dropna()
    e = (1 + m).cumprod()
    return {"meses": len(m), "ret_anual": float(m.mean() * 12), "vol": float(m.std() * 12 ** .5),
            "sharpe": float(m.mean() / m.std() * 12 ** .5), "t_NW6": float(nw_t(m.values)),
            "max_dd": float((e / e.cummax().clip(lower=1) - 1).min())}


def dsr(m, N):
    m = np.asarray(m)
    sr = m.mean() / m.std()
    g = np.euler_gamma
    em = np.sqrt(1 / len(m)) * ((1 - g) * stats.norm.ppf(1 - 1 / N) + g * stats.norm.ppf(1 - 1 / (N * np.e)))
    den = np.sqrt(1 - stats.skew(m) * sr + (stats.kurtosis(m, fisher=False) - 1) / 4 * sr ** 2)
    return float(stats.norm.cdf((sr - em) * np.sqrt(len(m) - 1) / den))


def mes(h):
    s = h.neto.copy()
    s.index = pd.DatetimeIndex(h.senal).to_period("M") + 1
    return s


def spanning(y, X):
    d = pd.concat([y.rename("y"), X], axis=1).dropna()
    A = np.column_stack([np.ones(len(d)), d[X.columns].values])
    b = np.linalg.lstsq(A, d.y.values, rcond=None)[0]
    e = d.y.values - A @ b
    n, L = len(d), 6
    S = sum((1 - k / (L + 1) if k else 1) * (2 if k else 1) * (A[k:] * e[k:, None]).T @ (A[:n - k] * e[:n - k, None]) / n for k in range(L + 1))
    Q = np.linalg.inv(A.T @ A / n)
    V = Q @ ((S + S.T) / 2) @ Q / n
    se = np.sqrt(np.diag(V))
    return {"alfa_anual": float(b[0] * 12), "t_alfa": float(b[0] / se[0]), "meses": n,
            "betas": {c: round(float(v), 3) for c, v in zip(X.columns, b[1:])},
            "t_betas": {c: round(float(v), 2) for c, v in zip(X.columns, b[1:] / se[1:])}, "R2": float(1 - e.var() / d.y.var())}


# ---------------------------------------------------------------- HF / réplica (2012-2026)
def principal():
    ns, p = cv.carga()
    gi = pd.read_csv(REP / "data" / "darwinex_zero_gics_nivel2_2026-12-14.csv")
    G = dict(zip(gi.ticker, gi.grupo_industrial_gics))
    nsG = dict(ns)
    nsG["sector_map"] = {t: G.get(t, ns["sector_map"][t]) for t in ns["tickers"]}
    pG = p.copy()
    pG["sector"] = pG.ticker.map(G).fillna(pG.sector)
    H = {}
    q, _, _ = cv.monta(ns, p)
    H["v4"] = cv.simula(ns, q)[0]
    q, _, _ = cv.monta(nsG, pG)
    H["A"] = cv.simula(nsG, q)[0]
    print("v4", met(mes(H["v4"])), "\nA ", met(mes(H["A"])), flush=True)

    # señales B
    base = pd.read_parquet(v3.D / "panel_monthly_raw.parquet")
    fechas = [pd.Timestamp(x) for x in sorted(p.date.unique())]
    cik = json.loads((v3.V2 / "data" / "ticker_cik.json").read_text())["mapping"]
    cache = OUTD / "senales_hf.parquet"
    if cache.exists():
        S = pd.read_parquet(cache)
    else:
        mk = p.set_index(["ticker", "date"]).mktcap
        bs = base.set_index(["ticker", "date"])
        filas = []
        for t, c in cik.items():
            g = G.get(t)
            if g not in GRUPOS_B:
                continue
            m = mk.xs(t, level=0).to_dict() if t in mk.index.get_level_values(0) else {}
            a = bs.assets.xs(t, level=0).to_dict() if t in bs.index.get_level_values(0) else {}
            e = bs.share_issuance.xs(t, level=0).to_dict() if t in bs.index.get_level_values(0) else {}
            for r in senales_empresa(int(c), g, fechas, CF_REP, m, a, e):
                filas.append({"ticker": t, **r})
        S = pd.DataFrame(filas)
        S.to_parquet(cache)
    print("cobertura media por fecha:", {s: round(float(S.groupby("date")[s].count().mean()), 1) for s in SENAL_GRUPOS if s in S}, flush=True)
    ctrl = p[["ticker", "date", "log_mktcap", "beta", "Mom12m", "BM", "rev1m"]]
    X = limpia(S, ctrl, G)
    # todas las filas del panel (beta finita en todos los grupos para la neutralización); solo tienen compuesto las de B
    qB = pG[["ticker", "date", "sector", "beta"]].merge(X[["ticker", "date", "composite"]], on=["ticker", "date"], how="left")
    qB["beta"] = qB.beta.fillna(qB.groupby(["date", "sector"]).beta.transform("median")).fillna(1.0)
    H["B"] = cv.simula(nsG, qB)[0]
    print("B ", met(mes(H["B"])), flush=True)

    # carteras de factor para el spanning (universo Darwinex, mismo motor, neutral por grupo)
    for nom, col, sg in (("MOM", "Mom12m", 1), ("REV", "rev1m", -1), ("VAL", "BM", 1), ("BAJA_BETA", "beta", -1)):
        z = pG[["ticker", "date", "sector", "beta"]].copy()
        z["composite"] = (sg * pG[col]).groupby([pG.date, pG.sector]).transform(lambda s: rg(s).where(s.notna()))
        z["composite"] = z.groupby("date").composite.transform(lambda s: (s - s.mean()) / s.std(ddof=0))
        H[nom] = cv.simula(nsG, z)[0]
    for k, h in H.items():
        h.to_parquet(OUTD / f"bt_{k}.parquet")
    X.to_parquet(OUTD / "senales_limpias_hf.parquet")
    return H


def evalua(H):
    M = pd.DataFrame({k: mes(h) for k, h in H.items()})
    dis, val = M.loc[:"2019-12"], M.loc["2020-01":]
    sd = dis[["v4", "B"]].std()
    a = (1 / sd) / (1 / sd).sum()
    M["C"] = M[["v4", "B"]] @ a
    dis, val = M.loc[:"2019-12"], M.loc["2020-01":]
    R = {"pesos_C_2012_2019": a.round(4).to_dict()}
    for k in ("v4", "A", "B", "C", "MOM", "REV", "VAL", "BAJA_BETA"):
        R[k] = {"diseno_2012_2019": met(dis[k]), "validacion_2020_2026": met(val[k]), "total": met(M[k])}
    for k in ("A", "C"):
        d = (val[k] - val["v4"]).dropna()
        R[k]["dif_vs_v4_validacion"] = {"dif_sharpe": R[k]["validacion_2020_2026"]["sharpe"] - R["v4"]["validacion_2020_2026"]["sharpe"],
                                        "t_NW6_dif_mensual": float(nw_t(d.values)), "corr": float(val[k].corr(val["v4"]))}
    R["B"]["corr_v4_validacion"] = float(val.B.corr(val.v4))
    R["B"]["corr_v4_total"] = float(M.B.corr(M.v4))
    R["dsr_validacion"] = {k: {"N=3": dsr(val[k].dropna(), 3), "N=100": dsr(val[k].dropna(), 100)} for k in ("A", "B", "C")}
    F = ["v4", "MOM", "REV", "VAL", "BAJA_BETA"]
    R["spanning_B"] = {"2012_2026": spanning(M.B, M[F]), "2020_2026": spanning(val.B, val[F])}
    R["costes_rotacion"] = {k: {"coste_anual": float(h.coste.mean() * 12), "rotacion_mensual": float(h.rotacion.mean()),
                                "largos_cortos_medios": [float(h.largos.mean()), float(h.cortos.mean())],
                                "activos_medios": float(h.activos.mean())} for k, h in H.items()}
    M.to_csv(RES / "p28_series_mensuales.csv")
    return R


# ---------------------------------------------------------------- AlgoSeek 2018-2021: supervivencia de B
def grupo_sic(sic):
    s = int(sic) if sic == sic and sic not in (None, "") else -1
    if 7370 <= s <= 7379:
        return SW
    if s == 3674:
        return SEMI
    if 3570 <= s <= 3579 or 3660 <= s <= 3679 and s != 3674:
        return HW
    if 2830 <= s <= 2836 or 3840 <= s <= 3851 or 8000 <= s <= 8099:
        return SAL[0]
    if 6020 <= s <= 6036:
        return BANK
    if 3710 <= s <= 3716:
        return CONS[2]
    if 5200 <= s <= 5999 and not (5400 <= s <= 5499 or s == 5912):
        return CONS[0]
    if 2300 <= s <= 2399 or 2500 <= s <= 2599 or 3100 <= s <= 3199 or 3630 <= s <= 3639 or 3940 <= s <= 3949 or 1520 <= s <= 1531:
        return CONS[1]
    if 1500 <= s <= 1799 or 3400 <= s <= 3569 or 3580 <= s <= 3659 or 3720 <= s <= 3799:
        return CAP
    return "Otro"


def sic_de(cik):
    f = ROOT / "data" / "raw" / "edgar" / "submissions" / f"CIK{cik:010d}.json"
    try:
        return json.loads(f.read_text()).get("sic")
    except Exception:
        return None


def algoseek():
    sys.path.insert(0, str(ROOT / "src"))
    import p24_supervivencia as p24                       # fija bf.CACHE al piloto y cv.ADM a 14 factores (ya no se usa)
    A, PX, VOL, VAF, spy = p24.precios()
    me = pd.Series(A.index, A.index).groupby(A.index.to_period("M")).max()
    fechas = [pd.Timestamp(d) for d in me.values if pd.Timestamp("2018-01-01") <= d <= pd.Timestamp("2021-11-30")]
    fu = pd.read_parquet(ROOT / "data" / "processed" / "p24_fund.parquet")
    pc = p24.chars_precio(A, PX, VOL, spy, fechas)[["ticker", "date", "Mom12m", "rev1m", "beta"]]
    ctrl = pc.merge(fu[["ticker", "date", "cik", "mktcap", "log_mktcap", "BM"]], on=["ticker", "date"], how="inner")
    ctrl = ctrl[[np.isfinite(A.at[d, s]) for s, d in zip(ctrl.ticker, ctrl.date)]]
    ciks = ctrl.groupby("ticker").cik.first()
    G = {s: grupo_sic(sic_de(int(c))) for s, c in ciks.items()}
    sh = {c: g.sort_values(["end", "filed"]) for c, g in pd.read_parquet(ROOT / "data" / "processed" / "shares_pit.parquet").groupby("cik")}
    filas = []
    for s, c in ciks.items():
        g = G[s]
        if g not in GRUPOS_B:
            continue
        x = ctrl[ctrl.ticker == s].set_index("date")
        emi = {}
        if g == SW and int(c) in sh:
            z = sh[int(c)]
            for d in fechas:
                cut = d - pd.Timedelta(days=1)
                k = z[(z.filed <= cut) & ((cut - z.end).dt.days <= 400)]
                if k.empty:
                    continue
                e0, n0 = k.end.iloc[-1], k.shares.iloc[-1]
                k1 = z[(z.filed <= cut) & ((z.end - (e0 - pd.Timedelta(days=365))).abs().dt.days <= 45)]
                if k1.empty:
                    continue
                e1, n1 = k1.end.iloc[-1], k1.shares.iloc[-1]
                v = VAF[s].dropna()
                f0 = v.loc[:e0].iloc[-1] if v.loc[:e0].size else v.iloc[0]
                f1 = v.loc[:e1].iloc[-1] if v.loc[:e1].size else v.iloc[0]
                emi[d] = n0 / (n1 * f0 / f1) - 1
        for r in senales_empresa(int(c), g, fechas, CF_PIL, x.mktcap.to_dict(), {}, emi):
            filas.append({"ticker": s, **r})
    S = pd.DataFrame(filas)
    # dif_ingreso necesita activos: se toman de EDGAR (Assets) con el mismo corte
    if "dif_ingreso" in S:
        S["dif_ingreso"] = np.nan
        for s in S.ticker.unique():
            if G[s] != SW:
                continue
            H_ = hechos(CF_PIL / f"CIK{int(ciks[s]):010d}.json", T_ID + ["Assets"])
            for i in S.index[S.ticker == s]:
                d = S.at[i, "date"]
                corte = d.date() - timedelta(days=1)
                at, _ = instante(H_.get("Assets", []), corte)
                for t in T_ID:
                    if t in H_:
                        v0, e0 = instante(H_[t], corte)
                        v1, _ = instante(H_[t], corte, 365, e0)
                        if np.isfinite(v0) and np.isfinite(v1):
                            S.at[i, "dif_ingreso"] = (v0 - v1) / at if at and at > 0 else np.nan
                            break
    X = limpia(S, ctrl[["ticker", "date"] + CTRL], G)
    dz = set(json.loads((REP / "study_2026-12-14" / "data" / "ticker_cik.json").read_text())["mapping"].values())
    sec = np.array([G.get(t, "Otro") for t in A.columns])
    out = {}
    for brazo, filtro in (("TODOS", lambda t: True), ("LISTA_DARWINEX", lambda t: int(ciks.get(t, -1)) in dz)):
        y = X[X.ticker.map(filtro)].copy()
        y["composite"] = y.groupby("date").composite.transform(lambda s: (s - s.mean()) / s.std(ddof=0))
        q = y[["ticker", "date", "composite"]].merge(ctrl[["ticker", "date", "beta"]], on=["ticker", "date"], how="left")
        h = p24.simula(A, PX, sec, q)
        h.index = pd.DatetimeIndex(h.senal).to_period("M") + 1
        out[brazo] = h.neto
        print("AlgoSeek", brazo, met(h.neto), "activos", h.activos.mean(), flush=True)
    d = out["LISTA_DARWINEX"] - out["TODOS"]
    return {"TODOS": met(out["TODOS"]), "LISTA_DARWINEX": met(out["LISTA_DARWINEX"]),
            "dif_sharpe_lista_menos_todos": met(out["LISTA_DARWINEX"])["sharpe"] - met(out["TODOS"])["sharpe"],
            "t_NW6_dif": float(nw_t(d.dropna().values)), "valores_por_grupo": pd.Series(G).value_counts().to_dict()}


def main():
    H = principal()
    R = evalua(H)
    (RES / "p28_resultado.json").write_text(json.dumps(R, indent=1, default=float, ensure_ascii=False))
    R["supervivencia_algoseek_2018_2021"] = algoseek()
    (RES / "p28_resultado.json").write_text(json.dumps(R, indent=1, default=float, ensure_ascii=False))
    print(json.dumps({k: R[k] for k in ("spanning_B", "dsr_validacion", "supervivencia_algoseek_2018_2021")}, indent=1, default=float))


if __name__ == "__main__":
    main()
