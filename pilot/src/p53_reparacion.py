"""Piloto · paso 53: reparación de ventas, resultado operativo, beneficio bruto, capex y devengos (corrección de datos, no prueba de estrategia).

Regla general: el dato que ya existe no se toca, salvo las ventas cuando se tomó una parte por el total. Solo se usa lo presentado hasta el día anterior a la señal.
  VENTAS   por periodo y presentación, la mayor de: Revenues, SalesRevenueNet, ingresos por contratos sin impuestos, y (bancos) intereses cobrados + ingresos no financieros.
           Si no hay ninguna: contratos con impuestos, ventas de bienes (+ servicios), ingresos regulados, inmobiliarios, sanitarios, de petróleo y gas.
           Sustituye al dato actual si falta o si difiere más de un 5 %.
  RESULTADO OPERATIVO   si falta: resultado antes de impuestos + intereses pagados; en bancos, sin sumar los intereses.
  BENEFICIO BRUTO (sin financieras)   si falta: ventas - coste con otras etiquetas; si no, resultado operativo + gastos generales + I+D + amortización.
  CAPEX    si falta: otras etiquetas de inversión en inmovilizado.
  DEVENGOS si falta la versión de balance: (beneficio - flujo operativo) / activos medios.
En cada partida: suma de 4 trimestres; si no se puede, el último ejercicio completo de menos de 400 días.
Aceptación de cada característica, fijada antes de medir (results/p53_reglas.json). No se mira ninguna rentabilidad media.
Etapas: datos | mide
"""
import hashlib
import json
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import date, timedelta
from multiprocessing import get_context
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import p32_referencia as ref  # noqa: E402

p32, p39 = ref.c.p32, ref.p39
bf, fv, RES = p32.bf, p32.fv, ref.RES
PROC = p32.ROOT / "data" / "processed" / "p53"
PROC.mkdir(parents=True, exist_ok=True)
CH = ["ebit_sale", "ope_be", "op_at", "gp_at", "at_turnover", "sale_me", "sale_gr1", "saleq_su", "capx_gr", "oaccruals_at"]
PRETAX = ["IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
          "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments",
          "IncomeLossFromContinuingOperationsBeforeIncomeTaxes"]
INTERES = ["InterestExpense", "InterestExpenseNonoperating", "InterestExpenseDebt", "InterestAndDebtExpense"]
TOTAL = ["Revenues", "SalesRevenueNet", "RevenueFromContractWithCustomerExcludingAssessedTax"]
OTRAS = ["RevenueFromContractWithCustomerIncludingAssessedTax", "S_BIENES", "RegulatedAndUnregulatedOperatingRevenue", "RealEstateRevenueNet",
         "HealthCareOrganizationRevenue", "OilAndGasRevenue"]
COSTE = ["CostOfGoodsAndServiceExcludingDepreciationDepletionAndAmortization", "CostOfGoodsSoldExcludingDepreciationDepletionAndAmortization",
         "CostOfServices", "CostOfServicesExcludingDepreciationDepletionAndAmortization", "CostOfGoodsSoldExcludingAmortizationOfAcquiredIntangibleAssets"]
GENERALES = ["SellingGeneralAndAdministrativeExpense", "GeneralAndAdministrativeExpense"]
AMORT = ["DepreciationDepletionAndAmortization", "DepreciationAndAmortization", "DepreciationAmortizationAndAccretionNet", "Depreciation"]
ID = ["ResearchAndDevelopmentExpense", "ResearchAndDevelopmentExpenseExcludingAcquiredInProcessCost"]
CAPX = ["PaymentsForCapitalImprovements", "PaymentsToAcquireOtherPropertyPlantAndEquipment", "PaymentsToAcquireOilAndGasPropertyAndEquipment",
        "PaymentsToExploreAndDevelopOilAndGasProperties", "PaymentsToAcquireOtherProductiveAssets", "PaymentsForProceedsFromProductiveAssets"]


def hechos(cik):
    """Etiqueta -> {(inicio, fin, presentado): valor}, más las series compuestas."""
    u = json.loads((p32.CFD / f"CIK{cik:010d}.json").read_text()).get("facts", {}).get("us-gaap", {})
    dt = date.fromisoformat
    H = {t: {(dt(r["start"]) if "start" in r else None, dt(r["end"]), dt(r["filed"])): float(r["val"]) for r in n.get("units", {}).get("USD", []) if r.get("val") is not None}
         for t, n in u.items()}
    G = lambda t: H.get(t, {})  # noqa: E731
    H["S_BANCO"] = {k: v + G("NoninterestIncome")[k] for k, v in G("InterestAndDividendIncomeOperating").items() if k in G("NoninterestIncome")}
    H["S_BIENES"] = {k: v + G("SalesRevenueServicesNet").get(k, 0) for k, v in G("SalesRevenueGoodsNet").items()}
    V = {}
    for t in TOTAL + ["S_BANCO"]:
        for k, v in G(t).items():
            V[k] = max(v, V.get(k, v))
    for t in OTRAS:
        for k, v in G(t).items():
            V.setdefault(k, v)
    H["S_VENTAS"] = V
    uno = lambda L: {k: v for t in reversed(L) for k, v in G(t).items()}  # noqa: E731
    P, X, banco = uno(PRETAX), uno(INTERES), len(H["S_BANCO"]) > 0
    H["S_EBIT"] = dict(P) if banco or not X else {k: v + X[k] for k, v in P.items() if k in X}
    H["S_COSTE"], H["S_GEN"], H["S_AMORT"], H["S_ID"] = uno(COSTE), uno(GENERALES), uno(AMORT), uno(ID)
    return {t: [(e, f, s, (e - s).days if s else None, v) for (s, e, f), v in d.items()] for t, d in H.items() if d}


def valor(L, corte):
    t = bf.ttm(L, corte)[0]
    if t == t:
        return t
    a = [x for x in L if x[1] <= corte and x[3] is not None and 350 <= x[3] <= 380 and 0 <= (corte - x[0]).days <= 400]
    return max(a, key=lambda x: (x[0], x[1]))[4] if a else np.nan


def acelera(L, corte):
    """Igual que rev_accel de bf.snapshot."""
    q = [v for e, v in bf.quarters(L, corte) if e <= corte]
    if len(q) < 9:
        return np.nan
    g = [q[i] / q[i - 4] - 1 for i in range(4, len(q)) if q[i - 4] > 0]
    return g[-1] - np.mean(g[-5:-1]) if len(g) >= 5 else np.nan


def empresa(a):
    cik, fechas = a
    if not (p32.CFD / f"CIK{cik:010d}.json").exists():
        return []
    K = hechos(cik)
    O = bf.load_facts(cik)
    fv.F = {"sale": ["S_VENTAS"], "ib": fv.F["ib"]}
    fv.Y = {"fopt": fv.Y["fopt"], "capx": fv.Y["capx"] if len(fv.Y["capx"]) > 2 else fv.Y["capx"] + CAPX}
    fv.I = {"at": ["Assets"]}
    pres = sorted({x[1] for L in K.values() for x in L})
    out, ult, r = [], None, {}
    for d in fechas:
        corte = d.date() - timedelta(days=1)
        if ult is None or any(ult < p <= corte for p in pres) or (corte - ult).days > 85:
            ult = corte
            g = lambda t: valor(K.get(t, []), corte)  # noqa: E731
            at, fin = bf.latest_instant(O.get("assets", []), corte)
            r = {"at": at, "eq": bf.latest_instant(O.get("equity", []), corte)[0], "rev_v": bf.ttm(O.get("revenue", []), corte)[0], "op_v": bf.ttm(O.get("op_income", []), corte)[0],
                 "rev": g("S_VENTAS"), "op_a": g("OperatingIncomeLoss"), "ebit": g("S_EBIT"), "coste": g("S_COSTE"), "gen": g("S_GEN"), "amort": g("S_AMORT"), "id": g("S_ID"),
                 "acel": acelera(K.get("S_VENTAS", []), corte), "banco": "S_BANCO" in K, **fv.foto({t: K[t] for g_ in (fv.F, fv.Y, fv.I) for L in g_.values() for t in L if t in K}, corte)}
        out.append({"cik": cik, "date": d, **r})
    return out


def datos():
    S = ref.segmentos()
    f = pd.concat([s[1][["cik", "date"]] for s in S]).dropna().drop_duplicates().sort_values("date")
    L = [(int(c), list(g)) for c, g in f.groupby("cik").date]
    L.sort(key=lambda a: -len(a[1]))
    with ProcessPoolExecutor(4, mp_context=get_context("fork")) as ex:
        R = pd.DataFrame([r for l in ex.map(empresa, L, chunksize=4) for r in l])
    R.to_parquet(PROC / "partidas.parquet")
    print("filas", len(R), "de", len(f), "empresas", len(L))


def repara(x, sector):
    """Devuelve (características reparadas, detalle) para un tramo."""
    x = x.reset_index(drop=True)
    y = x[["cik", "date"]].merge(pd.read_parquet(PROC / "partidas.parquet"), on=["cik", "date"], how="left", validate="m:1")
    pos = lambda s: s.where(s > 0)  # noqa: E731
    fin = x.ticker.map(sector).fillna("Other").eq("Money").values
    at, eq, me = pos(y["at"]), pos(y["eq"]), pos(x.mktcap)
    mala = y.rev.notna() & (y.rev_v.isna() | ((y.rev / y.rev_v - 1).abs() > .05))
    rev = y.rev_v.where(~mala, y.rev)
    alt = y.op_a.fillna(y.ebit)
    alt = alt.where(~(alt > rev))
    op = y.op_v.fillna(alt)
    g1, g2 = rev - y.coste, (op + y.gen + y.id.fillna(0) + y.amort.fillna(0)).where(y.gen.notna())
    galt = g1.fillna(g2)
    galt = (galt.where((galt <= rev) & (galt > 0)) / at).where(~fin)
    o = x.copy()
    o["ebit_sale"], o["ope_be"], o["op_at"] = op / pos(rev), op / eq, op / at
    o["at_turnover"], o["sale_me"] = rev / at, rev / me
    o["saleq_su"] = x.saleq_su.where(~mala & x.saleq_su.notna(), y.acel)
    s0, s1, s2 = y.sale0, y.sale1, y.sale2
    o["sale_gr1"] = x.sale_gr1.where(~mala & x.sale_gr1.notna(), s0 / pos(s1) - 1)
    m = pd.concat([y[f"capx{k}"] / pos(y[f"sale{k}"]) for k in range(3)], axis=1)
    inv = (m[0] / m.mean(axis=1)).where((m.notna().sum(axis=1) >= 2) & (s0 >= 1e7))
    o["capx_gr"] = x.capx_gr.where(~mala & x.capx_gr.notna(), inv)
    o["gp_at"] = x.gp_at.fillna(galt)
    dev = (y.ib0 - y.fopt0) / ((pos(y.at0) + pos(y.at1)) / 2)
    o["oaccruals_at"] = x.oaccruals_at.fillna(dev)
    o = o.replace([np.inf, -np.inf], np.nan)
    det = pd.DataFrame({"mala": mala & y.rev_v.notna(), "razon": y.rev / y.rev_v, "fin": fin, "anio": x.date.dt.year, "ticker": x.ticker, "date": x.date, "banco": y.banco,
                        "ebit": y.ebit / at, "op_v": y.op_v / at, "gp_v": x.gp_at, "g1": g1 / at, "g2": g2 / at, "dev": dev, "acc_v": x.oaccruals_at,
                        "dif_op": (op / at) - x.op_at, "dif_rev": (y.rev_v / at) - x.at_turnover})
    return o, det


def cartera_mensual(x, A, cols):
    """Cartera por característica, neutral a mercado y beta (construcción de p52). Solo para medir parecido."""
    V, C, F, per = A.ffill().values, A.values, {}, A.index.to_period("M")
    dia = A.pct_change(fill_method=None).values
    for d, y in x.groupby("date"):
        i, mes = A.index.get_loc(d), pd.Period(d, "M") + 1
        f = np.flatnonzero(per == mes)
        if not len(f):
            continue
        col = A.columns.get_indexer(y.ticker)
        ok = np.isfinite(C[i, col])
        y, col = y[ok], col[ok]
        X = np.column_stack([p32.rank_gauss(y[c]).fillna(0).values for c in cols])
        v = pd.Series(np.nanvar(dia[max(1, i - 41):i + 1][:, col], axis=0))
        s = np.exp(.3 * p32.rank_gauss(v.fillna(v.median())).values)
        G = np.column_stack([np.ones(len(y)), y.beta_252d.rank(pct=True).fillna(.5).values]) / s[:, None]
        Z = X - X.mean(0)
        F[mes] = ((Z - G @ np.linalg.lstsq(G, Z, rcond=None)[0]) / s[:, None] / len(y)).T @ np.nan_to_num(V[f[-1], col] / V[i, col] - 1)
    return pd.DataFrame(F, index=cols).T


def mide():
    import p31_diagnostico as p31
    pre = json.loads((RES / "p53_reglas.json").read_text())
    assert hashlib.sha256(Path(__file__).read_bytes()).hexdigest() == pre["sha256"], "cambió el código tras fijar las reglas"
    N, DET, F0, F1, seg = [], [], [], [], ref.segmentos()
    for nom, x, A, PX, sector, fe in seg:
        o, det = repara(x, sector)
        N.append(o)
        DET.append(det)
        F0.append(cartera_mensual(x, A, CH))
        F1.append(cartera_mensual(o, A, CH))
    F0, F1, D = pd.concat(F0).sort_index(), pd.concat(F1).sort_index(), pd.concat(DET, ignore_index=True)
    X0, X1 = pd.concat([s[1] for s in seg], ignore_index=True), pd.concat(N, ignore_index=True)
    sp = lambda a, b: float(np.nanmean([g[a].corr(g[b], method="spearman") for _, g in D.groupby("date") if g[[a, b]].dropna().shape[0] > 30]))  # noqa: E731
    print("control: mis partidas reproducen el dato actual, dif. máx.", float(D.dif_op.where(X0.op_at.notna()).abs().max()), float(D.dif_rev.abs().max()))
    sus = {"resultado operativo": sp("ebit", "op_v"), "beneficio bruto por coste": sp("g1", "gp_v"), "beneficio bruto por suma": sp("g2", "gp_v"), "devengos": sp("dev", "acc_v")}
    print("acuerdo del sustituto con el dato publicado", {k: round(v, 2) for k, v in sus.items()})
    D["tramo"] = pd.cut(D.anio, [2010, 2016, 2021, 2030], labels=["2012-16", "2017-21", "2022-26"])
    print("ventas parciales tomadas por totales\n", D.groupby(["tramo", "fin"], observed=True).mala.mean().unstack().round(3).to_string(), "\nrazón mediana", D[D.mala].razon.quantile([.1, .5, .9]).round(2).tolist())
    print("ejemplos", D[D.mala & (D.anio == 2024)].groupby("ticker").razon.median().sort_values(ascending=False).head(15).round(1).to_dict())
    GJ, _ = p31.jkp()
    J, dn = GJ["mega_large_media"], pd.read_csv(p31.RAW / "jkp" / "v0_factor_directions.csv").set_index("characteristic").direction
    al = {"capx_gr": "capx_gr1"}
    T = {}
    for k in CH:
        a = al.get(k, k)
        z = (J[a] * dn[a]).reindex(F0.index).dropna() if a in J else None
        r = {"cobertura antes": X0[k].notna().mean(), "después": X1[k].notna().mean()}
        if z is not None:
            r |= {"JKP antes": F0.loc[z.index, k].corr(z), "JKP después": F1.loc[z.index, k].corr(z)}
            for u, v in (("2012", "2016"), ("2017", "2021"), ("2022", "2025")):
                r[f"{u}-{v} antes"], r[f"{u}-{v} después"] = F0[u:v][k].corr(z[u:v]), F1[u:v][k].corr(z[u:v])
        r["cambia"] = float((~np.isclose(X0[k], X1[k], rtol=1e-6, equal_nan=True)).mean())
        T[k] = r
    T = pd.DataFrame(T).T.astype(float)
    dep = {"ebit_sale": "resultado operativo", "ope_be": "resultado operativo", "op_at": "resultado operativo", "gp_at": "beneficio bruto por suma", "oaccruals_at": "devengos"}
    T["acuerdo"] = [sus[dep[k]] if k in dep else np.nan for k in T.index]
    T["acepta"] = (T["después"] >= T["cobertura antes"]) & (T["JKP después"].isna() | (T["JKP después"] >= T["JKP antes"] - pre["tolerancia_JKP"])) & (T.acuerdo.isna() | (T.acuerdo >= pre["acuerdo_minimo"]))
    pd.set_option("display.width", 250)
    print(T.round(2).to_string())
    T.to_csv(RES / "p53_reparacion.csv")
    ok = list(T.index[T.acepta])
    fuera = [k for k in CH if k not in ok]
    seg2 = []
    for (nom, x, A, PX, sector, fe), o in zip(seg, N):
        o[fuera] = x.reset_index(drop=True)[fuera].values
        o.index = x.index
        seg2.append((nom, o, A, PX, sector, fe))
    (PROC / "segmentos.pkl").write_bytes(pickle.dumps(seg2))
    (RES / "p53_reparacion.json").write_text(json.dumps({"aceptadas": ok, "rechazadas": fuera, "acuerdo": sus, "tabla": T.drop(columns="acepta").to_dict("index")}, indent=1, ensure_ascii=False))
    print("aceptadas", ok, "| rechazadas", fuera)


if __name__ == "__main__":
    {"datos": datos, "mide": mide}[sys.argv[1]]()
