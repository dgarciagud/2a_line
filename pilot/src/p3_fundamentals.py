"""Piloto S&P 500 · paso 3: fundamentales anuales point-in-time desde companyfacts.

Para cada CIK y cada 10-K (primera presentación de cada cierre fiscal):
  * valores corrientes: hechos cuyo 'end' es el cierre del ejercicio del 10-K
    (flujos con duración ~1 año; saldos instantáneos);
  * valores retardados: los comparativos del año anterior que trae ESE MISMO
    10-K (conocidos en la fecha de presentación; ya reexpresados por splits).
Así cada registro lleva su fecha 'filed' y no usa ninguna información posterior.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CF = ROOT / "data" / "raw" / "edgar" / "companyfacts"
OUT = ROOT / "data" / "processed" / "fundamentals_pit.parquet"

# partida -> etiquetas us-gaap por orden de preferencia
ITEMS = {
    "AT": ["Assets"],
    "CA": ["AssetsCurrent"],
    "CL": ["LiabilitiesCurrent"],
    "LT": ["Liabilities"],
    "CASH": ["CashAndCashEquivalentsAtCarryingValue", "Cash",
             "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents"],
    "DLC": ["DebtCurrent", "LongTermDebtCurrent", "ShortTermBorrowings",
            "LongTermDebtAndCapitalLeaseObligationsCurrent"],
    "DLTT": ["LongTermDebtNoncurrent", "LongTermDebtAndCapitalLeaseObligations",
             "LongTermDebt"],
    "SEQ": ["StockholdersEquity",
            "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"],
    "PS": ["PreferredStockValue"],
    "TXDB": ["DeferredIncomeTaxLiabilitiesNet", "DeferredTaxLiabilitiesNoncurrent"],
    "MIB": ["MinorityInterest"],
    "IVAO": ["LongTermInvestments"],
    "PPE": ["PropertyPlantAndEquipmentNet"],
    "INV": ["InventoryNet"],
    "TP": ["TaxesPayableCurrent", "AccruedIncomeTaxesCurrent"],
    "SALE": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax",
             "SalesRevenueNet", "RevenueFromContractWithCustomerIncludingAssessedTax"],
    "COGS": ["CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold"],
    "SGA": ["SellingGeneralAndAdministrativeExpense"],
    "GP": ["GrossProfit"],
    "XRD": ["ResearchAndDevelopmentExpense"],
    "XINT": ["InterestExpense", "InterestExpenseDebt"],
    "OI": ["OperatingIncomeLoss"],
    "IB": ["IncomeLossFromContinuingOperations", "NetIncomeLoss", "ProfitLoss",
           "NetIncomeLossAvailableToCommonStockholdersBasic"],
    "NI": ["NetIncomeLoss", "ProfitLoss"],
    "DP": ["DepreciationDepletionAndAmortization", "DepreciationAndAmortization",
           "DepreciationAmortizationAndAccretionNet", "Depreciation"],
    "DVC": ["PaymentsOfDividendsCommonStock", "PaymentsOfDividends",
            "DividendsCommonStockCash", "DividendsCommonStock"],
    "CAPX": ["PaymentsToAcquirePropertyPlantAndEquipment"],
    "SHR_W": ["WeightedAverageNumberOfSharesOutstandingBasic"],
}
FLOWS = {"SALE", "GP", "COGS", "SGA", "XRD", "XINT", "OI", "IB", "NI", "DP", "DVC", "CAPX", "SHR_W"}


def facts_long(js) -> pd.DataFrame:
    rows = []
    gaap = js.get("facts", {}).get("us-gaap", {})
    for item, tags in ITEMS.items():
        for pr, tag in enumerate(tags):
            units = gaap.get(tag, {}).get("units", {})
            for u, lst in units.items():
                if u not in ("USD", "shares"):
                    continue
                for f in lst:
                    if not str(f.get("form", "")).startswith("10-K"):
                        continue
                    rows.append((item, pr, f.get("start"), f["end"], f["val"], f["accn"],
                                 f["form"], f["filed"]))
    d = pd.DataFrame(rows, columns=["item", "prio", "start", "end", "val", "accn", "form", "filed"])
    if d.empty:
        return d
    for c in ("start", "end", "filed"):
        d[c] = pd.to_datetime(d[c], errors="coerce")
    dur = (d.end - d.start).dt.days
    flow = d.item.isin(FLOWS)
    d = d[(flow & dur.between(340, 390)) | (~flow & d.start.isna())]
    return d


def shares_series(js) -> pd.DataFrame:
    """Acciones en circulación (portada dei y balance), con fecha de presentación."""
    rows = []
    for ns, tag in [("dei", "EntityCommonStockSharesOutstanding"),
                    ("us-gaap", "CommonStockSharesOutstanding")]:
        for f in js.get("facts", {}).get(ns, {}).get(tag, {}).get("units", {}).get("shares", []):
            rows.append((ns, f["end"], f["val"], f["filed"], f.get("form")))
    # respaldo para empresas con varias clases (la API omite los hechos por clase):
    # media ponderada de acciones básicas de 10-Q/10-K (total de la empresa)
    for f in js.get("facts", {}).get("us-gaap", {}).get("WeightedAverageNumberOfSharesOutstandingBasic", {}).get("units", {}).get("shares", []):
        if str(f.get("form", ""))[:4] in ("10-K", "10-Q"):
            rows.append(("wavg", f["end"], f["val"], f["filed"], f.get("form")))
    d = pd.DataFrame(rows, columns=["src", "end", "shares", "filed", "form"])
    if len(d):
        d["end"] = pd.to_datetime(d.end)
        d["filed"] = pd.to_datetime(d.filed)
        # dei por clase de acción: se suman las clases de una misma portada
        dei = d[d.src == "dei"].groupby(["end", "filed"], as_index=False).shares.sum()
        dei["src"] = "dei"
        d = pd.concat([dei, d[d.src != "dei"][["end", "filed", "shares", "src"]]])
        d = d.drop_duplicates(["src", "end", "filed"])
        d = d[d.shares > 1e6]  # portadas con valores de relleno (p. ej. 1 acción)
    return d


def annual_records(d: pd.DataFrame, fil: pd.DataFrame) -> pd.DataFrame:
    """Un registro por cierre fiscal (reportDate del 10-K original).

    companyfacts guarda cada valor distinto una sola vez, con la ÚLTIMA
    presentación que lo repitió; si un dato se reexpresó, el valor original
    sobrevive como entrada aparte con fecha anterior. Por eso:
      * valor = entrada más antigua para ese periodo (tal como se publicó);
      * disponibilidad = fecha del 10-K original del ejercicio (submissions);
      * se exige que esa entrada se presentase como mucho 3 años después
        (las cuentas repiten 2-3 ejercicios); si no, el dato se deja vacío.
    """
    fil = fil[~fil.form.str.endswith("/A")].dropna(subset=["reportDate"])
    fil = fil.assign(fye=pd.to_datetime(fil.reportDate), filed=pd.to_datetime(fil.filingDate))
    fil = fil.sort_values("filed").groupby("fye", as_index=False).first()
    fil = fil[fil.fye >= "2011-01-01"].sort_values("fye")
    d = d.sort_values(["item", "prio", "filed"])
    out = []
    prev_filed = None
    for _, f in fil.iterrows():
        rec = {"fye": f.fye, "filed": f.filed, "accn": f.accessionNumber}
        lim = f.filed + pd.Timedelta(days=3 * 366)
        for nm, lo, hi in (("", -7, 7), ("_l", 350, 380)):
            gap = (f.fye - d.end).dt.days
            part = d[gap.between(lo, hi) & (d.filed <= lim)]
            if part.empty:
                continue
            best = part.groupby("item").head(1).set_index("item").val  # prio, luego más antigua
            for k, v in best.items():
                rec[k + nm] = v
        # fecha de disponibilidad del ejercicio anterior (para ajustar splits en NI)
        p = fil[(f.fye - fil.fye).dt.days.between(350, 380)]
        rec["filed_l"] = p.filed.iloc[0] if len(p) else pd.NaT
        out.append(rec)
    return pd.DataFrame(out)


def main():
    FIL = pd.read_parquet(ROOT / "data" / "raw" / "edgar" / "filings_10k.parquet")
    FIL = {c: g for c, g in FIL.groupby("cik")}
    recs, shs = [], []
    files = sorted(CF.glob("CIK*.json"))
    for i, f in enumerate(files):
        cik = int(f.stem[3:])
        js = json.load(open(f))
        d = facts_long(js)
        if len(d) and cik in FIL:
            r = annual_records(d, FIL[cik])
            r["cik"] = cik
            recs.append(r)
        s = shares_series(js)
        if len(s):
            s["cik"] = cik
            shs.append(s)
        if i % 100 == 0:
            print(i, "/", len(files), flush=True)
    F = pd.concat(recs, ignore_index=True)
    F = F[F.fye >= "2012-01-01"]
    F.to_parquet(OUT, index=False)
    S = pd.concat(shs, ignore_index=True)
    S.to_parquet(OUT.with_name("shares_pit.parquet"), index=False)
    cov = F.drop(columns=["fye", "filed", "accn", "cik"]).notna().mean().sort_index()
    print(F.shape, "\ncobertura por partida:\n", cov.round(2).to_string())


if __name__ == "__main__":
    main()
