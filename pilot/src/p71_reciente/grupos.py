"""Descriptivo (no es una prueba): Sharpe bruto por GRUPO de información más reciente, carteras públicas de OSAP.
Grupos escritos por concepto antes de mirar cifras. Media a igual riesgo de todas las señales del grupo (volatilidad de 60 meses anteriores)."""
from pathlib import Path
import numpy as np, pandas as pd
R = Path(__file__).resolve().parents[2] / "data/raw/osap"
G = {"Trimestral: nivel de beneficios": ["roaq", "ChTax", "Tax"], 
     "Trimestral: sorpresas (beneficio, ventas, rachas)": ["EarningsSurprise", "RevenueSurprise", "NumEarnIncrease", "EarningsStreak", "EarnSupBig"],
     "Reacción al anuncio": ["AnnouncementReturn"],
     "Revisiones de analistas": ["AnalystRevision", "REV6", "ChangeInRecommendation", "UpRecomm", "DownRecomm", "ChForecastAccrual", "ChNAnalyst"],
     "Empresas relacionadas (clientes, conglomerado, sector)": ["iomom_cust", "iomom_supp", "CustomerMomentum", "retConglomerate", "IndRetBig", "EarnSupBig", "IndMom"],
     "Estacionalidad": ["MomSeasonShort", "MomSeason", "MomSeason06YrPlus", "MomSeason11YrPlus", "MomSeason16YrPlus", "MomOffSeason", "MomOffSeason06YrPlus", "MomOffSeason11YrPlus", "MomOffSeason16YrPlus"],
     "Recompras y emisiones": ["ShareIss1Y", "ShareIss5Y", "NetEquityFinance", "NetPayoutYield", "ShareRepurchase", "NetDebtFinance", "XFIN", "CompEquIss"],
     "Beneficios anuales (referencia)": ["GP", "CBOperProf", "OperProf", "OperProfRD", "RoE"]}
D = pd.read_csv(R / "SignalDoc.csv"); D = D[D["Cat.Signal"] == "Predictor"].set_index("Acronym")
for f in ("DecilesVW", "LiqScreen_ME_gt_NYSE20pct"):
    d = pd.read_parquet(R / f"PredictorAltPorts_{f}.parquet"); d = d[d.port == "LS"]
    r = d.assign(m=pd.PeriodIndex(d.date, freq="M")).pivot_table(index="m", columns="signalname", values="ret") / 100
    z = r / r.rolling(60, min_periods=36).std().shift(1); T = {}
    for k, c in G.items():
        c = [s for s in c if s in z]; x = z[c].mean(axis=1).where(z[c].notna().sum(axis=1) >= max(1, len(c) // 2))
        sh = lambda a, b: round(x[a:b].mean() / x[a:b].std() * 12 ** .5, 2) if x[a:b].notna().sum() > 24 else np.nan  # noqa: E731
        T[k] = {"n": len(c), "fin": str(x.dropna().index.max()), "1990-03": sh("1990", "2003"), "2004-16": sh("2004", "2016"), "2017-25": sh("2017", "2025"), "2020-07..2023-08": sh("2020-07", "2023-08"), "2023-09..": sh("2023-09", "2025-12")}
    print("\n", f, r.index.max(), "| faltan", {k: [s for s in c if s not in z] for k, c in G.items() if any(s not in z for s in c)}); print(pd.DataFrame(T).T.to_string())
print(D[D.LongDescription.str.contains("ustomer|link|quarterly|text|news|sentiment|insider", case=False, na=False)][["LongDescription", "Cat.Data", "Year"]].to_string())
