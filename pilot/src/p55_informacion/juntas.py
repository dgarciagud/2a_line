"""Descriptivo, bruto: juntar tipos de información (media a igual riesgo de los tipos; todas las señales). Carteras de deciles ponderadas por capitalización (OSAP)."""
from tipos import *  # noqa: F403
d = pd.read_parquet(RAW / "PredictorAltPorts_DecilesVW.parquet")
r = d[d.port == "LS"].assign(m=lambda x: pd.PeriodIndex(x.date, freq="M")).pivot_table(index="m", columns="signalname", values="ret") / 100
g = doc[doc["Cat.Signal"] == "Predictor"].set_index("Acronym")["Cat.Data"]
v = lambda x: x / x.rolling(60, min_periods=36).std().shift(1)  # noqa: E731
z = v(r)
T = pd.DataFrame({k: v(z[[s for s in g.index[g == k] if s in z]].mean(axis=1)) for k in ("Accounting", "Price", "Analyst", "Trading", "Options")})
sin = [s for s in g.index[g == "Options"] if s in z and s not in ("CPVolSpread", "SmileSlope", "dCPVolSpread", "skew1")]
T["Options sin señales de préstamo"] = v(z[sin].mean(axis=1))
M = {"lo que ya usamos (balances + precio)": ["Accounting", "Price"], "+ analistas": ["Accounting", "Price", "Analyst"], "+ analistas y negociación (incluye cortos)": ["Accounting", "Price", "Analyst", "Trading"],
     "+ opciones (datos antiguos)": ["Accounting", "Price", "Options"], "+ opciones sin las afectadas por el préstamo": ["Accounting", "Price", "Options sin señales de préstamo"]}
P = (("2004", "2016"), ("2012", "2022"), ("2017", "2022"), ("2017", "2025"))
sh = lambda x, a, b: round(float(x[a:b].mean() / x[a:b].std() * 12 ** .5), 2)  # noqa: E731
print(pd.DataFrame({k: {f"{a}-{b}": sh(T[c].mean(axis=1, skipna=False).dropna(), a, b) if "Options" not in " ".join(c) or b <= "2022" else np.nan for a, b in P} for k, c in M.items()}).T.to_string())
print(pd.DataFrame({k: {f"{a}-{b}": sh(T[k], a, b) for a, b in P[:3]} for k in T if "Opt" in k}).T.to_string())
for s in ("ShortInterest", "AnalystRevision", "AnnouncementReturn", "EarningsSurprise", "REV6", "ForecastDispersion", "DelBreadth"):
    if s in r: print(s, {f"{a}-{b}": sh(r[s], a, b) for a, b in P[:2] + P[3:]})
