"""p76a: rentabilidades mensuales de cada pieza de la cesta. ETF de Darwinex desde que existen; antes, sustitutos públicos menos una comisión anual parecida a la del ETF.
Salidas: data/processed/p76/piezas.parquet (mes x pieza), dividendos.parquet, letras. Solo valida parecido (correlación, volatilidad) y NO imprime medias."""
import io, json, subprocess, zipfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
R = Path(__file__).resolve().parents[1]; D = R / "data/raw/p76"; O = R / "data/processed/p76"; UA = "Mozilla/5.0 (research client)"
KF = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"; F = {"mom": "6_Portfolios_ME_Prior_12_2_CSV.zip", "val": "6_Portfolios_2x3_CSV.zip", "cal": "6_Portfolios_ME_OP_2x3_CSV.zip", "var": "25_Portfolios_ME_VAR_5x5_CSV.zip", "ff": "F-F_Research_Data_Factors_CSV.zip", "dev": "Developed_ex_US_3_Factors_CSV.zip", "em": "Emerging_5_Factors_CSV.zip"}
ETF = ["MTUM", "VLUE", "QUAL", "USMV", "SPY", "EFA", "EEM", "TLT", "TIP", "GLD", "VUSTX", "VIPSX", "GC=F"]
def baja(u, f):
    if not f.exists(): subprocess.run(["curl", "-sSf", "-m", "60", "-A", UA, "-o", str(f), u], check=True)
def kf(k, col):
    z = zipfile.ZipFile(D / F[k]); t = z.read(z.namelist()[0]).decode("latin1").splitlines(); i = next(j for j, l in enumerate(t) if l.startswith(",")); c = [x.strip() for x in t[i].split(",")[1:]]; o = {}
    for l in t[i + 1:]:
        p = l.split(",")
        if not (p[0].strip().isdigit() and len(p[0].strip()) == 6): break
        o[pd.Period(p[0].strip()[:4] + "-" + p[0].strip()[4:], "M")] = [float(x) for x in p[1:]]
    d = pd.DataFrame(o, index=c).T; d = d.where(d > -99); return d if col is None else d[col] / 100
def yh(t):
    r = json.loads((D / f"{t}.json").read_text())["chart"]["result"][0]; i = pd.to_datetime(r["timestamp"], unit="s", utc=True).tz_convert("America/New_York").tz_localize(None).normalize(); q = r["indicators"]
    d = pd.DataFrame({"c": q["quote"][0]["close"], "a": q["adjclose"][0]["adjclose"]}, i).dropna(); d = d[~d.index.duplicated(keep="last")]; m = d.groupby(d.index.to_period("M")).last(); m = m[m.index < "2026-12"]; r = m.pct_change().iloc[1:]; return r.a, (r.a - r.c).clip(lower=0), m.c
if __name__ == "__main__":
    with ThreadPoolExecutor(6) as ex:
        list(ex.map(lambda x: baja(*x), [(KF + f, D / f) for f in F.values()] + [(f"https://query1.finance.yahoo.com/v8/finance/chart/{t}?period1=0&period2=1798000000&interval=1d&events=div", D / f"{t}.json") for t in ETF] + [("https://raw.githubusercontent.com/datasets/gold-prices/main/data/monthly.csv", D / "oro_medias.csv")]))
    print({k: kf(k, None).columns.tolist()[:26] for k in F if k != "var"}); v = kf("var", None); print("var", v.columns.tolist())
    ff = kf("ff", None) / 100; rf = ff["RF"]; Y = {t: yh(t) for t in ETF}; g = pd.read_csv(D / "oro_medias.csv"); g = pd.Series(g.Price.values, pd.PeriodIndex(g.Date, freq="M")); g = g.groupby(level=0).last().pct_change()
    s = {"MTUM": kf("mom", "BIG HiPRIOR"), "VLUE": kf("val", "BIG HiBM"), "QUAL": kf("cal", "BIG HiOP"), "USMV": v["BIG LoVAR"] / 100, "SPY": ff["Mkt-RF"] + rf, "EFA": kf("dev", "Mkt-RF") + kf("dev", "RF"), "EEM": kf("em", "Mkt-RF") + kf("em", "RF"), "TLT": Y["VUSTX"][0], "TIP": Y["VIPSX"][0], "GLD": Y["GC=F"][0]}
    com = {"MTUM": .0015, "VLUE": .0015, "QUAL": .0015, "USMV": .0015, "SPY": .0009, "EFA": .0032, "EEM": .007, "TLT": 0, "TIP": 0, "GLD": .004}; P, V = {}, []
    for t in s:
        e = Y[t][0]; x = s[t].dropna(); j = pd.concat([e, x], axis=1, join="inner").dropna(); V.append((t, str(x.index[0]), str(e.index[0]), len(j), j.corr().iloc[0, 1], j.iloc[:, 0].std() * 12 ** .5, j.iloc[:, 1].std() * 12 ** .5, (j.iloc[:, 0] - j.iloc[:, 1]).std() * 12 ** .5)); z = x - com[t] / 12
        if t == "GLD": m = g[g.index < x.index[0]]; z = pd.concat([m - com[t] / 12, z])
        P[t] = pd.concat([z[z.index < e.index[0]], e])
    P = pd.DataFrame(P); P = P[(P.index >= "1987-01") & (P.index <= "2026-11")]; print(pd.DataFrame(V, columns=["pieza", "sustituto desde", "ETF desde", "meses comunes", "correlación", "vol ETF", "vol sustituto", "vol diferencia"]).round(3).to_string())
    j = pd.concat([g, Y["GC=F"][0]], axis=1, join="inner").dropna(); print("oro medias frente a cierre: razón de vol", round(j.iloc[:, 1].std() / j.iloc[:, 0].std(), 2)); print("primer dato:", {t: str(P[t].first_valid_index()) for t in P}, "huecos después:", {t: int(P[t][P[t].first_valid_index():].isna().sum()) for t in P}, "último RF", rf.index[-1])
    P.to_parquet(O / "piezas.parquet"); pd.DataFrame({t: Y[t][1] for t in s}).to_parquet(O / "dividendos.parquet"); rf.rename("rf").to_frame().to_parquet(O / "letras.parquet"); pd.DataFrame({t: Y[t][2] for t in s}).to_parquet(O / "precios.parquet")
