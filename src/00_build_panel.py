"""Fase 0: panel normalizado (Chen-Pelger-Zhu) y factores externos.

- Reconstruye el panel acción x mes a partir de los tensores NPZ de CPZ
  (conservan el identificador anónimo de empresa, necesario para el turnover).
- Comprueba la alineación temporal (características conocidas antes de `ret`).
- Comprueba que las características ya vienen en rango por fecha.
- Construye el objetivo (rango estandarizado y retorno desmediado) y pesos 1/N(t).
- Procesa FF5 + UMD + reversión, 49 industrias, AQR (QMJ, BAB, HML-Devil),
  JKP (13 temas y 153 factores, EE. UU., VW cap), Chen-Zimmermann (señales
  publicadas, carteras LS) y el diferencial BAA-AAA de FRED.
"""
import io
import zipfile

import numpy as np
import pandas as pd

from common import CHARS, PROC, RAW, TAB, rank_std

NPZ = RAW / "cpz" / "npz" / "datasets" / "char"


def build_panel() -> pd.DataFrame:
    frames, offset = [], 0
    for split in ["train", "valid", "test"]:
        z = np.load(NPZ / f"Char_{split}.npz", allow_pickle=True)
        data, dates, var = z["data"], z["date"], list(z["variable"])
        T, N, K = data.shape
        assert var[0] == "ret" and var[1:] == CHARS
        t_idx, n_idx = np.nonzero(data[:, :, 0] != -99.99)
        df = pd.DataFrame(data[t_idx, n_idx, :], columns=var)
        df.insert(0, "permno", n_idx + offset)
        df.insert(0, "date", pd.to_datetime(dates[t_idx].astype(str)))
        df["split"] = split
        frames.append(df)
        offset += N  # espacios de identificadores separados por tensor
    p = pd.concat(frames, ignore_index=True)
    p["date"] = p["date"] + pd.offsets.MonthEnd(0)
    return p


def check_timing(p: pd.DataFrame) -> pd.DataFrame:
    """¿Las características de la fila t excluyen el `ret` de la fila t?

    Si `ret` de la fila t reaparece como retorno pasado (ST_REV) en la fila t+1
    y NO en la fila t, las características de t son anteriores a `ret` de t
    (sin look-ahead). Este test NO fija la etiqueta del mes: eso se comprueba
    frente a los factores de Fama-French en 07_tests.py.
    """
    q = p[p.split == "train"][["date", "permno", "ret", "ST_REV", "r2_1"]].copy()
    q["ret_rank"] = q.groupby("date")["ret"].rank(pct=True) - 0.5
    nxt = q[["date", "permno", "ST_REV", "r2_1"]].copy()
    nxt["date"] = nxt["date"] - pd.offsets.MonthEnd(1)
    m = q.merge(nxt, on=["date", "permno"], suffixes=("", "_next"))
    out = pd.DataFrame({
        "corr_same_row": [q.ret_rank.corr(q.ST_REV), q.ret_rank.corr(q.r2_1)],
        "corr_next_row": [m.ret_rank.corr(m.ST_REV_next), m.ret_rank.corr(m.r2_1_next)],
    }, index=["ST_REV", "r2_1"])
    return out


def check_ranks(p: pd.DataFrame) -> pd.DataFrame:
    """Rango y uniformidad de las características por fecha."""
    s = p[CHARS]
    g = p.groupby("date")[CHARS]
    return pd.DataFrame({
        "min": s.min(), "max": s.max(), "mean": s.mean(),
        "mean_of_date_means_abs": g.mean().abs().mean(),
        "share_exact_zero": (s == 0).mean(),
        "n_unique_avg_per_date": g.nunique().mean(),
    })


# ---------------------------------------------------------------------------
# Factores externos
# ---------------------------------------------------------------------------
def read_french_csv(path, skip_to_header: str = ",") -> pd.DataFrame:
    """Lee la primera tabla mensual (YYYYMM) de un CSV de Ken French."""
    lines = open(path, encoding="latin-1").read().splitlines()
    start = next(i for i, l in enumerate(lines) if l.strip().startswith(",") or
                 (l.strip().lower().startswith(",") ))
    rows = []
    for l in lines[start + 1:]:
        parts = [x.strip() for x in l.split(",")]
        if len(parts[0]) != 6 or not parts[0].isdigit():
            break
        rows.append(parts)
    cols = ["yyyymm"] + [c.strip() for c in lines[start].split(",")[1:]]
    df = pd.DataFrame(rows, columns=cols[:len(rows[0])])
    df.index = pd.to_datetime(df.pop("yyyymm"), format="%Y%m") + pd.offsets.MonthEnd(0)
    df = df.apply(pd.to_numeric, errors="coerce") / 100
    df[df <= -0.99] = np.nan  # -99.99 = faltante
    return df


def build_ff():
    ff = RAW / "ff"
    f5 = read_french_csv(ff / "F-F_Research_Data_5_Factors_2x3.csv")
    mom = read_french_csv(ff / "F-F_Momentum_Factor.csv")
    mom.columns = ["UMD"]
    rev = read_french_csv(ff / "F-F_ST_Reversal_Factor.csv")
    rev.columns = ["ST_Rev"]
    f3 = read_french_csv(ff / "F-F_Research_Data_Factors.csv")[["Mkt-RF", "RF"]]
    f3.columns = ["MKT_long", "RF_long"]  # desde 1926 (para régimen)
    F = f3.join(f5.drop(columns=["Mkt-RF", "RF"]), how="left").join(mom).join(rev)
    F = F.rename(columns={"MKT_long": "Mkt-RF", "RF_long": "RF"})
    F.to_parquet(PROC / "factors_ff.parquet")

    # Volatilidad realizada diaria del mercado (para régimen)
    lines = open(ff / "F-F_Research_Data_Factors_daily.csv", encoding="latin-1").read().splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith(","))
    rows = [l.split(",") for l in lines[start + 1:] if l[:8].strip().isdigit() and len(l.split(",")[0].strip()) == 8]
    d = pd.DataFrame(rows, columns=["d", "mkt", "smb", "hml", "rf"])
    d.index = pd.to_datetime(d.pop("d").str.strip(), format="%Y%m%d")
    d = d.astype(float) / 100
    d["mktret"] = d.mkt + d.rf
    d.to_parquet(PROC / "ff_daily.parquet")

    ind = read_french_csv(ff / "49_Industry_Portfolios.csv")  # primera tabla = VW
    ind.to_parquet(PROC / "ff49_vw.parquet")
    return F


def read_aqr(path, sheet, col="USA"):
    raw = pd.read_excel(path, sheet_name=sheet, header=None)
    h = raw.index[raw.iloc[:, 0].astype(str).str.upper().eq("DATE")][0]
    df = raw.iloc[h + 1:].copy()
    df.columns = raw.iloc[h].astype(str)
    df = df[["DATE", col]].dropna()
    df.index = pd.to_datetime(df.pop("DATE")) + pd.offsets.MonthEnd(0)
    return df[col].astype(float)


def build_aqr():
    a = RAW / "aqr"
    out = pd.DataFrame({
        "QMJ": read_aqr(a / "Quality-Minus-Junk-Factors-Monthly.xlsx", "QMJ Factors"),
        "BAB": read_aqr(a / "Betting-Against-Beta-Equity-Factors-Monthly.xlsx", "BAB Factors"),
        "HML_Devil": read_aqr(a / "The-Devil-in-HMLs-Details-Factors-Monthly.xlsx", "HML Devil"),
        "UMD_AQR": read_aqr(a / "The-Devil-in-HMLs-Details-Factors-Monthly.xlsx", "UMD"),
        "MKT_AQR": read_aqr(a / "The-Devil-in-HMLs-Details-Factors-Monthly.xlsx", "MKT"),
    })
    out.to_parquet(PROC / "factors_aqr.parquet")
    return out


def build_jkp():
    j = RAW / "jkp"
    th = pd.read_parquet(j / "usa_all_themes_monthly_vw_cap.parquet")
    fa = pd.read_parquet(j / "usa_all_factors_monthly_vw_cap.parquet")
    mk = pd.read_parquet(j / "usa_mkt_monthly_vw_cap.parquet")
    print("JKP cols", th.columns.tolist(), fa.columns.tolist(), mk.columns.tolist())

    def wide(df):
        df = df.copy()
        df["date"] = pd.to_datetime(df["date"]) + pd.offsets.MonthEnd(0)
        return df.pivot_table(index="date", columns="name", values="ret")
    W_th, W_fa = wide(th), wide(fa)
    W_th.to_parquet(PROC / "jkp_themes.parquet")
    W_fa.to_parquet(PROC / "jkp_factors.parquet")
    # Clusters (temas) de cada factor
    if "cluster" in fa.columns:
        fa[["name", "cluster"]].drop_duplicates().to_csv(PROC / "jkp_factor_cluster.csv", index=False)
    return W_th


def build_cz():
    c = RAW / "cz"
    op = pd.read_parquet(c / "PredictorPortsFull.parquet")
    op = op[op.port == "LS"].copy()
    op["date"] = pd.to_datetime(op["date"]) + pd.offsets.MonthEnd(0)
    W = op.pivot_table(index="date", columns="signalname", values="ret") / 100
    W.to_parquet(PROC / "cz_ls.parquet")
    return W


def build_fred():
    f = pd.read_csv(RAW / "fred_baa_aaa.csv")
    f.index = pd.to_datetime(f.pop("observation_date")) + pd.offsets.MonthEnd(0)
    f = f.apply(pd.to_numeric, errors="coerce")
    f["credit_spread"] = f.BAA - f.AAA
    f.to_parquet(PROC / "fred_credit.parquet")
    return f


if __name__ == "__main__":
    p = build_panel()
    print(p.shape, p.date.min(), p.date.max(), p.permno.nunique())
    tim = check_timing(p)
    print(tim)
    tim.to_csv(TAB / "f0_timing_check.csv")
    rk = check_ranks(p)
    rk.to_csv(TAB / "f0_rank_check.csv")
    print(rk.describe().T)

    # Objetivo por fecha
    # CPZ fechan cada fila por el MES DEL RETORNO: `ret` de la fila t es el retorno
    # del mes t y las características son las conocidas al cierre de t-1 (el `ret`
    # de la fila t reaparece como ST_REV en t+1). Se verifica además contra FF
    # (07_tests.py): el spread de r12_2 correlaciona con UMD del MISMO mes.
    p["rdate"] = p["date"]
    p["ret_dm"] = p.ret - p.groupby("date").ret.transform("mean")
    p["y_rank"] = p.groupby("date")["ret"].transform(rank_std)
    p["n_t"] = p.groupby("date")["ret"].transform("size")
    p["w_t"] = 1.0 / p["n_t"]
    p[CHARS] = p[CHARS].astype("float32")
    p.to_parquet(PROC / "panel.parquet", index=False)

    cnt = p.groupby("date").size()
    cnt.to_frame("n_stocks").to_csv(TAB / "f0_n_stocks_by_month.csv")
    print("acciones/mes: min %d mediana %d max %d" % (cnt.min(), cnt.median(), cnt.max()))

    F = build_ff(); print("FF", F.dropna().index.min(), F.index.max(), F.columns.tolist())
    A = build_aqr(); print("AQR", A.dropna().index.min(), A.index.max())
    J = build_jkp(); print("JKP", J.index.min(), J.index.max(), J.columns.tolist())
    C = build_cz(); print("CZ", C.shape, C.index.min(), C.index.max())
    R = build_fred(); print("FRED", R.index.min(), R.index.max())
