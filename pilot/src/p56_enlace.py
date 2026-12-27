"""Piloto · paso 56a: descarga las señales por empresa de OSAP (octubre de 2026, CC BY 4.0) y enlaza las empresas de CPZ con su permno.
Enlace: secuencia mensual de rangos de momentum 12-2 y de distancia al máximo de 52 semanas. No usa rentabilidades ni las señales que se van a probar. Etapas: baja | enlaza"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import p49_residual as n  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW, PROC, RES = ROOT / "data/raw/osap_firma", ROOT / "data/processed/p56", ROOT / "results"
RAW.mkdir(parents=True, exist_ok=True)
PROC.mkdir(parents=True, exist_ok=True)
NOTICIAS = ["AnnouncementReturn", "EarningsStreak", "NumEarnIncrease", "AnalystRevision", "REV6", "UpRecomm", "DownRecomm", "ChangeInRecommendation", "ChForecastAccrual"]
CREC = ["EarningsSurprise", "RevenueSurprise", "ChTax"]              # tema Profit Growth de p32
CLAVE = {"r12_2": "Mom12m", "Rel2High": "High52"}
CONTROL = {"BEME": ("BM", "BMdec"), "IdioVol": ("IdioVol3F",), "NOA": ("NOA",), "Lev": ("Leverage",), "PROF": ("GP",), "Beta": ("Beta",)}
F = RAW / "senales.parquet"


def baja():
    import pyarrow as pa
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    f = "datasets/OpenSourceAP/CrossSection@Data-Release-2026.10/Firm Level Characteristics/signed_predictors_dl_wide.parquet"
    col = ["permno", "yyyymm"] + NOTICIAS + CREC + list(CLAVE.values()) + sorted({c for v in CONTROL.values() for c in v})
    with HfFileSystem(token=False).open(f, block_size=8 << 20) as h:
        q = pq.ParquetFile(h)
        T = [q.read_row_group(i, columns=col) for i in range(q.metadata.num_row_groups)]
    d = pa.concat_tables(T).to_pandas()
    d = d[d.yyyymm >= 196501]
    d[col[2:]] = d[col[2:]].astype("float32")
    d.to_parquet(F)
    print(d.shape, d.yyyymm.min(), d.yyyymm.max(), F.stat().st_size / 1e6, "MB")


def enlaza():
    n.Y1 = 2016
    p = pd.read_parquet(n.m.PANEL, columns=["permno", "date", "LME"] + list(CLAVE) + list(CONTROL))
    p["fid"] = p.permno.map(pd.read_parquet(n.ENLACES).set_index("permno").fid)
    p["ym"] = p.date.dt.year * 12 + p.date.dt.month - 2                                   # mes de la señal: el anterior al de la tenencia
    p["puesto"] = p.groupby("date").LME.rank(method="first", ascending=False)
    usa = p[p.puesto <= n.N_APRENDE].fid.unique()
    d = pd.read_parquet(F, columns=["permno", "yyyymm"] + list(CLAVE.values()) + sorted({c for v in CONTROL.values() for c in v}))
    d["ym"] = d.yyyymm // 100 * 12 + d.yyyymm % 100 - 1
    d = d[d.ym.between(p.ym.min(), p.ym.max())]
    meses = np.sort(p.ym.unique())

    def distancia(a, b, columnas):
        """a: CPZ (fid, ym), b: OSAP (permno, ym); columnas ya en rango 0-1. Distancia cuadrática media en meses comunes."""
        A, B = np.sort(a.fid.unique()), np.sort(b.permno.unique())
        num, com = np.zeros((len(A), len(B)), "float32"), np.zeros((len(A), len(B)), "float32")
        for c, e in columnas:
            X = a.pivot_table(index="ym", columns="fid", values=c).reindex(index=meses, columns=A).values.astype("float32")
            Y = b.pivot_table(index="ym", columns="permno", values=e).reindex(index=meses, columns=B).values.astype("float32")
            mx, my = np.isfinite(X).astype("float32"), np.isfinite(Y).astype("float32")
            X, Y = np.nan_to_num(X), np.nan_to_num(Y)
            num += (X ** 2).T @ my + mx.T @ Y ** 2 - 2 * X.T @ Y
            com += mx.T @ my
        D = np.where(com >= 24, num / np.maximum(com, 1), np.inf)
        i = D.argmin(1)
        o = np.arange(len(A))
        return pd.DataFrame({"fid": A, "permno": B[i], "d": np.sqrt(np.maximum(D[o, i], 0)), "d2": np.sqrt(np.maximum(np.partition(D, 1, axis=1)[:, 1], 0)), "meses": com[o, i] / 2})
    q = p[p.fid.isin(usa)]
    for c, e in CLAVE.items():
        d["k_" + c] = d.groupby("ym")[e].rank(pct=True)
    t = distancia(q.assign(**{c: q[c] + .5 for c in CLAVE}), d, [(c, "k_" + c) for c in CLAVE])
    print("primera pasada: mediana de d y d2", t[["d", "d2"]].median().round(4).to_dict())
    # segunda pasada: rangos dentro de las empresas ya emparejadas, para quitar el efecto de universos distintos
    ok = t[(t.d < .12) & (t.d2 > 1.5 * t.d)]
    ca, pe = set(ok.fid), set(ok.permno)
    a, b = q.copy(), d.copy()
    for c, e in CLAVE.items():
        g = b[b.permno.isin(pe) & b[e].notna()].groupby("ym")[e].apply(lambda s: np.sort(s.values))
        h = a[a.fid.isin(ca) & a[c].notna()].groupby("ym")[c].apply(lambda s: np.sort(s.values))
        for D_, ref_, col, nuevo in ((a, h, c, "z_" + c), (b, g, e, "z_" + c)):
            out = np.full(len(D_), np.nan)
            for k, ix in D_.groupby("ym").indices.items():
                if k in ref_.index:
                    v = D_[col].values[ix]
                    out[ix] = np.where(np.isfinite(v), np.searchsorted(ref_[k], v) / len(ref_[k]), np.nan)
            D_[nuevo] = out
    t = distancia(a, b, [("z_" + c, "z_" + c) for c in CLAVE])
    t["ok"] = (t.d < .06) & (t.d2 > 3 * t.d)
    rep = t[t.ok].permno.duplicated(keep=False)
    print("segunda pasada:", t[["d", "d2", "meses"]].median().round(4).to_dict(), "| enlazadas", int(t.ok.sum()), "de", len(t), "| permno repetidos", int(rep.sum()))
    t[t.ok].to_parquet(PROC / "enlace.parquet")
    j = p[p.puesto <= 500].merge(t.loc[t.ok, ["fid", "permno"]].rename(columns={"permno": "permno_o"}), on="fid", how="left").merge(d.drop(columns="yyyymm").rename(columns={"permno": "permno_o"}), on=["permno_o", "ym"], how="left", suffixes=("", "_o"))
    A = j.ym // 12
    out = {"filas de las 500 enlazadas": {f"{a_}-{z}": float(j[A.between(a_, z)].permno_o.notna().mean()) for a_, z in ((1977, 1986), (1987, 2000), (2001, 2011), (2012, 2016))}, "control (no usado al enlazar)": {}}
    for c, es in CONTROL.items():
        for e in es:
            e_ = e + "_o" if e + "_o" in j else e
            s = [g[c].corr(g[e_], method="spearman") for _, g in j.groupby("ym") if g[[c, e_]].dropna().shape[0] > 50]
            out["control (no usado al enlazar)"][f"{c} ~ {e}"] = float(np.nanmean(s))
    (RES / "p56_enlace.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    {"baja": baja, "enlaza": enlaza}[sys.argv[1]]()
