"""p72 · Cambios en las cuentas de cada 10-Q/10-K original, con la hora de publicación de la SEC. Sin rentabilidades.
Cada cifra (trimestre actual y comparativas) es la última conocida al presentarse ese informe; así las comparativas ya vienen ajustadas por splits y reexpresiones conocidas.
Señales, frente al mismo trimestre del año anterior (nombre y signo de JKP cuando existe):
  Resultados (+)  niq_su, saleq_su (cambio menos su media, entre su desviación, 8 trimestres), niq_at_chg1, opq_at_chg1, ocfq_at_chg1 (cambio de beneficio, resultado operativo y caja operativa sobre activos)
  Balance (-)     at_gr1 (activos), noa_gr1a (activos operativos netos), cowc_gr1a (circulante), chcsho_12m (acciones)
Salida: data/processed/p72/informes.parquet (una fila por informe) y anuncios.parquet (8-K con resultados)."""
import json, sys, time
from multiprocessing import Pool
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import p32_referencia_v2 as ref
import p3_fundamentals as p3
R = Path(__file__).resolve().parents[1]; O = R / "data/processed/p72"; E = R / "data/raw/edgar"
T = {k: p3.ITEMS[k] for k in ("AT", "CA", "CL", "CASH", "DLC", "DLTT", "SEQ", "SALE", "OI", "NI")}
T["SALE"] = T["SALE"] + ["RevenuesNetOfInterestExpense"]
T["OCF"] = ["NetCashProvidedByUsedInOperatingActivities", "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"]
T["SH"] = ["WeightedAverageNumberOfDilutedSharesOutstanding", "WeightedAverageNumberOfSharesOutstandingBasic"]
FLUJO = {"SALE", "OI", "NI", "OCF"}
D = np.timedelta64(1, "D")
RES, BAL = ["niq_su", "saleq_su", "niq_at_chg1", "opq_at_chg1", "ocfq_at_chg1"], ["at_gr1", "noa_gr1a", "cowc_gr1a", "chcsho_12m"]


def presentaciones(c):
    F = []
    for f in list((E / "submissions").glob(f"CIK{c:010d}*.json")) + list((E / "submissions_extra").glob(f"CIK{c:010d}*.json")):
        d = json.loads(f.read_text()); r = d.get("filings", {}).get("recent", d)
        if "form" in r:
            F.append(pd.DataFrame({k: r.get(k, [""] * len(r["form"])) for k in ("accessionNumber", "form", "filingDate", "reportDate", "acceptanceDateTime", "items")}))
    if not F:
        return None
    F = pd.concat(F).drop_duplicates("accessionNumber")
    F["hora"] = pd.to_datetime(F.acceptanceDateTime, utc=True, errors="coerce").dt.tz_convert("America/New_York").dt.tz_localize(None)
    return F


class Hechos:
    def __init__(s, js):
        s.h = {}; g = js.get("facts", {}).get("us-gaap", {})
        for k, tags in T.items():
            for t in tags:
                u = g.get(t, {}).get("units", {}).get("shares" if k == "SH" else "USD")
                if u:
                    x = pd.DataFrame(u); x["start"] = x["start"] if "start" in x else None
                    s.h[k, t] = tuple(pd.to_datetime(x[c]).values.astype("datetime64[D]") for c in ("start", "end", "filed")) + (x.val.astype(float).values,)

    def val(s, k, t, F, fin, dur=None):
        """Última cifra presentada hasta F para el periodo que cierra en fin (margen 8 días). Devuelve valor e inicio."""
        z = s.h.get((k, t))
        if z is None:
            return np.nan, None
        a, b, f, v = z
        m = (f <= F) & (np.abs((b - fin) / D) <= 8)
        if dur:
            d = (b - a) / D; m &= (d >= dur[0]) & (d <= dur[1])
        else:
            m &= np.isnat(a)
        if not m.any():
            return np.nan, None
        i = np.flatnonzero(m); i = i[f[i] == f[i].max()][-1]
        return v[i], a[i]

    def trim(s, k, t, F, fin):
        """Trimestre suelto: el publicado, o acumulado del año menos el acumulado al trimestre anterior."""
        v, _ = s.val(k, t, F, fin, (76, 104))
        if np.isfinite(v):
            return v
        for lo, hi in ((168, 195), (258, 288), (345, 378)):
            v, a = s.val(k, t, F, fin, (lo, hi))
            if np.isfinite(v):
                w, a2 = s.val(k, t, F, fin - 91 * D, (lo - 105, hi - 76))
                return v - w if np.isfinite(w) and abs((a - a2) / D) <= 8 else np.nan
        return np.nan


def uno(c):
    f, F = E / "companyfacts" / f"CIK{c:010d}.json", presentaciones(c)
    if F is None or not f.exists():
        return None, None
    an = F[(F.form == "8-K") & F["items"].astype(str).str.contains("2.02", regex=False)][["hora"]].assign(cik=c)
    P = F[F.form.isin(["10-Q", "10-K", "10-KT", "10-QT"]) & (F.reportDate != "") & (F.filingDate >= "2010-06-01")].sort_values("hora")
    H, out = Hechos(json.loads(f.read_text())), []
    for a, fo, fd, rd, h in P[["accessionNumber", "form", "filingDate", "reportDate", "hora"]].itertuples(index=False):
        FD, e = np.datetime64(fd), np.datetime64(rd); ya = e - 365 * D
        def par(k, g):
            for t in T[k]:
                x, y = g(k, t, e), g(k, t, ya)
                if np.isfinite(x) and np.isfinite(y):
                    return x, y
            return np.nan, np.nan
        q = {k: par(k, lambda k, t, z: H.trim(k, t, FD, z)) for k in FLUJO}
        s = {k: par(k, lambda k, t, z: H.val(k, t, FD, z)[0]) for k in T if k not in FLUJO | {"SH"}}
        sh = par("SH", lambda k, t, z: next((v for d in ((76, 104), (168, 378)) if np.isfinite(v := H.val(k, t, FD, z, d)[0])), np.nan))
        r = dict(cik=c, accn=a, form=fo, fin=pd.Timestamp(e), presentado=pd.Timestamp(FD), hora=h)
        at, at0 = s["AT"]; at0 = at0 if at0 > 0 else np.nan; at = at if at > 0 else np.nan
        for n, k in (("niq_su", "NI"), ("saleq_su", "SALE")):
            d = np.full(9, np.nan)                                      # cada variación, dentro de una misma etiqueta (en 2018 muchas empresas cambiaron la de ventas)
            for t in T[k]:
                if np.isnan(d).any():
                    v = np.array([H.trim(k, t, FD, e - int(round(91.31 * i)) * D) for i in range(13)]); d = np.where(np.isnan(d), v[:9] - v[4:13], d)
            if np.isfinite(d[0]) and np.isfinite(d[1:]).sum() >= 6 and np.nanstd(d[1:], ddof=1) > 0:
                r[n] = (d[0] - np.nanmean(d[1:])) / np.nanstd(d[1:], ddof=1)
        for n, k in (("niq_at_chg1", "NI"), ("opq_at_chg1", "OI"), ("ocfq_at_chg1", "OCF")):
            r[n] = q[k][0] / at - q[k][1] / at0
        r["at_gr1"] = at / at0 - 1
        de = [np.nansum([s["DLC"][i], s["DLTT"][i]]) for i in (0, 1)]
        r["noa_gr1a"] = ((s["SEQ"][0] + de[0] - s["CASH"][0]) - (s["SEQ"][1] + de[1] - s["CASH"][1])) / at0
        w = [(s["CA"][i] - s["CASH"][i]) - (s["CL"][i] - np.nan_to_num(s["DLC"][i])) for i in (0, 1)]
        r["cowc_gr1a"] = (w[0] - w[1]) / at0
        r["chcsho_12m"] = sh[0] / sh[1] - 1 if sh[1] and sh[1] > 0 and .2 < sh[0] / sh[1] < 5 else np.nan
        out.append(r)
    return pd.DataFrame(out), an


if __name__ == "__main__":
    t0 = time.time()
    C = {int(c) for _, q, *_ in ref.segmentos() for c in q.cik.dropna()} | {int(c) for c in pd.read_parquet(R / "data/processed/p70/panel.parquet", columns=["cik"]).cik.dropna()}
    with Pool(4) as po:
        Z = po.map(uno, sorted(C), chunksize=8)
    X = pd.concat([z[0] for z in Z if z[0] is not None and len(z[0])], ignore_index=True)
    X.to_parquet(O / "informes.parquet"); pd.concat([z[1] for z in Z if z[1] is not None]).to_parquet(O / "anuncios.parquet")
    print("empresas", len(C), "con informes", X.cik.nunique(), "informes", len(X), "s", round(time.time() - t0))
    print(X[X.hora.isna()].shape[0], "sin hora"); print(X[X.presentado >= "2012"][RES + BAL].notna().groupby(X.presentado.dt.year).mean().round(2).to_string())
