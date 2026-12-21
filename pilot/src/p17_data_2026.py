"""Piloto · paso 17: datos 2016-2026 para el backtest fuera de muestra (2022 → hoy).

Fuentes (todas públicas):
  * Composición histórica del S&P 500: repositorio fja05680/sp500 (GitHub),
    fichero 'S&P 500 Historical Components & Changes (Updated).csv' (lista de
    miembros en cada fecha de cambio; última fecha 2026-08-18 → se mantiene la
    última lista hasta hoy).
  * Precios diarios: dataset de Hugging Face AYUSHKHAIRE/all-stock-market-data-
    daily-updates (CC0; OHLCV diario estilo Yahoo, ajustado por splits pero NO por
    dividendos; solo valores que cotizan hoy → faltan las empresas deslistadas).
  * Fundamentales: SEC EDGAR (companyfacts y submissions), como en p2/p2d; solo se
    descargan los CIK que no estaban ya.

Identificador de la acción = ticker actual (fichero de precios). Cada ticker de
la composición (en su fecha) se lleva a CIK y del CIK al ticker actual:
  1) tickers vigentes de company_tickers.json, si el CIK presentó algún 10-K en
     torno a esa fecha (evita tickers reutilizados por otra empresa);
  2) si no, los enlaces símbolo→CIK ya validados del piloto 2017-2021 (p4).
Salidas en data/processed/ext2026/ y resumen de cobertura en results/p17_*.csv.
"""
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p2_edgar_download import CF, RAW, get, identity, norm  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "data" / "processed" / "ext2026"
PXD = ROOT / "data" / "raw" / "prices_hf"
SUB = RAW / "submissions"
RES = ROOT / "results"
import os  # noqa: E402  (versiones fijas opcionales para reproducir: FJA_REV, HF_REV)
MEMB_URL = (f"https://raw.githubusercontent.com/fja05680/sp500/{os.environ.get('FJA_REV', 'master')}/"
            "S%26P%20500%20Historical%20Components%20%26%20Changes%20(Updated).csv")
HF = "AYUSHKHAIRE/all-stock-market-data-daily-updates"
HF_REV = os.environ.get("HF_REV", "main")       # p. ej. el commit usado el 2026-12-11 (ver reproducir/README.md)
HF_URL = f"https://huggingface.co/datasets/{HF}/resolve/{HF_REV}/"
START, END = "2016-12-31", "2026-11-30"   # meses de formación necesarios
# CIK de tickers que ya no figuran en company_tickers.json (comprobados en la API
# submissions: nombre y 10-K presentados en el periodo de pertenencia)
MANUAL_CIK = {"KVUE": 1944048, "WBD": 1437107, "CTRA": 858470, "DAY": 1725057, "FI": 798354,
              "PEAK": 765880, "VIAC": 813828, "PARA": 813828, "EA": 712515, "BK": 1390777}
# cambios de ticker con la serie completa bajo el ticker nuevo
RENAME = {"FB": ["META"], "PEAK": ["DOC"], "FI": ["FISV"], "VIAC": ["PARA", "PSKY"],
          "BK": ["BNY"], "CDAY": ["DAY"], "ANTM": ["ELV"]}


def membership() -> pd.DataFrame:
    f = ROOT / "data" / "raw" / "sp500_components.csv"
    if not f.exists():
        f.write_bytes(requests.get(MEMB_URL, timeout=60).content)
    c = pd.read_csv(f, parse_dates=["date"]).sort_values("date")
    me = pd.date_range(START, END, freq="ME")
    rows = []
    for d in me:
        last = c[c.date <= d].iloc[-1]
        for t in last.tickers.split(","):
            rows.append((d, t.strip()))
    M = pd.DataFrame(rows, columns=["fecha", "ticker_hist"])
    # sufijo -AAAAMM = ya retirado en el fichero original; aquí no aparece en fechas vigentes
    M["key"] = M.ticker_hist.map(norm)
    return M


def hf_files() -> set:
    f = PXD / "_files.json"
    if not f.exists():
        from huggingface_hub import HfApi
        fs = HfApi().list_repo_files(HF, repo_type="dataset", revision=HF_REV)
        f.write_text(json.dumps(fs))
    return {Path(p).stem: p for p in json.loads(f.read_text()) if p.endswith(".csv")}


def tenk_years(sess, ciks) -> dict:
    """CIK -> (primer, último) año con 10-K (submissions; se descargan si faltan)."""
    out = {}
    for c in ciks:
        f = SUB / f"CIK{int(c):010d}.json"
        if not f.exists():
            get(sess, f"https://data.sec.gov/submissions/CIK{int(c):010d}.json", f); time.sleep(0.12)
        if not f.exists():
            continue
        js = json.load(open(f))
        r = js["filings"]["recent"]
        yrs = [int(d[:4]) for d, fm in zip(r["filingDate"], r["form"]) if fm in ("10-K", "10-K405", "10-KT")]
        if yrs:
            out[int(c)] = (min(yrs) if not js["filings"].get("files") else 1990, max(yrs))
    return out


def main():
    EXT.mkdir(parents=True, exist_ok=True); PXD.mkdir(parents=True, exist_ok=True)
    s = requests.Session()
    s.headers.update({"User-Agent": identity(), "Accept-Encoding": "gzip, deflate"})
    M = membership()
    # tramos continuos de pertenencia por ticker (un ticker puede pasar a otra empresa:
    # DOW, FOX, IR...); cada tramo se enlaza por separado
    M = M.sort_values(["key", "fecha"])
    M["tramo"] = (M.groupby("key").fecha.diff() > pd.Timedelta(days=40)).groupby(M.key).cumsum()
    U = M.groupby(["key", "tramo"]).fecha.agg(["min", "max"]).reset_index()

    T = pd.DataFrame(json.load(open(RAW / "company_tickers.json")).values())
    T["key"] = T.ticker.map(norm)
    cur = T.groupby("key").cik_str.first()
    tick_of = T.groupby("cik_str").key.apply(list)        # CIK -> tickers vigentes (orden SEC)
    old = pd.read_csv(RES / "p4_enlaces_secid_cik.csv").dropna(subset=["symbol"])
    old["key"] = old.symbol.map(norm)
    oldm = old.groupby("key").cik.first()

    cand = set(cur.reindex(U.key).dropna().astype(int)) | set(oldm.reindex(U.key).dropna().astype(int))
    yrs = tenk_years(s, sorted(cand))

    rows = []
    for r in U.itertuples():
        cik, via = np.nan, "sin CIK"
        c1 = cur.get(r.key)
        if c1 is not None and c1 in yrs and yrs[c1][0] <= r.min.year + 1 and yrs[c1][1] >= r.max.year - 1:
            cik, via = int(c1), "company_tickers"
        elif r.key in oldm.index:
            cik, via = int(oldm[r.key]), "enlace piloto"
        elif r.key in MANUAL_CIK:
            cik, via = MANUAL_CIK[r.key], "manual (verificado en submissions)"
        elif c1 is not None:
            cik, via = int(c1), "company_tickers (sin 10-K que lo confirme)"
        rows.append((r.key, r.tramo, r.min, r.max, cik, via))
    K = pd.DataFrame(rows, columns=["key", "tramo", "min", "max", "cik", "via"])
    files = hf_files()

    def load(t):
        f = PXD / f"{t}.csv"
        if not f.exists():
            r = requests.get(HF_URL + files[t], timeout=120)
            r.raise_for_status(); f.write_bytes(r.content)
        d = pd.read_csv(f)
        d["date"] = pd.to_datetime(d.timestamp, unit="s", utc=True).dt.tz_convert("America/New_York").dt.normalize().dt.tz_localize(None)
        return d.drop(columns="timestamp")

    # Algunos ficheros vigentes están truncados (p. ej. AES, WBD: una sola fila). Si la
    # versión actual no cubre la entrada en el índice, se busca la versión más
    # reciente del repositorio que sí la cubra y se le añaden las filas nuevas.
    from huggingface_hub import HfApi
    commits = HfApi().list_repo_commits(HF, repo_type="dataset", revision=HF_REV)[::7]   # con HF_REV fijo, la lista es la de entonces
    REV = PXD / "rev"; REV.mkdir(exist_ok=True)

    def load_rev(t, c):
        f = REV / f"{t}_{c.commit_id[:10]}.csv"
        if not f.exists():
            r = requests.get(f"https://huggingface.co/datasets/{HF}/resolve/{c.commit_id}/{files[t]}", timeout=120)
            if r.status_code != 200:
                return None
            f.write_bytes(r.content)
        d = pd.read_csv(f)
        d["date"] = pd.to_datetime(d.timestamp, unit="s", utc=True).dt.tz_convert("America/New_York").dt.normalize().dt.tz_localize(None)
        return d.drop(columns="timestamp")

    span, repaired = {}, {}
    def covers(sp, r):
        return sp[0] <= pd.Timestamp(r.min) + pd.Timedelta(days=35) and sp[1] >= pd.Timestamp(r.min)

    def price_ticker(r):
        """Primer candidato con fichero cuya serie ya existe al entrar en el índice
        (un ticker reutilizado por otra empresa empieza después y se descarta)."""
        ts = [r.key] + RENAME.get(r.key, [])
        if not np.isnan(r.cik):
            ts += tick_of.get(int(r.cik), [])
        for t in dict.fromkeys(ts):
            if t not in files:
                continue
            if t not in span:
                d = load(t); span[t] = (d.date.min(), d.date.max())
            if covers(span[t], r):
                return t
        # versiones anteriores, solo para el ticker de la composición y su CIK vigente
        for t in dict.fromkeys(ts):
            if t not in files or t in repaired:
                continue
            for c in commits:
                d = load_rev(t, c)
                if d is not None and len(d) > 250 and covers((d.date.min(), d.date.max()), r):
                    new = load(t)
                    repaired[t] = pd.concat([d, new[new.date > d.date.max()]], ignore_index=True)
                    print(f"  {t}: serie reparada con la versión {c.created_at.date()} "
                          f"({d.date.min().date()}–{d.date.max().date()}) + {int((new.date > d.date.max()).sum())} filas nuevas")
                    span[t] = (repaired[t].date.min(), repaired[t].date.max())
                    return t
        # el ticker cambió de empresa sin salir del índice (FOX 2019, IR 2020): la serie
        # solo cubre la parte final del tramo; los meses anteriores quedan sin precio
        for t in dict.fromkeys(ts):
            if t in span and span[t][0] <= pd.Timestamp(r.max) and len(load(t)) > 250:
                return t
        return None
    K["ticker"] = [price_ticker(r) for r in K.itertuples()]
    # enlaces erróneos detectados al revisar los cambios de ticker: DNB (Dun & Bradstreet)
    # llevaba al CIK de Moody's en el piloto; SATS (EchoStar) al CIK de otra empresa
    K.loc[K.key.isin(["DNB", "SATS"]) & (K.ticker != K.key), ["cik", "ticker"]] = [np.nan, None]
    # PARA: el ticker vigente es de otra empresa (CIK 1826011, precios sin sentido);
    # Paramount Global (CIK 813828) cotiza ahora como PSKY con toda su historia
    K.loc[K.key == "PARA", ["cik", "ticker", "via"]] = [813828, "PSKY", "manual (PARA→PSKY)"]
    K.loc[K.key == "PSKY", ["cik", "via"]] = [813828, "manual (PARA→PSKY)"]
    K.to_csv(RES / "p17_mapeo_tickers.csv", index=False)
    print("tickers con precio:", K.ticker.notna().sum(), "de", len(K), flush=True)

    # ---- precios ----
    need = sorted(K.ticker.dropna().unique())
    bars = []
    pd.Series({t: len(v) for t, v in repaired.items()}, name="filas").to_csv(RES / "p17_series_reparadas.csv")
    for t in need:
        d = repaired[t].copy() if t in repaired else load(t)
        d = d[d.date >= "2011-01-01"]
        d["ticker"] = t
        bars.append(d)
    B = pd.concat(bars, ignore_index=True).drop_duplicates(["ticker", "date"], keep="last")
    B = B[(B.close > 0) & B.high.notna() & B.low.notna()]
    B.to_parquet(EXT / "daily_bars.parquet", index=False)

    # ---- composición mensual por ticker actual ----
    M = M.merge(K[["key", "tramo", "cik", "ticker"]], on=["key", "tramo"], how="left")
    M.to_parquet(EXT / "membership_monthly.parquet", index=False)
    m = M[M.fecha >= START]
    cov = m.assign(ok=m.ticker.notna()).groupby(m.fecha.dt.year).ok.agg(["mean", "size"])
    cov.to_csv(RES / "p17_cobertura_precios.csv")
    print("cobertura de precios (miembros con serie):\n", cov.round(3).to_string())
    miss = K[K.ticker.isna() & (K["max"] >= "2021-12-31")]
    miss.to_csv(RES / "p17_miembros_sin_precio.csv", index=False)
    print("miembros 2022+ sin precio:", len(miss))

    # ---- EDGAR para los CIK nuevos ----
    ciks = sorted(K.cik.dropna().astype(int).unique())
    new = [c for c in ciks if not (CF / f"CIK{c:010d}.json").exists()]
    print("companyfacts nuevos:", len(new))
    for c in new:
        get(s, f"https://data.sec.gov/api/xbrl/companyfacts/CIK{c:010d}.json", CF / f"CIK{c:010d}.json")
        time.sleep(0.12)
    # submissions completas (ficheros adicionales) y fechas de los 10-K de todos los CIK
    fil = []
    for c in ciks:
        f = SUB / f"CIK{c:010d}.json"
        if not f.exists():
            get(s, f"https://data.sec.gov/submissions/CIK{c:010d}.json", f); time.sleep(0.12)
        js = json.load(open(f))
        parts = [js["filings"]["recent"]]
        for extra in js["filings"].get("files", []):
            g = SUB / extra["name"]
            if not g.exists():
                get(s, f"https://data.sec.gov/submissions/{extra['name']}", g); time.sleep(0.12)
            parts.append(json.load(open(g)))
        for p in parts:
            d = pd.DataFrame({k: p[k] for k in ("accessionNumber", "form", "filingDate", "reportDate")})
            d = d[d.form.isin(["10-K", "10-K405", "10-KT", "10-K/A"])]
            d["cik"] = c
            fil.append(d)
    pd.concat(fil, ignore_index=True).to_parquet(EXT / "filings_10k.parquet", index=False)
    pd.Series(ciks, name="cik").to_csv(EXT / "ciks.csv", index=False)
    print("CIK totales:", len(ciks))


if __name__ == "__main__":
    main()
