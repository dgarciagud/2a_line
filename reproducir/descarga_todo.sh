#!/usr/bin/env bash
# Reconstruye los datos del TFM 2A, del piloto S&P 500 y de la réplica de Muse1 en un contenedor nuevo.
# Uso:   bash reproducir/descarga_todo.sh [etapa ...]      (sin argumentos: todas, en orden)
# Ver reproducir/README.md: requisitos (identidad SEC, secreto de Nasdaq, acceso a Muse1), tiempos y versiones.
# Cada etapa es idempotente: si el fichero ya existe, no lo vuelve a descargar.
set -euo pipefail

BASE="${BASE:-/home/user}"                      # el código espera /home/user/{tfm_2a,mlft,replica_muse1}
AQUI="$(cd "$(dirname "$0")/.." && pwd)"        # raíz del repositorio clonado (2a_line)
T="$BASE/tfm_2a"; P="$T/pilot"; R="$BASE/replica_muse1"
LOGS="$BASE/repro_logs"; mkdir -p "$LOGS"

# versiones fijadas (las que se usaron en diciembre de 2026)
JANSEN_COMMIT=4a52be4eca383fc51dd8b375deb54eaeb9c5ede3      # stefan-jansen/machine-learning-for-trading (AlgoSeek S&P 500)
FJA_COMMIT=a2430f2af0c79ddf0748e91de11bdeb1616ab5a7         # fja05680/sp500 (composición histórica)
MUSE1_COMMIT=11820ed                                         # dgarciagud/Muse1, rama estudio-v3-v4
HF_REV_P17=e58ade97605809c19cd3381471f2caabc095a024          # AYUSHKHAIRE/all-stock-market-data-daily-updates, 2026-12-05
HF_REV_P21=36f97c3b16b1b6391c8bc259123fd5ffa82a6066          # ídem, 2026-12-12 (descargas de p21 del 2026-12-14)
OSAP_REL=Data-Release-2026.10

log() { echo "[$(date +%H:%M:%S)] $*"; }
bajar() {  # bajar URL DESTINO: descarga solo si falta; falla si la respuesta no es 2xx
  [ -s "$2" ] && return 0
  mkdir -p "$(dirname "$2")"
  curl -sSfL --retry 4 --retry-delay 5 --max-time 1800 -o "$2.part" "$1" && mv "$2.part" "$2"
}
identidad_sec() {  # comprueba que existe la identidad SEC sin mostrarla
  if ! grep -q '^EDGAR_IDENTITY=' "$P/.env" 2>/dev/null; then       # los lanzadores leen pilot/.env
    echo "Falta la identidad que exige la SEC (nombre y email). Créala tú, sin pegarla en el chat:"
    echo "  printf 'EDGAR_IDENTITY=\"Nombre Apellido tu@email\"\\n' > $P/.env && chmod 600 $P/.env"
    exit 1
  fi
}

# ------------------------------------------------------------------ etapas
enlaces() {  # el código usa rutas absolutas /home/user/tfm_2a: enlaza el clon del repositorio
  if [ ! -e "$T" ]; then ln -s "$AQUI" "$T"; log "enlace $T -> $AQUI"; fi
  [ "$(cd "$T" && pwd -P)" = "$(cd "$AQUI" && pwd -P)" ] || log "AVISO: $T no es este repositorio"
  mkdir -p "$T/data/raw" "$T/data/processed" "$P/data/raw" "$P/data/processed"
}

entorno() {
  python3 -m pip install -q -r "$AQUI/reproducir/requirements.txt"
}

fases0_5() {  # datos de las fases 0-5 (CPZ, French, AQR, JKP, OSAP, FRED)
  local D="$T/data/raw"
  local FF=https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp
  for f in F-F_Research_Data_5_Factors_2x3_CSV F-F_Momentum_Factor_CSV F-F_ST_Reversal_Factor_CSV \
           F-F_Research_Data_Factors_daily_CSV F-F_Research_Data_Factors_CSV 49_Industry_Portfolios_CSV; do
    bajar "$FF/$f.zip" "$D/ff/$f.zip" && (cd "$D/ff" && unzip -o -q "$f.zip")
  done
  local AQ="https://www.aqr.com/-/media/AQR/Documents/Insights/Data-Sets"
  for f in Quality-Minus-Junk-Factors-Monthly.xlsx Betting-Against-Beta-Equity-Factors-Monthly.xlsx \
           The-Devil-in-HMLs-Details-Factors-Monthly.xlsx; do bajar "$AQ/$f" "$D/aqr/$f"; done
  local GD="https://drive.usercontent.google.com/download?export=download&confirm=t&id="
  bajar "${GD}1gNfB8EXMQVz1SnIJ-yMALtdvGEDb8fU2" "$D/cpz/RetChar.csv"
  bajar "${GD}1h9O7YwPLaRBbghtF50Cr-JmIq0aHHi4Y" "$D/cpz/datasets.zip"
  bajar "${GD}1m8H4IOYRAUVDLUrneCQLDDcSHJIsNIY1" "$D/cpz/Macro.csv"
  [ -d "$D/cpz/npz/datasets" ] || (cd "$D/cpz" && mkdir -p npz && unzip -o -q datasets.zip -d npz)
  local J="https://data.jkpfactors.com/public"
  for f in all_themes all_factors mkt; do
    bajar "$J/%5Busa%5D_%5B${f}%5D_%5Bmonthly%5D_%5Bvw_cap%5D.parquet" "$D/jkp/usa_${f}_monthly_vw_cap.parquet"
  done
  if [ ! -s "$D/cz/PredictorPortsFull.parquet" ]; then
    mkdir -p "$D/cz"; (cd "$D/cz" && python3 - <<'EOF'
import openassetpricing as oap
o = oap.OpenAP(202510)
o.dl_signal_doc("pandas").to_csv("SignalDoc.csv", index=False)
o.dl_port("op", "pandas").to_parquet("PredictorPortsFull.parquet")
EOF
    )
  fi
  bajar "https://fred.stlouisfed.org/graph/fredgraph.csv?id=BAA,AAA" "$D/fred_baa_aaa.csv" \
    || log "AVISO: FRED rechaza descargas automáticas (dic. 2026). Baja BAA y AAA a mano desde fred.stlouisfed.org a $D/fred_baa_aaa.csv"
}

algoseek() {  # precios diarios AlgoSeek del S&P 500 2017-2021 (repositorio de S. Jansen, 8,6 MB)
  if [ ! -s "$BASE/mlft/data/equities/market/sp500/daily_bars.parquet" ]; then
    git clone -q --filter=blob:none --no-checkout https://github.com/stefan-jansen/machine-learning-for-trading.git "$BASE/mlft"
    git -C "$BASE/mlft" sparse-checkout set data/equities/market/sp500
    git -C "$BASE/mlft" checkout -q "$JANSEN_COMMIT"
  fi
  ls -la "$BASE/mlft/data/equities/market/sp500/daily_bars.parquet"
}

composicion_sp500() {
  bajar "https://raw.githubusercontent.com/fja05680/sp500/$FJA_COMMIT/S%26P%20500%20Historical%20Components%20%26%20Changes%20(Updated).csv" \
        "$P/data/raw/sp500_components.csv"
}

instantaneas() {  # ficheros que no se pueden volver a descargar igual (ver README)
  mkdir -p "$P/data/raw/darwinex" "$P/data/raw/edgar"
  cp --update=none "$AQUI/reproducir/instantaneas/darwinex_spreads_2026-12-14.json" "$P/data/raw/darwinex/spreads_2026-12-14.json"
  cp --update=none "$AQUI/reproducir/instantaneas/sec_company_tickers_2026-12-07.json" "$P/data/raw/edgar/company_tickers.json"
}

muse1() {  # réplica de Muse1: código del repositorio (commit fijo) + parche de rutas + datos regenerados
  mkdir -p "$R/parte2"
  if [ ! -d "$R/parte2/original" ]; then
    git clone -q https://github.com/dgarciagud/Muse1.git "$R/parte2/original" \
      || { echo "No se pudo clonar dgarciagud/Muse1: añade el repositorio a la sesión y repite."; exit 1; }
    git -C "$R/parte2/original" checkout -q "$MUSE1_COMMIT"
  fi
  if [ ! -d "$R/parte2/replica" ]; then
    cp -r "$R/parte2/original" "$R/parte2/replica"; rm -rf "$R/parte2/replica/.git"
    (cd "$R/parte2/replica" && patch -s -p1 < "$AQUI/muse1_replica/parte2/herramientas/muse1_rutas.patch")
  fi
  cp -r --update=none "$AQUI/muse1_replica/." "$R/"                 # informe, parte 1, herramientas y salidas de referencia (salidas_referencia/)
  identidad_sec
  local S="$R/parte2/replica"
  [ -s "$S/study_2026-12-14/data/ticker_cik.json" ] || bash "$R/parte2/herramientas/lanza_edgar.sh" > "$LOGS/muse1_edgar.log" 2>&1
  [ -s "$S/study_v3_2026-12-15/data/adj.parquet" ] || (cd "$S/study_v3_2026-12-15/scripts" && python3 -u download_prices_v3.py) > "$LOGS/muse1_precios_v3.log" 2>&1
  for e in fund panel controles; do
    (cd "$S/study_v3_2026-12-15/scripts" && python3 -u v3.py "$e") > "$LOGS/muse1_v3_$e.log" 2>&1
  done
  for e in precios fund panel admision; do
    (cd "$S/study_v4_2026-12-15/scripts" && python3 -u factores_v4.py "$e") > "$LOGS/muse1_v4_$e.log" 2>&1
  done
  for e in prior controles; do
    (cd "$S/study_v4_2026-12-15/scripts" && python3 -u cartera_v4.py "$e") > "$LOGS/muse1_v4_$e.log" 2>&1
  done
  (cd "$S/study_v4_2026-12-15/scripts" && python3 -u backtest_v4.py) > "$LOGS/muse1_v4_backtest.log" 2>&1
  (cd "$R/parte1" && python3 -u descarga.py) > "$LOGS/muse1_parte1.log" 2>&1 || log "AVISO: parte 1 (ETF) falló; no la usa el piloto"
}

piloto_edgar() {  # SEC EDGAR: companyfacts y submissions del piloto 2017-2021 (unos 3 GB)
  identidad_sec
  cd "$P"
  for s in p2_edgar_download p2b_names p2c_recover_ciks p2d_submissions p3_fundamentals; do
    log "piloto $s"; python3 -u "src/$s.py" > "$LOGS/$s.log" 2>&1
  done
}

piloto_2026() {  # precios 2016-2026 de Hugging Face con la versión fijada y EDGAR de los CIK nuevos
  identidad_sec
  cd "$P"
  HF_REV="$HF_REV_P17" FJA_REV="$FJA_COMMIT" python3 -u src/p17_data_2026.py > "$LOGS/p17.log" 2>&1
  HF_REV="$HF_REV_P21" python3 -u src/p21_darwinex_universe.py > "$LOGS/p21.log" 2>&1
}

wiki() {  # WIKI Prices (Nasdaq Data Link): la clave la pone el proxy (secreto de red de data.nasdaq.com)
  local W="$P/data/raw/wiki"
  [ -s "$W/wiki_prices.zip" ] || bash "$P/src/p29_wiki_descarga.sh"
  rm -f "$W/export_meta.csv"                           # contiene un enlace firmado temporal
  [ -s "$W/wiki_2009.parquet" ] || python3 - "$W" <<'EOF'
import sys, zipfile, pandas as pd
W = sys.argv[1]
z = zipfile.ZipFile(f"{W}/wiki_prices.zip"); n = [x for x in z.namelist() if x.endswith(".csv")][0]
w = pd.read_csv(z.open(n), usecols=["ticker", "date", "close", "volume", "ex-dividend", "split_ratio", "adj_close"], parse_dates=["date"])
w[["ticker", "date", "close", "adj_close"]].to_parquet(f"{W}/wiki_prices.parquet", index=False)
w[w.date >= "2009-01-01"].to_parquet(f"{W}/wiki_2009.parquet", index=False)
print(w.shape, w.ticker.nunique(), w.date.min(), w.date.max())
EOF
}

sec_2012() {  # SEC Financial Statement Data Sets 2011q4-2018q1 y companyfacts de los CIK de 2012-2017 (p30)
  identidad_sec
  bash "$P/src/p30_lanza_sec.sh" fsds > "$LOGS/p30_fsds.log" 2>&1
  bash "$P/src/p30_lanza_sec.sh" facts > "$LOGS/p30_facts.log" 2>&1
}

jkp_osap_piloto() {  # carteras por tamaño de JKP (mega y large) y carteras alternativas de OSAP (p31)
  local D="$P/data/raw"
  local V0=https://raw.githubusercontent.com/bkelly-lab/jkp-data/main/src/jkp/data/resources/themes/superseded_themes/v0
  bajar "$V0/cluster_labels.csv" "$D/jkp/v0_cluster_labels.csv"
  bajar "$V0/factor_directions.csv" "$D/jkp/v0_factor_directions.csv"
  python3 - "$D/jkp" <<'EOF'
import sys, time, requests, pandas as pd
from pathlib import Path
D = Path(sys.argv[1]); D.mkdir(parents=True, exist_ok=True)
fac = pd.read_csv(D / "v0_factor_directions.csv").characteristic
for f in fac:
    for s in ("mega", "large"):
        out = D / f"usa_{f}_{s}.parquet"
        if out.exists():
            continue
        r = requests.get(f"https://data.jkpfactors.com/public/factor/%5Busa%5D_%5B{f}%5D_%5B{s}%5D.parquet", timeout=120)
        if r.ok:
            out.write_bytes(r.content)
        time.sleep(.2)
print("ficheros JKP por tamaño:", len(list(D.glob("usa_*_*.parquet"))))
EOF
  local H="https://huggingface.co/datasets/OpenSourceAP/CrossSection/resolve/$OSAP_REL"
  bajar "$H/Portfolios/Full%20Sets%20Alt/PredictorAltPorts_LiqScreen_ME_gt_NYSE20pct.parquet" "$D/osap/PredictorAltPorts_LiqScreen_ME_gt_NYSE20pct.parquet"
  bajar "$H/Portfolios/Full%20Sets%20Alt/PredictorAltPorts_DecilesVW.parquet" "$D/osap/PredictorAltPorts_DecilesVW.parquet"
  bajar "$H/SignalDoc.csv" "$D/osap/SignalDoc.csv"
}

spy() {  # SPY diario de Yahoo para p26
  [ -s "$P/data/raw/p26/spy_yahoo.parquet" ] || python3 - "$P/data/raw/p26" <<'EOF'
import sys, yfinance as yf
from pathlib import Path
d = Path(sys.argv[1]); d.mkdir(parents=True, exist_ok=True)
x = yf.download("SPY", start="2010-01-01", end="2026-12-18", auto_adjust=False, progress=False)
x.columns = [c[0] for c in x.columns]; x.to_parquet(d / "spy_yahoo.parquet"); print(x.shape)
EOF
}

yahoo_p36() {  # precios diarios de Yahoo con dividendos y splits, 2009-2026, para el holdout de p36 (~600 tickers, ~10 min)
  [ -s "$P/data/processed/ext2026/membership_monthly.parquet" ] || { log "yahoo_p36 necesita antes la etapa piloto_2026"; return 1; }
  (cd "$P" && python3 src/p36_holdout.py descarga)
}

comprueba() {  # comprobación rápida: existen los ficheros clave
  local ok=1
  for f in "$BASE/mlft/data/equities/market/sp500/daily_bars.parquet" "$P/data/raw/sp500_components.csv" \
           "$P/data/raw/wiki/wiki_2009.parquet" "$P/data/raw/edgar/company_tickers.json" \
           "$P/data/processed/shares_pit.parquet" "$R/parte2/replica/study_v4_2026-12-15/data/prior.json" \
           "$R/parte2/replica/study_v4_2026-12-15/output/admision.csv" "$R/parte2/replica/study_2026-12-14/data/ticker_cik.json" \
           "$P/data/raw/osap/PredictorAltPorts_DecilesVW.parquet" "$T/data/raw/cpz/npz/datasets/char/Char_train.npz"; do
    if [ -s "$f" ]; then echo "ok    $f"; else echo "FALTA $f"; ok=0; fi
  done
  echo "companyfacts: $(ls "$P/data/raw/edgar/companyfacts" 2>/dev/null | wc -l) | JKP por tamaño: $(ls "$P/data/raw/jkp" 2>/dev/null | grep -c '_mega\|_large')"
  [ $ok = 1 ] && log "datos clave presentes" || log "faltan datos: revisa $LOGS"
}

TODAS=(enlaces entorno fases0_5 algoseek composicion_sp500 instantaneas muse1 piloto_edgar piloto_2026 wiki sec_2012 jkp_osap_piloto spy yahoo_p36 comprueba)
ETAPAS=("$@"); [ ${#ETAPAS[@]} -eq 0 ] && ETAPAS=("${TODAS[@]}")
for e in "${ETAPAS[@]}"; do
  declare -F "$e" > /dev/null || { echo "etapa desconocida: $e (válidas: ${TODAS[*]})"; exit 1; }
  log "== $e"; "$e"
done
log "fin. Para regenerar los datos procesados y comprobar resultados, ver reproducir/README.md (sección 'Datos procesados')."
