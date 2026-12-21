#!/usr/bin/env bash
# p29 · Descarga de WIKI/PRICES (Nasdaq Data Link). La clave NO está aquí: el proxy del entorno la añade
# en la cabecera X-Api-Token a las peticiones a data.nasdaq.com (secreto de red guardado en el entorno).
# El valor de la cabecera de abajo es un marcador que el proxy sustituye.
set -euo pipefail
OUT="$(cd "$(dirname "$0")/.." && pwd)/data/raw/wiki"
mkdir -p "$OUT"
URL="https://data.nasdaq.com/api/v3/datatables/WIKI/PRICES.csv?qopts.export=true"
for i in $(seq 1 60); do
  curl -sS --fail -H "X-Api-Token: marcador-sustituido-por-el-proxy" "$URL" -o "$OUT/export_meta.csv"
  STATUS=$(python3 -I -c "import csv,sys; r=list(csv.DictReader(open(sys.argv[1]))); print(r[0].get('file.status',''))" "$OUT/export_meta.csv")
  echo "estado: $STATUS"
  [ "$STATUS" != "generating" ] && [ "$STATUS" != "creating" ] && break
  sleep 10
done
LINK=$(python3 -I -c "import csv,sys; r=list(csv.DictReader(open(sys.argv[1]))); print(r[0]['file.link'])" "$OUT/export_meta.csv")
curl -sS --fail -L "$LINK" -o "$OUT/wiki_prices.zip"
ls -la "$OUT"
