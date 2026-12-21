#!/bin/bash
# Lee la identidad SEC del .env del piloto sin mostrarla y lanza p30_sec.py (fsds | facts).
set -e
cd "$(dirname "$0")/.."
export SEC_UA="$(grep '^EDGAR_IDENTITY=' .env | cut -d= -f2- | tr -d "\"'")"
[ -n "$SEC_UA" ] || { echo "sin identidad"; exit 1; }
exec python3 -u src/p30_sec.py "$1"
