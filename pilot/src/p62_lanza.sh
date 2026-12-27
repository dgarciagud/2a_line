#!/bin/bash
# Lee la identidad SEC del .env del piloto sin mostrarla y lanza p62_13f.py.
set -e
cd "$(dirname "$0")/.."
export SEC_UA="$(grep '^EDGAR_IDENTITY=' .env | cut -d= -f2- | tr -d "\"'")"
[ -n "$SEC_UA" ] || { echo "sin identidad"; exit 1; }
exec python3 -u src/p62_13f.py "$@"
