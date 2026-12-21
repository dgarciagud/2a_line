#!/bin/bash
# Lee el contacto del .env del piloto sin mostrarlo y lanza download_edgar.py de la réplica.
set -e
export SEC_CONTACT_EMAIL=$(grep '^EDGAR_IDENTITY=' /home/user/tfm_2a/pilot/.env | cut -d= -f2- | tr -d '"'"'" | tr ' ' '\n' | grep '@' | head -1)
[ -n "$SEC_CONTACT_EMAIL" ] || { echo "sin contacto"; exit 1; }
cd /home/user/replica_muse1/parte2/replica/study_2026-12-14/scripts
exec python3 -u download_edgar.py
