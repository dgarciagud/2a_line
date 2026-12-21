# Reproducir los datos en un contenedor nuevo

Los datos (unos 12 GB) no están en el repositorio: unos por tamaño y otros por licencia (WIKI, JKP no comercial, datos de Muse1). `descarga_todo.sh` los vuelve a bajar con las mismas versiones que se usaron en diciembre de 2026 y deja todo en las rutas que espera el código: `/home/user/tfm_2a`, `/home/user/mlft` y `/home/user/replica_muse1`.

## Antes de empezar (sesión nueva)

1. **Repositorios en la sesión:** `dgarciagud/2a_line` y, para la réplica, `dgarciagud/Muse1`. Este último se clona en el commit `11820ed` y no se modifica.
2. **Clave de Nasdaq Data Link:** tiene que estar guardada como secreto de red del entorno.
   - Host `data.nasdaq.com`, tipo Bearer, cabecera `X-Api-Token`, sin prefijo.
   - El proxy la añade a las peticiones; no se escribe en ningún fichero.
   - Si la sesión usa el mismo entorno que la original, ya está.
3. **Identidad para la SEC:** la crea la persona, sin pegarla en el chat. Este fichero no se versiona:
   ```bash
   printf 'EDGAR_IDENTITY="Nombre Apellido tu@email"\n' > /home/user/2a_line/pilot/.env && chmod 600 /home/user/2a_line/pilot/.env
   ```
4. **Red:** el entorno debe permitir estos hosts:
   - github.com y raw.githubusercontent.com;
   - huggingface.co;
   - www.sec.gov y data.sec.gov;
   - data.jkpfactors.com;
   - mba.tuck.dartmouth.edu y www.aqr.com;
   - drive.usercontent.google.com;
   - query1.finance.yahoo.com;
   - data.nasdaq.com.

## Ejecución

```bash
cd /home/user/2a_line
bash reproducir/descarga_todo.sh            # todas las etapas, en orden
bash reproducir/descarga_todo.sh wiki spy   # o solo algunas
```

Registros en `/home/user/repro_logs/`. Cada etapa se salta lo que ya existe, así que se puede relanzar.

| Etapa | Qué baja | Tamaño aprox. | Notas |
|---|---|---|---|
| `enlaces` | enlace `/home/user/tfm_2a` → clon del repositorio | — | el código usa rutas absolutas |
| `entorno` | paquetes de `requirements.txt` | — | versiones de dic. 2026 |
| `fases0_5` | CPZ (Google Drive), French, AQR, JKP temático, OSAP 2025.10, FRED | 3,8 GB | FRED rechaza descargas automáticas desde dic. 2026: el script avisa y hay que bajar BAA/AAA a mano |
| `algoseek` | `daily_bars.parquet` del repositorio de S. Jansen, commit `4a52be4` | 9 MB | idéntico al usado (comprobado) |
| `composicion_sp500` | composición histórica fja05680/sp500, commit `a2430f2` | 5 MB | idéntica (mismo SHA-256) |
| `instantaneas` | copia `instantaneas/` en su sitio | 1,3 MB | ver abajo |
| `muse1` | clona Muse1, aplica `muse1_replica/parte2/herramientas/muse1_rutas.patch` y regenera sus datos (EDGAR, Yahoo, OSAP) | 2,9 GB | etapas en el orden de los registros de `parte2/herramientas` |
| `piloto_edgar` | companyfacts y submissions de la SEC (p2, p2b, p2c, p2d, p3) | 3 GB | horas; máx. 10 peticiones/s |
| `piloto_2026` | precios de Hugging Face (p17, p21) en versiones fijas | 280 MB | `HF_REV` = `e58ade9…` (p17) y `36f97c3…` (p21) |
| `wiki` | WIKI Prices completo (zip) y parquet desde 2009 | 670 MB | borra el enlace firmado temporal |
| `sec_2012` | SEC Financial Statement Data Sets 2011q4-2018q1 y companyfacts de p30 | 100 MB | lista de CIK en `pilot/results/p30_ciks_a_descargar.txt` |
| `jkp_osap_piloto` | 306 carteras JKP por tamaño (mega/large), direcciones v0 y carteras alternativas de OSAP 2026.10 | 50 MB | |
| `spy` | SPY diario de Yahoo (p26) | <1 MB | |
| `yahoo_p36` | precios diarios de Yahoo con dividendos y splits, 2009-2026, de los miembros del S&P 500 desde 2019 (holdout de p36) | ~60 MB | después de `piloto_2026` |
| `comprueba` | lista los ficheros clave | — | |

## Instantáneas versionadas (`instantaneas/`)

- **`darwinex_spreads_2026-12-14.json`:** tabla pública de condiciones de Darwinex capturada ese día. La web solo da la lista vigente.
- **`sec_company_tickers_2026-12-07.json`:** `company_tickers.json` de la SEC (dominio público) de ese día. Cambia a diario y define el enlace ticker→CIK.

## Lo que no será idéntico

- **Yahoo** (réplica de Muse1, SPY, holdout de p36): revisa ajustes de dividendos y splits, y no tiene las empresas deslistadas. Puede haber diferencias pequeñas; p36 descargó sus datos el 2026-12-21.
- **EDGAR:** companyfacts incluye presentaciones posteriores a dic. 2026. El código filtra por fecha de presentación, así que la información histórica no cambia, salvo hechos que la SEC haya retirado o corregido.
- **French y AQR:** revisan series históricas.
- **JKP:** las carteras por tamaño se recalculan con cada versión de sus datos.

## Datos procesados y comprobación

Los scripts generan sus cachés en `data/processed`. El orden es:

1. **Fases 0-5:** los comandos de `README.md` (sección "Ejecución"), primero sin variante y después con `UNIVERSE=sp500`.
2. **Piloto:** los scripts de `pilot/src` en orden numérico (`p1` … `p33`).
   - `p30_sec.py` se lanza con `p30_lanza_sec.sh fsds|facts`.
   - `p33_rotacion.py` necesita la etapa (`senales`, luego `backtest`).

**Mínimo para seguir investigando sobre p32/p33:** etapas `enlaces entorno algoseek composicion_sp500 instantaneas muse1 piloto_edgar wiki sec_2012 jkp_osap_piloto`. Después:

```bash
cd /home/user/tfm_2a/pilot && python3 -W ignore src/p32_multitema.py && git diff --stat results/
```

p32 debería volver a dar un Sharpe neto L3 de 0,33 (todas las acciones). Diferencias grandes indican un problema en los datos.
