"""p73a: roaq y Cash por empresa (OSAP, octubre de 2026, CC BY 4.0). Con las cuatro ya descargadas son todas las señales publicadas (Predictor) de OSAP construidas con cuentas trimestrales."""
from pathlib import Path
import pyarrow as pa, pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
R = Path(__file__).resolve().parents[1]; f = "datasets/OpenSourceAP/CrossSection@Data-Release-2026.10/Firm Level Characteristics/signed_predictors_dl_wide.parquet"
with HfFileSystem(token=False).open(f, block_size=8 << 20) as h:
    q = pq.ParquetFile(h); print([x for x in q.schema.names if x in ("roaq", "Cash", "ChangeRoA")])
    d = pa.concat_tables([q.read_row_group(i, columns=["permno", "yyyymm", "roaq", "Cash"]) for i in range(q.metadata.num_row_groups)]).to_pandas()
d = d[d.yyyymm >= 196501].dropna(subset=["roaq", "Cash"], how="all"); d.to_parquet(R / "data/raw/osap_firma/trimestrales2.parquet"); print(len(d), d.describe().round(3).to_string())
