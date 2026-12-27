"""p74a: IndMom por empresa (OSAP, octubre de 2026, CC BY 4.0): media por SIC de 2 dígitos; dos empresas con el mismo valor un mes son de la misma industria."""
from pathlib import Path
import pyarrow as pa, pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
R = Path(__file__).resolve().parents[1]; f = "datasets/OpenSourceAP/CrossSection@Data-Release-2026.10/Firm Level Characteristics/signed_predictors_dl_wide.parquet"
with HfFileSystem(token=False).open(f, block_size=8 << 20) as h:
    q = pq.ParquetFile(h); d = pa.concat_tables([q.read_row_group(i, columns=["permno", "yyyymm", "IndMom"]) for i in range(q.metadata.num_row_groups)]).to_pandas()
d = d[d.yyyymm.between(196501, 201612)].dropna(); d.to_parquet(R / "data/raw/osap_firma/indmom.parquet"); print(len(d), d.dtypes.to_dict())
