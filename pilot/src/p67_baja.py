"""p67a: descarga de OSAP (octubre de 2026, CC BY 4.0) el volumen en dólares por empresa."""
from pathlib import Path
import pyarrow as pa, pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
R = Path(__file__).resolve().parents[1]
f = "datasets/OpenSourceAP/CrossSection@Data-Release-2026.10/Firm Level Characteristics/signed_predictors_dl_wide.parquet"
with HfFileSystem(token=False).open(f, block_size=8 << 20) as h:
    q = pq.ParquetFile(h)
    print([x for x in q.schema.names if any(k in x.lower() for k in ("vol", "size", "illiq", "price", "turn"))])
    c = [x for x in ("DolVol", "ShareVol", "VolMkt", "Illiquidity") if x in q.schema.names]
    d = pa.concat_tables([q.read_row_group(i, columns=["permno", "yyyymm"] + c) for i in range(q.metadata.num_row_groups)]).to_pandas()
d = d[d.yyyymm.between(196501, 201612)].dropna(subset=["DolVol"])
d.to_parquet(R / "data/raw/osap_firma/volumen.parquet")
print(len(d), d.describe().round(3).to_string(), d.groupby("yyyymm").size().reindex([197006, 198206, 198306, 198701, 199501, 200501]))
