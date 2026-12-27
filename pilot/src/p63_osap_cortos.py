"""p63: mira si OSAP publica ShortInterest por empresa y lo descarga (1973-2025)."""
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
from p63_finra import R
f = "datasets/OpenSourceAP/CrossSection@Data-Release-2026.10/Firm Level Characteristics/signed_predictors_dl_wide.parquet"
with HfFileSystem(token=False).open(f, block_size=8 << 20) as h:
    q = pq.ParquetFile(h)
    c = [x for x in q.schema.names if "hort" in x]
    print(c)
    c = [x for x in c if x in ("ShortInterest", "IO_ShortInterest", "Recomm_ShortInterest")]
    d = pa.concat_tables([q.read_row_group(i, columns=["permno", "yyyymm"] + c) for i in range(q.metadata.num_row_groups)]).to_pandas()
d = d.dropna(subset=c, how="all")
d.to_parquet(R / "data/raw/osap_firma/cortos.parquet")
for k in c:
    z = d.dropna(subset=[k])
    n = z.groupby("yyyymm").size()
    print(k, len(z), n.index.min(), n.index.max(), {y: int(n.get(y, 0)) for y in (197506, 199006, 200306, 200406, 201206, 201806, 202106, 202511)}, z[k].describe().round(4).to_dict())
