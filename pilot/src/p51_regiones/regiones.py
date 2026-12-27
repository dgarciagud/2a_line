"""Diagnóstico descriptivo: media a igual peso de los 13 temas JKP (vw_cap, bruto, largo 1 y corto 1) por región. Datos: data.jkpfactors.com (CC BY-NC 4.0)."""
import sys
import pandas as pd
sh = lambda x: round(float(x.mean() / x.std() * 12 ** .5), 2)  # noqa: E731
for r in ("usa", "developed", "world_ex_us", "emerging", "gbr", "deu", "fra", "jpn"):
    d = pd.read_parquet(f"{sys.argv[1]}/{r}_all_themes.parquet")
    d["date"] = pd.to_datetime(d.date)
    m = d.pivot_table(index="date", columns="name", values="ret").mean(axis=1)
    print(r, {k: sh(m[a:z]) for k, (a, z) in {"1990-2011": ("1990", "2011"), "2012-2025": ("2012", "2025"), "2012-2018": ("2012", "2018"), "2019-2025": ("2019", "2025")}.items()}, "rent. anual", round(m["2012":].mean() * 1200, 1))
