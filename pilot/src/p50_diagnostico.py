"""p50, diagnóstico posterior (descriptivo, no decide): capacidad de predicción (IC con el residuo de B1) de los modelos de p49 en CPZ y en el motor, mismos años."""
from p50_mezcla import *  # noqa: F403

entrena_cpz()
L0 = n.D["L"]
ks = [(x, a) for a in range(2011, 2006, -1) for x in ("M1", "M2")]
with ProcessPoolExecutor(4, mp_context=get_context("fork")) as ex:
    for t, b, g in ex.map(ajusta, ks):
        MOD[t] = b, lgb.Booster(model_str=g)
ju, F = n.D["usa"]["26"], []
rho = lambda a, b: float(pd.Series(a).corr(pd.Series(b), method="spearman"))  # noqa: E731
for q in L0:
    if q["fecha"].year >= 2007:
        i = q["inv"]
        F.append(("CPZ", q["mes"], *[rho(predice(x, q["fecha"].year, q["X"][:, ju])[i], q["y"]["B1"][i]) for x in ("M1", "M2")], rho(q["todo"][i], q["y"]["B1"][i])))
prepara(brs=("TODOS",))
for s in E["TODOS"]:
    for q in s:
        F.append(("MOTOR", q["mes"], *[rho(q["s"][x], q["y"]["B1"]) for x in ("M1", "M2", "todo")]))
F = pd.DataFrame(F, columns=["base", "mes", "M1", "M2", "p32"])
F.to_csv(RES / "p50_diagnostico.csv", index=False)
for b, a, z in (("CPZ", 2007, 2011), ("CPZ", 2012, 2016), ("MOTOR", 2012, 2016), ("MOTOR", 2017, 2021), ("MOTOR", 2022, 2026)):
    x = F[(F.base == b) & (F.mes.dt.year >= a) & (F.mes.dt.year <= z)]
    print(b, a, z, len(x), {c: (round(x[c].mean(), 4), "t", round(x[c].mean() / x[c].std() * len(x) ** .5, 1)) for c in ("M1", "M2", "p32")})
x = F.pivot(index="mes", columns="base", values="M1").dropna()
print("correlación mensual del IC de M1 entre bases", round(x.corr().iloc[0, 1], 2), "meses", len(x))
