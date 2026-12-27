import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from p77_momentum_residual import *
d = pd.read_csv(RES / "p77_series_PRINCIPAL.csv", index_col=0); d.index = pd.PeriodIndex(d.index, freq="M")
T, G, A, N = "#191919", "#666666", "#257de0", "#f47230"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": T, "axes.labelcolor": G, "xtick.color": G, "ytick.color": G})
fig, (a, b) = plt.subplots(2, 1, figsize=(10, 9.4), gridspec_kw={"height_ratios": [1.25, 1], "hspace": .5}, facecolor="white")
r = lambda s: s.rolling(60).mean() / s.rolling(60).std() * 12 ** .5
x = d.index.to_timestamp()
a.plot(x, r(d.RES), color=A, lw=2, label="Momentum residual"); a.plot(x, r(d.TOT), color=N, lw=2, label="Momentum normal")
a.axhline(0, color="#999999", lw=1); a.axvline(pd.Timestamp("2010-01-01"), color=G, lw=1, ls=(0, (3, 3)))
a.set_ylim(-1.1, 2.45); a.text(pd.Timestamp("2010-06-01"), 2.2, "Fin de los datos\ndel artículo (2009)", color=G, fontsize=10, va="center")
a.set_title("El Sharpe del momentum residual cayó desde 2000 y no ha vuelto a su nivel", loc="left", fontsize=14, fontweight="bold", pad=40)
a.text(0, 1.045, "Sharpe de los 5 años anteriores, sin costes", transform=a.transAxes, color=G)
a.legend(frameon=False, loc="upper left", bbox_to_anchor=(.56, 1.13), ncol=2, handlelength=1.4, columnspacing=1.2)
n = ["1970-79", "1980-89", "1990-99", "2000-09", "2010-16", "2017-\njun 2020", "jul 2020-\nnov 2026"]
B = [sh(d[p:q].RES) for p, q in TR]; C = [sh(d[p:q].RES_neto) for p, q in TR]; k = np.arange(7)
for i, (v, c, e) in enumerate(((B, A, "Sin costes"), (C, "#84b9f3", "Con costes"))):
    z = b.bar(k + (i - .5) * .36, v, .33, color=c, label=e)
    for j, w in enumerate(v): b.text(j + (i - .5) * .36, w + (.04 if w >= 0 else -.04), f"{w:.2f}".replace(".", ",").replace("-", "−"), ha="center", va="bottom" if w >= 0 else "top", fontsize=9.5, color=T)
b.axhline(0, color="#999999", lw=1); b.set_xticks(k, n); b.set_ylim(-.6, 1.55)
b.set_title("Momentum residual por periodo", loc="left", fontsize=13, fontweight="bold", pad=26); b.text(0, 1.045, "Sharpe con y sin costes de operar", transform=b.transAxes, color=G)
b.legend(frameon=False, loc="upper left", bbox_to_anchor=(.68, 1.16), ncol=2, handlelength=1, columnspacing=1.2)
for z in (a, b):
    z.spines[["top", "right", "left"]].set_visible(False); z.spines["bottom"].set_color("#cccccc"); z.grid(axis="y", color="#ececec", lw=.8); z.set_axisbelow(True); z.tick_params(length=0)
    z.yaxis.set_major_formatter(lambda v, _: f"{v:.1f}".replace(".", ",").replace("-", "−"))
fig.text(.125, .015, "Hasta 2016: 800 más negociadas. 2017 a junio de 2020: S&P 500. Desde julio de 2020: lista de Darwinex, solo empresas que siguen cotizando.\nCosto de alquilar acciones para los cortos: no incluido.".replace("Costo", "Coste"), color=G, fontsize=9)
fig.savefig(RES / "p77_momentum_residual.png", dpi=200, bbox_inches="tight", facecolor="white")
