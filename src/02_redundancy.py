"""Fase 2: redundancia (clusters, compuestos) y clustered MDA con IC.

Entrada: características que pasan el cribado (F1), en el descubrimiento.
2.1  Correlación transversal media de Spearman (solo descubrimiento);
     agrupación de partida por los 13 temas JKP y contraste con un dendrograma
     (enlace medio, distancia 1-|rho|). Compuesto por cluster = media de las
     características con signo alineado a la hipótesis, re-estandarizada en rango.
2.2  Clustered MDA: ridge sobre los compuestos (+3 compuestos sombra) con
     walk-forward anual, ventana 10 años, purga 1 mes, pesos 1/N(t).
     En cada mes de prueba: IC base; se permuta cada compuesto entre acciones
     dentro de la fecha (20 repeticiones) -> importancia = IC base - IC permutado.
     Criterio: media > 0 con t NW >= 2, positiva en la mayoría de décadas y por
     encima del percentil 95 de las sombras.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster import hierarchy as sch
from scipy.spatial.distance import squareform
from sklearn.metrics import adjusted_rand_score

from common import (CHARS, FIG, PROC, SEED, TAB, load_panel, nw_tstat, rank_std)
from hypotheses import HYP

N_SHADOW = 3
N_REP = 20
TRAIN_YEARS = 10
FIRST_TEST, LAST_TEST = 1977, 2003


# ---------------------------------------------------------------------------
def mean_cs_corr(p, cols):
    acc = np.zeros((len(cols), len(cols)))
    n = 0
    for _, g in p.groupby("rdate"):
        acc += np.corrcoef(g[cols].values.T)  # ya son rangos -> Spearman
        n += 1
    return pd.DataFrame(acc / n, index=cols, columns=cols)


def orient(c, ic_sign):
    s = HYP.loc[c, "signo_esperado"]
    return s if s != 0 else ic_sign[c]


def build_composites(p, clusters: dict, signs: dict) -> pd.DataFrame:
    """Compuesto = media de las características alineadas, en rango estandarizado por fecha."""
    out = pd.DataFrame({"rdate": p.rdate.values, "date": p.date.values})
    for k, members in clusters.items():
        raw = sum(signs[c] * p[c].values for c in members) / len(members)
        out[k] = raw
    for k in clusters:
        out[k] = out.groupby("rdate")[k].transform(rank_std).astype("float32")
    return out


def ic_month(pred, y, idx_slices):
    """IC (Spearman) por mes. pred, y: arrays; idx_slices: lista de slices por mes."""
    res = np.empty(len(idx_slices))
    for i, sl in enumerate(idx_slices):
        pr = pred[sl].argsort().argsort().astype(float)
        yy = y[sl]
        pr -= pr.mean()
        res[i] = pr @ (yy - yy.mean()) / np.sqrt((pr @ pr) * ((yy - yy.mean()) @ (yy - yy.mean())))
    return res


def weighted_ridge(X, y, w, alpha=1.0):
    Xc = np.column_stack([np.ones(len(X)), X])
    W = w / w.sum() * len(w)
    A = Xc.T @ (Xc * W[:, None])
    A[1:, 1:] += alpha * np.eye(X.shape[1])
    return np.linalg.solve(A, Xc.T @ (W * y))


def clustered_mda(C: pd.DataFrame, feats: list, rng) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Walk-forward ridge + MDA por permutación dentro de fecha."""
    C = C.sort_values(["rdate"]).reset_index(drop=True)
    years = C.rdate.dt.year.values
    imp_rows, ic_base_all = [], {}
    for Y in range(FIRST_TEST, LAST_TEST + 1):
        tr = (years >= Y - TRAIN_YEARS) & (years <= Y - 1)
        # purga de 1 mes: se elimina el último mes del entrenamiento
        last = C.rdate[tr].max()
        tr &= (C.rdate != last).values
        te = years == Y
        beta = weighted_ridge(C.loc[tr, feats].values, C.loc[tr, "y_rank"].values, C.loc[tr, "w_t"].values)
        Xte = C.loc[te, feats].values.astype(float)
        yte = C.loc[te, "y_rank"].values
        dte = C.loc[te, "rdate"].values
        pred = beta[0] + Xte @ beta[1:]
        bounds = np.flatnonzero(np.r_[True, dte[1:] != dte[:-1], True])
        slices = [slice(a, b) for a, b in zip(bounds[:-1], bounds[1:])]
        months = dte[bounds[:-1]]
        base = ic_month(pred, yte, slices)
        for m, b in zip(months, base):
            ic_base_all[m] = b
        for j, f in enumerate(feats):
            drops = np.zeros((N_REP, len(slices)))
            for r in range(N_REP):
                xp = Xte[:, j].copy()
                for sl in slices:
                    xp[sl] = rng.permutation(xp[sl])
                pp = pred + beta[1 + j] * (xp - Xte[:, j])
                drops[r] = base - ic_month(pp, yte, slices)
            for i, m in enumerate(months):
                imp_rows.append({"rdate": m, "feature": f, "imp_mean": drops[:, i].mean(),
                                 **{f"rep{r}": drops[r, i] for r in range(N_REP)}})
        print(Y, "IC base medio %.4f" % base.mean(), "coef:", np.round(beta[1:], 3))
    imp = pd.DataFrame(imp_rows)
    return imp, pd.Series(ic_base_all).sort_index()


def main():
    rng = np.random.default_rng(SEED)
    scr = pd.read_csv(TAB / "f1_cribado_46.csv", index_col=0)
    keep = [c for c in CHARS if scr.loc[c, "PASA_CRIBADO"]]
    ic_sign = np.sign(scr["IC_medio"]).astype(int).to_dict()
    signs = {c: int(orient(c, ic_sign)) for c in CHARS}
    print(len(keep), "características de entrada:", keep)

    p = load_panel("disc", cols=CHARS + ["permno", "ret", "y_rank", "w_t"])

    # ---------------- 2.1 Correlación y clusters -----------------
    corr = mean_cs_corr(p, keep)
    # Correlación con signo alineado (para leer redundancia en la dirección de la hipótesis)
    S = np.array([signs[c] for c in keep])
    corr_al = corr * np.outer(S, S)
    corr_al.to_csv(TAB / "f2_corr_media_alineada.csv", float_format="%.3f")

    # Distancia con la correlación ALINEADA: dos señales que, orientadas según la
    # hipótesis, se mueven en sentido contrario (p. ej. value vs. rentabilidad)
    # quedan lejos y no se promedian en un mismo compuesto (se anularían).
    dist = (1 - corr_al.values) / 2
    np.fill_diagonal(dist, 0)
    Z = sch.linkage(squareform(dist, checks=False), method="average")
    # Corte: nº de clusters entre 8 y 12 que maximiza la coherencia con JKP (ARI)
    themes = HYP.loc[keep, "tema_jkp"].values
    best = None
    for k in range(8, 13):
        lab = sch.fcluster(Z, k, criterion="maxclust")
        ari = adjusted_rand_score(themes, lab)
        print(f"k={k} ARI vs JKP={ari:.3f}")
        if best is None or ari > best[1]:
            best = (k, ari, lab)
    k, ari, lab = best
    dend_cl = pd.Series(lab, index=keep, name="cluster_dendrograma")

    fig, ax = plt.subplots(figsize=(14, 6))
    sch.dendrogram(Z, labels=[f"{c} ({HYP.loc[c,'tema_jkp']})" for c in keep], ax=ax,
                   leaf_rotation=90, color_threshold=Z[-k + 1, 2] if k > 1 else None)
    ax.set_ylabel("(1 − ρ alineado)/2 (enlace medio)")
    ax.set_title(f"Fase 2 · Dendrograma de las {len(keep)} características que pasan el cribado (1967–2003); corte k={k}, ARI vs temas JKP={ari:.2f}")
    fig.tight_layout(); fig.savefig(FIG / "f2_dendrograma.png", dpi=120)

    fig, ax = plt.subplots(figsize=(13, 11))
    order = sch.leaves_list(Z)
    cc = corr_al.iloc[order, order]
    im = ax.imshow(cc.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cc))); ax.set_xticklabels(cc.columns, rotation=90, fontsize=8)
    ax.set_yticks(range(len(cc))); ax.set_yticklabels(cc.index, fontsize=8)
    fig.colorbar(im, shrink=0.7, label="ρ medio transversal (signo alineado con la hipótesis)")
    ax.set_title("Fase 2 · Correlación transversal media (1967–2003), ordenada por el dendrograma")
    fig.tight_layout(); fig.savefig(FIG / "f2_correlaciones.png", dpi=120)

    # Clusters finales: los del dendrograma; nombre = tema JKP mayoritario
    clusters = {}
    for cl, g in dend_cl.groupby(dend_cl):
        members = list(g.index)
        th = HYP.loc[members, "tema_jkp"].value_counts()
        top = max(members, key=lambda c: abs(scr.loc[c, "t_NW_IC"]))
        name = f"{th.index[0]}[{top}]"
        clusters[name] = members
    print(json.dumps(clusters, indent=1))
    json.dump({"clusters": clusters, "signs": {c: signs[c] for c in keep}},
              open(PROC / "clusters.json", "w"), indent=1)

    cross = pd.crosstab(HYP.loc[keep, "tema_jkp"], dend_cl)
    cross.to_csv(TAB / "f2_temas_jkp_vs_dendrograma.csv")

    # Compuestos sobre TODO el panel (las reglas se fijan con el descubrimiento;
    # el compuesto de cada fecha usa solo datos de esa fecha -> sin look-ahead)
    pall = load_panel(None, cols=CHARS + ["permno", "ret", "y_rank", "w_t", "ret_dm"])
    comp = build_composites(pall, clusters, signs)
    for c in ["permno", "ret", "y_rank", "w_t", "ret_dm"]:
        comp[c] = pall[c].values
    for s in range(N_SHADOW):  # sombras: un compuesto real permutado dentro de cada fecha
        src = list(clusters)[s % len(clusters)]
        comp[f"shadow{s+1}"] = comp.groupby("rdate")[src].transform(lambda x: rng.permutation(x.values))
    comp.to_parquet(PROC / "composites.parquet", index=False)

    # IC del compuesto vs mejor miembro (descubrimiento)
    cd = comp[(comp.rdate >= "1967-01-01") & (comp.rdate <= "2003-12-31")]
    rows = []
    for k_, members in clusters.items():
        ic_c = cd.groupby("rdate")[[k_, "y_rank"]].apply(lambda g: np.corrcoef(g[k_], g.y_rank)[0, 1])
        m, t, _ = nw_tstat(ic_c)
        mem_ic = {c: scr.loc[c, "IC_medio"] * signs[c] for c in members}
        best_c = max(mem_ic, key=mem_ic.get)
        rows.append({"cluster": k_, "miembros": ", ".join(members), "n": len(members),
                     "temas_jkp": ", ".join(sorted(set(HYP.loc[members, "tema_jkp"]))),
                     "IC_compuesto": m, "t_NW_compuesto": t, "mejor_miembro": best_c,
                     "IC_mejor_miembro(alineado)": mem_ic[best_c],
                     "compuesto>=mejor": m >= mem_ic[best_c] - 1e-4,
                     "ratio_IC": m / mem_ic[best_c]})
    T21 = pd.DataFrame(rows).set_index("cluster")

    # ---------------- 2.2 Clustered MDA -----------------
    feats = list(clusters) + [f"shadow{s+1}" for s in range(N_SHADOW)]
    imp, ic_base = clustered_mda(cd, feats, rng)
    imp.to_parquet(TAB / "f2_mda_importancias_mensuales.parquet")
    ic_base.to_csv(TAB / "f2_mda_ic_base.csv")
    mb, tb, _ = nw_tstat(ic_base)
    print(f"IC base ridge sobre compuestos: {mb:.4f} (t={tb:.2f})")

    rep_cols = [f"rep{r}" for r in range(N_REP)]
    sh = imp[imp.feature.str.startswith("shadow")]
    shadow_null = sh.groupby("feature")[rep_cols].mean().values.ravel()  # 3 x 20 medias
    p95 = np.percentile(shadow_null, 95)
    dec = [("1977", "1986"), ("1987", "1996"), ("1997", "2003")]
    rows = []
    for f in feats:
        s = imp[imp.feature == f].set_index("rdate")["imp_mean"]
        m, t, _ = nw_tstat(s)
        d = [s.loc[a:b].mean() for a, b in dec]
        rows.append({"cluster": f, "importancia_media": m, "t_NW": t,
                     **{f"imp_{a}-{b}": x for (a, b), x in zip(dec, d)},
                     "decadas_positivas_de_3": int(sum(x > 0 for x in d)),
                     "p95_sombras": p95, "> p95 sombras": m > p95})
    T22 = pd.DataFrame(rows).set_index("cluster")
    T22["SOBREVIVE"] = (T22.importancia_media > 0) & (T22.t_NW >= 2) & \
        (T22.decadas_positivas_de_3 >= 2) & T22["> p95 sombras"]
    T22.loc[T22.index.str.startswith("shadow"), "SOBREVIVE"] = False
    T = T21.join(T22, how="outer")
    T.to_csv(TAB / "f2_clusters_mda.csv", float_format="%.5f")
    surv = [c for c in clusters if T22.loc[c, "SOBREVIVE"]]
    json.dump({"clusters": clusters, "signs": {c: signs[c] for c in keep}, "survivors": surv,
               "k": int(k), "ARI_vs_JKP": float(ari)}, open(PROC / "clusters.json", "w"), indent=1)

    fig, ax = plt.subplots(figsize=(9, 5))
    tt = T22.sort_values("importancia_media")
    se = tt.importancia_media / tt.t_NW
    ax.barh(tt.index, tt.importancia_media, xerr=1.96 * se,
            color=np.where(tt.index.str.startswith("shadow"), "#aaaaaa",
                           np.where(tt.SOBREVIVE, "#1f4e79", "#e0a040")))
    ax.axvline(p95, color="r", ls="--", lw=1, label="p95 sombras")
    ax.axvline(0, color="k", lw=0.5)
    ax.set_xlabel("Importancia MDA = IC base − IC con el compuesto permutado")
    ax.set_title("Fase 2 · Clustered MDA (ridge walk-forward, 1977–2003)")
    ax.legend(); fig.tight_layout(); fig.savefig(FIG / "f2_mda.png", dpi=120)

    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(T[["n", "IC_compuesto", "IC_mejor_miembro(alineado)", "importancia_media", "t_NW",
                 "decadas_positivas_de_3", "SOBREVIVE"]].round(4))
    print("Supervivientes:", surv)


if __name__ == "__main__":
    main()
