import json
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from matplotlib.patches import Rectangle

PROJ = Path("/glade/work/ajalali/17 - MagneticMoment-CrossDB-ML-project")
MDIR = PROJ / "17th - MagneticMoment-CrossDB-ML-project"
FIG = MDIR / "figures"
FIG.mkdir(exist_ok=True, parents=True)

W_FULL = 5.9
plt.rcParams.update({
    "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
    "font.size": 8.5, "axes.labelsize": 8.5, "axes.titlesize": 8.5,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.7, "lines.linewidth": 1.2, "lines.markersize": 4,
    "xtick.major.width": 0.7, "ytick.major.width": 0.7,
    "figure.dpi": 150, "pdf.fonttype": 42, "savefig.dpi": 220,
})

BLUE = "#2166ac"; RED = "#b2182b"; GRAY = "#666666"; GRAY2 = "#aaaaaa"
ORANGE = "#e08214"; GREEN = "#1a9850"; GOLD = "#b7791f"


def ptitle(ax, label, text, width=44):
    wrapped = "\n".join(textwrap.wrap(text, width))
    lines = wrapped.split("\n")
    if label:
        lines[0] = r"$\mathbf{(" + label + r")}$ " + lines[0]
    ax.set_title("\n".join(lines), loc="left", fontsize=8.5)


def check_fonts(fig, minsize=8.0):
    fig.canvas.draw()
    sizes = [t.get_fontsize() for t in fig.findobj(matplotlib.text.Text)
             if t.get_text().strip() and t.get_visible()]
    assert min(sizes) >= minsize, min(sizes)


def save(fig, name):
    check_fonts(fig)
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {name}")


def load(name):
    with open(PROJ / "data" / name) as f:
        return json.load(f)


# ---------- SHAP / permutation-importance summary ----------
def fig_attribution():
    attr = load("attribution_results.json")
    top = attr["shap_top15"]
    names = [t[0] for t in top][::-1]
    vals = [t[1] for t in top][::-1]
    perm = {t[0]: t[1] for t in attr["permutation_top15"]}

    fig, axes = plt.subplots(1, 2, figsize=(W_FULL, 4.2), constrained_layout=True)
    ax = axes[0]
    ax.barh(names, vals, color=BLUE)
    ax.set_xlabel("Mean $|\\mathrm{SHAP}|$")
    ax.tick_params(axis="y", labelsize=8)
    ptitle(ax, "a", "Top-15 SHAP features, MP-trained GBM\nevaluated on JARVIS", 40)

    ax = axes[1]
    pnames = [t[0] for t in attr["permutation_top15"]][::-1]
    pvals = [t[1] for t in attr["permutation_top15"]][::-1]
    perrs = [t[2] for t in attr["permutation_top15"]][::-1]
    ax.barh(pnames, pvals, xerr=perrs, color=ORANGE, error_kw={"linewidth": 1.0, "capsize": 2})
    ax.set_xlabel("Permutation importance\n($\\Delta$MAE, 10 repeats)")
    ax.tick_params(axis="y", labelsize=8)
    ptitle(ax, "b", "Top-15 permutation-importance features", 40)

    save(fig, "fig9_attribution_summary")


# ---------- Sobol sensitivity: 3D cone plot with per-cone value labels ----------
def _cone(ax, x, y, height, radius=0.28, color=GOLD, alpha=0.9):
    theta = np.linspace(0, 2 * np.pi, 40)
    for z0, z1, r0, r1 in [(0, height, radius, 0.0)]:
        xs = x + np.outer(np.cos(theta), [r0, r1])
        ys = y + np.outer(np.sin(theta), [r0, r1])
        zs = np.outer(np.ones_like(theta), [z0, z1])
        ax.plot_surface(xs, ys, zs, color=color, alpha=alpha, linewidth=0, shade=True)
    circle_theta = np.linspace(0, 2 * np.pi, 40)
    ax.plot(x + radius * np.cos(circle_theta), y + radius * np.sin(circle_theta),
            np.zeros_like(circle_theta), color=color, linewidth=0.6, alpha=alpha)


def fig_sobol():
    s = load("sobol_sensitivity.json")
    feats = s["features"]
    s1 = s["S1"]; st = s["ST"]

    fig = plt.figure(figsize=(W_FULL * 1.9, 9.0))
    ax = fig.add_subplot(111, projection="3d")
    ax.computed_zorder = False

    n = len(feats)
    xs = [i * 3.8 for i in range(n)]
    Y_S1, Y_ST = 0.0, 2.6
    BASE_GAP = 0.22
    for i, xpos in zip(range(n), xs):
        _cone(ax, xpos, Y_S1, max(s1[i], 0.001), radius=0.30, color=BLUE, alpha=0.9)
        _cone(ax, xpos, Y_ST, max(st[i], 0.001), radius=0.30, color=RED, alpha=0.9)
    for i, xpos in zip(range(n), xs):
        s1_top = max(s1[i], 0.001)
        st_top = max(st[i], 0.001)
        s1_label_z = s1_top + BASE_GAP
        st_label_z = st_top + BASE_GAP
        ax.plot([xpos, xpos], [Y_S1, Y_S1], [s1_top, s1_label_z - 0.03],
                color=BLUE, linewidth=0.5, linestyle=":", zorder=99)
        ax.plot([xpos, xpos], [Y_ST, Y_ST], [st_top, st_label_z - 0.03],
                color=RED, linewidth=0.5, linestyle=":", zorder=99)
        ax.text(xpos, Y_S1, s1_label_z, f"{s1[i]:.3f}", ha="center", va="bottom",
                fontsize=8.5, color=BLUE, zorder=100,
                bbox=dict(boxstyle="round,pad=0.08", facecolor="white", edgecolor="none", alpha=0.85))
        ax.text(xpos, Y_ST, st_label_z, f"{st[i]:.3f}", ha="center", va="bottom",
                fontsize=8.5, color=RED, zorder=100,
                bbox=dict(boxstyle="round,pad=0.08", facecolor="white", edgecolor="none", alpha=0.85))

    ax.set_xticks(xs)
    ax.set_xticklabels(feats, rotation=60, ha="right", fontsize=8.0)
    ax.set_yticks([Y_S1, Y_ST])
    ax.set_yticklabels(["First-order\n$S_1$", "Total-order\n$S_T$"], fontsize=8.0)
    ax.set_ylim(Y_S1 - 1.3, Y_ST + 1.3)
    ax.set_zlabel("Sobol index", fontsize=8)
    ax.set_title("Sobol global sensitivity, top-10 SHAP-ranked Magpie features\n"
                  "(MP-trained primary GBM; cone height and label = index value)", fontsize=8.5, pad=22)
    ax.set_zlim(0, 0.65)
    ax.view_init(elev=20, azim=-68)
    save(fig, "fig10_sobol_sensitivity")


# ---------- Pareto frontier: accuracy vs. compute cost, all models ----------
MODEL_CATEGORY = {
    "GBM": "Tree/Ensemble", "RandomForest": "Tree/Ensemble", "ExtraTrees": "Tree/Ensemble",
    "AdaBoost": "Tree/Ensemble", "DecisionTree": "Tree/Ensemble",
    "XGBoost": "Boosting", "LightGBM": "Boosting", "CatBoost": "Boosting", "HistGBM": "Boosting",
    "GaussianProcess": "Kernel", "SVR": "Kernel", "kNN": "Kernel", "KernelRidge": "Kernel",
    "Ridge": "Linear", "Lasso": "Linear", "BayesianRidge": "Linear", "ElasticNet": "Linear",
    "PLS": "Linear", "Huber": "Linear", "SGD": "Linear", "PassiveAggressive": "Linear", "OMP": "Linear",
    "MLP": "Neural network", "MLP_Deep": "Neural network", "DeepEnsemble_MLP5": "Neural network",
    "ResidualMLP": "Neural network",
}
CATEGORY_COLORS = {
    "Linear": "#8da0cb", "Kernel": "#66c2a5", "Tree/Ensemble": "#fc8d62",
    "Boosting": "#e78ac3", "Neural network": "#a6d854",
}
CATEGORY_MARKERS = {
    "Linear": "o", "Kernel": "D", "Tree/Ensemble": "s",
    "Boosting": "^", "Neural network": "P",
}


def fig_pareto():
    panel_path = PROJ / "data" / "panel_full26_retrained.json"
    if not panel_path.exists():
        panel_path = PROJ / "data" / "panel_full23_retrained.json"
    if not panel_path.exists():
        panel_path = PROJ / "data" / "panel_full15_retrained.json"
    with open(panel_path) as f:
        panel = json.load(f)
    names = [k for k in panel if k != "NaiveBaseline_TrainMean"]
    n_models = len(names)
    costs = np.array([panel[k]["fit_time_seconds_total_4_fits"] for k in names])
    mae = np.array([panel[k]["mp_to_jarvis"]["mae"] for k in names])
    cats = [MODEL_CATEGORY.get(name, "Tree/Ensemble") for name in names]

    order = np.argsort(costs)
    cmin = np.inf
    frontier_x, frontier_y = [], []
    for i in order:
        if mae[i] < cmin:
            cmin = mae[i]
            frontier_x.append(costs[i]); frontier_y.append(mae[i])
    frontier_x = np.array(frontier_x); frontier_y = np.array(frontier_y)

    fig, ax = plt.subplots(figsize=(W_FULL, 4.6), constrained_layout=True)
    for cat in sorted(set(cats)):
        mask = np.array([c == cat for c in cats])
        ax.scatter(costs[mask], mae[mask], s=40, color=CATEGORY_COLORS[cat],
                   marker=CATEGORY_MARKERS[cat], edgecolor="black", linewidth=0.5,
                   zorder=3, label=cat)
    step_x = np.repeat(frontier_x, 2)[1:]
    step_y = np.repeat(frontier_y, 2)[:-1]
    ax.fill_between(np.concatenate([[costs.min() * 0.5], step_x, [costs.max() * 1.3]]),
                     np.concatenate([[frontier_y[0]], step_y, [frontier_y[-1]]]),
                     mae.max() * 1.15, step="pre", color=BLUE, alpha=0.10, zorder=1)
    ax.plot(frontier_x, frontier_y, "-", color=BLUE, linewidth=1.3, zorder=2,
            label="Non-dominated (Pareto) frontier")
    ax.set_xscale("log")
    ax.set_xlabel("Training cost (s, total over 4 fits)")
    ax.set_ylabel("MP$\\to$JARVIS zero-shot MAE ($\\mu_B$/atom)")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=3, fontsize=8.0)
    ptitle(ax, "", f"Accuracy-vs-training-cost Pareto frontier, all {n_models} models", 55)
    save(fig, "fig11_pareto_frontier")


# ---------- k-NN applicability domain ----------
def fig_ad():
    ad = load("knn_applicability_domain.json")
    dt = ad["decile_table"]
    deciles = [d["decile"] for d in dt]
    dist = [d["mean_knn_dist"] for d in dt]
    err = [d["mean_abs_err"] for d in dt]
    fcorr = [d["frac_correlated_electron"] * 100 for d in dt]

    fig, axes = plt.subplots(1, 2, figsize=(W_FULL, 3.2), constrained_layout=True)
    ax = axes[0]
    ax.plot(dist, err, "-o", color=BLUE)
    ax.set_xlabel("Mean $k$-NN distance to MP\ntraining set (standardized)")
    ax.set_ylabel("Mean $|$error$|$ ($\\mu_B$/atom)")
    ptitle(ax, "a", f"AD distance tracks error (Pearson $r$={ad['pearson_r_dist_vs_abserr']:.2f})", 40)

    ax = axes[1]
    ax.bar([str(d) for d in deciles], fcorr, color=ORANGE)
    ax.set_xlabel("$k$-NN-distance decile\n(0 = closest to MP training set)")
    ax.set_ylabel("Frac. correlated-electron (%)")
    ptitle(ax, "b", "Correlated-electron chemistry concentrates\nnear, not far from, the MP training set", 40)

    save(fig, "fig12_applicability_domain")


# ---------- Bias-variance decomposition ----------
def fig_bv():
    bv = load("bias_variance_decomposition.json")
    fig, ax = plt.subplots(figsize=(W_FULL, 3.0), constrained_layout=True)
    groups = ["Overall", "Correlated-electron", "Non-correlated"]
    bias = [bv["bias_sq"], bv["bias_sq_subgroup"]["correlated_electron"],
            bv["bias_sq_subgroup"]["non_correlated"]]
    var = [bv["variance"], bv["variance_subgroup"]["correlated_electron"],
           bv["variance_subgroup"]["non_correlated"]]
    x = np.arange(3); w = 0.35
    ax.bar(x - w / 2, bias, w, label="Bias$^2$", color=RED)
    ax.bar(x + w / 2, var, w, label="Variance", color=BLUE)
    ax.set_xticks(x); ax.set_xticklabels(groups)
    ax.set_ylabel("MP$\\to$JARVIS MSE contribution\n($\\mu_B^2$/atom$^2$)")
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.22), ncol=2)
    ptitle(ax, "", "Bias-variance decomposition, 20-member bootstrap ensemble", 55)
    save(fig, "fig13_bias_variance")


# ---------- Learning curve ----------
def fig_learning_curve():
    lc = load("learning_curve.json")
    frac = [d["frac"] * 100 for d in lc]
    fig, axes = plt.subplots(1, 2, figsize=(W_FULL, 3.2), constrained_layout=True)
    ax = axes[0]
    ax.plot(frac, [d["mp_internal_r2"] for d in lc], "-o", color=GRAY, label="MP-internal")
    ax.plot(frac, [d["mp_to_jarvis_r2"] for d in lc], "-s", color=BLUE, label="MP$\\to$JARVIS")
    ax.set_xscale("log")
    ax.set_xlabel("Training-set size (%, log scale)")
    ax.set_ylabel("$R^2$")
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.45), ncol=2)
    ptitle(ax, "a", "In-distribution accuracy saturates;\nzero-shot transfer does not improve with more data", 40)

    ax = axes[1]
    ax.plot(frac, [d["mp_internal_mae"] for d in lc], "-o", color=GRAY, label="MP-internal")
    ax.plot(frac, [d["mp_to_jarvis_mae"] for d in lc], "-s", color=BLUE, label="MP$\\to$JARVIS")
    ax.set_xscale("log")
    ax.set_xlabel("Training-set size (%, log scale)")
    ax.set_ylabel("MAE ($\\mu_B$/atom)")
    ptitle(ax, "b", "Same pattern in MAE", 40)
    save(fig, "fig14_learning_curve")


# ---------- PCA / t-SNE / UMAP representation ----------
def fig_representation():
    d = np.load(PROJ / "data" / "representation_embeddings.npz")
    is_mp = d["is_mp"].astype(bool)
    corr = d["correlated_electron"].astype(bool)
    fig, axes = plt.subplots(1, 3, figsize=(W_FULL, 2.3), constrained_layout=True)
    for ax, key, label, lab in [(axes[0], "pca", "PCA", "a"), (axes[1], "tsne", "t-SNE", "b"),
                                 (axes[2], "umap", "UMAP", "c")]:
        emb = d[key]
        for mask, color, mk, name in [
                (is_mp & ~corr, BLUE, "o", "MP, non-corr."),
                (is_mp & corr, BLUE, "^", "MP, corr.-e"),
                (~is_mp & ~corr, RED, "o", "JARVIS, non-corr."),
                (~is_mp & corr, RED, "^", "JARVIS, corr.-e")]:
            ax.scatter(emb[mask, 0], emb[mask, 1], s=3, alpha=0.35, color=color,
                       marker=mk, linewidths=0, rasterized=True)
        ax.set_xticks([]); ax.set_yticks([])
        ptitle(ax, lab, label, 20)
    handles = [plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=BLUE, markersize=5, label="MP"),
               plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=RED, markersize=5, label="JARVIS"),
               plt.Line2D([0], [0], marker="^", color="w", markerfacecolor="gray", markersize=5, label="Correlated-electron")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=False)
    save(fig, "fig15_representation")


# ---------- SI: full all-model parity grid, black datapoints ----------
def fig_parity_grid(csv_name, title, outname, model_cols=None):
    df = pd.read_csv(PROJ / "data" / csv_name)
    if model_cols is None:
        model_cols = [c for c in df.columns if c.startswith("pred_")]
    n = len(model_cols)
    ncols = 4
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(W_FULL, 1.95 * nrows), constrained_layout=True)
    axes = np.atleast_2d(axes)
    true = df["true"].to_numpy()
    true_lim = float(true.max()) + 0.1
    for idx, col in enumerate(model_cols):
        r, c = divmod(idx, ncols)
        ax = axes[r, c]
        pred = df[col].to_numpy()
        from sklearn.metrics import r2_score, mean_absolute_error
        r2 = r2_score(true, pred); mae = mean_absolute_error(true, pred)
        # Per-panel axis range: the true-value range padded a little, extended to
        # cover the 99.5th percentile of this model's own predictions, but never
        # pulled out to a single diverged model's extreme outlier predictions
        # (reported in R2/MAE above, not usable as a shared plotting scale).
        pred_p995 = float(np.percentile(pred, 99.5))
        panel_lim = max(true_lim, min(pred_p995, true_lim * 3) + 0.1)
        lims = [-0.1, panel_lim]
        ax.scatter(true, pred, s=1.5, alpha=0.12, color="black", rasterized=True)
        ax.plot(lims, lims, "--", color=GRAY, lw=0.8)
        ax.set_xlim(lims); ax.set_ylim(lims); ax.set_aspect("equal")
        name = col.replace("pred_", "")
        ax.set_title(f"{name}\n$R^2$={r2:.2f}, MAE={mae:.3f}", fontsize=8.0)
        ax.tick_params(labelsize=8.0)
    for idx in range(n, nrows * ncols):
        r, c = divmod(idx, ncols)
        axes[r, c].axis("off")
    fig.suptitle(title, fontsize=9)
    m = check_fonts(fig, minsize=8.0)
    fig.savefig(FIG / f"{outname}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{outname}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {outname}")


if __name__ == "__main__":
    fig_attribution()
    fig_sobol()
    fig_pareto()
    fig_ad()
    fig_bv()
    fig_learning_curve()
    fig_representation()
    def _latest(stem):
        for suffix in ("_v3", "_v2", ""):
            p = PROJ / "data" / f"{stem}{suffix}.csv"
            if p.exists():
                return f"{stem}{suffix}.csv"
        raise FileNotFoundError(stem)

    mp2jv_csv = _latest("all_model_predictions_mp_to_jarvis")
    jv2mp_csv = _latest("all_model_predictions_jarvis_to_mp")
    n_models_csv = len([c for c in pd.read_csv(PROJ / "data" / mp2jv_csv, nrows=0).columns if c.startswith("pred_")])
    panel_path = PROJ / "data" / "panel_full26_retrained.json"
    if not panel_path.exists():
        panel_path = PROJ / "data" / "panel_full23_retrained.json"
    if not panel_path.exists():
        panel_path = PROJ / "data" / "panel_full15_retrained.json"
    with open(panel_path) as f:
        panel_order = json.load(f)
    panel_order.pop("NaiveBaseline_TrainMean", None)
    sorted_models = sorted(panel_order, key=lambda k: -panel_order[k]["mp_internal"]["r2"])
    mp2jv_cols_all = [c for c in pd.read_csv(PROJ / "data" / mp2jv_csv, nrows=0).columns if c.startswith("pred_")]
    sorted_cols = [f"pred_{m}" for m in sorted_models if f"pred_{m}" in mp2jv_cols_all]
    half = int(np.ceil(len(sorted_cols) / 2))
    first_half, second_half = sorted_cols[:half], sorted_cols[half:]

    fig_parity_grid(mp2jv_csv,
                     f"Predicted vs. true magnetic moment, MP$\\to$JARVIS zero-shot, models 1-{half} of {n_models_csv} (best-fitting first)",
                     "fig_si_parity_grid_mp2jv_a", model_cols=first_half)
    fig_parity_grid(mp2jv_csv,
                     f"Predicted vs. true magnetic moment, MP$\\to$JARVIS zero-shot, models {half+1}-{n_models_csv} of {n_models_csv} (best-fitting first)",
                     "fig_si_parity_grid_mp2jv_b", model_cols=second_half)
    fig_parity_grid(jv2mp_csv,
                     f"Predicted vs. true magnetic moment, JARVIS$\\to$MP zero-shot, models 1-{half} of {n_models_csv} (best-fitting first)",
                     "fig_si_parity_grid_jv2mp_a", model_cols=first_half)
    fig_parity_grid(jv2mp_csv,
                     f"Predicted vs. true magnetic moment, JARVIS$\\to$MP zero-shot, models {half+1}-{n_models_csv} of {n_models_csv} (best-fitting first)",
                     "fig_si_parity_grid_jv2mp_b", model_cols=second_half)
    print("ALL EXTENDED FIGURES DONE")
