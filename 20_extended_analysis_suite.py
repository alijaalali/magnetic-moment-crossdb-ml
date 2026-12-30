import json

import os

import time

from pathlib import Path

import warnings


import numpy as np

import pandas as pd

from pymatgen.core import Composition

from scipy.stats import pearsonr

from sklearn.decomposition import PCA

from sklearn.ensemble import (AdaBoostRegressor, ExtraTreesRegressor, GradientBoostingRegressor,

                               RandomForestRegressor)

from sklearn.gaussian_process import GaussianProcessRegressor

from sklearn.gaussian_process.kernels import RBF, WhiteKernel

from sklearn.inspection import permutation_importance, partial_dependence

from sklearn.linear_model import BayesianRidge, ElasticNet, Lasso, Ridge

from sklearn.manifold import TSNE

from sklearn.metrics import mean_absolute_error, r2_score

from sklearn.model_selection import train_test_split

from sklearn.neighbors import KNeighborsRegressor, NearestNeighbors

from sklearn.neural_network import MLPRegressor

from sklearn.preprocessing import StandardScaler

from sklearn.svm import SVR

from xgboost import XGBRegressor

from lightgbm import LGBMRegressor

from catboost import CatBoostRegressor

import shap

import umap

from SALib.sample import saltelli

from SALib.analyze import sobol


warnings.filterwarnings("ignore")

RNG = 0

ROOT = os.environ.get("MAGMOM_ROOT", str(Path(__file__).resolve().parent))

CAP = 1500

CORRELATED_ELECTRON_ELEMENTS = {"V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Mo", "W"}

NEEDS_SCALING = {"GaussianProcess", "SVR", "BayesianRidge", "ElasticNet", "MLP", "Ridge", "Lasso"}

NEEDS_CAP = {"GaussianProcess", "SVR"}


def log(msg):

    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def has_correlated_electron_element(formula):

    try:

        els = set(str(e) for e in Composition(formula).elements)

    except Exception:

        return None

    return len(els & CORRELATED_ELECTRON_ELEMENTS) > 0


def metrics(y, p):

    return {"n": int(len(y)), "mae": float(mean_absolute_error(y, p)), "r2": float(r2_score(y, p)),

            "rmse": float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))}


def subgroup_metrics(y, p, corr_mask):

    out = {}

    for label, mask in [("correlated_electron", corr_mask), ("non_correlated", ~corr_mask)]:

        yy, pp = np.asarray(y)[mask], np.asarray(p)[mask]

        mae = float(mean_absolute_error(yy, pp)) if mask.sum() else None

        std = float(yy.std()) if mask.sum() else None

        out[label] = {"n": int(mask.sum()), "mae": mae, "target_std": std,

                      "mae_over_target_std": (mae / std) if (std and std > 0) else None}

    return out


def macro_weighted(y, p, corr_mask):

    sub = subgroup_metrics(y, p, corr_mask)

    weighted_mae = float(mean_absolute_error(y, p))

    macro_mae = float(np.mean([sub["correlated_electron"]["mae"], sub["non_correlated"]["mae"]]))

    return {"weighted_mae": weighted_mae, "macro_mae": macro_mae, "subgroup": sub}


def mmd_rbf(X, Y, gamma=None, max_n=2000, seed=RNG):

    rr = np.random.RandomState(seed)

    if len(X) > max_n:

        X = X[rr.choice(len(X), max_n, replace=False)]

    if len(Y) > max_n:

        Y = Y[rr.choice(len(Y), max_n, replace=False)]

    if gamma is None:

        allpts = np.vstack([X[:500], Y[:500]])

        from scipy.spatial.distance import pdist

        d = pdist(allpts)

        gamma = 1.0 / (2 * (np.median(d) ** 2 + 1e-12))


    def rbf_mean(A, B):

        from sklearn.metrics.pairwise import rbf_kernel

        return rbf_kernel(A, B, gamma=gamma).mean()


    kxx = rbf_mean(X, X)

    kyy = rbf_mean(Y, Y)

    kxy = rbf_mean(X, Y)

    return float(kxx + kyy - 2 * kxy), float(gamma)


def main():

    t0 = time.time()

    Xmp = pd.read_parquet(f"{ROOT}/data/featurized_mp.parquet")

    Xjv = pd.read_parquet(f"{ROOT}/data/featurized_jarvis.parquet")

    mp_meta = pd.read_csv(f"{ROOT}/data/mp_meta_agg.csv")

    jv_meta = pd.read_csv(f"{ROOT}/data/jarvis_meta_agg.csv")

    log(f"Loaded: MP={len(Xmp)} rows, JARVIS={len(Xjv)} rows")


    feature_cols = list(Xmp.columns)

    Xjv = Xjv[feature_cols]

    ymp = mp_meta["mag_per_atom"].to_numpy(dtype=float)

    yjv = jv_meta["mag_per_atom"].to_numpy(dtype=float)


    if "correlated_electron" not in mp_meta.columns:

        mp_meta["correlated_electron"] = mp_meta["formula_pretty"].apply(has_correlated_electron_element)

    if "correlated_electron" not in jv_meta.columns:

        jv_meta["correlated_electron"] = jv_meta["formula"].apply(has_correlated_electron_element)

    corr_mp = mp_meta["correlated_electron"].to_numpy(dtype=bool)

    corr_jv = jv_meta["correlated_electron"].to_numpy(dtype=bool)

    formula_mp = mp_meta["formula_pretty"].to_numpy()

    formula_jv = jv_meta["formula"].to_numpy()


    Xmp_tr, Xmp_te, ymp_tr, ymp_te = train_test_split(Xmp, ymp, test_size=0.2, random_state=RNG)

    Xjv_tr, Xjv_te, yjv_tr, yjv_te = train_test_split(Xjv, yjv, test_size=0.2, random_state=RNG)


    def maybe_cap(name, X, y, seed=RNG):

        if name in NEEDS_CAP and len(y) > CAP:

            rr = np.random.RandomState(seed)

            idx = rr.choice(len(y), CAP, replace=False)

            return (X.iloc[idx] if hasattr(X, "iloc") else X[idx]), y[idx]

        return X, y


    models = {

        "GBM": lambda: GradientBoostingRegressor(n_estimators=300, max_depth=4, learning_rate=0.05,

                                                   subsample=0.8, random_state=RNG),

        "XGBoost": lambda: XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05,

                                         subsample=0.8, colsample_bytree=0.8, random_state=RNG,

                                         n_jobs=4, verbosity=0),

        "LightGBM": lambda: LGBMRegressor(n_estimators=300, max_depth=4, learning_rate=0.05,

                                           subsample=0.8, colsample_bytree=0.8,

                                           random_state=RNG, verbosity=-1, n_jobs=4),

        "CatBoost": lambda: CatBoostRegressor(n_estimators=300, max_depth=6, learning_rate=0.05,

                                               random_state=RNG, verbose=False, thread_count=4),

        "RandomForest": lambda: RandomForestRegressor(n_estimators=300, max_depth=10,

                                                        random_state=RNG, n_jobs=4),

        "ExtraTrees": lambda: ExtraTreesRegressor(n_estimators=300, max_depth=10,

                                                   random_state=RNG, n_jobs=4),

        "AdaBoost": lambda: AdaBoostRegressor(n_estimators=200, learning_rate=0.05, random_state=RNG),

        "MLP": lambda: MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=2000,

                                     random_state=RNG, early_stopping=True),

        "GaussianProcess": lambda: GaussianProcessRegressor(

            kernel=RBF(length_scale=10.0) + WhiteKernel(noise_level=1.0),

            alpha=1e-6, normalize_y=True, random_state=RNG),

        "SVR": lambda: SVR(kernel="rbf", C=10.0, epsilon=0.01),

        "kNN": lambda: KNeighborsRegressor(n_neighbors=8, weights="distance", n_jobs=4),

        "Ridge": lambda: Ridge(alpha=1.0),

        "Lasso": lambda: Lasso(alpha=0.001, max_iter=5000),

        "BayesianRidge": lambda: BayesianRidge(),

        "ElasticNet": lambda: ElasticNet(alpha=0.001, l1_ratio=0.5, max_iter=5000, random_state=RNG),

    }


    panel = {}

    preds_mp2jv = {}

    preds_jv2mp = {}

    fitted_gbm_full_mp = None

    fitted_gbm_mp_internal = None


    for name, ctor in models.items():

        log(f"--- {name} ---")

        scale = name in NEEDS_SCALING

        t_fit_total = 0.0


        Xtr_c, ytr_c = maybe_cap(name, Xmp_tr, ymp_tr, seed=RNG)

        if scale:

            sc = StandardScaler().fit(Xtr_c)

            Xtr_s, Xte_s = sc.transform(Xtr_c), sc.transform(Xmp_te)

        else:

            Xtr_s, Xte_s = Xtr_c, Xmp_te

        m_int_mp = ctor(); ts = time.time(); m_int_mp.fit(Xtr_s, ytr_c); t_fit_total += time.time() - ts

        mp_internal = metrics(ymp_te, m_int_mp.predict(Xte_s))

        if name == "GBM":

            fitted_gbm_mp_internal = (m_int_mp, Xmp_te, ymp_te)


        Xtr_c, ytr_c = maybe_cap(name, Xjv_tr, yjv_tr, seed=RNG)

        if scale:

            sc = StandardScaler().fit(Xtr_c)

            Xtr_s, Xte_s = sc.transform(Xtr_c), sc.transform(Xjv_te)

        else:

            Xtr_s, Xte_s = Xtr_c, Xjv_te

        m_int_jv = ctor(); ts = time.time(); m_int_jv.fit(Xtr_s, ytr_c); t_fit_total += time.time() - ts

        jarvis_internal = metrics(yjv_te, m_int_jv.predict(Xte_s))


        Xtr_c, ytr_c = maybe_cap(name, Xmp, ymp, seed=RNG)

        if scale:

            sc = StandardScaler().fit(Xtr_c)

            Xtr_s, Xte_s = sc.transform(Xtr_c), sc.transform(Xjv)

        else:

            Xtr_s, Xte_s = Xtr_c, Xjv

        m_full_mp = ctor(); ts = time.time(); m_full_mp.fit(Xtr_s, ytr_c); t_fit_total += time.time() - ts

        pred_mp2jv = m_full_mp.predict(Xte_s)

        mp_to_jarvis = metrics(yjv, pred_mp2jv)

        sub_mp2jv = subgroup_metrics(yjv, pred_mp2jv, corr_jv)

        preds_mp2jv[name] = pred_mp2jv.tolist()

        if name == "GBM":

            fitted_gbm_full_mp = m_full_mp


        Xtr_c, ytr_c = maybe_cap(name, Xjv, yjv, seed=RNG)

        if scale:

            sc = StandardScaler().fit(Xtr_c)

            Xtr_s, Xte_s = sc.transform(Xtr_c), sc.transform(Xmp)

        else:

            Xtr_s, Xte_s = Xtr_c, Xmp

        m_full_jv = ctor(); ts = time.time(); m_full_jv.fit(Xtr_s, ytr_c); t_fit_total += time.time() - ts

        pred_jv2mp = m_full_jv.predict(Xte_s)

        jarvis_to_mp = metrics(ymp, pred_jv2mp)

        sub_jv2mp = subgroup_metrics(ymp, pred_jv2mp, corr_mp)

        preds_jv2mp[name] = pred_jv2mp.tolist()


        degradation_ratio_mp2jv = (mp_to_jarvis["mae"] / mp_internal["mae"]) if mp_internal["mae"] else None

        degradation_ratio_jv2mp = (jarvis_to_mp["mae"] / jarvis_internal["mae"]) if jarvis_internal["mae"] else None


        panel[name] = {

            "mp_internal": mp_internal, "jarvis_internal": jarvis_internal,

            "mp_to_jarvis": mp_to_jarvis, "jarvis_to_mp": jarvis_to_mp,

            "subgroup_mp_to_jarvis": sub_mp2jv, "subgroup_jarvis_to_mp": sub_jv2mp,

            "macro_weighted_mp_to_jarvis": macro_weighted(yjv, pred_mp2jv, corr_jv),

            "macro_weighted_jarvis_to_mp": macro_weighted(ymp, pred_jv2mp, corr_mp),

            "degradation_ratio_mp_to_jarvis": degradation_ratio_mp2jv,

            "degradation_ratio_jarvis_to_mp": degradation_ratio_jv2mp,

            "fit_time_seconds_total_4_fits": t_fit_total,

            "capped": name in NEEDS_CAP,

        }

        log(f"  done in {t_fit_total:.1f}s fit time; mp_to_jarvis R2={mp_to_jarvis['r2']:.3f} "

            f"jarvis_to_mp R2={jarvis_to_mp['r2']:.3f}  ({time.time()-t0:.1f}s elapsed)")


    naive = {

        "mp_internal": metrics(ymp_te, np.full_like(ymp_te, ymp_tr.mean())),

        "jarvis_internal": metrics(yjv_te, np.full_like(yjv_te, yjv_tr.mean())),

        "mp_to_jarvis": metrics(yjv, np.full_like(yjv, ymp.mean())),

        "jarvis_to_mp": metrics(ymp, np.full_like(ymp, yjv.mean())),

    }

    panel["NaiveBaseline_TrainMean"] = naive


    with open(f"{ROOT}/data/panel_full15_retrained.json", "w") as f:

        json.dump(panel, f, indent=2)

    pd.DataFrame({"formula": formula_jv, "true": yjv, "correlated_electron": corr_jv,

                  **{f"pred_{k}": v for k, v in preds_mp2jv.items()}}).to_csv(

        f"{ROOT}/data/all_model_predictions_mp_to_jarvis.csv", index=False)

    pd.DataFrame({"formula": formula_mp, "true": ymp, "correlated_electron": corr_mp,

                  **{f"pred_{k}": v for k, v in preds_jv2mp.items()}}).to_csv(

        f"{ROOT}/data/all_model_predictions_jarvis_to_mp.csv", index=False)

    log("Saved full 15-model (+naive) panel and per-compound predictions for all models, both directions.")


    log("SHAP / permutation importance / PDP ...")

    rr = np.random.RandomState(RNG)

    bg_idx = rr.choice(len(Xmp), min(300, len(Xmp)), replace=False)

    explainer = shap.TreeExplainer(fitted_gbm_full_mp, Xmp.iloc[bg_idx])

    shap_idx = rr.choice(len(Xjv), min(1000, len(Xjv)), replace=False)

    shap_vals = explainer.shap_values(Xjv.iloc[shap_idx])

    mean_abs_shap = np.abs(shap_vals).mean(axis=0)

    shap_order = np.argsort(-mean_abs_shap)

    top_feats = [feature_cols[i] for i in shap_order[:15]]


    perm = permutation_importance(fitted_gbm_full_mp, Xjv.iloc[shap_idx], yjv[shap_idx],

                                    n_repeats=10, random_state=RNG, n_jobs=4)

    perm_order = np.argsort(-perm.importances_mean)

    perm_top = [(feature_cols[i], float(perm.importances_mean[i]), float(perm.importances_std[i]))

                for i in perm_order[:15]]


    pbserial = []

    for j, fname in enumerate(feature_cols):

        try:

            r, _ = pearsonr(Xjv.iloc[:, j].to_numpy(dtype=float), corr_jv.astype(float))

        except Exception:

            r = np.nan

        pbserial.append(r)

    pbserial = np.array(pbserial)


    pdp_feats = top_feats[:3]

    pdp_out = {}

    for fname in pdp_feats:

        j = feature_cols.index(fname)

        pd_res = partial_dependence(fitted_gbm_full_mp, Xjv, [j], kind="average", grid_resolution=25)

        pdp_out[fname] = {"grid": pd_res["grid_values"][0].tolist(), "avg": pd_res["average"][0].tolist()}


    np.save(f"{ROOT}/data/shap_values_mp_to_jarvis.npy", shap_vals)

    with open(f"{ROOT}/data/attribution_results.json", "w") as f:

        json.dump({

            "feature_cols": feature_cols,

            "shap_sample_idx": shap_idx.tolist(),

            "mean_abs_shap_by_feature": {feature_cols[i]: float(mean_abs_shap[i]) for i in range(len(feature_cols))},

            "shap_top15": [(feature_cols[i], float(mean_abs_shap[i])) for i in shap_order[:15]],

            "permutation_top15": perm_top,

            "point_biserial_vs_correlated_electron": {feature_cols[i]: float(pbserial[i]) for i in range(len(feature_cols))},

            "pdp": pdp_out,

        }, f, indent=2)

    log(f"SHAP/permutation/PDP done. Top SHAP feature: {top_feats[0]}  ({time.time()-t0:.1f}s elapsed)")


    log("Sobol sensitivity analysis ...")

    sobol_feats = top_feats[:10]

    sobol_idx = [feature_cols.index(f) for f in sobol_feats]

    base_row = Xmp.mean(axis=0).to_numpy()

    bounds = []

    for j in sobol_idx:

        lo, hi = np.percentile(Xmp.iloc[:, j], [2, 98])

        if lo == hi:

            hi = lo + 1e-6

        bounds.append([float(lo), float(hi)])

    problem = {"num_vars": len(sobol_feats), "names": sobol_feats, "bounds": bounds}

    param_values = saltelli.sample(problem, 256, calc_second_order=False)

    X_eval = np.tile(base_row, (param_values.shape[0], 1))

    for k, j in enumerate(sobol_idx):

        X_eval[:, j] = param_values[:, k]

    X_eval_df = pd.DataFrame(X_eval, columns=feature_cols)

    Y_eval = fitted_gbm_full_mp.predict(X_eval_df)

    Si = sobol.analyze(problem, Y_eval, calc_second_order=False, print_to_console=False)

    sobol_results = {

        "features": sobol_feats,

        "S1": Si["S1"].tolist(), "S1_conf": Si["S1_conf"].tolist(),

        "ST": Si["ST"].tolist(), "ST_conf": Si["ST_conf"].tolist(),

        "note": "Computed on the 10 features with the largest mean |SHAP| for the primary "

                "GBM (MP-trained, evaluated at JARVIS zero-shot). All 10 are continuous Magpie "

                "composition statistics (not one-hot/categorical), so a continuous Saltelli "

                "sampling scheme is methodologically appropriate here; the categorical "

                "database-identity flag used in the multi-task remedy (Section 3.8/Methods) "

                "is NOT included in this sensitivity analysis for exactly that reason.",

    }

    with open(f"{ROOT}/data/sobol_sensitivity.json", "w") as f:

        json.dump(sobol_results, f, indent=2)

    log(f"Sobol done. Top S1: {sobol_feats[int(np.argmax(Si['S1']))]}  ({time.time()-t0:.1f}s elapsed)")


    log("k-NN applicability-domain check ...")

    sc_ad = StandardScaler().fit(Xmp)

    Xmp_s, Xjv_s = sc_ad.transform(Xmp), sc_ad.transform(Xjv)

    nn = NearestNeighbors(n_neighbors=5, n_jobs=4).fit(Xmp_s)

    dist, _ = nn.kneighbors(Xjv_s)

    mean_knn_dist = dist.mean(axis=1)

    abs_err = np.abs(preds_mp2jv["GBM"] - yjv)

    ad_corr, ad_p = pearsonr(mean_knn_dist, abs_err)

    deciles = pd.qcut(mean_knn_dist, 10, labels=False, duplicates="drop")

    decile_table = []

    for d in sorted(set(deciles)):

        m = deciles == d

        decile_table.append({"decile": int(d), "mean_knn_dist": float(mean_knn_dist[m].mean()),

                              "mean_abs_err": float(abs_err[m].mean()),

                              "frac_correlated_electron": float(corr_jv[m].mean()), "n": int(m.sum())})

    with open(f"{ROOT}/data/knn_applicability_domain.json", "w") as f:

        json.dump({"pearson_r_dist_vs_abserr": float(ad_corr), "p_value": float(ad_p),

                   "decile_table": decile_table,

                   "mean_knn_dist": mean_knn_dist.tolist(), "abs_err": abs_err.tolist(),

                   "correlated_electron": corr_jv.tolist()}, f, indent=2)

    log(f"k-NN AD done: r={ad_corr:.3f}, p={ad_p:.2e}  ({time.time()-t0:.1f}s elapsed)")


    log("MMD covariate-shift diagnostic ...")

    mmd_all, gamma_all = mmd_rbf(Xmp_s, Xjv_s)

    mmd_corr, gamma_corr = mmd_rbf(Xmp_s[corr_mp], Xjv_s[corr_jv])

    mmd_noncorr, gamma_noncorr = mmd_rbf(Xmp_s[~corr_mp], Xjv_s[~corr_jv])

    with open(f"{ROOT}/data/mmd_covariate_shift.json", "w") as f:

        json.dump({"mmd_all": mmd_all, "mmd_correlated_electron": mmd_corr,

                   "mmd_non_correlated": mmd_noncorr}, f, indent=2)

    log(f"MMD: all={mmd_all:.4f} corr={mmd_corr:.4f} non_corr={mmd_noncorr:.4f}  ({time.time()-t0:.1f}s elapsed)")


    log("Bias-variance decomposition ...")

    B = 8

    boot_preds = np.zeros((B, len(yjv)))

    rr2 = np.random.RandomState(RNG + 1)

    for b in range(B):

        idx = rr2.choice(len(Xmp), len(Xmp), replace=True)

        m = GradientBoostingRegressor(n_estimators=150, max_depth=4, learning_rate=0.05,

                                        subsample=0.8, random_state=b)

        m.fit(Xmp.iloc[idx], ymp[idx])

        boot_preds[b] = m.predict(Xjv)

        log(f"  bootstrap {b+1}/{B} fit  ({time.time()-t0:.1f}s elapsed)")

    mean_pred = boot_preds.mean(axis=0)

    bias_sq = float(np.mean((mean_pred - yjv) ** 2))

    variance = float(np.mean(boot_preds.var(axis=0)))

    noise_proxy = float(np.mean((yjv - mean_pred) ** 2) - bias_sq)

    bv_corr = {"bias_sq": bias_sq, "variance": variance,

               "bias_sq_subgroup": {

                   "correlated_electron": float(np.mean((mean_pred[corr_jv] - yjv[corr_jv]) ** 2)),

                   "non_correlated": float(np.mean((mean_pred[~corr_jv] - yjv[~corr_jv]) ** 2))},

               "variance_subgroup": {

                   "correlated_electron": float(boot_preds[:, corr_jv].var(axis=0).mean()),

                   "non_correlated": float(boot_preds[:, ~corr_jv].var(axis=0).mean())}}

    with open(f"{ROOT}/data/bias_variance_decomposition.json", "w") as f:

        json.dump(bv_corr, f, indent=2)

    log(f"Bias-variance: bias^2={bias_sq:.5f} variance={variance:.5f}  ({time.time()-t0:.1f}s elapsed)")


    log("Confound-controlled regression ...")

    signed_err = preds_mp2jv["GBM"] - yjv

    X_confound = np.column_stack([corr_jv.astype(float), yjv, yjv ** 2])

    from sklearn.linear_model import LinearRegression

    import numpy.linalg as la

    lr = LinearRegression().fit(X_confound, signed_err)

    resid = signed_err - lr.predict(X_confound)

    n, p = X_confound.shape[0], X_confound.shape[1] + 1

    Xd = np.column_stack([np.ones(n), X_confound])

    sigma2 = np.sum(resid ** 2) / (n - p)

    cov = sigma2 * la.inv(Xd.T @ Xd)

    se = np.sqrt(np.diag(cov))

    coefs = np.concatenate([[lr.intercept_], lr.coef_])

    ci_lo, ci_hi = coefs - 1.96 * se, coefs + 1.96 * se

    confound = {"coef_names": ["intercept", "correlated_electron_flag", "true_moment", "true_moment_sq"],

                "coef": coefs.tolist(), "ci95_lo": ci_lo.tolist(), "ci95_hi": ci_hi.tolist()}

    with open(f"{ROOT}/data/confound_regression.json", "w") as f:

        json.dump(confound, f, indent=2)

    log(f"Confound regression: corr-electron coef={coefs[1]:.4f} "

        f"CI[{ci_lo[1]:.4f},{ci_hi[1]:.4f}]  ({time.time()-t0:.1f}s elapsed)")


    log("Learning curve ...")

    fracs = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]

    lc = []

    rr3 = np.random.RandomState(RNG)

    for frac in fracs:

        n_sub = max(50, int(frac * len(Xmp_tr)))

        idx = rr3.choice(len(Xmp_tr), n_sub, replace=False)

        m = GradientBoostingRegressor(n_estimators=150, max_depth=4, learning_rate=0.05,

                                        subsample=0.8, random_state=RNG)

        m.fit(Xmp_tr.iloc[idx], ymp_tr[idx])

        mp_int = metrics(ymp_te, m.predict(Xmp_te))

        idx_full = rr3.choice(len(Xmp), max(50, int(frac * len(Xmp))), replace=False)

        m2 = GradientBoostingRegressor(n_estimators=150, max_depth=4, learning_rate=0.05,

                                         subsample=0.8, random_state=RNG)

        m2.fit(Xmp.iloc[idx_full], ymp[idx_full])

        zero_shot = metrics(yjv, m2.predict(Xjv))

        lc.append({"frac": frac, "n_train": n_sub, "mp_internal_r2": mp_int["r2"],

                   "mp_internal_mae": mp_int["mae"], "mp_to_jarvis_r2": zero_shot["r2"],

                   "mp_to_jarvis_mae": zero_shot["mae"]})

        log(f"  frac={frac}: MP-internal R2={mp_int['r2']:.3f}  MP->JARVIS R2={zero_shot['r2']:.3f}  "

            f"({time.time()-t0:.1f}s elapsed)")

    with open(f"{ROOT}/data/learning_curve.json", "w") as f:

        json.dump(lc, f, indent=2)

    log(f"Learning curve done.  ({time.time()-t0:.1f}s elapsed)")


    log("PCA / t-SNE / UMAP representation ...")

    rr4 = np.random.RandomState(RNG)

    n_sub = 4000

    idx_mp = rr4.choice(len(Xmp), min(n_sub, len(Xmp)), replace=False)

    idx_jv = rr4.choice(len(Xjv), min(n_sub, len(Xjv)), replace=False)

    Xpool = np.vstack([Xmp_s[idx_mp], Xjv_s[idx_jv]])

    is_mp_pool = np.array([1] * len(idx_mp) + [0] * len(idx_jv))

    corr_pool = np.concatenate([corr_mp[idx_mp], corr_jv[idx_jv]])


    pca = PCA(n_components=2, random_state=RNG).fit(Xpool)

    pca_emb = pca.transform(Xpool)

    tsne_emb = TSNE(n_components=2, random_state=RNG, init="pca", perplexity=30).fit_transform(Xpool)

    umap_emb = umap.UMAP(n_components=2, random_state=RNG).fit_transform(Xpool)


    np.savez(f"{ROOT}/data/representation_embeddings.npz",

             pca=pca_emb, tsne=tsne_emb, umap=umap_emb, is_mp=is_mp_pool, correlated_electron=corr_pool,

             pca_explained_variance=pca.explained_variance_ratio_)

    log(f"Representation analysis done.  ({time.time()-t0:.1f}s elapsed)")


    log("Near-duplicate composition-distance check ...")

    overlap_formulas = set(formula_mp) & set(formula_jv)

    novel_jv_mask = ~pd.Series(formula_jv).isin(overlap_formulas).to_numpy()

    nn2 = NearestNeighbors(n_neighbors=1, n_jobs=4).fit(Xmp_s)

    d_novel, _ = nn2.kneighbors(Xjv_s[novel_jv_mask])

    near_dup_frac = float((d_novel.flatten() < 0.05).mean())

    with open(f"{ROOT}/data/near_duplicate_check.json", "w") as f:

        json.dump({"n_novel_by_formula": int(novel_jv_mask.sum()),

                   "median_nearest_mp_distance": float(np.median(d_novel)),

                   "frac_within_0.05_standardized_distance": near_dup_frac}, f, indent=2)

    log(f"Near-duplicate check: median NN distance={np.median(d_novel):.3f}, "

        f"near-dup frac={near_dup_frac:.3f}  ({time.time()-t0:.1f}s elapsed)")


    log("Leave-one-element-out subgroup robustness ...")

    loeo = {}

    pred_gbm = np.asarray(preds_mp2jv["GBM"])

    for el in sorted(CORRELATED_ELECTRON_ELEMENTS):

        remaining = CORRELATED_ELECTRON_ELEMENTS - {el}


        def has_remaining(formula, remaining=remaining):

            try:

                els = set(str(e) for e in Composition(formula).elements)

            except Exception:

                return False

            return len(els & remaining) > 0


        mask_corr_loeo = np.array([has_remaining(f) for f in formula_jv])

        sub = subgroup_metrics(yjv, pred_gbm, mask_corr_loeo)

        loeo[el] = {"excess_mae": sub["correlated_electron"]["mae"] - sub["non_correlated"]["mae"],

                   "n_correlated_after_removal": sub["correlated_electron"]["n"]}

    with open(f"{ROOT}/data/leave_one_element_out.json", "w") as f:

        json.dump(loeo, f, indent=2)

    log(f"Leave-one-element-out done.  ({time.time()-t0:.1f}s elapsed)")


    log(f"\nALL EXTENDED ANALYSES DONE in {time.time()-t0:.1f}s")


if __name__ == "__main__":

    main()


