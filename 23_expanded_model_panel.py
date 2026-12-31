import json
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from pymatgen.core import Composition
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import (AdaBoostRegressor, ExtraTreesRegressor, GradientBoostingRegressor,
                               HistGradientBoostingRegressor, RandomForestRegressor)
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import (BayesianRidge, ElasticNet, HuberRegressor, Lasso,
                                   PassiveAggressiveRegressor, Ridge, SGDRegressor)
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor

warnings.filterwarnings("ignore")
RNG = 0
ROOT = os.environ.get("MAGMOM_ROOT", str(Path(__file__).resolve().parent))
CAP = 1500
CORRELATED_ELECTRON_ELEMENTS = {"V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Mo", "W"}
NEEDS_SCALING = {"GaussianProcess", "SVR", "BayesianRidge", "ElasticNet", "MLP", "Ridge", "Lasso",
                 "KernelRidge", "Huber", "SGD", "PassiveAggressive", "PLS"}
NEEDS_CAP = {"GaussianProcess", "SVR", "KernelRidge"}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def has_correlated_electron_element(formula):
    try:
        els = set(str(e) for e in Composition(formula).elements)
    except Exception:
        return None
    return len(els & CORRELATED_ELECTRON_ELEMENTS) > 0


def metrics(y, p):
    p = np.asarray(p).reshape(-1)
    return {"n": int(len(y)), "mae": float(mean_absolute_error(y, p)), "r2": float(r2_score(y, p)),
            "rmse": float(np.sqrt(np.mean((np.asarray(y) - p) ** 2)))}


def subgroup_metrics(y, p, corr_mask):
    p = np.asarray(p).reshape(-1)
    out = {}
    for label, mask in [("correlated_electron", corr_mask), ("non_correlated", ~corr_mask)]:
        yy, pp = np.asarray(y)[mask], p[mask]
        mae = float(mean_absolute_error(yy, pp)) if mask.sum() else None
        std = float(yy.std()) if mask.sum() else None
        out[label] = {"n": int(mask.sum()), "mae": mae, "target_std": std,
                      "mae_over_target_std": (mae / std) if (std and std > 0) else None}
    return out


def macro_weighted(y, p, corr_mask):
    sub = subgroup_metrics(y, p, corr_mask)
    weighted_mae = float(mean_absolute_error(y, np.asarray(p).reshape(-1)))
    macro_mae = float(np.mean([sub["correlated_electron"]["mae"], sub["non_correlated"]["mae"]]))
    return {"weighted_mae": weighted_mae, "macro_mae": macro_mae, "subgroup": sub}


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

    def pls_wrap():
        return PLSRegression(n_components=20)

    original_15 = {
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
    new_8 = {
        "HistGBM": lambda: HistGradientBoostingRegressor(max_iter=300, max_depth=6,
                                                          learning_rate=0.05, random_state=RNG),
        "DecisionTree": lambda: DecisionTreeRegressor(max_depth=12, random_state=RNG),
        "KernelRidge": lambda: KernelRidge(kernel="rbf", alpha=1.0, gamma=None),
        "PLS": lambda: pls_wrap(),
        "Huber": lambda: HuberRegressor(epsilon=1.35, alpha=0.0001, max_iter=1000),
        "SGD": lambda: SGDRegressor(loss="squared_error", penalty="l2", alpha=0.0001,
                                     max_iter=2000, random_state=RNG),
        "PassiveAggressive": lambda: PassiveAggressiveRegressor(C=1.0, max_iter=2000,
                                                                  random_state=RNG),
        "OMP": lambda: __import__("sklearn.linear_model", fromlist=["OrthogonalMatchingPursuit"])
            .OrthogonalMatchingPursuit(n_nonzero_coefs=30),
    }
    models = {**original_15, **new_8}
    log(f"Benchmarking {len(models)} model families.")

    panel = {}
    preds_mp2jv = {}
    preds_jv2mp = {}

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
        preds_mp2jv[name] = np.asarray(pred_mp2jv).reshape(-1).tolist()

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
        preds_jv2mp[name] = np.asarray(pred_jv2mp).reshape(-1).tolist()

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
            "new_this_round": name in new_8,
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

    with open(f"{ROOT}/data/panel_full23_retrained.json", "w") as f:
        json.dump(panel, f, indent=2)
    pd.DataFrame({"formula": formula_jv, "true": yjv, "correlated_electron": corr_jv,
                  **{f"pred_{k}": v for k, v in preds_mp2jv.items()}}).to_csv(
        f"{ROOT}/data/all_model_predictions_mp_to_jarvis_v2.csv", index=False)
    pd.DataFrame({"formula": formula_mp, "true": ymp, "correlated_electron": corr_mp,
                  **{f"pred_{k}": v for k, v in preds_jv2mp.items()}}).to_csv(
        f"{ROOT}/data/all_model_predictions_jarvis_to_mp_v2.csv", index=False)
    log(f"Saved full {len(models)}-model (+naive) panel and per-compound predictions, both directions.")
    log(f"Total elapsed: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
