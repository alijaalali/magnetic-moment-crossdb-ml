import json
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from pymatgen.core import Composition
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
RNG = 0
ROOT = os.environ.get("MAGMOM_ROOT", str(Path(__file__).resolve().parent))
CORRELATED_ELECTRON_ELEMENTS = {"V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Mo", "W"}
DEVICE = "cpu"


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


class ResidualBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fc1 = nn.Linear(width, width)
        self.fc2 = nn.Linear(width, width)
        self.act = nn.ReLU()
        self.bn1 = nn.BatchNorm1d(width)
        self.bn2 = nn.BatchNorm1d(width)

    def forward(self, x):
        h = self.act(self.bn1(self.fc1(x)))
        h = self.bn2(self.fc2(h))
        return self.act(x + h)


class ResidualMLP(nn.Module):
    def __init__(self, n_in, width=128, n_blocks=3):
        super().__init__()
        self.inp = nn.Linear(n_in, width)
        self.blocks = nn.ModuleList([ResidualBlock(width) for _ in range(n_blocks)])
        self.out = nn.Linear(width, 1)
        self.act = nn.ReLU()

    def forward(self, x):
        h = self.act(self.inp(x))
        for b in self.blocks:
            h = b(h)
        return self.out(h).squeeze(-1)


def train_residual_mlp(Xtr, ytr, n_epochs=80, batch_size=512, lr=1e-3, seed=RNG):
    torch.manual_seed(seed)
    n_in = Xtr.shape[1]
    model = ResidualMLP(n_in).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    loss_fn = nn.MSELoss()
    Xt = torch.tensor(Xtr, dtype=torch.float32, device=DEVICE)
    yt = torch.tensor(ytr, dtype=torch.float32, device=DEVICE)
    n = Xt.shape[0]
    rng = np.random.RandomState(seed)
    model.train()
    for epoch in range(n_epochs):
        perm = rng.permutation(n)
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            opt.zero_grad()
            pred = model(Xt[idx])
            loss = loss_fn(pred, yt[idx])
            loss.backward()
            opt.step()
    model.eval()
    return model


def predict_residual_mlp(model, X):
    with torch.no_grad():
        Xt = torch.tensor(X, dtype=torch.float32, device=DEVICE)
        return model(Xt).cpu().numpy()


def run_condition_sklearn(ctor_fn, Xtr, ytr, Xte, yte, n_members=1, seed=RNG):
    t0 = time.time()
    if n_members == 1:
        sc = StandardScaler().fit(Xtr)
        m = ctor_fn(seed)
        m.fit(sc.transform(Xtr), ytr)
        pred = m.predict(sc.transform(Xte))
    else:
        sc = StandardScaler().fit(Xtr)
        preds = []
        for k in range(n_members):
            m = ctor_fn(seed + k)
            m.fit(sc.transform(Xtr), ytr)
            preds.append(m.predict(sc.transform(Xte)))
        pred = np.mean(preds, axis=0)
    return pred, time.time() - t0


def run_condition_torch(Xtr, ytr, Xte, seed=RNG):
    t0 = time.time()
    sc = StandardScaler().fit(Xtr)
    model = train_residual_mlp(sc.transform(Xtr).astype(np.float32), ytr.astype(np.float32), seed=seed)
    pred = predict_residual_mlp(model, sc.transform(Xte).astype(np.float32))
    return pred, time.time() - t0


def main():
    t_start = time.time()
    Xmp = pd.read_parquet(f"{ROOT}/data/featurized_mp.parquet")
    Xjv = pd.read_parquet(f"{ROOT}/data/featurized_jarvis.parquet")
    mp_meta = pd.read_csv(f"{ROOT}/data/mp_meta_agg.csv")
    jv_meta = pd.read_csv(f"{ROOT}/data/jarvis_meta_agg.csv")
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

    Xmp_arr = Xmp.to_numpy(dtype=np.float32)
    Xjv_arr = Xjv.to_numpy(dtype=np.float32)
    Xmp_tr, Xmp_te, ymp_tr, ymp_te = train_test_split(Xmp_arr, ymp, test_size=0.2, random_state=RNG)
    Xjv_tr, Xjv_te, yjv_tr, yjv_te = train_test_split(Xjv_arr, yjv, test_size=0.2, random_state=RNG)

    def mlp_deep(seed):
        return MLPRegressor(hidden_layer_sizes=(256, 128, 64), max_iter=2000,
                             random_state=seed, early_stopping=True)

    def mlp_member(seed):
        return MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=2000,
                             random_state=seed, early_stopping=True)

    panel = {}

    log("--- MLP_Deep ---")
    pred_mi, t1 = run_condition_sklearn(mlp_deep, Xmp_tr, ymp_tr, Xmp_te, ymp_te)
    mp_internal = metrics(ymp_te, pred_mi)
    pred_ji, t2 = run_condition_sklearn(mlp_deep, Xjv_tr, yjv_tr, Xjv_te, yjv_te)
    jarvis_internal = metrics(yjv_te, pred_ji)
    pred_mj, t3 = run_condition_sklearn(mlp_deep, Xmp_arr, ymp, Xjv_arr, yjv)
    mp_to_jarvis = metrics(yjv, pred_mj)
    pred_jm, t4 = run_condition_sklearn(mlp_deep, Xjv_arr, yjv, Xmp_arr, ymp)
    jarvis_to_mp = metrics(ymp, pred_jm)
    panel["MLP_Deep"] = {
        "mp_internal": mp_internal, "jarvis_internal": jarvis_internal,
        "mp_to_jarvis": mp_to_jarvis, "jarvis_to_mp": jarvis_to_mp,
        "subgroup_mp_to_jarvis": subgroup_metrics(yjv, pred_mj, corr_jv),
        "subgroup_jarvis_to_mp": subgroup_metrics(ymp, pred_jm, corr_mp),
        "macro_weighted_mp_to_jarvis": macro_weighted(yjv, pred_mj, corr_jv),
        "macro_weighted_jarvis_to_mp": macro_weighted(ymp, pred_jm, corr_mp),
        "degradation_ratio_mp_to_jarvis": mp_to_jarvis["mae"] / mp_internal["mae"],
        "degradation_ratio_jarvis_to_mp": jarvis_to_mp["mae"] / jarvis_internal["mae"],
        "fit_time_seconds_total_4_fits": t1 + t2 + t3 + t4, "capped": False, "new_this_round": True,
    }
    log(f"  MLP_Deep done in {t1+t2+t3+t4:.1f}s; mp_to_jarvis R2={mp_to_jarvis['r2']:.3f} "
        f"jarvis_to_mp R2={jarvis_to_mp['r2']:.3f} ({time.time()-t_start:.1f}s elapsed)")

    log("--- DeepEnsemble_MLP5 ---")
    pred_mi, t1 = run_condition_sklearn(mlp_member, Xmp_tr, ymp_tr, Xmp_te, ymp_te, n_members=5)
    mp_internal = metrics(ymp_te, pred_mi)
    pred_ji, t2 = run_condition_sklearn(mlp_member, Xjv_tr, yjv_tr, Xjv_te, yjv_te, n_members=5)
    jarvis_internal = metrics(yjv_te, pred_ji)
    pred_mj, t3 = run_condition_sklearn(mlp_member, Xmp_arr, ymp, Xjv_arr, yjv, n_members=5)
    mp_to_jarvis = metrics(yjv, pred_mj)
    pred_jm, t4 = run_condition_sklearn(mlp_member, Xjv_arr, yjv, Xmp_arr, ymp, n_members=5)
    jarvis_to_mp = metrics(ymp, pred_jm)
    panel["DeepEnsemble_MLP5"] = {
        "mp_internal": mp_internal, "jarvis_internal": jarvis_internal,
        "mp_to_jarvis": mp_to_jarvis, "jarvis_to_mp": jarvis_to_mp,
        "subgroup_mp_to_jarvis": subgroup_metrics(yjv, pred_mj, corr_jv),
        "subgroup_jarvis_to_mp": subgroup_metrics(ymp, pred_jm, corr_mp),
        "macro_weighted_mp_to_jarvis": macro_weighted(yjv, pred_mj, corr_jv),
        "macro_weighted_jarvis_to_mp": macro_weighted(ymp, pred_jm, corr_mp),
        "degradation_ratio_mp_to_jarvis": mp_to_jarvis["mae"] / mp_internal["mae"],
        "degradation_ratio_jarvis_to_mp": jarvis_to_mp["mae"] / jarvis_internal["mae"],
        "fit_time_seconds_total_4_fits": t1 + t2 + t3 + t4, "capped": False, "new_this_round": True,
    }
    log(f"  DeepEnsemble_MLP5 done in {t1+t2+t3+t4:.1f}s; mp_to_jarvis R2={mp_to_jarvis['r2']:.3f} "
        f"jarvis_to_mp R2={jarvis_to_mp['r2']:.3f} ({time.time()-t_start:.1f}s elapsed)")

    log("--- ResidualMLP ---")
    pred_mi, t1 = run_condition_torch(Xmp_tr, ymp_tr, Xmp_te)
    mp_internal = metrics(ymp_te, pred_mi)
    pred_ji, t2 = run_condition_torch(Xjv_tr, yjv_tr, Xjv_te)
    jarvis_internal = metrics(yjv_te, pred_ji)
    pred_mj, t3 = run_condition_torch(Xmp_arr, ymp, Xjv_arr)
    mp_to_jarvis = metrics(yjv, pred_mj)
    pred_jm, t4 = run_condition_torch(Xjv_arr, yjv, Xmp_arr)
    jarvis_to_mp = metrics(ymp, pred_jm)
    panel["ResidualMLP"] = {
        "mp_internal": mp_internal, "jarvis_internal": jarvis_internal,
        "mp_to_jarvis": mp_to_jarvis, "jarvis_to_mp": jarvis_to_mp,
        "subgroup_mp_to_jarvis": subgroup_metrics(yjv, pred_mj, corr_jv),
        "subgroup_jarvis_to_mp": subgroup_metrics(ymp, pred_jm, corr_mp),
        "macro_weighted_mp_to_jarvis": macro_weighted(yjv, pred_mj, corr_jv),
        "macro_weighted_jarvis_to_mp": macro_weighted(ymp, pred_jm, corr_mp),
        "degradation_ratio_mp_to_jarvis": mp_to_jarvis["mae"] / mp_internal["mae"],
        "degradation_ratio_jarvis_to_mp": jarvis_to_mp["mae"] / jarvis_internal["mae"],
        "fit_time_seconds_total_4_fits": t1 + t2 + t3 + t4, "capped": False, "new_this_round": True,
    }
    log(f"  ResidualMLP done in {t1+t2+t3+t4:.1f}s; mp_to_jarvis R2={mp_to_jarvis['r2']:.3f} "
        f"jarvis_to_mp R2={jarvis_to_mp['r2']:.3f} ({time.time()-t_start:.1f}s elapsed)")

    with open(f"{ROOT}/data/panel_nn_extra.json", "w") as f:
        json.dump(panel, f, indent=2)
    log(f"Saved 3 new NN models to panel_nn_extra.json. Total elapsed: {time.time()-t_start:.1f}s")


if __name__ == "__main__":
    main()
