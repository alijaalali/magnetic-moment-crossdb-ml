import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from pymatgen.core import Composition
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

ROOT = os.environ.get("MAGMOM_ROOT", str(Path(__file__).resolve().parent))
RNG = 0
CORRELATED_ELECTRON_ELEMENTS = {"V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Mo", "W"}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def has_correlated_electron_element(formula):
    try:
        els = set(str(e) for e in Composition(formula).elements)
    except Exception:
        return None
    return len(els & CORRELATED_ELECTRON_ELEMENTS) > 0


class ResidualBlock(torch.nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fc1 = torch.nn.Linear(width, width)
        self.fc2 = torch.nn.Linear(width, width)
        self.act = torch.nn.ReLU()
        self.bn1 = torch.nn.BatchNorm1d(width)
        self.bn2 = torch.nn.BatchNorm1d(width)

    def forward(self, x):
        h = self.act(self.bn1(self.fc1(x)))
        h = self.bn2(self.fc2(h))
        return self.act(x + h)


class ResidualMLP(torch.nn.Module):
    def __init__(self, n_in, width=128, n_blocks=3):
        super().__init__()
        self.inp = torch.nn.Linear(n_in, width)
        self.blocks = torch.nn.ModuleList([ResidualBlock(width) for _ in range(n_blocks)])
        self.out = torch.nn.Linear(width, 1)
        self.act = torch.nn.ReLU()

    def forward(self, x):
        h = self.act(self.inp(x))
        for b in self.blocks:
            h = b(h)
        return self.out(h).squeeze(-1)


def train_residual_mlp(Xtr, ytr, n_epochs=80, batch_size=512, lr=1e-3, seed=RNG):
    torch.manual_seed(seed)
    model = ResidualMLP(Xtr.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    loss_fn = torch.nn.MSELoss()
    Xt = torch.tensor(Xtr, dtype=torch.float32)
    yt = torch.tensor(ytr, dtype=torch.float32)
    n = Xt.shape[0]
    rng = np.random.RandomState(seed)
    model.train()
    for _ in range(n_epochs):
        perm = rng.permutation(n)
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            opt.zero_grad()
            loss = loss_fn(model(Xt[idx]), yt[idx])
            loss.backward()
            opt.step()
    model.eval()
    return model


def predict_residual_mlp(model, X):
    with torch.no_grad():
        return model(torch.tensor(X, dtype=torch.float32)).numpy()


def main():
    t0 = time.time()
    Xmp = pd.read_parquet(f"{ROOT}/data/featurized_mp.parquet")
    Xjv = pd.read_parquet(f"{ROOT}/data/featurized_jarvis.parquet")
    mp_meta = pd.read_csv(f"{ROOT}/data/mp_meta_agg.csv")
    jv_meta = pd.read_csv(f"{ROOT}/data/jarvis_meta_agg.csv")
    feature_cols = list(Xmp.columns)
    Xjv = Xjv[feature_cols]
    ymp = mp_meta["mag_per_atom"].to_numpy(dtype=float)
    yjv = jv_meta["mag_per_atom"].to_numpy(dtype=float)
    Xmp_arr = Xmp.to_numpy(dtype=np.float32)
    Xjv_arr = Xjv.to_numpy(dtype=np.float32)

    def mlp_deep(seed):
        return MLPRegressor(hidden_layer_sizes=(256, 128, 64), max_iter=2000,
                             random_state=seed, early_stopping=True)

    def mlp_member(seed):
        return MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=2000,
                             random_state=seed, early_stopping=True)

    log("--- MLP_Deep full-database fits ---")
    sc = StandardScaler().fit(Xmp_arr)
    m = mlp_deep(RNG); m.fit(sc.transform(Xmp_arr), ymp)
    pred_mlp_deep_mp2jv = m.predict(sc.transform(Xjv_arr))
    sc2 = StandardScaler().fit(Xjv_arr)
    m2 = mlp_deep(RNG); m2.fit(sc2.transform(Xjv_arr), yjv)
    pred_mlp_deep_jv2mp = m2.predict(sc2.transform(Xmp_arr))
    log(f"  MLP_Deep done ({time.time()-t0:.1f}s elapsed)")

    log("--- DeepEnsemble_MLP5 full-database fits ---")
    preds_mp2jv, preds_jv2mp = [], []
    for k in range(5):
        sc = StandardScaler().fit(Xmp_arr)
        m = mlp_member(RNG + k); m.fit(sc.transform(Xmp_arr), ymp)
        preds_mp2jv.append(m.predict(sc.transform(Xjv_arr)))
        sc2 = StandardScaler().fit(Xjv_arr)
        m2 = mlp_member(RNG + k); m2.fit(sc2.transform(Xjv_arr), yjv)
        preds_jv2mp.append(m2.predict(sc2.transform(Xmp_arr)))
    pred_ens_mp2jv = np.mean(preds_mp2jv, axis=0)
    pred_ens_jv2mp = np.mean(preds_jv2mp, axis=0)
    log(f"  DeepEnsemble_MLP5 done ({time.time()-t0:.1f}s elapsed)")

    log("--- ResidualMLP full-database fits ---")
    sc = StandardScaler().fit(Xmp_arr)
    model = train_residual_mlp(sc.transform(Xmp_arr).astype(np.float32), ymp.astype(np.float32))
    pred_res_mp2jv = predict_residual_mlp(model, sc.transform(Xjv_arr).astype(np.float32))
    sc2 = StandardScaler().fit(Xjv_arr)
    model2 = train_residual_mlp(sc2.transform(Xjv_arr).astype(np.float32), yjv.astype(np.float32))
    pred_res_jv2mp = predict_residual_mlp(model2, sc2.transform(Xmp_arr).astype(np.float32))
    log(f"  ResidualMLP done ({time.time()-t0:.1f}s elapsed)")

    df1 = pd.read_csv(f"{ROOT}/data/all_model_predictions_mp_to_jarvis_v2.csv")
    df1["pred_MLP_Deep"] = pred_mlp_deep_mp2jv
    df1["pred_DeepEnsemble_MLP5"] = pred_ens_mp2jv
    df1["pred_ResidualMLP"] = pred_res_mp2jv
    df1.to_csv(f"{ROOT}/data/all_model_predictions_mp_to_jarvis_v3.csv", index=False)

    df2 = pd.read_csv(f"{ROOT}/data/all_model_predictions_jarvis_to_mp_v2.csv")
    df2["pred_MLP_Deep"] = pred_mlp_deep_jv2mp
    df2["pred_DeepEnsemble_MLP5"] = pred_ens_jv2mp
    df2["pred_ResidualMLP"] = pred_res_jv2mp
    df2.to_csv(f"{ROOT}/data/all_model_predictions_jarvis_to_mp_v3.csv", index=False)

    log(f"Saved v3 prediction CSVs (26 models each). Total elapsed: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
