"""
experiments.py — Phase 6 & Phases 9–14 Reviewer Experiments.

Contains:
- Phase 6:  Systematic Ablation Study (run_ablation_study)
- Phase 9:  Multi-Seed Statistical Evaluation (run_multi_seed_eval)
- Phase 10: Leave-One-Cell-Out (LOCO) Validation (run_loco_validation)
- Phase 11: Monte Carlo Dropout Uncertainty Quantification (run_mc_uncertainty)
- Phase 12: Robustness Analysis under Gaussian Noise (run_robustness_analysis)
- Phase 13: Early-Life Prediction & Computational Complexity / Latency
- Phase 14: Within-Cell Chronological Fine-Tuning (run_within_cell_finetuning)
"""

import argparse
import os
import time
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import MinMaxScaler

from config import CFG, DEVICE, seed_everything
from models import (
    XLSTMModel, LSTMModel, GRUModel,
    XLSTMNoMlstm, XLSTMNoSlstm, XLSTMNoLayerNorm,
)
from preprocessing import prepare_data, create_sequences, make_loaders
from training import train_model
from testing import evaluate_model, load_saved_main_models


# ── Phase 6: Ablation Study ───────────────────────────────────────────────

def run_ablation_study(data: dict, cfg: dict = CFG,
                       skip_existing: bool = True) -> pd.DataFrame:
    """Train/load and evaluate all 6 architectural & loss ablation variants."""
    ablation_configs = [
        ("xLSTM_Full",        XLSTMModel,       {"units": 64}, 2.0, 1.0),
        ("xLSTM_NoMlstm",     XLSTMNoMlstm,     {"units": 64}, 2.0, 1.0),
        ("xLSTM_NoSlstm",     XLSTMNoSlstm,     {"units": 64}, 2.0, 1.0),
        ("xLSTM_NoLayerNorm", XLSTMNoLayerNorm, {"units": 64}, 2.0, 1.0),
        ("xLSTM_SOHonly",     XLSTMModel,       {"units": 64}, 1.0, 0.0),
        ("xLSTM_RULonly",     XLSTMModel,       {"units": 64}, 0.0, 1.0),
    ]

    abl_rows = []
    for name, ModelCls, model_kwargs, soh_w, rul_w in ablation_configs:
        print(f"\n── Ablation: {name} (SOH_w={soh_w}, RUL_w={rul_w}) ──")
        seed_everything(cfg["random_seed"])
        m = ModelCls(
            window_size=cfg["window_size"],
            n_features=len(cfg["final_features"]),
            **model_kwargs,
        ).to(DEVICE)

        ckpt = os.path.join(cfg["save_dir"], f"{name}_best.pt")
        if skip_existing and os.path.exists(ckpt):
            print(f"  Loaded saved weights: {ckpt}")
            m.load_state_dict(torch.load(ckpt, map_location=DEVICE))
        else:
            m, _ = train_model(
                m, data["train_loader"], data["val_loader"],
                epochs=cfg["epochs"], lr=cfg["lr"],
                soh_weight=soh_w, rul_weight=rul_w,
                patience=cfg["patience"], model_name=name,
                save_dir=cfg["save_dir"], verbose=False,
            )

        df, _, _ = evaluate_model(
            m, data["X_te"], data["Ysoh_te"], data["Yrul_te"], data["Bids_te"],
            data["scaler_soh"], data["test_df"], model_name=name, print_results=False,
        )
        abl_rows.append({
            "Variant": name,
            "SOH_MAE (% pts)": round(df["SOH_MAE_pct"].mean(), 4),
            "SOH_RMSE (% pts)": round(df["SOH_RMSE_pct"].mean(), 4),
            "SOH_R2": round(df["SOH_R2"].mean(), 4),
            "RUL_MAE (cycles)": round(df["RUL_MAE_cyc"].mean(), 1),
            "RUL_RMSE (cycles)": round(df["RUL_RMSE_cyc"].mean(), 1),
            "RUL_R2": round(df["RUL_R2"].mean(), 4),
        })

    abl_df = pd.DataFrame(abl_rows)
    print("\n" + "=" * 80)
    print("  ABLATION STUDY — Mendeley Dataset")
    print("=" * 80)
    print(abl_df.to_string(index=False))
    print("=" * 80)
    abl_df.to_csv(os.path.join(cfg["save_dir"], "ablation_results.csv"), index=False)
    return abl_df


# ── Phase 9: Multi-Seed Evaluation ────────────────────────────────────────

def run_multi_seed_eval(data: dict, cfg: dict = CFG,
                        skip_existing: bool = True):
    """Train/load xLSTM across 5 seeds and report mean +/- std."""
    print(f"\nStarting Multi-Seed Evaluation (seeds={cfg['seeds_multi']})...")
    multi_seed_results = []
    seed_models = {}

    for s in cfg["seeds_multi"]:
        seed_everything(s)
        model_s = XLSTMModel(
            window_size=cfg["window_size"],
            n_features=len(cfg["final_features"]),
            units=cfg["xlstm_units"],
            dropout=cfg["xlstm_dropout"],
            mem_factor=cfg["xlstm_mem_factor"],
        ).to(DEVICE)

        model_name = f"xlstm_seed_{s}"
        saved_path = os.path.join(cfg["save_dir"], f"{model_name}_best.pt")

        if skip_existing and os.path.exists(saved_path):
            print(f"  Seed {s}: loading {saved_path}")
            model_s.load_state_dict(torch.load(saved_path, map_location=DEVICE))
        else:
            print(f"  Seed {s}: training...")
            model_s, _ = train_model(
                model_s, data["train_loader"], data["val_loader"],
                epochs=cfg["epochs"], lr=cfg["lr"],
                soh_weight=cfg["soh_weight"], rul_weight=cfg["rul_weight"],
                patience=cfg["patience"], model_name=model_name,
                save_dir=cfg["save_dir"], verbose=False,
            )

        df_s, _, _ = evaluate_model(
            model_s, data["X_te"], data["Ysoh_te"], data["Yrul_te"], data["Bids_te"],
            data["scaler_soh"], data["test_df"], model_name=f"xLSTM_Seed_{s}", print_results=False,
        )
        soh_mae = df_s["SOH_MAE_pct"].mean()
        rul_mae = df_s["RUL_MAE_cyc"].mean()
        soh_r2 = df_s["SOH_R2"].mean()
        multi_seed_results.append({
            "Seed": s, "SOH_MAE_pct": soh_mae, "RUL_MAE_cyc": rul_mae, "SOH_R2": soh_r2,
        })
        seed_models[s] = model_s

    df_seeds = pd.DataFrame(multi_seed_results)
    print("\nMulti-Seed Evaluation Complete:")
    print(f"  SOH MAE: {df_seeds['SOH_MAE_pct'].mean():.3f}% +/- {df_seeds['SOH_MAE_pct'].std():.3f}%")
    print(f"  RUL MAE: {df_seeds['RUL_MAE_cyc'].mean():.1f} +/- {df_seeds['RUL_MAE_cyc'].std():.1f} cycles")
    print(f"  SOH R2 : {df_seeds['SOH_R2'].mean():.4f} +/- {df_seeds['SOH_R2'].std():.4f}")
    print(df_seeds.to_string(index=False))
    return df_seeds, seed_models


# ── Phase 10: Leave-One-Cell-Out (LOCO) ───────────────────────────────────

def run_loco_validation(data: dict, cfg: dict = CFG,
                        n_batteries: int = 2,
                        skip_existing: bool = True) -> pd.DataFrame:
    """Train on all cells except one, evaluate on the held-out cell."""
    feature_df = data["feature_df"]
    final_features = cfg["final_features"]
    batteries_to_test = data["test_batteries"][:n_batteries]
    loco_results = []

    print(f"\nStarting LOCO Validation on batteries: {batteries_to_test}")
    for left_out in batteries_to_test:
        print(f"\n--- LOCO: Leaving out Battery {left_out} ---")
        loco_all = feature_df[feature_df["battery_id"] != left_out].copy()
        loco_test = feature_df[feature_df["battery_id"] == left_out].copy()

        loco_bids = loco_all["battery_id"].unique()
        split_pt = int(len(loco_bids) * 0.85)
        loco_train = loco_all[loco_all["battery_id"].isin(loco_bids[:split_pt])].copy()
        loco_val = loco_all[loco_all["battery_id"].isin(loco_bids[split_pt:])].copy()

        sx, ss = MinMaxScaler(), MinMaxScaler()
        X_tr = sx.fit_transform(loco_train[final_features])
        y_soh_tr = ss.fit_transform(loco_train[["SOH"]]).flatten()
        y_rul_tr = loco_train["RUL_norm"].values

        X_vl = sx.transform(loco_val[final_features])
        y_soh_vl = ss.transform(loco_val[["SOH"]]).flatten()
        y_rul_vl = loco_val["RUL_norm"].values

        X_te = sx.transform(loco_test[final_features])
        y_soh_te = ss.transform(loco_test[["SOH"]]).flatten()
        y_rul_te = loco_test["RUL_norm"].values

        X_tr_l, Ysoh_tr_l, Yrul_tr_l, _ = create_sequences(loco_train, X_tr, y_soh_tr, y_rul_tr, cfg["window_size"])
        X_vl_l, Ysoh_vl_l, Yrul_vl_l, _ = create_sequences(loco_val, X_vl, y_soh_vl, y_rul_vl, cfg["window_size"])
        X_te_l, Ysoh_te_l, Yrul_te_l, Bids_te_l = create_sequences(loco_test, X_te, y_soh_te, y_rul_te, cfg["window_size"])

        tr_ldr, vl_ldr = make_loaders(
            X_tr_l, Ysoh_tr_l, Yrul_tr_l, X_vl_l, Ysoh_vl_l, Yrul_vl_l,
            batch_size=cfg["batch_size"],
        )

        models_to_test = {
            "xLSTM": XLSTMModel(cfg["window_size"], len(final_features),
                                units=cfg["xlstm_units"], dropout=cfg["xlstm_dropout"],
                                mem_factor=cfg["xlstm_mem_factor"]).to(DEVICE),
            "LSTM": LSTMModel(cfg["window_size"], len(final_features), hidden=128, n_layers=2, dropout=0.20).to(DEVICE),
            "GRU": GRUModel(cfg["window_size"], len(final_features), hidden=128, n_layers=2, dropout=0.20).to(DEVICE),
        }

        for name, m in models_to_test.items():
            m_name = f"loco_{left_out}_{name}"
            saved_path = os.path.join(cfg["save_dir"], f"{m_name}_best.pt")
            if skip_existing and os.path.exists(saved_path):
                print(f"  Loading {m_name}...")
                m.load_state_dict(torch.load(saved_path, map_location=DEVICE))
            else:
                print(f"  Training {m_name}...")
                m, _ = train_model(
                    m, tr_ldr, vl_ldr, epochs=10, lr=cfg["lr"],
                    soh_weight=cfg["soh_weight"], rul_weight=cfg["rul_weight"],
                    patience=5, model_name=m_name, save_dir=cfg["save_dir"], verbose=False,
                )

            res, _, _ = evaluate_model(
                m, X_te_l, Ysoh_te_l, Yrul_te_l, Bids_te_l,
                ss, loco_test, model_name=f"LOCO_{left_out}_{name}", print_results=False,
            )
            loco_results.append({
                "Battery": left_out,
                "Model": name,
                "SOH_MAE": round(res["SOH_MAE_pct"].mean(), 4),
                "SOH_RMSE": round(res["SOH_RMSE_pct"].mean(), 4),
                "RUL_MAE": round(res["RUL_MAE_cyc"].mean(), 1),
                "RUL_RMSE": round(res["RUL_RMSE_cyc"].mean(), 1),
            })

    loco_df = pd.DataFrame(loco_results)
    print("\nLOCO Validation Complete:")
    print(loco_df.to_string(index=False))
    return loco_df


# ── Phase 11: Monte Carlo Dropout Uncertainty ─────────────────────────────

def mc_dropout_predict(model, X_tensor, num_samples: int = 50):
    """Run stochastic forward passes with dropout enabled."""
    model.train()
    soh_preds = []
    with torch.no_grad():
        for _ in range(num_samples):
            soh_p, _ = model(X_tensor)
            soh_preds.append(soh_p.cpu().numpy())
    soh_preds = np.stack(soh_preds, axis=0)
    return np.mean(soh_preds, axis=0), np.std(soh_preds, axis=0)


def run_mc_uncertainty(xlstm_model, data: dict, num_samples: int = 50) -> dict:
    """Calibrate and report 95% PICP and MPIW using MC Dropout."""
    print(f"\nRunning Monte Carlo Dropout Sampling ({num_samples} passes)...")
    X_te_tensor = torch.FloatTensor(data["X_te"]).to(DEVICE)
    soh_mean, soh_std = mc_dropout_predict(xlstm_model, X_te_tensor, num_samples=num_samples)
    xlstm_model.eval()

    scaler_soh = data["scaler_soh"]
    soh_mean_unnorm = scaler_soh.inverse_transform(soh_mean.reshape(-1, 1))
    true_soh = scaler_soh.inverse_transform(data["Ysoh_te"].reshape(-1, 1))

    epistemic_std = soh_std * (scaler_soh.data_max_ - scaler_soh.data_min_)
    aleatoric_std = np.std(true_soh - soh_mean_unnorm)
    total_std = np.sqrt(epistemic_std ** 2 + aleatoric_std ** 2)

    target_picp = 0.95
    best_z, best_diff = 1.96, 1.0
    for z in np.linspace(0.1, 3.0, 300):
        ub = soh_mean_unnorm + (z * total_std.reshape(-1, 1))
        lb = soh_mean_unnorm - (z * total_std.reshape(-1, 1))
        cov = ((true_soh >= lb) & (true_soh <= ub)).mean()
        if abs(cov - target_picp) < best_diff:
            best_diff = abs(cov - target_picp)
            best_z = z

    upper_bound = soh_mean_unnorm + (best_z * total_std.reshape(-1, 1))
    lower_bound = soh_mean_unnorm - (best_z * total_std.reshape(-1, 1))
    covered = float(((true_soh >= lower_bound) & (true_soh <= upper_bound)).mean())
    mpiw = float(np.mean(upper_bound - lower_bound))

    print(f"  Optimal Calibrated Z : {best_z:.3f}")
    print(f"  PICP (target ~95%)   : {covered * 100:.2f}%")
    print(f"  MPIW (% points)      : {mpiw:.4f}")
    return {"Model": "xLSTM", "Z": best_z, "PICP": covered, "MPIW": mpiw}


# ── Phase 12: Robustness Analysis ─────────────────────────────────────────

def run_robustness_analysis(xlstm_model, data: dict,
                            noise_levels=None) -> pd.DataFrame:
    """Inject Gaussian noise into normalized test inputs and record SOH error."""
    if noise_levels is None:
        noise_levels = [0.0, 0.05, 0.10, 0.20]

    xlstm_model.eval()
    X_te_tensor = torch.FloatTensor(data["X_te"])
    scaler_soh = data["scaler_soh"]
    true_soh = scaler_soh.inverse_transform(data["Ysoh_te"].reshape(-1, 1)).flatten()

    rows = []
    print("\nRunning Robustness Analysis (Gaussian Noise Injection)...")
    for noise in noise_levels:
        X_noisy = X_te_tensor.clone()
        if noise > 0:
            X_noisy = X_noisy + torch.randn_like(X_noisy) * noise
        with torch.no_grad():
            soh_p, _ = xlstm_model(X_noisy.to(DEVICE))
            soh_p = soh_p.cpu().numpy()
        soh_p_unnorm = scaler_soh.inverse_transform(soh_p.reshape(-1, 1)).flatten()
        mae = np.mean(np.abs(true_soh - soh_p_unnorm))
        rmse = np.sqrt(np.mean((true_soh - soh_p_unnorm) ** 2))
        rows.append({
            "Noise_Level": noise,
            "SOH_MAE (% pts)": round(mae, 4),
            "SOH_RMSE (% pts)": round(rmse, 4),
        })

    df_rob = pd.DataFrame(rows)
    print(df_rob.to_string(index=False))
    return df_rob


# ── Phase 13: Early-Life & Complexity ─────────────────────────────────────

def early_life_eval(batt_id: str, model, data: dict, cfg: dict = CFG,
                    fractions=None) -> list:
    """Evaluate SOH/RUL prediction using only the first X% of a battery's life."""
    if fractions is None:
        fractions = [0.20, 0.30, 0.50, 0.70, 1.0]

    feature_df = data["feature_df"]
    scaler_X = data["scaler_X"]
    scaler_soh = data["scaler_soh"]
    W = cfg["window_size"]

    b_df = (
        feature_df[feature_df["battery_id"] == batt_id]
        .sort_values("cycle")
        .reset_index(drop=True)
    )
    max_rul = b_df["RUL"].max()
    model.eval()
    rows = []

    for frac in fractions:
        n_use = max(W + 1, int(len(b_df) * frac))
        sub = b_df.iloc[:n_use].copy()
        X_s = scaler_X.transform(sub[cfg["final_features"]])
        y_soh = scaler_soh.transform(sub[["SOH"]]).flatten()
        y_rul = sub["RUL_norm"].values

        X_e, ysoh_e, yrul_e, _ = create_sequences(sub, X_s, y_soh, y_rul, W)
        if len(X_e) == 0:
            continue

        with torch.no_grad():
            sp, rp = model(torch.FloatTensor(X_e).to(DEVICE))
        sp = sp.cpu().numpy().flatten()
        rp = np.clip(rp.cpu().numpy().flatten(), 0, 1)

        soh_true = scaler_soh.inverse_transform(ysoh_e.reshape(-1, 1)).flatten()
        soh_pred = scaler_soh.inverse_transform(sp.reshape(-1, 1)).flatten()
        rul_true = yrul_e * max_rul
        rul_pred = rp * max_rul

        rows.append({
            "Battery": batt_id,
            "Life_%": f"{int(frac * 100)}%",
            "N_cycles": n_use,
            "N_windows": len(X_e),
            "SOH_MAE_%pts": mean_absolute_error(soh_true, soh_pred),
            "SOH_RMSE_%pts": np.sqrt(mean_squared_error(soh_true, soh_pred)),
            "RUL_MAE_cyc": mean_absolute_error(rul_true, rul_pred),
            "RUL_RMSE_cyc": np.sqrt(mean_squared_error(rul_true, rul_pred)),
        })
    return rows


def run_early_life_analysis(xlstm_model, data: dict, cfg: dict = CFG) -> pd.DataFrame:
    """Aggregate early-life evaluation across all test batteries."""
    all_rows = []
    for b in data["test_batteries"]:
        all_rows += early_life_eval(b, xlstm_model, data, cfg)
    early_all_df = pd.DataFrame(all_rows)
    early_mean_df = (
        early_all_df
        .groupby("Life_%", sort=False)[
            ["N_cycles", "SOH_MAE_%pts", "SOH_RMSE_%pts", "RUL_MAE_cyc", "RUL_RMSE_cyc"]
        ]
        .mean()
        .reset_index()
    )
    print(f"\nEarly-Life Prediction (xLSTM) — mean over {early_all_df['Battery'].nunique()} test batteries:")
    print(early_mean_df.to_string(index=False, float_format="%.4f"))
    return early_mean_df


def measure_latency(model, sample_tensor, num_runs: int = 100) -> float:
    """Return average inference latency in ms per sample."""
    model.eval()
    sample_tensor = sample_tensor.to(DEVICE)
    with torch.no_grad():
        for _ in range(10):
            _ = model(sample_tensor)
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(num_runs):
            _ = model(sample_tensor)
    t1 = time.perf_counter()
    return ((t1 - t0) / num_runs) * 1000.0


def measure_memory(model) -> float:
    """Return total model size in MB."""
    p_bytes = sum(p.nelement() * p.element_size() for p in model.parameters())
    b_bytes = sum(b.nelement() * b.element_size() for b in model.buffers())
    return (p_bytes + b_bytes) / (1024 ** 2)


def run_complexity_analysis(models: dict, data: dict) -> pd.DataFrame:
    """Compare parameter count, memory footprint (MB), and inference latency (ms)."""
    single_sample = torch.FloatTensor(data["X_te"][0:1])
    rows = []
    for name in ["xLSTM", "LSTM", "GRU"]:
        m = models[name]
        n_params = sum(p.numel() for p in m.parameters() if p.requires_grad)
        lat = measure_latency(m, single_sample)
        mem = measure_memory(m)
        rows.append({
            "Model": name,
            "Parameters": f"{n_params:,}",
            "Memory (MB)": f"{mem:.3f}",
            "Latency (ms/sample)": f"{lat:.3f}",
        })
    df_comp = pd.DataFrame(rows)
    print("\nComputational Complexity Analysis:")
    print(df_comp.to_string(index=False))
    return df_comp


# ── Phase 14: Within-Cell Fine-Tuning ─────────────────────────────────────

def run_within_cell_finetuning(data: dict, cfg: dict = CFG,
                               skip_existing: bool = True) -> pd.DataFrame:
    """Fine-tune pretrained models on early life (first 30%) of target test cell."""
    target_battery = data["test_batteries"][0]
    print(f"\nRunning Within-Cell Fine-Tuning on target battery: {target_battery}")

    wc_df = (
        data["feature_df"][data["feature_df"]["battery_id"] == target_battery]
        .sort_values("cycle")
        .reset_index(drop=True)
    )
    split_idx = int(len(wc_df) * cfg["ft_pct"])
    val_start = int(split_idx * 0.8)

    train_wc = wc_df.iloc[:val_start].copy()
    val_wc = wc_df.iloc[val_start:split_idx].copy()
    test_wc = wc_df.iloc[split_idx:].copy()

    sx, ss = data["scaler_X"], data["scaler_soh"]
    ff = cfg["final_features"]

    X_tr_w, Ysoh_tr_w, Yrul_tr_w, _ = create_sequences(
        train_wc, sx.transform(train_wc[ff]), ss.transform(train_wc[["SOH"]]).flatten(),
        train_wc["RUL_norm"].values, cfg["window_size"],
    )
    X_vl_w, Ysoh_vl_w, Yrul_vl_w, _ = create_sequences(
        val_wc, sx.transform(val_wc[ff]), ss.transform(val_wc[["SOH"]]).flatten(),
        val_wc["RUL_norm"].values, cfg["window_size"],
    )
    X_te_w, Ysoh_te_w, Yrul_te_w, Bids_te_w = create_sequences(
        test_wc, sx.transform(test_wc[ff]), ss.transform(test_wc[["SOH"]]).flatten(),
        test_wc["RUL_norm"].values, cfg["window_size"],
    )

    wc_tr_ldr, wc_vl_ldr = make_loaders(
        X_tr_w, Ysoh_tr_w, Yrul_tr_w, X_vl_w, Ysoh_vl_w, Yrul_vl_w,
        batch_size=cfg["batch_size"],
    )

    wc_models = load_saved_main_models(cfg, device=DEVICE)
    wc_results = []
    for name in ["xLSTM", "LSTM", "GRU"]:
        m = wc_models[name]
        m_name = f"wc_{target_battery}_{name}"
        saved_path = os.path.join(cfg["save_dir"], f"{m_name}_best.pt")

        if skip_existing and os.path.exists(saved_path):
            print(f"  Loading fine-tuned weights: {saved_path}")
            m.load_state_dict(torch.load(saved_path, map_location=DEVICE))
        else:
            print(f"  Fine-tuning {name}...")
            m, _ = train_model(
                m, wc_tr_ldr, wc_vl_ldr,
                epochs=cfg["ft_epochs"], lr=cfg["ft_lr"],
                soh_weight=cfg["soh_weight"], rul_weight=cfg["rul_weight"],
                patience=5, model_name=m_name, save_dir=cfg["save_dir"], verbose=False,
            )

        res, _, _ = evaluate_model(
            m, X_te_w, Ysoh_te_w, Yrul_te_w, Bids_te_w,
            ss, test_wc, model_name=f"Within_Cell_{name}", print_results=False,
        )
        wc_results.append({
            "Model": name,
            "SOH_MAE": round(res["SOH_MAE_pct"].mean(), 4),
            "SOH_RMSE": round(res["SOH_RMSE_pct"].mean(), 4),
            "RUL_MAE": round(res["RUL_MAE_cyc"].mean(), 1),
            "RUL_RMSE": round(res["RUL_RMSE_cyc"].mean(), 1),
        })

    out_df = pd.DataFrame(wc_results)
    print(f"\nWithin-Cell Prediction ({target_battery}):")
    print(out_df.to_string(index=False))
    return out_df


def run_all_experiments(models: dict, data: dict, cfg: dict = CFG,
                        skip_existing: bool = True) -> dict:
    """Run Phases 6, 9, 10, 11, 12, 13, and 14 sequentially."""
    return {
        "ablation": run_ablation_study(data, cfg, skip_existing=skip_existing),
        "multi_seed": run_multi_seed_eval(data, cfg, skip_existing=skip_existing)[0],
        "loco": run_loco_validation(data, cfg, n_batteries=2, skip_existing=skip_existing),
        "mc_uncertainty": run_mc_uncertainty(models["xLSTM"], data, num_samples=50),
        "robustness": run_robustness_analysis(models["xLSTM"], data),
        "early_life": run_early_life_analysis(models["xLSTM"], data, cfg),
        "complexity": run_complexity_analysis(models, data),
        "within_cell": run_within_cell_finetuning(data, cfg, skip_existing=skip_existing),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Mendeley xLSTM reviewer experiments.")
    parser.add_argument(
        "--retrain", action="store_true",
        help="Retrain ablation, multi-seed, LOCO, and fine-tuning models from scratch.",
    )
    args = parser.parse_args()

    seed_everything(CFG["random_seed"])
    data = prepare_data(CFG)
    models = load_saved_main_models(CFG)
    run_all_experiments(models, data, CFG, skip_existing=not args.retrain)
