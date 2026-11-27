"""
testing.py — Phase 3-B, 4-C, 5-C, 7, 8: Evaluation & Results Tables.

Handles:
- Loading saved checkpoints for xLSTM, LSTM, and GRU.
- Per-battery and aggregate evaluation (`evaluate_model`) across SOH (% pts) and RUL (cycles).
- Saving individual result CSVs (`xlstm_results.csv`, `lstm_results.csv`, `gru_results.csv`).
- Building and saving `model_comparison.csv`, `hyperparameter_table.csv`, and `FINAL_RESULTS_TABLE.csv`.
"""

import os
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch.utils.data import DataLoader, TensorDataset

from config import CFG, DEVICE, seed_everything
from models import build_main_models, count_parameters
from preprocessing import prepare_data


def evaluate_model(model, X_te, Ysoh_te, Yrul_te, Bids_te,
                   scaler_soh, test_df: pd.DataFrame, model_name: str = "Model",
                   batch_size: int = 512, print_results: bool = True,
                   device: torch.device = DEVICE):
    """
    Comprehensive per-battery evaluation function.
    Reports:
      - SOH: MAE, RMSE, MAPE, R2 (normalized 0-1 and actual % points)
      - RUL: MAE, RMSE, R2 (normalized 0-1 and absolute cycles)
    """
    model.eval()
    X_t = torch.FloatTensor(X_te)

    all_soh_pred, all_rul_pred = [], []
    loader = DataLoader(TensorDataset(X_t), batch_size=batch_size, shuffle=False)
    with torch.no_grad():
        for (xb,) in loader:
            xb = xb.to(device)
            sp, rp = model(xb)
            all_soh_pred.append(sp.cpu().numpy())
            all_rul_pred.append(rp.cpu().numpy())

    pred_soh_norm = np.concatenate(all_soh_pred).flatten()
    pred_rul_norm = np.concatenate(all_rul_pred).flatten()
    true_soh_norm = Ysoh_te
    true_rul_norm = Yrul_te

    pred_soh_pct = scaler_soh.inverse_transform(pred_soh_norm.reshape(-1, 1)).flatten()
    true_soh_pct = scaler_soh.inverse_transform(true_soh_norm.reshape(-1, 1)).flatten()

    results_per_battery = []
    unique_batts = np.unique(Bids_te)

    for batt in unique_batts:
        mask = Bids_te == batt
        if mask.sum() < 2:
            continue

        ts = true_soh_norm[mask]
        ps = pred_soh_norm[mask]
        tsp = true_soh_pct[mask]
        psp = pred_soh_pct[mask]
        tr = true_rul_norm[mask]
        pr = pred_rul_norm[mask]

        batt_rul_abs = test_df[test_df["battery_id"] == batt]["RUL"].values
        n_cycles = len(batt_rul_abs)
        max_rul = batt_rul_abs.max() if n_cycles > 0 else 1

        true_rul_cyc = tr * max_rul
        pred_rul_cyc = np.clip(pr, 0, 1) * max_rul

        eps = 1e-6
        mape = np.mean(np.abs((tsp - psp) / (tsp + eps))) * 100

        results_per_battery.append({
            "Battery": batt,
            "n_samples": int(mask.sum()),
            "SOH_MAE_norm": mean_absolute_error(ts, ps),
            "SOH_RMSE_norm": np.sqrt(mean_squared_error(ts, ps)),
            "SOH_R2": r2_score(ts, ps),
            "SOH_MAE_pct": mean_absolute_error(tsp, psp),
            "SOH_RMSE_pct": np.sqrt(mean_squared_error(tsp, psp)),
            "SOH_MAPE_pct": mape,
            "RUL_MAE_norm": mean_absolute_error(tr, pr),
            "RUL_RMSE_norm": np.sqrt(mean_squared_error(tr, pr)),
            "RUL_R2": r2_score(tr, pr) if tr.std() > 0 else 0.0,
            "RUL_MAE_cyc": mean_absolute_error(true_rul_cyc, pred_rul_cyc),
            "RUL_RMSE_cyc": np.sqrt(mean_squared_error(true_rul_cyc, pred_rul_cyc)),
        })

    df_res = pd.DataFrame(results_per_battery)

    if print_results:
        print("=" * 80)
        print(f"  {model_name} — Per-Battery Results ({len(df_res)} batteries)")
        print("=" * 80)
        cols = [
            "Battery", "SOH_MAE_pct", "SOH_RMSE_pct", "SOH_MAPE_pct",
            "SOH_R2", "RUL_MAE_cyc", "RUL_RMSE_cyc", "RUL_R2",
        ]
        print(df_res[cols].to_string(index=False, float_format="%.4f"))
        print("-" * 80)
        print(f"  AGGREGATE MEAN across {len(df_res)} batteries:")
        print(f"    SOH MAE   : {df_res['SOH_MAE_pct'].mean():.4f} % points")
        print(f"    SOH RMSE  : {df_res['SOH_RMSE_pct'].mean():.4f} % points")
        print(f"    SOH MAPE  : {df_res['SOH_MAPE_pct'].mean():.4f} %")
        print(f"    SOH R2    : {df_res['SOH_R2'].mean():.4f}")
        print(f"    RUL MAE   : {df_res['RUL_MAE_cyc'].mean():.1f} cycles")
        print(f"    RUL RMSE  : {df_res['RUL_RMSE_cyc'].mean():.1f} cycles")
        print(f"    RUL R2    : {df_res['RUL_R2'].mean():.4f}")
        print("=" * 80)

    return df_res, pred_soh_norm, pred_rul_norm


def load_saved_main_models(cfg: dict = CFG, device: torch.device = DEVICE) -> dict:
    """Instantiate xLSTM, LSTM, GRU and load best saved weights from cfg['save_dir']."""
    models = build_main_models(cfg, device=device)
    file_map = {"xLSTM": "xlstm_best.pt", "LSTM": "lstm_best.pt", "GRU": "gru_best.pt"}
    for name, fname in file_map.items():
        fpath = os.path.join(cfg["save_dir"], fname)
        if not os.path.exists(fpath):
            raise FileNotFoundError(f"Saved weights not found: {fpath}. Run training.py first.")
        models[name].load_state_dict(torch.load(fpath, map_location=device))
        models[name].eval()
    print("xLSTM, LSTM, and GRU weights loaded successfully.")
    return models


def summary_row(df: pd.DataFrame, model_name: str) -> dict:
    """Format aggregate metrics row for comparison table."""
    return {
        "Model": model_name,
        "SOH_MAE (% pts)": f"{df['SOH_MAE_pct'].mean():.4f}",
        "SOH_RMSE (% pts)": f"{df['SOH_RMSE_pct'].mean():.4f}",
        "SOH_MAPE (%)": f"{df['SOH_MAPE_pct'].mean():.4f}",
        "SOH_R2": f"{df['SOH_R2'].mean():.4f}",
        "RUL_MAE (cycles)": f"{df['RUL_MAE_cyc'].mean():.1f}",
        "RUL_RMSE (cycles)": f"{df['RUL_RMSE_cyc'].mean():.1f}",
        "RUL_R2": f"{df['RUL_R2'].mean():.4f}",
    }


def build_hyperparameter_table(models: dict, data: dict, cfg: dict = CFG,
                               save_csv: bool = True) -> pd.DataFrame:
    """Generate and save architecture & hyperparameter summary table (Phase 7)."""
    n_params_xlstm = count_parameters(models["xLSTM"])
    n_params_lstm = count_parameters(models["LSTM"])
    n_params_gru = count_parameters(models["GRU"])

    hyper_table = pd.DataFrame({
        "Hyperparameter / Setting": [
            "--- xLSTM Architecture ---",
            "mLSTM hidden units (d)",
            "mLSTM memory dim (m = d/4)",
            "sLSTM hidden units",
            "Shared dense units",
            "Dropout rate",
            "Activation (dense)",
            "Normalization",
            "Trainable parameters",
            "--- Training ---",
            "Optimizer",
            "Learning rate",
            "LR scheduler",
            "Batch size",
            "Max epochs",
            "Early stopping patience",
            "SOH loss weight (lambda_1)",
            "RUL loss weight (lambda_2)",
            "Loss function",
            "Gradient clipping",
            "--- Data Pipeline ---",
            "Window size (T)",
            "Input features (F)",
            "Train/Val/Test batteries",
            "Feature normalization",
            "RUL normalization",
            "EOL threshold",
            "--- Baseline Configurations ---",
            "LSTM: hidden / layers / params",
            "GRU:  hidden / layers / params",
        ],
        "Value": [
            "",
            str(cfg["xlstm_units"]),
            str(cfg["xlstm_units"] // cfg["xlstm_mem_factor"]),
            str(cfg["xlstm_units"] // 2),
            "32",
            str(cfg["xlstm_dropout"]),
            "GELU",
            "LayerNorm after each block",
            f"{n_params_xlstm:,}",
            "",
            "Adam (beta_1=0.9, beta_2=0.999)",
            str(cfg["lr"]),
            "ReduceLROnPlateau (factor=0.5, pat=5)",
            str(cfg["batch_size"]),
            str(cfg["epochs"]),
            str(cfg["patience"]),
            str(cfg["soh_weight"]),
            str(cfg["rul_weight"]),
            "Weighted MSE",
            "max_norm = 1.0",
            "",
            str(cfg["window_size"]),
            str(len(cfg["final_features"])),
            f"{len(data['train_batteries'])} / {len(data['val_batteries'])} / {len(data['test_batteries'])}",
            "Min-Max (fit on train only)",
            "Per-battery: x / max_RUL -> [0,1]",
            "80% of initial capacity",
            "",
            f"128 / 2 / {n_params_lstm:,}",
            f"128 / 2 / {n_params_gru:,}",
        ],
    })

    print("=" * 65)
    print("  ARCHITECTURE & HYPERPARAMETER TABLE — Mendeley Dataset")
    print("=" * 65)
    for _, row in hyper_table.iterrows():
        if row["Value"] == "":
            print(f"  {row['Hyperparameter / Setting']}")
        else:
            print(f"    {row['Hyperparameter / Setting']:<38}: {row['Value']}")
    print("=" * 65)

    if save_csv:
        out = os.path.join(cfg["save_dir"], "hyperparameter_table.csv")
        hyper_table.to_csv(out, index=False)
        print(f"Hyperparameter table saved to {out}")
    return hyper_table


def evaluate_all_main_models(models: dict, data: dict, cfg: dict = CFG,
                             print_per_battery: bool = True,
                             save_csv: bool = True):
    """Evaluate xLSTM, LSTM, GRU on the held-out test set and build summary tables."""
    results_dfs = {}
    predictions = {}

    csv_names = {"xLSTM": "xlstm_results.csv", "LSTM": "lstm_results.csv", "GRU": "gru_results.csv"}

    for name in ["xLSTM", "LSTM", "GRU"]:
        df_res, p_soh, p_rul = evaluate_model(
            model=models[name],
            X_te=data["X_te"],
            Ysoh_te=data["Ysoh_te"],
            Yrul_te=data["Yrul_te"],
            Bids_te=data["Bids_te"],
            scaler_soh=data["scaler_soh"],
            test_df=data["test_df"],
            model_name=name,
            print_results=print_per_battery,
        )
        results_dfs[name] = df_res
        predictions[name] = (p_soh, p_rul)
        if save_csv:
            df_res.to_csv(os.path.join(cfg["save_dir"], csv_names[name]), index=False)

    # Model Comparison (Phase 5-C)
    comparison = pd.DataFrame([
        summary_row(results_dfs["xLSTM"], "xLSTM (ours)"),
        summary_row(results_dfs["LSTM"], "LSTM"),
        summary_row(results_dfs["GRU"], "GRU"),
    ])
    print("\n" + "=" * 80)
    print("  MODEL COMPARISON — Mendeley Dataset (Averaged across test batteries)")
    print("=" * 80)
    print(comparison.to_string(index=False))
    print("=" * 80)
    if save_csv:
        comparison.to_csv(os.path.join(cfg["save_dir"], "model_comparison.csv"), index=False)

    # Consolidated Final Results Table (Phase 8)
    final_rows = []
    for label, key in [("xLSTM (ours)", "xLSTM"), ("LSTM", "LSTM"), ("GRU", "GRU")]:
        df = results_dfs[key]
        final_rows.append({
            "Model": label,
            "SOH MAE (%pts)": f"{df['SOH_MAE_pct'].mean():.4f}",
            "SOH RMSE (%pts)": f"{df['SOH_RMSE_pct'].mean():.4f}",
            "SOH R2": f"{df['SOH_R2'].mean():.4f}",
            "RUL MAE (cyc)": f"{df['RUL_MAE_cyc'].mean():.1f}",
            "RUL RMSE (cyc)": f"{df['RUL_RMSE_cyc'].mean():.1f}",
            "RUL R2": f"{df['RUL_R2'].mean():.4f}",
        })
    final_df = pd.DataFrame(final_rows)
    if save_csv:
        final_df.to_csv(os.path.join(cfg["save_dir"], "FINAL_RESULTS_TABLE.csv"), index=False)

    build_hyperparameter_table(models, data, cfg, save_csv=save_csv)

    return results_dfs, predictions, comparison, final_df


if __name__ == "__main__":
    seed_everything(CFG["random_seed"])
    data = prepare_data(CFG)
    models = load_saved_main_models(CFG)
    evaluate_all_main_models(models, data, CFG)
