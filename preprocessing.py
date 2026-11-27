"""
preprocessing.py — Phase 1: Data Loading, Feature Engineering & Leakage-Free Splits.

Handles:
1. Loading raw .pkl battery files (when pre-extracted CSV does not exist).
2. Extracting 7 degradation-informed features per discharge cycle.
3. Battery-wise Train / Validation / Test split (zero overlap).
4. Fitting MinMaxScaler on training batteries only (no train-test leakage).
5. Creating within-battery sliding-window sequences and PyTorch DataLoaders.
"""

import os
import pickle
import random
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, TensorDataset

from config import CFG, seed_everything


def load_all_batteries(folder_path: str = CFG["data_dir"]) -> dict:
    """
    Load all .pkl files from the Mendeley dataset folder.
    Each file contains one battery: {'battery_id': {'rul': ..., 'dq': ..., 'data': ...}}.
    """
    batteries = {}
    for fname in sorted(os.listdir(folder_path)):
        if not fname.endswith(".pkl"):
            continue
        fpath = os.path.join(folder_path, fname)
        with open(fpath, "rb") as f:
            raw = pickle.load(f)
        batt_key = list(raw.keys())[0]
        batt_data = raw[batt_key]
        if all(k in batt_data for k in ["rul", "dq", "data"]):
            batteries[batt_key] = batt_data
    print(f"Loaded {len(batteries)} batteries from {folder_path}")
    return batteries


def extract_features_battery(battery_key: str, battery: dict) -> pd.DataFrame:
    """
    Extract 7 degradation-informed features per discharge cycle for a single cell.

    Features:
      F1  - Variance of discharge current
      F3  - Median terminal voltage
      F5  - Voltage slope (50s - 500s)
      F7  - Voltage slope (50s - 1500s)
      F8  - Maximum discharge capacity
      F10 - Mean discharge capacity
      F11 - Total discharge time (s)
    """
    features = []
    initial_cap = None

    for cycle_num in sorted(battery["data"].keys()):
        try:
            cyc_df = battery["data"][cycle_num]
            cyc_df = cyc_df[cyc_df["Status"].str.contains("discharge", case=False)].copy()
            if len(cyc_df) < 10:
                continue

            cyc_df = cyc_df.sort_values("Time (s)").reset_index(drop=True)
            voltage = cyc_df["Voltage (V)"].values
            current = cyc_df["Current (mA)"].values
            capacity = cyc_df["Capacity (mAh)"].values
            time_arr = cyc_df["Time (s)"].values
            time_norm = time_arr - time_arr[0]

            valid = capacity >= 0
            capacity = capacity[valid]
            voltage = voltage[valid]
            current = current[valid]
            time_norm = time_norm[valid]

            if len(capacity) < 10:
                continue

            max_cap = float(np.max(capacity))
            if initial_cap is None:
                initial_cap = max_cap
            if initial_cap <= 0:
                continue

            def voltage_slope(t_start, t_end):
                mask = (time_norm >= t_start) & (time_norm <= t_end)
                if mask.sum() < 2:
                    return 0.0
                return float(np.polyfit(time_norm[mask], voltage[mask], 1)[0])

            soh = (max_cap / initial_cap) * 100.0
            rul = float(battery["rul"].get(cycle_num, 0))

            features.append({
                "battery_id": battery_key,
                "cycle": int(cycle_num),
                "F1_var_current": float(np.var(current)),
                "F3_median_voltage": float(np.median(voltage)),
                "F5_slope_0_500": voltage_slope(50, 500),
                "F7_slope_0_1500": voltage_slope(50, 1500),
                "F8_max_capacity": max_cap,
                "F10_mean_capacity": float(np.mean(capacity)),
                "F11_discharge_time": float(time_norm[-1]),
                "SOH": soh,
                "RUL": rul,
            })
        except Exception:
            continue

    return pd.DataFrame(features)


def load_or_extract_features(cfg: dict = CFG, force_extract: bool = False) -> pd.DataFrame:
    """Load pre-extracted features CSV if available; otherwise extract from raw .pkl files."""
    if not force_extract and os.path.exists(cfg["feature_csv"]):
        feature_df = pd.read_csv(cfg["feature_csv"])
        print(f"Loaded pre-extracted features: {feature_df.shape}")
        print(f"   Batteries: {feature_df['battery_id'].nunique()}")
    else:
        all_batteries = load_all_batteries(cfg["data_dir"])
        print("Extracting features from all batteries...")
        all_feats = []
        for bk, bd in all_batteries.items():
            fdf = extract_features_battery(bk, bd)
            if not fdf.empty:
                all_feats.append(fdf)
                print(f"   {bk:6s}: {len(fdf)} cycles")
        feature_df = pd.concat(all_feats, ignore_index=True)
        os.makedirs(os.path.dirname(cfg["feature_csv"]), exist_ok=True)
        feature_df.to_csv(cfg["feature_csv"], index=False)
        print(f"Extraction complete! Saved to {cfg['feature_csv']} | Shape: {feature_df.shape}")

    # Normalize RUL per battery (1 = start of life, 0 = EOL)
    feature_df["RUL_norm"] = feature_df.groupby("battery_id")["RUL"].transform(
        lambda x: x / x.max() if x.max() > 0 else x
    )
    return feature_df


def create_sequences(df: pd.DataFrame, X_scaled: np.ndarray,
                     y_soh: np.ndarray, y_rul: np.ndarray, window: int):
    """
    Create sliding-window sequences WITHIN each battery (no cross-battery leakage).
    Returns: X [N, window, features], y_soh [N], y_rul [N], battery_ids [N]
    """
    Xs, Ysoh, Yrul, Bids = [], [], [], []
    batt_col = df["battery_id"].values
    for batt in df["battery_id"].unique():
        idx = np.where(batt_col == batt)[0]
        for i in range(len(idx) - window):
            seq_idx = idx[i:i + window]
            target_idx = idx[i + window]
            Xs.append(X_scaled[seq_idx])
            Ysoh.append(y_soh[target_idx])
            Yrul.append(y_rul[target_idx])
            Bids.append(batt)
    return np.array(Xs), np.array(Ysoh), np.array(Yrul), np.array(Bids)


def make_loaders(X_tr, Ysoh_tr, Yrul_tr,
                 X_vl, Ysoh_vl, Yrul_vl,
                 batch_size: int = 256):
    """Convert numpy sequence arrays into PyTorch DataLoaders."""
    pin_mem = torch.cuda.is_available()

    train_ds = TensorDataset(
        torch.FloatTensor(X_tr),
        torch.FloatTensor(Ysoh_tr).unsqueeze(1),
        torch.FloatTensor(Yrul_tr).unsqueeze(1),
    )
    val_ds = TensorDataset(
        torch.FloatTensor(X_vl),
        torch.FloatTensor(Ysoh_vl).unsqueeze(1),
        torch.FloatTensor(Yrul_vl).unsqueeze(1),
    )

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=0, pin_memory=pin_mem,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=0, pin_memory=pin_mem,
    )
    return train_loader, val_loader


def prepare_data(cfg: dict = CFG, force_extract: bool = False) -> dict:
    """
    Full leakage-free preprocessing pipeline:
      1. Load/extract cycle-level features.
      2. Split batteries into Train / Val / Test (battery-wise).
      3. Fit MinMaxScaler on Train only, transform Val and Test.
      4. Build within-battery sliding windows and DataLoaders.
    Returns a dict holding all DataFrames, scalers, arrays, and DataLoaders.
    """
    feature_df = load_or_extract_features(cfg, force_extract=force_extract)
    final_features = cfg["final_features"]
    window_size = cfg["window_size"]

    seed_everything(cfg["random_seed"])
    all_batt_ids = sorted(feature_df["battery_id"].unique())
    shuffled = all_batt_ids.copy()
    random.shuffle(shuffled)

    n_train = cfg["n_train_batteries"]
    train_batteries = shuffled[:n_train]
    test_batteries = shuffled[n_train:]

    n_val = max(1, int(len(train_batteries) * cfg["val_fraction"]))
    val_batteries = train_batteries[:n_val]
    train_batteries = train_batteries[n_val:]

    train_df = feature_df[feature_df["battery_id"].isin(train_batteries)].copy()
    val_df = feature_df[feature_df["battery_id"].isin(val_batteries)].copy()
    test_df = feature_df[feature_df["battery_id"].isin(test_batteries)].copy()

    # Fit scalers on TRAIN only (no leakage)
    scaler_X = MinMaxScaler()
    scaler_soh = MinMaxScaler()

    X_train = scaler_X.fit_transform(train_df[final_features])
    X_val = scaler_X.transform(val_df[final_features])
    X_test = scaler_X.transform(test_df[final_features])

    y_soh_train = scaler_soh.fit_transform(train_df[["SOH"]]).flatten()
    y_soh_val = scaler_soh.transform(val_df[["SOH"]]).flatten()
    y_soh_test = scaler_soh.transform(test_df[["SOH"]]).flatten()

    y_rul_train = train_df["RUL_norm"].values
    y_rul_val = val_df["RUL_norm"].values
    y_rul_test = test_df["RUL_norm"].values

    print("Creating sequences (within-battery windows)...")
    X_tr, Ysoh_tr, Yrul_tr, Bids_tr = create_sequences(train_df, X_train, y_soh_train, y_rul_train, window_size)
    X_vl, Ysoh_vl, Yrul_vl, Bids_vl = create_sequences(val_df, X_val, y_soh_val, y_rul_val, window_size)
    X_te, Ysoh_te, Yrul_te, Bids_te = create_sequences(test_df, X_test, y_soh_test, y_rul_test, window_size)

    train_loader, val_loader = make_loaders(
        X_tr, Ysoh_tr, Yrul_tr,
        X_vl, Ysoh_vl, Yrul_vl,
        batch_size=cfg["batch_size"],
    )

    print("\nLeakage-free split complete!")
    print(f"   Train batteries : {len(train_batteries)} | Train seqs : {X_tr.shape}")
    print(f"   Val   batteries : {len(val_batteries)}  | Val   seqs : {X_vl.shape}")
    print(f"   Test  batteries : {len(test_batteries)} | Test  seqs : {X_te.shape}")
    print(f"   Train batches   : {len(train_loader)} | Val batches: {len(val_loader)}")

    return {
        "feature_df": feature_df,
        "train_df": train_df,
        "val_df": val_df,
        "test_df": test_df,
        "train_batteries": train_batteries,
        "val_batteries": val_batteries,
        "test_batteries": test_batteries,
        "scaler_X": scaler_X,
        "scaler_soh": scaler_soh,
        "X_tr": X_tr, "Ysoh_tr": Ysoh_tr, "Yrul_tr": Yrul_tr, "Bids_tr": Bids_tr,
        "X_vl": X_vl, "Ysoh_vl": Ysoh_vl, "Yrul_vl": Yrul_vl, "Bids_vl": Bids_vl,
        "X_te": X_te, "Ysoh_te": Ysoh_te, "Yrul_te": Yrul_te, "Bids_te": Bids_te,
        "train_loader": train_loader,
        "val_loader": val_loader,
    }


if __name__ == "__main__":
    data = prepare_data(CFG)
    print("\nSample features (first 3 rows):")
    print(data["feature_df"].head(3).to_string())
