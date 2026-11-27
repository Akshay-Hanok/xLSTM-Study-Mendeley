"""
config.py — Global Configuration, Dataset Metadata, Device & Seed Utilities.

Contains all paths, hyperparameters, random seeding, and dataset documentation
matching Phase 0 of Mendeley_final_xLSTM_Revision_v2.ipynb.
"""

import os
import sys
import random
import warnings
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

# Ensure UTF-8 console output on Windows so status icons print cleanly
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

warnings.filterwarnings("ignore")

plt.rcParams["figure.dpi"] = 130
plt.rcParams["font.size"] = 11
plt.rcParams["font.family"] = "DejaVu Sans"


CFG = {
    # ── Paths ──
    "data_dir": r"D:\EDUCATIONAL\our_data\our_data",
    "save_dir": r"D:\Model_Weights\Revision_v2",
    "feature_csv": r"D:\Model_Weights\Extracted_Features\feature_df.csv",

    # ── Data split ──
    "n_train_batteries": 55,    # 55 train (incl. val), 22 test (matching paper)
    "val_fraction": 0.15,       # 15% of train batteries used for validation
    "random_seed": 42,
    "seeds_multi": [42, 123, 456, 789, 2024],

    # ── Feature Engineering ──
    "final_features": [
        "F8_max_capacity",      # Max discharge capacity  — Pearson: 1.00
        "F10_mean_capacity",    # Mean discharge capacity — Pearson: 1.00
        "F11_discharge_time",   # Total discharge time    — Pearson: 1.00
        "F3_median_voltage",    # Median terminal voltage — Pearson: 0.99
        "F7_slope_0_1500",      # Voltage slope (50-1500s)— Pearson: 0.92
        "F1_var_current",       # Variance of current     — Pearson:-0.95
        "F5_slope_0_500",       # Voltage slope (50-500s) — Pearson:-0.85
    ],

    # ── Sliding Window ──
    "window_size": 30,          # 30 cycles per input window

    # ── EOL definition ──
    "eol_threshold": 0.80,      # 80% of initial rated capacity

    # ── xLSTM Architecture ──
    "xlstm_units": 96,
    "xlstm_dropout": 0.20,
    "xlstm_mem_factor": 4,      # mLSTM memory dim = units // mem_factor

    # ── Training ──
    "batch_size": 256,
    "epochs": 150,
    "lr": 1e-3,
    "patience": 25,
    "soh_weight": 1.5,          # lambda_1 in L = lambda_1 * L_SOH + lambda_2 * L_RUL
    "rul_weight": 1.0,          # lambda_2

    # ── Fine-tuning (within-cell) ──
    "ft_pct": 0.30,             # use first 30% of test battery for fine-tuning
    "ft_epochs": 20,
    "ft_lr": 1e-4,
}

os.makedirs(CFG["save_dir"], exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_everything(seed: int = CFG["random_seed"]) -> None:
    """Set all random seeds for full reproducibility."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_dataset_info() -> pd.DataFrame:
    """Return comprehensive Mendeley dataset description table."""
    dataset_info = {
        "Attribute": [
            "Source",
            "Reference DOI",
            "Cell chemistry",
            "Cell model",
            "Nominal capacity",
            "Nominal voltage",
            "Number of cells",
            "Discharge protocols",
            "Charge protocol",
            "Ambient temperature",
            "Total cycles",
            "Cycle life range",
            "Average cycle life",
            "EOL criterion",
            "Measured signals",
            "Train / Test split",
            "Feature extraction window",
        ],
        "Value": [
            "Mendeley Data Repository (Yuan et al., 2022)",
            "doi.org/10.17632/nsc7hnsg4s.2",
            "LFP/graphite (LiFePO4)",
            "A123 APR18650M1A",
            "1.1 Ah",
            "3.3 V",
            "77 cells",
            "77 distinct multi-stage CC discharge protocols",
            "CC 5C (0%->80% SOC), CC 1C (80%->3.6V), CV until C/20 cutoff",
            "30 °C (thermostatically controlled)",
            "146,122 cycles total",
            "1,100 - 2,700 cycles",
            "1,898 cycles (sigma = 387)",
            "80% of initial rated capacity (0.88 Ah)",
            "Voltage (V), Current (mA), Capacity (mAh), Time (s)",
            "55 training cells / 22 test cells (battery-wise, no overlap)",
            "30 consecutive cycles (sliding window, stride 1)",
        ],
    }
    return pd.DataFrame(dataset_info)


def print_setup_summary() -> None:
    """Print library, hardware, configuration, and dataset description."""
    print("Libraries & Configuration loaded")
    print(f"   PyTorch     : {torch.__version__}")
    print(f"   CUDA        : {torch.version.cuda}")
    print(f"   Device      : {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only'})")
    print(f"   Window size : {CFG['window_size']} cycles")
    print(f"   Features    : {len(CFG['final_features'])}")
    print(f"   EOL         : {int(CFG['eol_threshold'] * 100)}% of initial capacity")
    print(f"   Multi-task  : L = {CFG['soh_weight']}*L_SOH + {CFG['rul_weight']}*L_RUL")

    df_info = get_dataset_info()
    print("=" * 70)
    print("  MENDELEY DATASET — Comprehensive Description")
    print("=" * 70)
    for _, row in df_info.iterrows():
        print(f"  {row['Attribute']:<30} : {row['Value']}")
    print("=" * 70)


if __name__ == "__main__":
    seed_everything(CFG["random_seed"])
    print_setup_summary()
