"""
plotting.py — Phase 4-B, 4-D, 6-C Visualization & Figure Saving.

Generates:
1. Training curves (SOH & RUL MAE vs epoch) -> xlstm_training_curves.png
2. SOH & RUL actual vs predicted curves across test batteries -> xlstm_predictions.png
3. Ablation study horizontal bar chart -> ablation_chart.png
"""

import argparse
import json
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from config import CFG, seed_everything
from preprocessing import prepare_data
from testing import evaluate_model, load_saved_main_models


def plot_training_curves(history: dict, model_name: str = "xLSTM",
                         save_dir: str = CFG["save_dir"], show: bool = True) -> None:
    """Plot Train vs Val SOH MAE and RUL MAE over epochs."""
    if not history:
        print(f"No training history provided for {model_name}; skipping training curves plot.")
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"{model_name} Training Curves", fontsize=13, fontweight="bold")

    for ax, key, title in [
        (axes[0], "soh_mae", "SOH MAE (normalized 0-1)"),
        (axes[1], "rul_mae", "RUL MAE (normalized 0-1)"),
    ]:
        ax.plot(history[f"train_{key}"], label="Train", color="steelblue", lw=1.5)
        ax.plot(history[f"val_{key}"], label="Val", color="coral", lw=1.5)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("MAE")
        ax.set_title(title, fontweight="bold")
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        fname = os.path.join(save_dir, f"{model_name.lower()}_training_curves.png")
        fig.savefig(fname, dpi=150, bbox_inches="tight")
        print(f"Saved: {fname}")
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_predictions(X_te, Ysoh_te, Yrul_te, Bids_te,
                     pred_soh, pred_rul, scaler_soh,
                     model_name: str = "xLSTM", n_show: int = 6,
                     save_dir: str = CFG["save_dir"], show: bool = True) -> None:
    """Plot actual vs predicted SOH (%) and RUL (0-1) for sample test batteries."""
    unique_batts = np.unique(Bids_te)
    selected = unique_batts[:n_show]

    fig, axes = plt.subplots(n_show, 2, figsize=(14, 3 * n_show))
    fig.suptitle(f"{model_name} — SOH & RUL Predictions (Test Batteries)",
                 fontsize=13, fontweight="bold")

    for row, batt in enumerate(selected):
        mask = Bids_te == batt
        cycles = np.arange(mask.sum())

        t_soh = scaler_soh.inverse_transform(Ysoh_te[mask].reshape(-1, 1)).flatten()
        p_soh = scaler_soh.inverse_transform(pred_soh[mask].reshape(-1, 1)).flatten()
        t_rul = Yrul_te[mask]
        p_rul = np.clip(pred_rul[mask], 0, 1)

        # SOH panel
        ax = axes[row, 0]
        ax.plot(cycles, t_soh, lw=1.8, color="steelblue", label="Actual SOH")
        ax.plot(cycles, p_soh, lw=1.5, color="darkorange", linestyle="--", label=f"{model_name} SOH")
        ax.axhline(80, color="red", lw=1, linestyle=":", label="EOL = 80%")
        ax.set_ylabel("SOH (%)")
        ax.set_xlabel("Cycle index")
        ax.set_title(f"Battery {batt} — SOH", fontweight="bold")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        # RUL panel
        ax = axes[row, 1]
        ax.plot(cycles, t_rul, lw=1.8, color="steelblue", label="Actual RUL")
        ax.plot(cycles, p_rul, lw=1.5, color="darkorange", linestyle="--", label=f"{model_name} RUL")
        ax.set_ylim(-0.05, 1.1)
        ax.set_ylabel("RUL (normalized 0-1)")
        ax.set_xlabel("Cycle index")
        ax.set_title(f"Battery {batt} — RUL", fontweight="bold")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        fname = os.path.join(save_dir, f"{model_name.lower()}_predictions.png")
        fig.savefig(fname, dpi=150, bbox_inches="tight")
        print(f"Saved: {fname}")
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_ablation_chart(abl_df: pd.DataFrame,
                        save_dir: str = CFG["save_dir"],
                        show: bool = True) -> None:
    """Plot horizontal bar chart comparing SOH MAE and RUL MAE across ablation variants."""
    if abl_df is None or abl_df.empty:
        print("Ablation DataFrame is empty; skipping ablation chart.")
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Ablation Study — Mendeley Dataset", fontsize=13, fontweight="bold")

    colors = ["#2ecc71" if i == 0 else "#3498db" for i in range(len(abl_df))]

    axes[0].barh(abl_df["Variant"], abl_df["SOH_MAE (% pts)"], color=colors, edgecolor="white")
    axes[0].set_xlabel("SOH MAE (percentage points)")
    axes[0].set_title("SOH MAE (lower is better)", fontweight="bold")
    axes[0].grid(True, alpha=0.3, axis="x")

    axes[1].barh(abl_df["Variant"], abl_df["RUL_MAE (cycles)"], color=colors, edgecolor="white")
    axes[1].set_xlabel("RUL MAE (cycles)")
    axes[1].set_title("RUL MAE (lower is better)", fontweight="bold")
    axes[1].grid(True, alpha=0.3, axis="x")

    plt.tight_layout()
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        fname = os.path.join(save_dir, "ablation_chart.png")
        fig.savefig(fname, dpi=150, bbox_inches="tight")
        print(f"Saved: {fname}")
    if show:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate Mendeley xLSTM figures.")
    parser.add_argument("--no-show", action="store_true", help="Save plots without displaying GUI windows.")
    args = parser.parse_args()
    show_plots = not args.no_show

    seed_everything(CFG["random_seed"])
    data = prepare_data(CFG)
    models = load_saved_main_models(CFG)

    # 1. Training curves if saved history exists
    hist_file = os.path.join(CFG["save_dir"], "xlstm_history.json")
    if os.path.exists(hist_file):
        with open(hist_file, "r", encoding="utf-8") as f:
            hist = json.load(f)
        plot_training_curves(hist, model_name="xLSTM", save_dir=CFG["save_dir"], show=show_plots)

    # 2. xLSTM prediction curves
    _, pred_soh, pred_rul = evaluate_model(
        models["xLSTM"], data["X_te"], data["Ysoh_te"], data["Yrul_te"],
        data["Bids_te"], data["scaler_soh"], data["test_df"],
        model_name="xLSTM", print_results=False,
    )
    plot_predictions(
        data["X_te"], data["Ysoh_te"], data["Yrul_te"], data["Bids_te"],
        pred_soh, pred_rul, data["scaler_soh"],
        model_name="xLSTM", n_show=6, save_dir=CFG["save_dir"], show=show_plots,
    )

    # 3. Ablation chart if ablation_results.csv exists and is non-empty
    abl_csv = os.path.join(CFG["save_dir"], "ablation_results.csv")
    if os.path.exists(abl_csv) and os.path.getsize(abl_csv) > 10:
        abl_df = pd.read_csv(abl_csv)
        plot_ablation_chart(abl_df, save_dir=CFG["save_dir"], show=show_plots)
