"""
training.py — Phase 3-A, 4-A, 5-A, 5-B Training Loop & Model Checkpointing.

Provides:
- Generic multi-task `train_model()` loop (MSE loss, Adam, ReduceLROnPlateau,
  gradient clipping, early stopping, best-weights saving).
- `train_or_load_model()` helper to either train from scratch or reuse saved weights.
- `train_all_main_models()` to train xLSTM, LSTM, and GRU.
"""

import argparse
import json
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from config import CFG, DEVICE, seed_everything
from models import XLSTMModel, LSTMModel, GRUModel, count_parameters
from preprocessing import prepare_data


def train_model(model, train_loader, val_loader,
                epochs: int = 100, lr: float = 1e-3,
                soh_weight: float = 2.0, rul_weight: float = 1.0,
                patience: int = 15, model_name: str = "model",
                save_dir: str = None, verbose: bool = True,
                device: torch.device = DEVICE):
    """
    Generic multi-task training loop shared by all models.

    Loss: L = soh_weight * MSE(SOH) + rul_weight * MSE(RUL)
    Optimizer: Adam with ReduceLROnPlateau (patience=5, factor=0.5)
    Regularization: gradient clipping (max_norm=1.0) + early stopping on val SOH MAE
    """
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=5, factor=0.5
    )
    criterion = nn.MSELoss()

    best_val_mae = float("inf")
    best_weights = None
    no_improve = 0
    history = {
        "train_soh_mae": [],
        "train_rul_mae": [],
        "val_soh_mae": [],
        "val_rul_mae": [],
    }

    for epoch in range(epochs):
        # ── Train phase ──
        model.train()
        tr_soh_mae, tr_rul_mae = [], []
        for xb, soh_b, rul_b in train_loader:
            xb, soh_b, rul_b = xb.to(device), soh_b.to(device), rul_b.to(device)
            optimizer.zero_grad()
            soh_p, rul_p = model(xb)
            loss = (
                soh_weight * criterion(soh_p, soh_b)
                + rul_weight * criterion(rul_p, rul_b)
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tr_soh_mae.append(torch.mean(torch.abs(soh_p - soh_b)).item())
            tr_rul_mae.append(torch.mean(torch.abs(rul_p - rul_b)).item())

        # ── Validation phase ──
        model.eval()
        vl_soh_mae, vl_rul_mae = [], []
        with torch.no_grad():
            for xb, soh_b, rul_b in val_loader:
                xb, soh_b, rul_b = xb.to(device), soh_b.to(device), rul_b.to(device)
                soh_p, rul_p = model(xb)
                vl_soh_mae.append(torch.mean(torch.abs(soh_p - soh_b)).item())
                vl_rul_mae.append(torch.mean(torch.abs(rul_p - rul_b)).item())

        val_soh = float(np.mean(vl_soh_mae))
        val_rul = float(np.mean(vl_rul_mae))
        scheduler.step(val_soh)

        history["train_soh_mae"].append(float(np.mean(tr_soh_mae)))
        history["train_rul_mae"].append(float(np.mean(tr_rul_mae)))
        history["val_soh_mae"].append(val_soh)
        history["val_rul_mae"].append(val_rul)

        # Early stopping + checkpointing
        if val_soh < best_val_mae:
            best_val_mae = val_soh
            best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
            if save_dir:
                os.makedirs(save_dir, exist_ok=True)
                torch.save(best_weights, os.path.join(save_dir, f"{model_name}_best.pt"))
        else:
            no_improve += 1

        if verbose:
            print(
                f"  Ep {epoch+1:3d}/{epochs} | "
                f"tr_SOH_MAE={history['train_soh_mae'][-1]:.4f} "
                f"vl_SOH_MAE={val_soh:.4f} "
                f"vl_RUL_MAE={val_rul:.4f}"
            )

        if no_improve >= patience:
            if verbose:
                print(f"  Early stop at epoch {epoch+1}")
            break

    if best_weights is not None:
        model.load_state_dict(best_weights)

    # Save training curve history for standalone plotting
    if save_dir:
        hist_path = os.path.join(save_dir, f"{model_name}_history.json")
        with open(hist_path, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

    if verbose:
        print(f"\n{model_name} trained. Best val_SOH_MAE = {best_val_mae:.4f}")
    return model, history


def train_all_main_models(data: dict, cfg: dict = CFG,
                          skip_existing: bool = False,
                          verbose: bool = True):
    """
    Train (or optionally load if weights exist) xLSTM, LSTM, and GRU.
    Returns: (models_dict, histories_dict)
    """
    n_feat = len(cfg["final_features"])
    w_size = cfg["window_size"]
    train_loader = data["train_loader"]
    val_loader = data["val_loader"]

    specs = [
        (
            "xLSTM", "xlstm",
            lambda: XLSTMModel(
                window_size=w_size, n_features=n_feat,
                units=cfg["xlstm_units"], dropout=cfg["xlstm_dropout"],
                mem_factor=cfg["xlstm_mem_factor"],
            ),
        ),
        (
            "LSTM", "lstm",
            lambda: LSTMModel(w_size, n_feat, hidden=128, n_layers=2, dropout=0.20),
        ),
        (
            "GRU", "gru",
            lambda: GRUModel(w_size, n_feat, hidden=128, n_layers=2, dropout=0.20),
        ),
    ]

    models = {}
    histories = {}

    for display_name, file_key, builder in specs:
        seed_everything(cfg["random_seed"])
        model = builder().to(DEVICE)
        ckpt_path = os.path.join(cfg["save_dir"], f"{file_key}_best.pt")
        hist_path = os.path.join(cfg["save_dir"], f"{file_key}_history.json")

        print(f"\n{'='*60}")
        print(f"  {display_name} (trainable parameters: {count_parameters(model):,})")
        print(f"{'='*60}")

        if skip_existing and os.path.exists(ckpt_path):
            print(f"Found saved weights at {ckpt_path} — loading instead of retraining.")
            model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
            model.eval()
            hist = None
            if os.path.exists(hist_path):
                with open(hist_path, "r", encoding="utf-8") as f:
                    hist = json.load(f)
        else:
            print(f"Training {display_name}...")
            t0 = time.time()
            model, hist = train_model(
                model, train_loader, val_loader,
                epochs=cfg["epochs"],
                lr=cfg["lr"],
                soh_weight=cfg["soh_weight"],
                rul_weight=cfg["rul_weight"],
                patience=cfg["patience"],
                model_name=file_key,
                save_dir=cfg["save_dir"],
                verbose=verbose,
            )
            print(f"Training time ({display_name}): {(time.time() - t0) / 60:.1f} min")

        models[display_name] = model
        histories[display_name] = hist

    return models, histories


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train xLSTM, LSTM, and GRU models.")
    parser.add_argument(
        "--skip-existing", action="store_true",
        help="Load saved checkpoints instead of retraining if *_best.pt exists.",
    )
    parser.add_argument(
        "--quiet", action="store_true",
        help="Suppress per-epoch progress logs.",
    )
    args = parser.parse_args()

    data = prepare_data(CFG)
    train_all_main_models(data, CFG, skip_existing=args.skip_existing, verbose=not args.quiet)
