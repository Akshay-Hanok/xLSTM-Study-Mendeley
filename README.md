# Deep xLSTM — Mendeley Battery Degradation Study

Modular PyTorch implementation of the multi-task **Deep xLSTM** (mLSTM + sLSTM) pipeline for lithium-ion battery **State of Health (SOH)** estimation and **Remaining Useful Life (RUL)** prediction on the Mendeley LFP/graphite dataset (77 cells, 146,122 cycles).

## Project Structure

| File | Description |
| --- | --- |
| `config.py` | Global `CFG` paths/hyperparameters, CUDA/CPU device setup, random seeding, and dataset metadata summary. |
| `preprocessing.py` | Raw `.pkl` loader, 7 degradation-informed feature extractors, leakage-free battery-wise Train/Val/Test split (`47/8/22`), `MinMaxScaler` fit on train only, sliding-window sequence generation (`30` cycles), and PyTorch `DataLoader`s. |
| `models.py` | `sLSTMCell`, `mLSTMCell`, `XLSTMModel`, baseline `LSTMModel` & `GRUModel`, and ablation variants (`XLSTMNoMlstm`, `XLSTMNoSlstm`, `XLSTMNoLayerNorm`). |
| `training.py` | Multi-task training loop (`L = 1.5·L_SOH + 1.0·L_RUL`), `ReduceLROnPlateau`, gradient clipping, early stopping, and checkpoint/history saving. |
| `testing.py` | Per-battery & aggregate evaluation (SOH MAE/RMSE/MAPE/R², RUL MAE/RMSE in cycles), model comparison table, and hyperparameter table export. |
| `experiments.py` | Ablation study, 5-seed statistical evaluation, Leave-One-Cell-Out (LOCO) validation, Monte Carlo Dropout uncertainty quantification, Gaussian noise robustness, early-life prediction, BMS complexity/latency, and within-cell fine-tuning. |
| `plotting.py` | Training curves, per-battery SOH/RUL prediction plots, and ablation comparison bar charts. |
| `main.py` | End-to-end CLI pipeline runner. |

## Quick Start

```bash
# 1. Verify config & dataset splits
python config.py
python preprocessing.py

# 2. Train main models (or reuse saved *_best.pt checkpoints)
python training.py
python training.py --skip-existing

# 3. Evaluate saved models and export CSV summary tables
python testing.py

# 4. Generate plots (add --no-show to save without popup windows)
python plotting.py --no-show

# 5. Run full reviewer experiments (ablation, multi-seed, LOCO, MC dropout, noise, latency, within-cell)
python experiments.py

# Or run the full pipeline from one entry point
python main.py --skip-existing --no-show
```
