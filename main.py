"""
main.py — End-to-End Pipeline Runner for Mendeley Deep xLSTM Revision.

Usage examples:
  python main.py --skip-existing --no-show              # Reuse saved weights, test, plot
  python main.py --skip-existing --run-experiments      # Also run Phases 6, 9-14
  python main.py                                        # Full train + test + plot from scratch
"""

import argparse

from config import CFG, print_setup_summary, seed_everything
from preprocessing import prepare_data
from training import train_all_main_models
from testing import evaluate_all_main_models
from experiments import run_all_experiments
from plotting import plot_training_curves, plot_predictions, plot_ablation_chart


def main():
    parser = argparse.ArgumentParser(description="Run Mendeley xLSTM Pipeline.")
    parser.add_argument(
        "--skip-existing", action="store_true",
        help="Load existing *_best.pt checkpoints instead of retraining.",
    )
    parser.add_argument(
        "--run-experiments", action="store_true",
        help="Also run Phases 6 & 9-14 (ablation, multi-seed, LOCO, MC, noise, latency, within-cell).",
    )
    parser.add_argument(
        "--no-show", action="store_true",
        help="Save plots to disk without blocking on interactive matplotlib windows.",
    )
    parser.add_argument(
        "--quiet", action="store_true",
        help="Suppress per-epoch training logs.",
    )
    args = parser.parse_args()

    # Phase 0: Setup & Config
    seed_everything(CFG["random_seed"])
    print_setup_summary()

    # Phase 1: Preprocessing
    data = prepare_data(CFG)

    # Phase 2, 3, 4, 5: Training (or loading saved weights)
    models, histories = train_all_main_models(
        data, CFG, skip_existing=args.skip_existing, verbose=not args.quiet
    )

    # Phase 4-C, 5-C, 7, 8: Testing & Tables
    _, predictions, _, _ = evaluate_all_main_models(models, data, CFG)

    # Plotting main training & prediction figures
    show_plots = not args.no_show
    if histories.get("xLSTM"):
        plot_training_curves(histories["xLSTM"], model_name="xLSTM",
                             save_dir=CFG["save_dir"], show=show_plots)

    p_soh_x, p_rul_x = predictions["xLSTM"]
    plot_predictions(
        data["X_te"], data["Ysoh_te"], data["Yrul_te"], data["Bids_te"],
        p_soh_x, p_rul_x, data["scaler_soh"],
        model_name="xLSTM", n_show=6, save_dir=CFG["save_dir"], show=show_plots,
    )

    # Optional: Phases 6 & 9-14
    if args.run_experiments:
        exp_out = run_all_experiments(models, data, CFG, skip_existing=args.skip_existing)
        plot_ablation_chart(exp_out["ablation"], save_dir=CFG["save_dir"], show=show_plots)

    print("\nPipeline run complete!")


if __name__ == "__main__":
    main()
