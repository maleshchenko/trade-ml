"""Evaluate the trained trading model on the test set.

This script:
1. Loads the trained model and normalization parameters
2. Generates predictions on the test set (15% of data)
3. Computes classification metrics (precision, recall, F1-score)
4. Displays confusion matrix and per-class performance

Usage:
    python evaluate.py
"""

import logging
import pandas as pd
from config import DATA_CSV
from trade_model import (
    LSTMModel,
    prepare_temporal_splits,
    load_checkpoint,
    predict_dataset,
    classification_report,
    expected_calibration_error,
    multiclass_brier_score,
    backtest,
    THRESHOLD,
    PIPELINE_VERSION,
)


def main():
    """Evaluate model performance on test set."""
    logger = logging.getLogger(__name__)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    
    # Initialize model and load trained weights
    model = LSTMModel()
    means, stds, split_metadata = load_checkpoint(model, return_metadata=True)
    if split_metadata.get("pipeline_version") != PIPELINE_VERSION:
        raise RuntimeError(
            "This checkpoint predates the leakage-safe training protocol; "
            "retrain it with `python train.py --retrain` before evaluation."
        )
    df = pd.read_csv(DATA_CSV)
    _, _, test_df, _, _ = prepare_temporal_splits(
        df,
        means=means,
        stds=stds,
        split_indices=split_metadata or None,
    )

    # Generate predictions and get true labels
    y_true, y_pred, probabilities = predict_dataset(
        model, test_df, return_probabilities=True
    )
    
    # Compute classification metrics
    cm, report = classification_report(y_true, y_pred)

    # Log classification report
    logger.info("Classification report on test set:")
    for label, precision, recall, f1, support in report:
        logger.info(
            f"{label:7}  precision={precision:.3f}  recall={recall:.3f}  f1={f1:.3f}  support={support}"
        )

    # Log confusion matrix
    logger.info("\nConfusion matrix (rows=true, cols=predicted):")
    logger.info(cm)
    logger.info(
        "Calibration: top-label ECE=%.4f, multiclass Brier score=%.4f",
        expected_calibration_error(y_true, probabilities),
        multiclass_brier_score(y_true, probabilities),
    )

    entry_threshold = float(split_metadata.get("entry_threshold", THRESHOLD))
    logger.info("Using checkpoint entry threshold %.3f", entry_threshold)
    trading_metrics = backtest(model, test_df, threshold=entry_threshold)
    logger.info(
        "Test backtest: net PnL=%.2f, profit factor=%s, Sharpe=%.3f, "
        "max drawdown=%.2f%%, trades=%d, average duration=%.1f seconds",
        trading_metrics["net_pnl"],
        trading_metrics["profit_factor"],
        trading_metrics["sharpe_ratio"],
        trading_metrics["max_drawdown"] * 100,
        trading_metrics["trades"],
        trading_metrics["average_trade_duration_seconds"],
    )
    for regime, metrics in trading_metrics["regime_performance"].items():
        logger.info(
            "%s: trades=%d, net PnL=%.2f, win rate=%.3f, profit factor=%s",
            regime,
            metrics["trades"],
            metrics["net_pnl"],
            metrics["win_rate"],
            metrics["profit_factor"],
        )


if __name__ == "__main__":
    main()
